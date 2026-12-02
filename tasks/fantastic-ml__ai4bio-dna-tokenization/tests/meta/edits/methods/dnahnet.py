import math

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from hnet.models.config_hnet import AttnConfig, HNetConfig, SSMConfig
from hnet.models.hnet import HNet

# ---------------------------------------------------------------------------------------------
# dnaHNet (Shah et al., ICML 2026): a recursive two-stage H-Net -- encoder / dynamic chunking /
# main network / dechunking / decoder -- trained end to end, tokenizer-free. dnaHNet's code is
# not released; its model IS the released H-Net (goombalab/hnet@3673fe1, pip-installed in the
# image), configured with dnaHNet's published hyper-parameters (arXiv 2602.10603 Sec. 3 /
# Table 4, model L):
#   * arch_layout ["m4", ["T1m4", [<main>], "m4T1"], "m4"]: stage-0 encoder/decoder = 4 Mamba-2
#     layers, stage-1 encoder = 1 attention + 4 Mamba-2 layers, decoder mirrored;
#   * stage widths in dnaHNet-L's ratio 576 : 704 : 768, scaled so the innermost width is the
#     fixed backbone's 256 -> [192, 224, 256] (head dim 32 for attention, Mamba-2 head dim 64);
#   * target downsampling N = (3, 2) per stage (6x overall), ratio-loss weight alpha = 0.02;
#   * H-Net's RoutingModule (cosine routing, identity-initialised projections), ChunkLayer,
#     DeChunkLayer (EMA smoothing), STE-scaled residual -- imported unchanged from the hnet
#     package; the ratio loss is hnet/utils/train.py::load_balancing_loss evaluated over the
#     real (unpadded) positions of each stage, i.e. upstream's packed-sequence semantics.
# The innermost main network is the task's fixed backbone (upstream: Transformer layers).
# Objective: dnaHNet trains autoregressively; the task's backbone is bidirectional, so the
# objective is the pipeline's masked-LM on nucleotides (Caduceus masking, 15%, 80/10/10) with
# the H-Net ratio loss added -- the only change to the method, forced by the fixed backbone.
# ---------------------------------------------------------------------------------------------

STAGE_D = [192, 224, 256]
D_INTER = [0, 0, 0]
RATIOS = (3.0, 2.0)
ALPHA = 0.02


class _BackboneSlot(nn.Module):
    """Stands in for H-Net's innermost Isotropic: forwards (padded) chunks to the fixed backbone."""

    def __init__(self):
        super().__init__()
        self.fn = None
        self.height = 0

    def forward(self, hidden_states, cu_seqlens=None, max_seqlen=None, mask=None, inference_params=None, **kw):
        lengths = mask.sum(-1)
        return self.fn(hidden_states, lengths)

    def _init_weights(self, *a, **k):
        return None

    def _apply_lr_multiplier(self, *a, **k):
        return None


class Tokenizer(nn.Module):
    VOCAB, MASK, PAD, OFFSET = 12, 3, 4, 7

    def __init__(self, d_model: int):
        super().__init__()
        assert d_model == STAGE_D[-1]
        cfg = HNetConfig(
            arch_layout=["m4", ["T1m4", ["m1"], "m4T1"], "m4"],
            d_model=list(STAGE_D), d_intermediate=list(D_INTER), vocab_size=16,
            ssm_cfg=SSMConfig(d_conv=4, expand=2, d_state=128, chunk_size=256),
            attn_cfg=AttnConfig(num_heads=[6, 7, 8], rotary_emb_dim=[16, 16, 16], window_size=[-1, -1, -1]),
        )
        self.hnet = HNet(cfg, stage_idx=0)
        inner = self.hnet.main_network  # stage-1 HNet
        assert isinstance(inner, HNet) and isinstance(inner.main_network, HNet)
        inner.main_network.main_network = _BackboneSlot()  # stage-2 innermost -> backbone
        self.embed = nn.Embedding(16, STAGE_D[0])
        self.lm_head = nn.Linear(STAGE_D[0], 16, bias=False)
        self.hnet._init_weights(initializer_range=0.02)
        nn.init.normal_(self.embed.weight, std=0.02)
        nn.init.normal_(self.lm_head.weight, std=0.02)
        self.mlm_probability = 0.15

    def fit(self, corpus) -> None:
        return None

    def cpu_encode(self, nuc, lengths):
        return {}

    def _forward(self, ids, backbone):
        slot = self.hnet.main_network.main_network.main_network
        slot.fn = backbone
        x = self.embed(ids)
        mask = torch.ones(ids.shape, dtype=torch.bool, device=ids.device)
        h, routes = self.hnet(x, mask=mask)
        slot.fn = None
        B = ids.shape[0]
        n1 = routes[0].boundary_mask.sum(1)
        valid = [torch.ones_like(routes[0].boundary_mask),
                 torch.arange(routes[1].boundary_mask.shape[1], device=ids.device)[None, :] < n1[:, None]]
        rl = 0.0
        for r, n, v in zip(routes, RATIOS, valid):
            true_ratio = r.boundary_mask.float()[v].mean()
            average_prob = r.boundary_prob[..., -1].float()[v].mean()
            rl = rl + ((1 - true_ratio) * (1 - average_prob) + true_ratio * average_prob * (n - 1)) * n / (n - 1)
        L = ids.shape[1]
        stats = {"ratio_loss": rl.detach(),
                 "s1_frac": routes[0].boundary_mask.float().mean(),
                 "s2_frac": routes[1].boundary_mask.float().sum() / (ids.shape[0] * L)}
        return h, rl, stats

    def pretrain_loss(self, nuc, extra, backbone):
        ids = nuc + self.OFFSET
        target = ids.clone()
        masked = torch.rand(ids.shape, device=ids.device) < self.mlm_probability
        target[~masked] = self.PAD
        inp = ids.clone()
        replaced = (torch.rand(ids.shape, device=ids.device) < 0.8) & masked
        inp[replaced] = self.MASK
        rand = (torch.rand(ids.shape, device=ids.device) < 0.5) & masked & ~replaced
        inp[rand] = torch.randint(self.VOCAB, ids.shape, device=ids.device)[rand]
        h, rl, stats = self._forward(inp, backbone)
        logits = self.lm_head(h).float()
        mlm = F.cross_entropy(logits.view(-1, logits.shape[-1]), target.view(-1), ignore_index=self.PAD)
        stats["mlm"] = mlm.detach()
        return mlm + ALPHA * rl, stats

    def nucleotide_states(self, nuc, extra, backbone):
        h, _, _ = self._forward(nuc + self.OFFSET, backbone)
        # per-nucleotide states for the fixed downstream heads: zero-pad the stage-0 width
        # (192) to the harness's 256
        return F.pad(h, (0, 256 - h.shape[-1]))
