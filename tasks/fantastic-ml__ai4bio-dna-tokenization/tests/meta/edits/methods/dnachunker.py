import math
from functools import partial

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from mamba_ssm.modules.mamba_simple import Mamba
from mamba_ssm.modules.block import Block
from mamba_ssm.ops.triton.layer_norm import RMSNorm, rms_norm_fn

# ---------------------------------------------------------------------------------------------
# DNAChunker (Kim et al., ICML 2026): learnable two-stage dynamic chunking around the main
# network, trained jointly with it under masked-LM. Port of the authors' released code
# (ychuest/DNAChunker@7efdb89, a mirror of holymollyhao/caduceus_proj; commit author "taewon")
# ``hnet_twostage/modeling_hnet.py`` + ``scripts/run_pretrain_hnet_twostage.sh``:
#   * Caduceus character vocabulary + Caduceus MLM masking (15%, 80/10/10), [MASK] and other
#     special tokens forced to be singleton chunks (``calculate_special_token_boundaries``);
#   * encoder stage 1: 2 BiMamba blocks (Caduceus create_block, weight-tied add) at full
#     resolution; RoutingModule (cosine of W_q x_t and W_k x_{t-1}, p = (1 - cos)/2, first
#     position always a boundary, b = round(p) with a straight-through estimator);
#     Downsampler (keep boundary positions);
#   * encoder stage 2: 2 BiMamba blocks on the stage-1 chunks; a second routing/downsampling;
#   * main network: here the task's fixed backbone (upstream: a Transformer);
#   * dechunking: CrossAttentionUpsampler stage 2 (stage-1 positions attend to the stage-2
#     chunk states) then stage 1 (nucleotides attend to the stage-1 states), RMSNorm'd q/k;
#     plus ``residual_proj(x_hat_enc1)``;
#   * decoder: 4 BiMamba blocks at full resolution (DEC_LAYER=4), final RMSNorm, LM head tied
#     to the embedding;
#   * loss: masked-LM cross-entropy + the H-Net ratio loss of both stages with target ratio
#     0.3 each (TARGET_RATIO_STAGE1/2 = 0.3), weight 1 (added directly, as upstream).
# Width follows the backbone (upstream uses one d_model for every stage).
# Deviations, each forced or a fix: (1) the main network is the task's fixed backbone, fed
# the padded stage-2 chunks with their lengths; (2) upstream passes its key-padding masks to
# ``scaled_dot_product_attention`` as a FLOAT mask (adds +1 to padded keys instead of
# excluding them) -- here padded chunks are excluded (boolean mask); (3) stage-2 BiMamba
# blocks see padded stage-1 sequences; the length-aware reverse scan keeps padding out of
# real positions (upstream lets the reverse scan start on padding), and the stage-2 ratio
# loss averages over real stage-1 positions only; (4) repeat down-weighting as upstream
# (``scripts/run_pretrain_hnet_twostage.sh``: dataset.repeat_penalty=0.1 with the RepeatMasker
# bed of hg38.fa.out.gz; ``src/dataloaders/utils/repeat_regions.py`` weights 0.1 on repeat
# positions, 1 elsewhere; ``modeling_hnet.py::weighted_cross_entropy``: weights zeroed on
# ignored targets, CE weighted by w / sum(w)), read from the harness's repeat track
# ``extra["repeat"]``. One fix: upstream looks the weights up for the bed ROW's interval start
# (``get_repeat_penalty_weights(chr_name, start, end)`` with the row's start, then truncates to
# the window), so for every window but the first of an interval the weights belong to other
# positions, and they are not reversed with a reverse-complemented window; here they are the
# window's own (aligned and reversed with it, which the harness track guarantees).
# ---------------------------------------------------------------------------------------------

SSM_CFG = dict(d_state=16, d_conv=4, expand=2, dt_rank="auto", dt_min=0.001, dt_max=0.1,
               dt_init="random", dt_scale=1.0, dt_init_floor=1e-4, conv_bias=True, bias=False,
               use_fast_path=True)


def _rev_index(lengths, T):
    t = torch.arange(T, device=lengths.device)[None, :]
    L = lengths[:, None]
    return torch.where(t < L, L - 1 - t, t)


class BiMamba(nn.Module):
    def __init__(self, d_model, layer_idx=None, **kw):
        super().__init__()
        self.mamba_fwd = Mamba(d_model=d_model, layer_idx=layer_idx, **kw)
        self.mamba_rev = Mamba(d_model=d_model, layer_idx=layer_idx, **kw)
        self.mamba_rev.in_proj.weight = self.mamba_fwd.in_proj.weight
        self.mamba_rev.in_proj.bias = self.mamba_fwd.in_proj.bias
        self.mamba_rev.out_proj.weight = self.mamba_fwd.out_proj.weight
        self.mamba_rev.out_proj.bias = self.mamba_fwd.out_proj.bias
        self.rev_idx = None

    def forward(self, x, inference_params=None):
        out = self.mamba_fwd(x)
        if self.rev_idx is None:
            return out + self.mamba_rev(x.flip(1)).flip(1)
        g = self.rev_idx[:, :, None].expand_as(x)
        return out + torch.gather(self.mamba_rev(torch.gather(x, 1, g)), 1, g)


def make_block(d_model, idx):
    # mamba_ssm >= 2 Block (Caduceus create_block's mambav2 branch: mlp_cls=Identity)
    b = Block(d_model, partial(BiMamba, layer_idx=idx, **SSM_CFG), mlp_cls=nn.Identity,
              norm_cls=partial(RMSNorm, eps=1e-5), fused_add_norm=True, residual_in_fp32=False)
    b.layer_idx = idx
    return b


def run_blocks(blocks, x, lengths=None):
    idx = None
    if lengths is not None and bool((lengths < x.shape[1]).any()):
        idx = _rev_index(lengths, x.shape[1])
    hidden, residual = x, None
    for b in blocks:
        b.mixer.rev_idx = idx
        hidden, residual = b(hidden, residual)
        b.mixer.rev_idx = None
    return hidden, residual


class STE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        return x.round()

    @staticmethod
    def backward(ctx, g):
        return g


class RoutingModule(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.w_q = nn.Linear(d, d, bias=False)
        self.w_k = nn.Linear(d, d, bias=False)

    def forward(self, x):
        q = self.w_q(x[:, 1:])
        k = self.w_k(x[:, :-1])
        dot = (q * k).sum(-1)
        qn, kn = torch.linalg.vector_norm(q, dim=-1), torch.linalg.vector_norm(k, dim=-1)
        sim = dot / (qn * kn).clamp(min=torch.finfo(qn.dtype).eps)
        first = torch.ones(x.shape[0], 1, device=x.device, dtype=sim.dtype)  # first position: boundary
        p = torch.cat([first, 0.5 * (1 - sim)], dim=1)
        return p, STE.apply(p)


def downsample(x, boundaries):
    mask = boundaries.bool()
    B, L, D = x.shape
    lengths = mask.sum(1)
    M = int(lengths.max())
    out = torch.zeros(B, M, D, device=x.device, dtype=x.dtype)
    pad = torch.arange(M, device=x.device)[None, :] < lengths[:, None]
    out[pad] = x[mask]
    return out, lengths


class CrossAttentionUpsampler(nn.Module):
    def __init__(self, d, n_head):
        super().__init__()
        self.n_head, self.d_head = n_head, d // n_head
        self.q_proj = nn.Linear(d, d)
        self.kv_proj = nn.Linear(d, 2 * d)
        self.out_proj = nn.Linear(d, d)
        self.q_norm = RMSNorm(self.d_head)
        self.k_norm = RMSNorm(self.d_head)

    def forward(self, query, key_value, key_lengths):
        B, Lq, D = query.shape
        Lk = key_value.shape[1]
        q = self.q_proj(query).view(B, Lq, self.n_head, self.d_head).transpose(1, 2)
        k, v = self.kv_proj(key_value).chunk(2, dim=-1)
        k = k.reshape(B, Lk, self.n_head, self.d_head).transpose(1, 2)
        v = v.reshape(B, Lk, self.n_head, self.d_head).transpose(1, 2)
        q, k = self.q_norm(q), self.k_norm(k)
        keep = (torch.arange(Lk, device=query.device)[None, :] < key_lengths[:, None])[:, None, None, :]
        o = F.scaled_dot_product_attention(q, k, v, attn_mask=keep)
        return self.out_proj(o.transpose(1, 2).reshape(B, Lq, D))


class Tokenizer(nn.Module):
    VOCAB, MASK, PAD, OFFSET = 12, 3, 4, 7
    N_ENC1, N_ENC2, N_DEC, N_HEAD = 2, 2, 4, 16
    TARGET1, TARGET2 = 0.3, 0.3

    def __init__(self, d_model: int):
        super().__init__()
        d = d_model
        self.embed = nn.Embedding(16, d)
        self.enc1 = nn.ModuleList([make_block(d, i) for i in range(self.N_ENC1)])
        self.enc2 = nn.ModuleList([make_block(d, self.N_ENC1 + i) for i in range(self.N_ENC2)])
        self.dec = nn.ModuleList([make_block(d, 100 + i) for i in range(self.N_DEC)])
        self.route1, self.route2 = RoutingModule(d), RoutingModule(d)
        self.up2 = CrossAttentionUpsampler(d, self.N_HEAD)
        self.up1 = CrossAttentionUpsampler(d, self.N_HEAD)
        self.residual_proj = nn.Linear(d, d)
        self.norm_f = RMSNorm(d, eps=1e-5)
        self.mlm_probability = 0.15
        self.repeat_penalty = 0.1  # upstream dataset.repeat_penalty
        # upstream rescales by the WHOLE model's depth (enc + main + dec layers)
        self._init(n_layer=self.N_ENC1 + self.N_ENC2 + self.N_DEC + 8)

    def _init(self, n_layer):
        # HNetPreTrainedModel._init_weights: zero Linear biases, normal(0.02) embeddings,
        # out_proj / fc2 kaiming-uniform / sqrt(n_layer).
        for m in self.modules():
            if isinstance(m, nn.Linear) and m.bias is not None and not getattr(m.bias, "_no_reinit", False):
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Embedding):
                nn.init.normal_(m.weight, std=0.02)
        for name, p in self.named_parameters():
            if name.endswith("out_proj.weight"):
                nn.init.kaiming_uniform_(p, a=math.sqrt(5))
                with torch.no_grad():
                    p /= math.sqrt(n_layer)

    def fit(self, corpus) -> None:
        return None

    def cpu_encode(self, nuc, lengths):
        return {}

    def _forward(self, ids, backbone):
        x = self.embed(ids)
        h1, _ = run_blocks(self.enc1, x)
        p1, b1 = self.route1(h1)
        special = ids <= 6
        forced = torch.zeros_like(special)
        forced[:, 1:] |= special[:, :-1]  # boundary right after a special token
        forced |= special                  # boundary at the special token itself
        b1 = torch.where(forced, torch.ones_like(b1), b1)
        x1, len1 = downsample(h1, b1)
        h2, _ = run_blocks(self.enc2, x1, len1)
        p2, b2 = self.route2(h2)
        valid1 = torch.arange(h2.shape[1], device=ids.device)[None, :] < len1[:, None]
        b2 = b2 * valid1
        x2, len2 = downsample(h2, b2)
        z2 = backbone(x2, len2)
        z1 = self.up2(h2, z2, len2)
        z0 = self.up1(h1, z1, len1)
        hidden, residual = run_blocks(self.dec, z0 + self.residual_proj(h1))
        out = rms_norm_fn(hidden, self.norm_f.weight, self.norm_f.bias, eps=self.norm_f.eps,
                          residual=residual, prenorm=False, residual_in_fp32=False)

        def ratio(b, p, target, valid=None):
            if valid is None:
                f, G = b.sum(1) / b.shape[1], p.mean(1)
            else:
                n = valid.sum(1).clamp(min=1)
                f, G = (b * valid).sum(1) / n, (p * valid).sum(1) / n
            N = 1.0 / target
            return ((N / (N - 1)) * ((N - 1) * f * G + (1 - f) * (1 - G))).mean()

        rl = ratio(b1, p1, self.TARGET1) + ratio(b2, p2, self.TARGET2, valid1.float())
        L = ids.shape[1]
        stats = {"ratio_loss": rl.detach(), "s1_frac": len1.float().mean() / L,
                 "s2_frac": len2.float().mean() / L}
        return out, rl, stats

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
        logits = F.linear(h, self.embed.weight).float()
        rep = extra.get("repeat") if isinstance(extra, dict) else None
        if rep is None:  # no repeat track (never the case in pretraining): plain masked-LM CE
            mlm = F.cross_entropy(logits.view(-1, logits.shape[-1]), target.view(-1), ignore_index=self.PAD)
        else:
            y = target.view(-1)
            ce = F.cross_entropy(logits.view(-1, logits.shape[-1]), y, ignore_index=self.PAD, reduction="none")
            w = torch.where(rep.reshape(-1) > 0, self.repeat_penalty, 1.0).float()
            w = torch.where(y == self.PAD, torch.zeros_like(w), w)
            mlm = (ce * (w / w.sum().clamp_min(1e-12))).sum()
            stats["repeat_frac"] = (rep.float().mean()).detach()
        stats["mlm"] = mlm.detach()
        return mlm + rl, stats

    def nucleotide_states(self, nuc, extra, backbone):
        h, _, _ = self._forward(nuc + self.OFFSET, backbone)
        return h
