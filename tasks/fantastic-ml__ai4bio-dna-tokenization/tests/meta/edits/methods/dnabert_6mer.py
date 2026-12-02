import math

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn


class BertLMHead(nn.Module):
    """BERT masked-LM head: dense -> GELU -> LayerNorm -> decoder tied to the input embedding,
    plus an output bias (``BertLMPredictionHead``)."""

    def __init__(self, d_model, embed: nn.Embedding):
        super().__init__()
        self.dense = nn.Linear(d_model, d_model)
        self.norm = nn.LayerNorm(d_model, eps=1e-12)
        self.embed = embed
        self.bias = nn.Parameter(torch.zeros(embed.num_embeddings))

    def forward(self, h):
        return F.linear(self.norm(F.gelu(self.dense(h))), self.embed.weight, self.bias)


class Tokenizer(nn.Module):
    """Overlapping 6-mer tokenization (DNABERT; Ji et al., Bioinformatics 2021).

    Port of jerryji1993/DNABERT@b6da04e: ``seq2kmer`` (every 6-mer at stride 1, so a window
    of L nucleotides gives L-5 tokens), the dna6 vocabulary ([PAD] [UNK] [CLS] [SEP] [MASK] +
    the 4096 6-mers; a 6-mer containing N is [UNK]), and ``examples/run_pretrain.py::
    mask_tokens`` with the pretraining command's ``--mlm_probability 0.025``: span centres are
    drawn with p=0.025 and every centre masks the contiguous 6-token span
    ``MASK_LIST['6'] = [-2, -1, 1, 2, 3]`` around it (~15% of tokens), so a masked nucleotide
    cannot be read off an overlapping neighbour; 80% [MASK] / 10% random id / 10% unchanged;
    BERT LM head over the 4101 ids. Per-nucleotide states follow BEND's DNABERT upsampling
    (frederikkemarin/BEND@ac6e80c ``bend/utils/embedders.py``, k=6: repeat the first token
    twice and the last three times), i.e. nucleotide j reads the 6-mer that starts at j-2.
    """

    K = 6
    MASK_LIST = [-2, -1, 1, 2, 3]

    def __init__(self, d_model: int):
        super().__init__()
        self.PAD, self.UNK, self.CLS, self.SEP, self.MASK = 0, 1, 2, 3, 4
        self.vocab = 5 + 4 ** self.K
        self.embed = nn.Embedding(self.vocab, d_model)
        nn.init.normal_(self.embed.weight, std=0.02)
        self.head = BertLMHead(d_model, self.embed)
        self.mlm_probability = 0.025

    def fit(self, corpus) -> None:
        return None

    def cpu_encode(self, nuc: np.ndarray, lengths: np.ndarray) -> dict:
        return {}

    def _kmer_ids(self, nuc):
        """(B, L) codes -> (B, L-5) 6-mer ids (base-4 over ACGT; any N -> [UNK])."""
        K = self.K
        B, L = nuc.shape
        win = nuc.unfold(1, K, 1)  # (B, L-K+1, K)
        has_n = (win >= 4).any(-1)
        pw = (4 ** torch.arange(K - 1, -1, -1, device=nuc.device))
        kid = (win.clamp(max=3) * pw).sum(-1) + 5
        return torch.where(has_n, torch.full_like(kid, self.UNK), kid)

    def pretrain_loss(self, nuc, extra, backbone):
        ids = self._kmer_ids(nuc)
        B, T = ids.shape
        centres = torch.rand(ids.shape, device=ids.device) < self.mlm_probability
        masked = centres.clone()
        for m in self.MASK_LIST:  # index centre + m is masked when it lies inside [0, T-1]
            if m > 0:
                masked[:, m:] |= centres[:, :-m]
            else:
                masked[:, :m] |= centres[:, -m:]
        target = ids.masked_fill(~masked, -100)
        inp = ids.clone()
        replaced = (torch.rand(ids.shape, device=ids.device) < 0.8) & masked
        inp[replaced] = self.MASK
        rand = (torch.rand(ids.shape, device=ids.device) < 0.5) & masked & ~replaced
        inp[rand] = torch.randint(self.vocab, ids.shape, device=ids.device)[rand]
        h = backbone(self.embed(inp))
        sel = target != -100  # the LM head is evaluated on the masked positions only (same loss)
        logits = self.head(h[sel]).float()
        loss = F.cross_entropy(logits, target[sel])
        return loss, {"mlm": loss.detach(), "masked_frac": masked.float().mean()}

    def nucleotide_states(self, nuc, extra, backbone):
        h = backbone(self.embed(self._kmer_ids(nuc)))
        B, L = nuc.shape
        T = h.shape[1]
        idx = (torch.arange(L, device=nuc.device) - 2).clamp(0, T - 1)
        return h[:, idx]
