import math

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from itertools import product


class BertLMHead(nn.Module):
    """BERT / ESM masked-LM head: dense -> GELU -> LayerNorm -> decoder tied to the input
    embedding, plus an output bias (``BertLMPredictionHead``)."""

    def __init__(self, d_model, embed: nn.Embedding):
        super().__init__()
        self.dense = nn.Linear(d_model, d_model)
        self.norm = nn.LayerNorm(d_model, eps=1e-12)
        self.embed = embed
        self.bias = nn.Parameter(torch.zeros(embed.num_embeddings))

    def forward(self, h):
        return F.linear(self.norm(F.gelu(self.dense(h))), self.embed.weight, self.bias)


class Tokenizer(nn.Module):
    """Non-overlapping 6-mer tokenization (Nucleotide Transformer; Dalla-Torre et al., Nature
    Methods 2025).

    Port of instadeepai/nucleotide-transformer@2dc37b8 ``nucleotide_transformer/tokenizers.py``:
    ``NucleotidesKmersTokenizer(k_mers=6)`` -- vocabulary <unk> <pad> <mask> <cls>, the 4096
    6-mers over "ATCG" (itertools.product order), A T C G N, <eos> <bos> (4107 ids); a
    sequence is split at every N (each N its own token), every piece is cut into 6-mers from
    its start and a remainder shorter than 6 becomes single-nucleotide tokens. Pretraining is
    BERT masked-LM over tokens (15% of tokens; 80% <mask> / 10% random id / 10% unchanged),
    predicting the 4107-way token id with a BERT LM head. Per-nucleotide states repeat each
    token's state over the nucleotides it covers (BEND's ``upsample_embeddings`` for NT).
    """

    K = 6

    def __init__(self, d_model: int):
        super().__init__()
        nts = ["A", "T", "C", "G"]
        kmers = ["".join(p) for p in product(nts, repeat=self.K)]
        tokens = ["<unk>", "<pad>", "<mask>", "<cls>"] + kmers + nts + ["N"] + ["<eos>", "<bos>"]
        self.vocab = len(tokens)
        self.UNK, self.PAD, self.MASK = 0, 1, 2
        # k-mer id from base-4 code with the ATCG digit order; our codes are A0 C1 G2 T3 N4
        self.digit = np.array([0, 2, 3, 1], dtype=np.int64)  # A->0 C->2 G->3 T->1 (ATCG order)
        self.kmer_offset = 4
        self.single = {0: 4 + 4096 + 0, 3: 4 + 4096 + 1, 1: 4 + 4096 + 2, 2: 4 + 4096 + 3, 4: 4 + 4096 + 4}
        self.embed = nn.Embedding(self.vocab, d_model)
        nn.init.normal_(self.embed.weight, std=0.02)
        self.head = BertLMHead(d_model, self.embed)
        self.mlm_probability = 0.15

    def fit(self, corpus) -> None:
        return None

    # ---------------------------------------------------------------- CPU tokenization
    def _tokenize_row(self, x: np.ndarray):
        """uint8 codes -> (token ids, nucleotide->token index), NT algorithm."""
        K = self.K
        ids, n2t = [], np.empty(len(x), dtype=np.int64)
        pos = 0
        n_pos = np.flatnonzero(x == 4)
        bounds = list(n_pos) + [len(x)]
        start = 0
        for b in bounds:
            piece = x[start:b]
            m = len(piece) // K
            if m:
                d = self.digit[piece[:m * K].astype(np.int64)].reshape(m, K)
                kid = (d * (4 ** np.arange(K - 1, -1, -1))).sum(1) + self.kmer_offset
                n2t[start:start + m * K] = len(ids) + np.repeat(np.arange(m), K)
                ids.extend(kid.tolist())
            for j in range(start + m * K, b):
                n2t[j] = len(ids)
                ids.append(self.single[int(x[j])])
            if b < len(x):  # the N itself
                n2t[b] = len(ids)
                ids.append(self.single[4])
            start = b + 1
        return ids, n2t

    def cpu_encode(self, nuc: np.ndarray, lengths: np.ndarray) -> dict:
        B, L = nuc.shape
        rows = [self._tokenize_row(nuc[i, :lengths[i]]) for i in range(B)]
        T = max(len(r[0]) for r in rows)
        ids = np.full((B, T), self.PAD, dtype=np.int64)
        n2t = np.zeros((B, L), dtype=np.int64)
        tl = np.zeros(B, dtype=np.int64)
        for i, (r, m) in enumerate(rows):
            ids[i, :len(r)] = r
            n2t[i, :len(m)] = m
            tl[i] = len(r)
        return {"ids": ids, "n2t": n2t, "tok_len": tl}

    # ---------------------------------------------------------------- GPU side
    def pretrain_loss(self, nuc, extra, backbone):
        ids, tl = extra["ids"], extra["tok_len"]
        valid = torch.arange(ids.shape[1], device=ids.device)[None, :] < tl[:, None]
        target = ids.clone()
        masked = (torch.rand(ids.shape, device=ids.device) < self.mlm_probability) & valid
        target[~masked] = -100
        inp = ids.clone()
        replaced = (torch.rand(ids.shape, device=ids.device) < 0.8) & masked
        inp[replaced] = self.MASK
        rand = (torch.rand(ids.shape, device=ids.device) < 0.5) & masked & ~replaced
        inp[rand] = torch.randint(self.vocab, ids.shape, device=ids.device)[rand]
        h = backbone(self.embed(inp), tl)
        sel = target != -100  # the LM head is evaluated on the masked positions only (same loss)
        logits = self.head(h[sel]).float()
        loss = F.cross_entropy(logits, target[sel])
        return loss, {"mlm": loss.detach(), "tok_per_nt": tl.float().mean() / nuc.shape[1]}

    def nucleotide_states(self, nuc, extra, backbone):
        h = backbone(self.embed(extra["ids"]), extra["tok_len"])
        idx = extra["n2t"][:, :, None].expand(-1, -1, h.shape[-1])
        return torch.gather(h, 1, idx)
