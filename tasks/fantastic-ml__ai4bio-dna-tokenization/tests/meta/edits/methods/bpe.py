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


_TK_CACHE = {}  # vocabulary json -> Rust tokenizer (rebuilt lazily in every worker process)


class Tokenizer(nn.Module):
    """Byte-pair encoding with a 4096-token vocabulary (DNABERT-2, Zhou et al. ICLR 2024;
    GROVER, Sanabria et al. 2024; the hg38 BPE of Lindsey et al. 2025).

    The vocabulary is learned on the pretraining TRAIN split with the HuggingFace
    ``tokenizers`` BPE trainer -- the library and configuration of the released DNABERT-2
    tokenizer (zhihan1996/DNABERT-2-117M@7bce263 ``tokenizer.json``) and of Lindsey et al.'s
    hg38 tokenizer (leannmlindsey/hg38-bpe-v4096@650b610): model BPE, vocab_size 4096, no
    normalizer, alphabet A/C/G/T, unk_token [UNK] (an N is [UNK]), special tokens [PAD] [UNK]
    [CLS] [SEP] [MASK], no pre-tokenizer (a whole window is one word, as in Lindsey et al.).
    Training text: 65,536 windows of 2,048 bp (134M bp) from the train intervals.
    Pretraining is BERT masked-LM over BPE tokens (15%; 80/10/10), BERT LM head over the 4096
    ids. Per-nucleotide states repeat each token's state over the nucleotides it covers
    (BEND's ``upsample_embeddings`` for DNABERT-2 / GROVER).
    """

    VOCAB = 4096
    SPECIALS = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"]
    FIT_WINDOWS, FIT_LENGTH = 65536, 2048

    def __init__(self, d_model: int):
        super().__init__()
        self.PAD, self.UNK, self.MASK = 0, 1, 4
        self.embed = nn.Embedding(self.VOCAB, d_model)
        nn.init.normal_(self.embed.weight, std=0.02)
        self.head = BertLMHead(d_model, self.embed)
        self.mlm_probability = 0.15
        self.tok_json = None

    def fit(self, corpus) -> None:
        from tokenizers import Tokenizer as HFTokenizer, models, trainers
        lut = np.frombuffer(b"ACGTN", dtype=np.uint8)
        windows = corpus.sample(self.FIT_WINDOWS, self.FIT_LENGTH, seed=0)
        text = [lut[w].tobytes().decode() for w in windows]
        tk = HFTokenizer(models.BPE(unk_token="[UNK]"))
        trainer = trainers.BpeTrainer(vocab_size=self.VOCAB, special_tokens=self.SPECIALS,
                                      initial_alphabet=list("ACGT"), limit_alphabet=4,
                                      show_progress=False)
        tk.train_from_iterator(text, trainer=trainer, length=len(text))
        self.tok_json = tk.to_str()
        assert tk.get_vocab_size() <= self.VOCAB, tk.get_vocab_size()

    def _hf(self):
        tk = _TK_CACHE.get(self.tok_json)
        if tk is None:
            from tokenizers import Tokenizer as HFTokenizer
            tk = _TK_CACHE[self.tok_json] = HFTokenizer.from_str(self.tok_json)
        return tk

    def cpu_encode(self, nuc: np.ndarray, lengths: np.ndarray) -> dict:
        lut = np.frombuffer(b"ACGTN", dtype=np.uint8)
        B, L = nuc.shape
        encs = self._hf().encode_batch([lut[nuc[i, :lengths[i]]].tobytes().decode() for i in range(B)],
                                       add_special_tokens=False)
        T = max(len(e.ids) for e in encs)
        ids = np.full((B, T), self.PAD, dtype=np.int64)
        n2t = np.zeros((B, L), dtype=np.int64)
        tl = np.zeros(B, dtype=np.int64)
        for i, e in enumerate(encs):
            n = len(e.ids)
            ids[i, :n] = e.ids
            tl[i] = n
            off = np.asarray(e.offsets, dtype=np.int64)
            n2t[i, :lengths[i]] = np.repeat(np.arange(n), off[:, 1] - off[:, 0])
        return {"ids": ids, "n2t": n2t, "tok_len": tl}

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
        inp[rand] = torch.randint(self.VOCAB, ids.shape, device=ids.device)[rand]
        h = backbone(self.embed(inp), tl)
        sel = target != -100  # the LM head is evaluated on the masked positions only (same loss)
        logits = self.head(h[sel]).float()
        loss = F.cross_entropy(logits, target[sel])
        return loss, {"mlm": loss.detach(), "tok_per_nt": tl.float().mean() / nuc.shape[1]}

    def nucleotide_states(self, nuc, extra, backbone):
        h = backbone(self.embed(extra["ids"]), extra["tok_len"])
        idx = extra["n2t"][:, :, None].expand(-1, -1, h.shape[-1])
        return torch.gather(h, 1, idx)
