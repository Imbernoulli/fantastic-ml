import math

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn


class Tokenizer(nn.Module):
    """DECLARED NULL -- no pretraining. Single-nucleotide tokens exactly as ``default``, but the
    pretraining step contributes nothing: ``pretrain_loss`` returns a constant zero that
    depends on no parameter (no gradient reaches any parameter, so AdamW leaves every one --
    weight decay included -- untouched) and never calls the backbone. Downstream tasks then start from the randomly initialised backbone. It asks
    whether the pretrained representation -- the thing a tokenizer shapes -- matters at all.

    Single-nucleotide (character) tokenization with masked-language-model pretraining.

    Caduceus-PH / HyenaDNA character tokenizer (kuleshov-group/caduceus@0060a6d8
    ``src/dataloaders/datasets/hg38_char_tokenizer.py`` + ``src/dataloaders/utils/mlm.py``):
    vocabulary [CLS]=0 [SEP]=1 [BOS]=2 [MASK]=3 [PAD]=4 [RESERVED]=5 [UNK]=6 A=7 C=8 G=9
    T=10 N=11 (padded to 16 rows), MLM with probability 0.15 (80% [MASK], 10% a random id of
    the 12-token vocabulary, 10% unchanged), cross-entropy on the masked positions, LM head
    tied to the embedding table (Caduceus ``CaduceusForMaskedLM``).
    """

    VOCAB = 12
    MASK, PAD = 3, 4
    OFFSET = 7  # nucleotide code c -> token id c + 7

    def __init__(self, d_model: int):
        super().__init__()
        self.d_model = d_model
        self.embed = nn.Embedding(16, d_model)
        nn.init.normal_(self.embed.weight, std=0.02)
        self.mlm_probability = 0.15

    def fit(self, corpus) -> None:
        return None

    def cpu_encode(self, nuc: np.ndarray, lengths: np.ndarray) -> dict:
        return {}

    def _ids(self, nuc: torch.Tensor) -> torch.Tensor:
        return nuc + self.OFFSET

    def pretrain_loss(self, nuc, extra, backbone):
        zero = torch.zeros((), device=nuc.device, requires_grad=True)
        return zero, {"mlm": zero.detach()}

    def _unused_mlm(self, nuc, extra, backbone):
        ids = self._ids(nuc)
        target = ids.clone()
        masked = torch.rand(ids.shape, device=ids.device) < self.mlm_probability
        target[~masked] = self.PAD
        inp = ids.clone()
        replaced = (torch.rand(ids.shape, device=ids.device) < 0.8) & masked
        inp[replaced] = self.MASK
        rand = (torch.rand(ids.shape, device=ids.device) < 0.5) & masked & ~replaced
        inp[rand] = torch.randint(self.VOCAB, ids.shape, device=ids.device)[rand]
        h = backbone(self.embed(inp))
        logits = F.linear(h, self.embed.weight).float()
        loss = F.cross_entropy(logits.view(-1, logits.shape[-1]), target.view(-1), ignore_index=self.PAD)
        return loss, {"mlm": loss.detach()}

    def nucleotide_states(self, nuc, extra, backbone):
        return backbone(self.embed(self._ids(nuc)))
