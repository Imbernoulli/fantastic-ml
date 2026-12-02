"""DNA tokenizer / segmentation module -- the method under study (EDITABLE below the marker).

The harness pretrains a fixed backbone (``dnatok.backbone``, a Caduceus-style bidirectional
Mamba, or ``dnatok.backbone_transformer``; width 256) on hg38 and then evaluates the pretrained model on
downstream genomic tasks. Everything about how DNA becomes the backbone's input sequence --
and how the backbone's output becomes per-nucleotide representations again -- lives in the
``Tokenizer`` class below. That includes the vocabulary (static or learned), the embedding
table, any segmentation / chunking network trained jointly with the backbone, the masking
scheme and prediction targets of the pretraining objective, and the mapping back to
nucleotide resolution.

Interface (called by the fixed harness ``dnatok/train.py``):

  Tokenizer(d_model: int)            d_model = 256, the backbone width.
  fit(corpus) -> None                optional, once, before pretraining (CPU). ``corpus`` is a
                                     ``dnatok.data.TrainCorpus``: ``corpus.sample(n, length,
                                     seed)`` returns uint8 windows from the TRAIN split only
                                     (at most 2^30 nucleotides in total). Use it to learn a
                                     static vocabulary (e.g. BPE merges).
  cpu_encode(nuc, lengths) -> dict   optional, runs in DataLoader worker processes on every
                                     batch (numpy uint8 (B, L), int64 (B,)); return a dict of
                                     numpy arrays that is moved to the GPU and handed back as
                                     ``extra``. Use it for string-level tokenization.
  pretrain_loss(nuc, extra, backbone) -> (loss, stats)
                                     one pretraining step's scalar loss (and a dict of floats
                                     to log). ``nuc`` is a cuda int64 (B, L) window batch.
  nucleotide_states(nuc, extra, backbone) -> (B, L, d_model) float
                                     per-nucleotide representations of an unmasked batch,
                                     used by every downstream task (sequence classification
                                     mean-pools them; nucleotide-resolution tasks read them
                                     position by position through a fixed head).

Nucleotide codes: A=0 C=1 G=2 T=3 N=4. Every batch the harness passes has rows of equal
length L (no padding at the nucleotide level). ``backbone(x, lengths=None)`` takes (B, T,
256) embeddings and returns (B, T, 256); pass ``lengths`` (B,) when your token rows have
different valid lengths (right-padded) -- the backbone then never mixes padding into a real
position. Call the backbone once per step: the harness meters the tokens it processes.

Fixed by the harness: the backbone, the data stream and its nucleotide budget, the optimizer
and schedule (all parameters are trained jointly with the backbone; an optional
``param_groups()`` sets lr_mult / weight decay of the Tokenizer's OWN tensors, see train.py),
the compute budget, the downstream protocols and heads, and a cap on the parameter count.
"""
# ===================== EDITABLE REGION: everything below this line =====================
import math

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn


class Tokenizer(nn.Module):
    """Single-nucleotide (character) tokenization with masked-language-model pretraining.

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
