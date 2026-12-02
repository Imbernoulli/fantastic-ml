"""FAST: DCT + byte-pair encoding of the chunk, fit on the training actions.

PROVENANCE
  method : Pertsch et al., "FAST: Efficient Action Tokenization for Vision-Language-
           Action Models", arXiv:2501.09747, Sec. 4: per-dimension DCT over time,
           scale-and-round, flatten low-frequency-first (all dimensions of frequency 0,
           then frequency 1, ...), then BPE over the resulting integer string.
  code   : physical-intelligence/fast, processing_action_tokenizer.py
           (UniversalActionProcessor.__call__ / .decode / .fit) -- ported verbatim:
           scipy dct/idct norm="ortho", np.around(coeff * scale), chr(coeff -
           min_token), tokenizers ByteLevelBPETokenizer trained with
           BpeTrainer(min_frequency=2, initial_alphabet = the full coefficient range,
           max_token_length=10000) through its inner tokenizer.
  config : scale = 10 (the paper's and the released processor's default); BPE
           vocabulary = the paper's 1024 (Sec. 4, the per-dataset FAST tokenizers). The BPE
           is fit on ALL of this task's training chunks (every chunk of the train split the
           VLA trains on), as the paper fits FAST per dataset. Token ids are identical to
           UniversalActionProcessor.fit(...)(chunk) at the same vocabulary.
  length : FAST is variable-length and so is this port: the code string is the BPE id
           string, ended by the policy's end-of-turn token (as pi0-FAST ends its action
           string). The setting's cap T = H * A is never reached in practice (a FAST
           string is far shorter than H * A); a longer one would be cut to T, dropping the
           highest frequencies.
  departures, and nothing else:
           * decode of a malformed string: the released decoder returns an all-zero chunk
             whenever the coefficient count is not exactly H * A; here the missing
             (highest-frequency) coefficients are zero-filled and extra ones dropped before
             the inverse DCT.
           * allowed_codes restricts the policy to the BPE vocabulary's ids (the string may
             end after any of them); the released pi0-FAST decodes over the full vocabulary
             and discards non-action tokens.
           * TOKENIZERS_PARALLELISM is set to "true" for the BPE fit only (the harness
             exports "false" for the training stage; the trainer is the same, it only
             runs on more threads), and restored afterwards.
"""

_FILE = "minivla/taskkit/custom_action_tokenizer.py"

_CONTENT = '''\
import os

import numpy as np
from scipy.fft import dct, idct

from taskkit.atok_runtime import ActionChunkTokenizer, TokenizerSpec


class CustomActionTokenizer(ActionChunkTokenizer):
    """FAST (DCT + BPE), a variable-length code string."""

    SCALE = 10.0
    PAPER_VOCAB = 1024     # FAST's per-dataset BPE vocabulary (arXiv:2501.09747, Sec. 4)

    def __init__(self, spec: TokenizerSpec) -> None:
        super().__init__(spec)
        self.bpe_vocab = min(self.PAPER_VOCAB, spec.vocab_size)
        self.min_token = 0
        self.bpe = None          # tokenizers.Tokenizer (picklable)

    def fit(self, chunks: np.ndarray) -> None:
        from tokenizers import ByteLevelBPETokenizer
        from tokenizers.trainers import BpeTrainer

        # UniversalActionProcessor.fit, verbatim up to the vocabulary size (the per-chunk
        # dct(a, axis=0).flatten() is computed for all chunks at once; same values, same order).
        # In the chunks' own precision (float32 here), as the released code computes it: with
        # H = 16 the gripper's DC coefficient (n_open / 4) * 10 sits exactly on .5 ties, so a
        # float64 DCT would round some of them the other way.
        x = np.asarray(chunks)
        dct_tokens = dct(x, axis=1, norm="ortho").reshape(len(x), -1)
        allq = np.around(dct_tokens * self.SCALE)
        max_token, min_token = int(allq.max()), int(allq.min())
        del allq
        assert max_token - min_token <= self.bpe_vocab, (max_token, min_token, self.bpe_vocab)
        self.min_token = min_token

        def _token_iter():
            for tokens in dct_tokens:
                rounded = (np.around(tokens * self.SCALE) - min_token).astype(int)
                yield "".join(map(chr, rounded))

        bpe = ByteLevelBPETokenizer()
        alphabet = [chr(i) for i in range(max_token - min_token + 1)]
        trainer = BpeTrainer(vocab_size=self.bpe_vocab, min_frequency=2, show_progress=False,
                             special_tokens=[], initial_alphabet=alphabet, max_token_length=10000)
        prev = os.environ.get("TOKENIZERS_PARALLELISM")
        os.environ["TOKENIZERS_PARALLELISM"] = "true"   # let the Rust trainer use its threads
        try:
            bpe._tokenizer.train_from_iterator(_token_iter(), trainer=trainer)
        finally:
            if prev is None:
                os.environ.pop("TOKENIZERS_PARALLELISM", None)
            else:
                os.environ["TOKENIZERS_PARALLELISM"] = prev
        self.bpe = bpe._tokenizer
        assert self.bpe.get_vocab_size() <= self.bpe_vocab, self.bpe.get_vocab_size()

    def _bpe_ids(self, chunk: np.ndarray) -> list:
        coeff = np.around(dct(np.asarray(chunk), axis=0, norm="ortho") * self.SCALE)
        s = "".join(map(chr, np.maximum(coeff.flatten() - self.min_token, 0).astype(int)))
        return self.bpe.encode(s).ids

    def encode(self, chunk: np.ndarray) -> np.ndarray:
        ids = self._bpe_ids(chunk)[: self.spec.token_budget]
        return np.asarray(ids if ids else [0], dtype=np.int64)

    def decode(self, codes: np.ndarray) -> np.ndarray:
        H, A = self.spec.horizon, self.spec.action_dim
        n_vocab = self.bpe.get_vocab_size()
        ids = [int(min(max(c, 0), n_vocab - 1)) for c in np.asarray(codes, dtype=np.int64).tolist()]
        coeff = np.zeros(H * A, dtype=np.float64)
        if ids:
            text = self.bpe.decode(ids)
            vals = np.array(list(map(ord, text)), dtype=np.float64)[: H * A] + self.min_token
            coeff[: len(vals)] = vals
        return idct(coeff.reshape(H, A) / self.SCALE, axis=0, norm="ortho")

    def allowed_codes(self, position: int, prefix: np.ndarray) -> np.ndarray:
        # Only the BPE vocabulary's ids; the string may end after any of them (FAST is variable-length).
        mask = np.zeros(self.spec.vocab_size + 1, dtype=bool)
        mask[: self.bpe.get_vocab_size()] = True
        mask[-1] = True
        return mask
'''

OPS = [{"op": "replace", "file": _FILE, "start_line": 22, "end_line": 71, "content": _CONTENT}]
