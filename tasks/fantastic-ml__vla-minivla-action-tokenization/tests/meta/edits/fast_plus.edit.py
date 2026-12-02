"""FAST+: the released universal DCT + BPE action tokenizer (no fitting).

PROVENANCE
  method : Pertsch et al., "FAST: Efficient Action Tokenization for Vision-Language-
           Action Models", arXiv:2501.09747, Sec. 5 ("FAST+, a universal robot action
           tokenizer"): the FAST pipeline (per-dimension DCT over time, scale-and-round,
           low-frequency-first flattening, BPE) with ONE BPE vocabulary trained on ~1M
           action chunks from many robots, meant to be used off the shelf.
  code   : physical-intelligence/fast
           processing_action_tokenizer.py (UniversalActionProcessor.__call__ / .decode),
           with the released processor_config.json (scale 10, vocab_size 2048,
           min_token -354) and tokenizer.json (sha256
           6507dd709287fd018882120c0071787f1f62bad9f180f1e8c5235bda1b71fa78), baked into
           the image at /data/minivla/fast_plus/tokenizer.json and loaded with
           tokenizers.Tokenizer.from_file. Encoding is __call__ verbatim: scipy dct
           norm="ortho" over time, np.around(coeff * 10), chr(max(coeff - min_token, 0)),
           BPE ids (the processor's PreTrainedTokenizerFast adds no special tokens, so its
           input_ids are the raw tokenizer's ids). The ids are identical to the released
           processor's.
  config : the released universal tokenizer, unchanged: codes = BPE ids in [0, 2048).
           V = 2304 holds them in every setting.
  length : variable, as released: the code string is the BPE id string, ended by the
           policy's end-of-turn token. The cap T = H * A is never reached in practice.
  departures, and nothing else:
           * decode of a malformed string: missing (highest-frequency) coefficients are
             zero-filled and extra ones dropped (the released decoder returns an all-zero
             chunk unless exactly H * A coefficients come back).
           * allowed_codes restricts the policy to the 2048 BPE ids.
           * (unused here) if V could not hold 2048 ids the arm would fall back to the FAST
             port (fast_dct_bpe); every setting of this task has V = 2304.
"""

_FILE = "minivla/taskkit/custom_action_tokenizer.py"

_CONTENT = '''\
import os

import numpy as np
from scipy.fft import dct, idct

from taskkit.atok_runtime import ActionChunkTokenizer, TokenizerSpec

FAST_PLUS_TOKENIZER = "/data/minivla/fast_plus/tokenizer.json"


class CustomActionTokenizer(ActionChunkTokenizer):
    """FAST+ (the released universal DCT + BPE tokenizer), a variable-length code string.

    When V cannot hold the universal 2048-token vocabulary, the FAST pipeline is fit on
    the training chunks instead (the fast_dct_bpe arm)."""

    SCALE = 10.0
    PLUS_VOCAB = 2048        # released processor_config.json: vocab_size
    PLUS_MIN_TOKEN = -354    # released processor_config.json: min_token
    PAPER_VOCAB = 1024       # fallback: FAST's per-dataset BPE vocabulary

    def __init__(self, spec: TokenizerSpec) -> None:
        super().__init__(spec)
        self.universal = spec.vocab_size >= self.PLUS_VOCAB
        self.bpe_vocab = self.PLUS_VOCAB if self.universal else min(self.PAPER_VOCAB, spec.vocab_size)
        self.min_token = self.PLUS_MIN_TOKEN if self.universal else 0
        self.bpe = None          # tokenizers.Tokenizer (picklable)

    def fit(self, chunks: np.ndarray) -> None:
        if self.universal:
            from tokenizers import Tokenizer

            self.bpe = Tokenizer.from_file(FAST_PLUS_TOKENIZER)
            assert self.bpe.get_vocab_size() == self.PLUS_VOCAB, self.bpe.get_vocab_size()
            return
        self._fit_fast(chunks)

    def _fit_fast(self, chunks: np.ndarray) -> None:
        """UniversalActionProcessor.fit, verbatim up to the vocabulary size (fast_dct_bpe)."""
        from tokenizers import ByteLevelBPETokenizer
        from tokenizers.trainers import BpeTrainer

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
