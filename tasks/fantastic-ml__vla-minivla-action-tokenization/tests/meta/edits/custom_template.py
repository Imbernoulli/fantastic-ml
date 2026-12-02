"""Editable action tokenizer for vla-minivla-action-tokenization.

Implement ``CustomActionTokenizer`` (a subclass of ``ActionChunkTokenizer``, see
``taskkit/atok_runtime.py``). ``self.spec`` carries the fixed setting:

    spec.horizon          H  actions per chunk
    spec.action_dim       A  = 7 (six end-effector deltas in [-1, 1], gripper in {0, 1})
    spec.token_budget     T  at most T codes per chunk (at least 1)
    spec.vocab_size       V  every code is an integer in [0, V)
    spec.execute_horizon  K  actions of each decoded chunk executed before the next query

``fit(chunks)`` is called once per run on every training chunk, ``(N, H, A)``
float32; it may use the GPU and must finish within the fitting time limit. The
fitted object is pickled and used unchanged for training and evaluation.
``encode``: one ``(H, A)`` chunk -> 1..T codes; ``decode``: ANY 1..T codes -> chunk.
Optional ``allowed_codes(position, prefix)`` masks what the policy may emit at each
decoding position: a (V,) mask over codes, or (V + 1,) with a last entry saying
whether the code string may end there (default None: anything, ending allowed
after the first code). Keep the class name; the rest is editable.
"""

import numpy as np

from taskkit.atok_runtime import ActionChunkTokenizer, TokenizerSpec


class CustomActionTokenizer(ActionChunkTokenizer):
    """Per-dimension uniform binning of every action of the chunk (OpenVLA / OpenVLA-OFT).

    Kim et al., "OpenVLA", arXiv:2406.09246, Sec. 3.2: each action dimension is
    discretised into 256 uniform bins over the normalised range, one code per
    dimension. OpenVLA-OFT (Kim et al., arXiv:2502.19645, Sec. 4) predicts a chunk by
    binning every action of it the same way, H * A codes in time-major order. The bins
    are a verbatim port of openvla-mini's ``ActionTokenizer``
    (prismatic/vla/action_tokenizer.py:21-93): ``np.linspace(-1, 1, 256)`` edges,
    ``np.digitize``, decoding to bin centres with the last index clipped. The string
    always has H * A codes in [0, 256) (``allowed_codes``); a shorter one is completed
    by repeating its last complete action.
    """

    N_BINS = 256

    def __init__(self, spec: TokenizerSpec) -> None:
        super().__init__(spec)
        self.bins = np.linspace(-1.0, 1.0, self.N_BINS)
        self.bin_centers = (self.bins[:-1] + self.bins[1:]) / 2.0
        self.length = spec.horizon * spec.action_dim

    def fit(self, chunks: np.ndarray) -> None:
        return None   # uniform bins need no fitting

    def encode(self, chunk: np.ndarray) -> np.ndarray:
        digitized = np.digitize(np.clip(chunk, -1.0, 1.0), self.bins)   # in [1, 256]
        return (digitized - 1).reshape(-1).astype(np.int64)[: self.spec.token_budget]

    def decode(self, codes: np.ndarray) -> np.ndarray:
        H, A = self.spec.horizon, self.spec.action_dim
        idx = np.clip(np.asarray(codes, dtype=np.int64)[: H * A], 0, self.bin_centers.shape[0] - 1)
        n_full = max(len(idx) // A, 1)
        if len(idx) < A:
            idx = np.concatenate([idx, np.full(A - len(idx), self.N_BINS // 2)])
        actions = self.bin_centers[idx[: n_full * A]].reshape(n_full, A)
        return np.concatenate([actions, np.repeat(actions[-1:], H - n_full, axis=0)], axis=0)

    def allowed_codes(self, position: int, prefix: np.ndarray) -> np.ndarray:
        mask = np.zeros(self.spec.vocab_size + 1, dtype=bool)
        if position < self.length:
            mask[: self.N_BINS] = True
        else:
            mask[-1] = True
        return mask
