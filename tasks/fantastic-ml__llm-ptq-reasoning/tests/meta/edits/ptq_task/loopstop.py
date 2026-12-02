"""Evaluation rule: a sample caught in an exact repetition loop is stopped (read-only).

A sample whose last WINDOW generated tokens are exactly periodic with a period of at most
MAX_PERIOD tokens (so the same cycle has repeated at least WINDOW / MAX_PERIOD times
verbatim) is ended at that point with its end-of-sequence token and graded as written.
A sample caught inside its thinking never closes it, so it scores 0 -- the score it
would get after running on to the generation limit, without spending the compute; a
sample caught after its thinking closed is graded on the answer written up to that
point. The rule is part of the fixed evaluation and applies identically to every
checkpoint, including the BF16 reference.

Implemented as a vLLM (model runner V2) logits processor; a request opts in with
SamplingParams(extra_args={"loop_stop_eos": <eos token id>}).
"""
from __future__ import annotations

import numpy as np
import torch

from vllm.v1.worker.gpu.sample.logits_processor import LogitsProcessor

WINDOW = 4096
MAX_PERIOD = 512
CHECK_EVERY = 64


def is_looping(tokens) -> bool:
    """Reference (host) version of the check, on a list of generated token ids."""
    n = len(tokens)
    if n < WINDOW + MAX_PERIOD:
        return False
    a = np.asarray(tokens[n - WINDOW - MAX_PERIOD:], dtype=np.int64)
    tail = a[MAX_PERIOD:]
    return any(np.array_equal(tail, a[MAX_PERIOD - p: MAX_PERIOD - p + WINDOW])
               for p in range(1, MAX_PERIOD + 1))


def _is_looping_gpu(a: torch.Tensor) -> bool:
    """a: the last WINDOW + MAX_PERIOD generated tokens (1-D, on device)."""
    tail = a[MAX_PERIOD:]
    # shifted[p - 1] = a[MAX_PERIOD - p : MAX_PERIOD - p + WINDOW], p = 1..MAX_PERIOD
    win = a.unfold(0, WINDOW, 1)[:MAX_PERIOD]          # rows start at 0..MAX_PERIOD-1
    eq = (win == tail.unsqueeze(0)).all(dim=1)          # row s <-> period MAX_PERIOD - s
    return bool(eq.any().item())


class LoopStop(LogitsProcessor):
    """vLLM model-runner-V2 logits processor implementing the rule above."""

    def __init__(self, vllm_config, req_states):
        self.rs = req_states
        self.eos: dict[int, int] = {}
        self.stopped: set[int] = set()
        self.step = 0

    @classmethod
    def validate_params(cls, sampling_params) -> None:
        return None

    def add_request(self, req_idx: int, sampling_params) -> bool:
        self.stopped.discard(req_idx)
        eos = (getattr(sampling_params, "extra_args", None) or {}).get("loop_stop_eos")
        if eos is None:
            self.eos.pop(req_idx, None)
            return False
        self.eos[req_idx] = int(eos)
        return True

    def apply(self, logits: torch.Tensor, ctx) -> torch.Tensor:
        self.step += 1
        if self.step % CHECK_EVERY == 0 and self.eos:
            toks = self.rs.all_token_ids.gpu
            plen = self.rs.prompt_len.np
            for b, slot in enumerate(ctx.idx_mapping_np.tolist()):
                if slot not in self.eos or slot in self.stopped:
                    continue
                total = int(ctx.seq_lens_upper_bound_np[b]) - 1   # committed tokens (safe side)
                if total - int(plen[slot]) < WINDOW + MAX_PERIOD:
                    continue
                if _is_looping_gpu(toks[slot, total - WINDOW - MAX_PERIOD: total]):
                    self.stopped.add(slot)
        if self.stopped:
            rows = ctx.expanded_idx_mapping.tolist()
            for r, slot in enumerate(rows):
                if slot in self.stopped and slot in self.eos:
                    logits[r].fill_(float("-inf"))
                    logits[r, self.eos[slot]] = 0.0
        return logits
