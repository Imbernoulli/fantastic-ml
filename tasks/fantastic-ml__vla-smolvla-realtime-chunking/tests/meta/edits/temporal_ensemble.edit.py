"""Baseline: ACT temporal ensembling (Zhao et al. 2023, arXiv:2304.13705, Alg. 2).

Port of lerobot `policies/act/modeling_act.py:169-260` (`ACTTemporalEnsembler`):
for every row the executed action is the weighted average of the predictions
every live chunk made for that row, `w_i = exp(-m * i)` with `w_0` on the OLDEST
prediction, normalised; `m = 0.01` (ACT's value, lerobot's default
`temporal_ensemble_coeff`). This is the TE arm Real-Time Chunking Sec. 5
compares against ("averages of valid actions are not necessarily valid").
Applied at the query cadence the harness fixes: the rule keeps every RAW chunk
it sampled (not the ensembled outputs, so no prediction is counted twice) and
ensembles them into the returned chunk.
"""
OPS = [
    {
        "op": "replace",
        "file": "lerobot/src/lerobot/policies/smolvla/taskrt_custom.py",
        "start_line": 60,
        "end_line": 70,
        "content": '''TEMPORAL_ENSEMBLE_COEFF = 0.01   # ACT's m; w_i = exp(-m i), i = 0 on the oldest prediction


class ChunkTransitionRule:
    """ACT temporal ensembling over every live raw chunk."""

    def reset(self, batch_size: int, task: str) -> None:
        self._raw = []   # list of (query_step, raw chunk (B, H, A)), oldest first

    def plan(self, ctx) -> Tensor:
        s = ctx.sampler
        fresh = s.euler(s.noise())
        H = fresh.shape[1]
        q = int(ctx.step)
        if ctx.first:
            self._raw = []
        # forget chunks that no longer predict any row at or after the query time
        self._raw = [(b, c) for (b, c) in self._raw if b + H > q]
        self._raw.append((q, fresh))
        out = torch.zeros_like(fresh)
        wsum = torch.zeros((1, H, 1), dtype=fresh.dtype, device=fresh.device)
        rows = torch.arange(H, device=fresh.device)
        # per row, predictions ordered oldest first get weights exp(-m * 0), exp(-m * 1), ...
        order = torch.zeros(H, dtype=torch.long, device=fresh.device)
        for b, c in self._raw:          # oldest first
            src = rows + (q - b)        # row of chunk `c` that predicts absolute time q + row
            valid = src < H
            w = torch.exp(-TEMPORAL_ENSEMBLE_COEFF * order.to(fresh.dtype)) * valid.to(fresh.dtype)
            out[:, valid] += w[valid][None, :, None] * c[:, src[valid]]
            wsum[:, valid] += w[valid][None, :, None]
            order += valid.long()
        return out / wsum.clamp_min(1e-12)
''',
    },
]
