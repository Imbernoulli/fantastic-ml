"""Declared null: delay-unaware switch. Executes the fresh chunk from its row 0
on arrival, i.e. replays the `d` actions that were meant for the steps that
already elapsed during inference (the mistake RTC Sec. 3 names; not a method).
Expressed in this interface by shifting the fresh chunk down by `d` rows so the
executed rows d..s-1 are the fresh rows 0..s-d-1; the vacated tail holds the
last real row.
"""
OPS = [
    {
        "op": "replace",
        "file": "lerobot/src/lerobot/policies/smolvla/taskrt_custom.py",
        "start_line": 60,
        "end_line": 70,
        "content": '''class ChunkTransitionRule:
    """Null: replay the fresh chunk from row 0 as if no time had passed."""

    def reset(self, batch_size: int, task: str) -> None:
        pass

    def plan(self, ctx) -> Tensor:
        s = ctx.sampler
        fresh = s.euler(s.noise())
        d = int(ctx.delay)
        if ctx.first or d == 0:
            return fresh
        out = torch.empty_like(fresh)
        out[:, :d] = fresh[:, :d]                 # never executed
        out[:, d:] = fresh[:, : fresh.shape[1] - d]
        return out
''',
    },
]
