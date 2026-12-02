"""Baseline: PAINT -- Prefix-Anchored INiTial noise (Ho et al., "Start Right, Arrive
Right: Asynchronous Execution via Initial Noise Selection", arXiv:2606.19774, CoRL 2026).

Provenance: the authors' repository `htrbao/paint-action-chunking@3ad13f16` carries the
paper (`docs/paper/PAINT.pdf`) and the project page but no code, so this is a port of
the paper's Algorithm 1 (PAINT-Euler, the variant evaluated with Euler flow policies;
~3N model evaluations, paper Table 4), line for line:
  1. x0_free ~ N(0, I)                                     (one seeded noise draw)
  2. x1_naive = pi(x0_free, o_t)                            (N forward calls)
  3. x1_target = [A_prev^{s:s+d-1}, x1_naive[d:]]           (the committed rows grafted in)
  4. backward-Euler inversion from tau = 1 down to 1/N:
     x_tau <- x_tau - (1/N) v(x_tau, tau)                   (N forward calls, no gradients)
  5. x0* = [x0_inv[:d], x0_free[d:]]                        (re-painting: inverted prefix,
                                                             original free noise for the tail)
  6. A_t = pi(x0*, o_t)                                     (N forward calls)
written in lerobot's time convention (time 1 = noise -> 0 = actions, v = noise - actions):
PAINT's tau = 1 - time and v_PAINT = -v, so the inversion step from action time 0 upward is
x <- x + (1/N) v(x, time) at time = 0, 1/N, ..., 1 - 1/N. N = the policy's own 10 steps.
The first chunk of an episode (nothing committed) is the plain sample, as in every arm.
Faithful to Algorithm 1; no hyperparameters beyond N exist. 3N = 30 forward-equivalents.
"""
OPS = [
    {
        "op": "replace",
        "file": "lerobot/src/lerobot/policies/smolvla/taskrt_custom.py",
        "start_line": 60,
        "end_line": 70,
        "content": '''class ChunkTransitionRule:
    """PAINT (arXiv:2606.19774, Algorithm 1, PAINT-Euler): choose the initial noise whose
    UNMODIFIED flow reproduces the committed prefix -- naive pass, graft the committed rows,
    backward-Euler inversion, re-paint (inverted prefix noise + original free noise), final pass."""

    def reset(self, batch_size: int, task: str) -> None:
        pass

    def plan(self, ctx) -> Tensor:
        s = ctx.sampler
        x0_free = s.noise()
        x1_naive = s.euler(x0_free)                          # Alg. 1 line 2: N calls
        d = int(ctx.delay)
        if ctx.first or d == 0:
            return x1_naive
        target = x1_naive.clone()                            # line 3: graft the committed prefix
        target[:, :d] = ctx.prev_chunk[:, :d].to(target)
        x = target
        for step in range(s.num_steps):                      # lines 4-7: backward Euler, N calls
            time = step / s.num_steps                        # tau = 1 - time: 1, 1 - 1/N, ..., 1/N
            x = x + (1.0 / s.num_steps) * s.velocity(x, time)
        x0 = x0_free.clone()                                 # line 8: re-paint
        x0[:, :d] = x[:, :d]
        return s.euler(x0)                                   # line 9: N calls
''',
    },
]
