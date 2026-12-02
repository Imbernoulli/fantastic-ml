"""`ea` -- WireMask-EA, the paper's proposed method.

Reference impl: @ 39ea1722
  (lines 41-73: `init_round` random guiding layouts kept-best, then swap-only
  hill-climbing on the best layout).
Paper: Shi, Xue, Song, Qian, "Macro Placement by Wire-Mask-Guided Black-Box
  Optimization", NeurIPS 2023, arXiv:2306.16844.

Method (faithful to EA_swap_only.py, expressed on the shared encoding): draw
`init_round` uniform-random guiding layouts and keep the best; then repeatedly
pick two macros at random, SWAP their two guiding coordinates in the current best
layout, decode, and accept the swap only if HPWL strictly improves (otherwise
revert).  A swap of macros a and b is exactly swapping entries (2a,2a+1) with
(2b,2b+1) of the encoding -- the same move EA_swap_only makes on
`place_record[node_a]/[node_b]`.

Constants are EA_swap_only.py's own: `init_round = 100` (its argparse default,
L14) random layouts, then swap moves until the budget is spent (`stop_round`
there is unbounded; the paper stops it by wall clock, here the shared
evaluation budget stops it).  The paper's fixed-evaluation comparison (Table 11,
arXiv:2306.16844v3) runs exactly this EA for 0.3k and 2k evaluations.  The EA is
a (1+1) hill-climber -- each move depends on the previous answer -- so it
evaluates one layout at a time, as upstream does; only the 100-layout random
initialisation is order-free and is sent as batches (same layouts, same order,
same accept rule; batching only saves wall time).
"""

_FILE = "wiremask-bbo/mlsplace/search_policy.py"

_CONTENT = '''# BASELINE: ea -- WireMask-EA (Shi et al., NeurIPS 2023), the paper's method.
#
# Random initialisation, then swap-only hill-climbing on the best layout: pick
# two macros, swap their guiding coordinates, keep the swap iff HPWL improves.


def search(ctx) -> None:
    init_round = min(100, int(ctx.budget))
    n = int(ctx.n_macros)

    best_x = None
    best_h = float("inf")
    try:
        done = 0
        while done < init_round:
            k = min(ctx.decode_workers, init_round - done)
            xs = [ctx.random_encoding() for _ in range(k)]
            for x, h in zip(xs, ctx.evaluate_batch(xs)):
                if h < best_h:
                    best_h = h
                    best_x = x.copy()
            done += k

        cur = best_x.copy() if best_x is not None else ctx.random_encoding()
        cur_h = best_h
        while ctx.remaining > 0:
            a, b = ctx.rng.choice(n, size=2, replace=False)
            nx = cur.copy()
            nx[2 * a], nx[2 * a + 1], nx[2 * b], nx[2 * b + 1] = \\
                cur[2 * b], cur[2 * b + 1], cur[2 * a], cur[2 * a + 1]
            h = ctx.evaluate(nx)
            if h < cur_h:
                cur = nx
                cur_h = h
    except BudgetExhausted:
        pass
'''

OPS = [
    {
        "op": "replace",
        "file": _FILE,
        "start_line": 39,
        "end_line": 53,
        "content": _CONTENT,
    },
]
