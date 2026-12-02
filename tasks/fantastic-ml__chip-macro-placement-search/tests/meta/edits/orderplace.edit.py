"""`orderplace` -- OrderPlace (placement-order selection by shared-probe proxy, then EA).

Paper: Shibing Mo, Jing Liu, Jianchu Xu, Ruilin Wu, "Order Matters: Unveiling the
  Hidden Impact of Macro Placement Sequences via Proxy-Guided LLM Evolution",
  ICML 2026, arXiv:2606.08904.
Reference impl: github.com/Explorermomo/OrderPlace @ 6cc23cb574d7d5dcef368fcccbce13c09d3ea8d9
  order_generator.py (the nine registered seed strategies,
  _register_builtin_generators L959-984), evaluate_unified.py
  (generate_initial_layouts / _random_guiding_single L219-296: shared guiding
  layouts with seeds base_seed + i; evaluate_generator L620-738: valid = HPWL <
  0.9 * my_inf, min over valid probes), evolutionary_search.py
  (Individual.fitness L130-134: min probe HPWL if valid ratio >= 0.5;
  Population.get_top_k L158-162; initialize_population L522-570;
  run_final_ea_optimization L1137-1225), EA_unified.py (run_ea_unified
  L46-179: random.seed(seed); init_round random guiding layouts kept-best; then
  swap two macros' guiding positions, keep iff HPWL strictly improves),
  run_evolution.py defaults (n_samples 30, base_seed 42, ea_init_round 100).

Method, on the task's fixed operator (every probe and EA step is one request,
counted against the shared budget):
  1. shared probes: 30 uniform-random integer guiding layouts, layout i drawn by
     random.Random(seed + i) exactly as _random_guiding_single (per macro
     randint(0, g-1) for x, then y);
  2. every registered seed strategy (area_desc, degree_desc, net_area_desc,
     area_degree_desc, degree_area_desc, spring_potential, field_potential,
     entropy, hamiltonian) decodes all 30 layouts: 270 requests.  Each one is
     written here as a "priority" rule over the oracle's per-macro features,
     the same key and tie-break as its order_generator.py class: the five
     sorts (generate_order: a sort of the macros, ties in iteration order)
     and the four dynamic ones (compute_priority + select_next over
     PlacementContext: conn = the shared-net count with the placed macros,
     open = the still-unplaced other pins, n_placed = len(placed_macros)).
     The four dynamic rules read which macros are placed, never where, so in
     a full decode their sequence is fixed by the netlist: every rule is sent
     with "static": True (the oracle computes the sequence once), which places
     the macros in the same sequence as re-evaluating it at every step;
  3. proxy fitness = min HPWL over the valid probes, a strategy needs a valid
     ratio >= 0.5; the best one (ties: registration order, the stable sort of
     get_top_k) is selected;
  4. EA_unified refinement under the selected order for the rest of the budget:
     random.Random(seed); 100 random guiding layouts (same draws as
     random_guiding_unified), keep the best; then repeatedly random.sample two
     macros, swap their guiding positions, decode under the order, keep iff the
     HPWL strictly improves.  The (1+1) loop is sequential as upstream; the
     probes and the 100 initial layouts are order-free and go in batches.

PROVENANCE: faithful to the released code except
  1. no LLM strategy generation (run_evolution's 3 generations x 4 proposals):
     the LLM writes Python that reads the netlist (connectivity, pins), which
     can run only inside the oracle that owns the netlist and the budget -- the
     task's measurement -- so it cannot be in the loop (INTEGRITY).  The arm is
     OrderPlace's procedure over its built-in strategy library (the paper's
     seed population);
  2. EA on the single best strategy (top_k_ea = 1) for the remaining budget
     (2000 - 270 - 100 swap rounds) instead of upstream's
     run_final_ea_optimization over the top 4 strategies (run_evolution.py
     --top_k_ea 4), each run_ea_unified with init_round 100 + stop_round 3000
     = 4 x 3100 = 12,400 decodes on top of the probes: the shared operator
     budget is the task's RQ;
  3. 30 probe layouts per strategy = run_evolution.py --n_samples default
     and the README command at the pinned commit; the paper's text states 50
     Monte Carlo samples; the pinned code's 30 are used;
  3b. the probe proxy is the oracle's cal_hpwl; evaluate_unified ranks by the
     greedy's accumulated wire-mask minima, which is cal_hpwl + 0.1 per macro
     (same ranking up to float rounding);
  4. OrderPlace's strategies break ties by iterating a set of macro-name
     strings (string-hash order, different per interpreter start); the rules
     here break ties in the fixed macro order; the random draws index macros in
     the fixed order (upstream: netlist-file order) -- same distribution;
  5. if no strategy reaches a valid ratio of 0.5 (upstream then runs no EA),
     the EA runs under the fixed order.
Checked: tests/test_chip_macro_order_equivalence.py (each strategy's
placement == OrderPlace's greedy_placer_unified with that generator, and each
rule below places the macros in the same sequence on every chip) and
the EA stage against run_ea_unified (same seed, same order -> same candidate
sequence).
"""

_FILE = "wiremask-bbo/mlsplace/search_policy.py"

_CONTENT = '''# BASELINE: orderplace -- OrderPlace (Mo et al., ICML 2026): choose the macro
# placement order by probing OrderPlace's strategy library on shared guiding
# layouts (min-HPWL proxy), then swap-only EA under the chosen order.


def search(ctx) -> None:
    import random
    n = int(ctx.n_macros)
    g = int(ctx.grid_num)
    # OrderPlace's nine registered seed strategies (_register_builtin_generators)
    # as priority rules: the oracle places next the remaining macro with the
    # lowest value
    spring = "where(conn > 0, -(10 * conn), -(degree * 10 + area * 0.0001))"
    first = "where(n_placed == 0, -degree * 100, %s)"
    strategies = (
        ("area_desc", {"expr": "-area", "static": True}),
        ("degree_desc", {"expr": "-degree", "static": True}),
        ("net_area_desc", {"expr": "-(degree * area)", "static": True}),
        ("area_degree_desc", {"expr": "-area", "then": ["-degree"], "static": True}),
        ("degree_area_desc", {"expr": "-degree", "then": ["-area"], "static": True}),
        ("spring_potential", {"expr": first % spring, "static": True}),
        ("field_potential", {"expr": first % "-(conn * 10) - degree * 5", "static": True}),
        ("entropy", {"expr": first % "-(where(open > 0, conn / (open + 1), conn) * degree)",
                     "static": True}),
        ("hamiltonian", {"expr": first % ("1000.0 / max(1, (%d - w_cells) * (%d - h_cells)"
                                          " - n_placed * w_cells * h_cells) + %s" % (g, g, spring)),
                         "static": True}),
    )
    n_samples = 30         # run_evolution.py --n_samples
    min_valid = 0.5        # Individual.fitness
    init_round = 100       # run_evolution.py --ea_init_round
    my_inf = 999999999999

    def guide(rnd):
        # _random_guiding_single / random_guiding_unified
        x = np.empty(2 * n)
        for i in range(n):
            x[2 * i] = rnd.randint(0, g - 1)
            x[2 * i + 1] = rnd.randint(0, g - 1)
        return x

    def batch(xs, order):
        out = []
        k = max(1, ctx.decode_workers)
        for s in range(0, len(xs), k):
            out += ctx.evaluate_batch(xs[s:s + k], order=order)
        return out

    try:
        layouts = [guide(random.Random(ctx.seed + i)) for i in range(n_samples)]
        order, chosen, best_fit = None, None, float("inf")
        for name, rule in strategies:
            spec = dict(rule, name="priority")
            hs = batch(layouts, spec)
            valid = [h for h in hs if h < my_inf * 0.9]
            if len(valid) / len(hs) >= min_valid and min(valid) < best_fit:
                order, chosen, best_fit = spec, name, min(valid)

        print("orderplace: selected order %s (probe min %.6g)" % (chosen, best_fit))
        rnd = random.Random(ctx.seed)          # run_ea_unified: random.seed(seed)
        init = [guide(rnd) for _ in range(init_round)]
        best_h, cur = float(my_inf), None
        for x, h in zip(init, batch(init, order)):
            if h < best_h:
                best_h, cur = h, x
        if cur is None:
            cur = init[0]
        cur = cur.copy()
        while ctx.remaining > 0:
            a, b = rnd.sample(range(n), 2)
            nx = cur.copy()
            nx[2 * a], nx[2 * a + 1], nx[2 * b], nx[2 * b + 1] = \\
                cur[2 * b], cur[2 * b + 1], cur[2 * a], cur[2 * a + 1]
            h = ctx.evaluate(nx, order=order)
            if h < best_h:
                cur, best_h = nx, h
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
