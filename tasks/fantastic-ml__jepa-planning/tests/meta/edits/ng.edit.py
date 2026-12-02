"""NG -- the Nevergrad planner of JEPA-WMs (Terver et al., TMLR 2026, arXiv:2512.24497; Table 11
"NG", DINO-WM: Push-T 47.6, Wall 25.3).

Port of ``NevergradPlanner`` (facebookresearch/jepa-wms @ 13cf1d9c,
evals/simu_env_planning/planning/planning/planner.py:53-209) with the paper's DINO-WM
configuration (configs/online_plan_evals/{pt,wall}/ng/*_ng_*_H6_nas6_ctxt2.yaml):
optimizer NGOpt (nevergrad 1.0.12, the image's pin), ``iterations`` J = 30,
``num_samples`` N = 300, budget J * N with ``num_workers = N``, parametrization
``ng.p.Array(shape=(plan_length, action_dim))`` without bounds (no ``max_norms`` in those
configs), and the reference's MetaModel -> DiagonalCMA replacement. Per iteration: N ``ask()``s,
ONE batched ``unroll`` of the N candidates, NaN/Inf costs replaced by 1e6, N ``tell()``s,
``provide_recommendation()``. Returns the recommendation's first ``num_act_stepped`` rows.

Plan length: ``plan_length = min(horizon, steps_left)``, the value the reference's ``plan()``
computes (planner.py:158-161) and every other planner of that file plans over. The reference
passes it to ``_get_optimizer`` but builds the parametrization with ``horizon`` rows
(planner.py:106; its bounds, when set, have ``plan_length`` rows), which is the same thing in
its own protocol, where ``steps_left`` is never below the horizon at a replan. Here it is (the
second plan of a 50-step episode has 4 of 6 steps left; Two Rooms replans every step with
fewer than 90 left from step 12 on), and a full-horizon plan would aim at a step the episode
never executes, so the parametrization has ``plan_length`` rows.

Two Rooms has no NG configuration in either codebase (EB-JEPA ships CEM and MPPI only), so
it runs the same class with that setting's harness budget (N 200, J 20, H 90), the rule the
GD arm follows. nevergrad's random state is drawn from numpy's global generator, which the
fixed harness seeds.

One deviation: the reference's per-iteration extra ``unroll`` of the current recommendation
(``predicted_best_encs_over_iterations``) feeds only its logging/visualisation and is
omitted -- it would also exceed the counted per-plan budget N * J * H by J * H steps.
"""

_FILE = "jepa-wms/custom_planner.py"

_CLASS = '''\
class CustomPlanner(Planner):
    """NG planner (JEPA-WMs NevergradPlanner, NGOpt)."""

    OPTIMIZER = "NGOpt"

    def __init__(self, unroll, action_dim, horizon, num_samples, n_iters,
                 num_act_stepped=1, action_bound=None, env_name="", **kwargs):
        super().__init__(unroll)
        self.action_dim = action_dim
        self.horizon = horizon
        self.num_samples = num_samples
        self.iterations = n_iters
        self.num_act_stepped = num_act_stepped
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def _build(self, name, parametrization):
        import nevergrad as ng
        return getattr(ng.optimizers, name)(parametrization=parametrization,
                                            budget=self.iterations * self.num_samples,
                                            num_workers=self.num_samples)

    def _get_optimizer(self, plan_length):
        import nevergrad as ng
        parametrization = ng.p.Array(shape=(plan_length, self.action_dim))
        optimizer = self._build(self.OPTIMIZER, parametrization)
        # reference: NGOpt's MetaModel choice is numerically unstable -> DiagonalCMA
        if hasattr(optimizer, "optim") and optimizer.optim.name == "MetaModel":
            optimizer = self._build("DiagonalCMA", parametrization)
        return optimizer

    @torch.no_grad()
    def plan(self, z_init, steps_left=None):
        plan_length = min(self.horizon, steps_left) if steps_left else self.horizon
        optimizer = self._get_optimizer(plan_length)
        dev = self.device
        for _ in range(self.iterations):
            candidates = [optimizer.ask() for _ in range(self.num_samples)]
            values = torch.from_numpy(np.array([c.value for c in candidates])).to(
                device=dev, dtype=torch.float32)
            loss = self.cost_function(values.permute(1, 0, 2), z_init)
            if torch.isnan(loss).any() or torch.isinf(loss).any():
                loss = torch.nan_to_num(loss, nan=1e6, posinf=1e6, neginf=-1e6)
            loss = loss.detach().float().cpu()
            for i, c in enumerate(candidates):
                optimizer.tell(c, loss[i].item())
            optimizer.provide_recommendation()
        best = optimizer.provide_recommendation().value
        actions = torch.tensor(best, device=dev, dtype=torch.float32)
        return PlanningResult(actions=actions[: self.num_act_stepped])
'''

OPS = [
    {"op": "replace", "file": _FILE, "start_line": 83, "end_line": 103, "content": _CLASS},
]
