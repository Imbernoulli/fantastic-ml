"""Baseline `dc4gs`: DC4GS -- Directional Consistency-Driven Adaptive Density
Control for 3D Gaussian Splatting (Jeong et al., NeurIPS 2025, arXiv:2510.26921).

Port of the official implementation, cgskku/dc4gs@beea7003 (`train-dcc.py`,
`scene/dcc_gaussian_model.py`, `utils/general_utils.py:find_optimal_x_polynomial`,
the `diff-gaussian-rasterization-dcc` backward), run as its released scripts run
it (`scripts/dc4gs/*`: defaults + `--without_bound`), i.e. the paper's
"AbsGS+DC4GS" configuration:

* statistics every step before 15000 (per visible Gaussian): the view-space
  gradient norm (clone criterion), and the absolute (AbsGS) gradient norm
  weighted by the directional inconsistency 1 - |mean unit per-pixel gradient|
  (split criterion); for five points along the projected longest axis (-2, -1,
  0, +1, +2 sigma) the same inconsistency-weighted absolute gradient of the
  pixels on each side of the point. The per-pixel unit-gradient sums are the
  task's fixed stats kernel (`info["dcc"]`, `info["dcc_split"]`), copies of what
  the official CUDA backward accumulates into `dcc.grad` / `split_samples.grad`.
  As in the official code those two sums keep accumulating over the steps of a
  densification interval (they are gradients of parameters no optimizer zeroes;
  they restart when densification rebuilds them);
* every 100 steps in (500, 15000): clone if mean gradient >= 2e-4 and max scale
  <= 0.001 x scene extent; split if the weighted absolute gradient >= 4e-4 and
  max scale > 0.001 x extent -- at the split point x* in (1/12, 11/12) that
  minimises a degree-4 polynomial fitted through the five per-point scores
  (1000-point grid plus the samples), into two children along the longest axis:
  centres at -3 sigma (1 - x*) and +3 sigma x*, longest scale sigma x* and
  sigma (1 - x*), opacities o x* and o (1 - x*); then the 3DGS prune (opacity <
  0.005, after step 3000 also max scale > 0.1 x extent);
* opacities clamped to 0.8 every 500 steps and reset to 0.01 every 3000 steps
  (before 15000).

Faithful to the official code. The statistics and the structure update run
where the official loop runs them: after the backward pass and before the
optimizer step (`step_pre_optimizer`), at the official iteration numbers
(iteration = step + 1); parameters replaced there carry no gradient, so that
step's optimizer update skips them, as in the official code. The renderer is the
task's (gsplat).
The screen-space prune (`max_radii2D > 20`) is inert in the official code (the
radii are re-zeroed by `densification_postfix` before the prune reads them) and
is omitted. No Gaussian budget is used by the method.
"""

_FILE = "gsplat/custom_strategy.py"

_DC4GS = '''@dataclass
class CustomStrategy(Strategy):
    """DC4GS (Jeong et al., NeurIPS 2025) on AbsGS: split only Gaussians whose
    per-pixel positional gradients disagree in direction, at the point along the
    longest axis where the directional inconsistency is lowest."""

    init_opa: float = 0.1
    init_scale: float = 1.0
    opacity_reg: float = 0.0
    scale_reg: float = 0.0

    grow_grad2d: float = 0.0002
    grow_grad2d_abs: float = 0.0004
    percent_dense: float = 0.001
    prune_opa: float = 0.005
    prune_scale3d: float = 0.1
    refine_start_iter: int = 500
    refine_stop_iter: int = 15_000
    refine_every: int = 100
    reset_every: int = 3000
    reduce_every: int = 500
    reduce_opacity: float = 0.8

    def initialize_state(self, scene_scale: float = 1.0) -> Dict[str, Any]:
        return {"grad2d": None, "abs_w": None, "count": None, "split_acc": None,
                "dcc_cum": None, "split_cum": None, "scene_scale": scene_scale}

    def check_sanity(self, params, optimizers):
        super().check_sanity(params, optimizers)
        for key in ["means", "scales", "quats", "opacities"]:
            assert key in params, f"{key} is required in params but missing."

    def want_dcc_stats(self, step):
        return step < self.refine_stop_iter

    def step_pre_backward(self, params, optimizers, state, step, info):
        info["means2d"].retain_grad()

    def _zero(self, state, n, dev):
        state["grad2d"] = torch.zeros(n, device=dev)
        state["abs_w"] = torch.zeros(n, device=dev)
        state["count"] = torch.zeros(n, device=dev)
        state["split_acc"] = torch.zeros(n, 10, device=dev)
        state["dcc_cum"] = torch.zeros(n, 3, device=dev)
        state["split_cum"] = torch.zeros(n, 10, 5, device=dev)

    def step_post_backward(self, params, optimizers, state, step, info, packed=False):
        pass   # statistics and structure updates run in step_pre_optimizer, as in the official loop

    @torch.no_grad()
    def step_pre_optimizer(self, params, optimizers, state, step, info):
        # train-dcc.py L130-158: after backward and BEFORE optimizer.step() the official
        # loop adds the statistics, densifies / prunes, reduces and resets opacity, at
        # the official iteration numbers (iteration = step + 1).
        it = step + 1
        if it >= self.refine_stop_iter:
            return
        n = len(params["means"])
        dev = params["means"].device
        if state["count"] is None or state["count"].shape[0] != n:
            self._zero(state, n, dev)
        state["dcc_cum"] += info["dcc"].sum(dim=0)
        state["split_cum"] += info["dcc_split"].sum(dim=0)
        sel = (info["radii"] > 0.0).all(dim=-1)
        gs = torch.where(sel)[1]
        g = info["means2d"].grad.clone()
        ga = info["means2d"].absgrad.clone()
        for t in (g, ga):
            t[..., 0] *= info["width"] / 2.0 * info["n_cameras"]
            t[..., 1] *= info["height"] / 2.0 * info["n_cameras"]
        cnt = state["dcc_cum"][gs, 2]
        unit_mean = torch.norm(state["dcc_cum"][gs, 0:2] / cnt[:, None], dim=1)
        unit_mean[unit_mean.isnan()] = 1.0
        sc = state["split_cum"][gs]
        split_len = torch.nan_to_num(torch.norm(sc[:, :, :2] / sc[:, :, 2:3], dim=2), nan=0.0)
        state["grad2d"].index_add_(0, gs, g[sel].norm(dim=-1))
        state["abs_w"].index_add_(0, gs, (1.0 - unit_mean) * ga[sel].norm(dim=-1))
        state["split_acc"].index_add_(0, gs, (1.0 - split_len) * torch.norm(sc[:, :, 3:5], dim=-1))
        state["count"].index_add_(0, gs, torch.ones_like(gs, dtype=torch.float32))

        if it > self.refine_start_iter and it % self.refine_every == 0:
            # Parameters replaced here carry no gradient, so the optimizer step that
            # follows leaves them unchanged, as in the official loop.
            self._densify(params, optimizers, state, it)
            self._zero(state, len(params["means"]), dev)
            torch.cuda.empty_cache()
        if it % self.reduce_every == 0:
            reset_opa(params=params, optimizers=optimizers, state={}, value=self.reduce_opacity)
        if it % self.reset_every == 0:
            reset_opa(params=params, optimizers=optimizers, state={}, value=self.prune_opa * 2.0)

    @staticmethod
    def _rotmat(quats):
        q = F.normalize(quats, dim=-1)
        r, x, y, z = q.unbind(-1)
        return torch.stack([
            1 - 2 * (y * y + z * z), 2 * (x * y - r * z), 2 * (x * z + r * y),
            2 * (x * y + r * z), 1 - 2 * (x * x + z * z), 2 * (y * z - r * x),
            2 * (x * z - r * y), 2 * (y * z + r * x), 1 - 2 * (x * x + y * y),
        ], dim=-1).reshape(-1, 3, 3)

    @staticmethod
    def _optimal_x(x, y, grid_size=1000):
        # find_optimal_x_polynomial(without_bound=True)
        n = y.shape[0]
        degree = x.shape[0] - 1
        X = torch.stack([x ** p for p in range(degree, -1, -1)], dim=1).float()
        coeffs = torch.matmul(y.float(), torch.linalg.pinv(X).T)
        x_grid = torch.linspace(x[0] / 2, x[-1] + (1 - x[-1]) / 2, grid_size, device=x.device).unsqueeze(0)
        x_all = torch.cat([x_grid.expand(n, -1), x.unsqueeze(0).expand(n, -1)], dim=1)
        powers = torch.arange(degree, -1, -1, device=x.device).view(1, 1, -1)
        y_pred = torch.sum(coeffs.unsqueeze(1) * (x_all.unsqueeze(-1) ** powers), dim=-1)
        return torch.gather(x_all, 1, torch.argmin(y_pred, dim=1).unsqueeze(1)).squeeze(1)

    def _append(self, params, optimizers, new):
        k = len(new["means"])

        def param_fn(name, p):
            return torch.nn.Parameter(torch.cat([p, new[name]]), requires_grad=p.requires_grad)

        def optimizer_fn(key, v):
            return torch.cat([v, torch.zeros((k, *v.shape[1:]), device=v.device)])

        _update_param_with_optimizer(param_fn, optimizer_fn, params, optimizers)

    def _densify(self, params, optimizers, state, step):
        count = state["count"]
        grads = state["grad2d"] / count
        grads[grads.isnan()] = 0.0
        grads_abs = state["abs_w"] / count
        grads_abs[grads_abs.isnan()] = 0.0
        split_s = state["split_acc"] / count[:, None]
        split_s[split_s.isnan()] = 1.0
        split_s = split_s.view(-1, 5, 2).sum(dim=2) / 2.0
        extent = state["scene_scale"]

        # clone
        max_scale = torch.exp(params["scales"]).max(dim=1).values
        clone = (grads >= self.grow_grad2d) & (max_scale <= self.percent_dense * extent)
        k = int(clone.sum().item())
        if k > 0:
            self._append(params, optimizers, {name: p[clone].clone() for name, p in params.items()})
        n0 = len(params["means"])
        pad = lambda t, fill: torch.cat([t, torch.full((n0 - t.shape[0], *t.shape[1:]), fill, device=t.device, dtype=t.dtype)])
        gabs = pad(grads_abs, 0.0)
        ss = pad(split_s, 0.0)

        # split along the longest axis at the fitted point
        scales = torch.exp(params["scales"])
        sel = (gabs >= self.grow_grad2d_abs) & (scales.max(dim=1).values > self.percent_dense * extent)
        x_s = torch.linspace(0, 1, 5 + 2, device=sel.device)[1:-1]
        p_adapt = self._optimal_x(x_s, ss[sel])
        invalid = (p_adapt == 0) | (p_adapt == 1)
        if bool(invalid.any()):
            keep = ~invalid
            p_adapt = p_adapt[keep]
            sel_idx = torch.where(sel)[0]
            sel = torch.zeros_like(sel)
            sel[sel_idx[keep]] = True
        p_adapt = p_adapt.unsqueeze(1)
        m = int(sel.sum().item())
        if m > 0:
            centers = params["means"][sel]
            sc = scales[sel]
            rots = self._rotmat(params["quats"][sel])
            pidx = torch.argmax(sc, dim=1)
            ar = torch.arange(m, device=sc.device)
            sigma = sc[ar, pidx, None]
            local = torch.zeros(m, 3, device=sc.device)
            local[ar, pidx] = 1.0
            axis = torch.bmm(rots, local.unsqueeze(-1)).squeeze(-1)
            d_left = 6 * sigma * (1 - p_adapt)
            d_right = 6 * sigma * p_adapt
            new_xyz = torch.cat([centers - (d_left / 2) * axis, centers + (d_right / 2) * axis], dim=0)
            sl = sc.clone() * 1.0
            sr = sc.clone() * 1.0
            sl[ar, pidx, None] = sigma * p_adapt
            sr[ar, pidx, None] = sigma * (1 - p_adapt)
            opa = torch.sigmoid(params["opacities"][sel])[:, None]
            o = torch.cat([opa * p_adapt, opa * (1 - p_adapt)], dim=0)[:, 0]
            new = {}
            for name, p in params.items():
                if name == "means":
                    new[name] = new_xyz
                elif name == "scales":
                    new[name] = torch.log(torch.cat([sl, sr], dim=0))
                elif name == "opacities":
                    new[name] = torch.log(o / (1 - o))
                else:
                    new[name] = p[sel].repeat(2, *([1] * (p.dim() - 1)))
            self._append(params, optimizers, new)
            remove(params=params, optimizers=optimizers, state={},
                   mask=torch.cat([sel, torch.zeros(2 * m, dtype=torch.bool, device=sel.device)]))

        is_prune = torch.sigmoid(params["opacities"].flatten()) < self.prune_opa
        if step > self.reset_every:
            is_prune = is_prune | (torch.exp(params["scales"]).max(dim=1).values > self.prune_scale3d * extent)
        if is_prune.any():
            remove(params=params, optimizers=optimizers, state={}, mask=is_prune)


import torch.nn.functional as F  # noqa: E402
from gsplat.strategy.ops import _update_param_with_optimizer  # noqa: E402
'''

OPS = [{"op": "replace", "file": _FILE, "start_line": 28, "end_line": 114, "content": _DC4GS}]
