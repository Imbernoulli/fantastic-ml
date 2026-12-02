"""Baseline `improvedgs`: ImprovedGS -- Improving Densification in 3D Gaussian
Splatting for High-Fidelity Rendering (Deng et al., CVPR 2026 Findings,
arXiv:2508.12313).

Port of the official implementation, XiaoBin2001/Improved-GS@20b5db34,
`training_method=improvedgs` with its defaults (`arguments/__init__.py:153-232`,
`configs/improvedgs.json`), all four components on:

* Edge-Aware Score (EAS, `scene/methods/densification_stage.py:37-124`,
  `densification_methods.py`): one Laplacian edge map per training image
  (8-bit grey, kernel [[-1,-1,-1],[-1,8,-1],[-1,-1,-1]], clamped, min-max
  normalised); at each densification step, 10 training views (rotating pool; all
  views at steps 3400 and 6400) are rendered with the edge map as pixel weights and
  each Gaussian's sum of w_p * alpha * T, min-max normalised per view, is averaged
  into its score. Here sum_p w_p * alpha * T is the colour gradient of a
  one-channel render of ones with dL/dC = w (gsplat's v_colors = sum_p alpha T dL/dC),
  the same quantity the official rasteriser accumulates in its forward pass;
* candidates: mean absolute (AbsGS) view-space gradient >= 3e-4 over the window
  (500, 15000); Growth Control: the Gaussian count target rises as
  sqrt(progress) x budget, reaching the budget 500 steps before densification
  stops; the free slots are filled by sampling candidates without replacement
  with probability proportional to the edge-aware score
  (`gaussian_model_densification.py:273-363`);
* Long-Axis Split: two children at +-3 x 0.45 x the parent's longest standard
  deviation along that axis, longest scale x 0.55, the others x sqrt(1-0.45^2),
  opacity x 0.6 each; the parent is removed;
* Recovery-Aware Pruning (`scene/methods/pruning_methods.py`): opacity < 0.02
  pruned at step 300; every 3000 steps in (500, 15000) opacities are clamped to
  0.05, and 300 steps after the first two such resets the lowest-opacity 20% are
  pruned; opacity < 0.005 pruned at each densification step; no other opacity
  reset;
* Multi-step Update (`scene/training_loop.py:155-184`): from step 20000 the
  optimiser steps every 5 steps, from 24000 every 20 (gradients accumulate in
  between);
* the method's optimiser settings: position lr 4e-5 -> 2e-6 (x scene extent),
  opacity lr 0.025 (`position_lr_init`, `position_lr_final`, `opacity_lr`;
  the repo's 3DGS/AbsGS/MCMC configs override them back to the 3DGS values);
  its `ours_adam` optimiser is called with every Gaussian visible, which is plain
  Adam (`cuda_rasterizer/adam.cu`), i.e. the task's optimiser.

Budget: the method's `budget` argument is the task's per-scene cap
(`state["gaussian_budget"]`), as the `mcmc` arm uses its cap (the repo's own
configs use 3M outdoor / 1M indoor). MU follows the code (20k / 24k); the paper's
text says 15k / 22.5k. The training-view order of the EAS camera pool is a seeded
permutation (the official one is 3DGS's shuffled camera list). Step indexing and
the renderer are the task's (gsplat).
"""

_FILE = "gsplat/custom_strategy.py"

_IGS = '''@dataclass
class CustomStrategy(Strategy):
    """ImprovedGS (Deng et al., CVPR 2026 Findings): budgeted densification that
    samples split candidates by an edge-aware score, splits along the longest
    axis, prunes after opacity resets once the model has recovered, and updates
    parameters every few steps late in training."""

    init_opa: float = 0.1
    init_scale: float = 1.0
    opacity_reg: float = 0.0
    scale_reg: float = 0.0
    means_lr: float = 4e-5
    means_lr_final: float = 2e-6
    opacity_lr: float = 0.025

    grow_grad2d: float = 0.0003
    prune_opa: float = 0.005
    refine_start_iter: int = 500
    refine_stop_iter: int = 15_000
    refine_every: int = 100
    reset_every: int = 3000
    reset_opacity: float = 0.05
    split_distance: float = 0.45
    opacity_reduction: float = 0.6
    budget_warmup_until_offset: int = 500
    rap_prune_ratio: float = 0.2
    rap_prune_offset: int = 300
    rap_rounds: int = 2
    edge_sample_cams: int = 10
    mu_start_iter: int = 20_000
    mu_interval: int = 5
    mu_second_start_iter: int = 24_000
    mu_second_interval: int = 20

    def initialize_state(self, scene_scale: float = 1.0) -> Dict[str, Any]:
        return {"abs_grad": None, "count": None, "scene_scale": scene_scale,
                "igs": {"edge_maps": None, "order": None, "pool": [], "rap_resets": 0, "rap_at": set()}}

    def check_sanity(self, params, optimizers):
        super().check_sanity(params, optimizers)
        for key in ["means", "scales", "quats", "opacities"]:
            assert key in params, f"{key} is required in params but missing."

    def optimizer_step_due(self, step):
        return (step < self.mu_start_iter
                or (self.mu_start_iter <= step < self.mu_second_start_iter and step % self.mu_interval == 0)
                or (step >= self.mu_second_start_iter and step % self.mu_second_interval == 0))

    def step_pre_backward(self, params, optimizers, state, step, info):
        info["means2d"].retain_grad()

    # ---------------------------------------------------------------- per step
    @torch.no_grad()
    def step_post_backward(self, params, optimizers, state, step, info, packed=False):
        if self.refine_start_iter < step < self.refine_stop_iter:
            self._collect(params, state, info)
            if step % self.refine_every == 0:
                scores = self._edge_scores(params, state, step, info["sh_degree"])
                self._densify(params, optimizers, state, step, scores)
        self._rap(params, optimizers, state, step)

    def _collect(self, params, state, info):
        n = len(params["means"])
        if state["abs_grad"] is None or state["abs_grad"].shape[0] != n:
            state["abs_grad"] = torch.zeros(n, device=params["means"].device)
            state["count"] = torch.zeros(n, device=params["means"].device)
        g = info["means2d"].absgrad.clone()
        g[..., 0] *= info["width"] / 2.0 * info["n_cameras"]
        g[..., 1] *= info["height"] / 2.0 * info["n_cameras"]
        sel = (info["radii"] > 0.0).all(dim=-1)
        gs_ids = torch.where(sel)[1]
        state["abs_grad"].index_add_(0, gs_ids, g[sel].norm(dim=-1))
        state["count"].index_add_(0, gs_ids, torch.ones_like(gs_ids, dtype=torch.float32))

    # --------------------------------------------------------- edge-aware score
    @staticmethod
    def _unit(x):
        x = torch.nan_to_num(x.float(), nan=0.0, posinf=0.0, neginf=0.0)
        lo, hi = x.amin(), x.amax()
        if float((hi - lo).item()) <= 0.0:
            return torch.zeros_like(x)
        return (x - lo) / (hi - lo)

    def _edge_maps(self, state, device):
        igs = state["igs"]
        if igs["edge_maps"] is None:
            views = state["train_views"]
            kern = torch.tensor([[[-1.0, -1.0, -1.0], [-1.0, 8.0, -1.0], [-1.0, -1.0, -1.0]]],
                                device=device).unsqueeze(0)
            maps = []
            for i in range(len(views)):
                img = views[i]["image"].to(device).float().permute(2, 0, 1)[None]  # 0..255
                grey = torch.round((299.0 * img[:, 0:1] + 587.0 * img[:, 1:2] + 114.0 * img[:, 2:3]) / 1000.0)
                e = torch.clamp(F.conv2d(grey, kern, padding=1), 0.0, 255.0) / 255.0
                maps.append(self._unit(e)[0, 0])
            igs["edge_maps"] = maps
            igs["order"] = torch.randperm(len(views)).tolist()
        return igs["edge_maps"]

    def _edge_scores(self, params, state, step, sh_degree):
        device = params["means"].device
        maps = self._edge_maps(state, device)
        igs = state["igs"]
        order = igs["order"]
        n_views = len(order)
        if self.edge_sample_cams == -1 or (step % 3000 == 400 and step < 9000 and self.edge_sample_cams < n_views):
            picked = list(order)
        else:
            if not igs["pool"]:
                igs["pool"] = list(order)
            picked = []
            for _ in range(min(self.edge_sample_cams, len(igs["pool"]))):
                picked.append(igs["pool"].pop())
                if not igs["pool"] and len(picked) < self.edge_sample_cams:
                    igs["pool"] = list(order)
        scene = state["train_views"].scene
        detached = {k: v.detach() for k, v in params.items()}
        n = len(params["means"])
        score = torch.zeros(n, device=device)
        seen = torch.zeros(n, dtype=torch.bool, device=device)
        for i in picked:
            c2w = torch.from_numpy(scene.camtoworlds[i]).to(device)[None]
            K = torch.from_numpy(scene.Ks[scene.camera_ids[i]]).to(device)[None]
            ones = torch.ones((n, 1), device=device, requires_grad=True)
            with torch.enable_grad():
                out, _, meta = state["render"](detached, c2w, K, scene.width, scene.height, sh_degree, colors=ones)
                out.backward(maps[i][None, :, :, None])
            vis = (meta["radii"][0] > 0).all(dim=-1)
            score[vis] += self._unit(ones.grad[:, 0])[vis] / max(len(picked), 1)
            seen |= vis
        if not bool(seen.any()):
            return None
        return score

    # ------------------------------------------------------------- densify
    def _target_budget(self, step, budget):
        start = self.refine_start_iter
        end = self.refine_stop_iter - self.budget_warmup_until_offset
        progress = min(max((step - start) / float(end - start), 0.0), 1.0)
        if progress >= 1.0:
            return budget
        return max(int(progress ** 0.5 * budget), 1)

    def _densify(self, params, optimizers, state, step, scores):
        grad = state["abs_grad"] / state["count"]
        grad[grad.isnan()] = 0.0
        min_grad = self.grow_grad2d
        late = max(self.refine_stop_iter - 100, self.refine_start_iter)
        budget = self._target_budget(step, int(state["gaussian_budget"]))
        if scores is None or step > late:
            scores = grad
            if len(params["means"]) < budget and step > late:
                min_grad = min_grad / 1.5
        qual = grad >= min_grad
        cur = len(params["means"])
        n_split = min(budget, int(qual.sum().item()) + cur) - cur
        if n_split > 0 and self._long_axis_split(params, optimizers, scores, n_split, qual):
            n = len(params["means"])
            state["abs_grad"] = torch.zeros(n, device=params["means"].device)
            state["count"] = torch.zeros(n, device=params["means"].device)
        if step < late:
            self._prune_mask(params, optimizers, state, torch.sigmoid(params["opacities"].flatten()) < self.prune_opa)
        torch.cuda.empty_cache()

    def _long_axis_split(self, params, optimizers, scores, n_split, qual):
        imp = scores.detach().float().clamp_min(0).clone()
        imp[~qual] = 0
        positive = int((imp > 0).sum().item())
        if positive == 0:
            return False
        idx = torch.multinomial(imp, min(n_split, positive), replacement=False)
        sel = torch.zeros_like(imp, dtype=torch.bool)
        sel[idx] = True
        stds = torch.exp(params["scales"][sel])
        max_v, max_i = torch.max(stds, dim=1, keepdim=True)
        axis = torch.zeros_like(stds, dtype=torch.bool).scatter(1, max_i, True)
        off = stds * axis * 3.0 * self.split_distance
        off = torch.cat([off, -off], dim=0)
        rot = self._rotmat(params["quats"][sel]).repeat(2, 1, 1)
        d2 = self.split_distance * self.split_distance
        rate_w = max(1.0 - self.split_distance, 1e-6)
        rate_h = math.sqrt(max(1.0 - d2, 1e-6))
        new = {}
        for name, p in params.items():
            if name == "means":
                new[name] = torch.bmm(rot, off.unsqueeze(-1)).squeeze(-1) + p[sel].repeat(2, 1)
            elif name == "scales":
                new[name] = torch.log(stds.scatter(1, max_i, max_v * rate_w / rate_h).repeat(2, 1) * rate_h)
            elif name == "opacities":
                o = torch.sigmoid(p[sel]) * self.opacity_reduction
                new[name] = torch.log(o / (1 - o)).repeat(2)
            else:
                new[name] = p[sel].repeat(2, *([1] * (p.dim() - 1)))
        k = len(new["means"])

        def param_fn(name, p):
            return torch.nn.Parameter(torch.cat([p, new[name]]), requires_grad=p.requires_grad)

        def optimizer_fn(key, v):
            return torch.cat([v, torch.zeros((k, *v.shape[1:]), device=v.device)])

        _update_param_with_optimizer(param_fn, optimizer_fn, params, optimizers)
        prune = torch.cat([sel, torch.zeros(k, dtype=torch.bool, device=sel.device)])
        remove(params=params, optimizers=optimizers, state={}, mask=prune)
        return True

    @staticmethod
    def _rotmat(quats):
        q = F.normalize(quats, dim=-1)
        r, x, y, z = q.unbind(-1)
        return torch.stack([
            1 - 2 * (y * y + z * z), 2 * (x * y - r * z), 2 * (x * z + r * y),
            2 * (x * y + r * z), 1 - 2 * (x * x + z * z), 2 * (y * z - r * x),
            2 * (x * z - r * y), 2 * (y * z + r * x), 1 - 2 * (x * x + y * y),
        ], dim=-1).reshape(-1, 3, 3)

    # ------------------------------------------------- recovery-aware pruning
    def _prune_mask(self, params, optimizers, state, mask):
        if not bool(mask.any()):
            return
        rows = {k: state[k] for k in ("abs_grad", "count")
                if state.get(k) is not None and state[k].shape[0] == len(params["means"])}
        remove(params=params, optimizers=optimizers, state=rows, mask=mask)
        state.update(rows)

    def _rap(self, params, optimizers, state, step):
        igs = state["igs"]
        opa = torch.sigmoid(params["opacities"].flatten())
        if step == 300:
            self._prune_mask(params, optimizers, state, opa < 0.02)
        if step in igs["rap_at"]:
            opa = torch.sigmoid(params["opacities"].flatten())
            if opa.numel() > 0:
                self._prune_mask(params, optimizers, state, opa < torch.quantile(opa, self.rap_prune_ratio))
            igs["rap_at"].discard(step)
        if self.refine_start_iter < step < self.refine_stop_iter and step % self.reset_every == 0:
            reset_opa(params=params, optimizers=optimizers, state={}, value=self.reset_opacity)
            if self.rap_prune_ratio > 0 and igs["rap_resets"] < self.rap_rounds:
                igs["rap_at"].add(step + self.rap_prune_offset)
            igs["rap_resets"] += 1


import torch.nn.functional as F  # noqa: E402
from gsplat.strategy.ops import _update_param_with_optimizer  # noqa: E402
'''

OPS = [{"op": "replace", "file": _FILE, "start_line": 28, "end_line": 114, "content": _IGS}]
