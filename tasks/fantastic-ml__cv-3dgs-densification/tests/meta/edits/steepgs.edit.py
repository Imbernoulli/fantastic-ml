"""Baseline `steepgs`: SteepGS -- Steepest Descent Density Control for Compact 3D
Gaussian Splatting (Wang et al., CVPR 2025, arXiv:2505.05587).

Port of the official implementation, facebookresearch/SteepGS@63eee45b
(`train.py:117-194`, `scene/gaussian_model.py:438-666`, `densify_strategy steepest`
with the `inv_cov` splitting-matrix estimator, the paper's default, README "By
default, `inv_cov` is chosen"):

* every step in the densification window, per visible Gaussian: the view-space
  gradient norm (the ADC statistic) and the splitting matrix estimate
  S += (sum over pixels of dL/dG) * Sigma^{-1}, with dL/dG = opacity * dL/dalpha
  (`add_densification_stats`, `inv_cov` branch; `get_covariance_inv_matrix` =
  R diag(1/(s+1e-8)^2) R^T). The per-pixel sum is the rasteriser quantity the
  official CUDA backward writes into `splitting_mats.grad[:, 0, 0]`; here it is
  `info["blend_grad"]`, computed by the task's fixed stats kernel from gsplat's own
  backward inputs;
* every 100 steps in (500, 15000): S <- S / count, smallest eigenpair
  (`eigh_in_batch(least_k=1)`); a Gaussian is densified iff its mean view-space
  gradient >= 2e-4 (`uncertain_pts_mask`) AND lambda_min(S) < -1e-6
  (`densify_S_threshold`, in the dataset's own COLMAP units, which the official
  code trains in; the task's training frame is that frame scaled by
  `state["world_scale"]`, so the threshold is applied as -1e-6 / world_scale^2);
  large ones (max scale > 0.01 x scene extent) are split
  into two children displaced along the eigenvector (step length |N(0, scale)|),
  scales / 1.6, opacity kept; small ones are cloned with parent and clone moved by
  eigenvector x current position lr (`densify_and_split_steepest`);
* then the 3DGS prune (opacity < 0.005; after step 3000 also max scale > 0.1 x
  scene extent) and the 3DGS opacity reset to 0.01 every 3000 steps.

Two properties of the official code are reproduced as they are, not "fixed":
(1) the split offsets are `S_eigvecs[mask].repeat(2, 1)` with `[0::2]` scaled by
+length and `[1::2]` by -length, so the two children of a parent sit on opposite
sides only when the number of split parents is odd (otherwise both on the same
side); (2) a clone and its parent are both moved by `+eigvec * lr` (the same
point). The official default `S_estimator="inv_covar"` is not a key of its own
renderer's estimator table (KeyError); `inv_cov`, the README's documented default,
is used. The screen-space prune (`max_radii2D > 20`) is inert in the official code
(the radii are re-zeroed by `densification_postfix` before the prune reads them)
and is therefore omitted. The structure update runs where the official loop runs
it: after the backward pass and before the optimizer step (`step_pre_optimizer`),
at the official iteration numbers (iteration = step + 1; densify at iterations
600, 700, ..., 14900, reset at 3000, 6000, ...); parameters replaced there carry no
gradient, so that step's optimizer update skips them, as in the official code.
Every hyper-parameter is the official default. The official loop skips the
optimizer step of its very last iteration; the task's loop steps every iteration
(the same for every arm).
No Gaussian budget is used by the method (it ends below the scene's cap).
"""

_FILE = "gsplat/custom_strategy.py"

_STEEP = '''@dataclass
class CustomStrategy(Strategy):
    """SteepGS (Wang et al., CVPR 2025): 3DGS density control that splits only
    Gaussians at saddle points -- view-space gradient above the ADC threshold AND a
    negative smallest eigenvalue of the splitting matrix -- and places the two
    offspring along the steepest-descent (smallest-eigenvalue) direction."""

    init_opa: float = 0.1
    init_scale: float = 1.0
    opacity_reg: float = 0.0
    scale_reg: float = 0.0

    prune_opa: float = 0.005
    grow_grad2d: float = 0.0002
    grow_scale3d: float = 0.01
    prune_scale3d: float = 0.1
    S_threshold: float = -1e-6
    refine_start_iter: int = 500
    refine_stop_iter: int = 15_000
    reset_every: int = 3000
    refine_every: int = 100

    def initialize_state(self, scene_scale: float = 1.0) -> Dict[str, Any]:
        return {"grad2d": None, "count": None, "smat": None, "scene_scale": scene_scale}

    def check_sanity(self, params, optimizers):
        super().check_sanity(params, optimizers)
        for key in ["means", "scales", "quats", "opacities"]:
            assert key in params, f"{key} is required in params but missing."

    def want_blend_grad(self, step):
        return step < self.refine_stop_iter

    def step_pre_backward(self, params, optimizers, state, step, info):
        info["means2d"].retain_grad()

    @torch.no_grad()
    def step_pre_optimizer(self, params, optimizers, state, step, info):
        # train.py L117-194: after backward and BEFORE optimizer.step(), the official
        # loop adds the densification statistics (with this step's parameters, the
        # covariance the render used), then densifies / prunes and resets opacity at
        # the official iteration numbers (iteration = step + 1).
        it = step + 1
        if it >= self.refine_stop_iter:
            return
        n = len(params["means"])
        dev = params["means"].device
        if state["grad2d"] is None or state["grad2d"].shape[0] != n:
            state["grad2d"] = torch.zeros(n, device=dev)
            state["count"] = torch.zeros(n, device=dev)
            state["smat"] = torch.zeros(n, 3, 3, device=dev)
        grads = info["means2d"].grad.clone()
        grads[..., 0] *= info["width"] / 2.0 * info["n_cameras"]
        grads[..., 1] *= info["height"] / 2.0 * info["n_cameras"]
        sel = (info["radii"] > 0.0).all(dim=-1)  # [C, N]
        cam_ids, gs_ids = torch.where(sel)
        state["grad2d"].index_add_(0, gs_ids, grads[sel].norm(dim=-1))
        state["count"].index_add_(0, gs_ids, torch.ones_like(gs_ids, dtype=torch.float32))
        dl_dg = info["blend_grad"][cam_ids, gs_ids]
        sinv = self._cov_inv(params)[gs_ids]
        state["smat"].index_add_(0, gs_ids, dl_dg[:, None, None] * sinv)
        if it > self.refine_start_iter and it % self.refine_every == 0:
            # Parameters replaced here carry no gradient, so the optimizer step that
            # follows leaves them unchanged, as in the official loop.
            self._densify_steepest(params, optimizers, state)
            self._prune(params, optimizers, state, it)
            n = len(params["means"])
            state["grad2d"] = torch.zeros(n, device=dev)
            state["count"] = torch.zeros(n, device=dev)
            state["smat"] = torch.zeros(n, 3, 3, device=dev)
            torch.cuda.empty_cache()
        if it % self.reset_every == 0:
            reset_opa(params=params, optimizers=optimizers, state={}, value=self.prune_opa * 2.0)

    @staticmethod
    def _cov_inv(params):
        q = F.normalize(params["quats"], dim=-1)
        r, x, y, z = q.unbind(-1)
        R = torch.stack([
            1 - 2 * (y * y + z * z), 2 * (x * y - r * z), 2 * (x * z + r * y),
            2 * (x * y + r * z), 1 - 2 * (x * x + z * z), 2 * (y * z - r * x),
            2 * (x * z - r * y), 2 * (y * z + r * x), 1 - 2 * (x * x + y * y),
        ], dim=-1).reshape(-1, 3, 3)
        L = R * (1.0 / (torch.exp(params["scales"]) + 1e-8))[:, None, :]
        return L @ L.transpose(1, 2)

    def step_post_backward(self, params, optimizers, state, step, info, packed=False):
        pass   # the structure update runs in step_pre_optimizer, as in the official loop

    @staticmethod
    def _append(params, optimizers, new):
        # cat_tensors_to_optimizer: new rows get zero Adam moments.
        def param_fn(name, p):
            return torch.nn.Parameter(torch.cat([p, new[name]]), requires_grad=p.requires_grad)

        def optimizer_fn(key, v):
            k = len(new["means"])
            return torch.cat([v, torch.zeros((k, *v.shape[1:]), device=v.device)])

        _update_param_with_optimizer(param_fn, optimizer_fn, params, optimizers)

    @torch.no_grad()
    def _densify_steepest(self, params, optimizers, state):
        count = state["count"]
        vgrad = state["grad2d"] / count
        vgrad[vgrad.isnan()] = 0.0
        smat = state["smat"] / count[:, None, None]
        smat[smat.isnan()] = 0.0
        # eigh_in_batch(least_k=1): batches of 1e6 matrices (cusolver's batched limit)
        ev, vec = [], []
        for A in torch.split(smat, 1_000_000, dim=0):
            a, b = torch.linalg.eigh(A)
            ev.append(a[:, 0])
            vec.append(b[:, :, 0])
        evals, evecs = torch.cat(ev, 0), torch.cat(vec, 0)

        # S has units of 1/length^2 (Sigma^{-1}); the published threshold is in the
        # dataset's own COLMAP units, the frame the official code trains in.
        s_thr = self.S_threshold / (state["world_scale"] ** 2)
        selected = (vgrad >= self.grow_grad2d) & (evals < s_thr)
        extent = state["scene_scale"]
        max_scale = torch.exp(params["scales"]).max(dim=-1).values
        split_mask = selected & (max_scale > self.grow_scale3d * extent)
        clone_mask = selected & (max_scale <= self.grow_scale3d * extent)

        # split offsets (computed on the pre-clone arrays)
        m = int(split_mask.sum().item())
        offs = evecs[split_mask].repeat(2, 1)
        stds = torch.exp(params["scales"][split_mask]).repeat(2, 1)
        length = torch.normal(mean=torch.zeros((stds.size(0), 3), device=stds.device), std=stds)
        length = torch.norm(length, dim=-1, keepdim=True)
        offs[0::2, ...] = offs[0::2, ...] * length[0::2, ...]
        offs[1::2, ...] = offs[1::2, ...] * length[1::2, ...] * -1.0

        # clone: parent and clone both moved by +eigvec * lr
        k = int(clone_mask.sum().item())
        if k > 0:
            lr = optimizers["means"].param_groups[0]["lr"]
            off_c = evecs[clone_mask] * lr
            new = {name: p[clone_mask].clone() for name, p in params.items()}
            new["means"] = params["means"][clone_mask] + off_c
            params["means"].data[clone_mask] = params["means"].data[clone_mask] + off_c
            self._append(params, optimizers, new)

        # split: two children per parent, then the parents are removed
        if m > 0:
            pad = torch.zeros(k, dtype=torch.bool, device=split_mask.device)
            split_mask = torch.cat([split_mask, pad])
            new = {}
            for name, p in params.items():
                if name == "means":
                    new[name] = offs + p[split_mask].repeat(2, 1)
                elif name == "scales":
                    new[name] = torch.log(torch.exp(p[split_mask]).repeat(2, 1) / (0.8 * 2))
                else:
                    new[name] = p[split_mask].repeat(2, *([1] * (p.dim() - 1)))
            self._append(params, optimizers, new)
            prune = torch.cat([split_mask, torch.zeros(2 * m, dtype=torch.bool, device=split_mask.device)])
            remove(params=params, optimizers=optimizers, state={}, mask=prune)

    @torch.no_grad()
    def _prune(self, params, optimizers, state, step):
        is_prune = torch.sigmoid(params["opacities"].flatten()) < self.prune_opa
        if step > self.reset_every:
            is_too_big = torch.exp(params["scales"]).max(dim=-1).values > self.prune_scale3d * state["scene_scale"]
            is_prune = is_prune | is_too_big
        if is_prune.any():
            remove(params=params, optimizers=optimizers, state={}, mask=is_prune)


import torch.nn.functional as F  # noqa: E402
from gsplat.strategy.ops import _update_param_with_optimizer  # noqa: E402
'''

OPS = [{"op": "replace", "file": _FILE, "start_line": 28, "end_line": 114, "content": _STEEP}]
