"""Baseline `minisplatting_d`: Mini-Splatting-D -- densification of Mini-Splatting:
Representing Scenes with a Constrained Number of Gaussians (Fang & Wang, ECCV 2024,
arXiv:2403.14166).

Port of the official implementation, fatPeter/mini-splatting@c0d55811
(`ms_d/train.py` L56-200 with its defaults, `scene/gaussian_model.py`
densify_and_prune_split / densify_and_clone / densify_and_split_mask / reinitial_pts,
`diff-gaussian-rasterization_ms` render_imp / render_depth):

* every step before iteration 15000: the 3DGS view-space gradient statistic, and
  the blur mask -- a Gaussian is marked once it is the max-weight contributor of
  more than H*W/5000 pixels of a training view (`area_max`, here
  `state["render_stats"](info)["max_count"]` of the training render);
* every 100 iterations in (500, 15000) except multiples of 5000: 3DGS clone
  (gradient >= 2e-4, max scale <= 0.01 x extent) and split into two (gradient >=
  2e-4 and max scale > 0.01 x extent, OR blur-marked), then prune opacity < 0.005
  (after iteration 3000 also max scale > 0.1 x extent); no opacity reset (the
  official ms_d loop has none);
* at iterations 5000 and 10000, depth reinitialisation: on every training view,
  render the max-weight Gaussian map; sample num_depth / #views pixels with
  probability proportional to the rendered alpha (1 - T), take the point where
  the pixel's ray is closest to the centre of its max-weight Gaussian's
  ellipsoid (`render_depth` out_pts: t* = -b / 2a in the Gaussian's frame scaled
  by 3 sigma) and the pixel's colour, and replace all Gaussians by those points
  (`reinitial_pts`: 3-NN scales, identity rotation, opacity 0.1, fresh optimiser
  state);
* at iteration 15000: reinitial_pts on the current centres and DC colours (all
  other attributes reset, higher SH zeroed); the SH degree is 0 until then and
  rises by one every 1000 iterations after it; the position learning rate jumps
  back to its iteration-5000 value at 15000 (`update_learning_rate(iteration -
  densify_until_iter + 5000)`) and decays from there.

The structure updates run where the official loop runs them: after the backward
pass and before the optimizer step (`step_pre_optimizer`), at the official
iteration numbers (iteration = step + 1); replaced parameters carry no gradient,
so that step's optimizer update skips them, as in the official code.

PROVENANCE -- faithful to the official code except:
  1. sizing to the task's Gaussian budget (the RQ's constraint): num_depth =
     min(3.5M, budget), and densification only while the count is below the
     budget -- Mini-Splatting's own `num_max` guard (ms/train.py L153) with
     num_max = budget; the official D variant has no cap and ends above 3DGS's
     counts;
  2. renderer: the task's gsplat rasteriser (alpha clamp 0.999, exclusive
     T <= 1e-4 stop) instead of the official one (0.99, T < 1e-4); the max-weight
     map does not skip Gaussians whose closest-point parameter t* < 0
     (render_depth's `depth < 0` test), which happens only behind the camera
     plane;
  3. 3-NN distances for the reinitialisation are exact (scikit-learn k-d tree)
     instead of simple-knn's box search.
"""

_FILE = "gsplat/custom_strategy.py"

_MSD = '''@dataclass
class CustomStrategy(Strategy):
    """Mini-Splatting-D (Fang & Wang, ECCV 2024): 3DGS densification plus blur
    split (Gaussians that dominate large image areas are split) and depth
    reinitialisation (Gaussians re-seeded from the max-weight depth of every
    training view at iterations 5000 and 10000, and reset at 15000)."""

    init_opa: float = 0.1
    init_scale: float = 1.0
    opacity_reg: float = 0.0
    scale_reg: float = 0.0

    grow_grad2d: float = 0.0002
    percent_dense: float = 0.01
    prune_opa: float = 0.005
    prune_scale3d: float = 0.1
    densify_from: int = 500
    densify_until: int = 15_000
    densify_every: int = 100
    big_after: int = 3000
    reinit_every: int = 5000
    num_depth: int = 3_500_000
    blur_area: float = 1.0 / 5000

    def initialize_state(self, scene_scale: float = 1.0) -> Dict[str, Any]:
        return {"grad2d": None, "count": None, "blur": None, "scene_scale": scene_scale}

    def check_sanity(self, params, optimizers):
        super().check_sanity(params, optimizers)
        for key in ["means", "scales", "quats", "opacities", "sh0", "shN"]:
            assert key in params, f"{key} is required in params but missing."

    def sh_degree(self, step):
        it = step + 1
        return 0 if it <= self.densify_until else min((it - self.densify_until) // 1000, 3)

    def step_pre_backward(self, params, optimizers, state, step, info):
        info["means2d"].retain_grad()
        if step + 1 == self.densify_until:
            # update_learning_rate(iteration - densify_until_iter + 5000)
            g = optimizers["means"].param_groups[0]
            g["lr"] = g["initial_lr"] * 0.01 ** (5000.0 / 30000.0)

    def _reset_stats(self, state, n, dev):
        state["grad2d"] = torch.zeros(n, device=dev)
        state["count"] = torch.zeros(n, device=dev)
        state["blur"] = torch.zeros(n, dtype=torch.bool, device=dev)

    @torch.no_grad()
    def step_pre_optimizer(self, params, optimizers, state, step, info):
        it = step + 1
        n = len(params["means"])
        dev = params["means"].device
        if it < self.densify_until:
            if state["count"] is None or state["count"].shape[0] != n:
                self._reset_stats(state, n, dev)
            grads = info["means2d"].grad.clone()
            grads[..., 0] *= info["width"] / 2.0 * info["n_cameras"]
            grads[..., 1] *= info["height"] / 2.0 * info["n_cameras"]
            sel = (info["radii"] > 0.0).all(dim=-1)
            gs = torch.where(sel)[1]
            state["grad2d"].index_add_(0, gs, grads[sel].norm(dim=-1))
            state["count"].index_add_(0, gs, torch.ones_like(gs, dtype=torch.float32))
            area_max = state["render_stats"](info)["max_count"].sum(0)
            state["blur"] |= area_max > info["width"] * info["height"] * self.blur_area
            if it > self.densify_from and it % self.densify_every == 0 and it % self.reinit_every != 0:
                if n < state["gaussian_budget"]:
                    self._densify(params, optimizers, state, it)
                self._prune(params, optimizers, state, it)
                self._reset_stats(state, len(params["means"]), dev)
                torch.cuda.empty_cache()
            if it % self.reinit_every == 0:
                pts, rgb = self._depth_points(params, state, info)
                self._reinit(params, optimizers, pts, rgb)
                self._reset_stats(state, len(params["means"]), dev)
                torch.cuda.empty_cache()
        if it == self.densify_until:
            rgb = params["sh0"][:, 0, :] * 0.28209479177387814 + 0.5
            self._reinit(params, optimizers, params["means"].detach().clone(), rgb.detach().clone())
            torch.cuda.empty_cache()

    def step_post_backward(self, params, optimizers, state, step, info, packed=False):
        pass   # the structure updates run in step_pre_optimizer, as in the official loop

    @torch.no_grad()
    def _densify(self, params, optimizers, state, it):
        grads = state["grad2d"] / state["count"]
        grads[grads.isnan()] = 0.0
        high = grads >= self.grow_grad2d
        big = torch.exp(params["scales"]).max(dim=-1).values > self.percent_dense * state["scene_scale"]
        is_dupli = high & ~big
        is_split = (high & big) | state["blur"]
        n_dupli = int(is_dupli.sum().item())
        if n_dupli > 0:
            duplicate(params=params, optimizers=optimizers, state={}, mask=is_dupli)
        is_split = torch.cat([is_split, torch.zeros(n_dupli, dtype=torch.bool, device=is_split.device)])
        if is_split.any():
            split(params=params, optimizers=optimizers, state={}, mask=is_split, revised_opacity=False)

    @torch.no_grad()
    def _prune(self, params, optimizers, state, it):
        is_prune = torch.sigmoid(params["opacities"].flatten()) < self.prune_opa
        if it > self.big_after:
            is_prune |= torch.exp(params["scales"]).max(dim=-1).values > self.prune_scale3d * state["scene_scale"]
        if is_prune.any():
            remove(params=params, optimizers=optimizers, state={}, mask=is_prune)

    @torch.no_grad()
    def _depth_points(self, params, state, info):
        # render_depth over every training view: max-weight Gaussian per pixel, sample
        # pixels with p ~ 1 - T, the ray's closest point to that Gaussian's centre.
        views = state["train_views"]
        dev = params["means"].device
        nv = len(views)
        num_depth = min(self.num_depth, state["gaussian_budget"])
        q = F.normalize(params["quats"], dim=-1)
        r, x, y, z = q.unbind(-1)
        R = torch.stack([
            1 - 2 * (y * y + z * z), 2 * (x * y - r * z), 2 * (x * z + r * y),
            2 * (x * y + r * z), 1 - 2 * (x * x + z * z), 2 * (y * z - r * x),
            2 * (x * z - r * y), 2 * (y * z + r * x), 1 - 2 * (x * x + y * y),
        ], dim=-1).reshape(-1, 3, 3)
        s3 = torch.exp(params["scales"]) * 3.0
        pts, cols = [], []
        for i in range(nv):
            v = views[i]
            c2w = v["camtoworld"].to(dev).float()[None]
            K = v["K"].to(dev).float()[None]
            img = v["image"].to(dev).float() / 255.0
            H, W = img.shape[:2]
            _, _, rinfo = state["render"](params, c2w, K, W, H, info["sh_degree"])
            st = state["render_stats"](rinfo)
            prob = (1.0 - st["transmittance"][0]).reshape(-1).clamp_min(0)
            k = int(H * W * (1.0 / (H * W * nv / num_depth)))
            if prob.sum() <= 0 or k <= 0:
                continue
            idx = torch.unique(torch.multinomial(prob / prob.sum(), k, replacement=True))
            g = st["max_id"][0].reshape(-1)[idx]
            ok = g >= 0
            idx, g = idx[ok], g[ok]
            u = (idx % W).float() + 0.5
            vv = (idx // W).float() + 0.5
            d_cam = torch.stack([(u - K[0, 0, 2]) / K[0, 0, 0], (vv - K[0, 1, 2]) / K[0, 1, 1],
                                 torch.ones_like(u)], -1)
            d = F.normalize(d_cam @ c2w[0, :3, :3].T, dim=-1)
            o = c2w[0, :3, 3].expand_as(d)
            Rt = R[g].transpose(1, 2)                                   # world -> local
            ro = (Rt @ (o - params["means"][g])[..., None])[..., 0] / s3[g]
            rd = (Rt @ d[..., None])[..., 0] / s3[g]
            a = (rd * rd).sum(-1)
            b = 2 * (rd * ro).sum(-1)
            t = -b / (2 * a)
            pts.append(o + t[:, None] * d)
            cols.append(img.reshape(-1, 3)[idx])
        return torch.cat(pts), torch.cat(cols)

    @torch.no_grad()
    def _reinit(self, params, optimizers, pts, rgb):
        # reinitial_pts + training_setup: new Gaussians, fresh optimiser state
        from sklearn.neighbors import NearestNeighbors
        n = pts.shape[0]
        dev = pts.device
        p = pts.detach().cpu().numpy()
        dist, _ = NearestNeighbors(n_neighbors=4).fit(p).kneighbors(p)
        d2 = torch.from_numpy((dist[:, 1:] ** 2).mean(1)).float().to(dev).clamp_min(1e-7)
        new = {
            "means": pts.float(),
            "scales": torch.log(torch.sqrt(d2))[:, None].repeat(1, 3),
            "quats": torch.tensor([1.0, 0.0, 0.0, 0.0], device=dev).repeat(n, 1),
            "opacities": torch.logit(torch.full((n,), 0.1, device=dev)),
            "sh0": ((rgb.float() - 0.5) / 0.28209479177387814)[:, None, :],
            "shN": torch.zeros((n,) + tuple(params["shN"].shape[1:]), device=dev),
        }
        for key, val in new.items():
            opt = optimizers[key]
            old = opt.param_groups[0]["params"][0]
            opt.state.pop(old, None)
            p_new = torch.nn.Parameter(val.contiguous())
            opt.param_groups[0]["params"] = [p_new]
            params[key] = p_new


import torch.nn.functional as F  # noqa: E402
'''

OPS = [{"op": "replace", "file": _FILE, "start_line": 28, "end_line": 114, "content": _MSD}]
