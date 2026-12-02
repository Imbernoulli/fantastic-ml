"""Baseline `pixelgs`: Pixel-GS -- Density Control with Pixel-aware Gradient for 3D
Gaussian Splatting (Zhang, Hu, Lao, He, Zhao, ECCV 2024, arXiv:2403.15530).

Port of the official implementation, zhengzhang01/Pixel-GS@05c9d557 (repo HEAD,
"ECCV"), with its defaults (`train.py` L60-130, `arguments/__init__.py`,
`scene/gaussian_model.py` add_densification_stats / densify_and_clone /
densify_and_split / densify_and_prune / reset_opacity, the rasteriser's
`pixels` counter in `cuda_rasterizer/forward.cu` L364 and its gradient scaling in
`diff_gaussian_rasterization/__init__.py` L143-153):

* 3DGS adaptive density control (the 3DGS code base Pixel-GS is built on):
  every 100 iterations in (500, 15000) clone Gaussians whose averaged view-space
  gradient is >= 2e-4 and whose largest scale is <= 0.01 x extent, split the
  large ones (two samples from the Gaussian, scales / 1.6, the parent removed);
  prune opacity < 0.005 and, after iteration 3000, world scale > 0.1 x extent
  (3DGS's screen-size test reads max_radii2D right after densification_postfix
  zeroed it, so it never fires -- ported as such); opacities reset to <= 0.01
  every 3000 iterations; the statistics restart after every densification;
* Pixel-aware gradient (Sec. 3.2): each view's gradient norm is weighted by the
  number of pixels the Gaussian covers in that view, and the average is taken
  over the covered pixels: sum_v n_v |g_v| / sum_v n_v (``render_stats``'s
  per-Gaussian ``pixel_count``, the same count the official rasteriser keeps);
* gradient-field scaling (Sec. 3.3): the view-space gradient fed to these
  statistics is scaled by min(1, (depth / (0.37 x extent))^2), depth = the
  Gaussian's view-space z (only the statistics: the screen-space-point tensor's
  gradient is not used by the optimiser in the official code either);
* the 3DGS optimiser settings (identical to the fixed loop's), SH degree =
  iteration // 1000.

Structure updates run where the official loop runs them: after the backward
pass, before the optimizer step (`step_pre_optimizer`), at the official
iteration numbers (iteration = step + 1); the re-created tensors carry no
gradient, so that iteration's update skips them, as in the official code.

PROVENANCE -- faithful to the official code except:
  1. renderer: the task's gsplat rasteriser (alpha clamp 0.999 instead of 0.99,
     its own visibility test) for the training render and the pixel counts;
  2. extent = the fixed loop's scene scale (1.1 x the largest camera distance
     from the camera centroid, over all cameras; 3DGS uses the training cameras);
  3. the fixed loop's initialisation (gsplat simple_trainer: random quaternions),
     SSIM-valid loss and the task's per-scene Gaussian budget (the loop trims to
     it; Pixel-GS is uncapped).
"""

_FILE = "gsplat/custom_strategy.py"

_PIXELGS = '''@dataclass
class CustomStrategy(Strategy):
    """Pixel-GS (Zhang et al., ECCV 2024): 3DGS densification whose averaged
    view-space gradient weights each view by the pixels the Gaussian covers, with
    the gradient of Gaussians near the camera scaled down by depth."""

    init_opa: float = 0.1
    init_scale: float = 1.0
    opacity_reg: float = 0.0
    scale_reg: float = 0.0

    grad_threshold: float = 0.0002
    percent_dense: float = 0.01
    min_opacity: float = 0.005
    densify_from: int = 500
    densify_until: int = 15_000
    densify_every: int = 100
    reset_every: int = 3000
    depth_threshold: float = 0.37

    def initialize_state(self, scene_scale: float = 1.0) -> Dict[str, Any]:
        return {"grad2d": None, "count": None, "scene_scale": scene_scale}

    def check_sanity(self, params, optimizers):
        super().check_sanity(params, optimizers)
        for key in ["means", "scales", "quats", "opacities", "sh0", "shN"]:
            assert key in params, f"{key} is required in params but missing."

    def sh_degree(self, step):
        return min((step + 1) // 1000, 3)

    def step_pre_backward(self, params, optimizers, state, step, info):
        info["means2d"].retain_grad()

    def step_post_backward(self, params, optimizers, state, step, info, packed=False):
        pass   # the structure updates run in step_pre_optimizer, as in the official loop

    def _zero_stats(self, state, n, dev):
        state["grad2d"] = torch.zeros(n, device=dev)
        state["count"] = torch.zeros(n, device=dev)

    @torch.no_grad()
    def _add_stats(self, state, info):
        ext = state["scene_scale"]
        g = info["means2d"].grad.clone()
        g[..., 0] *= info["width"] / 2.0 * info["n_cameras"]
        g[..., 1] *= info["height"] / 2.0 * info["n_cameras"]
        depth = info["depths"]                                         # [C, N] view-space z
        scale = torch.minimum(torch.ones_like(depth), (depth / (self.depth_threshold * ext)) ** 2)
        g = g * scale[..., None]
        pixels = state["render_stats"](info)["pixel_count"]          # [C, N]
        vis = (info["radii"] > 0.0).all(dim=-1)
        gs = torch.where(vis)[1]
        state["grad2d"].index_add_(0, gs, g[vis].norm(dim=-1) * pixels[vis])
        state["count"].index_add_(0, gs, pixels[vis])

    @torch.no_grad()
    def _densify_and_prune(self, params, optimizers, state, it):
        ext = state["scene_scale"]
        grads = state["grad2d"] / state["count"]
        grads[grads.isnan()] = 0.0
        n0 = len(params["means"])
        # densify_and_clone
        clone = (grads >= self.grad_threshold) & \\
            (torch.exp(params["scales"]).max(dim=1).values <= self.percent_dense * ext)
        if clone.any():
            duplicate(params=params, optimizers=optimizers, state={}, mask=clone)
        # densify_and_split (clones carry a zero padded gradient)
        n1 = len(params["means"])
        pad = torch.zeros(n1, device=grads.device)
        pad[:n0] = grads
        sp = (pad >= self.grad_threshold) & \\
            (torch.exp(params["scales"]).max(dim=1).values > self.percent_dense * ext)
        if sp.any():
            split(params=params, optimizers=optimizers, state={}, mask=sp, revised_opacity=False)
        prune = torch.sigmoid(params["opacities"].flatten()) < self.min_opacity
        if it > self.reset_every:
            prune |= torch.exp(params["scales"]).max(dim=1).values > 0.1 * ext
        if prune.any():
            remove(params=params, optimizers=optimizers, state={}, mask=prune)

    @torch.no_grad()
    def step_pre_optimizer(self, params, optimizers, state, step, info):
        it = step + 1
        n = len(params["means"])
        dev = params["means"].device
        if it >= self.densify_until:
            return
        if state["grad2d"] is None or state["grad2d"].shape[0] != n:
            self._zero_stats(state, n, dev)
        self._add_stats(state, info)
        if it > self.densify_from and it % self.densify_every == 0:
            self._densify_and_prune(params, optimizers, state, it)
            for p in params.values():      # densification_postfix re-creates every tensor
                p.grad = None
            self._zero_stats(state, len(params["means"]), dev)
            torch.cuda.empty_cache()
        if it % self.reset_every == 0:
            reset_opa(params=params, optimizers=optimizers, state={}, value=0.01)
'''

OPS = [{"op": "replace", "file": _FILE, "start_line": 28, "end_line": 114, "content": _PIXELGS}]
