"""Baseline `improving_adc`: Improving Adaptive Density Control for 3D Gaussian
Splatting (Grubert, Barthel, Hilsmann, Eisert, VISAPP 2025, arXiv:2503.14274).

Port of the official implementation, fraunhoferhhi/Improving-ADC-3DGS@65901d8c
(repo HEAD), with its defaults (`train.py` L34-150, `scene/__init__.py` L71-115
own_distance, `scene/gaussian_model.py` densify_and_clone / densify_and_split /
densify_and_prune / add_densification_stats / reset_opacity,
`arguments/__init__.py`). It is built on Pixel-GS (its `pixels` counter and depth
gradient scaling are kept) and adds the paper's three changes, labelled in the
code by section:

* 4.1 corrected scene extent: E = the mean distance of the SfM points from the
  mean training-camera position; E replaces the camera extent in the
  clone / split scale test (percent_dense 0.01) and as the position learning-rate
  scale (1.6e-4 x E -> 1.6e-6 x E, exponential, via ``learning_rates``); the
  Pixel-GS depth scaling keeps the camera extent (0.37 x extent);
* 4.2 exponentially ascending gradient threshold: from 1e-4 to 4e-4 over the 145
  densification steps (x 4^(1/145) before each step);
* 4.3 significance-aware pruning: of the Gaussians with opacity < 0.005 only those
  whose summed blending weight sum_p alpha T since the previous densification
  (official: the gradient of a zero "fake colour" render; here
  ``render_stats``'s ``weight_sum`` of the training render) is below the
  N_prune / N quantile of the pre-densification Gaussians are pruned; no size
  pruning (deactivated in the official code);
* clone and split use Bulo et al.'s opacity correction 1 - sqrt(1 - alpha) (for a
  clone on parent and copy, for a split on both children);
* Pixel-GS statistics: pixel-count-weighted view-space gradient, the gradient of
  Gaussians near the camera scaled by min(1, (depth / (0.37 x extent))^2);
  every 100 iterations in (500, 15000); opacities reset to <= 0.01 every 3000;
  SH degree = iteration // 1000; the 3DGS optimiser otherwise.

Structure updates run after the backward pass and before the optimizer step
(`step_pre_optimizer`), at the official iteration numbers (iteration = step + 1);
the re-created tensors carry no gradient, so that iteration's update skips them.

PROVENANCE -- faithful to the official code except:
  1. renderer: the task's gsplat rasteriser (alpha clamp 0.999 instead of 0.99,
     its own visibility test) for the training render, pixel counts and
     blending-weight sums;
  2. the camera extent is the fixed loop's scene scale (all cameras; 3DGS uses
     the training cameras); E uses the training cameras' mean position, as
     official;
  3. the fixed loop's initialisation (gsplat simple_trainer: random quaternions),
     SSIM-valid loss, the position-lr schedule's step offset, and the task's
     per-scene Gaussian budget (the loop trims to it; the method is uncapped);
  4. the pruning quantile's fraction is capped at 1 (torch.quantile would raise).
"""

_FILE = "gsplat/custom_strategy.py"

_IADC = '''@dataclass
class CustomStrategy(Strategy):
    """Improving ADC (Grubert et al., VISAPP 2025): Pixel-GS densification with a
    scene extent from the SfM points, an exponentially rising gradient threshold
    and pruning that keeps low-opacity Gaussians with large blending weight."""

    init_opa: float = 0.1
    init_scale: float = 1.0
    opacity_reg: float = 0.0
    scale_reg: float = 0.0

    percent_dense: float = 0.01
    min_opacity: float = 0.005
    densify_from: int = 500
    densify_until: int = 15_000
    densify_every: int = 100
    reset_every: int = 3000
    depth_threshold: float = 0.37
    thr_start: float = 0.0001
    thr_end: float = 0.0004
    position_lr_init: float = 0.00016
    position_lr_final: float = 0.0000016
    total_steps: int = 30_000

    def initialize_state(self, scene_scale: float = 1.0) -> Dict[str, Any]:
        n_steps = (self.densify_until - self.densify_from) // self.densify_every
        # the loop adds train_views / render / budget to this same dict before step 0
        self._state = {"grad2d": None, "count": None, "alpha_sum": None, "extent_E": None,
                       "thr": self.thr_start, "thr_factor": (self.thr_end / self.thr_start) ** (1.0 / n_steps),
                       "scene_scale": scene_scale}
        return self._state

    def check_sanity(self, params, optimizers):
        super().check_sanity(params, optimizers)
        for key in ["means", "scales", "quats", "opacities", "sh0", "shN"]:
            assert key in params, f"{key} is required in params but missing."

    def sh_degree(self, step):
        return min((step + 1) // 1000, 3)

    def _extent(self, state):
        # 4.1 own_distance: mean distance of the SfM points from the mean training-camera position
        if state.get("extent_E") is None:
            sc = state["train_views"].scene
            centre = sc.camtoworlds[:, :3, 3].mean(axis=0)
            d = ((sc.points - centre[None]) ** 2).sum(axis=1) ** 0.5
            state["extent_E"] = float(d.mean())
        return state["extent_E"]

    def learning_rates(self, step):
        # position lr x E (spatial_lr_scale = E), given in the loop's scene-scale units
        E = self._extent(self._state)
        t = step / self.total_steps
        lr = math.exp(math.log(self.position_lr_init) * (1 - t) + math.log(self.position_lr_final) * t)
        return {"means": lr * E / self._state["scene_scale"]}

    _state = None

    def step_pre_backward(self, params, optimizers, state, step, info):
        info["means2d"].retain_grad()

    def step_post_backward(self, params, optimizers, state, step, info, packed=False):
        pass   # the structure updates run in step_pre_optimizer, as in the official loop

    def _zero_stats(self, state, n, dev):
        state["grad2d"] = torch.zeros(n, device=dev)
        state["count"] = torch.zeros(n, device=dev)

    @torch.no_grad()
    def _add_stats(self, state, info, st):
        ext = state["scene_scale"]                       # Pixel-GS keeps the camera extent ("old_extent")
        g = info["means2d"].grad.clone()
        g[..., 0] *= info["width"] / 2.0 * info["n_cameras"]
        g[..., 1] *= info["height"] / 2.0 * info["n_cameras"]
        depth = info["depths"]
        scale = torch.minimum(torch.ones_like(depth), (depth / (self.depth_threshold * ext)) ** 2)
        g = g * scale[..., None]
        pixels = st["pixel_count"]
        vis = (info["radii"] > 0.0).all(dim=-1)
        gs = torch.where(vis)[1]
        state["grad2d"].index_add_(0, gs, g[vis].norm(dim=-1) * pixels[vis])
        state["count"].index_add_(0, gs, pixels[vis])

    @torch.no_grad()
    def _densify_and_prune(self, params, optimizers, state, thr):
        E = self._extent(state)
        grads = state["grad2d"] / state["count"]
        grads[grads.isnan()] = 0.0
        n0 = len(params["means"])
        metric = state["alpha_sum"]
        # densify_and_clone with the opacity correction on parent and copy
        clone = (grads >= thr) & (torch.exp(params["scales"]).max(dim=1).values <= self.percent_dense * E)
        if clone.any():
            a = torch.sigmoid(params["opacities"].data[clone])
            params["opacities"].data[clone] = torch.logit(1 - torch.sqrt(1 - a))
            duplicate(params=params, optimizers=optimizers, state={}, mask=clone)
        # densify_and_split (children: 1 - sqrt(1 - alpha))
        n1 = len(params["means"])
        pad = torch.zeros(n1, device=grads.device)
        pad[:n0] = grads
        sp = (pad >= thr) & (torch.exp(params["scales"]).max(dim=1).values > self.percent_dense * E)
        if sp.any():
            split(params=params, optimizers=optimizers, state={}, mask=sp, revised_opacity=True)
        # 4.3 significance-aware pruning, over the pre-densification Gaussians that were not split
        old_kept = ~sp[:n0]                       # old ids still present (clone parents keep theirs)
        scores = metric[old_kept]
        low = torch.sigmoid(params["opacities"].flatten()) < self.min_opacity
        prunes = int(low.sum().item())
        q = min(prunes / metric.shape[0], 1.0)
        quantile = torch.quantile(scores, q)
        mask = torch.zeros(len(params["means"]), dtype=torch.bool, device=grads.device)
        mask[:int(old_kept.sum().item())] = scores < quantile      # they lead the array, in order
        mask &= low
        if mask.any():
            remove(params=params, optimizers=optimizers, state={}, mask=mask)

    @torch.no_grad()
    def step_pre_optimizer(self, params, optimizers, state, step, info):
        it = step + 1
        n = len(params["means"])
        dev = params["means"].device
        if it >= self.densify_until:
            return
        if state["grad2d"] is None or state["grad2d"].shape[0] != n:
            self._zero_stats(state, n, dev)
        st = state["render_stats"](info)
        a = st["weight_sum"][0]
        state["alpha_sum"] = a if state["alpha_sum"] is None else state["alpha_sum"] + a
        self._add_stats(state, info, st)
        if it > self.densify_from and it % self.densify_every == 0:
            state["thr"] *= state["thr_factor"]                       # 4.2
            self._densify_and_prune(params, optimizers, state, state["thr"])
            for p in params.values():      # densification_postfix re-creates every tensor
                p.grad = None
            state["alpha_sum"] = None                                 # 4.3 reset after densification
            self._zero_stats(state, len(params["means"]), dev)
            torch.cuda.empty_cache()
        if it % self.reset_every == 0:
            reset_opa(params=params, optimizers=optimizers, state={}, value=0.01)
'''

OPS = [{"op": "replace", "file": _FILE, "start_line": 28, "end_line": 114, "content": _IADC}]
