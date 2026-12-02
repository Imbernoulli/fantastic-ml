"""Baseline `decomp_dens`: Decomposing Densification in Gaussian Splatting for Faster
3D Scene Reconstruction (Huang, Liu, Wong, AAAI 2026, arXiv:2507.20239).

No code is released; this is a port from the paper (v1, 27 Jul 2025), following
the paper-port precedent of sibling tasks. The method, as the paper states it
(Sec. "Methodology" and "Implementation details"), on the 3DGS code base:

* global-to-local densification (G2L): during the low-resolution phase only the
  split operation densifies; the clone operation is re-introduced once training
  is back at full resolution;
* energy-guided coarse-to-fine resolution schedule (C2F): E_r = ||E(D_r(I))||_1 x
  r^2, E = |FFT2| of the image, D_r = bilinear downscaling by r with
  anti-aliasing; T_r = round(E_r / E_1 x T_densify), r in {1, ..., K}; training runs
  at 1/r resolution from T_{r+1} to T_r, from r = K down to r = 1
  (``train_downscale``);
* densification extended to T_densify = 25000 iterations; K = 8;
* adaptive opacity pruning: tau = min(alpha_sorted[floor(N p)], tau_u) with
  p = 0.03, tau_u = 0.05, replacing the fixed 0.005 threshold;
* the position learning rate is kept constant while training at reduced
  resolution and decays after full resolution is restored (``learning_rates``).

Everything else is the 3DGS adaptive density control the paper builds on
(densify every 100 iterations from 500, gradient threshold 2e-4, clone if
largest scale <= 0.01 x extent else split into two samples with scales / 1.6,
prune after iteration 3000 also world scale > 0.1 x extent (3DGS's screen-size test
never fires, see `pixelgs`), opacities reset to <= 0.01 every 3000 iterations,
SH degree = iteration // 1000), with structure updates after the backward pass
and before the optimizer step at iteration = step + 1, as in the 3DGS loop.

UNSTATED CHOICES (the paper does not specify them; each is the simplest reading):
  1. the C2F energy is computed on every training image at the training
     resolution, summed over colour channels, unnormalised FFT, and aggregated as
     the ratio of sums over the training images (one schedule per scene);
  2. "only split" during the low-resolution phase = clone candidates are not
     densified (they are not converted into splits); the phase boundary is T_2,
     the iteration where r = 1 starts (the paper's ablation uses T_2 as the G2L
     boundary);
  3. adaptive pruning runs at every densification step (every 100 iterations up to
     25000) in place of 3DGS's opacity test; the 3DGS world-size test is kept;
  4. opacity reset every 3000 iterations while densifying (up to 24000), as the
     3DGS loop does with densify_until = 25000;
  5. position lr: constant 1.6e-4 x extent until T_2, then the 3DGS exponential
     decay to 1.6e-6 x extent over [T_2, 30000];
  6. the SH-degree schedule is not tied to resolution (3DGS's).
DEVIATIONS:
  a. the paper's base is "3DGS-accel" (3DGS + Taming-3DGS's per-splat backward and
     sparse Adam, both speed components); the task's loop runs dense Adam and
     gsplat's rasteriser for every arm;
  b. the training image at 1/r is the fixed loop's f x f average pooling (an
     anti-aliased box downscale) rather than bilinear-with-anti-aliasing; the
     energy schedule itself uses bilinear-with-anti-aliasing as the paper states;
  c. the task's per-scene Gaussian budget (the loop trims to it; the method is
     uncapped and in the paper ends below 3DGS counts).
"""

_FILE = "gsplat/custom_strategy.py"

_DD = '''@dataclass
class CustomStrategy(Strategy):
    """Decomposing Densification (Huang et al., AAAI 2026): split-only growth at
    low resolution, clone-and-split once an energy-guided coarse-to-fine schedule
    reaches full resolution, and adaptive-threshold opacity pruning."""

    init_opa: float = 0.1
    init_scale: float = 1.0
    opacity_reg: float = 0.0
    scale_reg: float = 0.0

    grad_threshold: float = 0.0002
    percent_dense: float = 0.01
    densify_from: int = 500
    densify_until: int = 25_000
    densify_every: int = 100
    reset_every: int = 3000
    max_scale_factor: int = 8
    prune_ratio: float = 0.03
    prune_upper: float = 0.05
    position_lr_init: float = 0.00016
    position_lr_final: float = 0.0000016
    total_steps: int = 30_000

    def initialize_state(self, scene_scale: float = 1.0) -> Dict[str, Any]:
        # the loop adds train_views / render / budget to this same dict before step 0
        self._state = {"grad2d": None, "count": None, "T": None, "scene_scale": scene_scale}
        return self._state

    _state = None

    def check_sanity(self, params, optimizers):
        super().check_sanity(params, optimizers)
        for key in ["means", "scales", "quats", "opacities", "sh0", "shN"]:
            assert key in params, f"{key} is required in params but missing."

    def sh_degree(self, step):
        return min((step + 1) // 1000, 3)

    # ---- coarse-to-fine schedule ---------------------------------------------------
    @torch.no_grad()
    def _schedule(self):
        st = self._state
        if st["T"] is None:
            views = st["train_views"]
            K = self.max_scale_factor
            E = torch.zeros(K + 1, dtype=torch.float64)
            dev = "cuda"
            for i in range(len(views)):
                img = views[i]["image"].to(dev).float().permute(2, 0, 1)[None] / 255.0   # [1, C, H, W]
                for r in range(1, K + 1):
                    ir = img if r == 1 else F.interpolate(img, scale_factor=1.0 / r, mode="bilinear",
                                                          antialias=True, align_corners=False)
                    E[r] += float(torch.fft.fft2(ir).abs().sum()) * r * r
            T = {r: int(round(float(E[r] / E[1]) * self.densify_until)) for r in range(1, K + 1)}
            st["T"] = T
            print("DECOMP_DENS: T_r = " + " ".join(f"{r}:{T[r]}" for r in range(K, 0, -1)), flush=True)
        return st["T"]

    def train_downscale(self, step):
        T = self._schedule()
        for r in range(self.max_scale_factor, 1, -1):
            if step < T[r]:
                return r
        return 1

    def _full_res_from(self):
        return self._schedule()[2]

    def learning_rates(self, step):
        t2 = self._full_res_from()
        if step < t2:
            lr = self.position_lr_init
        else:
            t = (step - t2) / max(1, self.total_steps - t2)
            lr = math.exp(math.log(self.position_lr_init) * (1 - t) + math.log(self.position_lr_final) * t)
        return {"means": lr}

    def step_pre_backward(self, params, optimizers, state, step, info):
        info["means2d"].retain_grad()

    def step_post_backward(self, params, optimizers, state, step, info, packed=False):
        pass   # the structure updates run in step_pre_optimizer, as in the 3DGS loop

    def _zero_stats(self, state, n, dev):
        state["grad2d"] = torch.zeros(n, device=dev)
        state["count"] = torch.zeros(n, device=dev)

    @torch.no_grad()
    def _densify_and_prune(self, params, optimizers, state, it, step):
        ext = state["scene_scale"]
        grads = state["grad2d"] / state["count"]
        grads[grads.isnan()] = 0.0
        n0 = len(params["means"])
        if step >= self._full_res_from():           # local refinement phase: clones too
            clone = (grads >= self.grad_threshold) & \\
                (torch.exp(params["scales"]).max(dim=1).values <= self.percent_dense * ext)
            if clone.any():
                duplicate(params=params, optimizers=optimizers, state={}, mask=clone)
        n1 = len(params["means"])
        pad = torch.zeros(n1, device=grads.device)
        pad[:n0] = grads
        sp = (pad >= self.grad_threshold) & \\
            (torch.exp(params["scales"]).max(dim=1).values > self.percent_dense * ext)
        if sp.any():
            split(params=params, optimizers=optimizers, state={}, mask=sp, revised_opacity=False)
        # adaptive opacity threshold
        opa = torch.sigmoid(params["opacities"].flatten())
        k = int(len(opa) * self.prune_ratio)
        tau = min(float(torch.sort(opa).values[k]), self.prune_upper)
        prune = opa < tau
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
        g = info["means2d"].grad.clone()
        g[..., 0] *= info["width"] / 2.0 * info["n_cameras"]
        g[..., 1] *= info["height"] / 2.0 * info["n_cameras"]
        vis = (info["radii"] > 0.0).all(dim=-1)
        gs = torch.where(vis)[1]
        state["grad2d"].index_add_(0, gs, g[vis].norm(dim=-1))
        state["count"].index_add_(0, gs, torch.ones_like(gs, dtype=torch.float32))
        if it > self.densify_from and it % self.densify_every == 0:
            self._densify_and_prune(params, optimizers, state, it, step)
            for p in params.values():      # densification_postfix re-creates every tensor
                p.grad = None
            self._zero_stats(state, len(params["means"]), dev)
            torch.cuda.empty_cache()
        if it % self.reset_every == 0:
            reset_opa(params=params, optimizers=optimizers, state={}, value=0.01)


import torch.nn.functional as F  # noqa: E402
'''

OPS = [{"op": "replace", "file": _FILE, "start_line": 28, "end_line": 114, "content": _DD}]
