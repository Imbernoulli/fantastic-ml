"""Baseline `mcmc_avg`: 3DGS-MCMC with iterate averaging -- the `mcmc` port below, unchanged, plus
Polyak-Ruppert averaging of the final iterates (Polyak & Juditsky, SIAM J. Control Optim. 1992):
after each step's structure update and position noise, every splat parameter tensor (means, log-scales,
quaternions, opacity logits, SH coefficients; the optimiser's own coordinates) is added to a running sum
over the last 1/30 of the run (1000 of 30000 steps, all after relocation and growth stop at 25000; the
sum restarts if a tensor changes shape), and at the last step the mean is written into the parameters
as the final model (non-finite entries keep the last iterate). The SGLD chain itself keeps running at
full step size. The averaging is not part of 3DGS-MCMC: its official code (ubc-vision/3dgs-mcmc
train.py) saves the last iterate, and gsplat's MCMCStrategy does the same.

The `mcmc` port:
3D Gaussian Splatting as Markov Chain Monte Carlo
(Kheradmand et al., NeurIPS 2024, arXiv:2404.09591).

Port of gsplat's MCMCStrategy (mcmc.py:66-214; identical in the pip gsplat 1.5.3
the image runs, which lacks only the optional noise_injection_stop_iter, default
"never") with its defaults: every 100 steps in (500, 25000) relocate dead
Gaussians (opacity <= 0.005) onto live ones sampled by opacity, then grow the
population by 5% up to the cap (`relocate` / `sample_add`, the paper's
opacity-preserving moves); every step perturb positions with opacity-gated noise
scaled by lr_means * noise_lr (5e5).

Two things the paper's method needs from outside the strategy, supplied the way
gsplat's simple_trainer does for its `mcmc` preset (examples/simple_trainer.py:
1535-1542): init_opa 0.5, init_scale 0.1, opacity_reg 0.01, scale_reg 0.01 (the
regularisers are Sec. 3.6's lambda_o = lambda_Sigma = 0.01; without them the paper's
Table 3 drops from 29.72 to 23.90 PSNR), and the means learning rate, which
simple_trainer passes as `lr=schedulers[0].get_last_lr()[0]` and which is read here
from the same optimizer after the scheduler step.

Cap: `state["gaussian_budget"]`, the scene's 3DGS Gaussian count -- the paper's own
protocol ("we simply set the number of Gaussians used in the original 3DGS and set
it as our maximum number of Gaussians").
"""

_FILE = "gsplat/custom_strategy.py"

_MCMC = '''@dataclass
class CustomStrategy(Strategy):
    """3DGS-MCMC (Kheradmand et al., NeurIPS 2024), as in gsplat's MCMCStrategy:
    Gaussians are samples of an SGLD chain; dead ones are relocated onto live
    ones and the population grows 5% per round up to the Gaussian budget."""

    init_opa: float = 0.5
    init_scale: float = 0.1
    opacity_reg: float = 0.01
    scale_reg: float = 0.01

    noise_lr: float = 5e5
    refine_start_iter: int = 500
    refine_stop_iter: int = 25_000
    refine_every: int = 100
    min_opacity: float = 0.005
    # iterate averaging over the final 1/30 of the run (Polyak-Ruppert)
    avg_frac: float = 1.0 / 30.0
    avg_total_steps: int = 30_000

    def initialize_state(self, scene_scale: float = 1.0) -> Dict[str, Any]:
        n_max = 51
        binoms = torch.zeros((n_max, n_max))
        for n in range(n_max):
            for k in range(n + 1):
                binoms[n, k] = math.comb(n, k)
        return {"binoms": binoms}

    def check_sanity(self, params, optimizers):
        super().check_sanity(params, optimizers)
        for key in ["means", "scales", "quats", "opacities"]:
            assert key in params, f"{key} is required in params but missing."

    def step_pre_backward(self, params, optimizers, state, step, info):
        pass

    def step_post_backward(self, params, optimizers, state, step, info, packed=False):
        state["binoms"] = state["binoms"].to(params["means"].device)
        binoms = state["binoms"]
        cap_max = int(state["gaussian_budget"])
        if (
            step < self.refine_stop_iter
            and step > self.refine_start_iter
            and step % self.refine_every == 0
        ):
            self._relocate_gs(params, optimizers, binoms)
            self._add_new_gs(params, optimizers, binoms, cap_max)
            torch.cuda.empty_cache()
        lr = optimizers["means"].param_groups[0]["lr"]
        inject_noise_to_position(params=params, optimizers=optimizers, state={},
                                 scaler=lr * self.noise_lr)
        self._average(params, step)

    @torch.no_grad()
    def _average(self, params, step):
        """Ergodic mean of the last iterates (in the optimiser's own coordinates), written at the last step."""
        T = int(self.avg_total_steps)
        k = max(1, min(int(round(self.avg_frac * T)), T - int(self.refine_stop_iter)))
        if step < T - k:
            return
        avg = getattr(self, "_avg", None)
        if avg is None or any(avg[key].shape != p.shape for key, p in params.items()):
            self._avg = {key: torch.zeros_like(p) for key, p in params.items()}
            self._avg_n = 0
        for key, p in params.items():
            self._avg[key] += p.detach()
        self._avg_n += 1
        if step == T - 1:
            for key, p in params.items():
                mean = self._avg[key] / self._avg_n
                p.data.copy_(torch.where(torch.isfinite(mean), mean, p.data))
            self._avg = None

    @torch.no_grad()
    def _relocate_gs(self, params, optimizers, binoms):
        opacities = torch.sigmoid(params["opacities"].flatten())
        dead_mask = opacities <= self.min_opacity
        n_gs = dead_mask.sum().item()
        if n_gs > 0:
            relocate(params=params, optimizers=optimizers, state={}, mask=dead_mask,
                     binoms=binoms, min_opacity=self.min_opacity)
        return n_gs

    @torch.no_grad()
    def _add_new_gs(self, params, optimizers, binoms, cap_max):
        current_n_points = len(params["means"])
        n_target = min(cap_max, int(1.05 * current_n_points))
        n_gs = max(0, n_target - current_n_points)
        if n_gs > 0:
            sample_add(params=params, optimizers=optimizers, state={}, n=n_gs,
                       binoms=binoms, min_opacity=self.min_opacity)
        return n_gs
'''

OPS = [{"op": "replace", "file": _FILE, "start_line": 28, "end_line": 114, "content": _MCMC}]
