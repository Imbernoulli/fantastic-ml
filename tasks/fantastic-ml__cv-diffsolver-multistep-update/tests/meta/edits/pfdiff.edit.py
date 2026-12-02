"""PFDiff baseline: past-and-future-score timestep skipping on DDIM.

Wang, Cai, Li, Peng, Su, "PFDiff: Training-Free Acceleration of Diffusion
Models Combining Past and Future Scores", ICLR 2025, arXiv:2408.08822;
official code onefly123/PFDiff@e63fd30f.

Each step starts from the current state x_i on a fine grid. The PAST score
(the one evaluated at the previous step) moves x_i one fine level ahead to a
"springboard"; the model is evaluated there (the FUTURE score), and that
score is used for a first-order (DDIM) jump of k+1 fine levels from x_i. One
evaluation per step; the first step is a plain DDIM step.

Ported from uncondition/ddim-main/functions/denoising_PFDiff_2_1.py
(`generalized_steps`, eta = 0), i.e. PFDiff-k_h with k = 2, h = 1, whose
fine grid has 3*NFE - 2 intervals (run_cifar.sh: T_STEP = STEP*3 - 2). In the
sigma parameterisation of these checkpoints DDIM's transfer
p_theta_any(eps, x, t -> s) is x + (sigma_s - sigma_t) * eps exactly, with
eps = (x - D(x; sigma_t)) / sigma_t.

Provenance -- deviations:
* configuration: the paper's headline numbers take, per NFE, the best of six
  configurations (k = 1, 2, 3, h <= k) by measured FID (App. C; App. D.6: 5k
  samples find the same optimum as 50k). Picking by the score is not available
  to a solver at run time, so the choice was made offline on validation captions
  of the latent text-to-image model (never the scored ones) and is written as a
  budget rule: latent models with more than 6 steps use h = k (PFDiff-2_2, the
  same fine grid), everything else k = 2, h = 1, the configuration the paper
  states "can always improve the baseline's sampling quality within the range of
  4~20 NFEs" (App. C / Sec. 4.3); pixel models were not selected on;
* fine grid: the official code steps discrete DDPM timesteps with the skip
  type its run scripts set per dataset -- uniform for the 64x64 datasets
  (run_celebA.sh, run_church.sh, run_bedroom.sh; ImageNet-64
  timestep_respacing ddimN), quadratic for CIFAR-10 (run_cifar.sh). These
  pixel checkpoints are continuous-time, so there the same grids are taken in
  continuous VP time with the toolbox's own `time_uniform` schedule (rho = 1 =
  uniform, rho = 2 = quadratic; solver_utils.get_schedule); the latent
  (discrete-time LDM) model uses the uniform skip over its own training
  timesteps (the `discrete` schedule); 3*NFE - 2 intervals.
The update rule itself is line-for-line the official one.
* (k, h): the sampler is written for every official configuration PFDiff-k_h (k <= 3,
  h <= k; ldm/models/diffusion/PFDiff_{1,2_1,2_2,3_1,3_2,3_3}.py: fine grid of
  (k+1)*NFE - k intervals, springboard h fine levels ahead with the past score, jump
  k+1 levels with the future score); CPU check against the six official ddim_sampling
  bodies on a stub model: max |diff| 3.6e-14, same evaluation times. The constants
  _PFD_K, _PFD_H give the default configuration.

Text-to-image latent U-Net (Stable Diffusion v1.5, guided at 7.5): the latent-model path
above (uniform skip over the model's own discrete timesteps, DDIM base, k = 2, h = 1) --
the paper's own Stable Diffusion setting (Tab. 7: sd-v1-4, s = 7.5, "uniform" time
steps, DDIM + PFDiff).
"""

_FILE = "diff-sampler/custom_solver.py"

_CONTENT = '''import solver_utils as _su  # vendored toolbox: get_schedule

_PFD_K, _PFD_H = 2, 1                       # PFDiff-k_h (k <= 3, h <= k); see the edit's provenance


def sample(latents, nfe, sigma_min, sigma_max, grid, denoise):
    """PFDiff-k_h on DDIM: one evaluation per step, springboard from the past score."""
    k, h = _PFD_K, _PFD_H
    n_fine = (k + 1) * nfe - k
    try:                                    # latent model: uniform skip over its own discrete timesteps
        lv = grid(n_fine, "discrete")
        if nfe > 6:                         # larger budgets on a latent model: springboard h = k (same grid)
            h = k
    except ValueError:                      # continuous-time pixel model: the same skip in VP time
        rho = 2 if latents.shape[-1] <= 32 else 1   # "quad" skip for 32 px models, "uniform" otherwise
        lv = _su.get_schedule(n_fine + 1, sigma_min, sigma_max, device=latents.device,
                              schedule_type="time_uniform", schedule_rho=rho)

    def ddim(eps, x, i, j):                 # p_theta_any(eps, x, level i -> level j), eta = 0
        return x + (lv[j] - lv[i]) * eps

    x = latents * lv[0]
    eps = (x - denoise(x, lv[0])) / lv[0]   # first step: plain DDIM to the next fine level
    x = ddim(eps, x, 0, 1)
    p = 1
    for _ in range(nfe - 1):
        x_sb = ddim(eps, x, p, p + h)                          # springboard from the past score
        eps = (x_sb - denoise(x_sb, lv[p + h])) / lv[p + h]    # future score
        x = ddim(eps, x, p, p + k + 1)                         # jump k + 1 fine levels from x_p
        p += k + 1
    return x
'''

OPS = [{"op": "replace", "file": _FILE, "start_line": 74, "end_line": 84, "content": _CONTENT}]
