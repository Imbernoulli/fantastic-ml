"""AMED-Plugin baseline: a learned mean-direction step inserted into a multistep solver.

Zhou, Chen, Chen, Wang, "Fast ODE-based Sampling for Diffusion Models in Around
5 Steps", CVPR 2024, arXiv:2312.00094; official code zju-pi/diff-sampler @
68d5ce42, `amed-solver-main/` (vendored next to this task's toolbox).

Every student step from t_n to t_{n+1} is split at an intermediate time
t_mid = t_{n+1}^r t_n^(1-r): the base multistep solver moves x to t_mid with the
derivative it has, the network is queried at t_mid, and that derivative (scaled
by c_n) completes the step. r and c_n are predicted PER IMAGE by a ~9k-weight
network g_phi from the U-Net bottleneck feature recorded during the step's
first evaluation plus the two times, so N student levels cost 2(N-1)
evaluations, one fewer with the analytical first step (AFS).

Ported from (all paths under amed-solver-main/):
* predictor -- training/networks.py:57-154 (`AMED_predictor`: positional time
  embedding of 8 channels with endpoint, map_layer0 8->8 xavier-uniform,
  bottleneck encoder 64->128->4 with SiLU, fc_r and fc_scale_dir heads on
  [bottleneck(4), emb(t_cur)(8), emb(t_next)(8)], sigmoid; c_n in
  [1 - scale_dir, 1 + scale_dir]); the bottleneck input is the channel mean of
  the 8x8 block AMED hooks (solvers_amed.py:7-18, `init_hook`: the last 8x8
  encoder block of the EDM U-Nets, the LDM U-Net's middle block), detached;
  zeros on an AFS step (`get_amed_prediction`, :22-55);
* samplers -- solvers_amed.py:262-396 (`ipndm_sampler` with AMED_predictor,
  max_order 4) for the pixel models and :502-604 (`dpm_pp_sampler` with
  AMED_predictor, data/noise prediction, lower_order_final) for the latent
  model, with solver_utils.py:90-162 (`dpm_pp_update`, with its `scale`);
* teacher / loss -- training/loss.py (`AMED_loss`: teacher = the same solver
  without the predictor on (M + 1)(N - 1) + 1 levels of the same schedule, its
  states at the student levels as targets; per-step L2 loss of the student step
  started from the previous student state; `get_teacher_traj`);
* training -- training/training_loop.py:165-217 (fresh latents per round,
  teacher trajectory under no_grad (under autocast for the LDM), one Adam step
  per student step with nan_to_num on the gradients, the multistep student
  continues from its own output) and train.py defaults (Adam lr 5e-3, betas
  0.9 / 0.999, eps 1e-8, total_kimg 10, TF32 off);
* recipes -- launch.sh: FFHQ-64 and ImageNet-64 (A.2, A.3): AMED-Plugin on
  iPNDM, teacher iPNDM, M = 2, scale_dir 0.01, scale_time 0, polynomial rho 7,
  max_order 4, batch 64; latent LSUN-Bedroom (A.4): AMED-Plugin on
  DPM-Solver++, teacher DPM-Solver++, M = 2, scale_dir 0.01, scale_time 0,
  `discrete` schedule rho 1, max_order 3, predict_x0 False, lower_order_final,
  batch 64. AFS on at odd NFE, off at even NFE (paper App. B: "once AFS is used,
  the total NFE becomes odd"; Tab. 10/11 report even NFE without AFS), so
  N = (nfe + afs) / 2 + 1 student levels.

Provenance -- faithful, no deviations in the method or its hyperparameters.
Execution notes: the 64 latents of a training round are drawn on one GPU (the
official run spreads 16 per GPU over 4 GPUs with DDP, which averages the same
per-image gradients); for the latent model the round is processed in 4 chunks
of 16, each with its own solver history, exactly as the 4 DDP ranks do; the
predictor's initialisation uses a fixed seed (the official script draws a
random one). The bottleneck reaches the solver through `denoise(..., features=
True)`, recorded during the same counted evaluation (AMED's forward hook).
Predictor: 8,950 numbers.

Text-to-image flow model (FLUX.2 [klein] base): the paper's Stable Diffusion
recipe (launch.sh A.5, text-to-image with classifier-free guidance):
AMED-Plugin on DPM-Solver (noise prediction, predict_x0 False), teacher the same
solver, M = 2, scale_dir 0, scale_time 0.2 (the predictor's fc_scale_time head:
the intermediate evaluation is queried at s_t * t_mid, s_t in [0.8, 1.2]), the
model's own `discrete` schedule (here the pipeline schedule), max_order 2,
lower_order_final, batch 32, Adam 5e-3. Exponential-integrator updates are the
same in every parameterisation, so the toolbox's DPM-Solver runs on the EDM
wrapper unchanged. Deviations: (1) the bottleneck is the flow transformer's
image-token stream after its double-stream blocks (32 x 32 tokens); its channel
mean is average-pooled to the 8 x 8 map the predictor reads (AMED's input is the
channel mean of an 8 x 8 U-Net block), so the predictor is unchanged;
(2) the teacher's levels nest inside the student's: the pipeline schedule's shift
depends on the step count, so the (M + 1)(N - 1) teacher intervals subdivide the
student's flow times (before the shift) uniformly with the student's shift, the
analogue of the LDM's nested uniform VP times; (3) total_kimg 5 -> _AMED_FLOW_KIMG
images to fit the fitting phase's wall-clock cap; batch processed in chunks of 8
with their own solver histories (as DDP ranks); (4) AFS follows the rule above
(odd NFE only), so the even budgets here run without it.

Text-to-image latent U-Net (Stable Diffusion v1.5, guided at 7.5 -- the model A.5 was
written for): launch.sh A.5 as written -- AMED-Plugin on DPM-Solver (noise prediction),
teacher the same solver, M = 2, scale_dir 0, scale_time 0.2, `discrete` schedule rho 1
(nested teacher levels in the model's VP time, as for LSUN), max_order 2,
lower_order_final, batch 32 (processed as 4 chunks of 8 with their own solver histories,
as A.5's 4 DDP ranks), total_kimg 5 (5,000 images), Adam 5e-3; the bottleneck is the
U-Net's middle block (8 x 8 at 512 px), as AMED hooks it. At 5 evaluations this is A.5's
own num_steps = 4 with AFS; at 8, num_steps = 5 without AFS (the even-NFE rule above).
No deviations.
"""

_FILE = "diff-sampler/custom_solver.py"

_CONTENT = '''import torch.nn.functional as _F

_AMED_M = 2                 # teacher levels inserted per student step (launch.sh, ipndm / dpmpp plugin)
_AMED_SCALE_DIR = 0.01      # c_n in [1 - 0.01, 1 + 0.01]
_AMED_HIDDEN, _AMED_NOISE_CH, _AMED_BOT_IN, _AMED_BOT_OUT = 128, 8, 64, 4


_AMED_FLOW_KIMG = 2048      # images in the flow-model fit (launch.sh A.5: total_kimg 5)


def _amed_cfg(nfe, latent, flow=False, text=False):
    afs = bool(nfe % 2)                                       # NFE = 2(N - 1) - afs
    cfg = dict(afs=afs, num_steps=(nfe + int(afs)) // 2 + 1, scale_dir=_AMED_SCALE_DIR, scale_time=0.0)
    if flow or text:     # launch.sh A.5 (text-conditioned, classifier-free guidance)
        cfg.update(solver="dpmpp", schedule="discrete", rho=1.0, max_order=2, predict_x0=False,
                   scale_dir=0.0, scale_time=0.2)
    elif latent:   # launch.sh A.4 (unconditional latent model)
        cfg.update(solver="dpmpp", schedule="discrete", rho=1.0, max_order=3, predict_x0=False)
    else:        # launch.sh A.2 / A.3 (pixel models)
        cfg.update(solver="ipndm", schedule="polynomial", rho=7.0, max_order=4, predict_x0=True)
    return cfg


def _amed_weight_init(shape, mode, fan_in, fan_out, gen):
    if mode == "xavier_uniform":
        return math.sqrt(6 / (fan_in + fan_out)) * (torch.rand(*shape, generator=gen) * 2 - 1)
    return math.sqrt(1 / fan_in) * torch.randn(*shape, generator=gen)            # kaiming_normal


class _AmedLinear(torch.nn.Module):
    def __init__(self, fin, fout, gen, init_mode="kaiming_normal"):
        super().__init__()
        self.weight = torch.nn.Parameter(_amed_weight_init([fout, fin], init_mode, fin, fout, gen))
        self.bias = torch.nn.Parameter(_amed_weight_init([fout], init_mode, fin, fout, gen) * 0)

    def forward(self, x):
        x = x @ self.weight.to(x.dtype).t()
        return x.add_(self.bias.to(x.dtype))


def _amed_pos_emb(x, num_channels=_AMED_NOISE_CH, max_positions=10000):
    freqs = torch.arange(start=0, end=num_channels // 2, dtype=torch.float32, device=x.device)
    freqs = freqs / (num_channels // 2 - 1)                                       # endpoint=True
    freqs = (1 / max_positions) ** freqs
    x = x.ger(freqs.to(x.dtype))
    return torch.cat([x.cos(), x.sin()], dim=1)


class _AmedPredictor(torch.nn.Module):
    """training/networks.py AMED_predictor (output_dim 1, scale_dir head, no scale_time head)."""

    def __init__(self, seed=0, scale_dir=_AMED_SCALE_DIR, scale_time=0.0):
        super().__init__()
        gen = torch.Generator().manual_seed(seed)
        self.scale_dir, self.scale_time = scale_dir, scale_time
        self.map_layer0 = _AmedLinear(_AMED_NOISE_CH, _AMED_NOISE_CH, gen, init_mode="xavier_uniform")
        self.enc_layer0 = _AmedLinear(_AMED_BOT_IN, _AMED_HIDDEN, gen)
        self.enc_layer1 = _AmedLinear(_AMED_HIDDEN, _AMED_BOT_OUT, gen)
        self.fc_r = _AmedLinear(2 * _AMED_NOISE_CH + _AMED_BOT_OUT, 1, gen)
        if scale_dir:
            self.fc_scale_dir = _AmedLinear(2 * _AMED_NOISE_CH + _AMED_BOT_OUT, 1, gen)
        if scale_time:
            self.fc_scale_time = _AmedLinear(2 * _AMED_NOISE_CH + _AMED_BOT_OUT, 1, gen)

    def _emb(self, t):
        e = _amed_pos_emb(t.reshape(1,))
        e = e.reshape(e.shape[0], 2, -1).flip(1).reshape(*e.shape)               # swap sin/cos
        return _F.silu(self.map_layer0(e))

    def forward(self, unet_bottleneck, t_cur, t_next):
        n = unet_bottleneck.shape[0]
        emb = torch.cat((self._emb(t_cur).repeat(n, 1), self._emb(t_next).repeat(n, 1)), dim=1)
        h = unet_bottleneck.reshape(n, -1)
        h = self.enc_layer1(_F.silu(self.enc_layer0(h)))
        out = torch.cat((h, emb), dim=1)
        r = torch.sigmoid(self.fc_r(out))
        one = torch.ones_like(r)
        scale_dir = (torch.sigmoid(self.fc_scale_dir(out)) / (1 / (2 * self.scale_dir)) + (1 - self.scale_dir)
                     if self.scale_dir else one)
        scale_time = (torch.sigmoid(self.fc_scale_time(out)) / (1 / (2 * self.scale_time)) + (1 - self.scale_time)
                      if self.scale_time else one)
        return r, scale_dir, scale_time


def _amed_predict(pred, t_cur, t_next, feat, use_afs, batch):
    """get_amed_prediction: channel-mean of the bottleneck (zeros on an AFS step) -> r, c_n, s_t."""
    if use_afs:
        enc = torch.zeros((batch, 8, 8), device=t_cur.device)
    else:
        enc = torch.mean(feat, dim=1)
        if enc.shape[-1] != 8:                                    # flow transformer: 32 x 32 tokens -> 8 x 8
            enc = _F.adaptive_avg_pool2d(enc[:, None].float(), 8)[:, 0]
    r, scale_dir, scale_time = pred(enc, t_cur, t_next)
    return r.reshape(-1, 1, 1, 1), scale_dir.reshape(-1, 1, 1, 1), scale_time.reshape(-1, 1, 1, 1)


def _amed_schedule(num_steps, sigma_min, sigma_max, device, schedule, rho, vp=None):
    """solver_utils.get_schedule ('polynomial'; 'discrete' through the LDM's VP time)."""
    step_indices = torch.arange(num_steps, device=device)
    if schedule == "polynomial":
        return (sigma_max ** (1 / rho) + step_indices / (num_steps - 1)
                * (sigma_min ** (1 / rho) - sigma_max ** (1 / rho))) ** rho
    vp_sigma, vp_sigma_inv = vp
    t_min = vp_sigma_inv(torch.as_tensor(sigma_min, device=device))
    t_max = vp_sigma_inv(torch.as_tensor(sigma_max, device=device))
    t_tmp = (t_max + step_indices / (num_steps - 1) * (t_min ** (1 / rho) - t_max)) ** rho
    return vp_sigma(t_tmp).to(device)


def _amed_ipndm(den, latents, t_steps, pred=None, afs=False, max_order=4, train=False, buffer_model=None,
                return_inters=False):
    """solvers_amed.ipndm_sampler (with or without the AMED predictor)."""
    x_next = latents * t_steps[0]
    inters = [x_next.unsqueeze(0)]
    buffer_model = buffer_model if train else []
    r = scale_dir = scale_time = None
    for i, (t_cur, t_next) in enumerate(zip(t_steps[:-1], t_steps[1:])):
        x_cur = x_next
        use_afs = (afs and len(buffer_model) == 0)
        feat = None
        if use_afs:
            d_cur = x_cur / ((1 + t_cur ** 2).sqrt())
        elif pred is not None:
            denoised, feat = den(x_cur, t_cur, features=True)
            feat = feat.detach()
            d_cur = (x_cur - denoised) / t_cur
        else:
            denoised = den(x_cur, t_cur)
            d_cur = (x_cur - denoised) / t_cur
        order = min(max_order, len(buffer_model) + 1)
        t_go = t_next
        if pred is not None:
            t_cur = t_cur.reshape(-1, 1, 1, 1)
            t_next = t_next.reshape(-1, 1, 1, 1)
            r, scale_dir, scale_time = _amed_predict(pred, t_cur, t_next, feat, use_afs, latents.shape[0])
            t_mid = (t_next ** r) * (t_cur ** (1 - r))
            t_go = t_mid
        if order == 1:
            x_next = x_cur + (t_go - t_cur) * d_cur
        elif order == 2:
            x_next = x_cur + (t_go - t_cur) * (3 * d_cur - buffer_model[-1]) / 2
        elif order == 3:
            x_next = x_cur + (t_go - t_cur) * (23 * d_cur - 16 * buffer_model[-1] + 5 * buffer_model[-2]) / 12
        else:
            x_next = x_cur + (t_go - t_cur) * (55 * d_cur - 59 * buffer_model[-1] + 37 * buffer_model[-2]
                                               - 9 * buffer_model[-3]) / 24
        if len(buffer_model) == max_order - 1:
            for k in range(max_order - 2):
                buffer_model[k] = buffer_model[k + 1]
            buffer_model[-1] = d_cur.detach()
        else:
            buffer_model.append(d_cur.detach())
        if pred is not None:
            order = min(max_order, len(buffer_model) + 1)
            denoised = den(x_next, scale_time * t_mid)
            d_cur = (x_next - denoised) / t_mid
            if order == 1:
                x_next = x_next + scale_dir * (t_next - t_mid) * d_cur
            elif order == 2:
                x_next = x_next + scale_dir * (t_next - t_mid) * (3 * d_cur - buffer_model[-1]) / 2
            elif order == 3:
                x_next = x_next + scale_dir * (t_next - t_mid) * (23 * d_cur - 16 * buffer_model[-1]
                                                                  + 5 * buffer_model[-2]) / 12
            else:
                x_next = x_next + scale_dir * (t_next - t_mid) * (55 * d_cur - 59 * buffer_model[-1]
                                                                  + 37 * buffer_model[-2] - 9 * buffer_model[-3]) / 24
            if len(buffer_model) == max_order - 1:
                for k in range(max_order - 2):
                    buffer_model[k] = buffer_model[k + 1]
                buffer_model[-1] = d_cur.detach()
            else:
                buffer_model.append(d_cur.detach())
        if return_inters:
            inters.append(x_next.unsqueeze(0))
    if return_inters:
        return torch.cat(inters, dim=0)
    if train:
        return x_next, buffer_model, [], r, scale_dir, scale_time
    return x_next


def _amed_dyn_threshold(x0):
    s = torch.quantile(torch.abs(x0).reshape((x0.shape[0], -1)), 0.995, dim=1)
    s = torch.maximum(s, torch.ones_like(s)).reshape(-1, *([1] * (x0.dim() - 1)))
    return torch.clamp(x0, -s, s) / s


def _amed_dpm_update(x, model_prev_list, t_prev_list, t, order, predict_x0=True, scale=1):
    """amed-solver-main solver_utils.dpm_pp_update (VE form, with the AMED direction scale)."""
    t = t.reshape(-1, 1, 1, 1)
    if order == 1:
        s = t_prev_list[-1].reshape(-1, 1, 1, 1)
        h = -t.log() + s.log()
        phi_1 = torch.expm1(-h) if predict_x0 else torch.expm1(h)
        m = model_prev_list[-1]
        return (t / s) * x - scale * phi_1 * m if predict_x0 else x - scale * t * phi_1 * m
    if order == 2:
        m1, m0 = model_prev_list[-2], model_prev_list[-1]
        t1, t0 = t_prev_list[-2].reshape(-1, 1, 1, 1), t_prev_list[-1].reshape(-1, 1, 1, 1)
        l1, l0, lt = -t1.log(), -t0.log(), -t.log()
        h_0, h = l0 - l1, lt - l0
        r0 = h_0 / h
        D1_0 = (1. / r0) * (m0 - m1)
        phi_1 = torch.expm1(-h) if predict_x0 else torch.expm1(h)
        if predict_x0:
            return (t / t0) * x - scale * (phi_1 * m0 + 0.5 * phi_1 * D1_0)
        return x - scale * (t * phi_1 * m0 + 0.5 * t * phi_1 * D1_0)
    if order == 3:
        m2, m1, m0 = model_prev_list[-3], model_prev_list[-2], model_prev_list[-1]
        t2, t1, t0 = (t_prev_list[-3].reshape(-1, 1, 1, 1), t_prev_list[-2].reshape(-1, 1, 1, 1),
                      t_prev_list[-1].reshape(-1, 1, 1, 1))
        l2, l1, l0, lt = -t2.log(), -t1.log(), -t0.log(), -t.log()
        h_1, h_0, h = l1 - l2, l0 - l1, lt - l0
        r0, r1 = h_0 / h, h_1 / h
        D1_0 = (1. / r0) * (m0 - m1)
        D1_1 = (1. / r1) * (m1 - m2)
        D1 = D1_0 + (r0 / (r0 + r1)) * (D1_0 - D1_1)
        D2 = (1. / (r0 + r1)) * (D1_0 - D1_1)
        phi_1 = torch.expm1(-h) if predict_x0 else torch.expm1(h)
        phi_2 = phi_1 / h + 1. if predict_x0 else phi_1 / h - 1.
        phi_3 = phi_2 / h - 0.5
        if predict_x0:
            return (t / t0) * x - scale * (phi_1 * m0 - phi_2 * D1 + phi_3 * D2)
        return x - scale * (t * phi_1 * m0 + t * phi_2 * D1 + t * phi_3 * D2)
    raise ValueError(f"Solver order must be 1 or 2 or 3, got {order}")


def _amed_dpmpp(den, latents, t_steps, pred=None, afs=False, max_order=3, predict_x0=False,
                lower_order_final=True, train=False, step_idx=None, n_levels=None, buffer_model=None,
                buffer_t=None, return_inters=False):
    """solvers_amed.dpm_pp_sampler (with or without the AMED predictor)."""
    x_next = latents * t_steps[0]
    inters = [x_next.unsqueeze(0)]
    buffer_model = buffer_model if train else []
    buffer_t = buffer_t if train else []
    num_steps = len(t_steps)
    if pred is not None:
        num_steps = 2 * n_levels - 1 if train else 2 * num_steps - 1
    r = scale_dir = scale_time = None
    for i, (t_cur, t_next) in enumerate(zip(t_steps[:-1], t_steps[1:])):
        x_cur = x_next
        step_cur = (2 * step_idx + 1 if train else 2 * i + 1) if pred is not None else i + 1
        use_afs = (afs and len(buffer_model) == 0)
        feat = None
        if use_afs:
            d_cur = x_cur / ((1 + t_cur ** 2).sqrt())
            denoised = x_cur - t_cur * d_cur
        elif pred is not None:
            denoised, feat = den(x_cur, t_cur, features=True)
            feat = feat.detach()
            d_cur = (x_cur - denoised) / t_cur
        else:
            denoised = den(x_cur, t_cur)
            d_cur = (x_cur - denoised) / t_cur
        buffer_model.append(_amed_dyn_threshold(denoised) if predict_x0 else d_cur)
        if pred is not None:
            t_cur = t_cur.reshape(-1, 1, 1, 1)
            t_next = t_next.reshape(-1, 1, 1, 1)
            r, scale_dir, scale_time = _amed_predict(pred, t_cur, t_next, feat, use_afs, latents.shape[0])
            t_mid = (t_next ** r) * (t_cur ** (1 - r))
        buffer_t.append(t_cur)
        t_next_temp = t_mid if pred is not None else t_next
        if lower_order_final:
            order = step_cur if step_cur < max_order else min(max_order, num_steps - step_cur)
        else:
            order = min(max_order, step_cur)
        x_next = _amed_dpm_update(x_cur, buffer_model, buffer_t, t_next_temp, order, predict_x0=predict_x0)
        if pred is not None:
            step_cur = step_cur + 1
            denoised = den(x_next, scale_time * t_mid)
            model_out = _amed_dyn_threshold(denoised) if predict_x0 else ((x_next - denoised) / t_mid)
            buffer_model.append(model_out)
            buffer_t.append(t_mid)
            if lower_order_final:
                order = step_cur if step_cur < max_order else min(max_order, num_steps - step_cur)
            else:
                order = min(step_cur, max_order)
            x_next = _amed_dpm_update(x_next, buffer_model, buffer_t, t_next, order, predict_x0=predict_x0,
                                      scale=scale_dir)
        buffer_model = [a.detach() for a in buffer_model[-3:]]
        buffer_t = [a.detach() for a in buffer_t[-3:]]
        if return_inters:
            inters.append(x_next.unsqueeze(0))
    if return_inters:
        return torch.cat(inters, dim=0)
    if train:
        return x_next, buffer_model, buffer_t, r, scale_dir, scale_time
    return x_next


def _amed_pack(pred):
    return {k.replace(".", "__"): v.detach().float() for k, v in pred.state_dict().items()}


def _amed_unpack(params, device):
    pred = _AmedPredictor(scale_dir=_AMED_SCALE_DIR if "fc_scale_dir__weight" in params else 0.0,
                          scale_time=0.2 if "fc_scale_time__weight" in params else 0.0)
    pred.load_state_dict({k.replace("__", "."): v for k, v in params.items()})
    return pred.to(device).eval().requires_grad_(False)


def _amed_is_latent(grid):
    try:
        grid(1, "discrete")
        return True
    except ValueError:
        return False


def distill(nfe, sigma_min, sigma_max, grid, make_batch, inception, info):
    """AMED training (training_loop.py + loss.py AMED_loss), 10 kimg, batch 64, Adam 5e-3."""
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    latent = bool(info["latent"])
    flow = info.get("native") == "flow"
    text = info.get("conditioning") == "text"
    cfg = _amed_cfg(nfe, latent, flow, text)
    n, M, batch, chunk = cfg["num_steps"], _AMED_M, 64, (16 if latent else 64)
    vp = (info["vp_sigma"], info["vp_sigma_inv"]) if latent and not flow else None
    smin, smax = float(sigma_min), float(sigma_max)                     # AMED_loss: net.sigma_min / max
    n_tea = (M + 1) * (n - 1) + 1
    if flow:
        batch, chunk, kimg = 32, 8, _AMED_FLOW_KIMG
        t_steps = grid(n - 1, "discrete")
        e = float(t_steps[1]) / (n - 2) if n > 2 else 1.0              # the pipeline shift exp(mu) of these levels
        u = 1.0 - torch.arange(n_tea, device=dev, dtype=torch.float64) / (n_tea - 1)
        t_tea = (e * u / (1 - u).clamp(min=1e-12)).clamp(min=smin, max=smax).float()
        t_tea[0], t_tea[-1] = t_steps[0], t_steps[-1]
    else:
        kimg = 10000
        if text:     # guided latent U-Net: launch.sh A.5 as written (batch 32, total_kimg 5; 4 ranks x 8)
            batch, chunk, kimg = 32, 8, 5000
        t_steps = _amed_schedule(n, smin, smax, dev, cfg["schedule"], cfg["rho"], vp)
        t_tea = _amed_schedule(n_tea, smin, smax, dev, cfg["schedule"], cfg["rho"], vp)
    tea_slice = [i * (M + 1) for i in range(1, n)]
    pred = _AmedPredictor(seed=0, scale_dir=cfg["scale_dir"], scale_time=cfg["scale_time"]).to(dev).train().requires_grad_(True)
    opt = torch.optim.Adam(pred.parameters(), lr=5e-3, betas=(0.9, 0.999), eps=1e-8)

    def solve(den, x_in, ts, train_pred=None, **kw):
        if cfg["solver"] == "ipndm":
            return _amed_ipndm(den, x_in, ts, pred=train_pred, afs=cfg["afs"] if train_pred is not None else False,
                               max_order=cfg["max_order"], **kw)
        return _amed_dpmpp(den, x_in, ts, pred=train_pred, afs=cfg["afs"] if train_pred is not None else False,
                           max_order=cfg["max_order"], predict_x0=cfg["predict_x0"], lower_order_final=True, **kw)

    seen = 0
    while seen < kimg:
        z, den_all = make_batch(batch)
        chunks = []
        for c0 in range(0, batch, chunk):
            idx = torch.arange(c0, c0 + chunk, device=dev)
            den = (lambda ii: (lambda x, t, features=False: den_all(x, t, rows=ii, features=features)))(idx) \\
                if chunk < batch else den_all
            lat = z[c0:c0 + chunk] * smax
            with torch.no_grad():                                           # get_teacher_traj
                ctx = torch.autocast("cuda") if latent and not flow else contextlib.nullcontext()
                with ctx:
                    traj = solve(den, lat / t_tea[0], t_tea, return_inters=True)
            chunks.append(dict(den=den, lat=lat, traj=traj[tea_slice].float(), buf=[], buf_t=[]))
        for step_idx in range(n - 1):
            opt.zero_grad(set_to_none=True)
            t_cur, t_next = t_steps[step_idx].reshape(1,), t_steps[step_idx + 1].reshape(1,)
            ts2 = (torch.cat([t_cur, t_next]) if flow else
                   _amed_schedule(2, t_next, t_cur, dev, cfg["schedule"], cfg["rho"], vp).reshape(-1))
            for c in chunks:
                if cfg["solver"] == "ipndm":
                    out, c["buf"], _, r, sd, st = solve(c["den"], c["lat"] / t_cur, ts2, train_pred=pred,
                                                        train=True, buffer_model=c["buf"])
                else:
                    out, c["buf"], c["buf_t"], r, sd, st = solve(
                        c["den"], c["lat"] / t_cur, ts2, train_pred=pred, train=True, step_idx=step_idx,
                        n_levels=n, buffer_model=c["buf"], buffer_t=c["buf_t"])
                loss = (out - c["traj"][step_idx]) ** 2
                loss.sum().mul(1 / batch).backward()
                c["lat"] = out.detach()                                     # multistep students continue
            for p in pred.parameters():
                if p.grad is not None:
                    torch.nan_to_num(p.grad, nan=0, posinf=1e5, neginf=-1e5, out=p.grad)
            opt.step()
        seen += batch
    return _amed_pack(pred)


def sample(latents, nfe, sigma_min, sigma_max, grid, denoise, params, info):
    """AMED-Plugin sampling with the distilled predictor."""
    latent = _amed_is_latent(grid)
    cfg = _amed_cfg(nfe, latent, info["native"] == "flow", info["conditioning"] == "text")
    pred = _amed_unpack(params, latents.device)
    n = cfg["num_steps"]
    with torch.no_grad():
        if latent:
            t_steps = grid(n - 1, "discrete")
            return _amed_dpmpp(denoise, latents, t_steps, pred=pred, afs=cfg["afs"], max_order=cfg["max_order"],
                               predict_x0=cfg["predict_x0"], lower_order_final=True)
        t_steps = _amed_schedule(n, float(sigma_min), float(sigma_max), latents.device, "polynomial", 7.0)
        return _amed_ipndm(denoise, latents, t_steps, pred=pred, afs=cfg["afs"], max_order=cfg["max_order"])
'''

OPS = [{"op": "replace", "file": _FILE, "start_line": 74, "end_line": 84, "content": "import contextlib\n\n" + _CONTENT}]
