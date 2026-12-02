"""Baseline: real-time chunking as lerobot implements it -- the IT-RTC arm of
"Understanding Asynchronous Inference Methods for VLA Models" (arXiv:2605.08168),
which is what that paper measured on this policy.

Port of lerobot `policies/rtc/modeling_rtc.py` `RTCProcessor.denoise_step` (:122-254)
and `get_prefix_weights` (:256-303) at the vendored commit fbb811fca9 (byte-identical
at v0.4.2, the release bt-libero pins), driven the way bt-libero drives it
(`TheAyos/bt-libero@cb7a39f6 vlash/eval_libero.py:311-427` patch_policy_with_rtc,
:430-595 rollout_chunked): schedule EXP, max_guidance_weight 5.0 (their
ITRTCMethodConfig, :88), and `execution_horizon = max(d, 10)` passed as the END of
the decay (lerobot semantics: W is 1 on [0, d), decays to 0 at row s, 0 after).
Two things that make this the lerobot variant rather than the RTC paper's reference:
  * the network Jacobian is the identity (lerobot sets `requires_grad` after v_t);
  * the soft mask spans [d, s) instead of the whole overlap [d, H - s).
DEVIATES from lerobot's `RTCConfig` defaults only where bt-libero overrides them
(max_guidance_weight 10 -> 5, LINEAR -> EXP). `rtc_soft_vjp` is the paper's own
algorithm; `rtc_hard` is its hard-mask ablation.
"""
OPS = [
    {
        "op": "replace",
        "file": 'lerobot/src/lerobot/policies/smolvla/taskrt_custom.py',
        "start_line": 60,
        "end_line": 70,
        "content": 'RTC_SCHEDULE = "EXP"\nMAX_GUIDANCE_WEIGHT = 5.0   # beta of RTC Eq. 2: Kinetix eval_flow.py:32 (RealtimeMethodConfig), bt-libero eval_libero.py:88\n\n\ndef prefix_weights(start: int, end: int, total: int, schedule: str) -> Tensor:\n    """Prefix weights W over the H rows of the chunk: 1 on rows [0, start), a decay on\n    [start, end), 0 on [end, total). Port of lerobot `RTCProcessor.get_prefix_weights`\n    (+ `_linweights`, `_add_trailing_zeros`, `_add_leading_ones`, modeling_rtc.py:256-303),\n    which equals Kinetix `model.py:40-63 get_prefix_weights` row for row: LINEAR is\n    (end - i) / (end - start + 1) on [start, end) and EXP multiplies it by expm1(w)/(e - 1)\n    (RTC Eq. 5)."""\n    start = min(start, end)\n    if schedule == "ZEROS":\n        w = torch.zeros(total)\n        w[:start] = 1.0\n        return w\n    if schedule == "ONES":\n        w = torch.ones(total)\n        w[end:] = 0.0\n        return w\n    n = total - max(total - end, 0) - start\n    lin = torch.tensor([]) if (end <= start or n <= 0) else torch.linspace(1, 0, n + 2)[1:-1]\n    if schedule == "EXP":\n        lin = lin * torch.expm1(lin).div(math.e - 1)\n    w = torch.cat([lin, torch.zeros(total - end)]) if total - end > 0 else lin\n    ones_len = min(start, total)\n    return torch.cat([torch.ones(ones_len), w]) if ones_len > 0 else w\n\n\ndef guidance_weight(time: float, max_w: float) -> Tensor:\n    """RTC Eq. 2\'s clipped guidance weight min(beta, (1 - tau) / (tau r_tau^2)) with\n    r_tau^2 = (1 - tau)^2 / (tau^2 + (1 - tau)^2), tau = 1 - time (lerobot runs time 1 -> 0).\n    Port of lerobot modeling_rtc.py:226-232 == Kinetix model.py:248-250."""\n    max_gw = torch.as_tensor(float(max_w))\n    tau = torch.as_tensor(1.0 - float(time))\n    sq = (1 - tau) ** 2\n    inv_r2 = (sq + tau**2) / sq\n    c = torch.nan_to_num((1 - tau) / tau, posinf=max_gw)\n    return torch.minimum(torch.nan_to_num(c * inv_r2, posinf=max_gw), max_gw)\n\n\ndef guided_velocity(sampler, x_t: Tensor, time: float, prev: Tensor, weights: Tensor) -> Tensor:\n    """lerobot `RTCProcessor.denoise_step` (modeling_rtc.py:217-234), as shipped in every\n    lerobot release since the RTC PR (#1698) and as run by arXiv:2605.08168\'s IT-RTC:\n    x1 = x_t - time * v_t, err = (prev - x1) * W, correction = d(x1)/d(x_t)^T err with\n    `requires_grad` switched on AFTER v_t is computed -- so the network Jacobian is the\n    identity and correction == err. Returns v_t - g(time) * correction."""\n    x_t = x_t.clone().detach()\n    with torch.enable_grad():\n        v_t = sampler.velocity(x_t, time)\n        x_t.requires_grad_(True)\n        x1_t = x_t - time * v_t\n        err = (prev - x1_t) * weights\n        correction = torch.autograd.grad(x1_t, x_t, err.clone().detach(), retain_graph=False)[0]\n    return v_t - guidance_weight(time, MAX_GUIDANCE_WEIGHT).to(v_t) * correction\n\n\nclass ChunkTransitionRule:\n    """Real-time chunking, lerobot implementation (IT-RTC of arXiv:2605.08168): identity-Jacobian\n    guidance toward the previous plan with an EXP mask over [d, s)."""\n\n    def reset(self, batch_size: int, task: str) -> None:\n        pass\n\n    def plan(self, ctx) -> Tensor:\n        s = ctx.sampler\n        x_t = s.noise()\n        if ctx.first:\n            return s.euler(x_t)\n        # W = 1 on the committed rows [0, d), EXP decay to 0 at row s = ctx.horizon (lerobot / bt-libero\n        # execution_horizon semantics), 0 after\n        weights = prefix_weights(int(ctx.delay), int(ctx.horizon), s.chunk_size, RTC_SCHEDULE)\n        weights = weights.to(x_t)[None, :, None]\n        prev = ctx.prev_chunk.to(x_t)\n        for step in range(s.num_steps):\n            time = 1.0 + step * s.dt\n            v_t = guided_velocity(s, x_t, time, prev, weights)\n            x_t = x_t + s.dt * v_t\n        return x_t\n',
    },
]
