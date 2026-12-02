"""Baseline: Bidirectional Decoding (BID; Liu et al., ICLR 2025, arXiv:2408.17355) as the
Real-Time Chunking authors run it as their sampling baseline (RTC arXiv:2506.07339 Sec. 5:
"BID ... rejection sampling", backward coherence only).

Port of `Physical-Intelligence/real-time-chunking-kinetix@9296f31d` `src/model.py:173-217`
(`bid_action` with `bid_weak_policy=None, bid_k=None`, the configuration `eval_flow.py:36-39`
`BIDMethodConfig()` = `n_samples=16, bid_k=None` that the reference grid runs at
`eval_flow.py:276-286`): draw `n_samples` chunks from the unmodified policy on the same
observation (one batched sampling pass), score each by the backward-coherence loss
`sum_h W_h * ||a_h - prev_h||_2` with the EXP prefix weights `get_prefix_weights(d, H - s,
H, "exp")` (`model.py:40-63`; prefix_attention_horizon = H - s = `ctx.n_valid`,
`eval_flow.py:102`), and
execute the argmin. The forward-contrast term needs a weaker checkpoint of the same policy
(`bid_weak_policy`), which neither the RTC reference grid nor this task has; RTC's BID arm
omits it the same way. The norm runs over the real action dimensions (`ctx.action_dim`;
Kinetix's action vectors carry no padding). The first chunk is the plain sample.

Sizing: the reference draws 16 samples. In the latency-priced setting it does (one plan =
10 velocity calls on 16 candidates, priced by the cost model). Where the plan's compute is
capped (30 forward-equivalents, a call on k candidates costing k), the rule draws
as many as fit, min(16, max_cost // num_steps) = 3 -- the method sized to the budget that
defines those settings.
"""
OPS = [
    {
        "op": "replace",
        "file": "lerobot/src/lerobot/policies/smolvla/taskrt_custom.py",
        "start_line": 60,
        "end_line": 70,
        "content": '''BID_SAMPLES = 16   # Kinetix eval_flow.py:37 BIDMethodConfig.n_samples


def prefix_weights_exp(start: int, end: int, total: int) -> Tensor:
    """Kinetix model.py:40-63 get_prefix_weights(start, end, total, "exp")."""
    start = min(start, end)
    i = torch.arange(total, dtype=torch.float32)
    w = torch.clamp((start - 1 - i) / (end - start + 1) + 1, 0, 1)
    w = w * torch.expm1(w) / (math.e - 1)
    return torch.where(i >= end, torch.zeros_like(w), w)


class ChunkTransitionRule:
    """BID, backward-coherence rejection sampling (the RTC reference's BID arm): n chunks from the
    unmodified policy, keep the one closest to the previous plan under the EXP prefix weights."""

    def reset(self, batch_size: int, task: str) -> None:
        pass

    def plan(self, ctx) -> Tensor:
        s = ctx.sampler
        if ctx.first:
            return s.euler(s.noise())
        n = BID_SAMPLES if s.max_cost is None else max(1, min(BID_SAMPLES, s.max_cost // s.num_steps))
        B, H = s.batch_size, s.chunk_size
        noise = torch.cat([s.noise() for _ in range(n)], dim=0)        # (n*B, H, A), candidate-major
        cand = s.euler(noise).view(n, B, H, -1)                         # one batched pass: n per env
        a = ctx.action_dim or cand.shape[-1]
        w = prefix_weights_exp(int(ctx.delay), int(ctx.n_valid), H).to(cand)   # end = H - s
        prev = ctx.prev_chunk.to(cand)
        err = torch.linalg.norm(cand[..., :a] - prev[None, ..., :a], dim=-1)   # (n, B, H)
        loss = (err * w[None, None, :]).sum(-1)                                 # (n, B)
        best = loss.argmin(dim=0)                                               # (B,)
        return cand[best, torch.arange(B, device=cand.device)]
''',
    },
]
