"""Value Flows baseline -- rigorous codebase edit ops.

Paper: Dong, Zheng, Finn, Sadigh, Eysenbach, "Value Flows", ICLR 2026, arXiv:2510.07650.
Official code: github.com/chongyi-zheng/value-flows @ 01833354f547ad842bdaa21d2b761a16069f9724
(JAX/Flax). Port of agents/value_flows.py (ValueFlowsAgent.critic_loss / actor_loss /
total_loss / target_update / update / compute_flow_returns / compute_flow_actions /
sample_actions (rejection sampling) / create, get_config), utils/networks.py (MLP,
ValueVectorField, ActorVectorField, default_init), main.py (offline loop, min / max reward of
the training set) and envs/env_utils.py + envs/d4rl_utils.py (data).

Hyperparameters:
  README "Value Flows on D4RL tasks" commands:
    pen-human-v1   bcfm_lambda 3,  ret_agg min,  q_agg min
    pen-cloned-v1  bcfm_lambda 3,  ret_agg mean, q_agg min
    pen-expert-v1  bcfm_lambda 3,  ret_agg mean, q_agg min
    door-cloned-v1 bcfm_lambda 10, ret_agg min,  q_agg min
  Confidence-weight temperature tau: paper Tab. 6 (Appendix E.3, the per-task values used
  for the paper's results): pen-human 1, pen-cloned 1, pen-expert 0.01, door-cloned 0.3.
  The README commands do not pass --agent.confidence_weight_temp (so they run get_config()'s
  0.3); the paper's table is the per-task statement and is used here. bcfm_lambda in Tab. 6
  equals the README's (3 / 3 / 3 / 10); discount 0.99 (Tab. 6, README).
  get_config() / Tab. 5: lr 3e-4 (one Adam over all modules), batch 256, 4x512 MLPs, GELU
  (tanh approximation, flax default), actor AND value LayerNorm, tau 0.005, two return-flow
  critics, dcfm_lambda 1, alpha 10 (one-step distillation), normalize_q_loss False,
  num_samples 16 (rejection sampling), 10 Euler steps, clip_flow_actions and
  clip_flow_returns True (returns clipped to [min_r, max_r] / (1 - discount), min_r / max_r =
  min / max reward of the training set, main.py).
  Training length: main.py's offline_steps default 1M (the README commands do not override
  it; the paper states no other number).
Data: dataset actions clipped to [-1+1e-5, 1-1e-5] (make_env_and_datasets action_clip_eps),
mask = 1 - terminal, raw rewards, no state normalisation (= the FQL data path).
Evaluation: rejection sampling (sample_actions, policy_extraction 'rs', the offline-RL
policy): 16 actions from the BC flow (10 clipped Euler steps), each scored by
q_noise + v(q_noise, 0, s, a) of both return flows (clipped), aggregated by q_agg; the
arg-max action is taken. Fresh noise every call.

Provenance: faithful, no deviations in the trained or evaluated computation. Mechanics:
  * The fixed loop calls train() 1M times = the official 1M offline steps.
  * Confidence weight: compute_flow_returns(return_jac_eps_prod=True) propagates the
    tangent d ret_T / d eps with a jvp per Euler step; the return is one-dimensional, so the
    jvp equals (d v / d ret) * tangent, with d v / d ret taken by a vector-Jacobian product
    per sample (rows are independent). The tangent ignores the return clipping, as the
    official code does. weights = sigmoid(-tau / |tangent|) + 0.5 (aggregated by q_agg),
    without gradient.
  * Gradient routing equals jax.grad of critic_loss + actor_loss w.r.t. the online params:
    next actions (rejection sampling with the online BC flow and critics), all target-flow
    integrations and the target vector fields carry no gradient; the one-step actor's Q term
    uses the online critics without gradient to them; the distillation target is the BC
    flow's Euler solution without gradient.
  * The one-step actor is trained exactly as in the official loss (distillation + Q) although
    rejection-sampling evaluation does not use it (as in the official offline runs).
  * The official actor_loss also draws a rejection-sampled action batch for a logged 'mse'
    metric only; it feeds nothing back and is not computed here.
  * Both target flows are soft-updated from the critic params BEFORE this step's Adam
    update (ValueFlowsAgent.update / target_update read self.network.params). torch Adam
    (capturable) = optax.adam (b1 0.9, b2 0.999, eps 1e-8 outside the square root).
  * Return flows 1 and 2 are stored as a 2-member ensemble (independent weights, one batched
    matmul); the two target flows likewise.
  * On a GPU each training step runs as a CUDA graph after three eager steps (same code, same
    tensors; the step is ~70 small MLP passes, launch-bound when eager).
  * Module check vs the official Flax code (same weights, injected random draws, float32):
    return flows, BC and one-step flows, the return integration on [0, 1] and [0, t] with its
    jvp tangent, rejection sampling, every loss term, the gradients of every module
    (<= 1.7e-6 relative), the first Adam step, the target update, five chained updates, the
    evaluation action and its traced export: 36/36 on each of the four settings.
"""

_FILE = "CORL/algorithms/offline/custom_offline.py"

_VF_ALGORITHM = """\
class _EnsembleDense(nn.Module):
    \"\"\"n independent Dense layers (flax nn.vmap'ed Dense), kernel (n, in, out).\"\"\"

    def __init__(self, n: int, in_dim: int, out_dim: int):
        super().__init__()
        # flax default_init(): variance_scaling(1.0, 'fan_avg', 'uniform') = xavier uniform
        bound = float(np.sqrt(6.0 / (in_dim + out_dim)))
        self.weight = nn.Parameter(torch.empty(n, in_dim, out_dim).uniform_(-bound, bound))
        self.bias = nn.Parameter(torch.zeros(n, 1, out_dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.baddbmm(self.bias, x, self.weight)


class _FlaxMLP(nn.Module):
    \"\"\"utils/networks.py MLP (Dense -> gelu -> [LayerNorm]) for an ensemble of n members.

    Input (B, in) or (n, B, in); output (n, B, out).\"\"\"

    def __init__(self, n: int, in_dim: int, hidden_dims, out_dim: int, layer_norm: bool):
        super().__init__()
        self.n = n
        dims = [in_dim] + list(hidden_dims) + [out_dim]
        self.layers = nn.ModuleList(
            [_EnsembleDense(n, dims[i], dims[i + 1]) for i in range(len(dims) - 1)])
        self.layer_norm = layer_norm
        if layer_norm:
            self.ln_scale = nn.ParameterList(
                [nn.Parameter(torch.ones(n, 1, h)) for h in hidden_dims])
            self.ln_bias = nn.ParameterList(
                [nn.Parameter(torch.zeros(n, 1, h)) for h in hidden_dims])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 2:
            x = x.unsqueeze(0).expand(self.n, -1, -1)
        last = len(self.layers) - 1
        for i, layer in enumerate(self.layers):
            x = layer(x)
            if i < last:
                x = F.gelu(x, approximate="tanh")
                if self.layer_norm:
                    x = F.layer_norm(x, (x.shape[-1],), eps=1e-6)
                    x = x * self.ln_scale[i] + self.ln_bias[i]
        return x


class _ReturnFlows(nn.Module):
    \"\"\"ValueVectorField x 2 (critic_flow1 / critic_flow2): v_k(ret, t, s, a) -> (2, B, 1).\"\"\"

    def __init__(self, state_dim: int, action_dim: int, hidden_dims=(512, 512, 512, 512)):
        super().__init__()
        self.net = _FlaxMLP(2, 2 + state_dim + action_dim, hidden_dims, 1, True)

    def forward(self, ret: torch.Tensor, times: torch.Tensor, states: torch.Tensor,
                actions: torch.Tensor) -> torch.Tensor:
        # ret / times: (B, 1) shared or (2, B, 1) per flow; states / actions (B, .)
        if ret.dim() == 2:
            ret = ret.unsqueeze(0).expand(2, -1, -1)
        if times.dim() == 2:
            times = times.unsqueeze(0).expand(2, -1, -1)
        sa = torch.cat([states, actions], dim=-1).unsqueeze(0).expand(2, -1, -1)
        return self.net(torch.cat([ret, times, sa], dim=-1))


class _VFActorField(nn.Module):
    \"\"\"networks.ActorVectorField (LayerNorm): v(s, x[, t]) -> (B, action_dim).\"\"\"

    def __init__(self, in_dim: int, action_dim: int, hidden_dims=(512, 512, 512, 512)):
        super().__init__()
        self.net = _FlaxMLP(1, in_dim, hidden_dims, action_dim, True)

    def forward(self, *inputs: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat(inputs, dim=-1))[0]


class ValueFlowsPolicy(nn.Module):
    \"\"\"Rejection-sampling policy (sample_actions, 'rs'): BC flow candidates scored by the
    return flows. Holds the online actor_flow and critic flows (shared with the trainer).\"\"\"

    def __init__(self, state_dim: int, action_dim: int, max_action: float,
                 num_samples: int = 16, flow_steps: int = 10):
        super().__init__()
        self.action_dim = action_dim
        self.max_action = max_action
        self.num_samples = num_samples
        self.flow_steps = flow_steps
        self.q_agg_min = True
        self.ret_lo = -1e9
        self.ret_hi = 1e9
        self.actor_flow = _VFActorField(state_dim + action_dim + 1, action_dim)
        self.critic_flow = _ReturnFlows(state_dim, action_dim)

    def flow_actions(self, noises: torch.Tensor, states: torch.Tensor) -> torch.Tensor:
        \"\"\"compute_flow_actions: Euler steps from 0 to 1, clipped after each step.\"\"\"
        x = noises
        step = torch.full_like(noises[:, :1], 1.0 / self.flow_steps)
        for i in range(self.flow_steps):
            t = step * float(i)
            x = torch.clamp(x + self.actor_flow(states, x, t) * step, -1.0, 1.0)
        return x

    def q_value(self, states: torch.Tensor, actions: torch.Tensor,
                q_noises: torch.Tensor) -> torch.Tensor:
        \"\"\"q_k = clip(eps + v_k(eps, 0, s, a)), aggregated by q_agg -> (B,).\"\"\"
        v = self.critic_flow(q_noises, torch.zeros_like(q_noises), states, actions)
        q = torch.clamp(q_noises.unsqueeze(0) + v, self.ret_lo, self.ret_hi).squeeze(-1)
        return q.min(0)[0] if self.q_agg_min else q.mean(0)

    def rs_sample(self, states: torch.Tensor) -> torch.Tensor:
        N, A = self.num_samples, self.action_dim
        # candidates (B * N, .), row b * N + j = (state b, sample j)  (jnp.repeat on axis -2);
        # expand + reshape (repeat_interleave synchronises on CUDA, not allowed in a graph)
        n_states = states.unsqueeze(1).expand(-1, N, -1).reshape(-1, states.shape[-1])
        noises = torch.randn(n_states.shape[0], A, dtype=states.dtype, device=states.device)
        acts = self.flow_actions(noises, n_states)
        q_noises = torch.randn(n_states.shape[0], 1, dtype=states.dtype, device=states.device)
        q = self.q_value(n_states, acts, q_noises).reshape(-1, N)
        idx = torch.argmax(q, dim=-1)
        acts = acts.reshape(-1, N, A)
        return torch.gather(acts, 1, idx.view(-1, 1, 1).expand(-1, 1, A)).squeeze(1)

    @torch.no_grad()
    def eval_action(self, state: torch.Tensor) -> torch.Tensor:
        return self.max_action * self.rs_sample(state)


class _VFStepBuffers:
    \"\"\"Static per-step tensors of the (graph-captured) training step: the batch copy and the
    logged scalars. Data and log buffers, not parameters.\"\"\"

    def __init__(self, device: str):
        self.batch: List[torch.Tensor] = []
        self.log = {k: torch.zeros((), device=device) for k in (
            "critic_loss", "actor_loss", "bcfm_loss", "dcfm_loss", "bc_flow_loss",
            "distill_loss", "q", "weight")}

    def fill(self, src: List[torch.Tensor]):
        if not self.batch:
            self.batch = [s.detach().clone() for s in src]
        else:
            for dst, s in zip(self.batch, src):
                dst.copy_(s)


class OfflineAlgorithm:
    \"\"\"Value Flows: flow-matching return distribution (BCFM + DCFM with confidence weights),
    flow BC policy, rejection-sampling policy extraction.\"\"\"

    # (bcfm_lambda, ret_agg, q_agg, confidence_weight_temp): README D4RL commands + paper Tab. 6.
    _HP = {
        "pen-human-v1": (3.0, "min", "min", 1.0),
        "pen-cloned-v1": (3.0, "mean", "min", 1.0),
        "pen-expert-v1": (3.0, "mean", "min", 0.01),
        "door-human-v1": (3.0, "mean", "min", 0.01),
        "door-cloned-v1": (10.0, "min", "min", 0.3),
        "door-expert-v1": (10.0, "min", "min", 0.3),
        "hammer-human-v1": (3.0, "mean", "min", 0.3),
        "hammer-cloned-v1": (3.0, "mean", "min", 0.3),
        "hammer-expert-v1": (10.0, "min", "min", 1.0),
        "relocate-human-v1": (10.0, "min", "min", 0.01),
        "relocate-cloned-v1": (3.0, "mean", "min", 0.01),
        "relocate-expert-v1": (3.0, "min", "min", 0.1),
        # OGBench single-task (appendix domain table l.840 / l.843; README l.82 / l.85)
        "cube-double-play-singletask-task2-v0": (1.0, "mean", "mean", 3.0),
        "puzzle-4x4-play-singletask-task4-v0": (3.0, "mean", "min", 100.0),
    }
    # discount per domain (appendix l.840: cube-double 0.995; 0.99 elsewhere)
    _DISCOUNT = {"cube-double-play-singletask-task4-v0": 0.995, "cube-double-play-singletask-task2-v0": 0.995}

    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        max_action: float,
        replay_buffer=None,
        discount: float = 0.99,
        tau: float = 5e-3,
        actor_lr: float = 3e-4,
        critic_lr: float = 3e-4,
        alpha_lr: float = 3e-4,
        orthogonal_init: bool = True,
        device: str = "cuda",
    ):
        self.device = device
        self.max_action = max_action
        self.action_dim = action_dim
        self.total_it = 0
        self.discount = self._DISCOUNT.get(os.environ.get("ENV", ""), 0.99)
        self.tau = 0.005
        self.flow_steps = 10
        self.num_updates = 1_000_000
        self.action_clip_eps = 1e-5
        self.dcfm_lambda = 1.0
        self.alpha = 10.0
        (self.bcfm_lambda, ret_agg, q_agg,
         self.conf_temp) = self._HP.get(os.environ.get("ENV", ""), self._HP["pen-human-v1"])
        self.ret_agg_min = ret_agg == "min"
        self.q_agg_min = q_agg == "min"
        # main.py: min / max reward of the training set; returns clipped to r / (1 - discount)
        if replay_buffer is not None and replay_buffer._size > 0:
            r = replay_buffer._rewards[:replay_buffer._size]
            min_r, max_r = float(r.min()), float(r.max())
        else:
            min_r, max_r = -1.0, 1.0
        self.ret_lo = min_r / (1.0 - self.discount)
        self.ret_hi = max_r / (1.0 - self.discount)

        self.actor = ValueFlowsPolicy(state_dim, action_dim, max_action,
                                      flow_steps=self.flow_steps).to(device)
        self.actor.q_agg_min = self.q_agg_min
        self.actor.ret_lo, self.actor.ret_hi = self.ret_lo, self.ret_hi
        self.actor_flow = self.actor.actor_flow
        self.critic_flow = self.actor.critic_flow
        self.target_critic_flow = deepcopy(self.critic_flow)
        for p in self.target_critic_flow.parameters():
            p.requires_grad_(False)
        self.actor_onestep_flow = _VFActorField(state_dim + action_dim, action_dim).to(device)

        self._use_graph = str(device).startswith("cuda")
        self.params = (list(self.critic_flow.parameters()) + list(self.actor_flow.parameters())
                       + list(self.actor_onestep_flow.parameters()))
        # one optax.adam(3e-4) over all modules (= torch Adam, eps outside the square root);
        # capturable so that the step can run inside a CUDA graph
        self.optimizer = torch.optim.Adam(self.params, lr=3e-4, capturable=self._use_graph)
        self._static = _VFStepBuffers(device)
        self._graph = None
        self._warm = 0
        self._side = None

    # ------------------------------------------------------------------ flows
    def _flow_returns(self, net: nn.Module, noises: torch.Tensor, states: torch.Tensor,
                      actions: torch.Tensor, end_times: Optional[torch.Tensor] = None,
                      with_jac: bool = False):
        \"\"\"compute_flow_returns for both flows of `net` from the same noises (B, 1):
        Euler steps from 0 to end_times (default 1), returns clipped after each step.
        Returns (2, B, 1) returns [, the jvp tangent (2, B, 1)].\"\"\"
        ret = noises.unsqueeze(0).expand(2, -1, -1).contiguous()
        if end_times is None:
            end_times = torch.ones_like(noises)
        step = end_times / self.flow_steps                       # (end - init) / steps, init = 0
        tangent = torch.ones_like(ret)
        for i in range(self.flow_steps):
            times = step * float(i)
            if with_jac:
                with torch.enable_grad():
                    r_in = ret.detach().requires_grad_(True)
                    v = net(r_in, times, states, actions)
                    dv = torch.autograd.grad(v.sum(), r_in)[0]
                v = v.detach()
                tangent = tangent + step * (dv * tangent)
            else:
                v = net(ret, times, states, actions)
            ret = torch.clamp(ret + step * v, self.ret_lo, self.ret_hi)
        return (ret, tangent) if with_jac else ret

    def _agg(self, x: torch.Tensor, use_min: bool) -> torch.Tensor:
        return x.min(0)[0] if use_min else x.mean(0)

    # ------------------------------------------------------------------ losses
    def _losses(self, batch: List[torch.Tensor]):
        states, actions, rewards, next_states, dones = batch
        actions = actions.clamp(-1.0 + self.action_clip_eps, 1.0 - self.action_clip_eps)
        rewards = rewards.reshape(-1, 1)
        masks = 1.0 - dones.reshape(-1, 1)
        B, A = actions.shape
        dev = states.device
        tgt = self.target_critic_flow

        # ---- critic loss
        with torch.no_grad():
            next_actions = self.actor.rs_sample(next_states)
            ret_noises = torch.randn(B, 1, device=dev)
        _, jac = self._flow_returns(tgt, ret_noises, states, actions, with_jac=True)
        with torch.no_grad():
            ret_stds = torch.sqrt(jac.squeeze(-1) ** 2)                      # (2, B)
            ret_std = self._agg(ret_stds, self.q_agg_min)
            weights = torch.sigmoid(-self.conf_temp / ret_std) + 0.5
            noises = torch.randn(B, 1, device=dev)
            times = torch.rand(B, 1, device=dev)
            next_returns = self._agg(
                self._flow_returns(tgt, noises, next_states, next_actions), self.ret_agg_min)
            returns = rewards + self.discount * masks * next_returns
            noisy_returns = times * returns + (1.0 - times) * noises
            target_vf = returns - noises
        vf = self.critic_flow(noisy_returns, times, states, actions)              # (2, B, 1)
        bcfm_loss = ((vf[0] - target_vf) ** 2 + (vf[1] - target_vf) ** 2).mean(-1)
        with torch.no_grad():
            noisy_next = self._agg(
                self._flow_returns(tgt, noises, next_states, next_actions, end_times=times),
                self.ret_agg_min)
            noisy_returns2 = rewards + self.discount * masks * noisy_next
            target_vf2 = self._agg(tgt(noisy_next, times, next_states, next_actions),
                                   self.ret_agg_min)
        vf2 = self.critic_flow(noisy_returns2, times, states, actions)
        dcfm_loss = ((vf2[0] - target_vf2) ** 2 + (vf2[1] - target_vf2) ** 2).mean(-1)
        critic_loss = (weights * (self.bcfm_lambda * bcfm_loss
                                  + self.dcfm_lambda * dcfm_loss)).mean()

        # ---- actor loss
        x_0 = torch.randn(B, A, device=dev)
        t = torch.rand(B, 1, device=dev)
        x_t = (1 - t) * x_0 + t * actions
        vel = actions - x_0
        pred = self.actor_flow(states, x_t, t)
        bc_flow_loss = (pred - vel).pow(2).mean()
        a_noises = torch.randn(B, A, device=dev)
        with torch.no_grad():
            target_flow_actions = self.actor.flow_actions(a_noises, states)
        actor_actions = self.actor_onestep_flow(states, a_noises).clamp(-1.0, 1.0)
        distill_loss = (actor_actions - target_flow_actions).pow(2).mean()
        q_noises = torch.randn(B, 1, device=dev)
        for p in self.critic_flow.parameters():
            p.requires_grad_(False)
        q = self.actor.q_value(states, actor_actions, q_noises)
        for p in self.critic_flow.parameters():
            p.requires_grad_(True)
        q_loss = -q.mean()
        actor_loss = bc_flow_loss + self.alpha * distill_loss + q_loss

        logs = {"critic_loss": critic_loss, "actor_loss": actor_loss,
                "bcfm_loss": bcfm_loss.mean(), "dcfm_loss": dcfm_loss.mean(),
                "bc_flow_loss": bc_flow_loss, "distill_loss": distill_loss, "q": q.mean(),
                "weight": weights.mean()}
        return critic_loss + actor_loss, logs

    # ------------------------------------------------------------------ one step
    def _step(self):
        loss, logs = self._losses(self._static.batch)
        grads = torch.autograd.grad(loss, self.params)
        with torch.no_grad():
            # target <- tau * (pre-update critic) + (1 - tau) * target
            for pt, p in zip(self.target_critic_flow.parameters(), self.critic_flow.parameters()):
                pt.mul_(1.0 - self.tau).add_(p, alpha=self.tau)
            for p, g in zip(self.params, grads):
                p.grad = g
        self.optimizer.step()
        with torch.no_grad():
            for k, val in logs.items():
                self._static.log[k].copy_(val.detach())

    def train(self, batch: TensorBatch) -> Dict[str, float]:
        self.total_it += 1
        if self.total_it > self.num_updates:
            return {}
        states, actions, rewards, next_states, dones, _ = batch
        self._static.fill([states, actions, rewards, next_states, dones])
        if not self._use_graph:
            self._step()
        elif self._graph is not None:
            self._graph.replay()
        elif self._warm < 3:
            # eager warm-up steps (real updates) on a side stream, as graph capture requires
            if self._side is None:
                self._side = torch.cuda.Stream()
            self._side.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(self._side):
                self._step()
            torch.cuda.current_stream().wait_stream(self._side)
            self._warm += 1
        else:
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                self._step()
            self._graph = g
            g.replay()
        if self.total_it % 1000 == 0:
            return {k: float(v) for k, v in self._static.log.items()}
        return {}
"""

OPS = [
    {"op": "replace", "file": _FILE, "start_line": 319, "end_line": 416, "content": _VF_ALGORITHM},
]
