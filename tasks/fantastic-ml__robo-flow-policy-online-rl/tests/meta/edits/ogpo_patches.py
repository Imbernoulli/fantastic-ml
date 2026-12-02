"""Task-level patches to the vendored OGPO codebase (simchowitzlabpublic/OGPO_public@0b3be413).

They change no algorithm. They let the codebase's own online loops run inside the harness:
  * every env step stays on the budget: opt-out of the phase-split critic warm-up (whose env
    steps are taken outside the counted loop);
  * no evaluation inside the training loop when eval_interval <= 0 (the harness evaluates;
    the loops' own evaluations would spend budget on held-in episodes);
  * no checkpoint pickles when logging is off (the untrusted uid has no writable directory);
  * an optional step_callback(agent, step) after every env step (periodic deployment);
  * a 'reinflow_mlp' actor backbone: the Gym setting's pretrained flow (ReinFlow FlowMLP,
    ported in flow_nets.py) as the OGPO agents' actor / bc-flow module.
Each patch is an exact (old -> new) replacement that must match once.
"""

PATCHES = {
    "ogpo/networks/actors.py": [
        ("__all__ = [\n    'Actor',\n    'ActorVectorField',", '\n\nclass ActorVectorFieldReinFlow(nn.Module):\n    """TaskKit: ReinFlow\'s FlowMLP (residual_style, ReLU, Mish time embedding; ReinFlow/ReinFlow@e722e151\n    model/flow/mlp_flow.py) with ActorVectorField\'s call signature, so OGPO agents can carry the Gym\n    setting\'s pretrained 1-ReFlow flow. Parameter names match flow_nets.ReinFlowMLP."""\n    action_dim: int\n    mlp_dims: Sequence[int] = (512, 512, 512)\n    time_dim: int = 16\n\n    @nn.compact\n    def __call__(self, observations, actions, times=None, dt=None, is_encoded=False, return_denoiser=False, images=None):\n        import math as _m\n        squeeze = actions.ndim == 1\n        if squeeze:\n            actions, observations = actions[None], observations[None]\n            times = None if times is None else jnp.reshape(times, (1, -1))\n        if times is None:\n            times = jnp.zeros((actions.shape[0], 1))\n        half = self.time_dim // 2\n        f = jnp.exp(jnp.arange(half) * -(_m.log(10000) / (half - 1)))\n        e = times.reshape(-1, 1) * f[None, :]\n        temb = jnp.concatenate([jnp.sin(e), jnp.cos(e)], axis=-1)\n        temb = nn.Dense(self.time_dim * 2, name="time_l0")(temb)\n        temb = temb * jnp.tanh(jax.nn.softplus(temb))\n        temb = nn.Dense(self.time_dim, name="time_l2")(temb)\n        h = jnp.concatenate([actions, temb, observations], axis=-1)\n        hid = self.mlp_dims[0]\n        h = nn.Dense(hid, name="in")(h)\n        for b in range((len(self.mlp_dims) - 1) // 2):\n            r = h\n            h = nn.Dense(hid, name=f"res{b}_l1")(jax.nn.relu(h))\n            h = nn.Dense(hid, name=f"res{b}_l2")(jax.nn.relu(h))\n            h = h + r\n        out = nn.Dense(self.action_dim, name="out")(h)\n        return out[0] if squeeze else out\n' + "\n\n__all__ = [\n    'Actor',\n    'ActorVectorField',\n    'ActorVectorFieldReinFlow',"),
    ],
    "ogpo/agents/ogpo.py": [
        ("from ogpo.networks.modules.time_embedding import SinusoidalTimeEmbedding\n",
         "from ogpo.networks.modules.time_embedding import SinusoidalTimeEmbedding\nfrom ogpo.networks.actors import ActorVectorFieldReinFlow\n"),
        ("            actor_def = ActorVectorField(\n",
         "            actor_def = ActorVectorFieldReinFlow(action_dim=full_act_dim, mlp_dims=tuple(config['reinflow_mlp_dims']), time_dim=config['reinflow_time_dim']) if a_backbone == 'reinflow_mlp' else ActorVectorField(\n"),
    ],
    "ogpo/agents/expo.py": [
        ("from ogpo.networks.modules.time_embedding import SinusoidalTimeEmbedding\n",
         "from ogpo.networks.modules.time_embedding import SinusoidalTimeEmbedding\nfrom ogpo.networks.actors import ActorVectorFieldReinFlow\n"),
        ("        actor_def = ActorVectorField(\n",
         "        actor_def = ActorVectorFieldReinFlow(action_dim=full_act_dim, mlp_dims=tuple(config['reinflow_mlp_dims']), time_dim=config['reinflow_time_dim']) if config.get('actor_backbone') == 'reinflow_mlp' else ActorVectorField(\n"),
    ],
    "ogpo/agents/dsrl.py": [
        ("from ogpo.networks.modules.time_embedding import SinusoidalTimeEmbedding\n",
         "from ogpo.networks.modules.time_embedding import SinusoidalTimeEmbedding\nfrom ogpo.networks.actors import ActorVectorFieldReinFlow\n"),
        ("        actor_bc_flow_def = ActorVectorField(\n",
         "        actor_bc_flow_def = ActorVectorFieldReinFlow(action_dim=full_action_dim, mlp_dims=tuple(config['reinflow_mlp_dims']), time_dim=config['reinflow_time_dim']) if config.get('actor_backbone') == 'reinflow_mlp' else ActorVectorField(\n"),
    ],
    "ogpo/runners/online_rl_runner.py": [
        ("    mc_regression: bool = False,\n    mesh=None,\n) -> Tuple[Any, int, Dict, ReplayBuffer]:",
         "    mc_regression: bool = False,\n    mesh=None,\n    step_callback: Optional[Any] = None,\n) -> Tuple[Any, int, Dict, ReplayBuffer]:"),
        ("        has_phases and q_warmup_steps > 0 and bc_refine_steps == 0 and not is_resumed\n    )",
         "        has_phases and q_warmup_steps > 0 and bc_refine_steps == 0 and not is_resumed\n"
         "        and config.get('phase_split_q_warmup', True)\n    )"),
        ("        if i >= eval_start and (i == online_steps or (eval_interval > 0 and i % eval_interval == 0)):",
         "        if eval_interval > 0 and i >= eval_start and (i == online_steps or i % eval_interval == 0):"),
        ("        if i % mem_log_interval == 0:\n            gc.collect()\n            log_memory(\"online\", step=log_step, logger=logger)",
         "        if step_callback is not None:\n            step_callback(agent, i)\n\n"
         "        if i % mem_log_interval == 0:\n            gc.collect()\n            log_memory(\"online\", step=log_step, logger=logger)"),
        ("    save_agent(agent, save_dir, log_step)\n    print(f\"Online RL training complete. Final step: {log_step}\")",
         "    if log_enabled:\n        save_agent(agent, save_dir, log_step)\n    print(f\"Online RL training complete. Final step: {log_step}\")"),
    ],
    "ogpo/runners/dsrl_runner.py": [
        ("    mc_regression: bool = False,\n    mesh=None,\n) -> Tuple[Any, int, Dict, ReplayBuffer]:\n    \"\"\"Online RL runner for DSRL",
         "    mc_regression: bool = False,\n    mesh=None,\n    step_callback: Optional[Any] = None,\n) -> Tuple[Any, int, Dict, ReplayBuffer]:\n    \"\"\"Online RL runner for DSRL"),
        ("    save_agent(agent, save_dir, log_step)\n    print(f\"DSRL online RL training complete.",
         "    if log_enabled:\n        save_agent(agent, save_dir, log_step)\n    print(f\"DSRL online RL training complete."),
        ("            if total_env_step == online_steps or \\\n                    (eval_interval > 0 and total_env_step % eval_interval == 0):",
         "            if step_callback is not None:\n                step_callback(agent, total_env_step)\n"
         "            if eval_interval > 0 and (total_env_step == online_steps or total_env_step % eval_interval == 0):"),
    ],
}


def apply(root, read=None, write=None):
    import os
    read = read or (lambda p: open(p).read())
    write = write or (lambda p, s: open(p, "w").write(s))
    for rel, ops in PATCHES.items():
        p = os.path.join(root, rel)
        s = read(p)
        for old, new in ops:
            n = s.count(old)
            if n != 1:
                raise RuntimeError(f"patch for {rel} matched {n} times: {old[:80]!r}")
            s = s.replace(old, new)
        write(p, s)
