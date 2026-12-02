"""Helpers that run the OGPO codebase's own agents and online loops inside the harness
(read-only; the editable module may use them or ignore them).

  cfg, agent = make_agent(api, algo, script_args, extra)   # config exactly as the authors'
        script + this setting's base-policy shape + harness settings; the pretrained flow is
        loaded into the agent's flow module (OGPO/EXPO: 'actor' + target; DSRL: 'actor_bc_flow')
  agent = run_online(api, agent, cfg, algo, on_step=None)  # the codebase's run_online_rl /
        run_dsrl_online_rl on one metered env, no in-loop evaluation, budget = online steps
  deploy_* converts an agent's deployable parts into api.deploy(...) calls.
"""
import numpy as np

from ogpo.utils.config_loader import load_config, config_to_agent_dict, _parse_value
from ogpo.utils.datasets import Dataset
from ogpo.utils.main_helper import LoggingHelper

HARNESS_FIXED = {
    "training.bc_pi_steps": 0, "training.bc_q_steps": 0, "training.calql_steps": 0,
    "training.bc_only": False, "experiment.log": False, "intervals.eval_interval": 0,
    "intervals.eval_interval_bc": 0, "intervals.save_interval": 0, "intervals.log_interval": 5000,
    "intervals.preemption_backup_interval": -1, "eval.n_eval_envs": 1, "eval.eval_episodes": 0,
    "buffer.offline_ratio": 0.0, "dataset.p_aug": 0.0,
}


def _agent_class(algo):
    """No default algorithm: the method passes its agent class (e.g. from the editable ogpo_alg/ package)."""
    raise ValueError(f"make_agent: pass agent_cls for algo {algo!r} (e.g. ogpo_alg.ogpo.OGPOAgent)")


def q_bounds(api):
    g = api.spec["discount"]
    if api.spec["backend"] == "robomimic":
        return -1.0 / (1 - g), 0.0
    return -1.0 / (1 - g), 10.0 / (1 - g)


def make_config(api, algo, script_args, extra=None):
    ov = {}
    for k, v in script_args.items():
        if k == "algo" or k.startswith(("experiment.", "checkpoint.")):
            continue
        ov[k] = _parse_value(v) if isinstance(v, str) else v
    ov.update(api.ogpo_overrides())
    ov.update(HARNESS_FIXED)
    ov["training.online_steps"] = int(api.remaining)
    ov["experiment.seed"] = int(api.seed)
    ov.update(extra or {})
    return load_config(algo, ov)


def dummy_dataset(api):
    o, a = api.spec["obs_dim"], api.spec["act_dim"]
    n = 8
    term = np.zeros(n, np.float32)
    term[-1] = 1.0
    return Dataset.create(observations=np.zeros((n, o), np.float32), actions=np.zeros((n, a), np.float32),
                          rewards=np.zeros(n, np.float32), terminals=term, masks=1.0 - term,
                          next_observations=np.zeros((n, o), np.float32))


def make_agent(api, algo, script_args, extra=None, agent_cls=None):
    cfg = make_config(api, algo, script_args, extra)
    acfg = config_to_agent_dict(cfg)
    acfg["q_min"], acfg["q_max"] = q_bounds(api)
    ex = dummy_dataset(api).sample(())
    cls = agent_cls or _agent_class(algo)
    if algo == "ogpo":
        agent = cls.create(api.seed, ex["observations"], ex["actions"], acfg, acfg.get("adv_clip_min"))
    else:
        agent = cls.create(api.seed, ex["observations"], ex["actions"], acfg)
    if algo in ("dsrl", "dsrl_bon"):
        agent.bc_flow_network.params["modules_actor_bc_flow"] = api.base_flow()
    else:
        api.load_base_into_ogpo(agent)
    return cfg, agent


def run_online(api, agent, cfg, algo, on_step=None, runner=None):
    """Run the OGPO codebase's online loop on the metered env: ``runner`` (e.g. ogpo_alg.dsrl_runner.
    run_dsrl_online_rl), default the generic runners/online_rl_runner.run_online_rl."""
    from ogpo.runners.online_rl_runner import run_online_rl
    acfg = agent.config
    tr, bu, it, sb = cfg["training"], cfg["buffer"], cfg["intervals"], cfg["success_buffer"]
    logger = LoggingHelper(csv_loggers={}, wandb_logger=None, log_enabled=False)
    kw = dict(agent=agent, env=api.make_env(), eval_env=None, eval_envs=None,
              train_dataset=dummy_dataset(api), config=acfg, logger=logger, save_dir="/nonexistent",
              algo_name=algo, online_steps=int(tr["online_steps"]), start_training=bu["start_training"],
              batch_size=acfg["batch_size"], horizon_length=acfg["horizon_length"], discount=acfg["discount"],
              utd_warmup=bu["utd_warmup"], utd_online=bu["utd_online"], utd_q=bu.get("utd_q"),
              utd_pi=bu.get("utd_pi"), utd_v=bu.get("utd_v"), offline_ratio=0.0,
              bc_refine_steps=tr["bc_refine_steps"], q_warmup_steps=tr["q_warmup_steps"],
              use_success_buffer=sb["use_success_buffer"], success_buffer_batch_size=sb["batch_size"],
              best_of_n=acfg["best_of_n"], eval_interval=0, n_eval_envs=1, eval_episodes=0,
              log_interval=it["log_interval"], save_interval=0, preemption_backup_interval=-1,
              log_enabled=False, sparse=cfg["env"]["sparse"], buffer_size=cfg["buffer"]["size"],
              seed=api.seed, start_step=0, force_jax_sync=tr.get("force_jax_sync", True),
              mc_regression=acfg.get("mc_regression", False), step_callback=on_step,
              env_name=cfg["env"]["name"], run_name=algo)
    agent, *_ = (runner or run_online_rl)(**kw)
    return agent


def flow_of(agent, module="actor"):
    return agent.actor_network.params[f"modules_{module}"]


def deploy_flow(api, agent, module="actor", **deploy_kw):
    """Deploy the agent's flow; deploy_kw = api.deploy options (decoder: sampler, K, clip_intermediate, x0_scale, sde_sigma)."""
    api.deploy(flow_of(agent, module), **deploy_kw)


def deploy_dsrl(api, agent):
    """DSRL: frozen base flow + the SAC noise actor's deterministic (tanh-mode) output as x0."""
    c = agent.config
    p = agent.actor_network.params["modules_actor"]
    # DSRL's noise actor is ogpo Actor(hidden_dims=config['actor_hidden_dims'], tanh_squash, low/high =
    # -/+action_magnitude); its deterministic mode is action_magnitude * tanh(mean_net(actor_net(obs))).
    head = {"hidden": list(c["actor_hidden_dims"]),
            "act": "gelu", "layer_norm": bool(c["actor_layer_norm"]),
            "bound": float(c["action_magnitude"]), "params": {"actor_net": p["actor_net"], "mean_net": p["mean_net"]}}
    # DSRLBestOfNAgent.compute_flow_actions integrates the frozen flow with clip_intermediate=False for
    # every training (and upstream evaluation) action; deploy with that same sampler.
    api.deploy(agent.bc_flow_network.params["modules_actor_bc_flow"], noise_head=head,
               clip_intermediate=False)


def _edit_policy_to_head(net, hidden, layer_norm):
    """ogpo EditPolicy.net (nn.Sequential: Dense, [LayerNorm|id], relu, then one Sequential(Dense,
    [LayerNorm|id], relu) per further layer) -> the menu's HeadMLP 'actor_net' tree."""
    out = {"Dense_0": net["layers_0"]}
    if layer_norm:
        out["LayerNorm_0"] = net["layers_1"]
    for j in range(1, len(hidden)):
        blk = net[f"layers_{2 + j}"]
        out[f"Dense_{j}"] = blk["layers_0"]
        if layer_norm:
            out[f"LayerNorm_{j}"] = blk["layers_1"]
    return out


def deploy_expo(api, agent):
    """EXPO: base flow + the edit policy's deterministic edit, bound * tanh(mean) (EditPolicy +
    TanhNormalDist.mode, scaled by edit_policy_bound as in EXPOAgent), as a residual head."""
    c = agent.config
    p = agent.edit_network.params
    hidden, ln = list(c["edit_hidden_dims"]), bool(c["edit_layer_norm"])
    head = {"hidden": hidden, "act": "relu", "layer_norm": ln, "bound": float(c["edit_policy_bound"]),
            "params": {"actor_net": _edit_policy_to_head(p["net"], hidden, ln), "mean_net": p["mean_layer"]}}
    api.deploy(flow_of(agent), residual_head=head)
