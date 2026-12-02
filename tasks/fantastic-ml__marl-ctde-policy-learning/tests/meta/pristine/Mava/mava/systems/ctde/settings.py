"""Environment settings of the CTDE harness (FIXED, read-only).

Each setting is one Mava environment configuration, copied verbatim from Mava's
own hydra configs at the pinned commit (mava/configs/env/<env>.yaml +
mava/configs/env/scenario/<task>.yaml), so the harness and the trusted
evaluator build exactly the environment Mava's systems train on.

``metric`` is what the evaluator reports as the setting's score:
  win_rate        fraction of evaluation episodes won (SMAX: all enemies killed;
                  Connector: every agent connected), Mava's `won_episode`
  episode_return  mean undiscounted team return per episode (RWARE: deliveries)
"""
from __future__ import annotations

import copy
from typing import Any, Dict

_SMAX = {
    "env_name": "Smax",
    "eval_metric": "win_rate",
    "implicit_agent_id": False,
    "log_win_rate": True,
    "kwargs": {"see_enemy_actions": True, "walls_cause_death": True, "attack_mode": "closest"},
}
_RWARE = {
    "env_name": "RobotWarehouse",
    "eval_metric": "episode_return",
    "implicit_agent_id": False,
    "log_win_rate": False,
    "kwargs": {"time_limit": 500},
}
_VCON = {
    "env_name": "VectorConnector",
    "aggregate_rewards": True,
    "eval_metric": "episode_return",
    "implicit_agent_id": False,
    "log_win_rate": False,
    "kwargs": {},
}


def _rware(task, rows, cols, height, n):
    return {"name": "RobotWarehouse-v0", "task_name": task,
            "task_config": {"column_height": height, "shelf_rows": rows, "shelf_columns": cols,
                            "num_agents": n, "sensor_range": 1, "request_queue_size": 2},
            "env_kwargs": {}}


def _con(task, grid, n, limit):
    return {"name": "Connector-v2", "task_name": task,
            "task_config": {"grid_size": grid, "num_agents": n},
            "env_kwargs": {"time_limit": limit}}


SETTINGS: Dict[str, Dict[str, Any]] = {
    # SMAX (JaxMARL), SMACv2-style: random unit types and start positions
    "smacv2_5_units": {"env": _SMAX, "scenario": {"name": "HeuristicEnemySMAX",
                                                  "task_name": "smacv2_5_units"},
                       "metric": "win_rate"},
    "smacv2_10_units": {"env": _SMAX, "scenario": {"name": "HeuristicEnemySMAX",
                                                   "task_name": "smacv2_10_units"},
                        "metric": "win_rate"},
    "smacv2_20_units": {"env": _SMAX, "scenario": {"name": "HeuristicEnemySMAX",
                                                   "task_name": "smacv2_20_units"},
                        "metric": "win_rate"},
    # Robotic warehouse (Jumanji)
    "medium-4ag-hard": {"env": _RWARE, "scenario": _rware("medium-4ag-hard", 2, 5, 8, 4),
                        "metric": "episode_return"},
    "large-4ag-hard": {"env": _RWARE, "scenario": _rware("large-4ag-hard", 3, 5, 8, 4),
                       "metric": "episode_return"},
    "tiny-4ag-hard": {"env": _RWARE, "scenario": _rware("tiny-4ag-hard", 1, 3, 8, 4),
                      "metric": "episode_return"},
    "small-4ag-hard": {"env": _RWARE, "scenario": _rware("small-4ag-hard", 2, 3, 8, 4),
                       "metric": "episode_return"},
    # Multi-agent Connector (Jumanji) with Mava's local-view (fov 2) vector observation
    "con-7x7x5a": {"env": _VCON, "scenario": _con("con-7x7x5a", 7, 5, 49),
                   "metric": "win_rate"},
    "con-10x10x10a": {"env": _VCON, "scenario": _con("con-10x10x10a", 10, 10, 100),
                      "metric": "win_rate"},
    "con-15x15x23a": {"env": _VCON, "scenario": _con("con-15x15x23a", 15, 23, 225),
                      "metric": "win_rate"},
}


def env_config(label: str, add_agent_id: bool):
    """The OmegaConf config ``mava.utils.make_env.make`` reads for this setting."""
    from omegaconf import OmegaConf

    s = SETTINGS[label]
    env = copy.deepcopy(s["env"])
    env["scenario"] = copy.deepcopy(s["scenario"])
    torso = {"_target_": "mava.networks.torsos.MLPTorso"}
    cfg = OmegaConf.create({
        "env": env,
        "system": {"add_agent_id": bool(add_agent_id)},
        "network": {"actor_network": {"pre_torso": dict(torso)},
                    "critic_network": {"pre_torso": dict(torso)}},
    })
    OmegaConf.set_struct(cfg, False)
    return cfg


def make_envs(label: str, add_agent_id: bool, add_global_state: bool):
    """(train_env, eval_env) exactly as Mava's systems build them."""
    import mava.networks  # noqa: F401  (Mava's import order: networks before make_env)
    from mava.utils import make_env as environments

    cfg = env_config(label, add_agent_id)
    train_env, eval_env = environments.make(cfg, add_global_state=add_global_state)
    # make_env drops the AgentID wrapper for envs with implicit ids; report what was applied
    return train_env, eval_env, bool(cfg.system.add_agent_id)
