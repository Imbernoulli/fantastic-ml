"""HILP pretraining (Hilbert representation phi + latent-skill policy) on the prior data.

The training loop of the official HILP code (seohongpark/HILP@be2431b, ``hilp_gcrl/main.py``:
``GCDataset`` goal relabelling, one ``agent.update`` per batch) driving the agent and dataset
utilities of the fork SUPE loads its HILP checkpoints with (wilcoxsonm21/HILP@aa86d90,
``hilp/dataset_utils.py``; the agent is ``r2lib/hilp_agent.py``: the fork's agent with the official
per-update skill sampling and key advance), with the hyperparameters of SUPE's
``get_hilp_agent.get_default_config``: batch 1024, 1M steps, Adam 3e-4, value / actor 512x3 with
LayerNorm, discount 0.99, tau 0.005, expectile 0.95, skill_dim 32, skill expectile 0.9, skill
temperature 10, skill discount 0.99, goals p_trajgoal 0.625 / p_randomgoal 0.375 (geometric).
The goal-conditioned rewards are HILP's own (goal == state), so no task information is used.
"""
import random
import os
import time

import jax
import numpy as np

from r2lib import hilp_agent as hilp_learner
from hilp.dataset_utils import GCDataset
from jaxrl_m.dataset import Dataset as JDataset

from r2lib.data import traj_ends

CONFIG = dict(batch_size=1024, train_steps=1_000_000, lr=3e-4, value_hidden_dim=512, value_num_layers=3,
              actor_hidden_dim=512, actor_num_layers=3, discount=0.99, tau=0.005, expectile=0.95,
              use_layer_norm=1, skill_dim=32, skill_expectile=0.9, skill_temperature=10, skill_discount=0.99,
              p_currgoal=0.0, p_trajgoal=0.625, p_randomgoal=0.375)



def _smoke_cap(steps):
    """Smoke copies of the task only (the orchestrator forwards TASKRT_SMOKE_PRETRAIN_STEPS when set)."""
    cap = os.environ.get("TASKRT_SMOKE_PRETRAIN_STEPS", "")
    return min(steps, int(cap)) if cap else steps

def hilp_dataset(prior):
    te = traj_ends(prior)
    dones = (te | (prior["terminals"] == 1.0)).astype(np.float32)
    dones[-1] = 1.0
    n = len(dones)
    return JDataset.create(observations=prior["observations"].astype(np.float32),
                           actions=np.clip(prior["actions"], -1 + 1e-5, 1 - 1e-5).astype(np.float32),
                           rewards=np.zeros(n, np.float32), masks=np.ones(n, np.float32),
                           next_observations=prior["next_observations"].astype(np.float32),
                           dones_float=dones)


def create(seed, example_batch, cfg=CONFIG):
    return hilp_learner.create_learner(
        seed, example_batch["observations"], example_batch["actions"], lr=cfg["lr"],
        value_hidden_dims=(cfg["value_hidden_dim"],) * cfg["value_num_layers"],
        actor_hidden_dims=(cfg["actor_hidden_dim"],) * cfg["actor_num_layers"], discount=cfg["discount"],
        tau=cfg["tau"], expectile=cfg["expectile"], use_layer_norm=cfg["use_layer_norm"], skill_dim=cfg["skill_dim"],
        skill_expectile=cfg["skill_expectile"], skill_temperature=cfg["skill_temperature"],
        skill_discount=cfg["skill_discount"], encoder=None)


def pretrain(prior, seed, steps=None, cfg=CONFIG, log=print, log_every=50_000, deadline=None):
    """Returns the trained HILP agent (``get_phi``, ``sample_skill_actions``)."""
    random.seed(seed)
    np.random.seed(seed)
    ds = hilp_dataset(prior)
    gc = GCDataset(ds, p_currgoal=cfg["p_currgoal"], p_trajgoal=cfg["p_trajgoal"], p_randomgoal=cfg["p_randomgoal"],
                   discount=cfg["discount"], p_aug=None)
    agent = create(seed, ds.sample(1), cfg)
    steps = _smoke_cap(steps or cfg["train_steps"])
    t0 = time.time()
    for i in range(1, steps + 1):
        batch = gc.sample(cfg["batch_size"])
        agent, info = agent.update(batch)
        if i % log_every == 0:
            log(f"[hilp] step {i} ({time.time() - t0:.0f}s)")
        if deadline is not None and time.time() > deadline:
            log(f"[hilp] stopped at step {i} (deadline)")
            break
    return agent
