"""Offline empowerment estimator pretraining on the prior data, and its batched evaluation.

Port of ``train_offline.py`` with ``agents/empowerment_skill.py`` (ishirgarg/offline-empowerment
@7c2b32e), Table 1 hyperparameters of the paper (K = 50 skills, Q/V and policy 512x3 with
LayerNorm, value latent d = 256, lr 3e-4, batch 1024, discount 0.99, tau 0.005, clipped-linexp
t = 5, sigma_a = 0.01 (Table 2, every dataset), alpha_bc = 0.001, one s+ sample per update,
1M steps). ``empowerment(...)`` is the repo's ``skill_empowerment_fast`` with 64 s+ samples per
skill (Table 5), as its online agents evaluate it. The estimator never sees a task.

The repo's other estimators (CF / CF-FlowBC / DV / DADS, agents/empowerment_*.py) are importable
the same way and share the ``create`` / ``update`` interface; they have no ``empowerment(s)`` on
arbitrary states in the online sense the paper uses, which is why only this one is wired here.
"""
import random
import os
import time

import jax
import numpy as np

from agents.empowerment_skill import EmpowermentAgent, get_config as _emp_config
from agents.online_crl import skill_empowerment_fast
from utils.datasets import Dataset as EDataset, GCDataset as EGCDataset



def _smoke_cap(steps):
    """Smoke copies of the task only (the orchestrator forwards TASKRT_SMOKE_PRETRAIN_STEPS when set)."""
    cap = os.environ.get("TASKRT_SMOKE_PRETRAIN_STEPS", "")
    return min(steps, int(cap)) if cap else steps

def default_config():
    c = _emp_config()
    c.num_skills = 50
    c.value_latent_dim = 256
    c.hidden_dims = (512, 512, 512)
    c.actor_hidden_dims = (512, 512, 512)
    c.lr = 3e-4
    c.batch_size = 1024
    c.discount = 0.99
    c.tau = 0.005
    c.action_noise_std = 0.01
    c.bc_alpha = 0.001
    c.num_splus_samples = 1
    c.log_interval = 2 ** 30           # the logged E(s) estimate is not needed here (int32-safe)
    return c


def emp_dataset(prior):
    return EDataset.create(observations=prior["observations"].astype(np.float32),
                           actions=prior["actions"].astype(np.float32),
                           next_observations=prior["next_observations"].astype(np.float32),
                           terminals=prior["terminals"].astype(np.float32))


def pretrain(prior, seed, steps=1_000_000, config=None, log=print, log_every=50_000, deadline=None):
    config = config or default_config()
    steps = _smoke_cap(steps)
    ds = EGCDataset(emp_dataset(prior), config)
    random.seed(seed)
    np.random.seed(seed)
    ex = ds.sample(1)
    agent = EmpowermentAgent.create(seed, ex["observations"], ex["actions"], config)
    t0 = time.time()
    for i in range(1, steps + 1):
        agent, _ = agent.update(ds.sample(config["batch_size"]))
        if i % log_every == 0:
            log(f"[emp] step {i} ({time.time() - t0:.0f}s)")
        if deadline is not None and time.time() > deadline:
            log(f"[emp] stopped at step {i} (deadline)")
            break
    return agent


def with_eval_samples(agent, num_splus_samples=64):
    """The online agents evaluate E(s) with 64 s+ samples per skill (paper Table 5)."""
    import flax
    cfg = dict(agent.config)
    cfg["num_splus_samples"] = int(num_splus_samples)
    return agent.replace(config=flax.core.FrozenDict(**cfg))


_emp_jit = jax.jit(skill_empowerment_fast)


def empowerment(agent, observations, seed=0, chunk=1024):
    """E(s) for every row of ``observations`` (numpy, [N]), in fixed-size chunks (the repo's
    ``empowerment_np``; the last chunk is padded so the function compiles once)."""
    n = len(observations)
    out = np.empty((n,), np.float32)
    key = jax.random.PRNGKey(seed)
    for s in range(0, n, chunk):
        key, sub = jax.random.split(key)
        x = np.asarray(observations[s:s + chunk], np.float32)
        m = len(x)
        if m < chunk:
            x = np.concatenate([x, np.zeros((chunk - m,) + x.shape[1:], np.float32)])
        out[s:s + m] = np.asarray(_emp_jit(agent, x, sub))[:m]
    return out
