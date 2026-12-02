"""The prior trajectories as the reference codebase's dataset objects.

Port of ``supe/data/ogbench_dataset.py::get_ogbench_dataset`` (rail-berkeley/supe@b4d1dfb) for
reward-free data. Upstream receives a task-relabelled copy of the same trajectories and then
discards the task information on every path the online methods use: offline rewards are replaced
by the dataset minimum (-1, ``offline_relabel_type=min``) and offline masks by a reward model
trained online. Here the data never carries a task, so ``rewards`` is the constant -1 and
``masks`` the constant 1, which gives the same dataset minimum and the same chunk statistics;
``dones`` / ``traj_ends`` are trajectory boundaries exactly as upstream computes them (an
observation discontinuity or a terminal flag), vectorised.
"""
import numpy as np

from supe.data import Dataset


def traj_ends(d):
    nxt = np.empty(len(d["observations"]), bool)
    nxt[:-1] = np.linalg.norm(d["observations"][1:] - d["next_observations"][:-1], axis=-1) > 1e-6
    nxt[-1] = True
    return nxt


def supe_dict(d, clip_to_eps=True, eps=1e-5, keep_traj_ends=True):
    """dataset_dict in upstream's layout: observations, actions, rewards, masks, next_observations,
    dones (bool), traj_ends (bool, optional)."""
    out = {"observations": d["observations"].astype(np.float32),
           "next_observations": d["next_observations"].astype(np.float32)}
    a = d["actions"].astype(np.float32)
    if clip_to_eps:
        a = np.clip(a, -(1 - eps), 1 - eps)
    out["actions"] = a
    te = traj_ends(d)
    out["dones"] = te | (d["terminals"] == 1.0)
    out["dones"][-1] = True
    out["rewards"] = -np.ones(len(a), np.float32)
    out["masks"] = np.ones(len(a), np.float32)
    if keep_traj_ends:
        out["traj_ends"] = te
    return out


def supe_dataset(d, **kw):
    return Dataset(supe_dict(d, **kw))
