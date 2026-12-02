"""Trajectory-skill pretraining (OPAL-style VAE) on the prior data.

Port of ``run_opal.py`` (rail-berkeley/supe@b4d1dfb), the script that produced SUPE's skill
checkpoints: ``OPAL.create`` with ``configs/opal_config.py`` and the OGBench overrides
(GRU encoder width 512, decoder / prior 512x512x512), H-step chunks of the prior trajectories
(``ChunkDataset``, chunks never cross a trajectory boundary), batch 256, Adam 3e-4, 1M VAE
updates. Upstream also trains an IQL head on task rewards inside the same loop
(``update_iql``); it reads the VAE through ``encode`` without a gradient into the VAE, is never
used by the online methods, and draws no randomness from the VAE's key, so it is left out: the
VAE parameters are the same as upstream's for the same batches.
"""
import os
import time

import jax
import numpy as np

from configs import opal_config as _opal_config
from supe.data import ChunkDataset, Dataset
from supe.pretraining.opal import OPAL

from r2lib.data import supe_dict



def _smoke_cap(steps):
    """Smoke copies of the task only (the orchestrator forwards TASKRT_SMOKE_PRETRAIN_STEPS when set)."""
    cap = os.environ.get("TASKRT_SMOKE_PRETRAIN_STEPS", "")
    return min(steps, int(cap)) if cap else steps

def default_config(kl_coef=0.1):
    c = _opal_config.get_config()
    c.vae_encoder_hidden_size = 512           # OGBench branch of run_opal.py / train_finetuning_supe.py
    c.vae_hidden_dims = (512, 512, 512)
    c.kl_coef = kl_coef
    return c


def create(config, seed, obs_dim, act_dim, horizon):
    rng = jax.random.PRNGKey(seed)
    agent_rng, rng = jax.random.split(rng)
    ex_obs = np.zeros((obs_dim,), np.float32)
    ex_act = np.zeros((act_dim,), np.float32)
    return OPAL.create(config, agent_rng, ex_obs, ex_act, chunk_size=horizon), rng


def _chunk_batch(ds, gen, n, horizon):
    """``ChunkDataset.sample_chunk`` with the n distinct chunk starts drawn by a Generator: the same
    distribution (uniform over the allowed starts, without replacement). The reference call,
    ``np.random.choice(replace=False)``, permutes all ~2M allowed starts on every call (~25 ms per
    batch); the Generator draws the same distribution without that cost."""
    indx = gen.choice(ds._allowed_indx, size=(n,), replace=False)
    chunk_indx = indx[..., None] + np.arange(horizon)
    batch = Dataset.sample(ds, n * horizon, keys=("observations", "next_observations", "actions", "rewards", "masks"),
                           indx=chunk_indx)
    return dict(seq_observations=batch["observations"], next_seq_observations=batch["next_observations"],
                seq_actions=batch["actions"], seq_rewards=batch["rewards"],
                seq_masks=1 - (np.cumsum(batch["masks"] == 0, axis=-1) > 0))


def pretrain(prior, config, seed, horizon=4, steps=1_000_000, batch_size=256, log=print, log_every=50_000,
             deadline=None):
    """Returns the trained OPAL agent (VAE: encoder, prior, skill decoder)."""
    steps = _smoke_cap(steps)
    np.random.seed(seed)
    gen = np.random.default_rng(seed)
    od, ad = prior["observations"].shape[-1], prior["actions"].shape[-1]
    agent, rng = create(config, seed, od, ad, horizon)
    ds = ChunkDataset.create(dataset=Dataset(supe_dict(prior)), chunk_size=horizon, agent=None,
                             tanh_converter=None, label_skills=False)
    t0 = time.time()
    for i in range(1, steps + 1):
        curr_rng, rng = jax.random.split(rng)
        batch = _chunk_batch(ds, gen, batch_size, horizon)
        agent, info = agent.update_vae(batch, aux=(i % log_every == 0))
        if i % log_every == 0:
            log(f"[opal] step {i} recon {float(info['recon_loss']):.4f} kl {float(info['kl_loss']):.4f} "
                f"({time.time() - t0:.0f}s)")
        if deadline is not None and time.time() > deadline:
            log(f"[opal] stopped at step {i} (deadline)")
            break
    return agent
