"""Pure-JAX act functions for ``api.deploy`` that reproduce the reference codebase's evaluation.

  flat(agent)                   a SACLearner's deterministic action (``agent.eval_actions``:
                                the tanh-squashed Gaussian's mode)
  opal_skills(meta, opal, H, B, d)    SUPE / trajectory skills: every H steps the high-level actor's
                                mode, mapped out of tanh space (``TanhConverter.from_tanh``), is held
                                as the latent; each step samples the OPAL decoder pi(a | s, z) and
                                clips to [-1, 1] (``OPAL.sample_skill_actions``, as
                                ``MetaPolicyActionWrapper`` does at evaluation)
  hilp_skills(meta, hilp, H, B, d)    SUPE (HILP) / HILP skills: the same, with the latent normalised to
                                unit length and HILP's skill policy as the decoder

Each returns (act_fn, state0) for ``api.deploy(act_fn, state0)``; B is the evaluation batch.
"""
import jax
import jax.numpy as jnp
import numpy as np

_EPS = 1e-5


def _from_tanh(u):
    return jnp.arctanh(jnp.clip(u, -1 + _EPS, 1 - _EPS))


def flat(agent):
    apply_fn, params = agent.actor.apply_fn, agent.actor.params

    def act(obs, state, key):
        return jnp.clip(apply_fn({"params": params}, obs).mode(), -1.0, 1.0), state
    return act, None


def _hier(meta, decode, horizon, B, skill_dim, normalise):
    hi_apply, hi_params = meta.actor.apply_fn, meta.actor.params

    def act(obs, state, key):
        z, t = state
        u = hi_apply({"params": hi_params}, obs).mode()
        new_z = _from_tanh(u)
        if normalise:
            new_z = new_z / jnp.linalg.norm(new_z, axis=-1, keepdims=True)
        z = jnp.where((t % horizon == 0)[:, None], new_z, z)
        a = jnp.clip(decode(obs, z, key), -1.0, 1.0)
        return a, (z, t + 1)
    state0 = (np.zeros((B, skill_dim), np.float32), np.zeros((B,), np.int32))
    return act, state0


def opal_skills(meta, opal, horizon, B, skill_dim):
    params = opal.train_state.params

    def decode(obs, z, key):
        return opal.vae(params, obs, skills=z, method="act").sample(seed=key)
    return _hier(meta, decode, horizon, B, skill_dim, normalise=False)


def hilp_skills(meta, hilp, horizon, B, skill_dim):
    def decode(obs, z, key):
        return hilp.network(obs, z, temperature=1.0, method="skill_actor").sample(seed=key)
    return _hier(meta, decode, horizon, B, skill_dim, normalise=True)
