"""GCBC (the null): no value learning.

actor_q is identically zero, so the fixed DDPG+BC actor loss reduces to goal-conditioned
behaviour cloning on the harness's actor goals (OGBench impls/agents/gcbc.py: -log pi(a | s, g),
batch 1024).  Measures what the actor gets from the data and relabelling alone.
"""
import jax.numpy as jnp


class ValueRule:
    def __init__(self, setting, obs_dim, action_dim):
        self.alpha = 1.0
        self.batch_size = 1024
        self.goal_encoder = None

    def networks(self, ex_observations, ex_actions, ex_goals):
        return {}

    def init_params(self, params):
        return params

    def make_batch(self, data, idxs):
        return {}

    def critic_loss(self, network, batch, grad_params, rng):
        return 0.0, {}

    def actor_q(self, network, observations, actions, goals):
        return jnp.zeros(observations.shape[:-1])

    def after_update(self, old_params, new_params):
        return new_params
