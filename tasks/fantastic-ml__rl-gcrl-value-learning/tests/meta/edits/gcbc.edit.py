"""Baseline gcbc (replaces the editable region of ogbench/impls/value_rule.py).

GCBC (the null): no value learning.

actor_q is identically zero, so the fixed DDPG+BC actor loss reduces to goal-conditioned
behaviour cloning on the harness's actor goals (OGBench impls/agents/gcbc.py: -log pi(a | s, g),
batch 1024).  Measures what the actor gets from the data and relabelling alone.
"""
_FILE = 'ogbench/impls/value_rule.py'

_CONTENT = '"""GCBC (the null): no value learning.\n\nactor_q is identically zero, so the fixed DDPG+BC actor loss reduces to goal-conditioned\nbehaviour cloning on the harness\'s actor goals (OGBench impls/agents/gcbc.py: -log pi(a | s, g),\nbatch 1024).  Measures what the actor gets from the data and relabelling alone.\n"""\nimport jax.numpy as jnp\n\n\nclass ValueRule:\n    def __init__(self, setting, obs_dim, action_dim):\n        self.alpha = 1.0\n        self.batch_size = 1024\n        self.goal_encoder = None\n\n    def networks(self, ex_observations, ex_actions, ex_goals):\n        return {}\n\n    def init_params(self, params):\n        return params\n\n    def make_batch(self, data, idxs):\n        return {}\n\n    def critic_loss(self, network, batch, grad_params, rng):\n        return 0.0, {}\n\n    def actor_q(self, network, observations, actions, goals):\n        return jnp.zeros(observations.shape[:-1])\n\n    def after_update(self, old_params, new_params):\n        return new_params\n'

OPS = [
    {
        "op": "replace",
        "file": _FILE,
        "start_line": 38,
        "end_line": 124,
        "content": _CONTENT,
    },
]
