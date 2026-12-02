"""CTDE training algorithm: MA2E on the IPPO backbone.

MA2E (Kang, Lee, Kim, Chong, Yun, "MA2E: Addressing Partial Observability in Multi-Agent
Reinforcement Learning with Masked Auto-Encoder", ICLR 2025). Port of the authors' code
cheesebro329/MA2E @ f24cbdb: components/masked_transformer.py (Base_Transformer,
Positional_Encoding), modules/agents/n_rnn_agent.py (NRNNAgent, use_MT_mode),
modules/layer/self_without_atten.py, learners/ppo_learner.py (MT_train), run/run.py (MT
pre-training and fine-tuning schedule), runners/parallel_runner.py (the agents' own
observation / action windows), config/default.yaml (MT_*) and the paper's Table 5.

* Each agent keeps a window of its own last T = 5 inputs (observation + one-hot previous
  action + one-hot id) and of its own previous actions (index / n_actions). A masked
  auto-encoder (torch.nn.Transformer, d_model 24, 4 heads, 3 encoder / 2 decoder layers,
  feed-forward 2048, post-norm, 'both' positional encoding over 2 n T tokens) receives the
  agent's own tokens in its own agent slot, all other agents' tokens masked to zero, and
  reconstructs every agent's observations. The newest reconstructed observations of all
  agents (the agent's own slot replaced by its true input) go through a single-head
  self-attention (q / k / v projections, scale 1/sqrt(E), no output projection); the
  agent's own attention output (fc0) and its input (fc1), H/2 each, feed a GRU (H = 128),
  a LayerNorm and the action head (NRNNAgent forward in MT mode).
* The MAE is trained only by its own masked-reconstruction loss (MT_train: per episode and
  agent one SGD step, lr 5e-4, on MSE(observations) + MSE(actions) with that agent's tokens
  kept; torch train mode, dropout 0.1), never by the policy loss: pre-training on the first
  ~100 episodes of the initial policy (MT_max_pretraining_episode, n_repeat 10: the extra
  steps keep the tokens of a random set of agents), then fine-tuning on recent episodes (8)
  after every training iteration, 300 times at most (n_repeat 2, 1 after the first half).
* Deployed actor: the "graph" kind (shared parameters, agent id in the observation): the
  windows live in the actor's carried state, the agent's own previous action is the
  evaluator-supplied "prev_action" source, the MAE / attention / GRU are graph nodes; the
  positional table, the token-slot map and two scalar constants are frozen graph params.

Window details as released: rows of the observation window before the episode's first
steps are zeros except the agent's one-hot id (parallel_runner initialises obs_all with the
id); the execution action window holds the agent's PREVIOUS actions (basic_controller reads
action_all[t-1]) while MT_train pairs each observation window with the same step's stored
action window, which already contains the step's own action (a_{t-4..t}); action tokens are
action index / n_actions.

Backbone: the task's IPPO (Mava rec_ippo, the `ippo` arm: decentralised recurrent critic,
GAE, clipped PPO, per-task Sable hyperparameters); the paper attaches MA2E to IPPO among
other backbones (App. C, Fig. 12). Release bugs ported to the paper's intent: (1) at
execution the release places EVERY agent's own history in agent slot 0 (generate_mae_input)
while the execution mask keeps slot (row % n), so only agent 0's encoder sees its own
history; here each agent's history sits in its own slot, its own reconstructed slot is
replaced by its input and its own attention output is read. Deviations forced by the harness
/ budget: pre-training episodes are environment steps of the task's 20M budget (the release
does not count them); "episodes" for the MAE updates are per-environment rollout chunks
(windows are reset-aware, so every window is an in-episode window); the critic is the
backbone's (the release builds a second MT-mode network with an untrained, frozen MAE).
"""
import math
from typing import Any, Dict, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
import optax
from flax import linen as nn
from jax import tree

from mava.networks import RecurrentValueNet
from mava.networks.torsos import MLPTorso
from mava.systems.ctde.actor_family import DeployedActor, distribution
from mava.utils.multistep import calculate_gae

COMMON = dict(gamma=0.99, gae_lambda=0.95, vf_coef=0.5, hidden_state_dim=128)
# the ippo arm's per-task values (Sable release onpolicy_params.csv, rows rec_ippo)
HPARAMS: Dict[str, Dict[str, Any]] = {
    "smacv2_5_units": dict(num_minibatches=2, max_grad_norm=5.0, ppo_epochs=8, clip_eps=0.2,
                            recurrent_chunk_size=128, ent_coef=0.01, critic_lr=0.0005,
                            actor_lr=0.0005),
    "large-4ag-hard": dict(num_minibatches=4, max_grad_norm=10.0, ppo_epochs=4, clip_eps=0.05,
                            recurrent_chunk_size=128, ent_coef=0.01, critic_lr=0.00025,
                            actor_lr=0.0005),
    "con-7x7x5a": dict(num_minibatches=8, max_grad_norm=10.0, ppo_epochs=4, clip_eps=0.05,
                          recurrent_chunk_size=8, ent_coef=0.0, critic_lr=0.0005,
                          actor_lr=0.00025),
    "smacv2_10_units": dict(num_minibatches=2, max_grad_norm=5.0, ppo_epochs=8, clip_eps=0.2,
                            recurrent_chunk_size=128, ent_coef=0.01, critic_lr=0.0005,
                            actor_lr=0.0005),
    "tiny-4ag-hard": dict(num_minibatches=8, max_grad_norm=5.0, ppo_epochs=8, clip_eps=0.1,
                          recurrent_chunk_size=16, ent_coef=0.01, critic_lr=0.0001,
                          actor_lr=0.0005),
    "con-15x15x23a": dict(num_minibatches=8, max_grad_norm=10.0, ppo_epochs=4, clip_eps=0.05,
                          recurrent_chunk_size=8, ent_coef=0.0, critic_lr=0.0005,
                          actor_lr=0.00025),
    "smacv2_20_units": dict(num_minibatches=2, max_grad_norm=5.0, ppo_epochs=8, clip_eps=0.2,
                            recurrent_chunk_size=128, ent_coef=0.01, critic_lr=0.0005,
                            actor_lr=0.0005),
    "medium-4ag-hard": dict(num_minibatches=4, max_grad_norm=10.0, ppo_epochs=4, clip_eps=0.05,
                            recurrent_chunk_size=128, ent_coef=0.01, critic_lr=0.00025,
                            actor_lr=0.0005),
    "small-4ag-hard": dict(num_minibatches=8, max_grad_norm=5.0, ppo_epochs=8, clip_eps=0.1,
                          recurrent_chunk_size=16, ent_coef=0.01, critic_lr=0.0001,
                          actor_lr=0.0005),
    "con-10x10x10a": dict(num_minibatches=8, max_grad_norm=10.0, ppo_epochs=4, clip_eps=0.05,
                          recurrent_chunk_size=8, ent_coef=0.0, critic_lr=0.0005,
                          actor_lr=0.00025),
}
# MA2E (config/default.yaml MT_*, paper Table 5; rnn_hidden_dim from default.yaml)
MT = dict(d=24, heads=4, n_enc=3, n_dec=2, ff=2048, T=5, H=128, dropout=0.1, lr=5e-4,
          pretrain_episodes=100, pretrain_batch=32, pretrain_repeat=10, finetune_total=300,
          finetune_episodes=8, ln_eps=1e-5)
PRETRAIN_EPISODES = MT["pretrain_episodes"]


# ----------------------------------------------------------------------------------
# The deployed actor as a graph spec
# ----------------------------------------------------------------------------------
def build_spec(n: int, obs_dim: int, n_actions: int) -> Dict[str, Any]:
    T, d, H, ff, eps = MT["T"], MT["d"], MT["H"], MT["ff"], MT["ln_eps"]
    E = obs_dim + n_actions
    L = 2 * n * T
    N = []

    def node(name, op, inp=None, **kw):
        nd = {"name": name, "op": op, **kw}
        if inp is not None:
            nd["in"] = inp
        N.append(nd)

    node("x", "concat", ["obs", "prev_action"])
    node("hist", "history", "x", len=T, features=E)
    node("pa_row", "reshape", "prev_action", shape=[1, n_actions])
    node("a_scale", "param", shape=[n_actions, 1])
    node("pa_s", "matmul", ["pa_row", "a_scale"])
    node("pa_v", "reshape", "pa_s", shape=[1])
    node("ahist", "history", "pa_v", len=T, features=1)
    # the release's window rows before the episode's first steps are zeros except the agent's
    # one-hot id (parallel_runner initialises obs_all with the id): a filled-row mask from a
    # window of ones, and the id placed in the empty rows
    node("zero1", "param", shape=[1])
    node("one1", "param", shape=[1])
    node("neg", "param", shape=[1])
    node("o_first", "slice", "obs", start=0, stop=1)
    node("o_zero", "mul", ["o_first", "zero1"])
    node("unit", "add", ["o_zero", "one1"])
    node("mh", "history", "unit", len=T, features=1)
    # Mava's AgentIDWrapper PREPENDS the one-hot id: obs = [id (n), observation]
    node("id", "slice", "obs", start=0, stop=n)
    node("id_row", "reshape", "id", shape=[1, n])
    node("id_col", "reshape", "id", shape=[n, 1])
    node("id_row3", "reshape", "id", shape=[1, 1, n])
    node("o_head", "slice", "obs", start=n, stop=obs_dim)
    node("zero_head", "param", shape=[obs_dim - n])
    node("z_head", "mul", ["o_head", "zero_head"])
    node("zero_tail", "param", shape=[n_actions])
    node("z_tail", "mul", ["prev_action", "zero_tail"])
    node("idE", "concat", ["id", "z_head", "z_tail"])
    node("idE_row", "reshape", "idE", shape=[1, E])
    node("mh_neg", "mul", ["mh", "neg"])
    node("empty", "add", ["mh_neg", "one1"])
    node("pad", "matmul", ["empty", "idE_row"])
    node("histp", "add", ["hist", "pad"])
    node("hist3", "reshape", "histp", shape=[T, E, 1])
    node("sc_o", "matmul", ["hist3", "id_row3"])
    node("sc_ot", "transpose", "sc_o", perm=[0, 2, 1])
    node("tok_o", "reshape", "sc_ot", shape=[T * n, E])
    node("ahist3", "reshape", "ahist", shape=[T, 1, 1])
    node("sc_a", "matmul", ["ahist3", "id_row3"])
    node("sc_at", "transpose", "sc_a", perm=[0, 2, 1])
    node("tok_a", "reshape", "sc_at", shape=[T * n, 1])
    node("emb_o", "dense", "tok_o", units=d, init="lecun")
    node("emb_a", "dense", "tok_a", units=d, init="lecun")
    node("emb", "concat", ["emb_o", "emb_a"])
    node("tok", "reshape", "emb", shape=[L, d])
    node("slot_map", "param", shape=[n, L])
    node("keep_row", "matmul", ["id_row", "slot_map"])
    node("keep", "reshape", "keep_row", shape=[L, 1])
    node("tokm", "mul", ["tok", "keep"])
    node("pos", "param", shape=[L, d])
    node("x0", "add", ["tokm", "pos"])
    h = "x0"
    for i in range(MT["n_enc"]):
        node(f"e{i}_a", "attention", h, heads=MT["heads"], proj=True, out_proj=True)
        node(f"e{i}_r1", "add", [h, f"e{i}_a"])
        node(f"e{i}_n1", "layernorm", f"e{i}_r1", eps=eps)
        node(f"e{i}_f1", "dense", f"e{i}_n1", units=ff, init="lecun")
        node(f"e{i}_f1a", "act", f"e{i}_f1", fn="relu")
        node(f"e{i}_f2", "dense", f"e{i}_f1a", units=d, init="lecun")
        node(f"e{i}_r2", "add", [f"e{i}_n1", f"e{i}_f2"])
        node(f"e{i}_n2", "layernorm", f"e{i}_r2", eps=eps)
        h = f"e{i}_n2"
    node("enc_n", "layernorm", h, eps=eps)
    y = "x0"
    for i in range(MT["n_dec"]):
        node(f"d{i}_sa", "attention", y, heads=MT["heads"], proj=True, out_proj=True)
        node(f"d{i}_r1", "add", [y, f"d{i}_sa"])
        node(f"d{i}_n1", "layernorm", f"d{i}_r1", eps=eps)
        node(f"d{i}_ca", "attention", f"d{i}_n1", kv="enc_n", heads=MT["heads"], proj=True, out_proj=True)
        node(f"d{i}_r2", "add", [f"d{i}_n1", f"d{i}_ca"])
        node(f"d{i}_n2", "layernorm", f"d{i}_r2", eps=eps)
        node(f"d{i}_f1", "dense", f"d{i}_n2", units=ff, init="lecun")
        node(f"d{i}_f1a", "act", f"d{i}_f1", fn="relu")
        node(f"d{i}_f2", "dense", f"d{i}_f1a", units=d, init="lecun")
        node(f"d{i}_r3", "add", [f"d{i}_n2", f"d{i}_f2"])
        node(f"d{i}_n3", "layernorm", f"d{i}_r3", eps=eps)
        y = f"d{i}_n3"
    node("dec_n", "layernorm", y, eps=eps)
    node("dec_pairs", "reshape", "dec_n", shape=[T * n, 2, d])
    node("dec_o1", "slice", "dec_pairs", start=0, stop=1, axis=-2)
    node("dec_o", "reshape", "dec_o1", shape=[T * n, d])
    node("rec", "dense", "dec_o", units=E, init="lecun")
    node("rec_last", "slice", "rec", start=(T - 1) * n, stop=T * n, axis=-2)
    node("rl_neg", "mul", ["rec_last", "neg"])
    node("x_row", "reshape", "x", shape=[1, E])
    node("diff", "add", ["x_row", "rl_neg"])
    node("dm", "mul", ["diff", "id_col"])
    node("cur", "add", ["rec_last", "dm"])
    node("satt", "attention", "cur", heads=1, proj=True, out_proj=False)
    node("own", "matmul", ["id_row", "satt"])
    node("own_v", "reshape", "own", shape=[E])
    node("fc0", "dense", "own_v", units=H // 2, init="lecun")
    node("fc0a", "act", "fc0", fn="relu")
    node("fc1", "dense", "x", units=H // 2, init="orth_sqrt2")
    node("fc1a", "act", "fc1", fn="relu")
    node("cat", "concat", ["fc0a", "fc1a"])
    node("gru", "gru", "cat", units=H)
    node("ln", "layernorm", "gru", eps=eps)
    return dict(kind="graph", nodes=N, out="ln", shared=True, add_agent_id=True)


MAE_NODES_PREFIX = ("emb_o", "emb_a", "e0_", "e1_", "e2_", "d0_", "d1_", "enc_n", "dec_n", "rec")
FROZEN = ("a_scale", "slot_map", "pos", "neg", "zero1", "one1", "zero_head", "zero_tail")


def is_mae(name):
    return name in ("emb_o", "emb_a", "enc_n", "dec_n", "rec") or (
        len(name) > 2 and name[0] in "ed" and name[1].isdigit() and name[2] == "_")


def positional_both(n, T, d):
    """Positional_Encoding 'both' as Base_Transformer.add_new_position builds it."""
    L = 2 * T * n
    i2 = np.arange(0, d, 2, dtype=np.float32)

    def enc(pos):
        pe = np.zeros((L, d), np.float32)
        pe[:, 0::2] = np.sin(pos / 10000 ** (i2 / d))
        pe[:, 1::2] = np.cos(pos / 10000 ** (i2 / d))
        return pe

    agent_pos = np.zeros((L, 1), np.float32)
    time_pos = np.zeros((L, 1), np.float32)
    for i in range(n):
        for j in range(T):
            agent_pos[n * 2 * j + i * 2, 0] = i + 1
            agent_pos[n * 2 * j + i * 2 + 1, 0] = i + 1
    for i in range(T):
        for j in range(n * 2):
            time_pos[i * n * 2 + j, 0] = i + 1
    pe, pe2 = enc(time_pos), enc(agent_pos)
    return np.concatenate([pe[:L // 2], pe2[L // 2:]], 0)


def slot_tokens(n, T):
    """(n, 2nT): the tokens of agent slot j (Base_Transformer masking / execution_masking)."""
    m = np.zeros((n, 2 * n * T), np.float32)
    for j in range(n):
        m[j, j * 2::n * 2] = 1.0
        m[j, j * 2 + 1::n * 2] = 1.0
    return m


# ----------------------------------------------------------------------------------
# Train-form MAE (masked_transformer.Base_Transformer.forward(train=True)) in JAX, on the
# graph's parameters + the decoder action embedding (not deployed)
# ----------------------------------------------------------------------------------
def _dense(p, x):
    return x @ p["kernel"] + p["bias"]


def _ln(p, x, eps):
    m = x.mean(-1, keepdims=True)
    v = ((x - m) ** 2).mean(-1, keepdims=True)
    return (x - m) / jnp.sqrt(v + eps) * p["scale"] + p["bias"]


def _drop(x, rate, key):
    if key is None:
        return x
    keep = jax.random.bernoulli(key, 1.0 - rate, x.shape)
    return jnp.where(keep, x / (1.0 - rate), 0.0)


def _mha(p, q_in, kv_in, heads, rate, key):
    d = q_in.shape[-1]
    q, k, v = _dense(p["q"], q_in), _dense(p["k"], kv_in), _dense(p["v"], kv_in)
    hd = d // heads
    split = lambda t: jnp.swapaxes(t.reshape(t.shape[:-1] + (heads, hd)), -2, -3)
    q, k, v = split(q) / np.sqrt(hd), split(k), split(v)
    a = jax.nn.softmax(q @ jnp.swapaxes(k, -1, -2), axis=-1)
    a = _drop(a, rate, key)
    o = jnp.swapaxes(a @ v, -2, -3).reshape(q_in.shape)
    return _dense(p["o"], o)


def mae_forward(P, dec_a, tok_o, tok_a, keep, pos, key=None):
    """tok_o (B, nT, E), tok_a (B, nT, 1), keep (B, 2nT) -> reconstructed (obs, act).
    key=None: eval mode; otherwise dropout 0.1 at torch's places."""
    eps, rate, heads = MT["ln_eps"], MT["dropout"], MT["heads"]
    B, nT, _ = tok_o.shape
    d = MT["d"]
    keys = list(jax.random.split(key, 64)) if key is not None else [None] * 64
    kit = iter(keys)
    eo, ea = _dense(P["emb_o"], tok_o), _dense(P["emb_a"], tok_a)
    tok = jnp.stack([eo, ea], axis=2).reshape(B, 2 * nT, d)
    x0 = tok * keep[..., None] + pos
    h = x0
    for i in range(MT["n_enc"]):
        a = _mha(P[f"e{i}_a"], h, h, heads, rate, next(kit))
        h = _ln(P[f"e{i}_n1"], h + _drop(a, rate, next(kit)), eps)
        f = _dense(P[f"e{i}_f2"], _drop(jax.nn.relu(_dense(P[f"e{i}_f1"], h)), rate, next(kit)))
        h = _ln(P[f"e{i}_n2"], h + _drop(f, rate, next(kit)), eps)
    mem = _ln(P["enc_n"], h, eps)
    y = x0
    for i in range(MT["n_dec"]):
        a = _mha(P[f"d{i}_sa"], y, y, heads, rate, next(kit))
        y = _ln(P[f"d{i}_n1"], y + _drop(a, rate, next(kit)), eps)
        a = _mha(P[f"d{i}_ca"], y, mem, heads, rate, next(kit))
        y = _ln(P[f"d{i}_n2"], y + _drop(a, rate, next(kit)), eps)
        f = _dense(P[f"d{i}_f2"], _drop(jax.nn.relu(_dense(P[f"d{i}_f1"], y)), rate, next(kit)))
        y = _ln(P[f"d{i}_n3"], y + _drop(f, rate, next(kit)), eps)
    out = _ln(P["dec_n"], y, eps)
    return _dense(P["rec"], out[:, 0::2]), _dense(dec_a, out[:, 1::2])


def mt_loss(mae_p, dec_a, frozen, win_o, win_a, keep_slots, key):
    """win_o (B, n, T, E) / win_a (B, n, T, 1): the agents' windows at B steps; keep_slots
    (n,) bool: the agent slots whose tokens stay unmasked. MSE(obs) + MSE(act)."""
    B, n, T, E = win_o.shape
    tok_o = jnp.swapaxes(win_o, 1, 2).reshape(B, T * n, E)       # position t*n + agent
    tok_a = jnp.swapaxes(win_a, 1, 2).reshape(B, T * n, 1)
    keep = (keep_slots.astype(jnp.float32) @ frozen["slot_map"])  # (2nT,)
    keep = jnp.broadcast_to(keep, (B, keep.shape[0]))
    ro, ra = mae_forward(mae_p, dec_a, tok_o, tok_a, keep, frozen["pos"], key)
    return jnp.mean((tok_o - ro) ** 2) + jnp.mean((tok_a - ra) ** 2)


# ----------------------------------------------------------------------------------
class TrainState(NamedTuple):
    actor_params: Any
    critic_params: Any
    dec_a: Any
    actor_opt: Any
    critic_opt: Any
    n_updates: Any            # completed training iterations (incl. pre-training ones)


class Carry(NamedTuple):
    policy_h: Any             # the graph carry: windows + GRU state, (E, A, carry_dim)
    critic_h: Any
    prev_action: Any          # (E, A) int32, -1 = none


class _GAEBatch(NamedTuple):
    done: Any
    value: Any
    reward: Any


def _pmean(x):
    return jax.lax.pmean(jax.lax.pmean(x, "batch"), "device")


class Algorithm:
    ADD_AGENT_ID = True

    def __init__(self, info):
        self.info = info
        self.cfg = {**COMMON, **HPARAMS[info.setting]}
        c = self.cfg
        self.num_agents = n = info.num_agents
        self.num_envs = info.num_envs
        self.rollout_length = info.rollout_length
        self.n_actions = info.action_dim
        assert self.rollout_length % c["recurrent_chunk_size"] == 0
        assert self.num_envs % c["num_minibatches"] == 0
        self.obs_dim = int(info.observation_example.agents_view.shape[-1])
        self.E = self.obs_dim + self.n_actions
        self.spec = build_spec(n, self.obs_dim, self.n_actions)
        self.actor = DeployedActor(self.spec, info.action_dim, n)
        self.critic = RecurrentValueNet(
            pre_torso=MLPTorso(layer_sizes=[128], activation="relu", use_layer_norm=False),
            post_torso=MLPTorso(layer_sizes=[128], activation="relu", use_layer_norm=False),
            hidden_state_dim=c["hidden_state_dim"], centralised_critic=False)
        self.actor_optim = optax.chain(optax.clip_by_global_norm(c["max_grad_norm"]),
                                       optax.adam(c["actor_lr"], eps=1e-5))
        self.critic_optim = optax.chain(optax.clip_by_global_norm(c["max_grad_norm"]),
                                        optax.adam(c["critic_lr"], eps=1e-5))
        steps_per_update = info.num_envs * info.rollout_length * info.update_batch_size
        # ~100 pre-training episodes of the initial policy, in whole training iterations
        self.pretrain_updates = max(1, math.ceil(PRETRAIN_EPISODES * info.time_limit / steps_per_update))
        T = MT["T"]
        self.hist_off = 0                         # carry layout: hist (T*E) | ahist (T) | ...
        self.ahist_off = T * self.E
        self.mh_off = T * self.E + T             # ... | mh (T) | gru (H)
        self.gru_off = T * self.E + 2 * T

    # ------------------------------------------------------------------------------
    def _carry(self):
        h = self.actor.initialize_carry((self.num_envs, self.num_agents))
        z = jnp.zeros((self.num_envs, self.num_agents, self.cfg["hidden_state_dim"]), jnp.float32)
        return Carry(h, z, -jnp.ones((self.num_envs, self.num_agents), jnp.int32))

    def init(self, key):
        k_a, k_c, k_d = jax.random.split(key, 3)
        ex = self.info.observation_example
        ap = self.actor.init(k_a, ex.agents_view, ex.action_mask)
        n, T, d = self.num_agents, MT["T"], MT["d"]
        p = dict(ap["params"])
        p["a_scale"] = jnp.arange(self.n_actions, dtype=jnp.float32).reshape(-1, 1) / self.n_actions
        p["slot_map"] = jnp.asarray(slot_tokens(n, T))
        p["pos"] = jnp.asarray(positional_both(n, T, d))
        p["neg"] = -jnp.ones((1,), jnp.float32)
        p["zero1"], p["one1"] = jnp.zeros((1,), jnp.float32), jnp.ones((1,), jnp.float32)
        p["zero_head"] = jnp.zeros((self.obs_dim - n,), jnp.float32)
        p["zero_tail"] = jnp.zeros((self.n_actions,), jnp.float32)
        ap = {"params": p}
        init_obs = tree.map(lambda x: jnp.repeat(x[None, None], self.num_envs, axis=1), ex)
        init_done = jnp.zeros((1, self.num_envs, self.num_agents), dtype=bool)
        carry = self._carry()
        cp = self.critic.init(k_c, carry.critic_h, (init_obs, init_done))
        bound = 1.0 / math.sqrt(d)                 # torch nn.Linear(d, 1) default init
        kk, kb = jax.random.split(k_d)
        dec_a = {"kernel": jax.random.uniform(kk, (d, 1), minval=-bound, maxval=bound),
                 "bias": jax.random.uniform(kb, (1,), minval=-bound, maxval=bound)}
        ts = TrainState(ap, cp, dec_a, self.actor_optim.init(ap), self.critic_optim.init(cp),
                        jnp.zeros((), jnp.int32))
        return ts, carry

    def _policy(self, ap, h, obs, done, prev):
        return self.actor.logits_rec(ap, h, obs.agents_view, obs.action_mask, done, prev)

    def act(self, ts, carry, observation, prev_done, key):
        obs = tree.map(lambda x: x[None], observation)
        done = prev_done[None]
        h, lg = self._policy(ts.actor_params, carry.policy_h, obs, done, carry.prev_action[None])
        ch, value = self.critic.apply(ts.critic_params, carry.critic_h, (obs, done))
        pi = distribution(lg)
        action = pi.sample(seed=key)
        log_prob = pi.log_prob(action)
        action, log_prob, value = action[0], log_prob[0], value[0]
        return action, Carry(h, ch, action.astype(jnp.int32)), {"value": value, "log_prob": log_prob}

    def actor_params(self, ts):
        return ts.actor_params

    def export_actor(self, ts):
        return dict(self.spec), ts.actor_params

    # ------------------------------------------------------------------------------
    def _windows(self, traj):
        """The agents' MAE training windows at every rollout step: the observation window is
        the actor's history buffer after the step's input (o_{t-4..t}), the action window the
        release's training one (a_{t-4..t}); (R, E_env, A, T, E), (R, E_env, A, T, 1)."""
        T, E = MT["T"], self.E
        h = traj.act_carry.policy_h
        buf_o = h[..., self.hist_off:self.hist_off + T * E].reshape(h.shape[:-1] + (T, E))
        buf_a = h[..., self.ahist_off:self.ahist_off + T].reshape(h.shape[:-1] + (T, 1))
        done = traj.done[..., None, None]
        buf_o, buf_a = jnp.where(done, 0.0, buf_o), jnp.where(done, 0.0, buf_a)
        prev = traj.act_carry.prev_action
        pa = jax.nn.one_hot(prev, self.n_actions) * (1.0 - traj.done[..., None])
        x = jnp.concatenate([traj.obs.agents_view, pa], -1)
        pa_v = (jnp.where(traj.done, 0, jnp.maximum(prev, 0)) * (prev >= 0)).astype(jnp.float32) / self.n_actions
        win_o = jnp.concatenate([buf_o[..., 1:, :], x[..., None, :]], -2)
        buf_m = jnp.where(done, 0.0, h[..., self.mh_off:self.mh_off + T].reshape(h.shape[:-1] + (T, 1)))
        filled = jnp.concatenate([buf_m[..., 1:, :], jnp.ones_like(buf_m[..., :1, :])], -2)
        idE = jnp.concatenate([traj.obs.agents_view[..., :self.num_agents],
                               jnp.zeros(x.shape[:-1] + (self.obs_dim - self.num_agents,)),
                               jnp.zeros(x.shape[:-1] + (self.n_actions,))], -1)
        win_o = win_o + (1.0 - filled) * idE[..., None, :]
        win_a_exec = jnp.concatenate([buf_a[..., 1:, :], pa_v[..., None, None]], -2)
        # MT_train pairs the observation window with the stored action_all of the SAME step,
        # which already holds the step's own action (runner post-transition): a_{t-4..t}
        a_t = traj.action.astype(jnp.float32) / self.n_actions
        win_a = jnp.concatenate([win_a_exec[..., 1:, :], a_t[..., None, None]], -2)
        return win_o, win_a

    def _mt_round(self, ts, win_o, win_a, n_episodes, n_repeat, key):
        """MT_train on n_episodes environment chunks of this rollout: for each chunk and agent
        one SGD step with that agent's tokens kept, then n_repeat - 1 steps keeping a random
        set of agents' tokens (masking_type = seq)."""
        n = self.num_agents
        P = ts.actor_params["params"]
        mae_p = {k: v for k, v in P.items() if is_mae(k)}
        frozen = {k: P[k] for k in FROZEN}
        dec_a = ts.dec_a
        k_sel, key = jax.random.split(key)
        chunks = jax.random.choice(k_sel, self.num_envs, (n_episodes,), replace=False)
        # (R, E_env, A, T, F) -> per chunk (R, A, T, F)
        wo = jnp.take(win_o, chunks, axis=1).swapaxes(0, 1)
        wa = jnp.take(win_a, chunks, axis=1).swapaxes(0, 1)
        grad_fn = jax.value_and_grad(lambda mp, da, o, a, ks, k: mt_loss(mp, da, frozen, o, a, ks, k),
                                     argnums=(0, 1))

        def sgd(carry, xs):
            mp, da = carry
            o, a, ks, k = xs
            loss, (gm, gd) = grad_fn(mp, da, o, a, ks, k)
            gm, gd, loss = _pmean((gm, gd, loss))
            mp = tree.map(lambda p, g: p - MT["lr"] * g, mp, gm)
            da = tree.map(lambda p, g: p - MT["lr"] * g, da, gd)
            return (mp, da), loss

        # step order: repeat 0 = every chunk x every agent (that agent's tokens kept), then
        # n_repeat - 1 passes over the chunks keeping a random set of agents' tokens
        eye = jnp.eye(n, dtype=bool)
        e0 = np.repeat(np.arange(n_episodes), n)
        k0 = jnp.tile(eye, (n_episodes, 1))
        R1 = (n_repeat - 1) * n_episodes
        if R1:
            key, kr = jax.random.split(key)

            def rand_keep(k):
                km, kp = jax.random.split(k)
                m = jax.random.randint(km, (), 1, max(2, n - 1)) if n > 2 else jnp.int32(0)
                perm = jax.random.permutation(kp, n)
                return jnp.zeros((n,), bool).at[perm].set(jnp.arange(n) <= m)

            k1 = jax.vmap(rand_keep)(jax.random.split(kr, R1))
            steps_e = np.concatenate([e0, np.tile(np.arange(n_episodes), n_repeat - 1)])
            steps_keep = jnp.concatenate([k0, k1], 0)
        else:
            steps_e, steps_keep = e0, k0
        S = int(steps_e.shape[0])
        key, kd = jax.random.split(key)

        def sgd_idx(carry, xs):
            e, ks, k = xs
            return sgd(carry, (wo[e], wa[e], ks, k))

        xs = (jnp.asarray(steps_e, jnp.int32), steps_keep, jax.random.split(kd, S))
        (mae_p, dec_a), losses = jax.lax.scan(sgd_idx, (mae_p, dec_a), xs)
        P = dict(P)
        P.update(mae_p)
        return ts._replace(actor_params={"params": P}, dec_a=dec_a), losses.mean()

    # ------------------------------------------------------------------------------
    def update(self, ts, traj, last_observation, last_done, last_carry, key):
        c = self.cfg
        k_mt, k_ppo = jax.random.split(key)
        win_o, win_a = self._windows(traj)
        # the phase counter is the same in every vmapped learner copy; reading it through a
        # collective over the "batch" axis keeps the predicates unbatched, so cond / switch
        # run ONE branch (a batched predicate turns them into selects that run every branch:
        # pre-training, both fine-tuning variants and PPO on every update)
        n_upd = jax.lax.pmax(ts.n_updates, "batch")
        pre = n_upd < self.pretrain_updates
        fine = n_upd < self.pretrain_updates + MT["finetune_total"]
        half = n_upd < self.pretrain_updates + MT["finetune_total"] // 2

        def pretrain(ts):
            ep = min(MT["pretrain_batch"], self.num_envs)
            return self._mt_round(ts, win_o, win_a, ep, MT["pretrain_repeat"], k_mt)

        def finetune(ts):
            ep = min(MT["finetune_episodes"], self.num_envs)
            return jax.lax.cond(half, lambda t: self._mt_round(t, win_o, win_a, ep, 2, k_mt),
                                lambda t: self._mt_round(t, win_o, win_a, ep, 1, k_mt), ts)

        def no_mt(ts):
            return ts, jnp.zeros(())

        # pre-training: MAE only (the policy is the initial one); afterwards PPO, then the
        # MAE fine-tuning step of the same iteration
        ts_new, ppo_info = jax.lax.cond(pre, lambda t: (t, self._zero_info()),
                                        lambda t: self._ppo(t, traj, last_observation, last_done,
                                                            last_carry, k_ppo), ts)
        branch = jnp.where(pre, 0, jnp.where(fine, 1, 2))
        ts_new, mt_loss_v = jax.lax.switch(branch, [pretrain, finetune, no_mt], ts_new)
        info = dict(ppo_info)
        info["mt_loss"] = mt_loss_v
        return ts_new._replace(n_updates=ts.n_updates + 1), info

    # ------------------------------------------------------------------------------
    # PPO-time actor: the deployed graph evaluated in two parts. The MAE part (windows ->
    # reconstruction -> `cur`) reads only data (the windows) and frozen parameters, so it is
    # evaluated ONCE per update, batched over (time, env, agent) -- the release recomputes it
    # per step and epoch with requires_grad False, the same numbers. The trainable part
    # (self-attention over `cur`, fc0 / fc1, GRU, LayerNorm, action head) runs per chunk with
    # the GRU scanned over time. Equal to DeployedActor.logits_rec on the graph spec (checked
    # float64-equal against the stepwise graph evaluation).
    def _exec_inputs(self, obs_view, done, prev, h, a_scale):
        """x (.., E), the execution windows (.., T, E) / (.., T, 1) after the step's input, as
        the graph's history / pad nodes build them from the carry h before the step."""
        T, E, n = MT["T"], self.E, self.num_agents
        pa = jax.nn.one_hot(prev, self.n_actions, dtype=obs_view.dtype) * (1.0 - done[..., None].astype(obs_view.dtype))
        x = jnp.concatenate([obs_view, pa], -1)
        dd = done[..., None, None]
        buf_o = jnp.where(dd, 0.0, h[..., self.hist_off:self.hist_off + T * E].reshape(h.shape[:-1] + (T, E)))
        buf_a = jnp.where(dd, 0.0, h[..., self.ahist_off:self.ahist_off + T].reshape(h.shape[:-1] + (T, 1)))
        buf_m = jnp.where(dd, 0.0, h[..., self.mh_off:self.mh_off + T].reshape(h.shape[:-1] + (T, 1)))
        hist = jnp.concatenate([buf_o[..., 1:, :], x[..., None, :]], -2)
        pa_v = (pa @ a_scale)[..., 0]                      # the graph's frozen a_scale param
        ahist = jnp.concatenate([buf_a[..., 1:, :], pa_v[..., None, None]], -2)
        mh = jnp.concatenate([buf_m[..., 1:, :], jnp.ones_like(buf_m[..., :1, :])], -2)
        idE = jnp.concatenate([obs_view[..., :n],
                               jnp.zeros(x.shape[:-1] + (self.obs_dim - n,), x.dtype),
                               jnp.zeros(x.shape[:-1] + (self.n_actions,), x.dtype)], -1)
        histp = hist + (1.0 - mh) * idE[..., None, :]
        return x, histp, ahist

    def _mae_cur(self, P, obs_view, done, prev, h):
        """`cur` (R, B, A, n, E) at every step of a rollout (R, B, A, ...), no gradient."""
        T, n = MT["T"], self.num_agents
        P = jax.lax.stop_gradient(P)
        mae_p = {k: v for k, v in P.items() if is_mae(k)}

        def one_t(xs):
            ov, d, pv, hh = xs                                 # (B, A, ...)
            x, histp, ahist = self._exec_inputs(ov, d, pv, hh, P["a_scale"])
            idv = ov[..., :n]                                  # (B, A, n) one-hot id (prepended)
            B, A = ov.shape[:2]
            # agent j's view: its own window in slot j (tokens t*n + slot), only slot j kept
            tok_o = (histp[..., :, None, :] * idv[..., None, :, None]).reshape(B * A, T * n, self.E)
            tok_a = (ahist[..., :, None, :] * idv[..., None, :, None]).reshape(B * A, T * n, 1)
            keep = (idv @ P["slot_map"]).reshape(B * A, 2 * n * T)
            rec, _ = mae_forward(mae_p, {"kernel": jnp.zeros((MT["d"], 1)), "bias": jnp.zeros((1,))},
                                 tok_o, tok_a, keep, P["pos"])
            rec_last = rec[:, (T - 1) * n:T * n].reshape(B, A, n, self.E)
            return rec_last + (x[..., None, :] - rec_last) * idv[..., :, None]

        return jax.lax.map(one_t, (obs_view, done, prev, h))

    def _tail_logits(self, ap, h0, obs_view, mask, done, prev, cur):
        """The trainable part over a chunk (L, B, A, ...) from the GRU state h0 (B, A, H)."""
        P = ap["params"]
        pa = jax.nn.one_hot(prev, self.n_actions, dtype=obs_view.dtype) * (1.0 - done[..., None].astype(obs_view.dtype))
        x = jnp.concatenate([obs_view, pa], -1)
        dense = lambda p, v: v @ p["kernel"] + p["bias"]
        # only the agent's own output row of the single-head self-attention is read (id_row @
        # satt), and its own row of `cur` is its input x: the query is q(x)
        # and the key / value projections are linear: score_j = (q Wk^T) . cur_j + q . bk and
        # sum_j a_j (cur_j Wv + bv) = (sum_j a_j cur_j) Wv + bv -- no per-row projection of cur
        q = dense(P["satt"]["q"], x) / np.sqrt(self.E)          # (L, B, A, E)
        qk = q @ P["satt"]["k"]["kernel"].T
        s_ = jnp.einsum("...e,...je->...j", qk, cur) + (q @ P["satt"]["k"]["bias"])[..., None]
        a = jax.nn.softmax(s_, axis=-1)
        own = dense(P["satt"]["v"], jnp.einsum("...j,...je->...e", a, cur))
        cat = jnp.concatenate([jax.nn.relu(dense(P["fc0"], own)), jax.nn.relu(dense(P["fc1"], x))], -1)
        cell = nn.GRUCell(features=MT["H"])
        gp = {"params": P["gru"]["GRUCell_0"]}

        def step(hc, xs):
            ct, dt = xs
            hc = jnp.where(dt[..., None], jnp.zeros_like(hc), hc)
            hc, y = cell.apply(gp, hc, ct)
            return hc, y

        _, y = jax.lax.scan(step, h0, (cat, done))
        y = nn.LayerNorm(epsilon=MT["ln_eps"]).apply({"params": P["ln"]}, y)
        logits = dense(P["action_head"], y)
        return jnp.where(mask, logits, jnp.finfo(jnp.float32).min)

    def _zero_info(self):
        z = jnp.zeros((self.cfg["ppo_epochs"], self.cfg["num_minibatches"]))
        return {"total_loss": z, "value_loss": z, "actor_loss": z, "entropy": z}

    def _ppo(self, ts, traj, last_observation, last_done, last_carry, key):
        c = self.cfg
        obs_l = tree.map(lambda x: x[None], last_observation)
        _, final_val = self.critic.apply(ts.critic_params, last_carry.critic_h, (obs_l, last_done[None]))
        final_val = final_val[0]
        value, log_prob_old = traj.extras["value"], traj.extras["log_prob"]
        advantages, targets = calculate_gae(_GAEBatch(traj.done, value, traj.reward), final_val,
                                            last_done, c["gamma"], c["gae_lambda"])
        P0 = ts.actor_params["params"]
        trainable = {k: not (is_mae(k) or k in FROZEN) for k in P0}
        cur = self._mae_cur(P0, traj.obs.agents_view, traj.done, traj.act_carry.prev_action,
                            traj.act_carry.policy_h)
        batch_traj = (traj.done, traj.action, value, log_prob_old, traj.obs, traj.act_carry, cur)

        def actor_loss_fn(ap, bt, gae, key):
            done, action, _, old_lp, obs, hs, cur = bt
            # the MAE and the constants are frozen in the policy loss (requires_grad False in the
            # release): `cur` was computed once for the update without gradient
            ap = {"params": {k: (v if trainable[k] else jax.lax.stop_gradient(v))
                             for k, v in ap["params"].items()}}
            h0 = hs.policy_h[0][..., self.gru_off:self.gru_off + MT["H"]]
            lg = self._tail_logits(ap, h0, obs.agents_view, obs.action_mask, done, hs.prev_action, cur)
            pi = distribution(lg)
            log_prob = pi.log_prob(action)
            ratio = jnp.exp(log_prob - old_lp)
            gae = (gae - gae.mean()) / (gae.std() + 1e-8)
            l1 = ratio * gae
            l2 = jnp.clip(ratio, 1.0 - c["clip_eps"], 1.0 + c["clip_eps"]) * gae
            actor_loss = -jnp.minimum(l1, l2).mean()
            entropy = pi.entropy(seed=key).mean()
            return actor_loss - c["ent_coef"] * entropy, (actor_loss, entropy)

        def critic_loss_fn(cp, bt, targets):
            done, _, old_value, _, obs, hs, _ = bt
            _, v = self.critic.apply(cp, hs.critic_h[0], (obs, done))
            v_clipped = old_value + (v - old_value).clip(-c["clip_eps"], c["clip_eps"])
            value_loss = 0.5 * jnp.maximum(jnp.square(v - targets), jnp.square(v_clipped - targets)).mean()
            return c["vf_coef"] * value_loss, value_loss

        def mask_grads(g):
            P = {k: (v if trainable[k] else tree.map(jnp.zeros_like, v)) for k, v in g["params"].items()}
            return {"params": P}

        def update_minibatch(state, batch_info):
            ap, cp, ao, co, key = state
            bt, adv, tgt = batch_info
            key, ek = jax.random.split(key)
            (al, (alv, ent)), ag = jax.value_and_grad(actor_loss_fn, has_aux=True)(ap, bt, adv, ek)
            (vl, uvl), cg = jax.value_and_grad(critic_loss_fn, has_aux=True)(cp, bt, tgt)
            ag, cg = _pmean(mask_grads(ag)), _pmean(cg)
            al, ent, vl, uvl = _pmean((al, ent, vl, uvl))
            au, ao = self.actor_optim.update(ag, ao)
            cu, co = self.critic_optim.update(cg, co)
            ap = optax.apply_updates(ap, au)
            cp = optax.apply_updates(cp, cu)
            info = {"total_loss": al + vl, "value_loss": uvl, "actor_loss": al, "entropy": ent}
            return (ap, cp, ao, co, key), info

        def update_epoch(state, _):
            ap, cp, ao, co, key = state
            key, sk, ek = jax.random.split(key, 3)
            chunk = c["recurrent_chunk_size"]
            n_chunks = self.rollout_length // chunk
            batch = (batch_traj, advantages, targets)
            batch = tree.map(lambda x: x.reshape(chunk, self.num_envs * n_chunks, *x.shape[2:]), batch)
            perm = jax.random.permutation(sk, self.num_envs * n_chunks)
            batch = tree.map(lambda x: jnp.take(x, perm, axis=1), batch)
            batch = tree.map(lambda x: x.reshape(x.shape[0], c["num_minibatches"], -1, *x.shape[2:]), batch)
            mbs = tree.map(lambda x: jnp.swapaxes(x, 1, 0), batch)
            (ap, cp, ao, co, ek), info = jax.lax.scan(update_minibatch, (ap, cp, ao, co, ek), mbs)
            return (ap, cp, ao, co, key), info

        (ap, cp, ao, co, _), info = jax.lax.scan(
            update_epoch, (ts.actor_params, ts.critic_params, ts.actor_opt, ts.critic_opt, key),
            None, c["ppo_epochs"])
        return ts._replace(actor_params=ap, critic_params=cp, actor_opt=ao, critic_opt=co), info
