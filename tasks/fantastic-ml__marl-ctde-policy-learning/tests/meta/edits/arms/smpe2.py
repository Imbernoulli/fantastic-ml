"""CTDE training algorithm: SMPE^2 (state modelling + adversarial exploration).

SMPE^2 (Kontogiannis, Papathanasiou, Shen, Stamou, Zavlanos, Vouros, "Enhancing Cooperative
Multi-Agent Reinforcement Learning with State Modelling and Adversarial Exploration",
ICML 2025, arXiv 2505.05262). Port of the authors' EPyMARL code ddaedalus/smpe @ 6d3db8c
(learners/actor_critic_learner.py, model_learners/vae_controller.py,
controllers/basic_controller.py, modules/agents/rnn_agent.py, modules/critics/centralV.py,
modules/dynamics/variational_inference.py, components/simhash.py,
components/standarize_stream.py, run.py) with its configs config/algs/smpe_rware.yaml and
smpe_lbf.yaml (+ config/default.yaml).

* Backbone MAPPO (the paper's SMPE_PPO variant, App. E.4.9; BACKBONE = "mappo"): EPyMARL's
  ppo_learner with the SMPE^2 parts unchanged. A shared recurrent actor (fc -> GRUCell -> fc,
  one-hot agent id) and a feed-forward centralised critic V(s, id) per agent, 5-step returns
  from a soft-updated target critic (tau 0.01), rewards standardised by a running mean / std.
  Each batch is trained for 4 epochs; every epoch takes one critic step (advantage = return -
  V before that step), one step of the second critic and the filter (below), and one clipped-
  ratio policy step (clip 0.2) against the policy that started the update (Adam 5e-4, grad-
  norm clip 10, entropy 0.01). Table 4 of the paper (MAPPO) gives epochs 4 and clip 0.2,
  equal to EPyMARL's mappo.yaml; the rest is the SMPE^2 configuration (lr, entropy, hidden
  sizes, observation inputs).
  BACKBONE = "maa2c" is the paper's main-text backbone and the released code: one A2C step
  per batch with the same critic.
* State modelling: each agent i has its own variational encoder-decoder. The encoder
  (two ReLU layers, Gaussian head) maps the agent's normalised observation to z^i; the
  decoder reconstructs the other agents' (normalised) observations, weighted by the
  agent-modelling filter w^i = clip(sigmoid(MLP(o^i)), clip_min, 1) against a target-
  filter-weighted target, + KL to N(0, I) + an L2 term on the filter parameters (RMSprop,
  15 epochs x 15 sampled stored batches x 32 rows, every 8 updates, from the last 50
  batches). The actor's input is (o^i, z^i = encoder mean, id): the encoder is part of the
  DEPLOYED actor; decoder, filters and critics stay in training.
* The filter is also trained through a second critic on the filtered state
  s^i = o^i (+) w^i * o^-i (the "value-aware" filter loss).
* Adversarial count-based exploration: SimHash (16-bit keys, 6 tables) counts of each
  agent's sampled z^i; intrinsic reward z_rew_coeff / sqrt(count), per agent.

Deployed actor: the "graph" kind, one parameter set per agent (the shared policy copied,
the agent's own encoder): the running observation statistics enter as two constant
vectors (dense layers with zero kernels from a one-feature slice), then
(o - mu) * 1/(std + 1e-8) -> encoder mean -> concat with the agent's view -> fc -> GRU ->
action head; numerically the actor the reference executes.

Release bugs and how they are ported:
  (a) the second critic (k) is never optimised in the release -- its parameters stay at their
      random initialisation and its target is a frozen copy of the initial standard critic;
  (b) its optimiser is built over the STANDARD critic's parameters, so the standard critic
      takes two Adam steps (two optimiser states) per update;
  (c) the lr_w_critic assignment never reaches an optimiser (the filter's critic-loss step
      runs at the filter learning rate).
  (a)-(c) are fixed to the paper's form here (PAPER_CRITIC_W = True: k trained with its own
  soft target, the filter's critic-loss step at lr_w_critic, one standard-critic step);
  PAPER_CRITIC_W = False reproduces the release exactly.
  Kept as released, because they define the published runs:
  (d) in the RWARE config the filter step inside the encoder-decoder training is gated by
      t_env % period_filter_update == 0, which never holds at the update steps the schedule
      reaches, so there the filter learns only through the second critic;
  (e) the filter regulariser is lambda * ||theta_filter|| on the filter parameters (the
      paper writes -||w||^2 on the filter outputs).

Hyperparameters: smpe_rware.yaml for the two RWARE settings (= the paper's Table 3 RWARE
column); smpe_lbf.yaml (the configuration the README's commands use) for the SMAX and
Connector settings, which the paper does not cover.

Deviations forced by the harness / environments: rollouts of 10 environments x 500 steps
(the reference's 10 parallel episodes; aligned with RWARE's 500-step episodes, several
episodes per environment elsewhere); the centralised critic sees Mava's global state (=
the concatenated observations in RWARE, as in EPyMARL; the SMAX world state; Connector's
global grid), the decoder target and the filtered state are built from the agents'
observations (the paper's o^-i); every environment end cuts the bootstrap (the
reference adds V(final state) at the last step of each RWARE episode, whose final
observation the harness does not expose after the automatic reset); the observation
statistics and hash counts are updated from the rollout's transitions.
"""
import math
from typing import Any, Dict, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
import optax
from jax import tree

from mava.systems.ctde.actor_family import DeployedActor

# config/default.yaml + the parts of the algorithm configs both configs share
COMMON = dict(
    gamma=0.99, lr=0.0005, grad_norm_clip=10.0, entropy_coef=0.01, q_nstep=5,
    target_update_interval_or_tau=0.01, standardise_rewards=True, use_intrinsic=True,
    latent_dim=32, lr_agent_model=0.0005, agent_epochs=15, agent_vae_batch_size=15,
    agent_vae_update_period=2000, lambda_kl_loss_obs=0.1, clip_max=1.0, true_rew_coeff=1.0,
    obs_rew_coeff=0.0, use_2layer_filter=False, update_filter_critic=1,
)
# config/algs/smpe_rware.yaml
SMPE_RWARE = dict(game="rware", hidden_dim=64, target_update_filter=150000,
                  period_filter_update=20000, lr_filter=0.00005, lr_w_critic=0.0000005,
                  lambda_rec=1.0, l2_lambda=0.1, z_rew_coeff=0.001, clip_min=0.1)
# config/algs/smpe_lbf.yaml
SMPE_LBF = dict(game="lbf", hidden_dim=128, target_update_filter=50000,
                period_filter_update=2000, lr_filter=0.0005, lr_w_critic=0.00005,
                lambda_rec=0.1, l2_lambda=0.5, z_rew_coeff=0.1, clip_min=0.3)
HPARAMS: Dict[str, Dict[str, Any]] = {
    "smacv2_5_units": SMPE_LBF,
    "large-4ag-hard": SMPE_RWARE,
    "con-7x7x5a": SMPE_LBF,
    "smacv2_10_units": SMPE_LBF,
    "tiny-4ag-hard": SMPE_RWARE,
    "con-15x15x23a": SMPE_LBF,
    "smacv2_20_units": SMPE_LBF,
    "medium-4ag-hard": SMPE_RWARE,
    "small-4ag-hard": SMPE_RWARE,
    "con-10x10x10a": SMPE_LBF,
}
PAPER_CRITIC_W = True
BACKBONE = "mappo"
# EPyMARL ppo_learner / config/algs/mappo.yaml (= the paper's Table 4)
PPO = dict(epochs=4, eps_clip=0.2)

# vae_controller / run.py constants
ED_ROWS = 32              # rows per encoder-decoder step (np.random.randint(..., size=32))
DATASET_SIZE = 50         # stored batches for the encoder-decoder
COUNT_PER_UPDATE = 250    # run.py: count += 250 per training iteration
HASH_KEY_DIM = 16
HASH_BUCKETS = (9931, 9953, 9959, 9961, 9979, 9983)


def _hash_mods():
    mods_list = []
    for b in HASH_BUCKETS:
        mod, mods = 1, []
        for _ in range(HASH_KEY_DIM):
            mods.append(mod)
            mod = (mod * 2) % b
        mods_list.append(mods)
    return np.asarray(mods_list, dtype=np.int32).T          # (16, 6)


HASH_MODS = _hash_mods()


# ---------------------------------------------------------------------------------
# PyTorch-default initialisation and the reference modules as pure functions
# ---------------------------------------------------------------------------------
def torch_linear(key, fan_in, fan_out):
    """nn.Linear default init: weight and bias ~ U(-1/sqrt(fan_in), 1/sqrt(fan_in))."""
    kw, kb = jax.random.split(key)
    b = 1.0 / math.sqrt(fan_in)
    return {"kernel": jax.random.uniform(kw, (fan_in, fan_out), jnp.float32, -b, b),
            "bias": jax.random.uniform(kb, (fan_out,), jnp.float32, -b, b)}


def torch_gru(key, n_in, h):
    """nn.GRUCell parameters with its default init (all U(-1/sqrt(h), 1/sqrt(h))), kept in
    torch's parameterisation (separate input and hidden biases, each its own Adam
    coordinate); gru_to_flax maps them onto flax's GRUCell (one r/z bias = b_i + b_h)."""
    b = 1.0 / math.sqrt(h)
    names = [("w_ir", (n_in, h)), ("w_iz", (n_in, h)), ("w_in", (n_in, h)), ("w_hr", (h, h)),
             ("w_hz", (h, h)), ("w_hn", (h, h)), ("b_ir", (h,)), ("b_iz", (h,)), ("b_in", (h,)),
             ("b_hr", (h,)), ("b_hz", (h,)), ("b_hn", (h,))]
    ks = jax.random.split(key, len(names))
    return {n: jax.random.uniform(k, s, jnp.float32, -b, b) for k, (n, s) in zip(ks, names)}


def gru_to_flax(g):
    return {"ir": {"kernel": g["w_ir"], "bias": g["b_ir"] + g["b_hr"]},
            "iz": {"kernel": g["w_iz"], "bias": g["b_iz"] + g["b_hz"]},
            "in": {"kernel": g["w_in"], "bias": g["b_in"]},
            "hr": {"kernel": g["w_hr"]}, "hz": {"kernel": g["w_hz"]},
            "hn": {"kernel": g["w_hn"], "bias": g["b_hn"]}}


def dense(p, x):
    return x @ p["kernel"] + p["bias"]


def vae_init(key, obs_dim, latent, out_dim):
    """modules/dynamics VAE(obs_dim, latent, state_dim - obs_dim): encoder fc1/fc2/mu/logvar,
    decoder fc1/fc2/fc3."""
    k = jax.random.split(key, 7)
    return {"enc_fc1": torch_linear(k[0], obs_dim, latent), "enc_fc2": torch_linear(k[1], latent, latent),
            "enc_mu": torch_linear(k[2], latent, latent), "enc_logvar": torch_linear(k[3], latent, latent),
            "dec_fc1": torch_linear(k[4], latent, latent), "dec_fc2": torch_linear(k[5], latent, latent),
            "dec_fc3": torch_linear(k[6], latent, out_dim)}


def vae_encode(p, x, noise=None):
    """VariationalEncoder.forward: (z, mu, sigma); noise None = test_mode (z = mu)."""
    h = jax.nn.relu(dense(p["enc_fc1"], x))
    h = jax.nn.relu(dense(p["enc_fc2"], h))
    mu = dense(p["enc_mu"], h)
    sigma = jnp.exp(0.5 * dense(p["enc_logvar"], h))
    z = mu if noise is None else mu + sigma * noise
    return z, mu, sigma


def vae_decode(p, z):
    h = jax.nn.relu(dense(p["dec_fc1"], z))
    h = jax.nn.relu(dense(p["dec_fc2"], h))
    return dense(p["dec_fc3"], h)


def kl_distance(mu1, sigma1, mu2, sigma2):
    num = (mu1 - mu2) ** 2 + sigma1 ** 2
    den = 2 * sigma2 ** 2 + 1e-8
    return jnp.sum(num / den + jnp.log(sigma2) - jnp.log(sigma1) - 0.5)


def filter_init(key, obs_dim, out_dim):
    k1, k2 = jax.random.split(key)
    return {"fc1": torch_linear(k1, obs_dim, out_dim), "fc2": torch_linear(k2, out_dim, out_dim)}


def filter_apply(p, x, c):
    """modules/dynamics Filter.forward (use_gumbel False)."""
    if c["use_2layer_filter"]:
        w = jax.nn.sigmoid(dense(p["fc2"], jax.nn.relu(dense(p["fc1"], x))))
    else:
        w = jax.nn.sigmoid(dense(p["fc1"], x))
    return jnp.clip(w, c["clip_min"], c["clip_max"])


def critic_init(key, n_in, hidden):
    k = jax.random.split(key, 3)
    return {"fc1": torch_linear(k[0], n_in, hidden), "fc2": torch_linear(k[1], hidden, hidden),
            "fc3": torch_linear(k[2], hidden, 1)}


def critic_apply(p, x):
    """modules/critics/centralV.py CentralVCritic.forward -> (..., 1)."""
    h = jax.nn.relu(dense(p["fc1"], x))
    h = jax.nn.relu(dense(p["fc2"], h))
    return dense(p["fc3"], h)


def ed_loss(p_vae, p_filt, p_filt_target, obs_n, states_cut, noise, c):
    """vae_controller.train_agent_vaes, one agent, one step (use_actions/use_aux False)."""
    w = filter_apply(p_filt, obs_n, c)
    w_t = jax.lax.stop_gradient(filter_apply(p_filt_target, obs_n, c))
    z, mu, sigma = vae_encode(p_vae, obs_n, noise)
    pred = vae_decode(p_vae, z)
    rec = c["lambda_rec"] * jnp.sum((w * pred - w_t * states_cut) ** 2)
    reg = c["l2_lambda"] * sum(jnp.sqrt(jnp.sum(jnp.square(x))) for x in tree.leaves(p_filt))
    kl = c["lambda_kl_loss_obs"] * kl_distance(mu, sigma, jnp.zeros_like(mu), jnp.ones_like(sigma))
    return rec + kl + reg, (rec, kl, reg)


def nstep_returns(rewards, next_values, next_done, gamma, nsteps):
    """actor_critic_learner.nstep_returns over a rollout: rewards / next_values / next_done
    (T, ...); next_values[t] is the bootstrap value after step t (0 where the episode ended).
    Each return stops at the episode end, after nsteps rewards, or at the rollout end."""
    T = rewards.shape[0]
    pad = lambda x: jnp.concatenate([x, jnp.zeros((nsteps,) + x.shape[1:], x.dtype)], 0)
    r, nv = pad(rewards), pad(next_values)
    cont = pad(1.0 - next_done.astype(jnp.float32))
    inside = pad(jnp.ones_like(rewards))
    last = pad(jnp.zeros_like(rewards).at[T - 1].set(1.0))
    out = jnp.zeros_like(rewards)
    alive = jnp.ones_like(rewards)
    for k in range(nsteps):
        sl = lambda x: x[k:k + T]
        a = alive * sl(inside)
        out = out + (gamma ** k) * a * sl(r)
        stop = jnp.maximum(jnp.maximum(1.0 - sl(cont), sl(last)), float(k == nsteps - 1))
        out = out + (gamma ** (k + 1)) * a * stop * sl(nv)
        alive = a * (1.0 - stop)
    return out


def ppo_loss(probs, old_log_pi_taken, actions, adv, ent_coef, eps_clip):
    """ppo_learner.train policy loss (mask all ones): clipped surrogate + entropy."""
    pi_taken = jnp.take_along_axis(probs, actions[..., None], axis=-1)[..., 0]
    log_pi_taken = jnp.log(pi_taken + 1e-10)
    ratios = jnp.exp(log_pi_taken - old_log_pi_taken)
    surr1 = ratios * adv
    surr2 = jnp.clip(ratios, 1.0 - eps_clip, 1.0 + eps_clip) * adv
    entropy = -jnp.sum(probs * jnp.log(probs + 1e-10), axis=-1)
    loss = -jnp.mean(jnp.minimum(surr1, surr2) + ent_coef * entropy)
    return loss, jnp.mean(entropy)


def pg_loss(probs, actions, adv, ent_coef):
    """actor_critic_learner.train policy loss (mask all ones): probs (..., n_actions)."""
    pi_taken = jnp.take_along_axis(probs, actions[..., None], axis=-1)[..., 0]
    log_pi_taken = jnp.log(pi_taken + 1e-10)
    entropy = -jnp.sum(probs * jnp.log(probs + 1e-10), axis=-1)
    loss = -jnp.mean(adv * log_pi_taken + ent_coef * entropy)
    return loss, jnp.mean(entropy)


# ---------------------------------------------------------------------------------
# running statistics (components/standarize_stream.RunningMeanStd), batch-axis aware
# ---------------------------------------------------------------------------------
def rms_init(dim):
    return {"mean": jnp.zeros((dim,), jnp.float32), "var": jnp.ones((dim,), jnp.float32),
            "count": jnp.asarray(1e-4, jnp.float32)}


def rms_update(s, rows):
    """rows (N, dim); torch.var is unbiased. Learner copies on the batch/device axes see
    their union (identical statistics in every copy)."""
    n_loc = rows.shape[0]
    m_loc = jnp.mean(rows, axis=0)
    m = jax.lax.pmean(jax.lax.pmean(m_loc, "batch"), "device")
    m2 = jnp.sum(jnp.square(rows - m), axis=0)
    m2 = jax.lax.psum(jax.lax.psum(m2, "batch"), "device")
    n = jax.lax.psum(jax.lax.psum(jnp.asarray(n_loc, jnp.float32), "batch"), "device")
    batch_var = m2 / (n - 1.0)
    delta = m - s["mean"]
    tot = s["count"] + n
    new_mean = s["mean"] + delta * n / tot
    m_a = s["var"] * s["count"]
    m_b = batch_var * n
    m_2 = m_a + m_b + jnp.square(delta) * s["count"] * n / tot
    return {"mean": new_mean, "var": m_2 / tot, "count": tot}


def _psum(x):
    return jax.lax.psum(jax.lax.psum(x, "batch"), "device")


def _pmean(x):
    return jax.lax.pmean(jax.lax.pmean(x, "batch"), "device")


def hash_keys(z, proj):
    """components/simhash.HashCount.compute_keys: z (N, L), proj (L, 16) -> (N, 6) int32."""
    binaries = jnp.sign(z @ proj).astype(jnp.int32)
    return jnp.mod(binaries @ jnp.asarray(HASH_MODS), jnp.asarray(HASH_BUCKETS, jnp.int32))


def hash_count(table, keys, reduce_fn):
    """HashCount.inc_hash then predict: table (6, max bucket) counts, keys (N, 6) ->
    (table, 1 / max(1, sqrt(min_t count))). reduce_fn sums the increments over learner copies."""
    tbl = jnp.arange(len(HASH_BUCKETS))[None, :]
    table = table + reduce_fn(jnp.zeros_like(table).at[tbl, keys].add(1.0))
    cnt = jnp.min(table[tbl, keys], axis=-1)
    return table, 1.0 / jnp.maximum(1.0, jnp.sqrt(cnt))


class TrainState(NamedTuple):
    policy: Any            # shared actor: f1, gru (torch parameterisation), action_head
    vae: Any               # per-agent encoder-decoders (leading agent axis)
    filt: Any              # per-agent AM filters
    filt_target: Any
    critic: Any
    critic_target: Any
    critic_w: Any
    critic_w_target: Any
    obs_rms: Any           # over one agent's raw observation
    state_rms: Any         # over the concatenated raw observations (decoder targets)
    rew_rms: Any
    hash_proj: Any         # (A, L, 16)
    hash_tables: Any       # (A, 6, max bucket)
    dataset: Any           # (DATASET_SIZE, T*B, A, F) raw observations
    n_stored: Any
    step: Any
    opt_actor: Any
    opt_critic: Any
    opt_critic2: Any
    opt_critic_w: Any
    opt_vae: Any
    opt_filt: Any


class Algorithm:
    ADD_AGENT_ID = True
    ROLLOUT = {"num_envs": 10, "rollout_length": 500, "update_batch_size": 1}

    def __init__(self, info):
        self.info = info
        self.c = {**COMMON, **HPARAMS[info.setting]}
        c = self.c
        ex = info.observation_example
        self.A = info.num_agents
        self.n_actions = info.action_dim
        self.view_dim = ex.agents_view.shape[-1]
        self.F = self.view_dim - self.A          # raw observation (AgentIDWrapper prepends the id)
        self.state_dim = ex.global_state.shape[-1]
        self.L, self.H = c["latent_dim"], c["hidden_dim"]
        self.num_envs, self.T = info.num_envs, info.rollout_length
        A, F, L, H = self.A, self.F, self.L, self.H
        self.spec = dict(kind="graph", shared=False, add_agent_id=True, out="h", nodes=[
            dict(name="one", op="slice", start=0, stop=1, **{"in": "obs"}),
            dict(name="negmu", op="dense", units=F, init="lecun", **{"in": "one"}),
            dict(name="invstd", op="dense", units=F, init="lecun", **{"in": "one"}),
            dict(name="raw", op="slice", start=A, stop=A + F, **{"in": "obs"}),
            dict(name="xc", op="add", **{"in": ["raw", "negmu"]}),
            dict(name="xn", op="mul", **{"in": ["xc", "invstd"]}),
            dict(name="e1", op="dense", units=L, **{"in": "xn"}),
            dict(name="e1a", op="act", fn="relu", **{"in": "e1"}),
            dict(name="e2", op="dense", units=L, **{"in": "e1a"}),
            dict(name="e2a", op="act", fn="relu", **{"in": "e2"}),
            dict(name="z", op="dense", units=L, **{"in": "e2a"}),
            dict(name="pin", op="concat", **{"in": ["obs", "z"]}),
            dict(name="f1", op="dense", units=H, **{"in": "pin"}),
            dict(name="f1a", op="act", fn="relu", **{"in": "f1"}),
            dict(name="h", op="gru", units=H, **{"in": "f1a"}),
        ])
        self.actor = DeployedActor(self.spec, self.n_actions, A)
        clip = optax.clip_by_global_norm(c["grad_norm_clip"])
        self.opt_actor = optax.chain(clip, optax.adam(c["lr"]))
        self.opt_critic = optax.chain(clip, optax.adam(c["lr"]))
        self.opt_critic2 = optax.adam(c["lr"])           # critic_optimiser_w (over the critic's params)
        self.opt_critic_w = optax.chain(clip, optax.adam(c["lr"]))   # PAPER_CRITIC_W only
        self.opt_vae = optax.rmsprop(c["lr_agent_model"], decay=0.99, eps=1e-8, eps_in_sqrt=False)
        self.opt_filt = optax.rmsprop(c["lr_filter"], decay=0.99, eps=1e-8, eps_in_sqrt=False)
        self.opt_filt_wc = optax.rmsprop(c["lr_w_critic"], decay=0.99, eps=1e-8, eps_in_sqrt=False)

    # ------------------------------------------------------------------------------
    def init(self, key):
        A, F, L, H, c = self.A, self.F, self.L, self.H, self.c
        k = jax.random.split(key, 8)
        kp = jax.random.split(k[0], 3)
        policy = {"f1": torch_linear(kp[0], self.view_dim + L, H), "gru": torch_gru(kp[1], H, H),
                  "action_head": torch_linear(kp[2], H, self.n_actions)}
        vae = jax.vmap(lambda kk: vae_init(kk, F, L, (A - 1) * F))(jax.random.split(k[1], A))
        filt = jax.vmap(lambda kk: filter_init(kk, F, (A - 1) * F))(jax.random.split(k[2], A))
        filt_target = filt                                   # build_filters_targets: load_state_dict
        critic = critic_init(k[4], self.state_dim + A, H)
        critic_w = critic_init(k[5], A * F + A, H)
        hash_proj = jax.random.normal(k[6], (A, L, HASH_KEY_DIM), jnp.float32)
        rows = self.T * self.num_envs
        ts = TrainState(
            policy=policy, vae=vae, filt=filt, filt_target=filt_target,
            critic=critic, critic_target=critic,
            critic_w=critic_w,
            # code: target_critic_w = deepcopy(self.critic) (frozen); the paper form starts it at
            # k. When the global state is not the concatenated observations (SMAX) the copy
            # cannot read the filtered state: a frozen critic of its own initialisation.
            critic_w_target=critic_w if PAPER_CRITIC_W else (
                critic if self.state_dim == A * F else critic_init(k[7], A * F + A, H)),
            obs_rms=rms_init(F), state_rms=rms_init(A * F),
            rew_rms=rms_init(A if c["use_intrinsic"] else 1),
            hash_proj=hash_proj,
            hash_tables=jnp.zeros((A, len(HASH_BUCKETS), max(HASH_BUCKETS)), jnp.float32),
            dataset=jnp.zeros((DATASET_SIZE, rows, A, F), jnp.float32),
            n_stored=jnp.zeros((), jnp.int32), step=jnp.zeros((), jnp.int32),
            opt_actor=self.opt_actor.init(policy), opt_critic=self.opt_critic.init(critic),
            opt_critic2=self.opt_critic2.init(critic), opt_critic_w=self.opt_critic_w.init(critic_w),
            opt_vae=jax.vmap(self.opt_vae.init)(vae), opt_filt=jax.vmap(self.opt_filt.init)(filt))
        return ts, jnp.zeros((self.num_envs, A, H), jnp.float32)

    def actor_params(self, ts):
        """Per-agent parameters of the deployed graph actor (shared policy copied)."""
        A, F = self.A, self.F
        tile = lambda x: jnp.broadcast_to(x, (A,) + x.shape)
        inv_std = 1.0 / (jnp.sqrt(ts.obs_rms["var"]) + 1e-8)
        zero_k = jnp.zeros((A, 1, F), jnp.float32)
        p = {"negmu": {"kernel": zero_k, "bias": tile(-ts.obs_rms["mean"])},
             "invstd": {"kernel": zero_k, "bias": tile(inv_std)},
             "e1": ts.vae["enc_fc1"], "e2": ts.vae["enc_fc2"], "z": ts.vae["enc_mu"]}
        pol = {"f1": ts.policy["f1"], "h": {"GRUCell_0": gru_to_flax(ts.policy["gru"])},
               "action_head": ts.policy["action_head"]}
        p.update(tree.map(tile, pol))
        return {"params": p}

    def act(self, ts, carry, observation, prev_done, key):
        av, am = observation.agents_view[None], observation.action_mask[None]
        h, logits = self.actor.logits_rec(self.actor_params(ts), carry, av, am, prev_done[None])
        action = jax.random.categorical(key, logits[0], axis=-1)
        return action, h, {}

    def export_actor(self, ts):
        return dict(self.spec), self.actor_params(ts)

    # ------------------------------------------------------------------------------
    def _norm_obs(self, ts, raw):
        return (raw - ts.obs_rms["mean"]) / (jnp.sqrt(ts.obs_rms["var"]) + 1e-8)

    def _cut_state(self, states_n, agent):
        """states with the agent's own block removed: (..., A*F) -> (..., (A-1)*F)."""
        F = self.F
        idx = jnp.arange((self.A - 1) * F)
        idx = idx + F * (idx >= agent * F)
        return jnp.take(states_n, idx, axis=-1)

    def _ed_step(self, p_vae, p_f, p_ft, o_vae, o_f, obs_n, st_cut, noise, filter_step):
        """One encoder-decoder step of one agent (train_agent_vaes inner loop body): RMSprop
        on the agent model; the filter's RMSprop step only when filter_step."""
        (loss, _), (g_v, g_f) = jax.value_and_grad(ed_loss, argnums=(0, 1), has_aux=True)(
            p_vae, p_f, p_ft, obs_n, st_cut, noise, self.c)
        u_v, o_vae = self.opt_vae.update(g_v, o_vae)
        p_vae = optax.apply_updates(p_vae, u_v)
        u_f, o_f2 = self.opt_filt.update(g_f, o_f)
        p_f2 = optax.apply_updates(p_f, u_f)
        sel = lambda new, old: tree.map(lambda a, b: jnp.where(filter_step, a, b), new, old)
        return p_vae, sel(p_f2, p_f), o_vae, sel(o_f2, o_f), loss

    def _train_eds(self, ts, key, filter_step):
        """vae_controller.train_agent_vaes: per agent, agent_epochs x agent_vae_batch_size
        steps on ED_ROWS rows of a stored batch."""
        c, A = self.c, self.A
        n_steps = c["agent_epochs"] * c["agent_vae_batch_size"]
        n_valid = jnp.minimum(ts.n_stored, DATASET_SIZE)
        rows = ts.dataset.shape[1]
        s_mean, s_std = ts.state_rms["mean"], jnp.sqrt(ts.state_rms["var"]) + 1e-8

        def one_agent(agent, p_vae, p_f, p_ft, o_vae, o_f, akey):
            def step(carry, k):
                p_vae, p_f, o_vae, o_f = carry
                kd, kr, kn = jax.random.split(k, 3)
                d = jax.random.randint(kd, (), 0, n_valid)
                r = jax.random.randint(kr, (ED_ROWS,), 0, rows)
                raw = ts.dataset[d, r]                                    # (32, A, F)
                obs_n = self._norm_obs(ts, raw[:, agent])
                st = (raw.reshape(ED_ROWS, A * self.F) - s_mean) / s_std
                st_cut = self._cut_state(st, agent)
                noise = jax.random.normal(kn, (ED_ROWS, self.L))
                p_vae, p_f, o_vae, o_f, loss = self._ed_step(p_vae, p_f, p_ft, o_vae, o_f, obs_n,
                                                             st_cut, noise, filter_step)
                return (p_vae, p_f, o_vae, o_f), loss

            (p_vae, p_f, o_vae, o_f), losses = jax.lax.scan(
                step, (p_vae, p_f, o_vae, o_f), jax.random.split(akey, n_steps))
            return p_vae, p_f, o_vae, o_f, losses[-1]

        p_vae, p_f, o_vae, o_f, last = jax.vmap(one_agent)(
            jnp.arange(A), ts.vae, ts.filt, ts.filt_target, ts.opt_vae, ts.opt_filt,
            jax.random.split(key, A))
        return ts._replace(vae=p_vae, filt=p_f, opt_vae=o_vae, opt_filt=o_f), jnp.mean(last)

    def _filtered_states(self, ts, raw):
        """critic_w inputs: per agent i, (w^i(o^i) with ones at i's block) * concat(o), + id."""
        A, F = self.A, self.F
        lead = raw.shape[:-2]
        obs_n = self._norm_obs(ts, raw)                                  # (..., A, F)
        w = jax.vmap(lambda p, o: filter_apply(p, o, self.c), in_axes=(0, -2), out_axes=-2)(
            ts.filt, obs_n)                                              # (..., A, (A-1)F)
        ones = jnp.ones(lead + (A, F), jnp.float32)
        rows = []
        for i in range(A):
            wi = jnp.concatenate([w[..., i, :i * F], ones[..., i, :], w[..., i, i * F:]], -1)
            rows.append(wi)
        w_full = jnp.stack(rows, axis=-2)                                # (..., A, A*F)
        st = raw.reshape(lead + (A * F,))
        x = w_full * st[..., None, :]
        eye = jnp.broadcast_to(jnp.eye(A), lead + (A, A))
        return jnp.concatenate([x, eye], axis=-1)

    def update(self, ts, traj, last_obs, last_done, last_carry, key):
        c, A, F = self.c, self.A, self.F
        T, B = self.T, self.num_envs
        k_ed, k_int = jax.random.split(key)
        # the update counter is identical in every vmapped learner copy; read through a collective
        # over "batch" so the lax.cond below stays a real branch (a batched predicate makes it a
        # select that runs the encoder-decoder training on every update)
        k = jax.lax.pmax(ts.step, "batch") + 1
        count = COUNT_PER_UPDATE * k
        t_env_before = (k - 1) * T * B * self.info.update_batch_size

        # ---- run.py: addBatch + update_stats -------------------------------------------
        raw = traj.obs.agents_view[..., A:]                              # (T, B, A, F)
        slot = jnp.mod(ts.n_stored, DATASET_SIZE)
        ts = ts._replace(dataset=jax.lax.dynamic_update_index_in_dim(
            ts.dataset, raw.reshape(T * B, A, F), slot, 0), n_stored=ts.n_stored + 1)
        ts = ts._replace(obs_rms=rms_update(ts.obs_rms, raw.reshape(-1, F)),
                         state_rms=rms_update(ts.state_rms, raw.reshape(-1, A * F)))

        # ---- target filters, encoder-decoder training ------------------------------------
        ts = ts._replace(filt_target=tree.map(
            lambda a, b: jnp.where(count % c["target_update_filter"] == 0, a, b), ts.filt, ts.filt_target))
        if c["game"] == "rware":
            filter_step = t_env_before % c["period_filter_update"] == 0
        else:
            filter_step = count % c["period_filter_update"] == 0
        ts, ed_loss_v = jax.lax.cond(
            count % c["agent_vae_update_period"] == 0,
            lambda s: self._train_eds(s, k_ed, filter_step),
            lambda s: (s, jnp.zeros((), jnp.float32)), ts)

        # ---- intrinsic rewards (vae_controller.add_intrinsic_rewards) -----------------------
        reward = traj.reward[..., 0]                                     # (T, B) team reward
        if c["use_intrinsic"]:
            obs_n = self._norm_obs(ts, raw)
            noise = jax.random.normal(k_int, (T, B, A, self.L))
            z = jax.vmap(lambda p, o, n: vae_encode(p, o, n)[0], in_axes=(0, 2, 2), out_axes=2)(
                ts.vae, obs_n, noise)                                    # (T, B, A, L)
            keys = jax.vmap(hash_keys, in_axes=(1, 0), out_axes=1)(
                z.reshape(T * B, A, self.L), ts.hash_proj)               # (T*B, A, 6)
            tables, z_rew = jax.vmap(lambda t, kk: hash_count(t, kk, _psum), in_axes=(0, 1),
                                     out_axes=(0, 1))(ts.hash_tables, keys)
            ts = ts._replace(hash_tables=tables)
            rewards = c["true_rew_coeff"] * reward[..., None] + c["z_rew_coeff"] * z_rew.reshape(T, B, A)
        else:
            rewards = reward[..., None]

        # ---- learner.train ---------------------------------------------------------------
        return self._learner_train(ts, traj, last_obs, rewards, ed_loss_v)

    def _learner_train(self, ts, traj, last_obs, rewards, ed_loss_v=0.0):
        """actor_critic_learner.train (BACKBONE "maa2c") or ppo_learner.train (BACKBONE
        "mappo") on one rollout; rewards (T, B, A) per agent (with the intrinsic rewards) or
        (T, B, 1)."""
        c, A = self.c, self.A
        T, B = traj.reward.shape[:2]
        k = ts.step + 1
        raw = traj.obs.agents_view[..., A:]
        if c["standardise_rewards"]:
            rew_rms = rms_update(ts.rew_rms, rewards.reshape(-1, rewards.shape[-1]))
            rewards = (rewards - rew_rms["mean"]) / jnp.sqrt(rew_rms["var"])
            ts = ts._replace(rew_rms=rew_rms)
        rewards = jnp.broadcast_to(rewards, (T, B, A))
        next_done = traj.next_done                                       # (T, B, A)

        gs = jnp.concatenate([traj.obs.global_state[:, :, 0], last_obs.global_state[None, :, 0]], 0)
        eye = jnp.broadcast_to(jnp.eye(A), (T + 1, B, A, A))
        crit_in = jnp.concatenate([jnp.broadcast_to(gs[:, :, None], (T + 1, B, A, gs.shape[-1])), eye], -1)
        raw_all = jnp.concatenate([raw, last_obs.agents_view[None, ..., A:]], 0)   # (T+1, B, A, F)

        def returns_from(values):
            nv = values[1:] * (1.0 - next_done.astype(jnp.float32))
            return nstep_returns(rewards, nv, next_done, c["gamma"], c["q_nstep"])

        # the target critics change only after the update: the targets are the same in every epoch
        target_returns = returns_from(critic_apply(ts.critic_target, crit_in)[..., 0])

        def policy_probs(policy):
            # only the policy is differentiated (agent_optimiser covers mac.agent only)
            p = self.actor_params(ts._replace(policy=policy))
            _, logits = self.actor.logits_rec(p, traj.act_carry[0], traj.obs.agents_view,
                                              traj.obs.action_mask, traj.done)
            return jax.nn.softmax(logits, axis=-1)

        def critic_step(st):
            """train_critic_sequential: one step of the standard critic, of the second critic
            and of the filters through it; returns the advantages (TD before the step)."""
            def critic_loss(p):
                v = critic_apply(p, crit_in[:-1])[..., 0]
                td = target_returns - v
                return jnp.mean(td ** 2), td

            (c_loss, td), g_c = jax.value_and_grad(critic_loss, has_aux=True)(st["critic"])
            advantages = jax.lax.stop_gradient(td)
            g_c, c_loss = _pmean((g_c, c_loss))

            def critic_w_loss(p_w, p_filt):
                x = self._filtered_states(ts._replace(filt=p_filt), raw_all)
                tgt = returns_from(jax.lax.stop_gradient(critic_apply(ts.critic_w_target, x)[..., 0]))
                v_w = critic_apply(p_w, x[:-1])[..., 0]
                return jnp.mean((tgt - v_w) ** 2)

            cw_loss, (g_w, g_f) = jax.value_and_grad(critic_w_loss, argnums=(0, 1))(st["critic_w"], st["filt"])
            g_w, g_f, cw_loss = _pmean((g_w, g_f, cw_loss))

            st = dict(st)
            u, st["opt_critic"] = self.opt_critic.update(g_c, st["opt_critic"])
            st["critic"] = optax.apply_updates(st["critic"], u)
            if PAPER_CRITIC_W:
                u, st["opt_critic_w"] = self.opt_critic_w.update(g_w, st["opt_critic_w"])
                st["critic_w"] = optax.apply_updates(st["critic_w"], u)
                filt_opt = self.opt_filt_wc
            else:
                # critic_optimiser_w = Adam(self.critic_params): a second step of the critic with
                # its (already clipped) gradients; critic_w itself is never stepped
                g_clip, _ = optax.clip_by_global_norm(c["grad_norm_clip"]).update(g_c, optax.EmptyState())
                u, st["opt_critic2"] = self.opt_critic2.update(g_clip, st["opt_critic2"])
                st["critic"] = optax.apply_updates(st["critic"], u)
                filt_opt = self.opt_filt
            u_f, st["opt_filt"] = jax.vmap(filt_opt.update)(g_f, st["opt_filt"])
            st["filt"] = optax.apply_updates(st["filt"], u_f)
            return st, advantages, c_loss, cw_loss

        def actor_step(st, loss_fn):
            (a_loss, ent), g_a = jax.value_and_grad(lambda pol: loss_fn(policy_probs(pol)),
                                                    has_aux=True)(st["policy"])
            g_a, a_loss, ent = _pmean((g_a, a_loss, ent))
            st = dict(st)
            u, st["opt_actor"] = self.opt_actor.update(g_a, st["opt_actor"])
            st["policy"] = optax.apply_updates(st["policy"], u)
            return st, a_loss, ent

        st = dict(policy=ts.policy, opt_actor=ts.opt_actor, critic=ts.critic, opt_critic=ts.opt_critic,
                  opt_critic2=ts.opt_critic2, critic_w=ts.critic_w, opt_critic_w=ts.opt_critic_w,
                  filt=ts.filt, opt_filt=ts.opt_filt)
        if BACKBONE == "maa2c":
            st, advantages, c_loss, cw_loss = critic_step(st)
            st, a_loss, ent = actor_step(
                st, lambda probs: pg_loss(probs, traj.action, advantages, c["entropy_coef"]))
        else:
            # old_mac: the policy that starts this update (the encoder and observation statistics
            # are shared state of the controller, not part of the copied agent network)
            old_probs = jax.lax.stop_gradient(policy_probs(ts.policy))
            old_pi_taken = jnp.take_along_axis(old_probs, traj.action[..., None], axis=-1)[..., 0]
            old_log_pi_taken = jnp.log(old_pi_taken + 1e-10)

            def epoch(st, _):
                st, advantages, c_loss, cw_loss = critic_step(st)
                st, a_loss, ent = actor_step(
                    st, lambda probs: ppo_loss(probs, old_log_pi_taken, traj.action, advantages,
                                               c["entropy_coef"], PPO["eps_clip"]))
                return st, (c_loss, cw_loss, a_loss, ent)

            st, (c_l, cw_l, a_l, e_l) = jax.lax.scan(epoch, st, None, PPO["epochs"])
            c_loss, cw_loss, a_loss, ent = c_l[-1], cw_l[-1], a_l[-1], e_l[-1]

        tau = c["target_update_interval_or_tau"]
        soft = lambda t, s: tree.map(lambda a, b: a * (1.0 - tau) + b * tau, t, s)
        critic_target = soft(ts.critic_target, st["critic"])
        critic_w_target = soft(ts.critic_w_target, st["critic_w"]) if PAPER_CRITIC_W else ts.critic_w_target

        ts = ts._replace(critic_target=critic_target, critic_w_target=critic_w_target, step=k, **st)
        info = {"actor_loss": a_loss, "entropy": ent, "value_loss": c_loss, "critic_w_loss": cw_loss,
                "ed_loss": ed_loss_v}
        return ts, info
