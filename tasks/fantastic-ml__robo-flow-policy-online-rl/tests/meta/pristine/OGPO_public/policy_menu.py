"""The deployed-policy menu: what a method may hand to the evaluator, and how it is rebuilt.

A delivered policy is a JSON document
    {"sampler": "euler" (default) | "midpoint" | "heun" | "direct" | "gaussian_mlp",
     "K": int (1..10),                   # integration steps (midpoint / heun: 2 network calls per step)
     "clip_intermediate": optional bool  # clip every intermediate state to [-1, 1]; default: the setting's
     "x0_scale": optional float in [0, 1.5]   # x0 = x0_scale * N(0, I); 0 = zero-sampling (default 1)
     "sde_sigma": optional float or D floats in [0, 2]   # euler only: Euler-Maruyama noise (see below)
     "flow":     {name: array}          # the base architecture's parameters (same tree, same shapes)
     "noise_head":    null | {"hidden": [..], "act": str, "layer_norm": bool, "bound": float,
                              "params": {name: array}}      # x0 = bound * tanh(MLP(obs))
     "residual_head": null | {"hidden": [..], "act": str, "layer_norm": bool, "bound": float,
                              "params": {name: array}}}     # a += bound * tanh(MLP([obs, a]))
with arrays encoded as {"shape": [...], "b64": base64(float32 little-endian)}.

The trusted evaluator rebuilds the deterministic policy:
    x0 = noise_head(obs)            if a noise head is given (latent-noise steering, DSRL)
         else x0_scale * N(0, I) drawn from the evaluator's own key
    a  = Int_K(flow, obs, x0)       (K <= 10 steps of the chosen integrator, intermediate clipping as
                                     chosen, final clip; flow_nets.menu_sample); with sde_sigma the Euler
                                     steps are Euler-Maruyama, x += v dt + sde_sigma sqrt(dt) xi, xi ~ N(0, I)
                                     drawn from the evaluator's key (one draw per step per chunk)
    a  = clip(a + residual_head(obs, a), -1, 1)   if a residual head is given (EXPO / residual RL)
and executes the action chunk open-loop. With "sampler": "direct" (a one-step policy, e.g. FQL's)
the flow entry holds a one-step network instead and a = clip(net(obs, x0)): for the OGPO
architecture it is the same MLP without the time input (``direct_velocity_module``), for the
ReinFlow architecture the base network evaluated at t = 0. With "sampler": "gaussian_mlp" (a Gaussian policy
deployed at its mean, DPPO's "Gaussian" baseline) the flow entry holds a DPPO Gaussian_MLP mean network
(flow_nets.GaussianMLPMean: residual MLP with equal widths, tanh output) and the document carries
    "gaussian": {"mlp_dims": [w, w, w, ...] (odd count, w <= 2048), "act": str,
                 "obs_min", "obs_max": arrays (obs_dim,), "act_min", "act_max": arrays (act_dim,)}
and a = clip(unnormalise(MLP(normalise(obs))), -1, 1) (flow_nets.gaussian_mean_action); the normalisation arrays
count as parameters. A residual head may be added; x0 options, SDE noise and a noise head do not apply. Nothing else a method trains (critics, exploration
noise, value nets, ensembles, best-of-N selection) reaches the evaluation. Every random draw of the
evaluation comes from the evaluator's fixed key, one sample per action chunk, so every policy is scored
on the same initial states and the same noise.

Heads are OGPO-style MLPs (Dense -> [LayerNorm] -> act per hidden layer, then a Dense
"mean_net"); their parameter trees are {"actor_net": {"Dense_i": .., "LayerNorm_i": ..},
"mean_net": {..}}, so an OGPO ``Actor`` / ``EditPolicy`` mean path converts by renaming.
"""
import base64

import flax.linen as nn
import jax
import jax.numpy as jnp
import numpy as np

from flow_nets import ACTS, GaussianMLPMean, ReinFlowMLP, gaussian_mean_action, menu_sample, unflatten_params

MAX_K = 10
MAX_HEAD_WIDTH, MAX_HEAD_LAYERS = 1024, 8   # the deployed-parameter cap is the binding limit
MAX_NOISE_BOUND, MAX_RESIDUAL_BOUND = 5.0, 2.0
MAX_X0_SCALE, MAX_SDE_SIGMA = 1.5, 2.0
SAMPLERS = ("euler", "midpoint", "heun", "direct", "gaussian_mlp")
MAX_GAUSS_WIDTH, MAX_GAUSS_LAYERS = 2048, 9
HEAD_ACTS = dict(ACTS, gelu=jax.nn.gelu)


def enc_array(a):
    a = np.ascontiguousarray(np.asarray(a, dtype="<f4"))
    return {"shape": list(a.shape), "b64": base64.b64encode(a.tobytes()).decode()}


def dec_array(d):
    shape = [int(s) for s in d["shape"]]
    raw = base64.b64decode(d["b64"], validate=True)
    a = np.frombuffer(raw, dtype="<f4")
    if a.size != int(np.prod(shape)) or not np.all(np.isfinite(a)):
        raise ValueError("array size mismatch or non-finite values")
    return a.reshape(shape)


class HeadMLP(nn.Module):
    hidden: tuple
    out_dim: int
    act: str = "gelu"
    layer_norm: bool = False

    @nn.compact
    def __call__(self, x):
        f = HEAD_ACTS[self.act]
        h = _OGPOMLP(tuple(self.hidden), f, self.layer_norm, name="actor_net")(x)  # ogpo MLP layout
        return nn.Dense(self.out_dim, name="mean_net")(h)


class _OGPOMLP(nn.Module):
    hidden: tuple
    f: callable
    layer_norm: bool

    @nn.compact
    def __call__(self, x):
        for size in self.hidden:
            x = nn.Dense(size)(x)
            if self.layer_norm:
                x = nn.LayerNorm()(x)
            x = self.f(x)
        return x


def base_velocity_module(setting):
    b = setting["base"]
    D = setting["chunk"] * setting["act_dim"]
    if b["arch"] == "reinflow":
        m = ReinFlowMLP(act_dim_total=D, time_dim=b["time_dim"], mlp_dims=tuple(b["mlp_dims"]))
        return m, (lambda p, o, x, t: m.apply({"params": p}, o, x, t))
    from ogpo.networks.actors import ActorVectorField
    from ogpo.networks.modules.time_embedding import SinusoidalTimeEmbedding
    m = ActorVectorField(hidden_dims=tuple(b["hidden_dims"]), action_dim=D,
                         time_embedding=SinusoidalTimeEmbedding(embed_dim=b["time_embedding_dim"]))
    return m, (lambda p, o, x, t: m.apply({"params": p}, o, x, t))


def direct_velocity_module(setting):
    """The one-step ('direct') network of a setting: a = net(obs, z), same widths as the base."""
    b = setting["base"]
    D = setting["chunk"] * setting["act_dim"]
    if b["arch"] == "reinflow":
        m = ReinFlowMLP(act_dim_total=D, time_dim=b["time_dim"], mlp_dims=tuple(b["mlp_dims"]))
        return m, (lambda p, o, x: m.apply({"params": p}, o, x, jnp.zeros((x.shape[0], 1))))
    from ogpo.networks.actors import ActorVectorField
    m = ActorVectorField(hidden_dims=tuple(b["hidden_dims"]), action_dim=D)
    return m, (lambda p, o, x: m.apply({"params": p}, o, x))


def direct_param_shapes(setting):
    m, _ = direct_velocity_module(setting)
    D = setting["chunk"] * setting["act_dim"]
    o, x = jnp.zeros((1, setting["obs_dim"])), jnp.zeros((1, D))
    args = (o, x, jnp.zeros((1, 1))) if setting["base"]["arch"] == "reinflow" else (o, x)
    return _tree_shapes(jax.eval_shape(m.init, jax.random.PRNGKey(0), *args)["params"])


def _tree_shapes(tree, prefix=""):
    out = {}
    for k, v in tree.items():
        key = f"{prefix}/{k}" if prefix else str(k)
        if hasattr(v, "items"):
            out.update(_tree_shapes(v, key))
        else:
            out[key] = tuple(np.shape(v))
    return out


def _check_head(h, in_dim, out_dim, max_bound, what):
    hidden = [int(x) for x in h["hidden"]]
    if not (1 <= len(hidden) <= MAX_HEAD_LAYERS) or any(w < 1 or w > MAX_HEAD_WIDTH for w in hidden):
        raise ValueError(f"{what}: hidden must be 1..{MAX_HEAD_LAYERS} layers of width <= {MAX_HEAD_WIDTH}")
    if h.get("act", "gelu") not in HEAD_ACTS:
        raise ValueError(f"{what}: act must be one of {sorted(HEAD_ACTS)}")
    bound = float(h["bound"])
    if not (0.0 < bound <= max_bound):
        raise ValueError(f"{what}: bound must be in (0, {max_bound}]")
    mod = HeadMLP(tuple(hidden), out_dim, h.get("act", "gelu"), bool(h.get("layer_norm", False)))
    want = _tree_shapes(jax.eval_shape(mod.init, jax.random.PRNGKey(0), jnp.zeros((1, in_dim)))["params"])
    got = {k: tuple(v.shape) for k, v in h["params_np"].items()}
    if want != got:
        raise ValueError(f"{what}: parameter tree/shapes {got} != expected {want}")
    params = unflatten_params(h["params_np"])
    return lambda x: bound * jnp.tanh(mod.apply({"params": params}, x)), sum(int(np.prod(s)) for s in want.values())


def _check_gaussian(g, setting):
    """Validate a gaussian_mlp architecture block; return dims / act / arrays / expected param shapes."""
    if not isinstance(g, dict):
        raise ValueError("gaussian_mlp needs a 'gaussian' block")
    dims = g.get("mlp_dims")
    if (not isinstance(dims, list) or not (3 <= len(dims) <= MAX_GAUSS_LAYERS) or len(dims) % 2 == 0
            or any(isinstance(w, bool) or not isinstance(w, int) for w in dims) or len(set(dims)) != 1
            or not (1 <= dims[0] <= MAX_GAUSS_WIDTH)):
        raise ValueError(f"gaussian mlp_dims: an odd number (3..{MAX_GAUSS_LAYERS}) of equal widths <= {MAX_GAUSS_WIDTH}")
    act = g.get("act", "mish")
    if act not in ACTS:
        raise ValueError(f"gaussian act must be one of {sorted(ACTS)}")
    arr = {}
    for k, n in (("obs_min", setting["obs_dim"]), ("obs_max", setting["obs_dim"]),
                 ("act_min", setting["act_dim"]), ("act_max", setting["act_dim"])):
        v = dec_array(g[k]) if isinstance(g.get(k), dict) else None
        if v is None or v.shape != (n,):
            raise ValueError(f"gaussian {k} must be an array of shape ({n},)")
        arr[k] = v
    if np.any(np.abs(arr["act_min"]) > 2) or np.any(np.abs(arr["act_max"]) > 2):
        raise ValueError("gaussian act_min / act_max must lie in [-2, 2]")
    D = setting["chunk"] * setting["act_dim"]
    mod = GaussianMLPMean(tuple(dims), D, act)
    shapes = _tree_shapes(jax.eval_shape(mod.init, jax.random.PRNGKey(0), jnp.zeros((1, setting["obs_dim"])))["params"])
    return dict(dims=tuple(dims), act=act, shapes=shapes, n_extra=2 * setting["obs_dim"] + 2 * setting["act_dim"],
                **{k: jnp.asarray(v) for k, v in arr.items()})


def build_deployed_policy(doc, setting, base_flat_shapes):
    """Validate a delivered policy document and return (act_fn(obs, key) -> chunk, n_params)."""
    D = setting["chunk"] * setting["act_dim"]
    K = int(doc.get("K", setting["K"]))
    if not (1 <= K <= MAX_K):
        raise ValueError(f"K must be in 1..{MAX_K}")
    sampler = doc.get("sampler", "euler")
    if not isinstance(sampler, str) or sampler not in SAMPLERS:
        raise ValueError(f"sampler must be one of {SAMPLERS}")
    flow_np = {k: dec_array(v) for k, v in doc["flow"].items()}
    gauss = None
    if sampler == "gaussian_mlp":
        gauss = _check_gaussian(doc.get("gaussian"), setting)
        want = gauss["shapes"]
    else:
        want = direct_param_shapes(setting) if sampler == "direct" else base_flat_shapes
    if {k: tuple(v.shape) for k, v in flow_np.items()} != want:
        raise ValueError(f"flow parameters must have exactly the {sampler} network's tree and shapes")
    if sampler in ("direct", "gaussian_mlp") and K != 1:
        raise ValueError(f"the {sampler} sampler is a one-step map: K must be 1")
    if sampler == "gaussian_mlp" and (doc.get("noise_head") or doc.get("x0_scale") is not None
                                      or doc.get("sde_sigma") is not None):
        raise ValueError("gaussian_mlp deploys the mean: no noise head, x0_scale or sde_sigma")
    _, vel = base_velocity_module(setting)
    _, direct = direct_velocity_module(setting)
    flow = unflatten_params(flow_np)
    n_params = sum(v.size for v in flow_np.values()) + (gauss["n_extra"] if gauss else 0)
    noise_fn = res_fn = None
    for key in ("noise_head", "residual_head"):
        h = doc.get(key)
        if h:
            h = dict(h)
            h["params_np"] = {k: dec_array(v) for k, v in h["params"].items()}
            if key == "noise_head":
                noise_fn, n = _check_head(h, setting["obs_dim"], D, MAX_NOISE_BOUND, key)
            else:
                res_fn, n = _check_head(h, setting["obs_dim"] + D, D, MAX_RESIDUAL_BOUND, key)
            n_params += n
    clip_mid = doc.get("clip_intermediate", setting["clip_intermediate"])
    if not isinstance(clip_mid, bool):
        raise ValueError("clip_intermediate must be true or false")
    x0_scale = doc.get("x0_scale")
    if x0_scale is not None:
        if isinstance(x0_scale, bool) or not isinstance(x0_scale, (int, float)) \
                or not (0.0 <= float(x0_scale) <= MAX_X0_SCALE):
            raise ValueError(f"x0_scale must be a number in [0, {MAX_X0_SCALE}]")
        if noise_fn is not None:
            raise ValueError("x0_scale and a noise head are exclusive (the head sets x0)")
        x0_scale = float(x0_scale)
    sde = doc.get("sde_sigma")
    if sde is not None:
        if sampler != "euler":
            raise ValueError("sde_sigma requires sampler 'euler' (Euler-Maruyama)")
        vals = [sde] if not isinstance(sde, list) else sde
        if len(vals) not in (1, D) or any(isinstance(v, bool) or not isinstance(v, (int, float)) for v in vals):
            raise ValueError(f"sde_sigma must be a number or a list of {D} numbers")
        sde = np.asarray(vals, np.float32)
        if not (np.all(np.isfinite(sde)) and np.all(sde >= 0.0) and np.all(sde <= MAX_SDE_SIGMA)):
            raise ValueError(f"sde_sigma values must lie in [0, {MAX_SDE_SIGMA}]")
        sde = float(sde[0]) if sde.size == 1 and not isinstance(doc["sde_sigma"], list) else sde

    @jax.jit
    def act(obs, key):
        if noise_fn is not None:
            x0 = noise_fn(obs)
        else:
            x0 = jax.random.normal(key, (obs.shape[0], D))
            if x0_scale is not None:
                x0 = x0_scale * x0
        if sampler == "gaussian_mlp":
            a = jnp.clip(gaussian_mean_action(flow, gauss["dims"], gauss["act"], obs, gauss["obs_min"], gauss["obs_max"],
                                              gauss["act_min"], gauss["act_max"], D), -1.0, 1.0)
        elif sampler == "direct":
            a = jnp.clip(direct(flow, obs, x0), -1.0, 1.0)
        else:
            a = menu_sample(lambda o, x, t: vel(flow, o, x, t), obs, x0, K, clip_mid, sampler,
                            sde, jax.random.fold_in(key, 1) if sde is not None else None)
        if res_fn is not None:
            a = jnp.clip(a + res_fn(jnp.concatenate([obs, a], -1)), -1.0, 1.0)
        return a

    return act, n_params
