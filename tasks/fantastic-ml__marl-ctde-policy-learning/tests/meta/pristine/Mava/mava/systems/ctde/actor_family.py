"""The deployable-actor family of marl-ctde-policy-learning (FIXED, read-only).

What gets scored is a DECENTRALISED policy: at evaluation every agent acts on
its own observation (plus, optionally, a one-hot agent id) through one of the
networks defined here. Training may use anything -- centralised critics, a
joint/autoregressive guider, other agents' actions -- but what it hands over
for scoring is a ``(spec, params)`` pair for this family.

The same file is imported by the training harness (as
``mava.systems.ctde.actor_family`` in the workspace) and, from a digest-pinned
copy outside the workspace, by the trusted evaluator, so the network that is
trained is the network that is scored.

spec keys (all required)
  kind            "rec" (MLP -> GRU -> MLP) or "ff" (MLP)
  torso           "mava"  Mava's MLPTorso: Dense(orthogonal sqrt2) [-> LayerNorm(no scale)] -> act
                  "harl"  HARL's MLPBase: [LayerNorm(input)] then per layer Dense(orthogonal sqrt2)
                          -> act -> LayerNorm   (on-policy/HARL `use_feature_normalization`)
  pre             hidden sizes of the (pre-GRU) torso, e.g. [128]
  post            hidden sizes after the GRU ("rec"; [] for "ff")
  activation      "relu" | "tanh"
  layer_norm      bool ("mava" torso: LayerNorm after each Dense; ignored for "harl")
  input_norm      bool ("harl" torso: LayerNorm on the raw observation)
  shared          bool: one parameter set for all agents, or one per agent (leading axis = agents)
  add_agent_id    bool: the observation carries a one-hot agent id (must match the
                  algorithm's ADD_AGENT_ID, i.e. the environment the actor was trained in)

The action head is Mava's DiscreteActionHead: Dense(action_dim, orthogonal(0.01)),
unavailable actions masked to float32 min, categorical policy.

kind "graph" -- a general decentralised network, given as a small layer program over the
agent's OWN observation (spec keys: kind, nodes, out, shared, add_agent_id; no others):
  nodes   list of <= 128 dicts, each {"name": <identifier>, "op": <op>, "in": <source(s)>, ...},
          evaluated in order; a source is "obs" (the agent's view, with its one-hot id if
          add_agent_id) or the name of an EARLIER node.  Ops:
            dense     {"units": u <= 4096, "init": "orth_sqrt2" | "orth_1" | "orth_0.01" | "lecun"}
            layernorm {"scale": bool, "bias": bool, "eps": float (default 1e-6)}
            act       {"fn": relu | tanh | elu | gelu | silu | sigmoid | leaky_relu}
            gru       {"units": u <= 1024}: a GRUCell scanned over time, reset where the
                      agent's episode restarts (the carry holds every GRU's state)
            concat    {"in": [sources], "axis": -1}; add / mul / matmul {"in": [a, b]}
                      (broadcasting over the trailing axes)
            slice     {"start": i, "stop": j, "axis": -1}
            reshape   {"shape": [...]} / transpose {"perm": [...]} of the trailing axes
                      (a vector can become tokens, e.g. [n_tokens, d])
            softmax   {"axis": -1}
            attention {"in": q, "kv": source (default q), "heads": h, "proj": bool,
                      "out_proj": bool}: scaled dot-product multi-head attention over the
                      token axis (-2), q/k/v projections and an output projection if asked
            param     {"shape": [...], "init": "zeros" | "ones" | "normal"}: a learned tensor
                      (e.g. positional embeddings, token masks), broadcast where used
            history   {"in": source, "len": K <= 16, "features": F}: the source's last K
                      values (oldest first, [K, F]), kept in the carry, zeros after a reset
          Sources: "obs" (the agent's view, with its one-hot id if add_agent_id) and
          "prev_action" (one-hot of the agent's own previous action, zeros at an episode
          start; supplied by the trusted evaluator), or the name of an earlier node.
  out     the node the action head reads.
Encoders, belief / agent-model modules, recurrent or attention-free history models
and residual blocks over the agent's own view are all expressible; whatever is trained
only with privileged inputs (decoders, critics, teachers) stays in training.

Optional key of every kind
  greedy          bool (default False): how the deployed agent picks its action from the
                  masked head output. False samples the categorical policy (Mava's evaluator
                  with evaluation_greedy False); True takes the highest-scoring AVAILABLE
                  action (Mava's evaluation_greedy True; value-based methods act greedily on
                  their per-agent Q-values, which the head then outputs).
"""
from __future__ import annotations

from typing import Any, Dict, Sequence, Tuple

import jax
import jax.numpy as jnp
import numpy as np
from flax import linen as nn
from flax import traverse_util
from flax.linen.initializers import orthogonal

SPEC_KEYS = ("kind", "torso", "pre", "post", "activation", "layer_norm", "input_norm",
             "shared", "add_agent_id")
GRAPH_KEYS = ("kind", "nodes", "out", "shared", "add_agent_id")
OPTIONAL_KEYS = ("greedy",)
_ACTS = {"relu": nn.relu, "tanh": nn.tanh}
_GRAPH_ACTS = {"relu": nn.relu, "tanh": nn.tanh, "elu": nn.elu, "gelu": nn.gelu, "silu": nn.silu,
               "sigmoid": nn.sigmoid, "leaky_relu": nn.leaky_relu}
_GRAPH_INITS = {"orth_sqrt2": orthogonal(np.sqrt(2)), "orth_1": orthogonal(1.0),
                "orth_0.01": orthogonal(0.01), "lecun": nn.initializers.lecun_normal()}
_GRAPH_OPS = {"dense", "layernorm", "act", "gru", "concat", "add", "mul", "slice", "matmul", "reshape",
              "transpose", "softmax", "attention", "param", "history"}
_GRAPH_SOURCES = ("obs", "prev_action")
_PARAM_INITS = {"zeros": nn.initializers.zeros, "ones": nn.initializers.ones,
                "normal": nn.initializers.normal(0.02)}
MAX_HISTORY = 16
MAX_CARRY = 8192
MAX_TENSOR = 1 << 20
MAX_LAYER = 1024
MAX_LAYERS = 4
MAX_NODES = 128
MAX_DENSE = 4096           # graph dense width (the parameter cap is the real limit)


def _validate_graph(spec: Dict[str, Any]) -> Dict[str, Any]:
    if set(spec) != set(GRAPH_KEYS):
        raise ValueError(f"a graph actor spec must have exactly the keys {GRAPH_KEYS}, got {sorted(spec)}")
    s = dict(spec)
    for k in ("shared", "add_agent_id"):
        if not isinstance(s[k], bool):
            raise ValueError(f"spec.{k} must be a bool")
    nodes = s["nodes"]
    if not isinstance(nodes, (list, tuple)) or not 1 <= len(nodes) <= MAX_NODES:
        raise ValueError(f"spec.nodes must be a list of 1..{MAX_NODES} nodes")
    seen, clean, gru_units = set(_GRAPH_SOURCES), [], 0

    def _int(v, lo, hi, what):
        if not isinstance(v, int) or isinstance(v, bool) or not lo <= v <= hi:
            raise ValueError(f"{what} must be an int in [{lo}, {hi}]")
        return int(v)

    for n in nodes:
        if not isinstance(n, dict):
            raise ValueError("every graph node must be a dict")
        name, op = n.get("name"), n.get("op")
        if not isinstance(name, str) or not name.isidentifier() or name in seen or name == "action_head":
            raise ValueError(f"bad or duplicate node name {name!r}")
        if op not in _GRAPH_OPS:
            raise ValueError(f"node {name}: op must be one of {sorted(_GRAPH_OPS)}")
        allowed = {"name", "op", "in"} | {"dense": {"units", "init"}, "layernorm": {"scale", "bias", "eps"},
                                          "act": {"fn"}, "gru": {"units"}, "slice": {"start", "stop", "axis"},
                                          "concat": {"axis"}, "reshape": {"shape"}, "transpose": {"perm"},
                                          "softmax": {"axis"}, "attention": {"kv", "heads", "proj", "out_proj"},
                                          "param": {"shape", "init"}, "history": {"len", "features"},
                                          }.get(op, set())
        if op == "param":
            allowed = allowed - {"in"}
            if "in" in n:
                raise ValueError(f"node {name}: a param node has no input")
        if set(n) - allowed:
            raise ValueError(f"node {name}: unexpected keys {sorted(set(n) - allowed)}")
        src = n.get("in")
        multi = op in ("concat", "add", "mul", "matmul")
        srcs = [] if op == "param" else (list(src) if multi and isinstance(src, (list, tuple)) else [src])
        if (multi and (not isinstance(src, (list, tuple)) or len(srcs) < 2 or (op != "concat" and len(srcs) != 2))) \
                or any(not isinstance(x, str) or x not in seen for x in srcs):
            raise ValueError(f"node {name}: inputs must be {'a list of ' if multi else ''}earlier node names or "
                             f"one of {_GRAPH_SOURCES}")
        c = {"name": name, "op": op}
        if op != "param":
            c["in"] = srcs if multi else srcs[0]

        def _shape(v, what):
            if not isinstance(v, (list, tuple)) or not 1 <= len(v) <= 4 or any(
                    not isinstance(x, int) or isinstance(x, bool) or not 1 <= x <= MAX_TENSOR for x in v) \
                    or int(np.prod(v)) > MAX_TENSOR:
                raise ValueError(f"node {name}: {what} must be a list of 1..4 positive ints")
            return [int(x) for x in v]

        def _axis(v):
            if not isinstance(v, int) or isinstance(v, bool) or not -4 <= v <= -1:
                raise ValueError(f"node {name}: axis must be an int in [-4, -1] (a trailing axis)")
            return int(v)
        if op == "dense":
            c["units"] = _int(n.get("units"), 1, MAX_DENSE, f"node {name}: units")
            c["init"] = n.get("init", "orth_sqrt2")
            if c["init"] not in _GRAPH_INITS:
                raise ValueError(f"node {name}: init must be one of {sorted(_GRAPH_INITS)}")
        elif op == "layernorm":
            c["scale"], c["bias"] = n.get("scale", True), n.get("bias", True)
            if not isinstance(c["scale"], bool) or not isinstance(c["bias"], bool):
                raise ValueError(f"node {name}: scale / bias must be bools")
            if "eps" in n:
                if not isinstance(n["eps"], float) or not 1e-12 <= n["eps"] <= 1e-2:
                    raise ValueError(f"node {name}: eps must be a float in [1e-12, 1e-2]")
                c["eps"] = float(n["eps"])
        elif op == "act":
            if n.get("fn") not in _GRAPH_ACTS:
                raise ValueError(f"node {name}: fn must be one of {sorted(_GRAPH_ACTS)}")
            c["fn"] = n["fn"]
        elif op == "gru":
            c["units"] = _int(n.get("units"), 1, MAX_LAYER, f"node {name}: units")
            gru_units += c["units"]
        elif op == "slice":
            c["start"] = _int(n.get("start"), 0, 1 << 20, f"node {name}: start")
            c["stop"] = _int(n.get("stop"), c["start"] + 1, 1 << 20, f"node {name}: stop")
            c["axis"] = _axis(n.get("axis", -1))
        elif op in ("concat", "softmax"):
            c["axis"] = _axis(n.get("axis", -1))
        elif op == "reshape":
            c["shape"] = _shape(n.get("shape"), "shape")
        elif op == "transpose":
            perm = n.get("perm")
            if not isinstance(perm, (list, tuple)) or sorted(perm) != list(range(len(perm))) or not 2 <= len(perm) <= 4:
                raise ValueError(f"node {name}: perm must be a permutation of 0..k-1 (k = 2..4 trailing axes)")
            c["perm"] = [int(x) for x in perm]
        elif op == "attention":
            kv = n.get("kv", src)
            if not isinstance(kv, str) or kv not in seen:
                raise ValueError(f"node {name}: kv must be an earlier node name or a source")
            c["kv"] = kv
            c["heads"] = _int(n.get("heads", 1), 1, 64, f"node {name}: heads")
            c["proj"], c["out_proj"] = n.get("proj", True), n.get("out_proj", True)
            if not isinstance(c["proj"], bool) or not isinstance(c["out_proj"], bool):
                raise ValueError(f"node {name}: proj / out_proj must be bools")
        elif op == "param":
            c["shape"] = _shape(n.get("shape"), "shape")
            c["init"] = n.get("init", "zeros")
            if c["init"] not in _PARAM_INITS:
                raise ValueError(f"node {name}: init must be one of {sorted(_PARAM_INITS)}")
        elif op == "history":
            c["len"] = _int(n.get("len"), 1, MAX_HISTORY, f"node {name}: len")
            c["features"] = _int(n.get("features"), 1, MAX_LAYER * 4, f"node {name}: features")
            gru_units += c["len"] * c["features"]
        seen.add(name)
        clean.append(c)
    if gru_units > MAX_CARRY:
        raise ValueError(f"the graph's carried state (GRU units + history windows) exceeds {MAX_CARRY} floats")
    if not isinstance(s["out"], str) or s["out"] not in seen or s["out"] == "obs":
        raise ValueError("spec.out must name a node")
    s["nodes"] = clean
    return s


def validate_spec(spec: Dict[str, Any]) -> Dict[str, Any]:
    if isinstance(spec, dict) and "greedy" in spec:
        if not isinstance(spec["greedy"], bool):
            raise ValueError("spec.greedy must be a bool")
        s = validate_spec({k: v for k, v in spec.items() if k != "greedy"})
        s["greedy"] = spec["greedy"]
        return s
    if isinstance(spec, dict) and spec.get("kind") == "graph":
        return _validate_graph(spec)
    if not isinstance(spec, dict) or set(spec) != set(SPEC_KEYS):
        raise ValueError(f"actor spec must have exactly the keys {SPEC_KEYS}, got {spec!r}")
    s = dict(spec)
    if s["kind"] not in ("rec", "ff"):
        raise ValueError("spec.kind must be 'rec' or 'ff'")
    if s["torso"] not in ("mava", "harl"):
        raise ValueError("spec.torso must be 'mava' or 'harl'")
    if s["activation"] not in _ACTS:
        raise ValueError(f"spec.activation must be one of {sorted(_ACTS)}")
    for k in ("layer_norm", "input_norm", "shared", "add_agent_id"):
        if not isinstance(s[k], bool):
            raise ValueError(f"spec.{k} must be a bool")
    for k in ("pre", "post"):
        v = s[k]
        if not isinstance(v, (list, tuple)) or len(v) > MAX_LAYERS or not all(
                isinstance(x, int) and not isinstance(x, bool) and 1 <= x <= MAX_LAYER for x in v):
            raise ValueError(f"spec.{k} must be a list of <= {MAX_LAYERS} ints in [1, {MAX_LAYER}]")
        s[k] = [int(x) for x in v]
    if not s["pre"]:
        raise ValueError("spec.pre must have at least one layer")
    if s["kind"] == "ff" and s["post"]:
        raise ValueError("spec.post must be [] for kind 'ff'")
    return s


class _Torso(nn.Module):
    sizes: Sequence[int]
    style: str
    activation: str
    layer_norm: bool
    input_norm: bool

    @nn.compact
    def __call__(self, x: jax.Array) -> jax.Array:
        act = _ACTS[self.activation]
        if self.style == "mava":  # == mava.networks.torsos.MLPTorso (activate_final=True)
            for size in self.sizes:
                x = nn.Dense(size, kernel_init=orthogonal(np.sqrt(2)))(x)
                if self.layer_norm:
                    x = nn.LayerNorm(use_scale=False)(x)
                x = act(x)
            return x
        # "harl": harl/models/base/mlp.py MLPBase (feature_norm) + MLPLayer
        if self.input_norm:
            x = nn.LayerNorm()(x)
        for size in self.sizes:
            x = nn.Dense(size, kernel_init=orthogonal(np.sqrt(2)))(x)
            x = act(x)
            x = nn.LayerNorm()(x)
        return x


def _masked_logits(x: jax.Array, mask: jax.Array, action_dim: int) -> jax.Array:
    logits = nn.Dense(action_dim, kernel_init=orthogonal(0.01))(x)
    return jnp.where(mask, logits, jnp.finfo(jnp.float32).min)


class _RecCore(nn.Module):
    """mava.networks.RecurrentActor over (T, B, A, F) inputs, returning masked logits."""

    spec: Dict[str, Any]
    action_dim: int

    @nn.compact
    def __call__(self, hstate: jax.Array, obs: jax.Array, mask: jax.Array, done: jax.Array):
        s = self.spec
        x = _Torso(s["pre"], s["torso"], s["activation"], s["layer_norm"], s["input_norm"])(obs)
        # == mava.networks.base.ScannedRNN: GRUCell(features = input width), reset on done
        hstate, x = nn.scan(_GRUStep, variable_broadcast="params", in_axes=0, out_axes=0,
                            split_rngs={"params": False})()(hstate, (x, done))
        x = _Torso(s["post"], s["torso"], s["activation"], s["layer_norm"], False)(x)
        return hstate, _masked_logits(x, mask, self.action_dim)


class _GRUStep(nn.Module):
    @nn.compact
    def __call__(self, carry: jax.Array, x: Tuple[jax.Array, jax.Array]):
        ins, resets = x
        carry = jnp.where(resets[..., jnp.newaxis], jnp.zeros_like(carry), carry)
        new_carry, y = nn.GRUCell(features=ins.shape[-1])(carry, ins)
        return new_carry, y


class _GraphCore(nn.Module):
    """kind "graph": the layer program over (T, B, A, F) inputs, returning masked logits.
    The carry is every GRU node's state, concatenated in node order (width >= 1)."""

    spec: Dict[str, Any]
    action_dim: int

    @nn.compact
    def __call__(self, hstate: jax.Array, obs: jax.Array, mask: jax.Array, done: jax.Array,
                 prev_action=None):
        vals = {"obs": obs}
        if graph_uses_prev_action(self.spec):
            if prev_action is None:
                prev_action = -jnp.ones(obs.shape[:-1], jnp.int32)
            vals["prev_action"] = jax.nn.one_hot(prev_action, self.action_dim, dtype=obs.dtype) \
                * (1.0 - done[..., None].astype(obs.dtype))
        new_h, off = [], 0
        for n in self.spec["nodes"]:
            op, name = n["op"], n["name"]
            if op == "dense":
                y = nn.Dense(n["units"], kernel_init=_GRAPH_INITS[n["init"]], name=name)(vals[n["in"]])
            elif op == "layernorm":
                y = nn.LayerNorm(epsilon=n.get("eps", 1e-6), use_scale=n["scale"], use_bias=n["bias"],
                                 name=name)(vals[n["in"]])
            elif op == "act":
                y = _GRAPH_ACTS[n["fn"]](vals[n["in"]])
            elif op == "gru":
                u = n["units"]
                h0 = hstate[..., off:off + u]
                off += u
                h1, y = nn.scan(_GRUStepUnits, variable_broadcast="params", in_axes=0, out_axes=0,
                                split_rngs={"params": False})(units=u, name=name)(h0, (vals[n["in"]], done))
                new_h.append(h1)
            elif op == "concat":
                y = jnp.concatenate([vals[x] for x in n["in"]], axis=n.get("axis", -1))
            elif op == "add":
                y = vals[n["in"][0]] + vals[n["in"][1]]
            elif op == "mul":
                y = vals[n["in"][0]] * vals[n["in"][1]]
            elif op == "matmul":
                y = jnp.matmul(vals[n["in"][0]], vals[n["in"][1]])
            elif op == "slice":
                y = jax.lax.slice_in_dim(vals[n["in"]], n["start"], n["stop"], axis=n.get("axis", -1))
            elif op == "reshape":
                x = vals[n["in"]]
                y = x.reshape(x.shape[:3] + tuple(n["shape"]))
            elif op == "transpose":
                x = vals[n["in"]]
                k = len(n["perm"])
                lead = x.ndim - k
                y = jnp.transpose(x, tuple(range(lead)) + tuple(lead + i for i in n["perm"]))
            elif op == "softmax":
                y = jax.nn.softmax(vals[n["in"]], axis=n["axis"])
            elif op == "param":
                y = self.param(name, _PARAM_INITS[n["init"]], tuple(n["shape"]))
            elif op == "attention":
                y = _Attention(heads=n["heads"], proj=n["proj"], out_proj=n["out_proj"], name=name)(
                    vals[n["in"]], vals[n["kv"]])
            else:  # history: a ring buffer of the source's last `len` values, in the carry
                K, F = n["len"], n["features"]
                w = K * F
                buf0 = hstate[..., off:off + w].reshape(hstate.shape[:-1] + (K, F))
                off += w
                x = vals[n["in"]]
                if x.shape[-1] != F:
                    raise ValueError(f"history node {name}: input has {x.shape[-1]} features, spec says {F}")

                def _hstep(buf, xs):
                    xt, dt = xs
                    buf = jnp.where(dt[..., None, None], jnp.zeros_like(buf), buf)
                    buf = jnp.concatenate([buf[..., 1:, :], xt[..., None, :]], axis=-2)
                    return buf, buf

                buf1, y = jax.lax.scan(_hstep, buf0, (x, done))
                new_h.append(buf1.reshape(buf1.shape[:-2] + (w,)))
            vals[name] = y
        hstate = jnp.concatenate(new_h, axis=-1) if new_h else hstate
        logits = nn.Dense(self.action_dim, kernel_init=orthogonal(0.01), name="action_head")(vals[self.spec["out"]])
        return hstate, jnp.where(mask, logits, jnp.finfo(jnp.float32).min)


class _GRUStepUnits(nn.Module):
    units: int

    @nn.compact
    def __call__(self, carry: jax.Array, x: Tuple[jax.Array, jax.Array]):
        ins, resets = x
        carry = jnp.where(resets[..., jnp.newaxis], jnp.zeros_like(carry), carry)
        new_carry, y = nn.GRUCell(features=self.units)(carry, ins)
        return new_carry, y


class _Attention(nn.Module):
    """Scaled dot-product multi-head attention over the token axis (-2): q from `x`, k / v
    from `kv`; optional q/k/v and output projections (torch MultiheadAttention layout when
    both are on)."""

    heads: int
    proj: bool
    out_proj: bool

    @nn.compact
    def __call__(self, x: jax.Array, kv: jax.Array) -> jax.Array:
        d = x.shape[-1]
        if self.proj:
            q, k, v = nn.Dense(d, name="q")(x), nn.Dense(d, name="k")(kv), nn.Dense(d, name="v")(kv)
        else:
            q, k, v = x, kv, kv
        h = self.heads
        if d % h:
            raise ValueError("attention: feature size must be divisible by heads")
        hd = d // h
        split = lambda t: jnp.swapaxes(t.reshape(t.shape[:-1] + (h, hd)), -2, -3)   # (..., h, L, hd)
        q, k, v = split(q) / np.sqrt(hd), split(k), split(v)
        a = jax.nn.softmax(q @ jnp.swapaxes(k, -1, -2), axis=-1)
        o = jnp.swapaxes(a @ v, -2, -3).reshape(x.shape[:-1] + (d,))
        if self.out_proj:
            o = nn.Dense(d, name="o")(o)
        return o


def graph_uses_prev_action(spec: Dict[str, Any]) -> bool:
    if spec.get("kind") != "graph":
        return False
    for n in spec["nodes"]:
        ins = list(n["in"]) if isinstance(n.get("in"), (list, tuple)) else [n.get("in")]
        if "prev_action" in ins or n.get("kv") == "prev_action":
            return True
    return False


def graph_carry_dim(spec: Dict[str, Any]) -> int:
    return sum(n["units"] for n in spec["nodes"] if n["op"] == "gru") + \
        sum(n["len"] * n["features"] for n in spec["nodes"] if n["op"] == "history")


class _FFCore(nn.Module):
    spec: Dict[str, Any]
    action_dim: int

    @nn.compact
    def __call__(self, obs: jax.Array, mask: jax.Array):
        s = self.spec
        x = _Torso(s["pre"], s["torso"], s["activation"], s["layer_norm"], s["input_norm"])(obs)
        return _masked_logits(x, mask, self.action_dim)


def select_actions(spec: Dict[str, Any], logits: jax.Array, mask: jax.Array, key: jax.Array) -> jax.Array:
    """The deployed agents' actions from their masked logits (..., n_actions): a sample of
    the categorical policy, or with spec["greedy"] the highest-scoring available action
    (never an unavailable one, whatever the logits)."""
    if spec.get("greedy", False):
        f32 = jnp.finfo(jnp.float32)
        clean = jnp.nan_to_num(logits.astype(jnp.float32), nan=f32.min, posinf=f32.max, neginf=f32.min)
        return jnp.argmax(jnp.where(mask, clean, -jnp.inf), axis=-1)
    return jax.random.categorical(key, logits, axis=-1)


def distribution(logits: jax.Array):
    """The categorical policy exactly as Mava's DiscreteActionHead returns it."""
    from mava.networks.distributions import IdentityTransformation
    import tensorflow_probability.substrates.jax.distributions as tfd

    return IdentityTransformation(distribution=tfd.Categorical(logits=logits))


class DeployedActor:
    """Builds, initialises and applies a family member.

    Shapes follow Mava: recurrent apply takes ``hstate`` (B, A, H) and
    ``(observation, done)`` with leading (T, B, A); feed-forward apply takes an
    observation with leading (B, A) (or (T, B, A)). ``observation`` is any object
    with ``agents_view`` and ``action_mask`` (Mava's Observation types).
    Returns Mava-style policies (``IdentityTransformation(Categorical)``).
    """

    def __init__(self, spec: Dict[str, Any], action_dim: int, num_agents: int):
        self.spec = validate_spec(spec)
        self.action_dim = int(action_dim)
        self.num_agents = int(num_agents)
        if self.spec["kind"] == "rec":
            self.core = _RecCore(self.spec, self.action_dim)
            self.hidden_dim = self.spec["pre"][-1]
        elif self.spec["kind"] == "graph":
            self.core = _GraphCore(self.spec, self.action_dim)
            self.hidden_dim = graph_carry_dim(self.spec)
        else:
            self.core = _FFCore(self.spec, self.action_dim)
            self.hidden_dim = 0

    # ---- carry -------------------------------------------------------------------
    def initialize_carry(self, batch_shape: Tuple[int, ...]) -> jax.Array:
        return jnp.zeros((*batch_shape, max(self.hidden_dim, 1)), dtype=jnp.float32)

    # ---- init --------------------------------------------------------------------
    def init(self, key: jax.Array, agents_view: jax.Array, action_mask: jax.Array):
        """agents_view / action_mask: one environment's arrays, shape (A, ...)."""
        obs = agents_view[None, None]          # (T=1, B=1, A, F)
        mask = action_mask[None, None]
        if self.spec["shared"]:
            return self._init_one(key, obs, mask)
        keys = jax.random.split(key, self.num_agents)
        return jax.vmap(lambda k, o, m: self._init_one(k, o, m), in_axes=(0, 2, 2))(
            keys, obs[:, :, :, None], mask[:, :, :, None])

    def _init_one(self, key, obs, mask):
        if self.spec["kind"] in ("rec", "graph"):
            h = self.initialize_carry(obs.shape[1:3])
            done = jnp.zeros(obs.shape[:3], dtype=bool)
            return self.core.init(key, h, obs, mask, done)
        return self.core.init(key, obs[0], mask[0])

    # ---- apply -------------------------------------------------------------------
    def logits_rec(self, params, hstate, obs, mask, done, prev_action=None):
        """prev_action (T, B, A) int, the agent's own previous action (-1 = none), is used
        only by a graph actor that reads the "prev_action" source."""
        if prev_action is None or not graph_uses_prev_action(self.spec):
            if self.spec["shared"]:
                return self.core.apply(params, hstate, obs, mask, done)

            def one(p, h, o, m, d):  # one agent, keep a singleton agent axis for the GRU reset
                h2, lg = self.core.apply(p, h[:, None], o[:, :, None], m[:, :, None], d[:, :, None])
                return h2[:, 0], lg[:, :, 0]

            return jax.vmap(one, in_axes=(0, 1, 2, 2, 2), out_axes=(1, 2))(params, hstate, obs, mask, done)
        if self.spec["shared"]:
            return self.core.apply(params, hstate, obs, mask, done, prev_action)

        def one_pa(p, h, o, m, d, a):
            h2, lg = self.core.apply(p, h[:, None], o[:, :, None], m[:, :, None], d[:, :, None],
                                     a[:, :, None])
            return h2[:, 0], lg[:, :, 0]

        return jax.vmap(one_pa, in_axes=(0, 1, 2, 2, 2, 2), out_axes=(1, 2))(
            params, hstate, obs, mask, done, prev_action)

    def agent_logits_rec(self, agent_params, hstate, obs, mask, done, prev_action=None):
        """One agent of a per-agent ("shared": False) recurrent actor: hstate (B, H),
        obs (T, B, F), mask (T, B, n_actions), done (T, B) [, prev_action (T, B)]
        -> (hstate, logits (T, B, n_actions))."""
        if prev_action is None or not graph_uses_prev_action(self.spec):
            h2, lg = self.core.apply(agent_params, hstate[:, None], obs[:, :, None], mask[:, :, None],
                                     done[:, :, None])
        else:
            h2, lg = self.core.apply(agent_params, hstate[:, None], obs[:, :, None], mask[:, :, None],
                                     done[:, :, None], prev_action[:, :, None])
        return h2[:, 0], lg[:, :, 0]

    def agent_apply(self, agent_params, hstate, observation_done):
        """Mava-style single-agent apply: (hstate, pi) for one agent's parameters."""
        observation, done = observation_done
        h, lg = self.agent_logits_rec(agent_params, hstate, observation.agents_view,
                                      observation.action_mask, done)
        return h, distribution(lg)

    def logits_ff(self, params, obs, mask):
        if self.spec["shared"]:
            return self.core.apply(params, obs, mask)
        ax = obs.ndim - 2  # agent axis of agents_view
        return jax.vmap(lambda p, o, m: self.core.apply(p, o, m), in_axes=(0, ax, mask.ndim - 2),
                        out_axes=mask.ndim - 2)(params, obs, mask)

    def apply(self, params, *args):
        """Mava-compatible: rec / graph -> (hstate, pi) from (hstate, (obs, done)); ff -> pi from obs."""
        if self.spec["kind"] in ("rec", "graph"):
            hstate, (observation, done) = args
            h, lg = self.logits_rec(params, hstate, observation.agents_view,
                                    observation.action_mask, done)
            return h, distribution(lg)
        (observation,) = args
        return distribution(self.logits_ff(params, observation.agents_view, observation.action_mask))


# ---- parameter (de)serialisation and checks ---------------------------------------
def flatten_params(params) -> Dict[str, np.ndarray]:
    flat = traverse_util.flatten_dict(_to_dict(params), sep="/")
    return {k: np.asarray(v) for k, v in flat.items()}


def _to_dict(p):
    try:
        from flax.core import unfreeze
        p = unfreeze(p)
    except Exception:  # noqa: BLE001
        pass
    return p


def count_params(params) -> int:
    return int(sum(int(np.prod(np.shape(v))) for v in flatten_params(params).values()))


def template_shapes(spec, action_dim, num_agents, view_shape, mask_shape) -> Dict[str, tuple]:
    """Shapes of every parameter of a family member, without real data."""
    actor = DeployedActor(spec, action_dim, num_agents)
    av = jnp.zeros(view_shape, jnp.float32)
    am = jnp.ones(mask_shape, bool)
    shapes = jax.eval_shape(lambda k: actor.init(k, av, am), jax.random.PRNGKey(0))
    flat = traverse_util.flatten_dict(_to_dict(shapes), sep="/")
    return {k: tuple(v.shape) for k, v in flat.items()}


def unflatten_params(flat: Dict[str, np.ndarray]):
    return {"params": traverse_util.unflatten_dict(
        {tuple(k.split("/")[1:]): jnp.asarray(v) for k, v in flat.items()})}
