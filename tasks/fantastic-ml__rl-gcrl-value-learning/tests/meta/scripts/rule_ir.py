"""A traced function of the rule written as data (the verifier's): a jaxpr as a JSON document plus array bytes.

The rule host (the training uid) writes it with ``encode``.  The training loop (root) reads it with ``decode``,
which builds the jaxpr again from the description alone: every primitive is looked up by name in a fixed list
of jax's own array primitives, every parameter is rebuilt from plain values, and nothing is unpickled, imported
or called.  What the loop then evaluates is jax's own code for those primitives, inside its own trace.

Document: {"defs": [closed jaxpr, ...], "root": index}.  A closed jaxpr = {"j": jaxpr, "c": [values]}; a
jaxpr = {"cv": [type], "iv": [type], "eq": [[primitive name, [atoms], [types], {parameter: value}]], "ov":
[atoms]}; an atom = the number of a variable (constants, inputs, then results in order) or {"l": value, "a":
type}; a type = [shape, dtype, weak, dropped].  Values: null, true/false, integers, {"f": hex float},
{"c": [hex, hex]}, {"s": str}, {"t": tuple}, {"L": list}, {"d": [[key, value]]}, {"dt": dtype}, {"ns": numpy
scalar}, {"a": array bytes}, {"cj": closed jaxpr}, {"u": unspecified sharding}, {"nt": named tuple of lax},
{"en": enum of lax}, {"prng": name of a registered random-bits implementation}, {"th": the JVP rule of a custom_jvp call, traced for all tangents present}.
"""
import importlib
import json

import numpy as np

import rule_wire as W

MAX_DOC_BYTES = 64 << 20
MAX_DEFS = 200_000
MAX_EQNS = 4_000_000
MAX_DEPTH = 120

_PRIM_MODULES = ("jax._src.lax.lax", "jax._src.lax.slicing", "jax._src.lax.special",
                 "jax._src.lax.windowed_reductions", "jax._src.lax.convolution", "jax._src.lax.control_flow.loops",
                 "jax._src.lax.control_flow.conditionals", "jax._src.ad_util", "jax._src.prng", "jax._src.pjit",
                 "jax._src.custom_derivatives")
# pure array primitives of jax: element-wise maths, structure, reductions, indexing, control flow over jaxprs,
# random bits, calls of jitted functions (pjit) and of functions with a custom JVP rule
_ALLOWED = frozenset("""
abs acos acosh add and argmax argmin asin asinh atan atan2 atanh bitcast_convert_type broadcast_in_dim cbrt ceil
clamp clz complex concatenate conj convert_element_type copy cos cosh div dot_general eq exp exp2 expm1 floor ge gt
imag integer_pow iota is_finite le log log1p logistic lt max min mul ne neg nextafter not or pad population_count
pow real reduce_and reduce_max reduce_min reduce_or reduce_precision reduce_prod reduce_sum reduce_xor rem reshape
rev rng_bit_generator rng_uniform round rsqrt select_n shift_left shift_right_arithmetic shift_right_logical sign
sin sinh sort sqrt squeeze sub tan tanh top_k transpose xor
dynamic_slice dynamic_update_slice gather scatter scatter-add scatter-max scatter-min scatter-mul slice
bessel_i0e bessel_i1e digamma erf erf_inv erfc igamma igamma_grad_a igammac lgamma polygamma random_gamma_grad
regularized_incomplete_beta zeta
reduce_window_max reduce_window_min reduce_window_sum select_and_gather_add select_and_scatter_add
conv_general_dilated cumlogsumexp cummax cummin cumprod cumsum scan while cond
add_any stop_gradient zeros_like
random_bits random_fold_in random_seed random_split random_unwrap random_wrap threefry2x32
pjit custom_jvp_call
""".split())
_NAMED_TUPLES = ("GatherDimensionNumbers", "ScatterDimensionNumbers", "ConvDimensionNumbers")
_ENUMS = ("GatherScatterMode", "RandomAlgorithm", "Precision")
_tables = {}


class NotCarried(W.Unsupported):
    """Asked of a decoded function: something its description does not hold."""


def tables():
    """name -> primitive / named-tuple class / enum class, from jax's own modules (built once)."""
    if _tables:
        return _tables
    from jax._src import core
    prims, twice = {}, set()
    for modname in _PRIM_MODULES:
        for v in vars(importlib.import_module(modname)).values():
            if isinstance(v, core.Primitive) and v.name in _ALLOWED:
                if prims.setdefault(v.name, v) is not v:
                    twice.add(v.name)
    for name in twice:              # one name, two primitives: carried by neither side
        del prims[name]
    from jax._src.lax import convolution, lax, slicing
    classes = {}
    for mod in (slicing, convolution, lax):
        for name in _NAMED_TUPLES + _ENUMS:
            if hasattr(mod, name):
                classes.setdefault(name, getattr(mod, name))
    _tables.update(prims=prims, classes=classes)
    return _tables


def _dtype_node(dtype):
    from jax import dtypes as jdt
    if isinstance(dtype, np.dtype):
        if dtype.name not in W.DTYPES:
            raise W.Unsupported(f"a traced value of dtype {dtype}")
        return dtype.name
    if jdt.issubdtype(dtype, jdt.prng_key):
        return {"key": str(dtype._impl.name)}
    raise W.Unsupported(f"a traced value of dtype {dtype}")


def _dtype_of(node):
    if type(node) is str and node in W.DTYPES:
        return np.dtype(node)
    if isinstance(node, dict) and type(node.get("key")) is str:
        from jax._src import prng
        impl = prng.prngs.get(node["key"])
        if impl is not None:
            return prng.KeyTy(impl)
    raise W.WireError("bad dtype")


# ---- writing (rule host) ---------------------------------------------------------------------------

class _Encoder:
    def __init__(self, blobs):
        from jax._src import core
        self.core, self.T, self.blobs = core, tables(), blobs
        self.defs, self.seen, self.keep = [], {}, []

    def aval(self, a, drop=False):
        core = self.core
        if type(a) is core.ConcreteArray:
            a = core.raise_to_shaped(a)
        if type(a) is not core.ShapedArray or any(type(d) is not int for d in a.shape):
            raise W.Unsupported(f"a traced value of type {type(a).__name__}")
        return [list(a.shape), _dtype_node(a.dtype), bool(a.weak_type), bool(drop)]

    def closed(self, cj, level0):
        key = (id(cj), level0)
        if key not in self.seen:
            self.keep.append(cj)
            self.seen[key] = len(self.defs)
            self.defs.append(None)
            self.defs[self.seen[key]] = {"j": self.jaxpr(cj.jaxpr, level0),
                                         "c": [self.value(c, level0) for c in cj.consts]}
        return self.seen[key]

    def jaxpr(self, j, level0):
        core = self.core
        if j.effects:
            raise W.Unsupported("a traced function with effects")
        num = {}
        for v in list(j.constvars) + list(j.invars):
            num[v] = len(num)

        def atom(a):
            if isinstance(a, core.Literal):
                return {"l": self.value(a.val, level0), "a": self.aval(a.aval)}
            return num[a]

        eqns = []
        for e in j.eqns:
            name = e.primitive.name
            if self.T["prims"].get(name) is not e.primitive:
                raise W.Unsupported(f"the primitive {name}")
            if e.effects:
                raise W.Unsupported(f"the primitive {name} with effects")
            ins = [atom(a) for a in e.invars]
            if name == "custom_jvp_call":
                params = self.custom_jvp(e, level0)
            else:
                params = {k: self.value(v, level0) for k, v in e.params.items()}
            outs = []
            for v in e.outvars:
                num[v] = len(num)
                outs.append(self.aval(v.aval, isinstance(v, core.DropVar)))
            eqns.append([name, ins, outs, params])
        return {"cv": [self.aval(v.aval) for v in j.constvars], "iv": [self.aval(v.aval) for v in j.invars],
                "eq": eqns, "ov": [atom(a) for a in j.outvars]}

    def custom_jvp(self, e, level0):
        p = e.params
        node = {"call_jaxpr": {"cj": self.closed(p["call_jaxpr"], False)}, "num_consts": int(p["num_consts"]),
                "symbolic_zeros": bool(p["symbolic_zeros"]), "jvp_jaxpr_thunk": {"th": None}}
        if level0:
            # the JVP rule, traced now for "every tangent present" (what a plain reverse pass asks for)
            try:
                jaxpr, consts, out_zeros = p["jvp_jaxpr_thunk"](*([False] * (len(e.invars) - p["num_consts"])))
            except W.Unsupported:
                raise
            except Exception as exc:  # noqa: BLE001 -- the rule's own JVP rule failing to trace
                raise W.Unsupported(f"a custom JVP rule that does not trace ({type(exc).__name__})") from None
            node["jvp_jaxpr_thunk"] = {"th": {"j": self.jaxpr(jaxpr, False),
                                              "c": [self.value(c, False) for c in consts],
                                              "oz": [bool(z) for z in out_zeros]}}
        return node

    def value(self, v, level0):
        core, T = self.core, self.T
        if v is None or type(v) is bool:
            return v
        if type(v) is int:
            return v
        if type(v) is float:
            return {"f": v.hex()}
        if type(v) is complex:
            return {"c": [v.real.hex(), v.imag.hex()]}
        if type(v) is str:
            return {"s": v}
        if type(v) is tuple:
            return {"t": [self.value(x, level0) for x in v]}
        if type(v) is list:
            return {"L": [self.value(x, level0) for x in v]}
        if type(v) is dict:
            if any(type(k) is not str for k in v):
                raise W.Unsupported("a traced parameter with a key that is not a string")
            return {"d": [[k, self.value(x, level0)] for k, x in v.items()]}
        if isinstance(v, np.dtype):
            return {"dt": _dtype_node(v)}
        if isinstance(v, np.generic):
            if v.dtype.name not in W.DTYPES:
                raise W.Unsupported(f"a numpy scalar of dtype {v.dtype}")
            return {"ns": v.dtype.name, "h": v.tobytes().hex()}
        if isinstance(v, core.ClosedJaxpr):
            return {"cj": self.closed(v, level0)}
        if isinstance(v, core.Tracer):
            raise W.Unsupported("a traced function that closes over a value of another trace")
        if type(v).__name__ == "UnspecifiedValue":
            return {"u": 1}
        for name, cls in T["classes"].items():
            if type(v) is cls:
                if name in _NAMED_TUPLES:
                    return {"nt": name, "v": [self.value(x, level0) for x in v]}
                return {"en": name, "n": v.name}
        if type(v).__name__ == "PRNGImpl" and type(getattr(v, "name", None)) is str:
            from jax._src import prng
            if prng.prngs.get(v.name) is not v:
                raise W.Unsupported("a random-bits implementation that jax does not register")
            return {"prng": v.name}
        import jax
        is_jax = isinstance(v, jax.Array)
        if isinstance(v, np.ndarray) or is_jax:
            a = np.asarray(v)
            if a.dtype.name not in W.DTYPES:
                raise W.Unsupported(f"a constant of dtype {a.dtype}")
            if not is_jax and a.size > 0 and 0 in a.strides:
                raise W.Unsupported("a broadcast numpy constant")
            self.blobs.append(np.ascontiguousarray(a))
            return {"a": len(self.blobs) - 1, "ad": a.dtype.name, "sh": [int(d) for d in a.shape], "x": int(is_jax)}
        raise W.Unsupported(f"a traced parameter of type {type(v).__name__}")


class Tracing:
    """Rule host: trace a function of the rule the way the loop's own differentiating trace would meet it.

    Inside the loop the rule's Python runs on the loop's tracers: each jitted function the rule calls (most of
    jax.numpy) is one call there, and jax differentiates it as one unit.  A jaxpr made the usual way has those
    calls inlined and is tidied afterwards, and replaying it gives the reverse pass another order of operations
    (the same mathematics, other rounding).  Here the calls the rule makes itself stay calls, and the function's
    own equations are kept as they were bound; functions traced below a call are jax's usual ones.
    """

    def __enter__(self):
        from jax._src import pjit
        from jax._src.interpreters import partial_eval as pe
        self.pe, self.prim, self.main, self.raw = pe, pjit.pjit_p, None, False
        self.saved = (pe.custom_staging_rules[self.prim], pe._const_folding_and_forwarding,
                      pe.JaxprStackFrame.to_jaxpr, pe.JaxprStackFrame.to_jaxpr2)
        staging, fold, to_jaxpr, to_jaxpr2 = self.saved
        me = self

        def keep_call(trace, *args, **params):
            if me.main is not None and trace.main is me.main:
                return trace.default_process_primitive(me.prim, args, params)
            return staging(trace, *args, **params)

        def fold_or_not(jaxpr, constvals):
            return (jaxpr, constvals) if me.raw else fold(jaxpr, constvals)

        def wrap(method):
            def finish(frame, *args, **kw):
                prev = me.raw
                me.raw = me.main is not None and any(f is frame for f in me.main.jaxpr_stack)
                try:
                    return method(frame, *args, **kw)
                finally:
                    me.raw = prev
            return finish

        pe.custom_staging_rules[self.prim] = keep_call
        pe._const_folding_and_forwarding = fold_or_not
        pe.JaxprStackFrame.to_jaxpr = wrap(to_jaxpr)
        pe.JaxprStackFrame.to_jaxpr2 = wrap(to_jaxpr2)
        return self

    def __exit__(self, *exc):
        pe = self.pe
        (pe.custom_staging_rules[self.prim], pe._const_folding_and_forwarding,
         pe.JaxprStackFrame.to_jaxpr, pe.JaxprStackFrame.to_jaxpr2) = self.saved
        self.main = None
        return False

    def trace(self, fn, *examples):
        """-> (ClosedJaxpr, tree of the results' shapes); encode() it before leaving the context."""
        import jax
        from jax._src import core

        def marked(*xs):
            self.main = core.find_top_trace(jax.tree_util.tree_leaves(xs)).main
            return fn(*xs)

        return jax.make_jaxpr(marked, return_shape=True)(*examples)


def encode(closed_jaxpr):
    """-> blobs: [the JSON document, array bytes...]; raises rule_wire.Unsupported."""
    blobs = [b""]
    enc = _Encoder(blobs)
    try:
        root = enc.closed(closed_jaxpr, True)
    except RecursionError:
        raise W.Unsupported("a traced function nested too deeply") from None
    blobs[0] = json.dumps({"defs": enc.defs, "root": root}, separators=(",", ":")).encode()
    if len(blobs[0]) > MAX_DOC_BYTES:
        raise W.Unsupported("a traced function over the size the hand-over carries")
    return blobs


# ---- reading (training loop) -----------------------------------------------------------------------

class _Decoder:
    def __init__(self, doc, blobs):
        from jax._src import core
        from jax._src import sharding_impls
        self.core, self.T, self.blobs = core, tables(), blobs
        self.unspecified = sharding_impls.UNSPECIFIED
        self.nodes = doc.get("defs")
        if not isinstance(self.nodes, list) or len(self.nodes) > MAX_DEFS:
            raise W.WireError("bad definitions")
        self.done = [None] * len(self.nodes)
        self.busy = set()
        self.stats = {"defs": len(self.nodes), "eqns": 0, "const_elems": 0, "custom_jvp": 0}

    def bad(self, what):
        return W.WireError("bad " + what)

    def aval(self, node):
        if not (isinstance(node, list) and len(node) == 4 and isinstance(node[0], list) and len(node[0]) <= 32
                and all(type(d) is int and d >= 0 for d in node[0]) and type(node[2]) is bool
                and type(node[3]) is bool):
            raise self.bad("type")
        return self.core.ShapedArray(tuple(node[0]), _dtype_of(node[1]), node[2]), node[3]

    def closed(self, idx, depth):
        if type(idx) is not int or not 0 <= idx < len(self.nodes) or idx in self.busy:
            raise self.bad("reference")
        if self.done[idx] is None:
            node = self.nodes[idx]
            if not isinstance(node, dict) or not isinstance(node.get("c"), list):
                raise self.bad("closed jaxpr")
            self.busy.add(idx)
            jaxpr = self.jaxpr(node.get("j"), depth + 1)
            consts = [self.value(c, depth + 1) for c in node["c"]]
            self.busy.discard(idx)
            if len(consts) != len(jaxpr.constvars):
                raise self.bad("constants")
            self.done[idx] = self.core.ClosedJaxpr(jaxpr, consts)
        return self.done[idx]

    def jaxpr(self, node, depth):
        core = self.core
        if depth > MAX_DEPTH or not isinstance(node, dict):
            raise self.bad("jaxpr")
        cv, iv, eq, ov = node.get("cv"), node.get("iv"), node.get("eq"), node.get("ov")
        if not all(isinstance(x, list) for x in (cv, iv, eq, ov)):
            raise self.bad("jaxpr")
        env = []

        def new(anode):
            aval, drop = self.aval(anode)
            v = core.DropVar(aval) if drop else core.Var("", aval)
            env.append(v)
            return v

        def atom(a):
            if type(a) is int:
                if not 0 <= a < len(env):
                    raise self.bad("variable")
                return env[a]
            if isinstance(a, dict) and "l" in a:
                val = self.value(a["l"], depth + 1)
                aval, _ = self.aval(a.get("a"))
                if type(val) in (bool, int, float, complex):
                    ok = aval.shape == () and aval.weak_type
                elif isinstance(val, (np.ndarray, np.generic)) or hasattr(val, "dtype"):
                    from jax import dtypes as jdt       # a 64-bit numpy literal is typed by jax as 32-bit
                    ok = tuple(np.shape(val)) == aval.shape and jdt.canonicalize_dtype(val.dtype) == aval.dtype
                else:
                    ok = False
                if not ok:
                    raise self.bad(f"literal ({type(val).__name__} for {aval.str_short()}, weak {aval.weak_type})")
                return core.Literal(val, aval)
            raise self.bad("atom")

        constvars = [new(a) for a in cv]
        invars = [new(a) for a in iv]
        eqns = []
        self.stats["eqns"] += len(eq)
        if self.stats["eqns"] > MAX_EQNS:
            raise W.Unsupported("a traced function over the size the hand-over carries")
        for e in eq:
            if not (isinstance(e, list) and len(e) == 4 and type(e[0]) is str and isinstance(e[1], list)
                    and isinstance(e[2], list) and isinstance(e[3], dict)):
                raise self.bad("equation")
            prim = self.T["prims"].get(e[0])
            if prim is None:
                raise W.Unsupported(f"the primitive {e[0][:40]}")
            ins = [atom(a) for a in e[1]]
            if e[0] == "custom_jvp_call":
                params = self.custom_jvp(e[3], depth)
            else:
                params = {}
                for k, v in e[3].items():
                    params[k] = self.value(v, depth + 1)
            outs = [new(a) for a in e[2]]
            eqns.append(core.new_jaxpr_eqn(ins, outs, prim, params, core.no_effects))
        return core.Jaxpr(constvars, invars, [atom(a) for a in ov], eqns)

    def custom_jvp(self, node, depth):
        call, th = node.get("call_jaxpr"), node.get("jvp_jaxpr_thunk")
        if not (isinstance(call, dict) and isinstance(th, dict) and "th" in th and type(node.get("num_consts")) is int
                and node["num_consts"] >= 0 and type(node.get("symbolic_zeros")) is bool and len(node) == 4):
            raise self.bad("custom JVP call")
        self.stats["custom_jvp"] += 1
        entry = None
        if th["th"] is not None:
            t = th["th"]
            if not (isinstance(t, dict) and isinstance(t.get("c"), list) and isinstance(t.get("oz"), list)
                    and all(type(z) is bool for z in t["oz"])):
                raise self.bad("JVP rule")
            jaxpr = self.jaxpr(t.get("j"), depth + 1)
            consts = [self.value(c, depth + 1) for c in t["c"]]
            if len(consts) != len(jaxpr.constvars):
                raise self.bad("JVP rule")
            entry = (jaxpr, consts, list(t["oz"]))

        def thunk(*zeros):
            if entry is None or any(zeros):
                raise NotCarried("a derivative through a custom JVP rule that the hand-over does not hold")
            return entry

        return {"call_jaxpr": self.value(call, depth + 1), "jvp_jaxpr_thunk": thunk,
                "num_consts": node["num_consts"], "symbolic_zeros": node["symbolic_zeros"]}

    def value(self, node, depth):
        if depth > MAX_DEPTH:
            raise self.bad("nesting")
        if node is None or type(node) is bool or type(node) is int:
            return node
        if not isinstance(node, dict) or len(node) == 0:
            raise self.bad("value")
        try:
            if "f" in node:
                return float.fromhex(node["f"])
            if "c" in node:
                return complex(float.fromhex(node["c"][0]), float.fromhex(node["c"][1]))
            if "s" in node:
                if type(node["s"]) is not str:
                    raise self.bad("string")
                return node["s"]
            if "t" in node or "L" in node:
                items = node.get("t", node.get("L"))
                if not isinstance(items, list):
                    raise self.bad("sequence")
                out = [self.value(x, depth + 1) for x in items]
                return tuple(out) if "t" in node else out
            if "d" in node:
                out = {}
                for k, x in node["d"]:
                    if type(k) is not str:
                        raise self.bad("key")
                    out[k] = self.value(x, depth + 1)
                return out
            if "dt" in node:
                return _dtype_of(node["dt"])
            if "ns" in node:
                dt = np.dtype(node["ns"]) if node["ns"] in W.DTYPES else None
                raw = bytes.fromhex(node["h"])
                if dt is None or len(raw) != dt.itemsize:
                    raise self.bad("numpy scalar")
                return np.frombuffer(raw, dtype=dt)[0]
            if "cj" in node:
                return self.closed(node["cj"], depth)
            if "u" in node:
                return self.unspecified
            if "prng" in node:
                from jax._src import prng
                impl = prng.prngs.get(node["prng"]) if type(node["prng"]) is str else None
                if impl is None:
                    raise self.bad("random-bits implementation")
                return impl
            if "nt" in node:
                cls = self.T["classes"].get(node["nt"]) if node["nt"] in _NAMED_TUPLES else None
                vals = node.get("v")
                if cls is None or not isinstance(vals, list) or len(vals) != len(cls._fields):
                    raise self.bad("named tuple")
                return cls(*[self.value(x, depth + 1) for x in vals])
            if "en" in node:
                cls = self.T["classes"].get(node["en"]) if node["en"] in _ENUMS else None
                if cls is None or type(node.get("n")) is not str or node["n"] not in cls.__members__:
                    raise self.bad("enum")
                return cls[node["n"]]
            if "a" in node:
                i, dt, sh = node["a"], node.get("ad"), node.get("sh")
                if type(i) is not int or not 1 <= i < len(self.blobs) or dt not in W.DTYPES \
                        or not isinstance(sh, list) or len(sh) > 32 or any(type(d) is not int or d < 0 for d in sh):
                    raise self.bad("array")
                dt = np.dtype(dt)
                n = 1
                for d in sh:
                    n *= d
                if n * dt.itemsize != len(self.blobs[i]):
                    raise self.bad("array bytes")
                self.stats["const_elems"] += n
                a = np.frombuffer(self.blobs[i], dtype=dt).reshape(sh)
                if node.get("x") == 1:
                    import jax.numpy as jnp
                    return jnp.asarray(a)
                return a
        except W.WireError:
            raise
        except (KeyError, IndexError, TypeError, ValueError):
            raise self.bad("value") from None
        raise self.bad("value")


def decode(blobs):
    """blobs as ``encode`` wrote them -> (ClosedJaxpr, stats).  Raises rule_wire.WireError / Unsupported."""
    if not blobs or len(blobs[0]) > MAX_DOC_BYTES:
        raise W.WireError("bad traced-function document")
    try:
        doc = json.loads(blobs[0])
    except ValueError:
        raise W.WireError("the traced-function document is not JSON") from None
    if not isinstance(doc, dict):
        raise W.WireError("bad traced-function document")
    dec = _Decoder(doc, blobs)
    try:
        closed = dec.closed(doc.get("root"), 0)
    except RecursionError:
        raise W.WireError("a traced function nested too deeply") from None
    dec.stats["doc_bytes"] = len(blobs[0])
    return closed, dec.stats
