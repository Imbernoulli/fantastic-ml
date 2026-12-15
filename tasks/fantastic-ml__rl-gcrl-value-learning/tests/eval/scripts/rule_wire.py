"""Framing and tree codec of the hand-over between the training loop and the rule host.

One message = 4 bytes (big-endian length of the header) + a JSON header + the raw bytes of the arrays the
header lists under "blobs" (their sizes), in order.  Nothing is pickled and nothing received is executed:
the reader takes sizes, dtypes and shapes from the header, checks them against its own bounds and builds
numpy arrays from the bytes.

Trees: dict (string keys), list, tuple, None, python bool / int / float (kept as python scalars: jax traces
them as weakly typed), and arrays (numpy arrays, numpy scalars, jax arrays: sent as numpy arrays of the
same dtype and shape).  Anything else cannot cross (Unsupported).
"""
import json
import os
import struct

import numpy as np

MAX_HEADER_BYTES = 8 << 20
DTYPES = ("bool", "int8", "int16", "int32", "int64", "uint8", "uint16", "uint32", "uint64",
          "float16", "float32", "float64")


class WireError(Exception):
    """A message that breaks the framing or one of the reader's bounds."""


class WireClosed(Exception):
    """The other side closed the pipe."""


class Unsupported(Exception):
    """A value of a kind the codec does not carry."""


def _read_exact(fd, n):
    parts = []
    while n > 0:
        b = os.read(fd, min(n, 1 << 20))
        if not b:
            raise WireClosed("pipe closed")
        parts.append(b)
        n -= len(b)
    return b"".join(parts)


def _write_all(fd, data):
    mv = memoryview(data).cast("B")
    while len(mv):
        try:
            mv = mv[os.write(fd, mv):]
        except BrokenPipeError:
            raise WireClosed("pipe closed") from None


def send(fd, header, blobs=()):
    blobs = [memoryview(b).cast("B") for b in blobs]
    header = dict(header)
    header["blobs"] = [len(b) for b in blobs]
    h = json.dumps(header, separators=(",", ":")).encode()
    _write_all(fd, struct.pack(">I", len(h)) + h)
    for b in blobs:
        if len(b):
            _write_all(fd, b)


def recv(fd, max_payload):
    (n,) = struct.unpack(">I", _read_exact(fd, 4))
    if n > MAX_HEADER_BYTES:
        raise WireError(f"header of {n} bytes")
    try:
        header = json.loads(_read_exact(fd, n))
    except ValueError as exc:
        raise WireError(f"header is not JSON: {exc}") from None
    if not isinstance(header, dict):
        raise WireError("header is not an object")
    sizes = header.get("blobs", [])
    if not isinstance(sizes, list) or any(type(s) is not int or s < 0 for s in sizes):
        raise WireError("bad blob sizes")
    if sum(sizes) > max_payload:
        raise WireError(f"payload of {sum(sizes)} bytes over the bound {max_payload}")
    return header, [_read_exact(fd, s) for s in sizes]


# ---- trees of values ------------------------------------------------------------------------------

def encode_tree(tree, blobs):
    """JSON node of ``tree``; its arrays are appended to ``blobs``."""
    if tree is None:
        return {"t": "n"}
    if type(tree) is bool:
        return {"t": "p", "k": "b", "v": tree}
    if type(tree) is int:
        return {"t": "p", "k": "i", "v": str(tree)}
    if type(tree) is float:
        return {"t": "p", "k": "f", "v": tree.hex()}
    if isinstance(tree, dict):
        keys = list(tree.keys())
        if any(type(k) is not str for k in keys):
            raise Unsupported("a dict key that is not a string")
        return {"t": "d", "k": keys, "v": [encode_tree(tree[k], blobs) for k in keys]}
    if type(tree) is list:
        return {"t": "l", "v": [encode_tree(v, blobs) for v in tree]}
    if type(tree) is tuple:
        return {"t": "u", "v": [encode_tree(v, blobs) for v in tree]}
    if not (isinstance(tree, (np.ndarray, np.generic))
            or (hasattr(tree, "dtype") and hasattr(tree, "shape") and hasattr(tree, "__array__"))):
        raise Unsupported(f"a value of type {type(tree).__name__}")
    a = np.asarray(tree)
    if a.dtype.name not in DTYPES:
        raise Unsupported(f"an array of dtype {a.dtype}")
    shape = [int(d) for d in a.shape]       # before ascontiguousarray, which makes a 0-d array 1-d
    blobs.append(np.ascontiguousarray(a))
    return {"t": "a", "d": a.dtype.name, "s": shape}


def decode_tree(node, blobs, depth=0):
    """The tree of a node; ``blobs`` is an iterator over the received byte strings."""
    if depth > 64 or not isinstance(node, dict):
        raise WireError("bad tree node")
    t = node.get("t")
    if t == "n":
        return None
    if t == "p":
        k, v = node.get("k"), node.get("v")
        try:
            if k == "b" and type(v) is bool:
                return v
            if k == "i" and type(v) is str:
                return int(v)
            if k == "f" and type(v) is str:
                return float.fromhex(v)
        except ValueError:
            pass
        raise WireError("bad scalar node")
    if t == "d":
        keys, vals = node.get("k"), node.get("v")
        if not isinstance(keys, list) or not isinstance(vals, list) or len(keys) != len(vals) \
                or any(type(k) is not str for k in keys) or len(set(keys)) != len(keys):
            raise WireError("bad dict node")
        return {k: decode_tree(v, blobs, depth + 1) for k, v in zip(keys, vals)}
    if t in ("l", "u"):
        vals = node.get("v")
        if not isinstance(vals, list):
            raise WireError("bad sequence node")
        out = [decode_tree(v, blobs, depth + 1) for v in vals]
        return out if t == "l" else tuple(out)
    if t == "a":
        d, s = node.get("d"), node.get("s")
        if d not in DTYPES or not isinstance(s, list) or any(type(x) is not int or x < 0 for x in s) or len(s) > 32:
            raise WireError("bad array node")
        try:
            raw = next(blobs)
        except StopIteration:
            raise WireError("array without bytes") from None
        dt = np.dtype(d)
        n = 1
        for x in s:
            n *= x
        if n * dt.itemsize != len(raw):
            raise WireError(f"array of shape {s} {d} with {len(raw)} bytes")
        return np.frombuffer(raw, dtype=dt).reshape(s)
    raise WireError("bad tree node")


# ---- trees of abstract values (shape, dtype, weak type) for an export request ----------------------

def encode_spec(tree, leaf):
    """JSON node of a tree whose leaves ``leaf(x) -> (shape, dtype name, weak)`` describes."""
    if tree is None:
        return {"t": "n"}
    if isinstance(tree, dict):
        keys = list(tree.keys())
        if any(type(k) is not str for k in keys):
            raise Unsupported("a dict key that is not a string")
        return {"t": "d", "k": keys, "v": [encode_spec(tree[k], leaf) for k in keys]}
    if type(tree) is list:
        return {"t": "l", "v": [encode_spec(v, leaf) for v in tree]}
    if type(tree) is tuple:
        return {"t": "u", "v": [encode_spec(v, leaf) for v in tree]}
    shape, dtype, weak = leaf(tree)
    if str(dtype) not in DTYPES:
        raise Unsupported(f"a value of dtype {dtype}")
    return {"t": "s", "d": str(dtype), "s": [int(d) for d in shape], "w": bool(weak)}


def decode_spec(node):
    """Example values of a spec tree: zeros of each leaf's shape and dtype."""
    t = node["t"]
    if t == "n":
        return None
    if t == "d":
        return {k: decode_spec(v) for k, v in zip(node["k"], node["v"])}
    if t == "l":
        return [decode_spec(v) for v in node["v"]]
    if t == "u":
        return tuple(decode_spec(v) for v in node["v"])
    return np.zeros(node["s"], np.dtype(node["d"]))


def spec_has_weak(node):
    t = node["t"]
    if t == "n":
        return False
    if t == "s":
        return bool(node["w"])
    return any(spec_has_weak(v) for v in node["v"])


def check_spec(node, depth=0):
    """Raise WireError unless ``node`` is a well-formed spec tree (for a spec that was received)."""
    if depth > 64 or not isinstance(node, dict):
        raise WireError("bad spec node")
    t = node.get("t")
    if t == "n":
        return
    if t == "s":
        d, s = node.get("d"), node.get("s")
        if d not in DTYPES or not isinstance(s, list) or len(s) > 32 or any(type(x) is not int or x < 0 for x in s) \
                or type(node.get("w")) is not bool:
            raise WireError("bad spec leaf")
        return
    vals = node.get("v")
    if t not in ("d", "l", "u") or not isinstance(vals, list):
        raise WireError("bad spec node")
    if t == "d":
        keys = node.get("k")
        if not isinstance(keys, list) or len(keys) != len(vals) or any(type(k) is not str for k in keys) \
                or len(set(keys)) != len(keys):
            raise WireError("bad spec dict")
    for v in vals:
        check_spec(v, depth + 1)
