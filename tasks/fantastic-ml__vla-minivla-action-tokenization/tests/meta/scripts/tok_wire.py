"""Wire format between a stage (tok_host.py) and the tokenizer process (tok_worker.py).

One message is an 8-byte prefix (header length, payload length), a JSON header and the raw
bytes of at most one array. Nothing is unpickled on either side: an array is rebuilt from
(dtype name, shape, bytes), the dtype taken from a fixed list and every size checked before
anything is allocated.
"""

import json
import os
import struct

import numpy as np

MAX_HEADER_BYTES = 1 << 20
MAX_PAYLOAD_BYTES = 1 << 24
# every numeric dtype: what the runtime's check of an encode result (check_codes) can accept
DTYPES = ("bool", "int8", "int16", "int32", "int64", "uint8", "uint16", "uint32", "uint64",
          "float16", "float32", "float64", "float128", "complex64", "complex128", "complex256")


class WireError(RuntimeError):
    """A malformed message."""


class PeerClosed(WireError):
    """The other end closed the pipe."""


def _read_exact(fd: int, n: int) -> bytes:
    parts, left = [], n
    while left:
        try:
            block = os.read(fd, min(left, 1 << 20))
        except InterruptedError:
            continue
        if not block:
            raise PeerClosed("the pipe was closed")
        parts.append(block)
        left -= len(block)
    return b"".join(parts)


def _write_all(fd: int, data: bytes) -> None:
    view = memoryview(data)
    while len(view):
        try:
            view = view[os.write(fd, view):]
        except InterruptedError:
            continue
        except (BrokenPipeError, ConnectionResetError) as exc:
            raise PeerClosed("the pipe was closed") from exc


def sendable(array) -> bool:
    return np.asarray(array).dtype.name in DTYPES


def send(fd: int, header: dict, array=None) -> None:
    header = dict(header)
    payload = b""
    if array is not None:
        a = np.asarray(array)
        if a.dtype.name not in DTYPES:
            raise WireError(f"an array of dtype {a.dtype} cannot be sent")
        header["array"] = {"dtype": a.dtype.name, "shape": [int(s) for s in a.shape]}
        payload = a.astype(a.dtype.newbyteorder("="), copy=False).tobytes()
    if len(payload) > MAX_PAYLOAD_BYTES:
        raise WireError(f"an array of {len(payload)} bytes cannot be sent")
    head = json.dumps(header).encode("utf-8")
    if len(head) > MAX_HEADER_BYTES:
        raise WireError(f"a header of {len(head)} bytes cannot be sent")
    _write_all(fd, struct.pack("<II", len(head), len(payload)) + head + payload)


def recv(fd: int):
    """(header dict, array or None). Raises PeerClosed at end of stream, WireError otherwise."""
    n_head, n_payload = struct.unpack("<II", _read_exact(fd, 8))
    if n_head > MAX_HEADER_BYTES or n_payload > MAX_PAYLOAD_BYTES:
        raise WireError(f"message sizes out of range ({n_head}, {n_payload})")
    try:
        header = json.loads(_read_exact(fd, n_head).decode("utf-8"))
    except ValueError as exc:
        raise WireError("the header is not JSON") from exc
    payload = _read_exact(fd, n_payload)
    if not isinstance(header, dict) or not isinstance(header.get("op"), str):
        raise WireError("the header is not a message")
    meta = header.pop("array", None)
    if meta is None:
        if n_payload:
            raise WireError("payload bytes without an array header")
        return header, None
    name = meta.get("dtype") if isinstance(meta, dict) else None
    shape = meta.get("shape") if isinstance(meta, dict) else None
    if name not in DTYPES or not isinstance(shape, list) or len(shape) > 8 or any(
            isinstance(s, bool) or not isinstance(s, int) or s < 0 for s in shape):
        raise WireError("bad array header")
    dtype = np.dtype(name)
    count = 1
    for s in shape:
        count *= s
    if count * dtype.itemsize != n_payload:
        raise WireError("array header and payload size disagree")
    return header, np.frombuffer(payload, dtype=dtype).reshape(shape).copy()
