"""Framed messages between the sampling host and the solver process.

One message is a 4-byte big-endian header length, a JSON header, then the raw bytes of the
tensors the header lists, in order. Nothing is pickled and nothing is evaluated on either side:
a value crosses as JSON (None, bool, int, float, str, list, tuple, dict) or as a tensor of a
listed dtype (a numpy scalar as its Python value, a numpy array as a tensor); any other object
crosses as a placeholder that only carries its type name, and a tensor that does not cross as
one that carries its kind and its shape.
The reader bounds the header, the number, rank and total size of the tensors before it
allocates anything; the writer refuses with Limit what the reader would not take. The largest
messages of the reference methods: per call, one batch of 128 x 3 x 64 x 64 float64 values
(12.6 MB); once per run, the model statistics a solver declares (`ems`: ten arrays of
251 x 4 x 64 x 64 float32, 165 MB).
From the sampling host to the solver process a tensor of SHM_MIN bytes or more does not go
through the pipe: the host writes it into a shared memory region (Region) at an offset the
header gives, and the solver process copies it out of the region as it reads the message, before
it answers; the host writes the region again only with its next message. Only the host's
messages use the region; the host never reads it. Without a region both sides use the pipe
for every tensor.
A reply of the sampling host to a call is not bounded in size (send / recv with bounded=False):
the solver process reads what the host evaluated for it, and a tensor the region has no room
for goes through the pipe.
"""
from __future__ import annotations

import contextlib
import json
import os
import struct
import time

import numpy as np
import torch

MAX_HEADER = 8 << 20          # bytes of JSON
MAX_TENSORS = 4096
MAX_RANK = 8
MAX_PAYLOAD = 1 << 30         # bytes of tensor data in one message
MAX_NODES = 200_000           # values in one packed structure
MAX_DEPTH = 12
SHM_SIZE = MAX_PAYLOAD        # bytes of the shared region (address space; a page exists once it is written)
SHM_MIN = 1 << 20             # bytes of a tensor from which it rides the region
SHM_ALIGN = 4096              # offsets in the region are multiples of this

_DTYPES = {
    "float16": torch.float16, "bfloat16": torch.bfloat16, "float32": torch.float32,
    "float64": torch.float64, "uint8": torch.uint8, "int8": torch.int8, "int16": torch.int16,
    "int32": torch.int32, "int64": torch.int64, "bool": torch.bool,
    "complex64": torch.complex64, "complex128": torch.complex128,
}
_NAMES = {v: k for k, v in _DTYPES.items()}


class ProtocolError(Exception):
    """The peer sent something that is not a message of this protocol."""


class Closed(ProtocolError):
    """The peer closed the channel."""


class Limit(ProtocolError):
    """A value, or a message, that this channel does not carry (kind, count or size)."""


class Opaque:
    """Stands for a value that does not cross the channel; carries its type name only, and for a
    tensor its shape."""

    def __init__(self, kind, shape=None):
        self.kind = str(kind)[:80]
        self.shape = shape

    def __repr__(self):
        return f"<{self.kind}>"


def _crosses(t) -> bool:
    return t.dtype in _NAMES and t.layout == torch.strided


def tensor_kind(t) -> str:
    return f"Tensor[{t.dtype}, {t.layout}]"


def uncarried(obj, _depth: int = 0):
    """The kind of the first tensor inside an unpacked value that did not cross (see pack), or None."""
    if isinstance(obj, Opaque):
        return obj.kind if obj.kind.startswith("Tensor[") else None
    if _depth > MAX_DEPTH + 1:
        return None
    if isinstance(obj, dict):
        obj = list(obj.keys()) + list(obj.values())
    if isinstance(obj, (list, tuple)):
        for v in obj:
            kind = uncarried(v, _depth + 1)
            if kind:
                return kind
    return None


def pack(obj, tensors: list, _depth: int = 0, _count=None, strict: bool = False):
    """obj -> a JSON-able description; tensors met on the way are appended to `tensors`.
    With strict, a tensor that does not cross is a Limit instead of a placeholder."""
    count = _count if _count is not None else [0]
    count[0] += 1
    if count[0] > MAX_NODES or _depth > MAX_DEPTH:
        raise Limit(f"a structure of more than {MAX_NODES} values or deeper than {MAX_DEPTH} levels")
    if isinstance(obj, np.generic):
        obj = obj.item()
    elif isinstance(obj, np.ndarray):
        try:
            obj = torch.as_tensor(obj)
        except Exception:  # noqa: BLE001 -- an array torch has no dtype for: its type name only
            return {"o": "ndarray"}
    if torch.is_tensor(obj):
        if not _crosses(obj):
            if strict:
                raise Limit(f"a {tensor_kind(obj)}")
            return {"c": [tensor_kind(obj), [int(s) for s in obj.shape]]}
        tensors.append(obj)
        return {"t": len(tensors) - 1}
    if obj is None or isinstance(obj, (bool, str)):
        return {"v": obj}
    if isinstance(obj, int):
        return {"v": int(obj)}
    if isinstance(obj, float):
        return {"v": float(obj)}
    if isinstance(obj, dict):
        return {"d": [[pack(k, tensors, _depth + 1, count, strict), pack(v, tensors, _depth + 1, count, strict)]
                      for k, v in obj.items()]}
    if isinstance(obj, tuple):
        return {"u": [pack(v, tensors, _depth + 1, count, strict) for v in obj]}
    if isinstance(obj, list):
        return {"l": [pack(v, tensors, _depth + 1, count, strict) for v in obj]}
    return {"o": type(obj).__name__}


def unpack(spec, tensors: list, device=None, _depth: int = 0):
    """The inverse of pack(); tensors are moved to `device` when one is given."""
    if not isinstance(spec, dict) or len(spec) != 1 or _depth > MAX_DEPTH + 1:
        raise ProtocolError("malformed value")
    (kind, val), = spec.items()
    if kind == "t":
        if not isinstance(val, int) or isinstance(val, bool) or not 0 <= val < len(tensors):
            raise ProtocolError("tensor index out of range")
        t = tensors[val]
        return t if device is None else t.to(device)
    if kind == "v":
        if val is None or isinstance(val, (bool, int, float, str)):
            return val
        raise ProtocolError("malformed scalar")
    if kind == "o":
        return Opaque(val)
    if kind in ("l", "u"):
        if not isinstance(val, list):
            raise ProtocolError("malformed sequence")
        items = [unpack(v, tensors, device, _depth + 1) for v in val]
        return items if kind == "l" else tuple(items)
    if kind == "d":
        if not isinstance(val, list):
            raise ProtocolError("malformed mapping")
        out = {}
        for pair in val:
            if not isinstance(pair, list) or len(pair) != 2:
                raise ProtocolError("malformed mapping entry")
            key = unpack(pair[0], tensors, device, _depth + 1)
            try:
                hash(key)
            except TypeError:
                key = Opaque(type(key).__name__)
            out[key] = unpack(pair[1], tensors, device, _depth + 1)
        return out
    if kind == "c":
        if (not isinstance(val, list) or len(val) != 2 or not isinstance(val[1], list) or len(val[1]) > 64
                or not all(isinstance(s, int) and not isinstance(s, bool) and 0 <= s < 1 << 63 for s in val[1])):
            raise ProtocolError("malformed placeholder")
        return Opaque(val[0], tuple(val[1]))
    raise ProtocolError("unknown value kind")


class Region:
    """A shared memory region of a fixed size: an anonymous file in memory (memfd) whose size is
    sealed, mapped by the sampling host, which creates it and writes tensors into it, and by the
    solver process, which is handed the descriptor and reads them. Nothing of the host depends on
    what the region holds after it wrote it."""

    why = ""            # after create() or attach() returned None: what was missing, in a few words

    def __init__(self, fd: int, buf, size: int):
        self.fd, self.buf, self.size = fd, buf, size

    @staticmethod
    def _memfd(why: list) -> int:
        """A new anonymous in-memory file that takes seals, close-on-exec; -1 where there is none. From
        os.memfd_create, or from the C library's memfd_create where this Python was built without it."""
        try:
            return os.memfd_create("taskrt_solver_channel", os.MFD_CLOEXEC | os.MFD_ALLOW_SEALING)
        except (AttributeError, OSError) as exc:
            why.append(f"os.memfd_create: {type(exc).__name__}")
        try:
            import ctypes
            fn = ctypes.CDLL(None, use_errno=True).memfd_create
            fn.argtypes, fn.restype = [ctypes.c_char_p, ctypes.c_uint], ctypes.c_int
            fd = fn(b"taskrt_solver_channel", 1 | 2)        # MFD_CLOEXEC | MFD_ALLOW_SEALING
            if fd < 0:
                why.append(f"memfd_create of the C library: errno {ctypes.get_errno()}")
            return fd
        except Exception as exc:  # noqa: BLE001 -- no such symbol, no ctypes
            why.append(f"memfd_create of the C library: {type(exc).__name__}")
            return -1

    @classmethod
    def create(cls, size: int = SHM_SIZE):
        """A new region, or None where this system gives none (the pipe then carries everything)."""
        why = []
        fd = cls._memfd(why)
        if fd < 0:
            cls.why = "; ".join(why)
            return None
        try:
            import fcntl
            import mmap
            os.ftruncate(fd, size)
            fcntl.fcntl(fd, 1033, 2 | 4 | 1)     # F_ADD_SEALS: F_SEAL_SHRINK | F_SEAL_GROW | F_SEAL_SEAL
            return cls(fd, mmap.mmap(fd, size), size)
        except (ImportError, OSError, ValueError) as exc:
            os.close(fd)
            cls.why = f"sizing, sealing or mapping it: {type(exc).__name__} (errno {getattr(exc, 'errno', None)})"
            return None

    @classmethod
    def attach(cls, fd: int, size: int):
        """The region behind an inherited descriptor, or None when it is not one of `size` bytes."""
        try:
            import mmap
            if size <= 0 or os.fstat(fd).st_size != size:
                cls.why = "the descriptor is not a file of the stated size"
                return None
            return cls(fd, mmap.mmap(fd, size), size)
        except (ImportError, OSError, ValueError) as exc:
            cls.why = f"mapping it: {type(exc).__name__} (errno {getattr(exc, 'errno', None)})"
            return None

    def close(self) -> None:
        self.buf = None                 # unmapped when the last tensor made on it is gone
        try:
            os.close(self.fd)
        except OSError:
            pass


def _place(shm, t, at: int) -> bool:
    """Copy tensor t into the region at byte offset `at`; False when it could not be put there."""
    try:
        dst = torch.frombuffer(shm.buf, dtype=t.dtype, count=t.numel(), offset=at).reshape(t.shape)
        dst.copy_(t.resolve_conj().resolve_neg())
        return True
    except Exception:  # noqa: BLE001 -- the pipe carries it
        return False


def _write_all(fd: int, data) -> None:
    view = memoryview(data).cast("B")
    while len(view):
        n = os.write(fd, view[: 1 << 24])
        view = view[n:]


def _read_exact(fd: int, n: int) -> bytearray:
    buf = bytearray(n)
    view = memoryview(buf)
    got = 0
    while got < n:
        k = os.readv(fd, [view[got:]])
        if k == 0:
            raise Closed("channel closed")
        got += k
    return buf


def send(fd: int, header: dict, tensors=(), shm=None, stats=None, bounded: bool = True) -> None:
    """With `shm` (a Region the reader has mapped) a tensor of SHM_MIN bytes or more is written into
    the region and the header gives its offset. `stats` (a dict) is given the seconds spent here and
    the bytes sent (send_s, send_bytes, shm_bytes). Without `bounded` (a reply of the sampling host)
    the message may hold more than MAX_PAYLOAD bytes of tensor data."""
    meta, chunks, total, top, moved = [], [], 0, 0, 0
    t0 = time.perf_counter()
    if len(tensors) > MAX_TENSORS:
        raise Limit(f"{len(tensors)} tensors in one message (at most {MAX_TENSORS})")
    for t in tensors:
        if not _crosses(t) or t.dim() > MAX_RANK:
            raise Limit(f"a {tensor_kind(t)} of rank {t.dim()}")
        total += t.numel() * t.element_size()
        if bounded and total > MAX_PAYLOAD:
            raise Limit(f"more than {MAX_PAYLOAD} bytes of tensor data in one message")
    for t in tensors:
        t = t.detach()
        nbytes = t.numel() * t.element_size()
        at = -(-top // SHM_ALIGN) * SHM_ALIGN
        if shm is not None and nbytes >= SHM_MIN and at + nbytes <= shm.size and _place(shm, t, at):
            meta.append([_NAMES[t.dtype], [int(s) for s in t.shape], at])
            top, moved = at + nbytes, moved + nbytes
            continue
        if t.device.type != "cpu":
            t = t.cpu()
        t = t.resolve_conj().resolve_neg().contiguous()
        meta.append([_NAMES[t.dtype], [int(s) for s in t.shape]])
        if t.numel():
            flat = t.reshape(-1)
            if flat.stride(0) != 1:         # one element with another stride: contiguous() returns it as it is
                flat = flat.new_empty(flat.shape).copy_(flat)
            chunks.append(flat.view(torch.uint8).numpy())
    head = json.dumps({"h": header, "T": meta}, separators=(",", ":")).encode()
    if len(head) > MAX_HEADER:
        raise Limit(f"a message header of more than {MAX_HEADER} bytes")
    _write_all(fd, struct.pack(">I", len(head)) + head)
    for c in chunks:
        _write_all(fd, c)
    if stats is not None:
        stats["send_s"] += time.perf_counter() - t0
        stats["send_bytes"] += total
        stats["shm_bytes"] += moved


def recv(fd: int, shm=None, device=None, stats=None, bounded: bool = True):
    """-> (header, [tensors]). Raises Closed at end of stream, ProtocolError otherwise. A tensor that
    came through the pipe is on the CPU. One the header places in the region `shm` (taken only when
    `shm` is given) is copied out of it here, to `device` when one is given, else to the CPU.
    `stats` (a dict) is given the seconds spent reading the tensors and their bytes (recv_s,
    recv_bytes). Without `bounded` (the solver process reading a reply of the sampling host) the
    tensors are not bounded in size."""
    (n,) = struct.unpack(">I", bytes(_read_exact(fd, 4)))
    if n > MAX_HEADER:
        raise ProtocolError("header too large")
    try:
        msg = json.loads(bytes(_read_exact(fd, n)).decode("utf-8"))
    except (ValueError, RecursionError) as exc:
        raise ProtocolError(f"unreadable header: {type(exc).__name__}") from None
    if not isinstance(msg, dict) or not isinstance(msg.get("h"), dict) or not isinstance(msg.get("T"), list):
        raise ProtocolError("malformed message")
    meta = msg["T"]
    if len(meta) > MAX_TENSORS:
        raise ProtocolError("too many tensors")
    plan, total = [], 0
    most = MAX_PAYLOAD if bounded else float("inf")
    t0 = time.perf_counter()
    for item in meta:
        if (not isinstance(item, list) or len(item) not in (2, 3) or item[0] not in _DTYPES
                or not isinstance(item[1], list) or len(item[1]) > MAX_RANK
                or not all(isinstance(s, int) and not isinstance(s, bool) and 0 <= s <= most
                           for s in item[1])):
            raise ProtocolError("malformed tensor description")
        dtype = _DTYPES[item[0]]
        numel = 1
        for s in item[1]:
            numel *= s
            if numel > most:
                raise ProtocolError("tensor too large")
        nbytes = numel * torch.empty(0, dtype=dtype).element_size()
        total += nbytes
        if total > most:
            raise ProtocolError("message too large")
        at = None
        if len(item) == 3:              # in the region, at this offset
            at = item[2]
            if (shm is None or not isinstance(at, int) or isinstance(at, bool) or nbytes == 0
                    or at % SHM_ALIGN or not 0 <= at <= shm.size - nbytes):
                raise ProtocolError("malformed tensor description")
        plan.append((dtype, tuple(item[1]), nbytes, numel, at))
    tensors = []
    for dtype, shape, nbytes, numel, at in plan:
        if at is not None:
            view = torch.frombuffer(shm.buf, dtype=dtype, count=numel, offset=at)
            tensors.append((view.clone() if device is None else view.to(device, copy=True)).reshape(shape))
            continue
        if nbytes == 0:
            tensors.append(torch.empty(shape, dtype=dtype))
            continue
        tensors.append(torch.frombuffer(_read_exact(fd, nbytes), dtype=dtype).reshape(shape))
    if stats is not None:
        stats["recv_s"] += time.perf_counter() - t0
        stats["recv_bytes"] += total
    return msg["h"], tensors


def widen_pipe(fd: int) -> None:
    """Ask for a 1 MiB pipe buffer (the default is 64 KiB); best effort."""
    try:
        import fcntl
        fcntl.fcntl(fd, 1031, 1 << 20)      # F_SETPIPE_SZ
    except (OSError, ValueError, ImportError):
        pass


# ---- process-wide torch settings ------------------------------------------------------------
# The editable module and the network used to share one process, so a setting the module changed
# also held where the network was evaluated and the latents were drawn. The solver process
# starts with the host's settings and reports its own with every message once they differ, and
# its autocast state with every message; the host makes both its own.

_FLOAT_DTYPES = {str(d): d for d in (torch.float16, torch.bfloat16, torch.float32, torch.float64)}
_PRECISIONS = ("highest", "high", "medium")
# the attention kernels torch may pick: (getter, setter) of torch.backends.cuda, those this build has
_SDP = [(g, s) for g, s in (("flash_sdp_enabled", "enable_flash_sdp"),
                            ("mem_efficient_sdp_enabled", "enable_mem_efficient_sdp"),
                            ("math_sdp_enabled", "enable_math_sdp"), ("cudnn_sdp_enabled", "enable_cudnn_sdp"))
        if hasattr(torch.backends.cuda, g) and hasattr(torch.backends.cuda, s)]
# the reduced-precision reductions of half-precision matrix products: the switches of
# torch.backends.cuda.matmul this build has
_REDUCED = [n for n in ("allow_fp16_reduced_precision_reduction", "allow_bf16_reduced_precision_reduction")
            if hasattr(torch.backends.cuda.matmul, n)]


def torch_settings() -> dict:
    cud = torch.backends.cudnn
    return {"default_dtype": str(torch.get_default_dtype()),
            "cudnn": [bool(cud.enabled), bool(cud.benchmark), bool(cud.deterministic), bool(cud.allow_tf32)],
            "matmul_tf32": bool(torch.backends.cuda.matmul.allow_tf32),
            "matmul_reduced": [bool(getattr(torch.backends.cuda.matmul, n)) for n in _REDUCED],
            "matmul_precision": str(torch.get_float32_matmul_precision()),
            "sdp": [bool(getattr(torch.backends.cuda, g)()) for g, _ in _SDP],
            "deterministic": [bool(torch.are_deterministic_algorithms_enabled()),
                              bool(torch.is_deterministic_algorithms_warn_only_enabled())]}


def apply_torch_settings(st) -> None:
    """Make this process's settings those of `st` (a torch_settings() of the peer). ProtocolError
    when `st` is not one, or names a value this build cannot take."""
    try:
        cudnn, det, sdp, red = st["cudnn"], st["deterministic"], st["sdp"], st["matmul_reduced"]
        if (set(st) != set(torch_settings()) or st["default_dtype"] not in _FLOAT_DTYPES
                or not isinstance(cudnn, list) or len(cudnn) != 4 or not isinstance(det, list) or len(det) != 2
                or not isinstance(sdp, list) or len(sdp) != len(_SDP)
                or not isinstance(red, list) or len(red) != len(_REDUCED)
                or not all(isinstance(v, bool) for v in cudnn + det + sdp + red + [st["matmul_tf32"]])
                or st["matmul_precision"] not in _PRECISIONS):
            raise ValueError("not a settings record")
        if st == torch_settings():
            return
        cud = torch.backends.cudnn
        torch.set_default_dtype(_FLOAT_DTYPES[st["default_dtype"]])
        cud.enabled, cud.benchmark, cud.deterministic, cud.allow_tf32 = cudnn
        torch.backends.cuda.matmul.allow_tf32 = st["matmul_tf32"]
        for name, on in zip(_REDUCED, red):
            setattr(torch.backends.cuda.matmul, name, on)
        torch.set_float32_matmul_precision(st["matmul_precision"])
        for (_, setter), on in zip(_SDP, sdp):
            getattr(torch.backends.cuda, setter)(on)
        torch.use_deterministic_algorithms(det[0], warn_only=det[1])
    except Exception as exc:  # noqa: BLE001
        raise ProtocolError(f"process-wide torch settings that cannot be taken over: "
                            f"{type(exc).__name__}: {clean_text(str(exc), 200)}") from None
    if torch_settings() != st:
        raise ProtocolError(f"process-wide torch settings that cannot be taken over: {clean_text(st, 300)}")


def autocast_on() -> list:
    """[[device type, dtype], ...] for the device types autocast is enabled for in this thread."""
    out = []
    for kind in ("cuda", "cpu"):
        try:
            on, dtype = torch.is_autocast_enabled(kind), torch.get_autocast_dtype(kind)
        except (TypeError, AttributeError):     # torch before the device-type argument
            if kind == "cuda":
                on, dtype = torch.is_autocast_enabled(), torch.get_autocast_gpu_dtype()
            else:
                on, dtype = torch.is_autocast_cpu_enabled(), torch.get_autocast_cpu_dtype()
        if on:
            out.append([kind, str(dtype)])
    return out


def check_autocast(spec) -> list:
    """An autocast_on() of the peer, checked ([] when it reported none)."""
    if spec is None:
        return []
    if (not isinstance(spec, list) or len(spec) > 2
            or not all(isinstance(e, list) and len(e) == 2 and e[0] in ("cuda", "cpu")
                       and e[1] in _FLOAT_DTYPES for e in spec)):
        raise ProtocolError("malformed autocast state")
    return spec


def enter_autocast(spec):
    """Enable autocast in this thread as `spec` (a check_autocast() result) says; -> the stack whose
    close() restores the state before. ProtocolError when this build does not end up in that state."""
    stack = contextlib.ExitStack()
    for kind, dtype in spec:
        stack.enter_context(torch.autocast(kind, dtype=_FLOAT_DTYPES[dtype]))
    if autocast_on() != spec:
        stack.close()
        raise ProtocolError(f"an autocast state that cannot be taken over: {clean_text(spec, 200)}")
    return stack


def clean_text(value, limit: int = 400) -> str:
    """Text from the peer, made safe to print on one line of a log."""
    text = value if isinstance(value, str) else repr(value)
    return "".join(ch if ch.isprintable() else " " for ch in text[:limit])
