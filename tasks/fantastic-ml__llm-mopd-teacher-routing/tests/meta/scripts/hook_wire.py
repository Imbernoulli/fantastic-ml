"""Wire format between the fixed trainer and the process that runs the editable module.

The fixed trainer of llm-mopd-teacher-routing runs in a process that never imports
`mopd_trl/custom_routing.py`.  In its copy of the package that file is `hook_proxy.py`, which
forwards every call of the editable module (`route`, `token_loss`, `token_features`,
`select_prompts`, `draft_decision`) over a unix stream socket to `hook_worker.py`, a process under
another uid that imports the editable module.  This file is the format both ends speak.  It holds
no pickle and evaluates nothing: a message is a JSON header plus raw tensor bytes.

    message   = MAGIC (8 bytes) | header length (8 bytes, big endian) | header JSON | payload
    header    = {"op": ..., "tree": <tree>, "bufs": [nbytes, ...], "where": "arena" | "inline", ...}
    <tree>    = a JSON scalar, or [tag, ...]:
                ["l", [..]] list   ["t", [..]] tuple   ["s", [..]] set   ["d", [[key, value], ..]] dict
                ["T", {dtype, shape, dev, i, rg}]      a tensor; its bytes are buffer i
                ["np", {dtype, shape, i}]              a numpy array; ["npi" | "npf" | "npb", value, dtype]
                ["dc", class name, [[field, value], ..]]   one of the interface's dataclasses
                ["tok"] the tokenizer   ["pool"] the prompt pool   (each side holds its own)
                ["o", type name]                       a value this format does not carry

Tensor bytes from the trainer to the worker lie in a memory file the trainer made and both ends map
(the "arena"; its descriptor crosses once, with SCM_RIGHTS); bytes from the worker to the trainer
follow the header on the socket.  The trainer's end reads what the worker sends as data: sizes are
checked against the header, bytes become tensors of the stated dtype and shape and nothing else.

The arguments of `token_features` (the log-probabilities of every model over the whole vocabulary,
about 1.5 GB a call, on the card) have two more ways to cross, because through the arena they
leave the card and come back to it on every call:

    "card"    a block of card memory the trainer's process allocates for this alone (CardBlock) and
              the worker's process maps; the trainer copies the tensors into it, card to card, and
              the module computes on the mapped block.  The trainer's process frees no block before
              it ends, and uses none for anything else
    "locked"  a memory file of its own, as the arena, whose pages both processes register with the
              CUDA runtime (page_lock), so that the two copies run at the card's transfer rate

Both go one way: the trainer's process writes, the worker's process reads (it can also write, and
nothing the trainer's process uses is ever read from there).  Which way a run uses is found before
either part starts, by two short processes of this file under two uids of their own (`--probe`, run
by hook_split.py), and does not change during the run.
"""
from __future__ import annotations

import array
import ctypes
import fcntl
import json
import math
import mmap
import os
import socket
import struct
import sys
import time

import torch

MAGIC = b"MOPDHK01"
HEADER_MAX = 64 << 20
_PREFIX = struct.Struct(">8sQ")

DTYPES = {str(d).replace("torch.", ""): d for d in (
    torch.bool, torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64,
    torch.float16, torch.bfloat16, torch.float32, torch.float64, torch.complex64, torch.complex128)}
NP_DTYPES = ("bool", "uint8", "int8", "int16", "int32", "int64", "uint16", "uint32", "uint64",
             "float16", "float32", "float64")
DATACLASSES = ("Support", "RoutingBatch", "LossContext", "DataInfo", "DraftView")


class WireError(Exception):
    """A message that is not in this format (or a peer that went away)."""


class Opaque:
    """Stands for a value the format does not carry; `kind` is its type's name."""

    def __init__(self, kind: str):
        self.kind = str(kind)[:80]

    def __repr__(self):
        return f"<{self.kind} object>"


# --------------------------------------------------------------------------- arena
class Arena:
    """A memory file the trainer writes tensor bytes into and the worker reads them from."""

    def __init__(self, size: int, fd: int | None = None):
        self.size = int(size)
        if fd is None:
            flags = getattr(os, "MFD_CLOEXEC", 1) | getattr(os, "MFD_ALLOW_SEALING", 2)
            self.fd = os.memfd_create("mopd-hook-arena", flags)
            os.ftruncate(self.fd, self.size)
            try:   # the other end can map and write it, but cannot change its size under this end
                fcntl.fcntl(self.fd, getattr(fcntl, "F_ADD_SEALS", 1033),
                            getattr(fcntl, "F_SEAL_SHRINK", 2) | getattr(fcntl, "F_SEAL_GROW", 4))
            except OSError:
                pass
        else:
            self.fd = fd
            if os.fstat(fd).st_size < self.size:
                raise WireError("arena smaller than announced")
        self.map = mmap.mmap(self.fd, self.size)
        self.u8 = torch.frombuffer(self.map, dtype=torch.uint8, count=self.size)
        self.locked = False

    def close(self):
        try:
            page_unlock(self)
        except Exception:  # noqa: BLE001
            pass
        try:
            del self.u8
            self.map.close()
        except Exception:  # noqa: BLE001
            pass
        try:
            os.close(self.fd)
        except OSError:
            pass


# --------------------------------------------------------------------------- card block
ALIGN = 64            # buffers lie in a card block at multiples of this many bytes
ROUND = 2 << 20       # a card block and a page-locked file are whole multiples of this many bytes


def round_up(n: int, to: int = ROUND) -> int:
    return (int(n) + to - 1) // to * to


class _Handle(ctypes.Structure):
    _fields_ = [("reserved", ctypes.c_char * 64)]


class _Span:
    """A stretch of card memory as the array interface torch reads: `size` bytes at `ptr`."""

    def __init__(self, ptr: int, size: int):
        self.__cuda_array_interface__ = {"shape": (int(size),), "typestr": "|u1", "data": (int(ptr), False),
                                         "version": 2}


class Driver:
    """The calls this file makes into the CUDA runtime the process's torch has loaded.  Each returns
    the runtime's status (0 is success); a failed call leaves no error behind for torch to find."""

    _rt = None

    @classmethod
    def rt(cls):
        if cls._rt is None:
            lib, last = None, None
            for name in ("libcudart.so.12", "libcudart.so.13", "libcudart.so.11.0"):
                try:
                    lib = ctypes.CDLL(name)
                    break
                except OSError as e:
                    last = e
            if lib is None:
                raise WireError(f"no CUDA runtime library ({last})")
            vp, sz, ui = ctypes.c_void_p, ctypes.c_size_t, ctypes.c_uint
            lib.cudaMalloc.argtypes = [ctypes.POINTER(vp), sz]
            lib.cudaFree.argtypes = [vp]
            lib.cudaIpcGetMemHandle.argtypes = [ctypes.POINTER(_Handle), vp]
            lib.cudaIpcOpenMemHandle.argtypes = [ctypes.POINTER(vp), _Handle, ui]
            lib.cudaIpcCloseMemHandle.argtypes = [vp]
            lib.cudaHostRegister.argtypes = [vp, sz, ui]
            lib.cudaHostUnregister.argtypes = [vp]
            lib.cudaGetDevice.argtypes = [ctypes.POINTER(ctypes.c_int)]
            lib.cudaGetLastError.argtypes = []
            for fn in (lib.cudaMalloc, lib.cudaFree, lib.cudaIpcGetMemHandle, lib.cudaIpcOpenMemHandle,
                       lib.cudaIpcCloseMemHandle, lib.cudaHostRegister, lib.cudaHostUnregister,
                       lib.cudaGetDevice, lib.cudaGetLastError):
                fn.restype = ctypes.c_int
            cls._rt = lib
        return cls._rt

    @classmethod
    def _failed(cls, what: str, rc: int):
        try:
            cls.rt().cudaGetLastError()      # reading it clears it
        except Exception:  # noqa: BLE001
            pass
        return WireError(f"{what} returned {rc}")

    @classmethod
    def on(cls, device):
        """Context: `device` is the current device of torch and of the runtime on this thread."""
        return _OnDevice(device)

    @classmethod
    def malloc(cls, size: int) -> int:
        p = ctypes.c_void_p()
        rc = cls.rt().cudaMalloc(ctypes.byref(p), int(size))
        if rc != 0 or not p.value:
            raise cls._failed(f"cudaMalloc({int(size)})", rc)
        return int(p.value)

    @classmethod
    def free(cls, ptr: int) -> None:
        cls.rt().cudaFree(ctypes.c_void_p(ptr))

    @classmethod
    def export(cls, ptr: int) -> bytes:
        h = _Handle()
        rc = cls.rt().cudaIpcGetMemHandle(ctypes.byref(h), ctypes.c_void_p(ptr))
        if rc != 0:
            raise cls._failed("cudaIpcGetMemHandle", rc)
        return ctypes.string_at(ctypes.byref(h), ctypes.sizeof(h))

    @classmethod
    def open(cls, handle: bytes) -> int:
        h = _Handle()
        if len(handle) != ctypes.sizeof(h):
            raise WireError("malformed card block handle")
        ctypes.memmove(ctypes.byref(h), handle, len(handle))
        p = ctypes.c_void_p()
        rc = cls.rt().cudaIpcOpenMemHandle(ctypes.byref(p), h, 1)   # 1: cudaIpcMemLazyEnablePeerAccess
        if rc != 0 or not p.value:
            raise cls._failed("cudaIpcOpenMemHandle", rc)
        return int(p.value)

    @classmethod
    def unmap(cls, ptr: int) -> None:
        cls.rt().cudaIpcCloseMemHandle(ctypes.c_void_p(ptr))

    @classmethod
    def register(cls, ptr: int, size: int) -> None:
        rc = cls.rt().cudaHostRegister(ctypes.c_void_p(ptr), int(size), 0)
        if rc != 0:
            raise cls._failed(f"cudaHostRegister({int(size)})", rc)

    @classmethod
    def unregister(cls, ptr: int) -> None:
        cls.rt().cudaHostUnregister(ctypes.c_void_p(ptr))

    @classmethod
    def span(cls, ptr: int, size: int, device):
        """-> (flat uint8 tensor over the `size` bytes of card memory at `ptr`, without a copy; the
        object its storage keeps alive: it is collected when the last tensor over that storage is)."""
        key = _Span(ptr, size)
        t = torch.as_tensor(key, device=device)
        if t.device != device or t.dtype != torch.uint8 or t.numel() != int(size) or t.data_ptr() != int(ptr):
            raise WireError("the card block did not become a tensor over its own memory")
        return t, key


class _OnDevice:
    def __init__(self, device):
        self.device = device
        self.ctx = torch.cuda.device(device)

    def __enter__(self):
        self.ctx.__enter__()
        try:
            cur = ctypes.c_int(-1)
            rc = Driver.rt().cudaGetDevice(ctypes.byref(cur))
            if rc != 0 or cur.value != self.device.index:
                raise WireError(f"the CUDA runtime library found is not the one torch uses "
                                f"(status {rc}, device {cur.value}, wanted {self.device.index})")
        except BaseException:
            self.ctx.__exit__(None, None, None)
            raise
        return self

    def __exit__(self, *exc):
        return self.ctx.__exit__(*exc)


def is_card(device) -> bool:
    return device is not None and device.type == "cuda"


def card_device(device) -> torch.device:
    """`device` as a card with its index."""
    d = torch.device(device) if not isinstance(device, torch.device) else device
    if d.type != "cuda":
        raise WireError(f"{d} is not a card")
    return torch.device("cuda", d.index if d.index is not None else torch.cuda.current_device())


def sync(device) -> None:
    """Everything this process has queued on the card has run when this returns."""
    torch.cuda.synchronize(device)


def probe_devices(cards: int) -> list:
    """The first `cards` cards this process sees."""
    if not torch.cuda.is_available():
        return []
    return [torch.device("cuda", k) for k in range(min(int(cards), torch.cuda.device_count()))]


class CardBlock:
    """Card memory outside torch's allocator: allocated and exported by the trainer's process
    (`create`), mapped by the worker's process (`open`).  `handle` is what crosses."""

    def __init__(self, ptr: int, size: int, device, owner: bool, handle: bytes = b""):
        self.ptr, self.size, self.device, self.owner, self.handle = int(ptr), int(size), device, owner, handle
        self.closed = False

    @classmethod
    def create(cls, size: int, device):
        device = card_device(device)
        with Driver.on(device):
            ptr = Driver.malloc(size)
            try:
                handle = Driver.export(ptr)
            except BaseException:
                Driver.free(ptr)
                raise
        return cls(ptr, size, device, True, handle)

    @classmethod
    def open(cls, handle: bytes, size: int, device):
        device = card_device(device)
        with Driver.on(device):
            ptr = Driver.open(handle)
        return cls(ptr, size, device, False, handle)

    def span(self):
        """-> (flat uint8 tensor over the block, the object that lives as long as its storage)."""
        with Driver.on(self.device):
            return Driver.span(self.ptr, self.size, self.device)

    def close(self) -> None:
        if self.closed:
            return
        self.closed = True
        with Driver.on(self.device):
            sync(self.device)
            (Driver.free if self.owner else Driver.unmap)(self.ptr)


def page_lock(arena, device) -> None:
    """Register the arena's pages with the CUDA runtime of this process, for `device`."""
    with Driver.on(card_device(device)):
        Driver.register(arena.u8.data_ptr(), arena.size)
    arena.locked = True


def page_unlock(arena) -> None:
    if getattr(arena, "locked", False):
        arena.locked = False
        Driver.unregister(arena.u8.data_ptr())


# --------------------------------------------------------------------------- sums
_M64 = (1 << 64) - 1
_SUM_STEP = 1 << 22


def tensor_sums(flat: torch.Tensor) -> list:
    """[bytes, sum, weighted sum] of a flat uint8 tensor, computed where the tensor lies: its bytes
    read as 8-byte words (a tail of fewer than 8 bytes as bytes), summed modulo 2**64, the second
    sum with the word (or byte) at position i weighted i + 1.  Two tensors with the same three
    numbers hold the same bytes, up to a coincidence of two 64-bit sums."""
    n = int(flat.numel())
    words = n // 8
    s1 = s2 = 0
    if words:
        body = flat[: words * 8]
        if body.storage_offset() % 8:
            body = body.clone()
        w = body.view(torch.int64)
        base = torch.arange(1, min(words, _SUM_STEP) + 1, dtype=torch.int64, device=flat.device)
        for a in range(0, words, _SUM_STEP):
            part = w[a: a + _SUM_STEP]
            ps = int(part.sum().item()) & _M64
            pw = int((part * base[: part.numel()]).sum().item()) & _M64
            s1 = (s1 + ps) & _M64
            s2 = (s2 + pw + a * ps) & _M64
    for j, b in enumerate(flat[words * 8:].tolist()):
        s1 = (s1 + b) & _M64
        s2 = (s2 + (words + j + 1) * b) & _M64
    return [n, s1, s2]


# --------------------------------------------------------------------------- encoding
def tensor_bytes(t: torch.Tensor) -> torch.Tensor:
    """The tensor's elements as a flat uint8 tensor on the tensor's own device."""
    t = t.detach()
    if t.layout != torch.strided:
        t = t.to_dense()
    if t.is_conj() or t.is_neg():
        t = t.resolve_conj().resolve_neg()
    return t.contiguous().reshape(-1).view(torch.uint8)


class Encoder:
    """Value -> (tree, list of flat uint8 tensors).  `special` maps id(obj) -> tree for the objects
    each side keeps its own copy of (the tokenizer, the prompt pool)."""

    def __init__(self, special=None, numpy_ok=False, dataclasses_ok=False):
        self.bufs: list = []
        self.special = special or {}
        self.numpy_ok = numpy_ok
        self.dataclasses_ok = dataclasses_ok
        self.leaves: list = []        # tensors that carry gradient, in order of appearance
        self.device = None            # the first accelerator device met
        self.opaque: list = []

    def enc(self, v, depth=0):
        if depth > 64:
            self.opaque.append("nesting deeper than 64")
            return ["o", "nesting"]
        if v is None or isinstance(v, (bool, str)):
            return v
        if type(v) is int:
            return v if -(1 << 63) <= v < (1 << 64) else ["big", str(v)]
        if type(v) is float:
            return v
        if id(v) in self.special:
            return self.special[id(v)]
        if torch.is_tensor(v):
            name = str(v.dtype).replace("torch.", "")
            if name not in DTYPES:
                self.opaque.append(f"tensor of dtype {name}")
                return ["o", f"Tensor[{name}]"]
            raw = tensor_bytes(v)
            if v.device.type != "cpu" and self.device is None:
                self.device = v.device
            meta = {"dtype": name, "shape": list(v.shape), "dev": str(v.device), "i": len(self.bufs)}
            if v.requires_grad:
                meta["rg"] = len(self.leaves)
                self.leaves.append(v)
            self.bufs.append(raw)
            return ["T", meta]
        if isinstance(v, list):
            return ["l", [self.enc(x, depth + 1) for x in v]]
        if isinstance(v, tuple) and not hasattr(v, "__dataclass_fields__"):
            # a subclass (a named tuple, an ordered dict below) arrives as the plain container
            return ["t", [self.enc(x, depth + 1) for x in v]]
        if type(v) in (set, frozenset):
            try:
                items = sorted(v)
            except TypeError:
                items = list(v)
            return ["s", [self.enc(x, depth + 1) for x in items]]
        if isinstance(v, dict):
            return ["d", [[self.enc(k, depth + 1), self.enc(x, depth + 1)] for k, x in v.items()]]
        if self.dataclasses_ok and type(v).__name__ in DATACLASSES and hasattr(v, "__dataclass_fields__"):
            return ["dc", type(v).__name__,
                    [[f, self.enc(getattr(v, f), depth + 1)] for f in v.__dataclass_fields__]]
        if self.numpy_ok:
            np = _numpy()
            if np is not None:
                if isinstance(v, np.bool_):
                    return ["npb", bool(v), "bool"]
                if isinstance(v, np.integer) and v.dtype.name in NP_DTYPES:
                    return ["npi", int(v), v.dtype.name]
                if isinstance(v, np.floating) and v.dtype.name in NP_DTYPES:
                    return ["npf", float(v), v.dtype.name]
                if isinstance(v, np.ndarray) and v.dtype.name in NP_DTYPES:
                    a = np.ascontiguousarray(v)
                    self.bufs.append(torch.frombuffer(bytearray(a.tobytes()), dtype=torch.uint8)
                                     if a.size else torch.zeros(0, dtype=torch.uint8))
                    # the array's own shape: ascontiguousarray makes a 0-d array one-dimensional
                    return ["np", {"dtype": a.dtype.name, "shape": list(v.shape), "i": len(self.bufs) - 1}]
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            # a subclass of int / float (numpy.float64 is one): carried by value
            return float(v) if isinstance(v, float) else int(v)
        self.opaque.append(type(v).__name__)
        return ["o", type(v).__name__]


def _numpy():
    try:
        import numpy
        return numpy
    except Exception:  # noqa: BLE001
        return None


# --------------------------------------------------------------------------- decoding
class Decoder:
    """(tree, buffer source) -> value.  `take(i, nbytes)` returns buffer i as a flat uint8 CPU tensor
    (a view; it is copied here).  `classes` maps a dataclass name to the class to build."""

    def __init__(self, take, sizes, device_of, special=None, classes=None, numpy_ok=False, leaves_ok=False,
                 direct=None, sums=None):
        # direct: a card; a tensor of that card is what `take` returns for it (a stretch of the mapped
        #         card block), not a copy of it
        # sums:   a list; [buffer index, bytes, sum, weighted sum] (tensor_sums) of every tensor
        #         built is appended to it, taken over the tensor as the call receives it
        self.direct = direct
        self.sums = sums
        self.sums_seconds = 0.0
        self.leaves_ok = leaves_ok
        self.take = take
        self.sizes = sizes
        self.device_of = device_of
        self.special = special or {}
        self.classes = classes or {}
        self.numpy_ok = numpy_ok
        self.leaves: dict = {}
        self.opaque: list = []
        self.used: set = set()

    def _buf(self, i, want):
        if type(i) is not int or not 0 <= i < len(self.sizes) or i in self.used:
            raise WireError("bad buffer index")
        if self.sizes[i] != want:
            raise WireError(f"buffer {i} holds {self.sizes[i]} bytes, its tensor needs {want}")
        self.used.add(i)
        return self.take(i, want)

    def dec(self, t, depth=0):
        if depth > 70:
            raise WireError("nesting too deep")
        if t is None or isinstance(t, (bool, int, float, str)):
            return t
        if not isinstance(t, list) or not t or not isinstance(t[0], str):
            raise WireError("malformed tree")
        tag = t[0]
        if tag == "T":
            m = t[1]
            dtype = DTYPES.get(m.get("dtype"))
            shape = m.get("shape")
            if dtype is None or not isinstance(shape, list) or len(shape) > 16 \
                    or not all(type(s) is int and 0 <= s < (1 << 40) for s in shape):
                raise WireError("malformed tensor header")
            n = math.prod(shape)
            item = torch.empty((), dtype=dtype).element_size()
            raw = self._buf(m.get("i"), n * item)
            dev = self.device_of(m.get("dev"))
            if n and self.direct is not None and dev == self.direct and raw.device == dev:
                flat = raw
            else:
                flat = torch.empty(n * item, dtype=torch.uint8, device=dev)
                if n:
                    flat.copy_(raw)
            if self.sums is not None:
                t_s = time.perf_counter()
                self.sums.append([m.get("i")] + tensor_sums(flat))
                self.sums_seconds += time.perf_counter() - t_s
            if dtype is torch.bool:
                out = (flat != 0).reshape(shape)
            else:
                out = flat.view(dtype).reshape(shape)
            if "rg" in m and self.leaves_ok and (out.is_floating_point() or out.is_complex()):
                # the tensor crossed with gradient: it is a leaf here, and what the call receives
                # is a copy in the graph (as inside the trainer, it is not a leaf to the callee)
                out.requires_grad_(True)
                self.leaves[int(m["rg"])] = out
                return out.clone()
            return out
        if tag == "l":
            return [self.dec(x, depth + 1) for x in t[1]]
        if tag == "t":
            return tuple(self.dec(x, depth + 1) for x in t[1])
        if tag == "s":
            return set(self.dec(x, depth + 1) for x in t[1])
        if tag == "d":
            out = {}
            for kv in t[1]:
                if not isinstance(kv, list) or len(kv) != 2:
                    raise WireError("malformed dict")
                k = self.dec(kv[0], depth + 1)
                try:
                    hash(k)
                except TypeError as e:
                    raise WireError("unhashable dict key") from e
                out[k] = self.dec(kv[1], depth + 1)
            return out
        if tag == "big":
            return int(t[1])
        if tag == "dc":
            cls = self.classes.get(t[1])
            if cls is None:
                raise WireError(f"no class for {t[1]!r}")
            return cls(**{str(f): self.dec(x, depth + 1) for f, x in t[2]})
        if tag in ("tok", "pool"):
            if tag not in self.special:
                raise WireError(f"no {tag} on this side")
            return self.special[tag]()
        if tag in ("npb", "npi", "npf", "np"):
            np = _numpy() if self.numpy_ok else None
            if np is None:
                self.opaque.append("numpy value")
                return Opaque("numpy")
            if tag == "np":
                m = t[1]
                name, shape = m.get("dtype"), m.get("shape")
                if name not in NP_DTYPES or not isinstance(shape, list) or len(shape) > 16 \
                        or not all(type(s) is int and 0 <= s < (1 << 40) for s in shape):
                    raise WireError("malformed array header")
                dt = np.dtype(name)
                n = math.prod(shape)
                raw = self._buf(m.get("i"), n * dt.itemsize)
                return np.frombuffer(bytes(raw.numpy().tobytes()), dtype=dt).reshape(shape).copy()
            if t[2] not in NP_DTYPES:
                raise WireError("malformed numpy scalar")
            if tag == "npb":
                return np.bool_(bool(t[1]))
            return np.dtype(t[2]).type(t[1])
        if tag == "o":
            self.opaque.append(str(t[1])[:80])
            return Opaque(t[1])
        raise WireError(f"unknown tag {tag!r}")


# --------------------------------------------------------------------------- socket
def send_message(sock, header: dict, payload=(), fds=()):
    """header JSON, then each item of `payload` (flat uint8 CPU tensors) byte for byte."""
    body = json.dumps(header, separators=(",", ":")).encode()
    head = _PREFIX.pack(MAGIC, len(body))
    if fds:
        sock.sendmsg([head], [(socket.SOL_SOCKET, socket.SCM_RIGHTS, array.array("i", list(fds)))])
    else:
        sock.sendall(head)
    sock.sendall(body)
    for p in payload:
        if p.numel():
            sock.sendall(memoryview(p.numpy()))


def _recv_exact(sock, n: int, into=None):
    buf = into if into is not None else bytearray(n)
    view = memoryview(buf)
    got = 0
    while got < n:
        k = sock.recv_into(view[got:], min(n - got, 1 << 24))
        if k == 0:
            raise WireError("the other end closed the connection")
        got += k
    return buf


def recv_header(sock, want_fds=False):
    """-> (header dict, [received descriptors]).  Descriptors are taken only where asked for."""
    fds: list = []
    if want_fds:
        fdsize = array.array("i").itemsize
        data, anc, _flags, _addr = sock.recvmsg(_PREFIX.size, socket.CMSG_LEN(4 * fdsize))
        for level, kind, cdata in anc:
            if level == socket.SOL_SOCKET and kind == socket.SCM_RIGHTS:
                a = array.array("i")
                a.frombytes(cdata[: len(cdata) - (len(cdata) % fdsize)])
                fds.extend(a)
        if not data:
            raise WireError("the other end closed the connection")
        head = bytearray(data)
        if len(head) < _PREFIX.size:
            rest = _recv_exact(sock, _PREFIX.size - len(head))
            head += rest
    else:
        head = _recv_exact(sock, _PREFIX.size)
    magic, n = _PREFIX.unpack(bytes(head))
    if magic != MAGIC or n > HEADER_MAX:
        raise WireError("not a message of this format")
    try:
        header = json.loads(bytes(_recv_exact(sock, n)).decode("utf-8"))
    except (ValueError, UnicodeDecodeError) as e:
        raise WireError("header is not JSON") from e
    if not isinstance(header, dict):
        raise WireError("header is not an object")
    return header, fds


def buffer_sizes(header) -> list:
    sizes = header.get("bufs", [])
    if not isinstance(sizes, list) or len(sizes) > 100000 \
            or not all(type(s) is int and 0 <= s < (1 << 46) for s in sizes):
        raise WireError("malformed buffer list")
    return sizes


def recv_inline(sock, sizes):
    """The payload that follows a header on the socket -> take(i, nbytes)."""
    total = sum(sizes)
    data = bytearray(total)
    if total:
        _recv_exact(sock, total, into=data)
    offs = [0]
    for s in sizes:
        offs.append(offs[-1] + s)
    whole = torch.frombuffer(data, dtype=torch.uint8, count=total) if total else torch.zeros(0, dtype=torch.uint8)
    return lambda i, n: whole[offs[i]: offs[i] + n]


# --------------------------------------------------------------------------- random state
def rng_get(device=None) -> dict:
    """The process's random state: torch (CPU, and the given accelerator device), `random`, numpy."""
    import random
    import sys
    out = {"tc": torch.get_rng_state()}
    if device is not None and device.type == "cuda":
        out["cu"] = torch.cuda.get_rng_state(device)
    st = random.getstate()
    out["py"] = [st[0], list(st[1]), st[2]]
    np = sys.modules.get("numpy")
    if np is not None:
        s = np.random.get_state()
        out["np"] = [s[0], [int(x) for x in s[1]], int(s[2]), int(s[3]), float(s[4])]
    return out


def rng_tree(state: dict, enc: Encoder):
    return {k: enc.enc(v) for k, v in state.items()}


def rng_set(tree, dec: Decoder, device=None):
    """Apply a random state that crossed.  Everything is checked for form before it is applied."""
    import random
    import sys
    if not isinstance(tree, dict):
        raise WireError("malformed random state")
    tc = dec.dec(tree.get("tc"))
    if not torch.is_tensor(tc) or tc.dtype != torch.uint8 or tc.shape != torch.get_rng_state().shape:
        raise WireError("malformed torch random state")
    cu = None
    if device is not None and device.type == "cuda" and tree.get("cu") is not None:
        cu = dec.dec(tree["cu"])
        if not torch.is_tensor(cu) or cu.dtype != torch.uint8 \
                or cu.shape != torch.cuda.get_rng_state(device).shape:
            raise WireError("malformed device random state")
    py = dec.dec(tree.get("py"))
    if not (isinstance(py, list) and len(py) == 3 and py[0] == 3 and isinstance(py[1], list) and len(py[1]) == 625
            and all(type(x) is int and 0 <= x < (1 << 32) for x in py[1]) and py[1][-1] <= 624
            and (py[2] is None or type(py[2]) is float)):
        raise WireError("malformed python random state")
    npst = dec.dec(tree.get("np"))
    np = sys.modules.get("numpy")
    if npst is not None:
        if not (isinstance(npst, list) and len(npst) == 5 and npst[0] == "MT19937" and isinstance(npst[1], list)
                and len(npst[1]) == 624 and all(type(x) is int and 0 <= x < (1 << 32) for x in npst[1])
                and type(npst[2]) is int and 0 <= npst[2] <= 624 and npst[3] in (0, 1)
                and isinstance(npst[4], (int, float))):
            raise WireError("malformed numpy random state")
    torch.set_rng_state(tc.cpu())
    if cu is not None:
        torch.cuda.set_rng_state(cu.cpu(), device)
    random.setstate((3, tuple(py[1]), py[2]))
    if npst is not None:
        if np is None:
            import numpy as np  # the other side drew from numpy: this side's state follows
        np.random.set_state((npst[0], np.array(npst[1], dtype=np.uint32), npst[2], npst[3], float(npst[4])))


# --------------------------------------------------------------------------- probe
PROBE_BYTES = 128 << 20


def _ms_per_mb(seconds: float, size: int) -> float:
    return round(seconds / (size / 1e6) * 1e3, 4)


def probe_export(sock, cards: int, size: int = PROBE_BYTES) -> dict:
    """The writing side of the probe.  For every card: random bytes on the card go to the other
    process through a card block, through a memory file, and through the same file page-locked on
    both sides; each way is "ok" when the other process read the bytes written (tensor_sums equal,
    for the card block also when computed on the mapped block itself), otherwise the reason."""
    out = {"cards": int(cards), "card": [], "locked": [], "file": [],
           "ms_per_mb": {"card": [], "locked": [], "file": []}}

    def ask(header, fds=()):
        send_message(sock, header, (), fds)
        reply, _ = recv_header(sock)
        return reply

    def judge(way, reply, want, t_here, both=False):
        ok = reply.get("ok") is True and reply.get("sums") == want \
            and (not both or reply.get("sums_direct") == want)
        if ok:
            t_there = reply.get("seconds")
            if type(t_there) in (int, float):
                out["ms_per_mb"][way].append(_ms_per_mb(t_here + float(t_there), size))
            return "ok"
        return str(reply.get("err") or "the bytes read are not the bytes written")[:300]

    devices = probe_devices(cards)
    for k in range(int(cards)):
        res = {"card": "not tried", "locked": "not tried", "file": "not tried"}
        try:
            if k >= len(devices):
                raise WireError("not there")
            device = devices[k]
            src = torch.randint(0, 256, (size,), dtype=torch.uint8, device=device)
            want = tensor_sums(src)
        except Exception as e:  # noqa: BLE001
            for way in res:
                out[way].append(f"no card {k}: {type(e).__name__}: {str(e)[:200]}")
            continue
        blk = None
        try:
            blk = CardBlock.create(size, device)
            u8, key = blk.span()
            t0 = time.perf_counter()
            u8.copy_(src)
            sync(device)
            t_here = time.perf_counter() - t0
            del u8, key
            res["card"] = judge("card", ask({"op": "card", "dev": k, "size": size, "handle": blk.handle.hex()}),
                                want, t_here, both=True)
        except (WireError, OSError) as e:
            res["card"] = f"{type(e).__name__}: {str(e)[:300]}"
            if isinstance(e, OSError):
                raise
        except Exception as e:  # noqa: BLE001
            res["card"] = f"{type(e).__name__}: {str(e)[:300]}"
        finally:
            if blk is not None:
                try:
                    blk.close()
                except Exception:  # noqa: BLE001
                    pass
        arena = None
        sent = False
        try:
            arena = Arena(round_up(size))
            t0 = time.perf_counter()
            arena.u8[:size].copy_(src)
            t_here = time.perf_counter() - t0
            sent = True
            res["file"] = judge("file", ask({"op": "file", "dev": k, "size": size, "arena": arena.size},
                                            (arena.fd,)), want, t_here)
            try:
                page_lock(arena, device)
                src2 = src.flip(0)
                want2 = tensor_sums(src2)
                t0 = time.perf_counter()
                arena.u8[:size].copy_(src2)
                t_here = time.perf_counter() - t0
                res["locked"] = judge("locked", ask({"op": "locked", "dev": k, "size": size}), want2, t_here)
            except WireError as e:
                res["locked"] = f"{type(e).__name__}: {str(e)[:300]}"
        except WireError as e:
            res["file"] = f"{type(e).__name__}: {str(e)[:300]}"
        except OSError:
            raise
        except Exception as e:  # noqa: BLE001
            if res["file"] == "not tried":
                res["file"] = f"{type(e).__name__}: {str(e)[:300]}"
            elif res["locked"] == "not tried":
                res["locked"] = f"{type(e).__name__}: {str(e)[:300]}"
        finally:
            if sent:
                try:
                    ask({"op": "file_close"})
                except WireError:
                    pass
            if arena is not None:
                arena.close()
        del src
        for way in res:
            out[way].append(res[way])
    try:
        ask({"op": "end"})
    except (WireError, OSError):
        pass
    return out


def probe_open(sock) -> None:
    """The reading side of the probe: answers each step of probe_export."""
    arena = None
    while True:
        try:
            header, fds = recv_header(sock, want_fds=True)
        except (WireError, OSError):
            return
        op = header.get("op")
        reply = {"ok": True}
        try:
            if op == "end":
                send_message(sock, reply)
                return
            if op == "file_close":
                if arena is not None:
                    arena.close()
                    arena = None
            else:
                k, size = int(header.get("dev", 0)), int(header.get("size", 0))
                devices = probe_devices(k + 1)
                if not 0 <= k < len(devices) or not 0 < size <= (1 << 34):
                    raise WireError("malformed probe step, or no such card here")
                device = devices[k]
                own = torch.empty(size, dtype=torch.uint8, device=device)
                if op == "card":
                    blk = CardBlock.open(bytes.fromhex(str(header.get("handle", ""))), size, device)
                    try:
                        u8, key = blk.span()
                        t0 = time.perf_counter()
                        own.copy_(u8)
                        sync(device)
                        reply["seconds"] = time.perf_counter() - t0
                        reply["sums_direct"] = tensor_sums(u8)
                        del u8, key
                    finally:
                        blk.close()
                elif op in ("file", "locked"):
                    if op == "file":
                        if arena is not None:
                            arena.close()
                            arena = None
                        if not fds:
                            raise WireError("no memory file came")
                        arena = Arena(int(header.get("arena", 0)), fd=fds[0])
                        fds = fds[1:]
                    elif arena is None:
                        raise WireError("no memory file is held")
                    else:
                        page_lock(arena, device)
                    t0 = time.perf_counter()
                    own.copy_(arena.u8[:size])
                    sync(device)
                    reply["seconds"] = time.perf_counter() - t0
                else:
                    raise WireError("unknown probe step")
                reply["sums"] = tensor_sums(own)
                del own
        except Exception as e:  # noqa: BLE001
            reply = {"ok": False, "err": f"{type(e).__name__}: {str(e)[:300]}"}
        for fd in fds:
            try:
                os.close(fd)
            except OSError:
                pass
        try:
            send_message(sock, reply)
        except OSError:
            return


def _probe_main(argv) -> int:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--probe", choices=("export", "open"), required=True)
    ap.add_argument("--fd", type=int, required=True)
    ap.add_argument("--cards", type=int, default=1)
    a = ap.parse_args(argv)
    sock = socket.socket(fileno=a.fd)
    sock.settimeout(120.0)
    if a.probe == "open":
        probe_open(sock)
        return 0
    t0 = time.time()
    try:
        out = probe_export(sock, a.cards)
    except Exception as e:  # noqa: BLE001
        out = {"cards": a.cards, "error": f"{type(e).__name__}: {str(e)[:300]}"}
    out["seconds"] = round(time.time() - t0, 1)
    print("PROBE " + json.dumps(out), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(_probe_main(sys.argv[1:]))
