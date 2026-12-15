"""FIXED message framing and value codec between the trainer (fm_path_train.py, trusted) and the
path worker (fm_path_worker.py, the process that holds the editable ProbabilityPath).

A message is a 4-byte big-endian length, a JSON header of that length, and the header's "oob"
buffers (raw tensor bytes) in order. Tensor data travels either in a memory region both processes
map (written by the sender, copied out by the reader before it looks at it) or, when it does not
fit there, in an "oob" buffer on the pipe. Nothing is ever unpickled. Values: None, bool, int,
float, str, tuple, list, dict, range, slice, torch.device, tensors (dtype, shape and device kept;
a subclass is marked), numpy arrays; every other object is left to the caller's hooks.
"""
from __future__ import annotations

import json
import mmap
import os
import struct

import numpy as np
import torch

MAX_HEADER = 8 << 20          # bytes of one JSON header
MAX_OOB = 1 << 30             # bytes of tensor data one message may carry on the pipe
SHM_BYTES = 64 << 20          # size of the shared region
MAX_DEPTH = 24                # nesting of one value
MAX_ITEMS = 1 << 20           # elements of all containers of one value
MAX_DIMS = 16

DTYPES = {str(d): d for d in (
    torch.float32, torch.float64, torch.float16, torch.bfloat16, torch.int64, torch.int32,
    torch.int16, torch.int8, torch.uint8, torch.bool, torch.complex64, torch.complex128)}


class ProtocolError(Exception):
    """The peer sent bytes that are not a message of this protocol."""


class Unsupported(Exception):
    """A value this protocol does not carry."""


def _memory_file():
    """A descriptor of an empty file that no path names: a memory file where the system gives one
    (os.memfd_create, or the C library's when this interpreter was built without it), else an
    unlinked temporary file."""
    if hasattr(os, "memfd_create"):
        return os.memfd_create("fm_path_ipc", 0)
    try:
        import ctypes
        call = ctypes.CDLL(None, use_errno=True).memfd_create
        call.argtypes, call.restype = [ctypes.c_char_p, ctypes.c_uint], ctypes.c_int
        fd = call(b"fm_path_ipc", 0)
        if fd >= 0:
            os.set_inheritable(fd, False)
            return fd
    except (OSError, AttributeError, ImportError):
        pass
    import tempfile
    with tempfile.TemporaryFile() as handle:
        return os.dup(handle.fileno())


def shared_region():
    """The shared region, SHM_BYTES of a file no path names: (fd, mmap)."""
    fd = _memory_file()
    os.ftruncate(fd, SHM_BYTES)
    return fd, mmap.mmap(fd, SHM_BYTES)


class Arena:
    """Where the tensor data of one outgoing message goes: the shared region first, then "oob"."""

    def __init__(self, shm):
        self.shm, self.cap, self.off = shm, (len(shm) if shm is not None else 0), 0
        self.oob, self.oob_bytes = [], 0

    def place(self, tensor):
        count = tensor.numel()
        size = count * tensor.element_size()
        if size == 0:
            return ["z", 0]
        start = (self.off + 63) & ~63
        if start + size <= self.cap:
            view = torch.frombuffer(self.shm, dtype=tensor.dtype, count=count, offset=start)
            view.view(tensor.shape).copy_(tensor)
            self.off = start + size
            return ["s", start]
        if self.oob_bytes + size > MAX_OOB:
            raise Unsupported(f"more than {MAX_OOB} bytes of tensor data in one message")
        buffer = bytearray(size)
        torch.frombuffer(buffer, dtype=tensor.dtype, count=count).view(tensor.shape).copy_(tensor)
        self.oob.append(buffer)
        self.oob_bytes += size
        return ["p", len(self.oob) - 1]


def _tensor_desc(tensor, arena):
    if tensor.layout != torch.strided or tensor.is_quantized or str(tensor.dtype) not in DTYPES:
        raise Unsupported(f"a tensor of layout {tensor.layout} / dtype {tensor.dtype}")
    if tensor.dim() > MAX_DIMS:
        raise Unsupported(f"a tensor of {tensor.dim()} dimensions")
    data = tensor.detach()
    if data.is_conj() or data.is_neg():
        data = data.resolve_conj().resolve_neg()
    return [str(tensor.dtype), list(tensor.shape), str(tensor.device), arena.place(data),
            type(tensor) is torch.Tensor]


class Encoder:
    """encode(value) -> JSON-able form; tensors are placed in the arena and listed in ``tensors``
    in the order met. ``hook(value, encoder, depth)`` encodes what this module does not."""

    def __init__(self, arena, hook):
        self.arena, self.hook, self.tensors, self.items = arena, hook, [], 0

    def encode(self, value, depth=0):
        kind = type(value)
        if value is None or kind is bool or kind is str:
            return value
        if kind is int:
            if value.bit_length() > 4096:
                raise Unsupported("an int of more than 4096 bits")
            return value
        if kind is float:
            return value
        if depth > MAX_DEPTH:
            raise Unsupported(f"a value nested deeper than {MAX_DEPTH}")
        if isinstance(value, torch.Tensor):
            try:
                desc = _tensor_desc(value, self.arena)
            except Unsupported:
                return self.hook(value, self, depth)
            self.tensors.append(value)
            return {"t": desc}
        if kind is tuple or kind is list:
            self._count(len(value))
            return {"u" if kind is tuple else "l": [self.encode(v, depth + 1) for v in value]}
        if kind is dict:
            self._count(len(value))
            return {"d": [[self.encode(k, depth + 1), self.encode(v, depth + 1)] for k, v in value.items()]}
        if kind is torch.device:
            return {"dev": str(value)}
        if kind is range:
            return {"r": [value.start, value.stop, value.step]}
        if kind is slice:
            return {"sl": [self.encode(v, depth + 1) for v in (value.start, value.stop, value.step)]}
        if kind is np.ndarray and value.dtype.kind in "biuf":
            tensor = torch.from_numpy(np.array(value, copy=True))
            return {"nd": _tensor_desc(tensor, self.arena)}
        return self.hook(value, self, depth)

    def _count(self, n):
        self.items += n
        if self.items > MAX_ITEMS:
            raise Unsupported(f"a value of more than {MAX_ITEMS} elements")


class Decoder:
    """decode(form) -> value. ``devices`` are the device strings a tensor may be placed on;
    ``hook(tag, form, decoder)`` decodes the tags this module does not know."""

    def __init__(self, shm, oob, devices, hook):
        self.shm, self.oob, self.devices, self.hook = shm, oob, devices, hook
        self.tensors, self.items = [], 0

    def tensor(self, desc):
        try:
            name, shape, device, (where, at), plain = desc
            dtype = DTYPES[name]
            shape = [int(s) for s in shape]
            at = int(at)
        except (TypeError, ValueError, KeyError) as exc:
            raise ProtocolError(f"malformed tensor description: {exc}") from None
        if len(shape) > MAX_DIMS or any(s < 0 for s in shape) or type(device) is not str \
                or device not in self.devices:
            raise ProtocolError("tensor description out of range")
        count = 1
        for s in shape:
            count *= s
        size = count * torch.empty((), dtype=dtype).element_size()
        if where == "z" or size == 0:
            if count:
                raise ProtocolError("tensor without data")
            out = torch.empty(shape, dtype=dtype, device=device)
        elif where == "s":
            if self.shm is None or at < 0 or at + size > len(self.shm):
                raise ProtocolError("tensor data outside the shared region")
            view = torch.frombuffer(self.shm, dtype=dtype, count=count, offset=at).view(shape)
            out = view.to(device) if device != "cpu" else view.clone()
        elif where == "p":
            if not 0 <= at < len(self.oob) or len(self.oob[at]) != size:
                raise ProtocolError("tensor data does not match its buffer")
            view = torch.frombuffer(self.oob[at], dtype=dtype, count=count).view(shape)
            out = view.to(device) if device != "cpu" else view
        else:
            raise ProtocolError("unknown tensor placement")
        return out, bool(plain)

    def decode(self, form, depth=0):
        if form is None or type(form) in (bool, int, float, str):
            return form
        if type(form) is not dict or len(form) != 1 or depth > MAX_DEPTH + 2:
            raise ProtocolError("malformed value")
        (tag, body), = form.items()
        if tag == "t":
            out, plain = self.tensor(body)
            if not plain:
                out = out.as_subclass(TensorSubclass)
            self.tensors.append(out)
            return out
        if tag in ("u", "l"):
            self._list(body)
            out = [self.decode(v, depth + 1) for v in body]
            return tuple(out) if tag == "u" else out
        if tag == "d":
            self._list(body)
            try:
                return {self.decode(k, depth + 1): self.decode(v, depth + 1) for k, v in body}
            except (TypeError, ValueError) as exc:
                raise ProtocolError(f"malformed dict: {exc}") from None
        if tag == "dev":
            if type(body) is not str or body not in self.devices:
                raise ProtocolError("device out of range")
            return torch.device(body)
        try:
            if tag == "r":
                return range(*[int(v) for v in body])
            if tag == "sl":
                return slice(*[self.decode(v, depth + 1) for v in body])
        except (TypeError, ValueError) as exc:
            raise ProtocolError(f"malformed {tag}: {exc}") from None
        if tag == "nd":
            out, _ = self.tensor(body)
            return out.cpu().numpy()
        return self.hook(tag, body, self)

    def _list(self, body):
        if type(body) is not list:
            raise ProtocolError("malformed container")
        self.items += len(body)
        if self.items > MAX_ITEMS:
            raise ProtocolError("value too large")


class TensorSubclass(torch.Tensor):
    """Stands for a tensor the other side holds as an instance of a torch.Tensor subclass."""


class Channel:
    """One end of the pipe pair plus the shared region."""

    def __init__(self, read_fd, write_fd, shm):
        self.r, self.w, self.shm = read_fd, write_fd, shm

    def send(self, header, oob=()):
        header = dict(header, oob=[len(b) for b in oob])
        body = json.dumps(header, separators=(",", ":")).encode("ascii")
        if len(body) > MAX_HEADER:
            raise Unsupported(f"a message header of {len(body)} bytes")
        self._write(struct.pack(">I", len(body)) + body)
        for buffer in oob:
            self._write(buffer)

    def recv(self):
        """The next message as (header, oob buffers); EOFError when the peer closed its end."""
        (size,) = struct.unpack(">I", self._read(4))
        if size > MAX_HEADER:
            raise ProtocolError(f"header of {size} bytes")
        try:
            header = json.loads(self._read(size))
        except ValueError as exc:
            raise ProtocolError(f"header is not JSON: {exc}") from None
        if type(header) is not dict:
            raise ProtocolError("header is not an object")
        sizes = header.get("oob", [])
        if type(sizes) is not list or any(type(s) is not int or s < 0 for s in sizes) or sum(sizes) > MAX_OOB:
            raise ProtocolError("oob sizes out of range")
        return header, [self._read(s) for s in sizes]

    def _write(self, data):
        view = memoryview(data)
        while len(view):
            view = view[os.write(self.w, view):]

    def _read(self, size):
        out = bytearray(size)
        view, got = memoryview(out), 0
        while got < size:
            n = os.readv(self.r, [view[got:]])
            if n == 0:
                raise EOFError("the peer closed the pipe")
            got += n
        return out
