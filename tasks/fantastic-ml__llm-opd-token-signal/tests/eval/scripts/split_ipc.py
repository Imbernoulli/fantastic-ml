"""Message framing between the fixed trainer and the worker that runs the editable module.

One message is a JSON header followed by the raw bytes of the tensors the header lists.  Nothing
that crosses is executed or unpickled: the header is JSON, a tensor is (dtype name, shape, bytes).
Both ends use this file; the trainer's end treats every byte it reads as hostile data.
"""
import json
import os
import struct

import torch

MAX_HEADER = 64 << 20          # bytes of one JSON header
MAX_TENSOR = 16 << 30          # bytes of one tensor
MAX_TENSORS = 4096             # tensors of one message
MAX_DIMS = 16

DTYPES = {
    "bool": torch.bool, "uint8": torch.uint8, "int8": torch.int8, "int16": torch.int16,
    "int32": torch.int32, "int64": torch.int64, "float16": torch.float16,
    "bfloat16": torch.bfloat16, "float32": torch.float32, "float64": torch.float64,
}
DTYPE_NAMES = {v: k for k, v in DTYPES.items()}
ITEMSIZE = {"bool": 1, "uint8": 1, "int8": 1, "int16": 2, "int32": 4, "int64": 8,
            "float16": 2, "bfloat16": 2, "float32": 4, "float64": 8}


class WireError(Exception):
    """The stream ended, or what arrived is not a message of this protocol."""


class Uncrossable(Exception):
    """A value that this framing does not carry."""


def crossable(t):
    return (torch.is_tensor(t) and type(t) in (torch.Tensor, torch.nn.Parameter)
            and t.layout == torch.strided and not t.is_quantized and t.dtype in DTYPE_NAMES
            and t.dim() <= MAX_DIMS)


def tensor_bytes(t):
    """(meta, buffer) of a tensor: its values as they are, device and graph left behind."""
    if not crossable(t):
        raise Uncrossable("a %s of dtype %s, layout %s" % (
            type(t).__name__, getattr(t, "dtype", None), getattr(t, "layout", None)))
    c = t.detach()
    if c.is_conj() or c.is_neg():
        c = c.resolve_conj().resolve_neg()
    c = c.contiguous().cpu()
    name = DTYPE_NAMES[c.dtype]
    meta = {"dtype": name, "shape": list(c.shape)}
    if c.numel() == 0:
        return meta, b""
    raw = c.reshape(-1).view(torch.uint8)
    return meta, memoryview(raw.numpy())


def tensor_from(meta, buf, device=None):
    """A tensor from (meta, bytes); meta has been checked by read_message."""
    dtype = DTYPES[meta["dtype"]]
    shape = tuple(meta["shape"])
    if len(buf) == 0:
        t = torch.empty(shape, dtype=dtype)
    else:
        t = torch.frombuffer(buf, dtype=torch.uint8).view(dtype).reshape(shape)
    if device is not None and torch.device(device).type != "cpu":
        t = t.to(device)
    return t


def read_flags():
    """The numeric switches of this process that a call of the editable module can depend on."""
    probes = (
        ("threads", torch.get_num_threads),
        ("default_dtype", lambda: DTYPE_NAMES.get(torch.get_default_dtype())),
        ("matmul_precision", torch.get_float32_matmul_precision),
        ("tf32_matmul", lambda: bool(torch.backends.cuda.matmul.allow_tf32)),
        ("tf32_cudnn", lambda: bool(torch.backends.cudnn.allow_tf32)),
        ("cudnn_benchmark", lambda: bool(torch.backends.cudnn.benchmark)),
        ("cudnn_deterministic", lambda: bool(torch.backends.cudnn.deterministic)),
        ("deterministic", lambda: bool(torch.are_deterministic_algorithms_enabled())),
        ("deterministic_warn_only", lambda: bool(torch.is_deterministic_algorithms_warn_only_enabled())),
    )
    flags = {}
    for name, probe in probes:
        try:
            flags[name] = probe()
        except Exception:
            pass
    return flags


TOKENIZER_PROBE = "The answer is \\boxed{42}.\n<think> x^2 + 1 = 0 </think> \u4f60\u597d <|im_end|>"


def tokenizer_fingerprint(tok, full=True):
    """What two tokenizer objects must share to count as the same tokenizer (plain JSON data)."""
    import hashlib

    def plain(v):
        return v if v is None or isinstance(v, (bool, int, float, str)) else str(v)

    fp = {"class": type(tok).__name__, "len": len(tok)}
    for name in ("bos_token_id", "eos_token_id", "pad_token_id", "unk_token_id", "padding_side",
                 "truncation_side", "model_max_length", "vocab_size", "is_fast"):
        fp[name] = plain(getattr(tok, name, None))
    fp["special"] = json.dumps(getattr(tok, "special_tokens_map", None), sort_keys=True, default=str)
    fp["all_special_ids"] = [int(i) for i in getattr(tok, "all_special_ids", [])]
    fp["chat_template"] = hashlib.sha256(json.dumps(
        getattr(tok, "chat_template", None), sort_keys=True, default=str).encode("utf-8")).hexdigest()
    ids = [int(i) for i in tok(TOKENIZER_PROBE, add_special_tokens=False)["input_ids"]]
    fp["probe_ids"] = ids
    fp["probe_ids_special"] = [int(i) for i in tok(TOKENIZER_PROBE)["input_ids"]]
    fp["probe_text"] = tok.decode(ids, skip_special_tokens=False)
    if full:
        for name in ("get_vocab", "get_added_vocab"):
            h = hashlib.sha256()
            for token, idx in sorted(getattr(tok, name)().items(), key=lambda kv: (kv[1], kv[0])):
                h.update(("%s\t%d\n" % (token, idx)).encode("utf-8", "surrogatepass"))
            fp[name] = h.hexdigest()
    return json.loads(json.dumps(fp))


def _nbytes(meta):
    if not isinstance(meta, dict) or meta.get("dtype") not in ITEMSIZE:
        raise WireError("tensor entry without a known dtype")
    shape = meta.get("shape")
    if (not isinstance(shape, list) or len(shape) > MAX_DIMS
            or any(isinstance(d, bool) or not isinstance(d, int) or d < 0 for d in shape)):
        raise WireError("tensor entry with a malformed shape")
    n = ITEMSIZE[meta["dtype"]]
    for d in shape:
        n *= d
        if n > MAX_TENSOR:
            raise WireError("tensor entry above %d bytes" % MAX_TENSOR)
    return n


class Channel:
    """Two pipe ends.  `sent` / `received` count the bytes of this end."""

    def __init__(self, fd_in, fd_out):
        self.fd_in, self.fd_out = fd_in, fd_out
        self.sent = 0
        self.received = 0
        for fd in (fd_in, fd_out):
            try:
                import fcntl
                fcntl.fcntl(fd, 1031, 1 << 20)      # F_SETPIPE_SZ; the default size also works
            except Exception:
                pass

    def _write(self, data):
        view = memoryview(data).cast("B")
        while len(view):
            try:
                n = os.write(self.fd_out, view[: 1 << 20])
            except InterruptedError:
                continue
            except OSError as exc:
                raise WireError("write failed: %s" % exc)
            view = view[n:]
            self.sent += n

    def _read_into(self, buf):
        view = memoryview(buf)
        while len(view):
            try:
                n = os.readv(self.fd_in, [view[: 1 << 20]])
            except InterruptedError:
                continue
            except OSError as exc:
                raise WireError("read failed: %s" % exc)
            if n == 0:
                raise WireError("the other end closed the stream")
            view = view[n:]
            self.received += n

    def send(self, header, tensors=()):
        """header: JSON-able dict.  tensors: list of (meta, buffer) from tensor_bytes."""
        head = dict(header)
        head["_tensors"] = [m for m, _ in tensors]
        blob = json.dumps(head, separators=(",", ":"), allow_nan=True).encode("utf-8")
        if len(blob) > MAX_HEADER:
            raise Uncrossable("a message header of %d bytes" % len(blob))
        self._write(struct.pack(">Q", len(blob)))
        self._write(blob)
        for _, buf in tensors:
            if len(buf):
                self._write(buf)

    def recv(self):
        """(header, [buffers]) of the next message; sizes and shapes checked before any allocation."""
        raw = bytearray(8)
        self._read_into(raw)
        (n,) = struct.unpack(">Q", raw)
        if n > MAX_HEADER:
            raise WireError("header of %d bytes" % n)
        blob = bytearray(n)
        self._read_into(blob)
        try:
            head = json.loads(blob.decode("utf-8"))
        except (ValueError, UnicodeDecodeError) as exc:
            raise WireError("header is not JSON: %s" % exc)
        if not isinstance(head, dict):
            raise WireError("header is not an object")
        metas = head.get("_tensors")
        if not isinstance(metas, list) or len(metas) > MAX_TENSORS:
            raise WireError("header without a tensor list")
        bufs = []
        for meta in metas:
            size = _nbytes(meta)
            buf = bytearray(size)
            if size:
                self._read_into(buf)
            bufs.append(buf)
        return head, bufs

    def close(self):
        for fd in (self.fd_in, self.fd_out):
            try:
                os.close(fd)
            except OSError:
                pass
