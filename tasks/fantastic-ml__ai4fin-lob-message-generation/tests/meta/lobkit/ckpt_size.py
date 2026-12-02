"""Model size of a fitted generator: every number fit() wrote under ckpt_dir (trusted reader, run by
the trial as root after fit, outside the submission's processes; nothing in ckpt_dir is executed).

Each regular file is read by what its bytes are, not by its name:
  * a torch checkpoint (torch.load with weights_only=True, memory-mapped when it is a zip archive):
    every element of every tensor in it (a storage shared by several tensors counts once), every
    Python number, and strings / bytes as ceil(length / 4);
  * a .npy array (header only): its elements; a .npz archive: the elements of every member;
  * a safetensors file (header only): the elements of every tensor;
  * a msgpack document (flax.serialization; arrays as extension objects; read by a pure-Python
    walk of the format): array elements, numbers, strings / bytes as ceil(length / 4);
  * a JSON document: every number, strings as ceil(UTF-8 length / 4);
  * anything else (compile caches, raw binary, text): ceil(size in bytes / 4).
A symbolic link counts as the bytes of its target path. MODEL_SIZE_CAP is the largest reference
method's count by this reader.
"""
from __future__ import annotations

import json
import math
import os
import struct
import zipfile

# the largest reference method's checkpoint by count() below (MarketGPT, its files as written)
MODEL_SIZE_CAP = 103_632_643

_NPY_MAGIC = b"\x93NUMPY"


def _quarters(n_bytes):
    return -(-int(n_bytes) // 4)


def _prod(shape):
    return int(math.prod(int(d) for d in shape))


def _npy_header_elements(fh):
    import numpy as np
    version = np.lib.format.read_magic(fh)
    if version == (1, 0):
        shape, _, _ = np.lib.format.read_array_header_1_0(fh)
    else:
        shape, _, _ = np.lib.format.read_array_header_2_0(fh)
    return _prod(shape)


def _count_obj(obj, storages, seen):
    """Numbers in a loaded object tree (torch / msgpack / json values)."""
    import torch
    n, todo = 0, [obj]
    while todo:
        o = todo.pop()
        if isinstance(o, torch.Tensor):
            try:
                st = o.untyped_storage()
                key = st.data_ptr()
                elems = max(o.numel(), st.nbytes() // max(1, o.element_size()))
            except Exception:   # sparse / nested: no single storage
                key, elems = ("id", id(o)), o.numel()
            if key == 0:
                key = ("id", id(o))
            storages[key] = max(storages.get(key, 0), int(elems))
        elif isinstance(o, bool) or o is None:
            continue
        elif isinstance(o, (int, float, complex)):
            n += 1
        elif isinstance(o, str):
            n += _quarters(len(o.encode("utf-8", "surrogatepass")))
        elif isinstance(o, (bytes, bytearray, memoryview)):
            n += _quarters(len(o))
        elif isinstance(o, dict):
            if id(o) in seen:
                continue
            seen.add(id(o))
            todo.extend(o.keys())
            todo.extend(o.values())
        elif isinstance(o, (list, tuple, set, frozenset)):
            if id(o) in seen:
                continue
            seen.add(id(o))
            todo.extend(o)
        elif hasattr(o, "shape") and hasattr(o, "dtype"):   # numpy array / scalar
            n += _prod(getattr(o, "shape", ()) or ())  or 1
        else:
            n += 1
    return n


def _torch_file(path, is_zip):
    import torch
    storages, seen = {}, set()
    import warnings
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            obj = torch.load(path, map_location="cpu", weights_only=True, mmap=is_zip)
    except Exception:
        return None
    n = _count_obj(obj, storages, seen)
    return n + sum(storages.values())


def _npz_file(path):
    try:
        zf = zipfile.ZipFile(path)
    except Exception:
        return None
    total = 0
    with zf:
        names = zf.namelist()
        if not names or not all(nm.endswith(".npy") for nm in names):
            return None
        for nm in names:
            try:
                with zf.open(nm) as fh:
                    total += _npy_header_elements(fh)
            except Exception:
                return None
    return total


def _safetensors_file(path, size):
    try:
        with open(path, "rb") as fh:
            (hlen,) = struct.unpack("<Q", fh.read(8))
            if not 2 <= hlen <= size - 8:
                return None
            header = json.loads(fh.read(hlen))
    except Exception:
        return None
    if not isinstance(header, dict):
        return None
    total = 0
    for k, v in header.items():
        if k == "__metadata__":
            total += _count_obj(v, {}, set())
            continue
        if not isinstance(v, dict) or "shape" not in v:
            return None
        total += _prod(v["shape"])
    return total


class _MsgpackError(ValueError):
    pass


def _msgpack_count(buf):
    """Numbers in one msgpack document occupying all of `buf` (a pure-Python walk of the format,
    so the count does not depend on the interpreter's packages): ints / floats 1 each, str / bin
    ceil(length / 4), an extension of type 1 (flax.serialization's ndarray: (shape, dtype, data))
    the product of its shape, types 2 / 3 (complex, numpy scalar) 1, any other extension
    ceil(length / 4)."""
    mv, pos, end, total = memoryview(buf), 0, len(buf), 0
    pending = 1                       # values still to read at this level
    stack = []
    u = struct.unpack_from

    def need(k):
        if pos + k > end:
            raise _MsgpackError("truncated")

    while True:
        while pending == 0:
            if not stack:
                if pos != end:
                    raise _MsgpackError("trailing data")
                return total
            pending = stack.pop()
        pending -= 1
        need(1)
        t = mv[pos]
        pos += 1
        if t <= 0x7F or t >= 0xE0:                  # fixint
            total += 1
        elif 0x80 <= t <= 0x8F or t in (0xDE, 0xDF):  # map
            if t <= 0x8F:
                n = t & 0x0F
            else:
                k = 2 if t == 0xDE else 4
                need(k)
                n = int.from_bytes(mv[pos:pos + k], "big")
                pos += k
            stack.append(pending)
            pending = 2 * n
        elif 0x90 <= t <= 0x9F or t in (0xDC, 0xDD):  # array
            if t <= 0x9F:
                n = t & 0x0F
            else:
                k = 2 if t == 0xDC else 4
                need(k)
                n = int.from_bytes(mv[pos:pos + k], "big")
                pos += k
            stack.append(pending)
            pending = n
        elif 0xA0 <= t <= 0xBF or t in (0xD9, 0xDA, 0xDB, 0xC4, 0xC5, 0xC6):  # str / bin
            if t <= 0xBF:
                n = t & 0x1F
            else:
                k = {0xD9: 1, 0xDA: 2, 0xDB: 4, 0xC4: 1, 0xC5: 2, 0xC6: 4}[t]
                need(k)
                n = int.from_bytes(mv[pos:pos + k], "big")
                pos += k
            need(n)
            pos += n
            total += _quarters(n)
        elif t == 0xC0 or t in (0xC2, 0xC3):        # nil, false, true
            pass
        elif t in (0xCA, 0xCB, 0xCC, 0xCD, 0xCE, 0xCF, 0xD0, 0xD1, 0xD2, 0xD3):  # float / int
            k = {0xCA: 4, 0xCB: 8, 0xCC: 1, 0xCD: 2, 0xCE: 4, 0xCF: 8, 0xD0: 1, 0xD1: 2, 0xD2: 4, 0xD3: 8}[t]
            need(k)
            pos += k
            total += 1
        elif t in (0xD4, 0xD5, 0xD6, 0xD7, 0xD8, 0xC7, 0xC8, 0xC9):  # ext
            if t >= 0xD4:
                n = {0xD4: 1, 0xD5: 2, 0xD6: 4, 0xD7: 8, 0xD8: 16}[t]
            else:
                k = {0xC7: 1, 0xC8: 2, 0xC9: 4}[t]
                need(k)
                n = int.from_bytes(mv[pos:pos + k], "big")
                pos += k
            need(1 + n)
            code = u("b", mv, pos)[0]
            data = mv[pos + 1:pos + 1 + n]
            pos += 1 + n
            if code == 1:
                total += _flax_array_elements(data, n)
            elif code in (2, 3):
                total += 1
            else:
                total += _quarters(n)
        else:
            raise _MsgpackError(f"byte 0x{t:02x}")


def _flax_array_elements(data, n):
    """flax ndarray extension: msgpack (shape, dtype name, buffer); its shape's product, or
    ceil(n / 4) when it is not that."""
    try:
        if data[0] != 0x93:
            raise _MsgpackError("not a 3-array")
        mv, pos = data, 1
        t = mv[pos]
        pos += 1
        if 0x90 <= t <= 0x9F:
            k = t & 0x0F
        elif t == 0xDC:
            k = int.from_bytes(mv[pos:pos + 2], "big")
            pos += 2
        else:
            raise _MsgpackError("shape not an array")
        prod = 1
        for _ in range(k):
            t = mv[pos]
            pos += 1
            if t <= 0x7F:
                d = t
            else:
                w = {0xCC: 1, 0xCD: 2, 0xCE: 4, 0xCF: 8}.get(t)
                if w is None:
                    raise _MsgpackError("dimension")
                d = int.from_bytes(mv[pos:pos + w], "big")
                pos += w
            prod *= d
        return prod
    except (IndexError, _MsgpackError):
        return _quarters(n)


def _msgpack_file(path, size):
    if not 0 < size <= (1 << 30):
        return None
    try:
        with open(path, "rb") as fh:
            return _msgpack_count(fh.read())
    except (_MsgpackError, ValueError, OSError, KeyError, IndexError, struct.error):
        return None


def _json_file(path, size):
    if size > (256 << 20):
        return None
    try:
        with open(path, "rb") as fh:
            obj = json.loads(fh.read().decode("utf-8"))
    except Exception:
        return None
    return _count_obj(obj, {}, set())


def count_file(path):
    """(numbers, how) for one file."""
    st = os.lstat(path)
    if os.path.islink(path):
        return _quarters(len(os.readlink(path))), "link"
    if not os.path.isfile(path):
        return 0, "other"
    size = st.st_size
    with open(path, "rb") as fh:
        head = fh.read(8)
    if head.startswith(_NPY_MAGIC):
        try:
            with open(path, "rb") as fh:
                return _npy_header_elements(fh), "npy"
        except Exception:
            pass
    if head.startswith(b"PK"):
        n = _torch_file(path, True)
        if n is not None:
            return n, "torch"
        n = _npz_file(path)
        if n is not None:
            return n, "npz"
    elif head[:1] == b"\x80":           # a pickle (legacy torch.save)
        n = _torch_file(path, False)
        if n is not None:
            return n, "torch"
    if len(head) == 8:
        n = _safetensors_file(path, size)
        if n is not None:
            return n, "safetensors"
    n = _json_file(path, size)
    if n is not None:
        return n, "json"
    n = _msgpack_file(path, size)
    if n is not None:
        return n, "msgpack"
    return _quarters(size), "bytes"


def count(ckpt_dir):
    """{"total": numbers, "by_kind": {...}, "largest": [(rel path, numbers, kind) x 10], "files": n}."""
    total, by_kind, rows = 0, {}, []
    for root, dirs, files in os.walk(ckpt_dir, followlinks=False):
        for nm in sorted(files) + sorted(d for d in dirs if os.path.islink(os.path.join(root, d))):
            p = os.path.join(root, nm)
            n, how = count_file(p)
            total += n
            by_kind[how] = by_kind.get(how, 0) + n
            rows.append((os.path.relpath(p, ckpt_dir), n, how))
    rows.sort(key=lambda r: -r[1])
    return {"total": total, "by_kind": by_kind, "largest": rows[:10], "files": len(rows)}
