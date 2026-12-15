"""Count the values a TorchScript archive file holds, from the bytes of the file alone.

Nothing of the file is loaded, unpickled or executed here. The zip container and the two pickles that carry the
tensors of a TorchScript module (``data.pkl``: its attributes; ``constants.pkl``: the tensors its code refers to)
are read as data, opcode by opcode. The count is every element of every tensor those two pickles build, of any
dtype; tensors that share a storage, an offset and an element count are counted once. For an archive whose tensors
are its parameters, its buffers and the constants of its forward graph this is the number
``eval_tracking.load_policy`` reports after loading it. A file can hold more than that count sees (a tensor kept as
a plain attribute or in a list, a constant no graph uses): those are counted here too.

``count_values`` answers ``(values, "")`` only when the bytes leave no second reading: the records tile the file
from its first byte to the central directory with nothing between them, every record is stored or deflated under a
known name, no code record defines ``__setstate__`` (state built while loading is not in the file), and the two
pickles use only the opcodes and constructors the exporter writes. Anything else answers ``(None, reason)``.

``measure`` adds two bounds on what such a file can hold beside the counted tensors, both read from the same bytes:
the elements of the storages its tensors are views of (a tensor can show a part of a larger storage, and the
archive's code can reach the rest), and the bytes of everything that is not a tensor storage (the pickles
themselves, the code, any other record): numbers kept outside tensors (a list of floats, literals in the code,
text) are in those bytes.
"""

from __future__ import annotations

import struct
import zlib

MAX_RECORDS = 1 << 16
MAX_PICKLE_BYTES = 64 << 20  # data.pkl / constants.pkl of the reference policies: under 100 kB
MAX_TEXT_BYTES = 64 << 20  # every record that is not a storage, together (code and pickles)
TENSOR_PICKLES = ("data.pkl", "constants.pkl")
STORAGE_DIRS = ("data/", "constants/", "traced_inputs/")
TENSOR_DIRS = ("data/", "constants/")  # where the storages of the two tensor pickles are
KNOWN_FILES = {"data.pkl", "constants.pkl", "traced_inputs.pkl", "version", "byteorder"}
KNOWN_DIRS = STORAGE_DIRS + ("code/", "extra/")
PASS_THROUGH = {  # constructors whose result holds no tensor of its own
    ("collections", "OrderedDict"), ("torch", "device"),
    ("torch.jit._pickle", "build_intlist"), ("torch.jit._pickle", "build_floatlist"),
    ("torch.jit._pickle", "build_doublelist"), ("torch.jit._pickle", "build_boollist"),
    ("torch.jit._pickle", "build_tensorlist"), ("torch.jit._pickle", "restore_type_tag"),
}


class Unclear(Exception):
    """The file is not in the plain layout: it cannot be counted without loading it."""


class _Global:
    def __init__(self, module: str, name: str):
        self.module, self.name = module, name

    def script_class(self) -> bool:
        parts = self.module.split(".")
        return parts[0] == "__torch__" and parts[1:3] != ["torch", "classes"]  # not a class bound from C++


class _Storage:
    def __init__(self, serial: int, key: str, elements: int):
        self.serial = serial  # one per storage the pickle reads: two readings of one key are two storages
        self.key, self.elements = key, elements  # the record it is read from, and how many elements it has


_OPAQUE = object()  # a list, a dict, an object, a tensor: nothing the count needs to look into again
_MARK = object()


def _plain(text: str) -> str:
    """A name read from the file, fit for a report line: letters, digits, dots and underscores only."""
    return "".join(c if c.isascii() and (c.isalnum() or c in "._") else "?" for c in text)[:60]


def _records(raw) -> dict[str, tuple[int, int, int, int]]:
    """{record name without the archive's folder: (offset of its bytes, their length, the record's length, zip
    method)} of a zip file whose records are stored or deflated and tile the file exactly."""
    n = len(raw)
    if n < 22 or raw[n - 22:n - 18] != b"PK\x05\x06":
        raise Unclear("the zip end record is not at the end of the file")
    disk, cd_disk, here, total, cd_size, cd_start, comment = struct.unpack("<HHHHIIH", raw[n - 18:n])
    cd_end = n - 22
    if n >= 98 and raw[n - 42:n - 38] == b"PK\x06\x07":
        _, at64, _ = struct.unpack("<IQI", raw[n - 38:n - 22])
        if at64 != n - 98 or raw[at64:at64 + 4] != b"PK\x06\x06":
            raise Unclear("the zip64 end record is not where its locator says")
        size64, _, _, disk64, cd_disk64, here64, total64, cd_size64, cd_start64 = struct.unpack(
            "<QHHIIQQQQ", raw[at64 + 4:at64 + 56])
        short = ((disk, 0xFFFF, disk64), (cd_disk, 0xFFFF, cd_disk64), (here, 0xFFFF, here64),
                 (total, 0xFFFF, total64), (cd_size, 0xFFFFFFFF, cd_size64), (cd_start, 0xFFFFFFFF, cd_start64))
        if size64 != 44 or any(value != full and value != marker for value, marker, full in short):
            raise Unclear("the two zip end records disagree")
        disk, cd_disk, here, total, cd_size, cd_start = disk64, cd_disk64, here64, total64, cd_size64, cd_start64
        cd_end = at64
    elif 0xFFFF in (here, total) or 0xFFFFFFFF in (cd_size, cd_start):
        raise Unclear("a zip64 file without its zip64 end record")
    if disk or cd_disk or comment or here != total or not 0 < total <= MAX_RECORDS or cd_start + cd_size != cd_end:
        raise Unclear("the zip end record does not describe one plain file")

    found: dict[str, tuple[int, int, int, int]] = {}
    folded: set[str] = set()
    root = None
    pos, at = cd_start, 0  # at: where the next record's local header must begin
    for _ in range(total):
        if pos + 46 > cd_end or raw[pos:pos + 4] != b"PK\x01\x02":
            raise Unclear("the zip directory is malformed")
        (_, _, flags, method, _, _, _, packed, size, name_len, extra_len, note_len, on_disk, _, _,
         local) = struct.unpack("<HHHHHHIIIHHHHHII", raw[pos + 4:pos + 46])
        name = bytes(raw[pos + 46:pos + 46 + name_len])
        pos += 46 + name_len + extra_len + note_len
        if (pos > cd_end or flags & ~0x0808 or method not in (0, 8) or (not method and packed != size) or on_disk
                or 0xFFFFFFFF in (packed, size, local)):
            raise Unclear("a record is not stored plainly")
        if local != at or local + 30 > cd_start or raw[local:local + 4] != b"PK\x03\x04":
            raise Unclear("the records do not follow each other without a gap")
        _, local_flags, local_method, _, _, _, local_packed, local_size, local_name_len, local_extra_len = (
            struct.unpack("<HHHHHIIIHH", raw[local + 4:local + 30]))
        start = local + 30 + local_name_len + local_extra_len
        at = start + packed
        if (local_flags != flags or local_method != method
                or bytes(raw[local + 30:local + 30 + local_name_len]) != name or at > cd_start):
            raise Unclear("a record's two headers disagree")
        if flags & 8:  # sizes after the bytes: a descriptor of 16 bytes (24 with 8-byte sizes)
            if raw[at:at + 4] != b"PK\x07\x08":
                raise Unclear("a record has no size descriptor")
            for width in (16, 24):
                if at + width == cd_start or raw[at + width:at + width + 4] == b"PK\x03\x04":
                    at += width
                    break
            else:
                raise Unclear("a record's size descriptor is malformed")
        elif local_packed != packed or local_size != size:
            raise Unclear("a record's two headers disagree")
        try:
            text = name.decode("ascii")
        except UnicodeDecodeError:
            raise Unclear("a record name is not ASCII") from None
        folder, sep, rest = text.partition("/")
        if root is None:
            root = folder
        if not sep or folder != root or not rest or rest.lower() in folded:
            raise Unclear("the records are not the files of one archive folder")
        folded.add(rest.lower())
        found[rest] = (start, packed, size, method)
    if pos != cd_end or at != cd_start:
        raise Unclear("the file holds bytes that belong to no record")
    return found


def _content(raw, record: tuple[int, int, int, int], limit: int) -> bytes:
    """The bytes of a record, at most ``limit`` of them."""
    start, packed, size, method = record
    if size > limit:
        raise Unclear("a code or pickle record is larger than any exported policy's")
    data = bytes(raw[start:start + packed])
    if not method:
        return data
    inflater = zlib.decompressobj(-15)
    out = inflater.decompress(data, size + 1)
    if len(out) != size or not inflater.eof or inflater.unused_data or inflater.unconsumed_tail:
        raise Unclear("a deflated record does not inflate to its stated length")
    return out


def _tensors(pkl: bytes, tag: str, storage_sizes: dict | None = None) -> set[tuple]:
    """(tag, storage, offset, elements) of every tensor a module pickle builds. ``storage_sizes`` (when given) gets
    {(tag, record key): elements} of every storage the pickle reads."""
    out: set[tuple] = set()
    stack: list = []
    memo: dict[int, object] = {}
    storages = 0
    i, n = 0, len(pkl)

    def take(count: int) -> bytes:
        nonlocal i
        if count < 0 or i + count > n:
            raise Unclear(f"{tag} is cut short")
        part = pkl[i:i + count]
        i += count
        return part

    def line() -> str:
        nonlocal i
        end = pkl.find(b"\n", i)
        if end < 0:
            raise Unclear(f"{tag} is cut short")
        text = pkl[i:end].decode("ascii", "replace")
        i = end + 1
        return text

    def pop():
        if not stack or stack[-1] is _MARK:
            raise Unclear(f"{tag} is malformed")
        return stack.pop()

    def pop_to_mark() -> list:
        for k in range(len(stack) - 1, -1, -1):
            if stack[k] is _MARK:
                items = stack[k + 1:]
                del stack[k:]
                return items
        raise Unclear(f"{tag} is malformed")

    while True:
        op = take(1)
        if op == b".":
            break
        if op == b"\x80":
            take(1)
        elif op == b"(":
            stack.append(_MARK)
        elif op == b")":
            stack.append(())
        elif op == b"t":
            stack.append(tuple(pop_to_mark()))
        elif op in (b"\x85", b"\x86", b"\x87"):
            width = op[0] - 0x84
            items = [pop() for _ in range(width)]
            stack.append(tuple(reversed(items)))
        elif op in (b"]", b"}"):
            stack.append(_OPAQUE)
        elif op == b"a":
            pop()
        elif op == b"s":
            pop()
            pop()
        elif op in (b"e", b"u"):
            pop_to_mark()
        elif op in (b"q", b"r"):
            index = take(1)[0] if op == b"q" else struct.unpack("<I", take(4))[0]
            if not stack or stack[-1] is _MARK:
                raise Unclear(f"{tag} is malformed")
            memo[index] = stack[-1]
        elif op in (b"h", b"j"):
            index = take(1)[0] if op == b"h" else struct.unpack("<I", take(4))[0]
            if index not in memo:
                raise Unclear(f"{tag} is malformed")
            stack.append(memo[index])
        elif op == b"c":
            module = line()
            stack.append(_Global(module, line()))
        elif op == b"X":
            stack.append(take(struct.unpack("<I", take(4))[0]).decode("utf-8", "replace"))
        elif op == b"J":
            stack.append(struct.unpack("<i", take(4))[0])
        elif op == b"K":
            stack.append(take(1)[0])
        elif op == b"M":
            stack.append(struct.unpack("<H", take(2))[0])
        elif op == b"\x8a":
            stack.append(int.from_bytes(take(take(1)[0]), "little", signed=True))
        elif op == b"G":
            take(8)
            stack.append(_OPAQUE)
        elif op == b"\x88":
            stack.append(True)
        elif op == b"\x89":
            stack.append(False)
        elif op == b"N":
            stack.append(None)
        elif op == b"Q":
            pid = pop()
            if not (isinstance(pid, tuple) and len(pid) == 5 and pid[0] == "storage" and isinstance(pid[1], _Global)
                    and pid[1].module == "torch" and pid[1].name.endswith("Storage")):
                raise Unclear(f"{tag} refers to something that is not a tensor storage")
            key, elements = pid[2], pid[4]
            if not isinstance(key, str) or type(elements) is not int or elements < 0:
                raise Unclear(f"{tag} refers to something that is not a tensor storage")
            stack.append(_Storage(storages, key, elements))
            storages += 1
            if storage_sizes is not None:
                storage_sizes[(tag, key)] = max(elements, storage_sizes.get((tag, key), 0))
        elif op == b"\x81":
            args, cls = pop(), pop()
            if not (isinstance(cls, _Global) and cls.script_class() and args == ()):
                raise Unclear(f"{tag} builds an object that is not a TorchScript module or class")
            stack.append(_OPAQUE)
        elif op == b"b":
            pop()
            if not stack or stack[-1] is not _OPAQUE:
                raise Unclear(f"{tag} is malformed")
        elif op == b"R":
            args, func = pop(), pop()
            if not isinstance(func, _Global) or not isinstance(args, tuple):
                raise Unclear(f"{tag} is malformed")
            if (func.module, func.name) == ("torch._utils", "_rebuild_tensor_v2"):
                if len(args) < 4 or not isinstance(args[0], _Storage) or not isinstance(args[2], tuple):
                    raise Unclear(f"{tag} builds a tensor in an unknown form")
                offset, elements = args[1], 1
                for dim in args[2]:
                    if type(dim) is not int or dim < 0:
                        raise Unclear(f"{tag} builds a tensor in an unknown form")
                    elements *= dim
                if type(offset) is not int or offset < 0:
                    raise Unclear(f"{tag} builds a tensor in an unknown form")
                out.add((tag, args[0].serial, offset, elements))
                stack.append(_OPAQUE)
            elif (func.module, func.name) in PASS_THROUGH or func.script_class():
                stack.append(_OPAQUE)
            else:
                raise Unclear(f"{tag} calls {_plain(func.module)}.{_plain(func.name)}")
        else:
            raise Unclear(f"{tag} uses a pickle opcode the exporter does not write")
    if i != n or len(stack) != 1 or stack[0] is _MARK:
        raise Unclear(f"{tag} is malformed")
    return out


def measure(raw) -> dict:
    """What the bytes of an archive file say about the values it can hold. ``raw``: the bytes of the file.

    ``values``         every element of every tensor its two pickles build (None: the file is not in the plain
                       layout, ``unclear`` says why)
    ``storage_values`` the elements of the storages those tensors are views of, each storage once (None with
                       ``values``). Equal to ``values`` when every tensor is the whole of a storage of its own, as
                       the exporter writes them; larger when a tensor shows a part of its storage
    ``other_bytes``    the inflated bytes of every record that is not one of those storages (None with ``values``)
    """
    out = {"values": None, "unclear": "", "storage_values": None, "other_bytes": None}
    try:
        view = memoryview(raw)
        records = _records(view)
        left = MAX_TEXT_BYTES
        other = 0
        for name, record in records.items():
            if name not in KNOWN_FILES and not name.startswith(KNOWN_DIRS) and not name.startswith("."):
                raise Unclear("the archive holds a record the exporter does not write")
            if name.startswith(STORAGE_DIRS):
                if not name.startswith(TENSOR_DIRS):
                    other += record[2]
                continue
            text = _content(view, record, left)
            left -= len(text)
            other += len(text)
            if b"__setstate__" in text:
                raise Unclear("the archive defines __setstate__: it builds state while loading")
        if "data.pkl" not in records:
            raise Unclear("the archive has no data.pkl")
        keys: set[tuple] = set()
        storages: dict = {}
        for name in TENSOR_PICKLES:
            if name in records:
                keys |= _tensors(_content(view, records[name], MAX_PICKLE_BYTES), name, storages)
        out.update(values=sum(key[-1] for key in keys), storage_values=sum(storages.values()), other_bytes=other)
    except Unclear as exc:
        out["unclear"] = str(exc)
    except Exception as exc:  # noqa: BLE001 - hostile bytes: whatever they break, the file is not countable
        out["unclear"] = f"the file could not be read as an archive ({type(exc).__name__})"
    return out


def count_values(raw) -> tuple[int | None, str]:
    """``(values, "")`` for an archive in the plain layout, ``(None, reason)`` for anything else (see the module
    text). ``raw``: the bytes of the file."""
    found = measure(raw)
    return found["values"], found["unclear"]
