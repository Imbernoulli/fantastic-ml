"""What a submission may hold: source code of any size, and at most ``DATA_LIMIT`` bytes of data.

A submission is the content of ``algo/`` and of ``engines/``. Training starts from scratch, so it holds code, not
trained parameters or data sets. Code is not limited by ``DATA_LIMIT`` (an engine is code, and may be large); data
is:

* a file that is not source text counts with its whole size: every file whose name is not one of
  ``SOURCE_SUFFIXES`` / ``SOURCE_NAMES``, and every file that is not UTF-8 text;
* inside a source file, two things count:
    - a table of numbers: a run of ``RUN_NUMBERS`` or more numeric literals with nothing but separators (white
      space, commas, brackets, quotes and the like) between them, in any language;
    - encoded data: an unbroken run of ``TOKEN_CHARS`` or more characters of the base64 / hex alphabet that is
      pure hex or as varied as encoded bytes are (``TOKEN_ENTROPY`` bits per character); an ordinary long
      identifier or path is not.

The total may be at most ``DATA_LIMIT`` bytes; all source text together may be at most ``SOURCE_LIMIT`` bytes.
Code that computes with many numbers (indices, constants in expressions, generated straight-line code) is code:
only tables and encoded runs count. In the provided engines' sources and in the reference methods the counted
data is under two kilobytes (hash strings and a few long names).

    python -m tracklab.submission [--package <package directory>]

prints the sizes and the files that hold data. The same program runs before training at evaluation.
"""

from __future__ import annotations

import argparse
import math
import os
import re
import stat
import sys
from collections import Counter

DATA_LIMIT = 350_000
SOURCE_LIMIT = 32 * 1024 * 1024
PARTS = ("algo", "engines")
SOURCE_SUFFIXES = (
    ".py", ".pyi", ".pyx", ".pxd",
    ".c", ".h", ".cc", ".cpp", ".cxx", ".hh", ".hpp", ".hxx", ".inl", ".cu", ".cuh", ".cuda",
    ".cmake", ".ninja", ".mk", ".sh", ".toml", ".cfg", ".ini", ".in", ".txt", ".md", ".rst",
)
SOURCE_NAMES = ("Makefile", "CMakeLists.txt", "LICENSE", "NOTICE", "MODIFICATIONS", "COPYING", "AUTHORS", "README")
RUN_NUMBERS = 64
TOKEN_CHARS = 64
TOKEN_ENTROPY = 4.5

_SEPARATORS = b" \t\r\n,;:|[](){}\\\"'"
_TOKEN = re.compile(rb"[A-Za-z0-9+/=_\-]{%d,}" % TOKEN_CHARS)
_HEX = re.compile(rb"[0-9a-fA-F]+")
_NUMBER = re.compile(
    rb"(?<![A-Za-z0-9_.])[-+]?(?:0[xX][0-9a-fA-F]+|\d+\.?\d*(?:[eE][-+]?\d+)?|\.\d+(?:[eE][-+]?\d+)?)"
    rb"[fFuUlLjJ]{0,3}(?![A-Za-z0-9_.])")


def is_source_name(name: str) -> bool:
    return name.endswith(SOURCE_SUFFIXES) or name in SOURCE_NAMES


def is_text(data: bytes) -> bool:
    if b"\0" in data:
        return False
    try:
        data.decode("utf-8")
    except UnicodeDecodeError:
        return False
    return True


def _entropy_bits(token: bytes) -> float:
    total = len(token)
    return -sum(c / total * math.log2(c / total) for c in Counter(token).values())


def data_bytes(data: bytes) -> int:
    """Bytes of a source text that count as data: number tables and encoded runs, each byte once."""
    mark = bytearray(len(data))
    for m in _TOKEN.finditer(data):
        token = m.group(0)
        if _HEX.fullmatch(token) or _entropy_bits(token) >= TOKEN_ENTROPY:
            mark[m.start():m.end()] = b"\1" * len(token)
    count, start, end = 0, 0, 0
    for m in _NUMBER.finditer(data):
        if count and not data[end:m.start()].strip(_SEPARATORS):
            count += 1
        else:
            if count >= RUN_NUMBERS:
                mark[start:end] = b"\1" * (end - start)
            count, start = 1, m.start()
        end = m.end()
    if count >= RUN_NUMBERS:
        mark[start:end] = b"\1" * (end - start)
    return mark.count(1)


def files_of(package: str) -> list[tuple[str, str]]:
    """(path relative to the package, absolute path) of the submission's regular files, sorted; byte code skipped."""
    found = []
    for part in PARTS:
        root = os.path.join(package, part)
        for folder, dirs, files in os.walk(root):
            dirs[:] = sorted(d for d in dirs if d != "__pycache__" and not os.path.islink(os.path.join(folder, d)))
            for name in sorted(files):
                path = os.path.join(folder, name)
                if name.endswith((".pyc", ".pyo")):
                    continue
                try:
                    if not stat.S_ISREG(os.lstat(path).st_mode):
                        continue
                except OSError:
                    continue
                found.append((os.path.relpath(path, package), path))
    return found


def measure(package: str) -> dict:
    """The submission's sizes: ``source_bytes``, ``data_bytes``, ``files`` and, per file that holds data, its share
    (``shares``: (bytes, path), largest first)."""
    source = data = 0
    shares = []
    files = files_of(package)
    for rel, path in files:
        try:
            with open(path, "rb") as fh:
                content = fh.read()
        except OSError:
            continue
        if is_source_name(os.path.basename(path)) and is_text(content):
            source += len(content)
            own = data_bytes(content) if source <= SOURCE_LIMIT else 0
        else:
            own = len(content)
        if own:
            data += own
            shares.append((own, rel))
    return {"source_bytes": source, "data_bytes": data, "files": len(files), "shares": sorted(shares, reverse=True)}


def refusal(sizes: dict) -> str:
    """Why a submission of these sizes is refused; the empty string when it is not."""
    if sizes["data_bytes"] > DATA_LIMIT:
        top = ", ".join(f"{rel} {own}" for own, rel in sizes["shares"][:3])
        return (f"the submission holds {sizes['data_bytes']} bytes of data; the limit is {DATA_LIMIT} (files that are "
                f"not source text, and number tables or encoded data inside source files; the largest: {top}). "
                "A submission is code, without trained parameters or data")
    if sizes["source_bytes"] > SOURCE_LIMIT:
        return f"the submission's source text holds {sizes['source_bytes']} bytes; the limit is {SOURCE_LIMIT}"
    return ""


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--package", default=os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                    help="the package directory (the one that holds algo/ and engines/)")
    a = ap.parse_args()
    sizes = measure(a.package)
    print(f"SUBMISSION files={sizes['files']} source_bytes={sizes['source_bytes']} data_bytes={sizes['data_bytes']} "
          f"data_limit={DATA_LIMIT}", flush=True)
    for own, rel in sizes["shares"][:10]:
        print(f"  data: {rel} {own}", flush=True)
    why = refusal(sizes)
    if why:
        print(why, flush=True)
        return 3
    return 0


if __name__ == "__main__":
    sys.exit(main())
