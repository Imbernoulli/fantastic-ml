"""Stage the fixed trainer's package for scripts/train.sh: copy each file scripts/split_manifest.json
lists from the workspace into a directory of this side, after its SHA-256 has been compared with
the manifest's, and put the stand-in for the editable module in the editable file's place.  The
manifest holds the hashes meta/pristine_manifest.json has for the files under opd2/src/open_r1/,
without the editable file.

Standard library only (started with `python -I -S -B`).  Exit 0 with one line `SPLIT_STAGED files=N`;
any other end prints the reason on one line and exits 1 (the caller then trains the previous way).
"""
import argparse
import hashlib
import json
import os
import stat
import sys

MAX_BYTES = 16 << 20


def read_file(path):
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode) or st.st_size > MAX_BYTES:
            raise OSError("not a regular file of at most %d bytes" % MAX_BYTES)
        chunks = []
        while True:
            chunk = os.read(fd, 1 << 20)
            if not chunk:
                break
            chunks.append(chunk)
        return b"".join(chunks)
    finally:
        os.close(fd)


def write_file(path, data):
    os.makedirs(os.path.dirname(path), mode=0o700, exist_ok=True)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
    try:
        view = memoryview(data)
        while len(view):
            view = view[os.write(fd, view):]
    finally:
        os.close(fd)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--source", required=True)
    ap.add_argument("--dest", required=True)
    ap.add_argument("--stand-in", required=True)
    a = ap.parse_args()
    manifest = json.loads(read_file(a.manifest))
    files, stand_in = manifest["files"], manifest["stand_in"]
    names = sorted(files) + [stand_in]
    for rel in names:
        parts = rel.split("/")
        if not isinstance(rel, str) or rel.startswith("/") or any(p in ("", ".", "..") for p in parts):
            print("split staging: the manifest names a path outside the package: %r" % (rel,))
            return 1
    if stand_in in files:
        print("split staging: the manifest lists the editable file as a fixed file")
        return 1
    for rel in sorted(files):
        try:
            data = read_file(os.path.join(a.source, rel))
        except OSError as exc:
            print("split staging: fixed file %s cannot be read (%s)" % (rel, exc.strerror or exc))
            return 1
        if hashlib.sha256(data).hexdigest() != files[rel]:
            print("split staging: fixed file %s differs from the task's own" % rel)
            return 1
        write_file(os.path.join(a.dest, rel), data)
    write_file(os.path.join(a.dest, stand_in), read_file(a.stand_in))
    print("SPLIT_STAGED files=%d" % len(files))
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as exc:
        print("split staging: %s: %s" % (type(exc).__name__, " ".join(str(exc).split())[:300]))
        sys.exit(1)
