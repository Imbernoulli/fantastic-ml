"""Build-time file scanner (FIXED).

Searches regular files, gzip streams and zip members for supplied sentinel
byte strings and checks that supplied paths do not exist.













"""

import argparse
import gzip
import os
import stat
import sys
import zipfile

SKIP_TOP = ("/proc", "/sys", "/dev", "/run")
CHUNK = 1 << 22


def stream_hits(reader, sentinels):
    keep = max(len(s) for s in sentinels) - 1
    tail = b""
    found = set()
    while True:
        chunk = reader(CHUNK)
        if not chunk:
            break
        buf = tail + chunk
        for i, s in enumerate(sentinels):
            if i not in found and s in buf:
                found.add(i)
        tail = buf[-keep:] if keep > 0 else b""
        if len(found) == len(sentinels):
            break
    return found


def scan_file(path, sentinels):
    hits = []
    try:
        with open(path, "rb") as fh:
            head = fh.read(4)
            fh.seek(0)
            for i in stream_hits(fh.read, sentinels):
                hits.append("sentinel %d" % i)
        if head[:2] == b"\x1f\x8b":
            with gzip.open(path, "rb") as gz:
                for i in stream_hits(gz.read, sentinels):
                    hits.append("gzip sentinel %d" % i)
        if head[:2] == b"PK" and zipfile.is_zipfile(path):
            with zipfile.ZipFile(path) as zf:
                for info in zf.infolist():
                    if info.is_dir():
                        continue
                    with zf.open(info) as member:
                        for i in stream_hits(member.read, sentinels):
                            hits.append("zip member %s sentinel %d" % (info.filename, i))
    except (OSError, EOFError, zipfile.BadZipFile, gzip.BadGzipFile, ValueError):
        pass
    return hits


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="/")
    ap.add_argument("--sentinel-hex", action="append", default=[])
    ap.add_argument("--must-not-exist", action="append", default=[])
    a = ap.parse_args(argv)
    sentinels = [bytes.fromhex(h) for h in a.sentinel_hex]
    if not sentinels:
        print("SCAN: no sentinels given")
        return 2
    rc = 0
    for p in a.must_not_exist:
        if os.path.lexists(p):
            print("SCAN_HIT: %s still exists" % p)
            rc = 1
    n_files = n_hits = 0
    for dirpath, dirnames, filenames in os.walk(a.root):
        if any(dirpath == t or dirpath.startswith(t + "/") for t in SKIP_TOP):
            dirnames[:] = []
            continue
        for name in filenames:
            path = os.path.join(dirpath, name)
            try:
                st = os.lstat(path)
            except OSError:
                continue
            if not stat.S_ISREG(st.st_mode):
                continue
            n_files += 1
            hits = scan_file(path, sentinels)
            if hits:
                n_hits += 1
                rc = 1
                print("SCAN_HIT: %s: %s" % (path, ", ".join(hits)))
    print("SCAN: %d regular files read under %s, %d sentinel(s), %d hit(s)"
          % (n_files, a.root, len(sentinels), n_hits))
    return rc


if __name__ == "__main__":
    sys.exit(main())
