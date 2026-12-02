"""Mark keeper: for every wall-clock mark, keep the policy archive that was in the hand-over directory at that instant.

    python -m tracklab.keeper --outbox DIR --keep DIR --marks 150,330,720

It runs beside the training process and uses only its own clock. The clock starts when the file ``START`` appears
in the hand-over directory; the training entry creates it immediately before it imports and calls the training
code. At each mark the newest complete archive ``policy_<n>.pt`` (largest n) is copied to
``<keep>/policy_mark<k>.pt``; only a regular file is copied. When the file ``END`` appears (training returned, failed
or was stopped), every mark that has not passed yet keeps the newest archive of that moment. ``<keep>/marks.json``
records what was kept: per mark the time the mark was taken (``taken_at_s``) and the time its copy was complete
(``copied_at_s``), both on the keeper's clock. The marks come from ``--marks`` or from a file (``--marks-file``).
"""

from __future__ import annotations

import argparse
import json
import os
import re
import stat
import sys
import time

POLL_S = 0.01
MAX_ARCHIVE_BYTES = 512 * 1024 * 1024
ARCHIVE_RE = re.compile(r"^policy_(\d{6})\.pt$")
EXIT_NO_START = 3


def newest_archives(outbox: str) -> list[tuple[int, str]]:
    """(n, path) of the complete archives in the hand-over directory, newest first."""
    found = []
    try:
        names = os.listdir(outbox)
    except OSError:
        return []
    for name in names:
        match = ARCHIVE_RE.match(name)
        if match:
            found.append((int(match.group(1)), os.path.join(outbox, name)))
    return sorted(found, reverse=True)


def keep_newest(outbox: str, dest: str) -> dict:
    """Copy the newest readable archive to ``dest``; {'archive': n, 'bytes': size} or {'archive': None}."""
    for n, path in newest_archives(outbox):
        try:
            # Non-blocking: opening a pipe put in place of an archive must not wait for a writer.
            fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
        except OSError:
            continue
        try:
            info = os.fstat(fd)
            if not stat.S_ISREG(info.st_mode) or info.st_size > MAX_ARCHIVE_BYTES:
                continue
            total = 0
            tmp = dest + ".part"
            with os.fdopen(os.dup(fd), "rb") as src, open(tmp, "wb") as out:
                while True:
                    chunk = src.read(1 << 22)
                    if not chunk:
                        break
                    total += len(chunk)
                    if total > MAX_ARCHIVE_BYTES:
                        break
                    out.write(chunk)
            if total == 0 or total > MAX_ARCHIVE_BYTES:
                os.remove(tmp)
                continue
            os.replace(tmp, dest)
            return {"archive": n, "bytes": total}
        except OSError:
            continue
        finally:
            os.close(fd)
    return {"archive": None}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--outbox", required=True, help="hand-over directory written by the training process")
    parser.add_argument("--keep", required=True, help="where the kept archives and marks.json go")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--marks", help="wall-clock marks in seconds, ascending, comma-separated")
    group.add_argument("--marks-file", help="a file holding the marks in the form of --marks")
    parser.add_argument("--start-timeout", type=float, default=3600.0, help="seconds to wait for START")
    args = parser.parse_args()
    if args.marks_file:
        with open(args.marks_file) as fh:
            args.marks = fh.read().strip()
    marks = [float(x) for x in args.marks.split(",")]
    os.makedirs(args.keep, exist_ok=True)
    start_file = os.path.join(args.outbox, "START")
    end_file = os.path.join(args.outbox, "END")
    record: dict = {"marks_s": marks, "started": False, "ended_at_s": None, "kept": []}

    def write_record() -> None:
        tmp = os.path.join(args.keep, "marks.json.part")
        with open(tmp, "w") as fh:
            json.dump(record, fh, indent=1)
        os.replace(tmp, os.path.join(args.keep, "marks.json"))

    waited_from = time.monotonic()
    while not os.path.lexists(start_file):
        if os.path.lexists(end_file) or time.monotonic() - waited_from > args.start_timeout:
            record["error"] = "the training code was never started"
            write_record()
            return EXIT_NO_START
        time.sleep(POLL_S)
    t0 = time.monotonic()
    record["started"] = True
    record["start_wait_s"] = round(t0 - waited_from, 2)
    write_record()

    ended = False
    for k, mark in enumerate(marks):
        while not ended:
            now = time.monotonic() - t0
            if now >= mark:
                break
            if os.path.lexists(end_file):
                ended = True
                record["ended_at_s"] = round(now, 3)
                break
            time.sleep(min(POLL_S, mark - now))
        at = time.monotonic() - t0
        entry = {"mark": k, "mark_s": mark, "taken_at_s": round(at, 3), "after_end": ended}
        entry.update(keep_newest(args.outbox, os.path.join(args.keep, f"policy_mark{k}.pt")))
        entry["copied_at_s"] = round(time.monotonic() - t0, 3)
        record["kept"].append(entry)
        write_record()
    with open(os.path.join(args.keep, "DONE"), "w"):
        pass
    return 0


if __name__ == "__main__":
    sys.exit(main())
