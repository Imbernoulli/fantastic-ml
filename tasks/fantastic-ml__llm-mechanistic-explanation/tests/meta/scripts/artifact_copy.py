"""The verifier's own copy of a discovery artifact (root side of _causal.sh); standard library only.

    <trusted python> artifact_copy.py <artifact directory> <an empty directory of the caller, mode 0700>

When the discovery call has returned, its artifact directory belongs to root again, but a process
of another uid that opened one of its files while the discovery's uid owned them can still write
through that descriptor. The root side therefore reads the artifact once, here, into new files of
its own in a directory no other uid can enter, and its programs (causal_select.py, causal_eval.py,
causal_trace_export.py) read that directory and nothing of the artifact in place.

What is copied: the names the root side's programs read (NAMES), each opened once, relative to the
artifact directory opened once, with the flags of the readers' own open
(feature_artifact._snapshot: no link followed at the name, no wait on a FIFO). A regular file is
copied up to the reader's byte limit plus one byte, so a file above the limit still reads as one.

No verdict is given here. A name in any other form gets a stand-in the reader refuses the way it
refuses that form in place: absent stays absent; a symbolic link becomes a link, which the reader
does not follow; a FIFO a FIFO; a directory a directory; a name that cannot be opened or read
otherwise a socket node, which cannot be opened either. An artifact directory that is absent leaves
the copy empty (every name reads as absent); one that cannot be opened otherwise gives every name
the socket node.

Exit status 0: the copy is complete; one line per name and one with the bytes and the seconds on
stderr. Any other status is this program's own failure (the caller's directory, a write, an
unexpected error): the caller ends the setting as the verifier's failure.
"""
from __future__ import annotations

import errno
import os
import stat
import sys
import time

# name -> the byte limit of its reader (feature_artifact.load_artifact: explanation.json 16 MiB,
# explanation.safetensors 2 GiB; causal_select.handed_over_state: selection_rng.json 64 KiB)
NAMES = {"explanation.json": 16 << 20, "explanation.safetensors": 2 << 30, "selection_rng.json": 1 << 16}
READ = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC
BLOCK = 4 << 20


def stand_in(target, form):
    if form == "link":
        os.symlink("not-followed", target)
    elif form == "FIFO":
        os.mkfifo(target, 0o600)
    elif form == "directory":
        os.mkdir(target, 0o700)
    else:
        os.mknod(target, stat.S_IFSOCK | 0o600)
    return f"stand-in: {form}"


def code(exc):
    return errno.errorcode.get(exc.errno, str(exc.errno))


def copy_one(source, name, limit, destination):
    """(what became of NAME, bytes written). An error of the artifact's side is answered with a
    stand-in; an error of the copy's side is raised."""
    target = os.path.join(destination, name)
    try:
        descriptor = os.open(name, READ, dir_fd=source)
    except FileNotFoundError:
        return "absent", 0
    except OSError as exc:
        return f"not opened ({code(exc)}); " + stand_in(target, "link" if exc.errno == errno.ELOOP else "socket node"), 0
    try:
        mode = os.fstat(descriptor).st_mode
        if stat.S_ISFIFO(mode):
            return "a FIFO; " + stand_in(target, "FIFO"), 0
        if stat.S_ISDIR(mode):
            return "a directory; " + stand_in(target, "directory"), 0
        if not stat.S_ISREG(mode):
            return "neither a regular file, a FIFO nor a directory; " + stand_in(target, "socket node"), 0
        written, failed = 0, None
        out = os.open(target, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW | os.O_CLOEXEC, 0o600)
        try:
            while written <= limit:
                try:
                    block = os.read(descriptor, min(BLOCK, limit + 1 - written))
                except OSError as exc:
                    failed = exc
                    break
                if not block:
                    break
                view = memoryview(block)
                while view:
                    view = view[os.write(out, view):]
                written += len(block)
        finally:
            os.close(out)
        if failed is not None:
            os.unlink(target)
            return f"not read ({code(failed)}); " + stand_in(target, "socket node"), 0
        return (f"{written} bytes" if written <= limit else f"above the reader's limit of {limit} bytes; "
                f"{written} bytes copied"), written
    finally:
        os.close(descriptor)


def main():
    if len(sys.argv) != 3:
        sys.exit("usage: artifact_copy.py <artifact directory> <an empty directory of the caller, mode 0700>")
    started = time.monotonic()
    destination = sys.argv[2]
    info = os.lstat(destination)
    # (the set-group-id bit is left out of the comparison: a temp folder that has it hands it down)
    if (not stat.S_ISDIR(info.st_mode) or info.st_uid != os.geteuid()
            or (stat.S_IMODE(info.st_mode) & ~stat.S_ISGID) != 0o700 or os.listdir(destination)):
        sys.exit("artifact copy: the destination is not an empty directory of this uid with mode 0700")
    try:
        source = os.open(sys.argv[1], os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC)
    except FileNotFoundError:
        print("artifact copy: the artifact directory is absent; the copy is empty", file=sys.stderr, flush=True)
        return
    except OSError as exc:
        for name in NAMES:
            stand_in(os.path.join(destination, name), "socket node")
        print(f"artifact copy: the artifact directory is not opened ({code(exc)}); every name gets a stand-in: "
              "socket node", file=sys.stderr, flush=True)
        return
    total = 0
    try:
        for name, limit in NAMES.items():
            what, size = copy_one(source, name, limit, destination)
            total += size
            print(f"artifact copy: {name}: {what}", file=sys.stderr, flush=True)
    finally:
        os.close(source)
    print(f"artifact copy: {total} bytes in {time.monotonic() - started:.2f} s", file=sys.stderr, flush=True)


if __name__ == "__main__":
    main()
