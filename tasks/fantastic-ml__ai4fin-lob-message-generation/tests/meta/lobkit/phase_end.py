"""End of an untrusted phase (fixed; trusted side, root only).

fit and the sampling processes run the generator under unprivileged uids (lobkit.sandbox). What
the trial measures after such a phase is measured with nothing of the phase left alive, and the
only thing fit hands to sampling is the checkpoint, whose size is counted:

  kill_uid(uid)    SIGKILL every process of the uid until none is left: kill(-1) from a process
                   running AS the uid (the kernel walks the task list once, so a process that
                   keeps forking cannot outrun it; the helper does nothing unless its own ids
                   are the uid's), then every pid still listed under it. A fit process that left
                   its process group, or a sampling process that left its parent's, ends here. A
                   pid this side is not permitted to signal is not a process of the sandbox (an
                   id the kernel shows for a uid outside this user namespace) and is left out. A
                   uid that cannot be emptied is a failure of this side.
  after_fit(...)   kill_uid(fit uid); the checkpoint is sealed again; then everything else the
                   fit uid could have written becomes unreadable to any other uid: its System V
                   IPC objects that changed since fit began are removed, its POSIX message queues
                   are removed and its kernel keyrings are emptied (drop_mqueues, drop_keys; where
                   the venue offers neither, that is recorded; key_bytes is what the kernel still
                   charges the uid for keys afterwards), fit's log (its stdout),
                   its scratch directory and the training book cache it owned become root-only,
                   and every other entry it owns that changed since fit began is removed
                   (LOB_LOCK_ROOTS, default /; /proc and /sys are skipped; device nodes, which
                   an unprivileged uid cannot create, are left alone). A file of another owner
                   that the fit uid could write and that changed since fit began becomes
                   root-only. What could not be removed or locked is counted (failed).
  kill_untrusted() kill_uid for every uid of the sandbox's ranges that has a live process
                   (after sampling: nothing untrusted runs while the trial is scored).
"""
from __future__ import annotations

import ctypes
import os
import platform
import re
import signal
import stat
import subprocess
import sys
import tempfile
import time

from . import sandbox

# run as the untrusted uid; where the uid drop did not take (ids are not the uid's), nothing is signalled
_KILL_ALL = ("import os, signal, sys\nu = int(sys.argv[1])\nif os.getresuid() != (u, u, u):\n    sys.exit(3)\n"
             "try:\n    os.kill(-1, signal.SIGKILL)\nexcept OSError:\n    pass\n")
SKIP = ("/proc", "/sys")


def uid_pids(uids):
    """{uid: [pid, ...]} of the live (non-zombie) processes whose real, effective, saved or
    file-system uid is in `uids`."""
    out = {}
    for d in os.listdir("/proc"):
        if not d.isdigit():
            continue
        try:
            # a process name is free bytes: one that is not valid text is read with a
            # replacement character, the process is listed like any other
            with open(f"/proc/{d}/status", errors="replace") as f:
                text = f.read()
        except OSError:
            continue
        m = re.search(r"^Uid:\s+(\d+)\s+(\d+)\s+(\d+)\s+(\d+)", text, re.M)
        z = re.search(r"^State:\s+([A-Z])", text, re.M)
        if not m or (z and z.group(1) in "ZX"):
            continue
        for u in {int(x) for x in m.groups()}:
            if u in uids:
                out.setdefault(u, []).append(int(d))
    return out


def kill_uid(uid, timeout=60.0):
    """Number of processes of `uid` found and killed. Raises if some are still alive."""
    if os.geteuid() != 0 or uid == 0:
        return 0
    seen, foreign = set(), set()
    end = time.time() + timeout
    while True:
        pids = [p for p in uid_pids({uid}).get(uid, []) if p not in foreign]
        if not pids:
            return len(seen)
        if time.time() > end:
            raise RuntimeError(f"{len(pids)} processes of the untrusted uid {uid} survive SIGKILL")
        try:
            subprocess.run(sandbox.drop(uid) + [sys.executable, "-I", "-S", "-c", _KILL_ALL, str(uid)], timeout=30,
                           stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        except (OSError, subprocess.SubprocessError):
            pass
        for p in pids:
            try:
                os.kill(p, signal.SIGKILL)
                seen.add(p)
            except ProcessLookupError:
                seen.add(p)  # ended by the kill(-1) above
            except OSError:
                foreign.add(p)
        time.sleep(0.05)


def kill_untrusted():
    rng = set(range(sandbox.UID_BASE, sandbox.UID_BASE + 10000)) | {sandbox.UID}
    rng.discard(0)
    killed = {}
    for uid in sorted(uid_pids(rng)):
        killed[str(uid)] = kill_uid(uid)
    return dict(killed=sum(killed.values()), uids=killed)


def drop_ipc(uid, since):
    """Remove the System V shared memory segments, message queues and semaphore sets the uid owns
    or created and that changed since `since` (they outlive their processes and are reachable
    from every uid). Returns the count."""
    n = 0
    try:
        libc = ctypes.CDLL(None, use_errno=True)
    except OSError:
        return n
    for name, rm in (("shm", lambda i: libc.shmctl(i, 0, None)), ("msg", lambda i: libc.msgctl(i, 0, None)),
                     ("sem", lambda i: libc.semctl(i, 0, 0))):  # cmd 0 = IPC_RMID
        try:
            with open(f"/proc/sysvipc/{name}") as f:
                lines = f.read().splitlines()
            head = lines[0].split()
            iu, ic = head.index("uid"), head.index("cuid")
            it = head.index("ctime") if "ctime" in head else None
            for ln in lines[1:]:
                v = ln.split()
                if uid in (int(v[iu]), int(v[ic])) and (it is None or int(v[it]) >= int(since)):
                    if rm(int(v[1])) == 0:
                        n += 1
        except (OSError, ValueError, IndexError):
            continue
    return n


def drop_mqueues(uid):
    """Remove the POSIX message queues the uid owns (they outlive their processes; any uid the
    queue's mode admits reads them). Returns the count, or "unavailable: ..." where this side
    cannot list the queues of its IPC namespace."""
    d, own = "/dev/mqueue", None
    try:
        if not os.path.ismount(d):
            own = d = tempfile.mkdtemp(prefix="mq.")
            if subprocess.run(["mount", "-t", "mqueue", "mqueue", d], stdin=subprocess.DEVNULL, timeout=30,
                              stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode:
                return "unavailable: the queue filesystem cannot be mounted"
        n = 0
        with os.scandir(d) as it:
            for e in list(it):
                if e.stat(follow_symlinks=False).st_uid == uid:
                    os.unlink(e.path)
                    n += 1
        return n
    except (OSError, subprocess.SubprocessError) as e:
        return f"unavailable: {type(e).__name__}"
    finally:
        if own:
            subprocess.run(["umount", own], stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                           stderr=subprocess.DEVNULL, check=False)
            try:
                os.rmdir(own)
            except OSError:
                pass


# run as the untrusted uid: its user, user-session and persistent keyrings are emptied (a key linked
# nowhere else is destroyed). keyctl operations: 5 SETPERM, 7 CLEAR, 22 GET_PERSISTENT; keyrings -4
# (user), -5 (user session), -2 (process). Exit 0: every keyring emptied; 4: the venue allows no
# keyctl call; 5: a keyring refused its owner (a key can stay in it).
_KEYS = ("import ctypes, errno, os, sys\nu, nr = int(sys.argv[1]), int(sys.argv[2])\n"
         "if os.getresuid() != (u, u, u):\n    sys.exit(3)\n"
         "c = ctypes.CDLL(None, use_errno=True)\nc.syscall.restype = ctypes.c_long\nok = venue = other = 0\n"
         "L = ctypes.c_long\nrings = [-4, -5]\n"
         "p = c.syscall(L(nr), L(22), L(-1), L(-2), L(0), L(0))\n"
         "if p > 0:\n    rings.append(p)\n"
         "for r in rings:\n"
         "    c.syscall(L(nr), L(5), L(r), L(0x3f3f0000), L(0), L(0))\n"
         "    if c.syscall(L(nr), L(7), L(r), L(0), L(0), L(0)) == 0:\n        ok += 1\n"
         "    elif ctypes.get_errno() in (errno.EPERM, errno.ENOSYS):\n        venue += 1\n"
         "    else:\n        other += 1\n"
         "sys.exit(5 if other else 0 if ok == len(rings) else 4 if venue == len(rings) else 5)\n")
_NR_KEYCTL = {"x86_64": 250, "aarch64": 219}
# What the kernel charges a uid for two empty keyrings with their names (user: 11 bytes, user
# session: 15, one link: 4) is 30 bytes; a uid charged more than KEY_BYTES_EMPTY after drop_keys
# still holds a key (eventtrial reports it for review). The references hold no key at all.
KEY_BYTES_EMPTY = 64


def drop_keys(uid):
    """Empty the uid's kernel keyrings (keys in them outlive its processes and are readable by any
    uid their permissions admit). "emptied"; "unavailable: ..." where the venue allows no keyctl
    call (then fit could not store a key either) or the helper did not run; "refused" where a
    keyring of the uid could not be emptied by its owner (its owner took its own rights away)."""
    nr = _NR_KEYCTL.get(platform.machine())
    if nr is None:
        return f"unavailable: no keyctl number for {platform.machine()}"
    try:
        r = subprocess.run(sandbox.drop(uid) + [sys.executable, "-I", "-S", "-c", _KEYS, str(uid), str(nr)], timeout=30,
                           stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    except (OSError, subprocess.SubprocessError) as e:
        return f"unavailable: {type(e).__name__}"
    return {0: "emptied", 4: "unavailable: the venue allows no keyctl call", 5: "refused"}.get(
        r.returncode, f"unavailable: helper status {r.returncode}")


def key_bytes(uid):
    """The bytes of key quota the kernel charges the uid (/proc/key-users, read by this side): 0
    where it lists no line for the uid, None where the listing cannot be read."""
    try:
        with open("/proc/key-users") as f:
            for ln in f:
                p = ln.split()
                if len(p) >= 5 and p[0].rstrip(":") == str(uid):
                    return int(p[4].split("/")[0])
        return 0
    except (OSError, ValueError):
        return None


def _root_only(p, mode):
    os.chown(p, 0, 0, follow_symlinks=False)
    if not stat.S_ISLNK(mode):
        os.chmod(p, stat.S_IMODE(mode) & 0o700)


def sweep(uid, gid, since, skip, roots):
    """Entries the uid owns that changed since `since`: removed (a directory that still holds
    older entries becomes root-only instead). Regular files of another owner that the uid could
    write and that changed since `since`: root-only. `skip` trees are not entered."""
    removed = locked = scanned = failed = 0
    sample, dirs, stack = [], [], [os.path.realpath(r) for r in roots]
    skip = set(skip) | set(SKIP)
    while stack:
        d = stack.pop()
        try:
            with os.scandir(d) as it:
                entries = list(it)
        except OSError:
            continue
        for e in entries:
            p = e.path
            if p in skip:
                continue
            try:
                st = e.stat(follow_symlinks=False)
            except OSError:
                continue
            scanned += 1
            fresh = st.st_ctime >= since
            if stat.S_ISCHR(st.st_mode) or stat.S_ISBLK(st.st_mode):
                continue
            if stat.S_ISDIR(st.st_mode):
                stack.append(p)
                if st.st_uid == uid and fresh:
                    dirs.append(p)  # a parent is listed before its children
                continue
            try:
                if st.st_uid == uid and fresh:
                    try:
                        os.unlink(p)
                        removed += 1
                    except OSError:
                        _root_only(p, st.st_mode)
                        locked += 1
                    sample.append(p)
                elif fresh and stat.S_ISREG(st.st_mode) and (
                        st.st_mode & 0o002 or (st.st_gid == gid and st.st_mode & 0o020)):
                    _root_only(p, st.st_mode)
                    locked += 1
                    sample.append(p)
            except OSError:
                failed += 1
    for p in reversed(dirs):  # children first
        try:
            os.rmdir(p)
            removed += 1
        except OSError:
            try:
                _root_only(p, stat.S_IFDIR | 0o700)
                locked += 1
            except OSError:
                failed += 1
        sample.append(p)
    return dict(scanned=scanned, removed=removed, locked=locked, failed=failed, sample=sample[:50])


def after_fit(t_start, ckpt, scratch, log):
    uid = sandbox.UID
    rep = dict(killed=kill_uid(uid))
    sandbox.seal(ckpt)  # again: a process killed just now may have written since run_fit sealed it
    rep["ipc_removed"] = drop_ipc(uid, t_start - 2.0)
    rep["mqueues_removed"] = drop_mqueues(uid)
    rep["keys"] = drop_keys(uid)
    rep["key_bytes"] = key_bytes(uid)
    given = [scratch]
    if os.environ.get("LOB_BOOK_CACHE"):
        given.append(os.environ["LOB_BOOK_CACHE"])
    given = [os.path.realpath(g) for g in given if os.path.isdir(g)]
    for g in given:
        sandbox.lock_root(g)
    try:
        os.chmod(log, 0o600)
        rep["log_private"] = True
    except OSError:
        rep["log_private"] = False
    roots = [r for r in os.environ.get("LOB_LOCK_ROOTS", "/").split(os.pathsep) if r]
    rep.update(sweep(uid, uid, t_start - 2.0, [os.path.realpath(ckpt)] + given, roots))
    return rep
