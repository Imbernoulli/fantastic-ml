"""Start-up hook of the training processes (scripts/train.sh puts a copy on PYTHONPATH as
sitecustomize.py, so every Python process of the training phase loads it).

Some libraries find a shared library they have already loaded by reading its path from
/proc/self/maps and open it again by that path (flashinfer and vLLM do this for the CUDA runtime).
On a host whose container root is a shifted mount, /proc/self/maps names the file by its path on
the host's side of the mount.  That path does not exist inside the container, or is closed to a
uid that is not root, and the open fails although the library is loaded and readable.

The hook retries such an open with the same file under its path inside the container: the longest
tail of the failed path that names a regular file with the inode /proc/self/maps gives for it.
Nothing else changes: an open that succeeds is untouched, and a path that is not a mapped file of
this process fails as before.  No access is added; the file is one the process has mapped.
"""
import os
import stat
import sys


def _container_path(name):
    try:
        name = os.fspath(name)
    except TypeError:
        return None
    if not isinstance(name, str) or not name.startswith("/"):
        return None
    inode = 0
    try:
        with open("/proc/self/maps") as fh:
            for line in fh:
                parts = line.rstrip("\n").split(None, 5)
                if len(parts) == 6 and parts[5] == name:
                    inode = int(parts[4])
                    break
    except (OSError, ValueError):
        return None
    if not inode:
        return None
    comps = name.split("/")
    for i in range(2, len(comps)):
        cand = "/" + "/".join(comps[i:])
        try:
            st = os.stat(cand)
        except OSError:
            continue
        if stat.S_ISREG(st.st_mode) and st.st_ino == inode:
            return cand
    return None


def _install():
    import ctypes
    init = ctypes.CDLL.__init__
    if getattr(init, "_container_path_retry", False):
        return

    def __init__(self, name, *args, **kwargs):
        try:
            init(self, name, *args, **kwargs)
        except OSError:
            alt = _container_path(name) if name else None
            if alt is None:
                raise
            init(self, alt, *args, **kwargs)

    __init__._container_path_retry = True
    ctypes.CDLL.__init__ = __init__


def _chain():
    """A sitecustomize the image has of its own is still run."""
    import importlib.machinery
    import importlib.util
    here = os.path.dirname(os.path.abspath(__file__))
    rest = [p for p in sys.path if os.path.abspath(p or ".") != here]
    spec = importlib.machinery.PathFinder.find_spec("sitecustomize", rest)
    if spec is not None and spec.loader is not None:
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)


try:
    _install()
except Exception:
    pass
if __name__ == "sitecustomize":
    _chain()
