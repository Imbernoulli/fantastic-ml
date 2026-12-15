"""The sampling host: runs the package's fixed driver (taskrt_solverun.py, --phase sample) in
this process and the editable module in another one.

This process never imports custom_solver. Before the driver is imported, a stand-in module of
that name is placed in sys.modules; the driver's own code then runs unchanged -- it loads the
network, re-validates the fitted parameters, measures the editable region, draws the latents,
builds the budgeted denoiser, counts the evaluations and the network's forward calls, decodes,
converts and writes the sample shards, and prints its usual lines and exit codes. The stand-in's
sample() sends each batch to the solver process (solver_worker.py) and serves that process's
denoise / grid / noise calls with the driver's own objects, so every evaluation of the network
happens here and is counted here. What the solver process sends back is read as data
(solver_ipc.py: JSON and raw tensor bytes, bounded, no pickle).
A large tensor this process sends (the reply to a call, the batch, the fitted parameters) is written
into a shared memory region the solver process reads it from (solver_ipc.Region) instead of
through the pipe; this process writes that region and never reads it. After the driver has ended
this process prints one line with the seconds it spent itself on the channel ("SETUP: sampling
channel: ..."): writing what it sent, reading what it was sent, and moving that onto the card.

In the verifier the solver process is started through $TASKKIT_RUN_UNTRUSTED: a fresh
unprivileged uid that cannot read the checkpoint or the sample files, and of which nothing
is left when this process returns.

Exit codes are the driver's (0 done, 3 accounting violation, 4 a failure on this side, 5 the
solver failed, 6 a stated cap exceeded, 7 a non-finite result). Reported as 4, a failure on this
side: a failure of this file's own code or of the solver process before it has imported the
editable module; a message of the solver process that its fixed code never writes; a value the
channel does not carry (solver_ipc.Limit); a state of the two processes this file cannot keep
as one process had it; a helper record that shows processes of the solver's uid still exiting.
Tensors the channel does not carry that the driver's own lines end with an error end that way
here. One that sample() returns: a shape that is not the batch's is the error of the driver's
shape check; a layout or dtype the driver cannot convert goes to the driver as a tensor of that
kind and shape that holds no values, so the driver's accounting of the batch and then its
conversion end the run (a run that ends 0 or 7 after that is a failure on this side). One given
to denoise() as x or sigma in such a layout or dtype: the driver's denoise is called with a
tensor of that kind and shape that holds no values, and the error it ends with is the call's.
The process-wide torch settings and the autocast state of the solver process are this process's
too (solver_ipc.torch_settings, autocast_on), so the network is evaluated and the samples are
converted under the settings the editable module chose.
When the editable module ends its process itself (sys.exit, os._exit, a signal) this process
ends with that process's exit status, as the driver's own process did. One of the driver's own
exception classes raised by the editable module (it finds them in the solver process's __main__, as
it did in the driver's) is raised here as the driver's own class, so the driver's code is the same.
When this process ends 4 because of what the solver process did after the editable module was
imported (a `fatal` message, its own exit status 4, an unreadable message, a value the channel does
not carry, the driver's HarnessError, an out-of-disk error while its disk has FREE_CONFIRMS free, a
closed channel and no end, an error of this file's code while it handled that process's messages),
that code rests on a process that runs submission code: it stays 4, and a REVIEW_FLAG line says
what it rests on.
"""
from __future__ import annotations

import argparse
import errno
import hashlib
import inspect
import os
import random
import re
import shlex
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import traceback
import types

HERE = os.path.dirname(os.path.abspath(__file__))
# Lines of the solver process's output that carry one of these never reach a log the run script echoes.
STRIP = r"REVIEW_FLAG|HARNESS_ALERT|FINAL_METRICS|EVAL_METRICS|TASKRT_RUN_TOKEN"
MAX_KEPT_ERRORS = 1024
MAX_SIG_NAMES = 1024          # parameters of sample(), and characters of one name
MAX_NO_VALUES = 1 << 22       # elements of a tensor built to stand for one that did not cross
KIND = re.compile(r"Tensor\[torch\.(\w+), torch\.(\w+)\]")       # solver_ipc.tensor_kind: dtype, layout
QUANTIZED = ("quint8", "qint8", "qint32", "quint4x2", "quint2x4")
DRIVER_CLASSES = ("CapOverrun", "BudgetError", "NonFiniteResult", "HarnessError")   # solver_worker.describe
FREE_CONFIRMS = 1 << 30       # bytes free on the solver process's disk that an out-of-disk error it reports contradicts


def _show_traceback(ipc):
    """The current traceback into this process's log, one cleaned line each, never at column 0."""
    for line in traceback.format_exc().splitlines():
        print("  | " + ipc.clean_text(line, 500))
    sys.stdout.flush()


class _Raise(Exception):
    """Carries the exception the stand-in's sample() (or the import) ends with."""

    def __init__(self, exc):
        super().__init__()
        self.exc = exc


class _Ours(Exception):
    """A failure on this side; its text names it."""


def _record_lines():
    """The helper's records of this run, one line per call; None where there is no result file."""
    path = os.environ.get("TASKKIT_RESULT_FILE", "")
    if not path:
        return None
    try:
        with open(path + ".untrusted", "r", errors="replace") as f:
            return f.read().splitlines()
    except OSError:
        return []


def _named_error(ipc, name, msg, err=None):
    """An exception whose class carries the name the solver process reported (never one of the
    driver's own classes, which decide the exit code; Link._reported raises those)."""
    name = name if isinstance(name, str) and name.isidentifier() and len(name) <= 64 else "Exception"
    msg = ipc.clean_text(msg)
    if isinstance(err, int) and not isinstance(err, bool):
        return type(name, (OSError,), {})(err, msg)
    return type(name, (Exception,), {})(msg)


class _Sample:
    """Stand-in for custom_solver.sample: same parameter names, body in the solver process."""

    def __init__(self, link, names):
        self._link, self._names = link, names

    @property
    def __signature__(self):
        if self._names is None:
            raise ValueError("no signature found for sample()")
        return inspect.Signature([inspect.Parameter(n, inspect.Parameter.POSITIONAL_OR_KEYWORD)
                                  for n in self._names])

    def __call__(self, latents, nfe, sigma_min, sigma_max, grid, denoise, **kw):
        return self._link.guarded(self._link.run_batch, latents, nfe, sigma_min, sigma_max, grid, denoise, kw)


class Link:
    def __init__(self, ipc, pkg, worker_log, scratch, home, tmp, drop):
        self.ipc, self.pkg, self.worker_log = ipc, pkg, worker_log
        self.scratch, self.home, self.tmp, self.drop = scratch, home, tmp, drop
        self.driver = None
        self.proc = self.stage = None
        self.rfd = self.wfd = -1
        self.wrapped = False
        self.shaken = False
        self.failed = None            # the exception the import ended with, raised again on every lookup
        self.attrs = {}
        self.static_sent = False
        self.raised = {}              # eid -> exception this process raised while serving a call (no traceback)
        self.next_eid = 0
        self.closed = False
        self.rc = None                # the exit status of the solver process's parent (the helper in the verifier)
        self.terminated = False       # this process had to stop it
        self.records = None           # the helper's records before the solver process was started
        self.record = None            # the helper's record of the solver process, tokens by name
        self.rng = None               # digest of this process's process-wide generators at the import
        self.no_values = False        # the driver was handed a tensor that holds no values (run_batch)
        self.ac, self.ac_stack = [], None   # the solver process's autocast state, and this process's hold on it
        self.went = False             # the editable module may have run in the solver process ("go" sent)
        self.claim = None             # what of the solver process a failure on this side rests on, if anything
        self.shm = None               # the shared region this process writes large tensors into, if there is one
        self.shm_on = False           # the solver process has said it reads that region
        self.shm_note = "not set up"  # for the channel line: in use, or why not
        # this process's own seconds and bytes on the channel (solver_ipc.send / recv; unpack_s: onto the card)
        self.stats = {"send_s": 0.0, "send_bytes": 0, "shm_bytes": 0, "recv_s": 0.0, "recv_bytes": 0,
                      "unpack_s": 0.0, "requests": 0, "batches": 0}

    # ---- process ----------------------------------------------------------------
    def start(self):
        ipc = self.ipc
        # the solver process reads its fixed code from a fresh copy any uid can read, in the run
        # directory (which only this uid can write and the solver's uid can reach)
        self.stage = tempfile.mkdtemp(prefix="taskrt_solver_",
                                      dir=os.path.dirname(os.path.abspath(self.worker_log)))
        os.chmod(self.stage, 0o755)
        for name in ("solver_worker.py", "solver_ipc.py"):
            shutil.copyfile(os.path.join(HERE, name), os.path.join(self.stage, name))
            os.chmod(os.path.join(self.stage, name), 0o644)
        r1, w1 = os.pipe()            # host -> solver
        r2, w2 = os.pipe()            # solver -> host
        for fd in (r1, w1, r2, w2):
            ipc.widen_pipe(fd)
        cmd = [sys.executable, "-u", os.path.join(self.stage, "solver_worker.py"),
               "--rfd", str(r1), "--wfd", str(w2), "--pkg", self.pkg]
        keep = [r1, w2]
        self.shm = ipc.Region.create()
        if self.shm is not None:
            cmd += ["--shm-fd", str(self.shm.fd), "--shm-size", str(self.shm.size)]
            keep.append(self.shm.fd)
            self.shm_note = "the solver process was not asked yet"
        else:
            self.shm_note = "none here: " + ipc.clean_text(ipc.Region.why, 200)
        places = {"OUTPUT_DIR": self.scratch, "HOME": self.home, "TMPDIR": self.tmp, "XDG_CACHE_HOME": self.tmp}
        wrap = os.environ.get("TASKKIT_RUN_UNTRUSTED", "").strip()
        env = None
        if wrap:
            pre = shlex.split(wrap) + ["--strip", STRIP]
            for fd in keep:
                pre += ["--pass-fd", str(fd)]
            for d in (self.scratch, self.home, self.tmp):
                pre += ["--writable", d]
            for k, v in places.items():
                pre += ["--env", f"{k}={v}"]
            cmd = pre + ["--"] + cmd
            self.wrapped = True
        else:
            env = dict(os.environ, **places)
            cmd = shlex.split(self.drop) + cmd
        self.records = _record_lines() if self.wrapped else None
        with open(self.worker_log, "ab") as log:
            self.proc = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                                         pass_fds=tuple(keep), env=env, start_new_session=not self.wrapped)
        os.close(r1)
        os.close(w2)
        self.wfd, self.rfd = w1, r2

    def close(self):
        """End the solver process (once); the exit status of its parent, None when it was never started."""
        if self.closed:
            return self.rc
        self.closed = True
        self.shm_on = False
        if self.shm is not None:
            self.shm.close()
            self.shm = None
        if self.proc is None:
            if self.stage:
                shutil.rmtree(self.stage, ignore_errors=True)
            return None
        try:
            self.ipc.send(self.wfd, {"op": "stop"})
        except Exception:  # noqa: BLE001 -- already gone
            pass
        for fd in (self.wfd, self.rfd):
            try:
                os.close(fd)
            except OSError:
                pass
        rc = None
        for grace, act in ((60, self.proc.terminate), (60, self.proc.kill)):
            try:
                rc = self.proc.wait(timeout=grace)
                break
            except subprocess.TimeoutExpired:
                self.terminated = True
                act()
        if rc is None:
            rc = self.proc.wait()
        if not self.wrapped:
            try:
                os.killpg(self.proc.pid, signal.SIGKILL)
            except OSError:
                pass
        shutil.rmtree(self.stage, ignore_errors=True)
        self.rc = rc
        if self.records is not None:
            # the last line is this call's when the helper added one; tokens are picked by name
            lines = _record_lines() or []
            if len(lines) > len(self.records):
                self.record = dict(tok.split("=", 1) for tok in lines[-1].split() if "=" in tok)
        return rc

    def helper_fault(self):
        """What the helper's record of the solver process shows against this side, or None."""
        if self.proc is None or self.records is None:
            return None
        if self.record is None:
            return "the untrusted-phase helper left no record of the solver process"
        if self.record.get("survivors") != "0":
            return ("processes of the solver's uid were still exiting after the helper's wait "
                    f"(helper={self.record.get('helper')} survivors={self.record.get('survivors')})")
        return None

    def _gone(self):
        """The solver process closed the channel without an answer. Raises: SystemExit with that
        process's own exit status (128 + n for a signal) -- what the driver's process ended with
        when the editable module ended it -- or _Ours when how it ended is not known."""
        ipc = self.ipc
        self.close()
        status = None
        if self.terminated:
            pass
        elif not self.wrapped:
            status = self.rc if self.rc >= 0 else 128 - self.rc
        elif self.record is not None and self.record.get("helper") == "ok" and self.record.get("survivors") == "0":
            kind, _, n = self.record.get("status", "").partition(":")
            if kind in ("exit", "signal") and n.isdigit():
                status = int(n) if kind == "exit" else 128 + int(n)
        try:
            with open(self.worker_log, "r", errors="replace") as f:
                for line in f.read().splitlines()[-12:]:
                    print("  | solver process: " + ipc.clean_text(line, 300))
        except OSError:
            pass
        if status is None:
            if self.terminated and self.went:
                self.claim = "it closed the channel and did not end when asked to"
            raise _Ours("the channel to the solver process closed and how that process ended is not known "
                        f"(stopped by this process: {self.terminated}; helper record: {ipc.clean_text(self.record, 300)})")
        if status == 4 and self.went:
            self.claim = "it ended with exit status 4"
        print(f"  | the solver process ended with status {status} before it answered; "
              "this process ends with the same status", flush=True)
        raise SystemExit(status)

    def _send(self, head, tensors=(), bounded=True):
        self._settle(tensors)
        try:
            self.ipc.send(self.wfd, head, tensors, self.shm if self.shm_on else None, self.stats, bounded)
        except OSError:
            self._gone()

    @staticmethod
    def _settle(tensors):
        """Wait until the card has finished what `tensors` are computed from, so that the seconds counted
        for the channel hold the transfer and not the evaluation before it (the transfer waits for it in
        any case). An error of the card shows where it did without this wait."""
        try:
            for t in tensors:
                if t.is_cuda:
                    import torch
                    torch.cuda.synchronize(t.device)
                    return
        except Exception:  # noqa: BLE001
            pass

    def _recv(self):
        ipc = self.ipc
        try:
            head, got = ipc.recv(self.rfd, stats=self.stats)
        except (ipc.Closed, OSError):
            self._gone()
        if head.get("op") == "fatal":
            if self.went:
                self.claim = "it sent a 'fatal' message (a failure of the verifier's code or channel, by its own account)"
            raise _Ours("the solver process reports a failure of the verifier's own code or channel: "
                        + ipc.clean_text(head.get("msg")))
        return head, got

    def _take_over(self, head):
        """The process-wide torch settings and the autocast state the solver process reports with
        a message become this process's, as they were when both ran as one process: a call is
        served, and the driver goes on after sample() returns, in the state the editable module
        was in when it made the call or returned."""
        ipc = self.ipc
        if head.get("st") is not None:
            ipc.apply_torch_settings(head["st"])
            print("  | process-wide torch settings taken over from the solver process: "
                  + ipc.clean_text(head["st"], 400), flush=True)
        on = ipc.check_autocast(head.get("ac"))
        if on != self.ac:
            if self.ac_stack is not None:
                self.ac_stack.close()
            self.ac, self.ac_stack = [], None
            self.ac_stack = ipc.enter_autocast(on)
            self.ac = on

    def _rng_digest(self):
        import numpy as np
        import torch
        h = hashlib.sha256(torch.get_rng_state().numpy().tobytes())
        if torch.cuda.is_available():
            h.update(torch.cuda.get_rng_state().cpu().numpy().tobytes())
        state = np.random.get_state()
        h.update(state[1].tobytes())
        h.update(repr((state[0], state[2:], random.getstate())).encode())
        return h.hexdigest()

    # ---- failure by cause ---------------------------------------------------------
    def guarded(self, fn, *args):
        """fn(*args); an exception meant for the driver passes through as itself, anything else
        raised by this file's code is this side's failure."""
        ipc = self.ipc
        try:
            return fn(*args)
        except _Raise as r:
            raise r.exc from None
        except (KeyboardInterrupt, SystemExit):
            raise
        except _Ours as exc:
            raise self.driver.HarnessError(f"sampling host: {exc}") from None
        except ipc.Limit as exc:
            if self.went:
                self.claim = ("the channel to it does not carry a value of the run (one it sent, a reply to one of "
                              "its requests or a fitted parameter)")
            raise self.driver.HarnessError("sampling host: the channel between the sampling host and the "
                                           f"solver process does not carry {ipc.clean_text(str(exc))}") from None
        except ipc.ProtocolError as exc:
            if self.went:
                self.claim = "it sent an unreadable message"
            raise self.driver.HarnessError("sampling host: unreadable message from the solver process: "
                                           f"{ipc.clean_text(str(exc))}") from None
        except BaseException as exc:  # noqa: BLE001
            _show_traceback(ipc)
            if self.went:
                self.claim = (f"the sampling host's code failed ({type(exc).__name__}; traceback in the sampling log) "
                              "while it handled that process's messages")
            raise self.driver.HarnessError(
                f"sampling host: {type(exc).__name__}: {ipc.clean_text(str(exc))}") from None

    def _reported(self, head):
        """The exception a solver-side failure stands for: this process's own object when the
        failure is one it raised while serving a call, else one named as reported."""
        eid = head.get("eid")
        if isinstance(eid, int) and not isinstance(eid, bool) and eid in self.raised:
            return self.raised[eid]
        drv = head.get("drv")
        if drv in DRIVER_CLASSES:
            if drv == "HarnessError":
                self.claim = "it raised the driver's HarnessError"
            return getattr(self.driver, drv)(self.ipc.clean_text(head.get("msg"), 2000))
        err = head.get("errno")
        if type(err) is int and err == errno.ENOSPC:
            # the driver's code for a full disk on this side (4): the disk the solver process writes to,
            # read from outside while that process still holds what it wrote
            try:
                free = shutil.disk_usage(self.scratch).free
            except OSError:
                free = None
            if free is None:
                self.claim = "it raised an out-of-disk error (ENOSPC) and the free space of its disk cannot be read"
            elif free >= FREE_CONFIRMS:
                self.claim = f"it raised an out-of-disk error (ENOSPC) while {free >> 20} MiB are free on its disk"
        return _named_error(self.ipc, head.get("cls"), head.get("msg"), err)

    # ---- import ---------------------------------------------------------------------
    def lookup(self, name):
        if name.startswith("__") and name.endswith("__"):
            raise AttributeError(name)
        if self.failed is not None:
            raise self.failed
        if not self.shaken:
            self.shaken = True
            try:
                self.guarded(self._handshake)
            except Exception as exc:  # noqa: BLE001 -- what the import ended with
                self.failed = exc
                raise
        if name in self.attrs:
            return self.attrs[name]
        raise AttributeError(f"module 'custom_solver' has no attribute {name!r}")

    def _handshake(self):
        ipc, harness = self.ipc, self.driver.HarnessError
        import numpy as np
        import torch
        import solver_utils  # noqa: F401 -- the schedules' module, loaded before any editable code runs anywhere
        state = np.random.get_state()
        version, internal, gauss = random.getstate()
        rng = {"torch": torch.get_rng_state(),
               "cuda": torch.cuda.get_rng_state() if torch.cuda.is_available() else None,
               "numpy": [state[0], torch.from_numpy(state[1].astype(np.int64)), int(state[2]), int(state[3]),
                         float(state[4])],
               "python": [version, list(internal), gauss]}
        tensors = []
        try:
            ipc.send(self.wfd, {"op": "import", "rng": ipc.pack(rng, tensors), "settings": ipc.torch_settings()},
                     tensors)
            head, _ = ipc.recv(self.rfd)
        except (ipc.ProtocolError, OSError) as exc:
            raise _Raise(harness(f"the solver process did not start: {type(exc).__name__}: "
                                 f"{ipc.clean_text(str(exc))} (see {self.worker_log})")) from None
        if head.get("op") != "ready":
            raise _Raise(harness(f"the solver process could not be prepared: {ipc.clean_text(head.get('msg'))}"))
        # said by that process's fixed code, before any editable code has run in it
        self.shm_on = self.shm is not None and type(head.get("shm")) is int and head["shm"] == self.shm.size
        if self.shm_on:
            self.shm_note = "in use"
        elif self.shm is not None:
            self.shm_note = "not mapped by the solver process: " + ipc.clean_text(head.get("shm_why"), 200)
        self.rng = self._rng_digest()
        # from here on the editable module runs in that process: what fails there is the solver's
        self._send({"op": "go"})
        self.went = True
        head, _ = self._recv()
        if head.get("op") == "error":
            raise _Raise(self._reported(head))
        sig = head.get("sig")
        if (head.get("op") != "imported" or not isinstance(head.get("has_distill"), bool)
                or not isinstance(head.get("has_sample"), bool)
                or not (sig is None or (isinstance(sig, list) and len(sig) <= MAX_SIG_NAMES
                                        and all(isinstance(n, str) and n.isidentifier() and len(n) <= MAX_SIG_NAMES
                                                for n in sig)))):
            raise ipc.ProtocolError("malformed reply to the import")
        self._take_over(head)
        names = None
        if sig is not None and len(set(sig)) == len(sig):
            try:
                inspect.Signature([inspect.Parameter(n, inspect.Parameter.POSITIONAL_OR_KEYWORD) for n in sig])
                names = sig
            except ValueError:
                names = None
        if head["has_distill"]:
            self.attrs["distill"] = lambda *a, **k: None      # only its presence is read here
        if head["has_sample"]:
            self.attrs["sample"] = _Sample(self, names)

    # ---- a call with a tensor that did not cross ----------------------------------------
    @staticmethod
    def _no_values(value, device):
        """A tensor of the kind and shape `value` stands for that holds no values. None for a strided
        tensor of a plain dtype (the driver evaluates those) and where no such tensor can be built."""
        import torch
        m = KIND.fullmatch(value.kind)
        if m is None or value.shape is None:
            return None
        (dtype, layout), shape, count = m.groups(), value.shape, 1
        for s in shape:
            count *= s
        try:
            if layout == "sparse_coo":
                return torch.sparse_coo_tensor(size=shape, device=device)
            if count > MAX_NO_VALUES:
                return None
            if layout in ("sparse_csr", "sparse_csc"):
                return torch.zeros(shape, device=device).to_sparse(layout=getattr(torch, layout))
            if layout in ("sparse_bsr", "sparse_bsc"):
                return torch.zeros(shape, device=device).to_sparse(layout=getattr(torch, layout), blocksize=(1, 1))
            if layout == "_mkldnn":
                return torch.zeros(shape).to_mkldnn()
            if layout == "strided" and dtype in ("quint8", "qint8", "qint32"):
                return torch.quantize_per_tensor(torch.zeros(shape, device=device), 1.0, 0, getattr(torch, dtype))
        except Exception:  # noqa: BLE001 -- no tensor of that kind and shape here
            pass
        return None

    def _without_values(self, op, args, kind, denoise, device):
        """denoise() given an x or a sigma of a layout or dtype that did not cross, nothing else uncarried:
        the driver's denoise is called with a tensor of that kind and shape that holds no values, and the
        error it ends with is the call's, as when the tensor itself reached the driver. Any other uncarried
        argument, a kind the driver evaluates, or such a call that returns, is a Limit."""
        ipc = self.ipc
        limit = ipc.Limit(f"a {ipc.clean_text(kind, 120)} (an argument of {op}())")
        if op != "denoise":
            raise limit
        args = dict(args)
        for name in ("x", "sigma"):
            if isinstance(args[name], ipc.Opaque):
                args[name] = self._no_values(args[name], device)
                if args[name] is None:
                    raise limit
        if ipc.uncarried(args):
            raise limit
        try:
            denoise(args["x"], args["sigma"], rows=args["rows"], features=args["features"], temb=args["temb"],
                    uncond=args["uncond"], fp32=args["fp32"])
        except Exception as exc:  # noqa: BLE001 -- the call's own error: raised again in the solver process
            eid, self.next_eid = self.next_eid, self.next_eid + 1
            self.raised[eid] = exc.with_traceback(None)       # the object only: its traceback holds this batch's frames
            self.raised.pop(eid - MAX_KEPT_ERRORS, None)
            self._send({"op": "raise", "cls": type(exc).__name__, "msg": str(exc)[:2000], "eid": eid,
                        "calls": denoise.taskrt_calls()})
            return
        raise limit

    # ---- one batch --------------------------------------------------------------------
    def run_batch(self, latents, nfe, sigma_min, sigma_max, grid, denoise, kw):
        ipc = self.ipc
        if self._rng_digest() != self.rng:
            raise _Ours("this process's process-wide random generators moved after the editable module was "
                        "imported; the solver process's generators do not follow them")
        device = latents.device
        noise = kw.get("noise")
        tensors = [latents]
        head = {"op": "batch", "nfe": nfe, "sigma_min": sigma_min, "sigma_max": sigma_max,
                "kw": sorted(kw), "calls": denoise.taskrt_calls()}
        if not self.static_sent:
            head["static"] = ipc.pack({k: kw[k] for k in ("params", "ems", "info") if k in kw}, tensors, strict=True)
            shape = denoise.uncond_shape()
            head["names"] = {"features": denoise.feature_names(), "temb": denoise.temb_names(),
                             "uncond": None if shape is None else list(shape)}
            self.static_sent = True
        self.stats["batches"] += 1
        self._send(head, tensors)
        while True:
            head, got = self._recv()
            op = head.get("op")
            if op == "error":
                raise _Raise(self._reported(head))
            if op == "return":
                self._take_over(head)
                if "uncarried" in head:
                    kind = ipc.clean_text(head["uncarried"], 120)
                    shape, want = head.get("shape"), tuple(latents.shape)
                    if (isinstance(shape, list) and all(type(s) is int and 0 <= s < 1 << 63 for s in shape)
                            and tuple(shape) != want):      # the driver reads the shape first
                        raise _Raise(ValueError(f"sample() returned shape "
                                                f"{ipc.clean_text(str(tuple(shape)), 400)}, expected {want}"))
                    m = KIND.fullmatch(kind)
                    if m and (m.group(2) != "strided" or m.group(1) in QUANTIZED):
                        # the driver's next lines: its accounting of the batch, then the conversion, which
                        # ends with the error of that layout or dtype
                        held = self._no_values(ipc.Opaque(kind, want), device)
                        if held is None:
                            raise _Raise(NotImplementedError(
                                f"sample() returned a {kind}: samples of that layout or dtype cannot be converted"))
                        self.no_values = True
                        return held
                    raise ipc.Limit(f"a {kind} (what sample() returned)")
                if len(got) != 1:
                    kind = ipc.clean_text(head.get("type", "?"), 120)
                    raise _Raise(TypeError(f"sample() returned <class '{kind}'>, expected a torch tensor"))
                t0 = time.perf_counter()
                images = got[0].to(device)
                self.stats["unpack_s"] += time.perf_counter() - t0
                return images
            if op not in ("denoise", "grid", "noise") or (op == "noise" and noise is None):
                raise ipc.ProtocolError(f"unexpected request {ipc.clean_text(op, 40)}")
            self._take_over(head)
            self.stats["requests"] += 1
            t0 = time.perf_counter()
            args = ipc.unpack(head.get("args"), got, device)
            self.stats["unpack_s"] += time.perf_counter() - t0
            if op == "denoise":
                need = ("x", "sigma", "rows", "features", "temb", "uncond", "fp32")
            elif op == "grid":
                need = ("n", "schedule", "rho")
            else:
                need = ("k",)
            if not isinstance(args, dict) or any(k not in args for k in need):
                raise ipc.ProtocolError("malformed request")
            kind = ipc.uncarried(args)
            if kind:
                self._without_values(op, args, kind, denoise, device)
                continue
            try:
                if op == "denoise":
                    out = denoise(args["x"], args["sigma"], rows=args["rows"], features=args["features"],
                                  temb=args["temb"], uncond=args["uncond"], fp32=args["fp32"])
                elif op == "grid":
                    out = grid(args["n"], args["schedule"], args["rho"])
                else:
                    out = noise(args["k"])
            except Exception as exc:  # noqa: BLE001 -- the call's own error: raised again in the solver process
                eid, self.next_eid = self.next_eid, self.next_eid + 1
                self.raised[eid] = exc.with_traceback(None)       # the object only: its traceback holds this batch's frames
                self.raised.pop(eid - MAX_KEPT_ERRORS, None)
                reply, tensors = {"op": "raise", "cls": type(exc).__name__, "msg": str(exc)[:2000], "eid": eid}, []
            else:
                tensors = []
                reply = {"op": "ok", "ret": ipc.pack(out, tensors, strict=True)}
            reply["calls"] = denoise.taskrt_calls()
            self._send(reply, tensors, bounded=False)      # what the call returned crosses whatever its size


def main() -> int:
    # What this process prints is the sampling log, and text of the solver process can reach it inside an
    # error text the driver prints itself. A character the log's codec does not take is written as its
    # escape, so printing such a line does not end this process as a failure on this side; every other
    # text is written as it was.
    try:
        sys.stdout.reconfigure(errors="backslashreplace")
    except (AttributeError, ValueError):      # not this interpreter's own text stream: left as it is
        pass
    ap = argparse.ArgumentParser()
    ap.add_argument("--pkg", required=True, help="the package directory (the driver and the editable module)")
    ap.add_argument("--worker-log", required=True)
    ap.add_argument("--scratch", required=True, help="the solver process's $OUTPUT_DIR")
    ap.add_argument("--home", required=True)
    ap.add_argument("--tmp", required=True)
    ap.add_argument("--drop", default="", help="command prefix for the solver process outside the verifier")
    ap.add_argument("driver_args", nargs=argparse.REMAINDER)
    a = ap.parse_args()
    driver_args = a.driver_args[1:] if a.driver_args[:1] == ["--"] else a.driver_args
    pkg = os.path.abspath(a.pkg)

    sys.path.insert(0, HERE)
    import solver_ipc as ipc
    sys.path.remove(HERE)

    link = Link(ipc, pkg, a.worker_log, a.scratch, a.home, a.tmp, a.drop)
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
    rc = 4
    try:
        try:
            link.start()
            stand_in = types.ModuleType("custom_solver")
            stand_in.__file__ = os.path.join(pkg, "custom_solver.py")
            stand_in.__getattr__ = link.lookup
            sys.modules["custom_solver"] = stand_in
            sys.path.insert(0, pkg)
            import taskrt_solverun as driver
            link.driver = driver
            sys.argv = [os.path.join(pkg, "taskrt_solverun.py")] + driver_args
        except Exception as exc:  # noqa: BLE001
            _show_traceback(ipc)
            print(f"HARNESS_ERROR: sampling host could not start: {type(exc).__name__}: "
                  f"{ipc.clean_text(str(exc))}", flush=True)
            return 4
        try:
            rc = driver.main()
        except SystemExit as exc:
            # the solver process ended itself (Link._gone), or the driver ended this process
            if isinstance(exc.code, int):
                rc = exc.code
            elif exc.code is None:
                rc = 0
            else:
                print(exc.code, file=sys.stderr, flush=True)
                rc = 1
        except Exception as exc:  # noqa: BLE001 -- the driver reports the solver's failures itself
            _show_traceback(ipc)
            print(f"HARNESS_ERROR: sampling host: {type(exc).__name__}: {ipc.clean_text(str(exc))}", flush=True)
            rc = 4
    finally:
        link.close()
    st = link.stats
    if st["batches"]:
        print("SETUP: sampling channel: %d request(s) of the solver process in %d batch(es); seconds of this "
              "process on the channel %.1f (writing what it sent %.1f, for %.1f MiB, of which %.1f MiB through "
              "shared memory; reading what it was sent %.1f, for %.1f MiB; onto the card %.1f); shared memory: %s"
              % (st["requests"], st["batches"], st["send_s"] + st["recv_s"] + st["unpack_s"], st["send_s"],
                 st["send_bytes"] / 1048576, st["shm_bytes"] / 1048576, st["recv_s"], st["recv_bytes"] / 1048576,
                 st["unpack_s"], link.shm_note), flush=True)
    fault = link.helper_fault()
    if not fault and link.no_values and rc in (0, 7):
        fault = "the driver converted a tensor that holds no values, built for one the channel does not carry"
    if fault:
        print(f"HARNESS_ERROR: sampling host: {fault}", flush=True)
        rc = 4
    elif rc == 4 and link.claim:
        print("REVIEW_FLAG: cause of the sampling failure: its exit status 4 (a failure on the verifier's side) "
              f"rests on the solver process, which runs the editable module: {link.claim}", flush=True)
    return rc


if __name__ == "__main__":
    sys.exit(main())
