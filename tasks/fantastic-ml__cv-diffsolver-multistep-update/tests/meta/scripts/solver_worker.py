"""The solver process of the sampling phase: the only process of that phase that runs the
editable module.

Started by solver_host.py (in the verifier as its own unprivileged uid). It imports
custom_solver when the host asks and then answers one request per batch: it calls
sample(latents, nfe, sigma_min, sigma_max, grid, denoise, ...) with the batch the host sent
and returns the tensor sample() returned. A large tensor of the host's messages is read from a
shared memory region the host writes (solver_ipc.Region), copied out as the message is read. The
network is not in this process: `denoise`,
`grid` and `noise` here forward each call to the host, which holds the network, evaluates it
and counts the evaluations; an error the host raises for a call (budget, argument checks) is
raised here under the same class name. This process is given neither the checkpoint nor the
sample files and takes no part in the evaluation.

How this process ends is part of what the host reads. An exception of the editable module is
reported to the host, which raises it in the driver; one of the driver's own exception classes,
which this file defines under the same names in this process's __main__ as the driver's process
had them, is raised there as the driver's own class. Anything else the editable module ends its
process with (sys.exit, os._exit, a signal) ends this process the same way, and the host then
ends with that status, as the driver's process did. A failure of this file's own code, or of the
channel, is reported as `fatal` and ends this process with the driver's code for a failure on
the verifier's side (4).
"""
from __future__ import annotations

import argparse
import builtins
import inspect
import os
import random
import sys

OURS_RC = 4
_ENDED_BY_MODULE = [False]     # set when the editable module's own code ended this process


def main(args, ipc, fatal) -> int:
    rfd, wfd = args.rfd, args.wfd
    shm = ipc.Region.attach(args.shm_fd, args.shm_size) if args.shm_fd >= 0 else None
    sys.path[0] = args.pkg             # what the editable module sees first on the path, as when
    sys.argv = sys.argv[:1]            # the driver itself was the script
    import numpy as np
    import torch
    import taskrt_core                 # the package's fixed core: puts its toolbox on the path

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cudnn.benchmark = True

    class CapOverrun(taskrt_core.BudgetError):
        pass

    class NonFiniteResult(ValueError):
        pass

    class HarnessError(RuntimeError):
        pass

    # The driver's own exception classes, under the names the editable module found them by in the
    # driver's process, whose __main__ the driver was (this file is this process's __main__): one of them
    # raised by the module is reported as that class, and the host raises the driver's own class, which
    # ends the phase with the driver's code as it did there.
    drv = {"CapOverrun": CapOverrun, "BudgetError": taskrt_core.BudgetError,
           "NonFiniteResult": NonFiniteResult, "HarnessError": HarnessError}
    globals().update(drv)
    local = {"CapOverrun": CapOverrun, "NonFiniteResult": NonFiniteResult,
             "BudgetError": taskrt_core.BudgetError,
             "OutOfMemoryError": getattr(torch, "OutOfMemoryError", RuntimeError)}

    def host_error(head):
        """The exception the host raised while serving a call, under the same class name."""
        name = str(head.get("cls", ""))
        cls = local.get(name)
        if cls is None:
            cand = getattr(builtins, name, None)
            cls = cand if isinstance(cand, type) and issubclass(cand, Exception) else None
        msg = str(head.get("msg", ""))
        try:
            exc = cls(msg) if cls is not None else RuntimeError(f"{name}: {msg}")
        except Exception:  # noqa: BLE001 -- a class whose constructor wants other arguments
            exc = RuntimeError(f"{name}: {msg}")
        exc._taskrt_eid = head.get("eid")
        return exc

    state = {"calls": 0, "names": {"features": [], "temb": {}, "uncond": None}, "static": {}, "settings": None}

    def stamped(head):
        """head, with this process's torch settings when they are no longer the ones the host
        knows, and its autocast state when autocast is on."""
        cur = ipc.torch_settings()
        if cur != state["settings"]:
            head["st"] = state["settings"] = cur
        on = ipc.autocast_on()
        if on:
            head["ac"] = on
        return head

    def call(op, payload):
        try:
            tensors = []
            ipc.send(wfd, stamped({"op": op, "args": ipc.pack(payload, tensors)}), tensors)
            head, got = ipc.recv(rfd, shm, device, bounded=False)
        except (ipc.ProtocolError, OSError) as exc:      # the channel, not the solver
            fatal(f"{op}() could not cross to the sampling host: {type(exc).__name__}: {exc}")
        if "calls" in head:
            state["calls"] = int(head["calls"])
        if head.get("op") == "raise":
            raise host_error(head)
        if head.get("op") != "ok":
            fatal("unexpected reply from the sampling host")
        try:
            spec = head["ret"]
            ipc.unpack(spec, got)
        except (ipc.ProtocolError, KeyError) as exc:
            fatal(f"unreadable reply from the sampling host: {type(exc).__name__}: {exc}")
        return ipc.unpack(spec, got, device)

    def as_tensor_or_self(v):
        if torch.is_tensor(v) or v is None or isinstance(v, (bool, int, float)):
            return v
        try:
            return torch.as_tensor(v)
        except Exception:  # noqa: BLE001 -- the host's own conversion reports it
            return v

    def make_denoise():
        def denoise(x, sigma, rows=None, features=False, temb=None, uncond=None, fp32=False):
            return call("denoise", {"x": as_tensor_or_self(x), "sigma": as_tensor_or_self(sigma), "rows": rows,
                                    "features": features, "temb": temb, "uncond": uncond, "fp32": fp32})
        denoise.taskrt_calls = lambda: state["calls"]
        denoise.feature_names = lambda: list(state["names"]["features"])
        denoise.temb_names = lambda: dict(state["names"]["temb"])
        denoise.uncond_shape = lambda: (None if state["names"]["uncond"] is None
                                        else tuple(state["names"]["uncond"]))
        return denoise

    def grid(n, schedule="polynomial", rho=None):
        return call("grid", {"n": n, "schedule": schedule, "rho": rho})

    def noise(k):
        return call("noise", {"k": k})

    def describe(exc):
        head = {"op": "error", "cls": type(exc).__name__, "msg": str(exc)[:2000],
                "eid": getattr(exc, "_taskrt_eid", None)}
        if isinstance(exc, OSError) and isinstance(exc.errno, int):
            head["errno"] = exc.errno
        if head["eid"] is None:
            # the driver's class it is an instance of, in the order the driver's main() tests them
            for name in ("CapOverrun", "BudgetError", "NonFiniteResult", "HarnessError"):
                if isinstance(exc, drv[name]):
                    head["drv"] = name
                    break
        return head

    head, got = ipc.recv(rfd)
    if head.get("op") != "import":
        return 0
    # The process-wide generators and torch settings start where the host's stand at this point,
    # as they did when the module was imported into the driver's own process.
    try:
        rng = ipc.unpack(head["rng"], got)
        torch.set_rng_state(rng["torch"])
        if rng.get("cuda") is not None and device.type == "cuda":
            torch.cuda.set_rng_state(rng["cuda"])
        np.random.set_state((rng["numpy"][0], rng["numpy"][1].numpy().astype(np.uint32), *rng["numpy"][2:]))
        version, internal, gauss = rng["python"]
        random.setstate((version, tuple(internal), gauss))
        ipc.apply_torch_settings(head["settings"])
        state["settings"] = ipc.torch_settings()
    except Exception as exc:  # noqa: BLE001 -- no editable code has run yet: the host's side
        ipc.send(wfd, {"op": "fatal", "msg": f"{type(exc).__name__}: {exc}"[:400]})
        return 0
    ipc.send(wfd, {"op": "ready", "device": str(device), "shm": shm.size if shm is not None else 0,
                   "shm_why": "" if shm is not None else ("no descriptor given" if args.shm_fd < 0 else ipc.Region.why)})
    head, got = ipc.recv(rfd, shm, device)
    if head.get("op") != "go":
        return 0
    try:
        import custom_solver            # the editable file
    except Exception as exc:  # noqa: BLE001 -- reported to the host, which ends the phase
        ipc.send(wfd, describe(exc))
        return 0
    except BaseException:
        _ENDED_BY_MODULE[0] = True
        raise
    try:
        names = list(inspect.signature(custom_solver.sample).parameters)
    except (TypeError, ValueError, AttributeError):
        names = None
    ipc.send(wfd, stamped({"op": "imported", "has_distill": callable(getattr(custom_solver, "distill", None)),
                           "has_sample": hasattr(custom_solver, "sample"), "sig": names}))

    while True:
        try:
            head, got = ipc.recv(rfd, shm, device)
        except ipc.Closed:
            return 0
        if head.get("op") != "batch":
            return 0
        if "static" in head:
            state["static"] = ipc.unpack(head["static"], got, device)
            state["names"] = head["names"]
        state["calls"] = int(head.get("calls", 0))
        latents = got[0].to(device)
        kw = {k: state["static"][k] for k in head["kw"] if k in state["static"]}
        if "noise" in head["kw"]:
            kw["noise"] = noise
        denoise = make_denoise()
        try:
            images = custom_solver.sample(latents, head["nfe"], head["sigma_min"], head["sigma_max"], grid,
                                          denoise, **kw)
        except Exception as exc:  # noqa: BLE001 -- reported to the host, which ends the phase
            ipc.send(wfd, describe(exc))
            return 0
        except BaseException:
            _ENDED_BY_MODULE[0] = True
            raise
        if not torch.is_tensor(images):
            ipc.send(wfd, stamped({"op": "return", "type": f"{type(images).__module__}.{type(images).__qualname__}"}))
        elif (images.dtype not in ipc._NAMES or images.layout != torch.strided or images.dim() > ipc.MAX_RANK
              or images.numel() * images.element_size() > ipc.MAX_PAYLOAD):
            ipc.send(wfd, stamped({"op": "return", "uncarried": ipc.tensor_kind(images),
                                   "shape": [int(s) for s in images.shape]}))
        else:
            ipc.send(wfd, stamped({"op": "return"}), [images])


def run() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rfd", type=int, required=True)
    ap.add_argument("--wfd", type=int, required=True)
    ap.add_argument("--pkg", required=True)
    ap.add_argument("--shm-fd", type=int, default=-1)
    ap.add_argument("--shm-size", type=int, default=0)
    args = ap.parse_args()
    ipc = None

    def fatal(msg):
        try:
            ipc.send(args.wfd, {"op": "fatal", "msg": str(msg)[:400]})
        except BaseException:  # noqa: BLE001 -- the status below says it as well
            pass
        os._exit(OURS_RC)

    try:
        import solver_ipc as ipc           # staged next to this file
        return main(args, ipc, fatal)
    except BaseException as exc:  # noqa: BLE001
        if _ENDED_BY_MODULE[0]:
            raise
        fatal(f"solver_worker.py: {type(exc).__name__}: {exc}")


if __name__ == "__main__":
    sys.exit(run())
