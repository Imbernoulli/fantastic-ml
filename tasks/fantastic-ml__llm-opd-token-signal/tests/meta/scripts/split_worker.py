"""The worker that runs the editable module for the fixed trainer.

scripts/train.sh starts the fixed trainer; the trainer's stand-in for the editable module
(scripts/split_proxy.py) starts this file under a uid of its own.  It imports the editable module
under its own name and answers the trainer's requests over two pipes: the start-up options,
stage 1, stage 2 and the gradient of a stage-2 result.  It is handed what the two functions are
handed and nothing else.  Everything here runs beside the submission's code, so the trainer's end
trusts nothing this file says.
"""
import argparse
import contextlib
import importlib
import importlib.util
import os
import random
import sys
import traceback

REDUCE_OPS = ("SUM", "PRODUCT", "MIN", "MAX", "BAND", "BOR", "BXOR")
OPTION_NAMES = ("SUPPORT_K", "RECIPE", "ANCHOR")
FUNCTION_NAMES = ("compute_per_token_signal", "compute_token_loss")
# Unused card memory that one stage-1 call may add to what this process holds before it is given back.
RELEASE_ABOVE = 512 << 20


def load_ipc(path):
    spec = importlib.util.spec_from_file_location("_mls_split_ipc", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class Worker:
    def __init__(self, ipc, ch, torch):
        self.ipc, self.ch, self.torch = ipc, ch, torch
        self.mod = None
        self.dist = {"initialized": False, "rank": 0, "world": 1}
        self.pending = None            # (call id, stage-2 result, leaves) until its gradient is asked for
        self.tok_cache = {}
        self.in_call = False
        self.released = 0              # times the unused card memory was given back after a stage-1 call
        self.growth = 0                # largest growth of the unused card memory over one stage-1 call, bytes

    # ---- devices -----------------------------------------------------------------------------
    def device(self, name):
        torch = self.torch
        dev = torch.device(name)
        if dev.type == "cuda" and not (torch.cuda.is_available() and (dev.index or 0) < torch.cuda.device_count()):
            raise RuntimeError("the trainer's device %s is not available to the worker" % name)
        if dev.type == "cuda" and dev.index is not None:
            # The card is this process's current CUDA device, as it is the training process's.
            torch.cuda.set_device(dev.index)
        return dev

    def where(self, t, dev):
        """How the trainer's end places a tensor of this side: on the call's device or on the CPU."""
        if t.device == dev:
            return "same"
        if t.device.type == "cpu":
            return "cpu"
        raise self.ipc.Uncrossable("a tensor on %s while the call's device is %s" % (t.device, dev))

    # ---- the process state the trainer's process had at the call -----------------------------
    def set_rng(self, rng, bufs, dev):
        torch = self.torch
        if not rng:
            return
        if rng.get("py") is not None:
            st = rng["py"]
            random.setstate((st[0], tuple(st[1]), st[2]))
        if rng.get("np") is not None:
            import numpy as np
            st = rng["np"]
            np.random.set_state((st[0], np.array(st[1], dtype=np.uint32), st[2], st[3], st[4]))
        if rng.get("torch") is not None:
            torch.set_rng_state(self.ipc.tensor_from(rng["torch_meta"], bufs[rng["torch"]]).clone())
        if rng.get("cuda") is not None and dev.type == "cuda":
            torch.cuda.set_rng_state(self.ipc.tensor_from(rng["cuda_meta"], bufs[rng["cuda"]]).clone(), dev)

    def get_rng(self, sent, bufs, dev, out_tensors):
        """The generator states that differ from the ones the call started with."""
        torch = self.torch
        rng = {}
        if not sent:
            return rng
        if sent.get("py") is not None:
            st = random.getstate()
            cur = [st[0], list(st[1]), st[2]]
            if cur != sent["py"]:
                rng["py"] = cur
        if sent.get("np") is not None:
            import numpy as np
            st = np.random.get_state()
            cur = [st[0], [int(x) for x in st[1]], int(st[2]), int(st[3]), float(st[4])]
            if cur != sent["np"]:
                rng["np"] = cur
        if sent.get("torch") is not None:
            meta, buf = self.ipc.tensor_bytes(torch.get_rng_state())
            if bytes(buf) != bytes(bufs[sent["torch"]]):
                rng["torch"], rng["torch_meta"] = len(out_tensors), meta
                out_tensors.append((meta, buf))
        if sent.get("cuda") is not None and dev.type == "cuda":
            meta, buf = self.ipc.tensor_bytes(torch.cuda.get_rng_state(dev))
            if bytes(buf) != bytes(bufs[sent["cuda"]]):
                rng["cuda"], rng["cuda_meta"] = len(out_tensors), meta
                out_tensors.append((meta, buf))
        return rng

    def apply_flags(self, fl):
        """The numeric switches of the trainer's process; one is set only where it differs here."""
        torch = self.torch
        have = self.ipc.read_flags()
        diff = {k: v for k, v in fl.items() if k in have and have[k] != v}
        if not diff:
            return
        try:
            if "threads" in diff:
                torch.set_num_threads(int(diff["threads"]))
            if diff.get("default_dtype") in self.ipc.DTYPES:
                torch.set_default_dtype(self.ipc.DTYPES[diff["default_dtype"]])
            if "matmul_precision" in diff:
                torch.set_float32_matmul_precision(diff["matmul_precision"])
            if "tf32_matmul" in diff:
                torch.backends.cuda.matmul.allow_tf32 = bool(diff["tf32_matmul"])
            if "tf32_cudnn" in diff:
                torch.backends.cudnn.allow_tf32 = bool(diff["tf32_cudnn"])
            if "cudnn_benchmark" in diff:
                torch.backends.cudnn.benchmark = bool(diff["cudnn_benchmark"])
            if "cudnn_deterministic" in diff:
                torch.backends.cudnn.deterministic = bool(diff["cudnn_deterministic"])
            if "deterministic" in diff or "deterministic_warn_only" in diff:
                torch.use_deterministic_algorithms(bool(fl.get("deterministic", False)),
                                                   warn_only=bool(fl.get("deterministic_warn_only", False)))
        except Exception as exc:      # the call goes on without the switch
            print("[split-worker] numeric switch not applied (%s): %s" % (", ".join(sorted(diff)), exc), flush=True)

    @contextlib.contextmanager
    def context(self, ctx):
        """Grad mode and autocast as the trainer's process had them at the call."""
        torch = self.torch
        self.apply_flags(ctx.get("flags") or {})
        with contextlib.ExitStack() as stack:
            if ctx.get("inference"):
                stack.enter_context(torch.inference_mode())
            stack.enter_context(torch.set_grad_enabled(bool(ctx.get("grad", True))))
            for dev_type, (enabled, dtype) in sorted((ctx.get("autocast") or {}).items()):
                if not enabled or dtype not in self.ipc.DTYPES:
                    continue
                stack.enter_context(torch.autocast(device_type=dev_type, dtype=self.ipc.DTYPES[dtype]))
            yield

    # ---- torch.distributed, as the trainer's process sees it ---------------------------------
    def install_distributed(self):
        torch = self.torch
        try:
            import torch.distributed as dist
        except Exception:
            return
        worker = self
        names = ("is_initialized", "get_rank", "get_world_size", "all_reduce", "barrier", "broadcast",
                 "all_gather")
        orig = {name: getattr(dist, name) for name in names if hasattr(dist, name)}

        def bridged():
            return worker.in_call and worker.dist["initialized"]

        def remote(fn, tensors, **extra):
            head = {"op": "dist", "fn": fn, "cuda": [t.device.type == "cuda" for t in tensors]}
            head.update(extra)
            worker.ch.send(head, [worker.ipc.tensor_bytes(t) for t in tensors])
            reply, bufs = worker.ch.recv()
            if reply.get("op") != "dist_done":
                raise RuntimeError("the trainer did not carry out torch.distributed.%s: %s"
                                   % (fn, reply.get("error", "no reason given")))
            return reply, bufs

        def plain_group(group, async_op=False):
            if group is not None and group is not getattr(dist.group, "WORLD", object()):
                raise NotImplementedError("only the default process group is available to the editable module")
            if async_op:
                raise NotImplementedError("async_op is not available to the editable module")

        def is_initialized():
            return True if bridged() else orig["is_initialized"]()

        def get_rank(group=None):
            if bridged():
                plain_group(group)
                return int(worker.dist["rank"])
            return orig["get_rank"]() if group is None else orig["get_rank"](group)

        def get_world_size(group=None):
            if bridged():
                plain_group(group)
                return int(worker.dist["world"])
            return orig["get_world_size"]() if group is None else orig["get_world_size"](group)

        def all_reduce(tensor, op=dist.ReduceOp.SUM, group=None, async_op=False):
            if not bridged():
                return orig["all_reduce"](tensor, op=op, group=group, async_op=async_op)
            plain_group(group, async_op)
            ops = [n for n in REDUCE_OPS if getattr(dist.ReduceOp, n, None) == op]
            if not ops:
                raise NotImplementedError("reduce op %r is not available to the editable module" % (op,))
            reply, bufs = remote("all_reduce", [tensor], redop=ops[0])
            with torch.no_grad():
                tensor.copy_(worker.ipc.tensor_from(reply["_tensors"][0], bufs[0]).to(tensor.device))
            return None

        def barrier(group=None, async_op=False, device_ids=None):
            if not bridged():
                return orig["barrier"](group=group, async_op=async_op, device_ids=device_ids)
            plain_group(group, async_op)
            remote("barrier", [])
            return None

        def broadcast(tensor, src, group=None, async_op=False):
            if not bridged():
                return orig["broadcast"](tensor, src, group=group, async_op=async_op)
            plain_group(group, async_op)
            reply, bufs = remote("broadcast", [tensor], src=int(src))
            with torch.no_grad():
                tensor.copy_(worker.ipc.tensor_from(reply["_tensors"][0], bufs[0]).to(tensor.device))
            return None

        def all_gather(tensor_list, tensor, group=None, async_op=False):
            if not bridged():
                return orig["all_gather"](tensor_list, tensor, group=group, async_op=async_op)
            plain_group(group, async_op)
            reply, bufs = remote("all_gather", [tensor])
            if len(bufs) != len(tensor_list):
                raise RuntimeError("all_gather: %d tensors for a list of %d" % (len(bufs), len(tensor_list)))
            with torch.no_grad():
                for dst, meta, buf in zip(tensor_list, reply["_tensors"], bufs):
                    dst.copy_(worker.ipc.tensor_from(meta, buf).to(dst.device))
            return None

        table = {"is_initialized": is_initialized, "get_rank": get_rank, "get_world_size": get_world_size,
                 "all_reduce": all_reduce, "barrier": barrier, "broadcast": broadcast, "all_gather": all_gather}
        for name, fn in table.items():
            if name in orig:
                setattr(dist, name, fn)

    # ---- the start-up options, as plain data --------------------------------------------------
    def describe(self, v, depth=0):
        if v is None:
            return {"k": "none"}
        if isinstance(v, bool):
            return {"k": "bool", "v": bool(v)}
        if isinstance(v, int):
            return {"k": "int", "v": str(int(v))}
        if isinstance(v, float):
            return {"k": "float", "v": float(v).hex()}
        if isinstance(v, str):
            return {"k": "str", "v": str.__str__(v)}
        if isinstance(v, dict) and depth < 2 and len(v) <= 256:
            return {"k": "dict", "items": [[self.describe(key, depth + 1), self.describe(val, depth + 1)]
                                           for key, val in v.items()]}
        return self.describe_other(v)

    @staticmethod
    def describe_other(v):
        try:
            rep = repr(v)[:300]
        except Exception:
            rep = "<unprintable %s>" % type(v).__name__
        try:
            truthy = bool(v)
        except Exception:
            truthy = True
        t = type(v)
        return {"k": "other", "repr": rep, "truthy": truthy,
                "type_name": str(getattr(t, "__name__", "object"))[:200],
                "type_module": str(getattr(t, "__module__", "builtins"))[:200],
                "type_qualname": str(getattr(t, "__qualname__", getattr(t, "__name__", "object")))[:200]}

    # ---- the tokenizer -------------------------------------------------------------------------
    def tokenizer(self, spec):
        if spec is None:
            return None
        key = spec["dir"]
        if key not in self.tok_cache:
            from transformers import AutoTokenizer
            tok = AutoTokenizer.from_pretrained(spec["dir"])
            for attr, value in (spec.get("attrs") or {}).items():
                try:
                    setattr(tok, attr, value)
                except Exception:
                    pass
            fp = self.ipc.tokenizer_fingerprint(tok)
            if fp != spec["fingerprint"]:
                diff = sorted(k for k in set(fp) | set(spec["fingerprint"]) if fp.get(k) != spec["fingerprint"].get(k))
                raise self.ipc.Uncrossable("the tokenizer: its copy for the editable module differs from the "
                                           "trainer's in %s" % ", ".join(diff))
            self.tok_cache[key] = tok
        return self.tok_cache[key]

    # ---- requests ------------------------------------------------------------------------------
    def op_import(self, head, bufs):
        dev = self.device(head.get("device", "cpu"))
        self.apply_flags(head.get("flags") or {})
        self.set_rng(head.get("rng"), bufs, dev)
        self.mod = importlib.import_module(head["module"])
        options = {}
        for name in OPTION_NAMES:
            try:
                value = getattr(self.mod, name)
            except AttributeError:
                continue
            options[name] = self.describe(value)
        has = [name for name in FUNCTION_NAMES if hasattr(self.mod, name)]
        out = []
        rng = self.get_rng(head.get("rng"), bufs, dev, out)
        self.ch.send({"op": "done", "options": options, "has": has, "rng": rng}, out)

    def op_stage1(self, head, bufs):
        ipc = self.ipc
        dev = self.device(head["device"])
        a = head["args"]
        metas = head["_tensors"]

        def tin(idx):
            return ipc.tensor_from(metas[idx], bufs[idx], dev)

        kwargs = {name: tin(idx) for name, idx in a["tensors"].items()}
        sent = dict(kwargs)
        support = None
        if a.get("support") is not None:
            support = {}
            for name, fields in a["support"].items():
                support[name] = {f: tin(idx) for f, idx in fields.items()}
                for f, t in support[name].items():
                    sent["support.%s.%s" % (name, f)] = t
        tok = self.tokenizer(a.get("tokenizer"))
        tok_before = ipc.tokenizer_fingerprint(tok, full=False) if tok is not None else None
        kwargs.update(solutions=a["solutions"], step=a["step"], total_steps=a["total_steps"],
                      completion_texts=a["completion_texts"], tokenizer=tok, support=support)
        for name in a.get("absent", []):
            kwargs[name] = None
        versions = {k: t._version for k, t in sent.items()}
        shape_of = None if support is None else {n: {f: id(t) for f, t in d.items()} for n, d in support.items()}
        self.set_rng(head.get("rng"), bufs, dev)
        with self.context(head["ctx"]):
            fn = getattr(self.mod, "compute_per_token_signal")
            out = fn(**kwargs)
        if tok is not None and ipc.tokenizer_fingerprint(tok, full=False) != tok_before:
            raise ipc.Uncrossable("a change to the tokenizer object the editable module was handed")
        if support is not None and shape_of != {n: {f: id(t) for f, t in d.items()} for n, d in support.items()}:
            raise ipc.Uncrossable("a change to the entries of the `support` dict the editable module was handed")

        tensors = []

        def tout(t):
            tensors.append(ipc.tensor_bytes(t))
            return len(tensors) - 1

        def value(v):
            if self.torch.is_tensor(v):
                return {"k": "tensor", "at": self.where(v, dev), "idx": tout(v)}
            return {"k": "obj", "type_name": type(v).__name__[:200]}

        ret = {"tuple": False}
        signal, extras = out, None
        if isinstance(out, tuple):
            ret["tuple"] = True
            ret["len"] = len(out)
            ret["second_is_dict"] = len(out) == 2 and isinstance(out[1], dict)
            if ret["second_is_dict"]:
                signal, extras = out
        if not ret["tuple"] or ret.get("second_is_dict"):
            ret["signal"] = value(signal)
        if extras is not None:
            entries = []
            for name, v in extras.items():
                key = {"k": "str", "v": str.__str__(name)} if isinstance(name, str) else self.describe_other(name)
                entries.append([key, value(v)])
            ret["extras"] = entries
        mutated = {k: tout(t) for k, t in sent.items() if t._version != versions[k]}
        rng = self.get_rng(head.get("rng"), bufs, dev, tensors)
        self.ch.send({"op": "done", "ret": ret, "mutated": mutated, "rng": rng}, tensors)

    def op_stage2(self, head, bufs):
        ipc, torch = self.ipc, self.torch
        dev = self.device(head["device"])
        a = head["args"]
        metas = head["_tensors"]
        self.pending = None

        def tin(idx):
            return ipc.tensor_from(metas[idx], bufs[idx], dev)

        const = {name: tin(idx) for name, idx in a["tensors"].items()}
        leaves = []
        with self.context(head["ctx"]):
            grad_inputs = {}
            if a["student_logp_grad"]:
                leaf = const.pop("student_logp").requires_grad_(True)
                leaves.append(leaf)
                student_logp = leaf.clone()
                grad_inputs["student_logp"] = student_logp
            else:
                student_logp = const["student_logp"]
            old = student_logp.detach() if a["old_is_self"] else const["old"]
            # The fixed trainer's own lines (mls_signal_trainer.py, _compute_loss), on this side's copy
            # of the student's log-probabilities.
            coef_1 = torch.exp(student_logp - old)
            coef_2 = torch.clamp(coef_1, 1 - a["eps_low"], 1 + a["eps_high"])
            if a["delta"] is not None:
                coef_1 = torch.clamp(coef_1, max=a["delta"])

            def pg_loss(adv):
                per_token_loss1 = coef_1 * adv
                per_token_loss2 = coef_2 * adv
                return -torch.min(per_token_loss1, per_token_loss2)

            support = None
            if a.get("support") is not None:
                support = {}
                for name, fields in a["support"].items():
                    entry = {}
                    for f, idx in fields.items():
                        t = tin(idx)
                        if f == "student_logp" and a["support_grad"].get(name):
                            t = t.requires_grad_(True)
                            leaves.append(t)
                            t = t.clone()
                            grad_inputs["support.%s.student_logp" % name] = t
                        else:
                            const["support.%s.%s" % (name, f)] = t
                        entry[f] = t
                    support[name] = entry
            extras = {name: tin(idx) for name, idx in a["extras"]}
            rollout = {name: tin(idx) for name, idx in a["rollout"]}
            for name, t in extras.items():
                const["extras." + name] = t
            for name, t in rollout.items():
                const["rollout." + name] = t
            versions = {k: t._version for k, t in const.items()}
            grad_versions = {k: t._version for k, t in grad_inputs.items()}
            self.set_rng(head.get("rng"), bufs, dev)
            fn = getattr(self.mod, "compute_token_loss")
            out = fn(advantage=const["advantage"], student_logp=student_logp, pg_loss=pg_loss,
                     extras=extras, rollout=rollout, support=support,
                     completion_ids=const["completion_ids"], completion_mask=const["completion_mask"],
                     step=a["step"], total_steps=a["total_steps"])
        for k, t in grad_inputs.items():
            if t._version != grad_versions[k]:
                raise ipc.Uncrossable("an in-place change of %s, an input that carries the gradient" % k)
        tensors = []
        if torch.is_tensor(out):
            tensors.append(ipc.tensor_bytes(out))
            ret = {"k": "tensor", "at": self.where(out, dev), "idx": 0, "requires_grad": bool(out.requires_grad)}
            if out.requires_grad:
                self.pending = (head["call"], out, leaves)
        else:
            ret = {"k": "obj", "type_name": type(out).__name__[:200]}
        mutated = {}
        for k, t in const.items():
            if t._version != versions[k]:
                tensors.append(ipc.tensor_bytes(t))
                mutated[k] = len(tensors) - 1
        rng = self.get_rng(head.get("rng"), bufs, dev, tensors)
        self.ch.send({"op": "done", "ret": ret, "mutated": mutated, "rng": rng}, tensors)

    def op_backward(self, head, bufs):
        ipc, torch = self.ipc, self.torch
        if self.pending is None or self.pending[0] != head["call"]:
            raise ipc.Uncrossable("a gradient for call %r, whose graph is not held" % (head.get("call"),))
        _, out, leaves = self.pending
        self.pending = None
        grad_out = ipc.tensor_from(head["_tensors"][0], bufs[0], out.device)
        # As in the trainer's process: the gradient reaches every leaf of the graph, the editable
        # module's own ones included; the trainer is sent the gradient at the tensors it handed over.
        torch.autograd.backward([out], [grad_out])
        tensors, table = [], []
        for leaf in leaves:
            if leaf.grad is None:
                table.append(None)
            else:
                tensors.append(ipc.tensor_bytes(leaf.grad))
                table.append(len(tensors) - 1)
        self.ch.send({"op": "done", "grads": table}, tensors)

    # ---- card memory a stage-1 call leaves behind ----------------------------------------------
    def unused(self, head):
        """Card memory this process holds and does not use, in bytes; None when the call is not on a card."""
        try:
            dev = self.torch.device(head["device"])
            if dev.type != "cuda":
                return None
            return self.torch.cuda.memory_reserved(dev) - self.torch.cuda.memory_allocated(dev)
        except Exception:
            return None

    def give_back(self, head, before):
        """After a stage-1 call, its answer sent and its own tensors dropped: when the call left this
        process holding much more unused card memory than it held before the call, that memory goes
        back to the card, where the training process can use it for the rest of the step.  Nothing
        in use is touched and no value changes; a module whose stage 1 leaves no such growth never
        reaches the release, whatever it keeps for stage 2.  A failure here changes nothing."""
        try:
            after = self.unused(head)
            if before is None or after is None:
                return
            self.growth = max(self.growth, after - before)
            if after - before > RELEASE_ABOVE:
                self.torch.cuda.empty_cache()
                self.released += 1
                left = self.unused(head)
                print("[split-worker] unused card memory given back after stage 1 of step %s: %d MiB"
                      % (head["args"].get("step"), (after - (left or 0)) >> 20), flush=True)
        except Exception:
            pass

    def serve(self):
        ops = {"import": self.op_import, "stage1": self.op_stage1, "stage2": self.op_stage2,
               "backward": self.op_backward}
        while True:
            try:
                head, bufs = self.ch.recv()
            except self.ipc.WireError:
                return 0                       # the trainer is gone
            op = head.get("op")
            if op == "bye":
                return 0
            if op not in ops:
                self.ch.send({"op": "failed", "kind": "protocol", "error": "unknown request %r" % (op,)})
                continue
            self.dist = head.get("dist") or {"initialized": False, "rank": 0, "world": 1}
            self.in_call = True
            try:
                held = self.unused(head) if op == "stage1" else None
                ops[op](head, bufs)
                if op == "stage1":
                    self.give_back(head, held)
            except self.ipc.Uncrossable as exc:
                self.ch.send({"op": "failed", "kind": "uncrossable", "error": str(exc)[:500]})
            except self.ipc.WireError:
                return 0
            except BaseException as exc:       # the editable module's own failure, or this file's
                traceback.print_exc()
                sys.stderr.flush()
                self.ch.send({"op": "failed", "kind": "exception",
                              "error": ("%s: %s" % (type(exc).__name__, exc))[:500]})
                if isinstance(exc, (KeyboardInterrupt, SystemExit)):
                    return 1
            finally:
                self.in_call = False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fd-in", type=int, required=True)
    ap.add_argument("--fd-out", type=int, required=True)
    ap.add_argument("--ipc", required=True)
    ap.add_argument("--sys-path0", default="")
    a = ap.parse_args()
    # The editable module is imported as the trainer's process imports it: the trainer's script
    # directory first on sys.path, this file's directory not on it.
    here = os.path.dirname(os.path.abspath(__file__))
    sys.path[:] = [p for p in sys.path if os.path.abspath(p or ".") != here]
    if a.sys_path0:
        sys.path.insert(0, a.sys_path0)
    import torch
    ipc = load_ipc(a.ipc)
    worker = Worker(ipc, ipc.Channel(a.fd_in, a.fd_out), torch)
    worker.install_distributed()
    code = worker.serve()
    try:
        print("[split-worker] unused card memory given back after stage 1: %d time(s); largest growth over one "
              "stage-1 call: %d MiB" % (worker.released, worker.growth >> 20), flush=True)
    except Exception:
        pass
    return code


if __name__ == "__main__":
    sys.exit(main())
