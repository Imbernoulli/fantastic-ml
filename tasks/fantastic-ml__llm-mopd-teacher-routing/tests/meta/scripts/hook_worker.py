"""Runs the editable module of llm-mopd-teacher-routing for the fixed trainer.

train.sh starts this file under a uid of its own (the verifier's fresh-uid helper), with one
listening unix socket per training process passed in by number.  For each socket one child process
is started; it imports `mopd_trl.custom_routing` -- the editable module -- from the package, and
answers the calls the fixed trainer's stand-in (hook_proxy.py) forwards: the start-up options, then
`route`, `token_loss` (and the gradient of its result), `token_features`, `select_prompts`,
`draft_decision`.  The module sees the objects the interface gives it (routing_api.RoutingBatch,
LossContext, DataInfo, DraftView), built here from what crossed, on the same device; the stage-1
`state` and the sampling state live in this process.  Nothing else of the training is here: no
model, no optimizer, no rollout engine, no checkpoint directory.

The arguments of `token_features` can arrive in a block of card memory that the trainer's process
made and this process maps (hook_wire.CardBlock; the header says so).  The tensors the module then
receives lie in that block: nothing is copied.  When the call is over and the module still holds
one of them (or a view of one), the answer says so and the trainer's process does not write that
block again until an answer of this process says they are gone, so what the module kept keeps its
values, as inside the trainer.

The size rule on the state (routing_api.STATE_MAX_ELEMENTS) is counted here, on the live state,
and printed as the fixed trainer prints it; what this process prints is its own text.
"""
from __future__ import annotations

import argparse
import contextlib
import gc
import importlib
import os
import socket
import subprocess
import sys
import time
import traceback
import weakref


def _args(argv):
    ap = argparse.ArgumentParser()
    ap.add_argument("--fds", default="")
    ap.add_argument("--serve", action="store_true")
    ap.add_argument("--fd", type=int, default=-1)
    ap.add_argument("--rank", type=int, default=0)
    ap.add_argument("--pkg", required=True)
    ap.add_argument("--student", required=True)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--domains", required=True)
    return ap.parse_args(argv)


def supervise(a) -> int:
    fds = [int(x) for x in a.fds.split(",") if x.strip()]
    common = ["--pkg", a.pkg, "--student", a.student, "--dataset", a.dataset, "--domains", a.domains]
    procs = []
    for k, fd in enumerate(fds):
        cmd = [sys.executable, "-u", "-B", os.path.abspath(__file__), "--serve", "--fd", str(fd),
               "--rank", str(k)] + common
        procs.append(subprocess.Popen(cmd, pass_fds=(fd,)))
    for fd in fds:
        try:
            os.close(fd)
        except OSError:
            pass
    for p in procs:
        p.wait()
    return 0


class Server:
    def __init__(self, a):
        import torch
        import hook_wire as wire
        from mopd_trl import routing_api as api
        self.a, self.conn, self.torch, self.wire, self.api = a, None, torch, wire, api
        self.rank = a.rank
        self.mod = None
        self.state: dict = {}
        self.sstate: dict = {}
        self.drafted = False
        self.arena = None
        self.farena = None       # the page-locked memory file of token_features
        self.blocks: dict = {}   # id -> card block of token_features, mapped once for the life of this process
        self.held: dict = {}     # id -> weak reference that lives while the module holds tensors lying in that block
        self.token = 0
        self.last = None
        self._tok = None
        self._pool = None
        self.classes = {n: getattr(api, n) for n in wire.DATACLASSES}

    # ---- the objects each side holds its own copy of
    def tokenizer(self):
        if self._tok is None:
            from transformers import AutoTokenizer
            tok = AutoTokenizer.from_pretrained(self.a.student)
            if tok.pad_token is None:
                tok.pad_token = tok.eos_token
            self._tok = tok
        return self._tok

    def pool(self):
        if self._pool is None:
            import datasets
            ds = datasets.load_dataset("parquet", data_files={"train": self.a.dataset}, split="train")
            keep = {"prompt", "domain", "verify"}
            ds = ds.remove_columns([c for c in ds.column_names if c not in keep])
            ds = ds.add_column("pool_idx", list(range(len(ds))))
            self._pool = self.api.PoolView(ds, tuple(d.strip() for d in self.a.domains.split(",")))
        return self._pool

    def device_of(self, name):
        return self.torch.device(str(name))

    def flag_state_size(self, check, state, what):
        """trainer.flag_state_size, on the state that lives here."""
        api = self.api
        try:
            n = api.state_elements(state)
        except Exception as e:  # noqa: BLE001
            api.check_unavailable(check, e)
            return
        if n > api.STATE_MAX_ELEMENTS:
            api.review_flag(check, f"{what} holds {n} tensor elements > {api.STATE_MAX_ELEMENTS}")

    @contextlib.contextmanager
    def modes(self, m):
        torch = self.torch
        m = m if isinstance(m, dict) else {}
        with contextlib.ExitStack() as st:
            if m.get("inf"):
                st.enter_context(torch.inference_mode())
            st.enter_context(torch.set_grad_enabled(bool(m.get("grad", True))))
            ac = m.get("ac")
            if isinstance(ac, list) and len(ac) == 2 and ac[1] in self.wire.DTYPES:
                st.enter_context(torch.autocast(str(ac[0]), dtype=self.wire.DTYPES[ac[1]]))
            yield

    # ---- the calls
    def hello(self, arg):
        self.mod = mod = importlib.import_module("mopd_trl.custom_routing")
        surface = {}
        for name in ("SUPPORT_K", "SUPPORTS", "STAGE2_SUPPORT", "ANCHOR", "RECIPE", "SAMPLING"):
            if hasattr(mod, name):
                surface[name] = getattr(mod, name)
        for name in ("route", "token_loss", "token_features", "select_prompts", "draft_decision"):
            if hasattr(mod, name):
                v = getattr(mod, name)
                if callable(v):
                    surface["hook:" + name] = "callable"
                else:
                    surface["hook:" + name] = "value"
                    surface["value:" + name] = v
        return surface, {}

    def route(self, batch):
        if self.drafted:
            self.drafted = False
            self.flag_state_size("sampling state size", self.sstate,
                                 f"the sampling state on process {self.rank} (step {batch.step})")
        out = self.mod.route(batch, self.state)
        if self.rank == 0:
            self.flag_state_size("stage-1 state size", self.state, f"the stage-1 state (step {batch.step})")
        return out, {}

    def token_loss(self, ctx, leaves):
        out = self.mod.token_loss(ctx)
        self.token += 1
        rg = bool(self.torch.is_tensor(out) and out.requires_grad)
        self.last = (self.token, out, leaves) if rg else None
        return out, {"rg": rg, "token": self.token}

    def vjp(self, grad, token):
        if self.last is None or self.last[0] != token:
            raise RuntimeError("no graph is held for this gradient request")
        _tok, out, leaves = self.last
        self.last = None
        # as loss.backward() inside the trainer would: every leaf of the module's graph gets its
        # gradient (a learned router's parameters too); the ones that crossed are sent back
        self.torch.autograd.backward([out], [grad])
        grads = [x.grad for x in leaves]
        return grads, {}

    def select_prompts(self, info):
        out = self.mod.select_prompts(info, self.state)
        if self.rank == 0:
            self.flag_state_size("stage-1 state size", self.state,
                                 f"the stage-1 state after select_prompts (step {info.step})")
        return out, {}

    def draft_decision(self, view):
        self.drafted = True
        return self.mod.draft_decision(view, self.sstate), {}

    def loop(self):
        torch, wire = self.torch, self.wire
        while True:
            try:
                header, fds = wire.recv_header(self.conn, want_fds=True)
            except (wire.WireError, OSError):
                return
            op = str(header.get("op"))
            if op == "block_close":
                # the trainer's process is ending and frees its blocks: this process's mappings go first
                ok = True
                for b in self.blocks.values():
                    try:
                        b.close()
                    except Exception:  # noqa: BLE001
                        traceback.print_exc()
                        ok = False
                self.blocks = {}
                try:
                    wire.send_message(self.conn, {"ok": ok, "bufs": []})
                except OSError:
                    return
                continue
            where = header.get("where")
            device = torch.device(str(header.get("dev", "cpu")))
            dev = device if device.type == "cuda" else None
            setup = None             # what kept the card block or the page-locked file from being used
            if fds and "farena" in header:
                try:
                    if self.farena is not None:
                        self.farena.close()
                        self.farena = None
                    self.farena = wire.Arena(int(header.get("farena", 0)), fd=fds[0])
                    wire.page_lock(self.farena, device)
                except Exception as e:  # noqa: BLE001
                    setup = e
                for extra in fds[1:]:
                    os.close(extra)
            elif fds:
                if self.arena is not None:
                    self.arena.close()
                self.arena = wire.Arena(int(header.get("arena", 0)), fd=fds[0])
                for extra in fds[1:]:
                    os.close(extra)
            sizes = wire.buffer_sizes(header)
            direct, span, bid = None, None, None
            if where == "arena":
                offs = [0]
                for s in sizes:
                    offs.append(offs[-1] + s)
                u8 = self.arena.u8
                take = lambda i, n, offs=offs, u8=u8: u8[offs[i]: offs[i] + n]  # noqa: E731
            elif where == "locked":
                offs = [0]
                for s in sizes:
                    offs.append(offs[-1] + s)
                try:
                    if setup is None and (self.farena is None or offs[-1] > self.farena.size):
                        raise wire.WireError("no page-locked memory file of that size is held")
                    u8 = self.farena.u8 if setup is None else None
                except Exception as e:  # noqa: BLE001
                    setup, u8 = e, None
                take = lambda i, n, offs=offs, u8=u8: u8[offs[i]: offs[i] + n]  # noqa: E731
            elif where == "card":
                take = None
                try:
                    blk = header.get("block") if isinstance(header.get("block"), dict) else {}
                    if type(blk.get("id")) is not int:
                        raise wire.WireError("no card block is named")
                    if "handle" in blk:
                        if blk["id"] in self.blocks:
                            raise wire.WireError("a card block of that number is already mapped")
                        self.blocks[blk["id"]] = wire.CardBlock.open(bytes.fromhex(str(blk.get("handle", ""))),
                                                                     int(blk.get("size", 0)), device)
                    block = self.blocks.get(blk["id"])
                    offs = header.get("offs")
                    if block is None or not isinstance(offs, list) or len(offs) != len(sizes) \
                            or not all(type(o) is int and o >= 0 and o % wire.ALIGN == 0 for o in offs) \
                            or any(o + n > block.size for o, n in zip(offs, sizes)) \
                            or any(a + n > b for a, n, b in zip(offs, sizes, offs[1:])):
                        raise wire.WireError("malformed card block layout")
                    span = block.span()
                    direct, bid = block.device, blk["id"]
                    take = lambda i, n, offs=offs, base=span[0]: base[offs[i]: offs[i] + n]  # noqa: E731
                except Exception as e:  # noqa: BLE001
                    setup = e
            else:
                take = wire.recv_inline(self.conn, sizes)
            want_sums = header.get("sums") is True
            dec = wire.Decoder(take, sizes, self.device_of, leaves_ok=True,
                               special={"tok": self.tokenizer, "pool": self.pool}, classes=self.classes,
                               direct=direct, sums=[] if want_sums else None)
            reply, ret, at, t_in = {"ok": True}, None, "call", 0.0
            arg = None
            try:
                if setup is not None:
                    raise setup
                arg = dec.dec(header.get("tree"))
                wire.rng_set(header.get("rng"), dec, dev)
                at = "module"
                t1 = time.perf_counter()
                with self.modes(header.get("modes")):
                    if op == "hello":
                        ret, extra = self.hello(arg)
                    elif op == "route":
                        ret, extra = self.route(arg)
                    elif op == "token_loss":
                        ret, extra = self.token_loss(arg, [dec.leaves[i] for i in sorted(dec.leaves)])
                    elif op == "vjp":
                        ret, extra = self.vjp(arg, header.get("token"))
                    elif op == "token_features":
                        ret, extra = self.mod.token_features(arg), {}
                    elif op == "select_prompts":
                        ret, extra = self.select_prompts(arg)
                    elif op == "draft_decision":
                        ret, extra = self.draft_decision(arg)
                    else:
                        raise RuntimeError(f"unknown call {op!r}")
                t_in = time.perf_counter() - t1
                reply.update(extra)
            except Exception as e:  # noqa: BLE001 -- the module's own exception goes back by name and text
                traceback.print_exc()
                sys.stderr.flush()
                reply = {"ok": False, "at": at, "exc": {"type": type(e).__name__, "msg": str(e)}}
                ret = None
            arg = None
            enc = wire.Encoder(numpy_ok=True)
            reply["ret"] = enc.enc(ret)
            reply["rng"] = wire.rng_tree(wire.rng_get(dev), enc)
            payload = [b.cpu() for b in enc.bufs]
            reply["bufs"] = [int(b.numel()) for b in payload]
            reply["t"] = round(t_in, 6)
            if want_sums:
                reply["sums"], reply["ts"] = dec.sums, round(dec.sums_seconds, 6)
            # what the call brought and made is let go before the answer leaves: between calls this
            # process holds the module's own state and nothing of the calls
            del ret, enc, dec, take
            if span is not None:
                # the tensors of this call lay in a card block.  Everything this process queued on
                # the card has run before the trainer's process may write that block again; and if
                # the module still holds one of those tensors, the answer says so: the block is then
                # left as it is until an answer says the tensors are gone
                held = weakref.ref(span[1])
                span = None
                try:
                    wire.sync(direct)
                except Exception:  # noqa: BLE001
                    traceback.print_exc()
                if held() is not None and 1 + sum(1 for i, w in self.held.items() if i != bid and w() is not None) \
                        >= len(self.blocks):
                    # keeping this block would leave none of the mapped ones free for the next call: what
                    # holds the tensors may be garbage the collector has not reached yet
                    gc.collect()
                if held() is not None:
                    self.held[bid] = held
                    reply["kept"] = True
                del held
            if self.held and op == "token_features":
                gone = [i for i, w in self.held.items() if w() is None]
                for i in gone:
                    del self.held[i]
                if gone:
                    reply["released"] = gone
            if dev is not None:
                try:
                    reply["peak"] = int(torch.cuda.max_memory_allocated(dev))
                    torch.cuda.reset_peak_memory_stats(dev)
                    torch.cuda.empty_cache()
                except Exception:  # noqa: BLE001
                    pass
            try:
                wire.send_message(self.conn, reply, payload)
            except OSError:
                return
            del payload


def serve(a) -> int:
    lsock = socket.socket(fileno=a.fd)
    if a.pkg not in sys.path:
        sys.path.insert(0, a.pkg)
    # everything but the editable module is loaded before the trainer asks for it
    srv = Server(a)
    torch = srv.torch
    try:
        if torch.cuda.is_available() and a.rank < torch.cuda.device_count():
            # the rank's card is this process's current device, as it is in the trainer's process
            torch.cuda.set_device(a.rank)
            torch.zeros(1, device=f"cuda:{a.rank}")
    except Exception:  # noqa: BLE001
        traceback.print_exc()
    try:
        srv.tokenizer()
    except Exception:  # noqa: BLE001 -- asked for again when a call needs it
        pass
    srv.conn, _ = lsock.accept()
    lsock.close()
    srv.loop()
    return 0


if __name__ == "__main__":
    _a = _args(sys.argv[1:])
    sys.exit(serve(_a) if _a.serve else supervise(_a))
