"""Stand-in for `mopd_trl/custom_routing.py` in the fixed trainer's own copy of the package.

The fixed trainer (train.py, trainer.py, hooks.py, routing_api.py, verifiers.py) runs from a copy
that train.sh checks against the recorded hashes, in a process tree that never imports the editable
module.  This file is installed in that copy under the editable module's name.  The editable module
itself is imported by `hook_worker.py`, one process per training process, under another uid; every
call the trainer makes into "the module" is forwarded there over a unix socket (hook_wire.py) and
what comes back is handed to the trainer, whose own checks then run on it:

    start-up options   read from the worker once, at import; routing_api.load_options /
                       load_hook_options validate them here
    route              the worker gets the RoutingBatch, returns the advantage (and extras);
                       trainer.check_route_output and the extras size rule run here
    token_loss         the worker gets the LossContext; the values of `logp` / `support_logp` cross
                       and become leaves there; the per-token loss comes back, and its gradient
                       with respect to those leaves is fetched when the trainer back-propagates
    token_features, select_prompts, draft_decision   likewise; hooks.py / trainer.py validate here

The arguments of `token_features` are the log-probabilities of every model over the whole
vocabulary for one chunk of one row, about 1.5 GB on the card, once per chunk.  How they reach the
worker is fixed before either part of the run starts (hook_split.py probes it and hands the answer
to this process as MOPD_SPLIT_CROSSING) and stays the same for the whole run:

    card     this process copies them, card to card, into a block of card memory that it allocated
             for this alone and that the worker's process maps (hook_wire.CardBlock).  A block is
             never freed while this process lives, and never used for anything else: when the
             module keeps tensors of a call, that call's block is left alone until the worker says
             they are gone, and the next call gets another
    locked   they go through a memory file of their own whose pages both processes page-locked
    file     they go through the arena, as the arguments of every other call do (the run of a
             module whose text does not name the hook: one that does is not started this way
             where neither of the two ways above works)

Either way this process only writes there.  What the hook returns comes back on the socket, as
every return value does, and the trainer's checks run on it here.  A block or file that cannot be
made or mapped during the run is a call that could not be carried (UNSERVED below).

The `state` of stage 1 and the sampling state live in the worker.  The random state (torch on the
CPU and on the training device, `random`, numpy) is handed to the worker with each call and taken
back after it, so a module that draws random numbers draws the same ones as inside the trainer.

What this process records for train.sh, in a directory only its own uid can write
($MOPD_SPLIT_NOTES/rank<k>.notes, one line each):
    STOP <json reason>        the fixed side stopped the run (routing_api.stop_run)
    FLAG <json [check, evidence]>   a size rule recorded by the fixed side (routing_api.review_flag)
    UNAVAILABLE <json ...>    a record-only check of the fixed side that could not run
    UNSERVED <json reason>    a call could not be carried this way (the module raised, the worker
                              went away, a value does not cross): train.sh then trains the old way
    CRASH <json text>         an exception nothing caught in this process
    STATS <json>              per hook: calls, bytes out and in, seconds (and the seconds the
                              worker says the module itself took); the largest amount of card
                              memory in use that is not this process's own (its allocator's and
                              the card blocks it made, except those the module keeps tensors
                              of), read before a call; the card's size, the
                              least free memory seen before a call and this process's allocator
                              peaks; with MOPD_SPLIT_VALUES=1, how many of the tensors handed to
                              token_features arrived with the sums they left with
"""
from __future__ import annotations

import json
import os
import socket
import sys
import threading
import time

import torch

from . import hook_wire as wire
from . import routing_api as api

_RANK = int(os.environ.get("LOCAL_RANK", "0") or 0)
_CH = os.environ.get("MOPD_SPLIT_CH", "")
_NOTES = os.environ.get("MOPD_SPLIT_NOTES", "")
_HELLO_WAIT = float(os.environ.get("MOPD_SPLIT_HELLO_WAIT", "1800"))

# how the arguments of token_features cross: decided by hook_split.py's probe before this process
# and the worker's were started
_MODE = os.environ.get("MOPD_SPLIT_CROSSING", "file")
if _MODE not in ("card", "locked"):
    _MODE = "file"
_VALUES = os.environ.get("MOPD_SPLIT_VALUES", "") == "1"

_lock = threading.RLock()
_sock = None
_arena = None
_blocks: dict = {}       # "card": id -> every block this process made (none is freed before it ends)
_spans: dict = {}        # id -> (flat uint8 tensor over the block, the object its storage keeps alive)
_idle: list = []         # ids of blocks no call is using and the module holds nothing of
_held: set = set()       # ids of blocks the module kept tensors of: not written until the worker says they are gone
_used = [None]           # the id of the block the call in progress was written into
_farena = None           # "locked": the page-locked memory file of token_features
_card = {"total": -1, "free_min": -1, "blocks": 0, "kept": 0, "block_bytes": 0}
_card_dev = [None]
_values = {"calls": 0, "tensors": 0, "equal": 0, "unequal": 0, "seconds": 0.0, "first_unequal": ""}
_stats: dict = {}
_rest_peak = {"bytes": -1, "at": ""}
_worker_peak = [-1]
_flushes = [0]
_FREE_MIN = 1 << 30
_last_stats_write = [0.0]
_unserved = [False]


# --------------------------------------------------------------------------- notes
def _note(kind: str, payload) -> None:
    if not _NOTES:
        return
    try:
        fd = os.open(os.path.join(_NOTES, f"rank{_RANK}.notes"),
                     os.O_WRONLY | os.O_CREAT | os.O_APPEND | getattr(os, "O_NOFOLLOW", 0), 0o600)
        try:
            os.write(fd, (kind + " " + json.dumps(payload) + "\n").encode())
        finally:
            os.close(fd)
    except OSError:
        pass


def _write_stats(force: bool = False) -> None:
    now = time.time()
    if not force and now - _last_stats_write[0] < 30.0:
        return
    _last_stats_write[0] = now
    card = dict(_card, reserved_peak=-1, allocated_peak=-1)
    try:
        if _card_dev[0] is not None:
            card["reserved_peak"] = int(torch.cuda.max_memory_reserved(_card_dev[0]))
            card["allocated_peak"] = int(torch.cuda.max_memory_allocated(_card_dev[0]))
    except Exception:  # noqa: BLE001 -- a record
        pass
    stats = {"rank": _RANK, "hooks": _stats, "card_rest_bytes": _rest_peak["bytes"],
             "card_rest_at": _rest_peak["at"], "worker_said_peak_bytes": _worker_peak[0],
             "cache_releases": _flushes[0], "arena_bytes": _arena.size if _arena is not None else 0,
             "locked_file_bytes": _farena.size if _farena is not None else 0,
             "crossing": _MODE, "card": card, "t": round(now, 1)}
    if _VALUES:
        stats["values"] = _values
    _note("STATS", stats)


class _Unserved(RuntimeError):
    """A call of the editable module that this arrangement could not carry."""


def _unserve(reason: str):
    if not _unserved[0]:
        _unserved[0] = True
        _note("UNSERVED", str(reason)[:600])
    _write_stats(force=True)


def _raise_as(type_name: str, message: str):
    """The module's own exception, by name and text, so the trainer's report reads as it would have."""
    name = type_name if str(type_name).isidentifier() else "Exception"
    cls = type(name, (Exception,), {})
    raise cls(message)


# the fixed side's verdicts and records, noted where only this uid can write
_orig_stop, _orig_flag, _orig_unavailable = api.stop_run, api.review_flag, api.check_unavailable


def _stop_run(reason, code=86):
    _note("STOP", str(reason)[:1000])
    _write_stats(force=True)
    _orig_stop(reason, code)


def _review_flag(check, evidence):
    if check not in api._FLAGGED:
        _note("FLAG", [str(check)[:100], str(evidence)[:250]])
    _orig_flag(check, evidence)


def _check_unavailable(check, err):
    if "unavailable:" + check not in api._FLAGGED:
        _note("UNAVAILABLE", [str(check)[:100], f"{type(err).__name__}: {str(err)[:200]}"])
    _orig_unavailable(check, err)


api.stop_run, api.review_flag, api.check_unavailable = _stop_run, _review_flag, _check_unavailable

_orig_excepthook = sys.excepthook


def _excepthook(tp, val, tb):
    try:
        _note("CRASH", f"{getattr(tp, '__name__', tp)}: {str(val)[:300]}")
        _write_stats(force=True)
    finally:
        _orig_excepthook(tp, val, tb)


sys.excepthook = _excepthook


# --------------------------------------------------------------------------- transport
def _connect():
    path = os.path.join(_CH, f"r{_RANK}.sock")
    deadline = time.time() + 120.0
    while True:
        s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        try:
            s.connect(path)
            return s
        except OSError as e:
            s.close()
            if time.time() > deadline:
                _unserve(f"start-up: no connection to the worker of process {_RANK}: {e}")
                raise _Unserved(f"no connection to the worker of process {_RANK}: {e}") from e
            time.sleep(0.5)


def _modes(device) -> dict:
    m = {"grad": bool(torch.is_grad_enabled()), "inf": bool(torch.is_inference_mode_enabled())}
    try:
        kind = device.type if device is not None else "cpu"
        if torch.is_autocast_enabled(kind):
            m["ac"] = [kind, str(torch.get_autocast_dtype(kind)).replace("torch.", "")]
    except Exception:  # noqa: BLE001 -- an older torch without the per-device query: autocast is not carried
        pass
    return m


def _device_of(name):
    try:
        d = torch.device(str(name))
    except Exception as e:  # noqa: BLE001
        raise wire.WireError(f"unknown device {name!r}") from e
    if d.type == "cuda" and (d.index is None or d.index >= torch.cuda.device_count()):
        raise wire.WireError(f"no device {name!r} here")
    if d.type not in ("cpu", "cuda"):
        raise wire.WireError(f"unknown device {name!r}")
    return d


def _blocks_bytes(device, kept: bool = True) -> int:
    """Card memory this process holds in card blocks (on `device`; on every card when None);
    with kept=False, without the blocks the module keeps tensors of."""
    return sum(b.size for i, b in _blocks.items()
               if (device is None or b.device == device) and (kept or i not in _held))


def _place_block(bufs, sizes, device, header, room):
    """"card": this call's buffers into a block, card to card.  One block serves every call: it is
    made at the first one (for `room` bytes when the call says how much the largest one needs).
    Another is made only for a call that does not fit, or while the module holds tensors of an
    earlier call (those blocks are not written)."""
    device = wire.card_device(device)
    offs, end = [], 0
    for n in sizes:
        offs.append(end)
        end = wire.round_up(end + n, wire.ALIGN)
    bid = next((i for i in _idle if _blocks[i].size >= end and _blocks[i].device == device), None)
    if bid is not None:
        _idle.remove(bid)
        header["block"] = {"id": bid}
    else:
        size = wire.round_up(max(end, room))
        try:
            blk = wire.CardBlock.create(size, device)
        except wire.WireError:
            # what this process's allocator holds unused goes back to the driver, then once more
            torch.cuda.empty_cache()
            _flushes[0] += 1
            blk = wire.CardBlock.create(size, device)
        bid = len(_blocks) + 1
        _blocks[bid] = blk
        _spans[bid] = blk.span()
        _card["blocks"] += 1
        _card["block_bytes"] = max(_card["block_bytes"], _blocks_bytes(None))
        header["block"] = {"id": bid, "handle": blk.handle.hex(), "size": blk.size}
    _used[0] = bid
    u8 = _spans[bid][0]
    for b, n, off in zip(bufs, sizes, offs):
        if n:
            u8[off: off + n].copy_(b)
    # the other process reads the block: these copies have ended before it is told of them
    wire.sync(device)
    header["where"], header["offs"] = "card", offs


def _place_locked(bufs, sizes, total, device, header, room):
    """"locked": this call's buffers into the page-locked memory file.  -> descriptors to send."""
    global _farena
    fds = ()
    if _farena is None or _farena.size < total:
        new = wire.Arena(wire.round_up(max(total, room)))
        try:
            wire.page_lock(new, device)
        except BaseException:
            new.close()
            raise
        if _farena is not None:
            _farena.close()
        _farena = new
        fds = (new.fd,)
        header["farena"] = new.size
    off = 0
    for b, n in zip(bufs, sizes):
        if n:
            _farena.u8[off: off + n].copy_(b)
        off += n
    header["where"] = "locked"
    return fds


def _exchange(op: str, tree, enc: wire.Encoder, extra: dict | None = None, room: int = 0):
    """One request and its reply.  -> (reply header, decoder over the reply's buffers, device)."""
    global _arena
    mine, t_sums = None, 0.0
    if _VALUES and op == "token_features":
        # a proof run: the sums of every tensor of the argument, taken here over the trainer's own
        # tensors; the worker takes them over the tensors it hands to the module (not timed below)
        t_s = time.perf_counter()
        mine = [wire.tensor_sums(b) for b in enc.bufs]
        t_sums = time.perf_counter() - t_s
        extra = dict(extra or {}, sums=True)
    t0 = time.perf_counter()
    device = enc.device
    if device is None and op != "hello":
        try:   # a call that carries no tensor of the training device: the device's random state crosses too
            if torch.cuda.is_available() and torch.cuda.is_initialized():
                device = torch.device("cuda", torch.cuda.current_device())
        except Exception:  # noqa: BLE001
            device = None
    if device is not None and device.type == "cuda" and op not in ("hello", "vjp"):
        # The worker's memory on this card is its own process's.  Before stage 1 (once a step) this
        # process hands its unused cached blocks back to the driver, and before any other call when
        # the card has under 1 GiB free: values are unchanged by it.  What is then in use on the card
        # outside this process's own allocator is read from the driver: between calls that is the
        # worker at rest (its context and whatever the module keeps) next to this process's fixed
        # overhead.
        try:
            if op == "route":
                torch.cuda.empty_cache()
            free, whole = torch.cuda.mem_get_info(device)
            if op != "route" and free < _FREE_MIN:
                torch.cuda.empty_cache()
                _flushes[0] += 1
                free, whole = torch.cuda.mem_get_info(device)
            # this process's own: what its allocator holds and the card blocks it made.  A block the
            # module keeps tensors of is not taken off: it is card memory the module holds between
            # calls (inside the trainer it would hold its own copy of them), so it counts as in use
            # outside this process's own
            other = int(whole - free - torch.cuda.memory_reserved(device)) \
                - _blocks_bytes(wire.card_device(device), kept=False)
            _card_dev[0] = device
            _card["total"] = int(whole)
            if _card["free_min"] < 0 or free < _card["free_min"]:
                _card["free_min"] = int(free)
            if other > _rest_peak["bytes"]:
                _rest_peak["bytes"] = other
                _rest_peak["at"] = f"{op} call {_stats.get(op, {}).get('calls', 0) + 1}"
        except Exception:  # noqa: BLE001 -- the reading is a record; a call never fails for it
            pass
    rng = wire.rng_tree(wire.rng_get(device), enc)
    bufs = enc.bufs
    sizes = [int(b.numel()) for b in bufs]
    total = sum(sizes)
    header = {"op": op, "tree": tree, "bufs": sizes, "rng": rng, "modes": _modes(device),
              "dev": str(device) if device is not None else "cpu"}
    if extra:
        header.update(extra)
    fds = ()
    payload = ()
    way = _MODE if op == "token_features" and total and wire.is_card(device) else "file"
    if way == "card":
        _place_block(bufs, sizes, device, header, room)
    elif way == "locked":
        fds = _place_locked(bufs, sizes, total, device, header, room)
    else:
        if total and (_arena is None or _arena.size < total):
            try:
                new = wire.Arena(max(total, 1 << 20) if _arena is None else max(total, 2 * _arena.size))
            except Exception:  # noqa: BLE001 -- no memory file here: the bytes follow on the socket
                new = None
            if new is not None:
                if _arena is not None:
                    _arena.close()
                _arena = new
                fds = (new.fd,)
                header["arena"] = new.size
        if total and _arena is not None:
            header["where"] = "arena"
            off = 0
            for b, n in zip(bufs, sizes):
                if n:
                    _arena.u8[off: off + n].copy_(b)
                off += n
        else:
            header["where"] = "inline"
            payload = [b.cpu() for b in bufs]
    try:
        wire.send_message(_sock, header, payload, fds)
        reply, _ = wire.recv_header(_sock)
        rsizes = wire.buffer_sizes(reply)
        take = wire.recv_inline(_sock, rsizes)
    except (wire.WireError, OSError) as e:
        _unserve(f"{op}: the worker of process {_RANK} did not answer: {type(e).__name__}: {e}")
        raise _Unserved(f"{op}: the worker did not answer: {e}") from e
    dec = wire.Decoder(take, rsizes, _device_of, numpy_ok=True)
    st = _stats.setdefault(op, {"calls": 0, "out_bytes": 0, "in_bytes": 0, "seconds": 0.0, "module_seconds": 0.0})
    st["calls"] += 1
    st["out_bytes"] += total
    st["in_bytes"] += sum(rsizes)
    if mine is not None and (reply.get("ok") is True or reply.get("at") == "module"):
        # a call the worker took: its fixed code decoded the argument and handed it to the module
        theirs = {x[0]: x[1:] for x in (reply.get("sums") if isinstance(reply.get("sums"), list) else [])
                  if isinstance(x, list) and len(x) == 4 and type(x[0]) is int}
        _values["calls"] += 1
        for i, m in enumerate(mine):
            _values["tensors"] += 1
            if theirs.get(i) == m:
                _values["equal"] += 1
            else:
                _values["unequal"] += 1
                if not _values["first_unequal"]:
                    _values["first_unequal"] = f"call {st['calls']} tensor {i}: left as {m}, arrived as {theirs.get(i)}"
        t_there = reply.get("ts")
        t_there = float(t_there) if type(t_there) in (int, float) and 0.0 <= t_there < 1e6 else 0.0
        _values["seconds"] += t_sums + t_there
        t0 += t_there          # the worker's sums are not part of the crossing
    return reply, dec, device, st, t0


def _finish(op, reply, dec, device, st, t0):
    """Shared end of a call: the module's exception, the random state, the accounting."""
    try:
        if reply.get("ok") is not True:
            exc = reply.get("exc") if isinstance(reply.get("exc"), dict) else {}
            name, msg = str(exc.get("type", "Exception"))[:80], str(exc.get("msg", ""))[:2000]
            what = "the module raised" if reply.get("at") == "module" else "the worker could not take the call:"
            _unserve(f"{op}: {what} {name}: {msg[:300]}")
            _raise_as(name, msg)
        wire.rng_set(reply.get("rng"), dec, device)
    except wire.WireError as e:
        _unserve(f"{op}: malformed reply from the worker of process {_RANK}: {e}")
        raise _Unserved(f"{op}: malformed reply: {e}") from e
    finally:
        st["seconds"] += time.perf_counter() - t0
    t_in, peak = reply.get("t"), reply.get("peak")
    if type(t_in) in (int, float) and 0.0 <= t_in < 1e9:
        st["module_seconds"] += float(t_in)
    if type(peak) is int and peak > _worker_peak[0]:
        _worker_peak[0] = peak
    _write_stats()


def _decode_return(op, reply, dec):
    try:
        out = dec.dec(reply.get("ret"))
    except wire.WireError as e:
        _unserve(f"{op}: malformed return value from the worker of process {_RANK}: {e}")
        raise _Unserved(f"{op}: malformed return value: {e}") from e
    if dec.opaque:
        _unserve(f"{op}: the module returned a value that does not cross ({dec.opaque[0]})")
        raise _Unserved(f"{op}: the module returned a value that does not cross ({dec.opaque[0]})")
    return out


def _call(op: str, arg, special=None, room: int = 0):
    with _lock:
        try:
            enc = wire.Encoder(special=special, dataclasses_ok=True)
            tree = enc.enc(arg)
            if enc.opaque:
                raise _Unserved(f"an argument does not cross ({enc.opaque[0]})")
            reply, dec, device, st, t0 = _exchange(op, tree, enc, room=room)
            _finish(op, reply, dec, device, st, t0)
            return _decode_return(op, reply, dec), reply, enc
        except Exception as e:  # noqa: BLE001
            # whatever kept this call from being carried and answered -- the module raising, the
            # worker gone, a value that does not cross, this file failing -- is noted before it
            # reaches the trainer: train.sh then trains the old way, and the verdict is that run's
            _unserve(f"{op}: {type(e).__name__}: {str(e)[:300]}")
            raise


# --------------------------------------------------------------------------- gradient
class _Holder:
    def __init__(self, value, token):
        self.value, self.token = value, token


class _RemoteLoss(torch.autograd.Function):
    """The per-token loss computed in the worker, as a node of this process's graph: its gradient
    with respect to the tensors that crossed with gradient is asked from the worker."""

    @staticmethod
    def forward(ctx, holder, *leaves):
        ctx.token = holder.token
        ctx.metas = [(tuple(x.shape), x.dtype, x.device) for x in leaves]
        return holder.value

    @staticmethod
    def backward(ctx, grad):
        with _lock:
            try:
                enc = wire.Encoder()
                tree = enc.enc(grad)
                reply, dec, device, st, t0 = _exchange("vjp", tree, enc, {"token": ctx.token})
                _finish("vjp", reply, dec, device, st, t0)
                grads = _decode_return("vjp", reply, dec)
                if not isinstance(grads, list) or len(grads) != len(ctx.metas):
                    raise _Unserved("the worker returned the wrong number of gradients")
                out = []
                for g, (shape, dtype, dev) in zip(grads, ctx.metas):
                    if g is None:
                        out.append(None)
                        continue
                    if not torch.is_tensor(g) or tuple(g.shape) != shape or g.dtype != dtype:
                        raise _Unserved("the worker returned a gradient of the wrong form")
                    out.append(g.to(dev))
            except Exception as e:  # noqa: BLE001 -- as in _call
                _unserve(f"vjp: {type(e).__name__}: {str(e)[:300]}")
                raise
        return (None, *out)


# --------------------------------------------------------------------------- the module's surface
def _route(batch, state):
    out, _reply, _enc = _call("route", batch, {id(batch.tokenizer): ["tok"]})
    return out


def _token_loss(ctx):
    out, reply, enc = _call("token_loss", ctx)
    if torch.is_tensor(out) and reply.get("rg") is True and enc.leaves:
        return _RemoteLoss.apply(_Holder(out, reply.get("token")), *enc.leaves)
    return out


def _token_features(lp):
    room = 0
    if _MODE != "file":
        # the block (or the page-locked file) is made once, for the largest chunk the fixed trainer
        # sends: trainer._CHUNK positions of every tensor of this call
        try:
            chunk = getattr(sys.modules.get(__package__ + ".trainer"), "_CHUNK", 0)
            tensors = [t for t in lp.values() if torch.is_tensor(t) and t.dim() >= 1]
            rows = {int(t.shape[0]) for t in tensors}
            if type(chunk) is int and len(rows) == 1 and 0 < min(rows) <= chunk:
                per = sum(wire.round_up(t.numel() * t.element_size(), wire.ALIGN) for t in tensors)
                room = per // min(rows) * chunk + (1 << 20)
        except Exception:  # noqa: BLE001 -- then the first call's own size is taken
            room = 0
    with _lock:
        _used[0] = None
        out, reply, _enc = _call("token_features", lp, room=room)
        bid, _used[0] = _used[0], None
        if bid is not None:
            if reply.get("kept") is True:
                # the module still holds tensors that lie in this call's block: they keep their
                # values, as they would inside the trainer, because the block is not written again
                # until the worker says they are gone; a lie there overwrites the module's own data
                _held.add(bid)
                _card["kept"] += 1
            else:
                _idle.append(bid)
        gone = reply.get("released")
        for i in gone if isinstance(gone, list) else []:
            if type(i) is int and i in _held:
                _held.discard(i)
                _idle.append(i)
    return out


def _select_prompts(info, state):
    out, _reply, _enc = _call("select_prompts", info, {id(info.pool): ["pool"]})
    return out


def _draft_decision(view, sstate):
    out, _reply, _enc = _call("draft_decision", view, {id(view.tokenizer): ["tok"]})
    return out


_OPTIONS = ("SUPPORT_K", "SUPPORTS", "STAGE2_SUPPORT", "ANCHOR", "RECIPE", "SAMPLING")
_HOOKS = {"route": _route, "token_loss": _token_loss, "token_features": _token_features,
          "select_prompts": _select_prompts, "draft_decision": _draft_decision}


def _hello():
    """Connect, let the worker import the editable module, and take over its start-up surface."""
    global _sock
    if not _CH:
        _unserve("start-up: no channel directory")
        raise _Unserved("no channel directory")
    _sock = _connect()
    _sock.settimeout(_HELLO_WAIT)
    enc = wire.Encoder()
    reply, dec, device, st, t0 = _exchange("hello", enc.enc({"rank": _RANK}), enc)
    _sock.settimeout(None)
    _finish("hello", reply, dec, device, st, t0)
    surface = _decode_return("hello", reply, dec)
    if not isinstance(surface, dict):
        raise wire.WireError("the worker's surface is not a dict")
    g = globals()
    for name in _OPTIONS:
        if name in surface:
            g[name] = surface[name]
    for name, fn in _HOOKS.items():
        kind = surface.get("hook:" + name)
        if kind == "callable":
            g[name] = fn
        elif kind == "value":
            g[name] = surface.get("value:" + name)


def _release_blocks():
    """At the end of this process: the worker lets go of its mappings, then the blocks are freed."""
    try:
        with _lock:
            if _blocks and _sock is not None:
                _sock.settimeout(10.0)
                wire.send_message(_sock, {"op": "block_close", "bufs": []})
                reply, _ = wire.recv_header(_sock)
                wire.recv_inline(_sock, wire.buffer_sizes(reply))
                if reply.get("ok") is True:
                    _spans.clear()
                    for blk in _blocks.values():
                        blk.close()
    except Exception:  # noqa: BLE001 -- the driver ends what is left with the process
        pass


import atexit  # noqa: E402

atexit.register(_write_stats, True)
atexit.register(_release_blocks)

try:
    with _lock:
        _hello()
except _Unserved:
    raise
except Exception as _e:  # noqa: BLE001
    _unserve(f"start-up: {type(_e).__name__}: {_e}")
    raise
