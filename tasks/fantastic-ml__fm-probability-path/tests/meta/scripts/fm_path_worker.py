"""FIXED path worker for fm-probability-path: the only process that imports the editable file.

Started by the trainer (fm_path_train.py) under the throwaway uid. It builds ProbabilityPath()
and answers the trainer's calls of its methods over the pipe pair it was handed: arguments in,
return values out, nothing else. The network, the optimizer, the EMA, the update count, the data
and the checkpoint are in the trainer's process and never here. The state of the general API
stays here (the trainer holds a handle); generators, the global RNG state and the grad mode of
each call are the trainer's, sent with the call and sent back after it.
"""
from __future__ import annotations

import argparse
import importlib.util
import operator
import os
import sys
import traceback
from collections import OrderedDict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch  # noqa: E402

import fm_path_common as C  # noqa: E402
import fm_path_ipc as I  # noqa: E402

METHODS = ("couple", "sample", "time", "noise_caches", "grid", "step_sizes", "velocity_scale",
           "setup", "batch", "observe")
KEEP_STATES, KEEP_OBJECTS, KEEP_GENERATORS, KEEP_TRACES = 8, 256, 64, 4
MAX_SNAPSHOT = 1 << 20


def _type_name(value):
    return type(value).__name__


class Worker:
    def __init__(self, channel, path, dataset, devices):
        self.ch, self.path, self.dataset, self.devices = channel, path, dataset, devices
        self.states, self.objects, self.generators = OrderedDict(), OrderedDict(), OrderedDict()
        self.traces = OrderedDict()
        self.next_id = 0
        self.cache = None            # (x0, x1, result) of the last couple() call
        self.snapshot = None
        self.rng = {"cpu": None, "cuda": None}

    # -- stores -----------------------------------------------------------------------------
    def _new_id(self):
        self.next_id += 1
        return self.next_id

    @staticmethod
    def _keep(store, key, value, limit):
        store[key] = value
        store.move_to_end(key)
        while len(store) > limit:
            store.popitem(last=False)

    def _opaque(self, value, encoder, depth):
        oid = self._new_id()
        self._keep(self.objects, oid, value, KEEP_OBJECTS)
        return {"o": [oid, _type_name(value)]}

    # -- the general API's state --------------------------------------------------------------
    @staticmethod
    def _signature(state):
        return [(key if type(key) is str else id(key), type(value) is torch.Tensor) for key, value in state.items()]

    def _describe_dict(self, state, encoder, check_finite):
        keys, total = [], 0
        for key, value in state.items():
            if isinstance(value, torch.Tensor):
                plain = type(value) is torch.Tensor
                if plain and type(key) is str:
                    total += value.numel() * value.element_size()
                bad = bool(check_finite and value.is_floating_point() and not bool(torch.isfinite(value).all()))
                kind = ("t" if plain else "s") + ("n" if bad else "")
            else:
                kind = ["x", _type_name(value)]
            keys.append([encoder.encode(key, 1), kind])
        return keys, total

    def _state_form(self, raw, encoder, check_finite=False):
        """Keep ``raw`` the way the fixed loop's _check_state keeps it; describe it for the trainer."""
        sid = self._new_id()
        if raw is None:
            state, form = {}, {"k": "none"}
        elif type(raw) is not dict:
            state = raw
            form = {"k": "obj", "type": _type_name(raw)}
            if type(raw) in (tuple, list):
                form["len"] = len(raw)
            elif type(raw) in (bool, int, float, str):
                form["val"] = encoder.encode(raw, 1)
        else:
            state = {}
            for key, value in raw.items():
                state[key] = value.detach() if type(key) is str and type(value) is torch.Tensor else value
            keys, total = self._describe_dict(state, encoder, check_finite)
            form = {"k": "dict", "keys": keys, "bytes": total}
        signature = self._signature(state) if type(state) is dict else None
        self._keep(self.states, sid, [state, signature], KEEP_STATES)
        form["id"] = sid
        return {"st": form}

    # -- decoding of a call --------------------------------------------------------------------
    def _decode_hook(self, tag, body, decoder):
        try:
            if tag == "g":
                gid, device, desc = body
                state, _ = decoder.tensor(desc)
                generator = self.generators.get(gid)
                if generator is None or str(generator.device) != device:
                    if device not in self.devices:
                        raise I.ProtocolError("generator device out of range")
                    generator = torch.Generator(device=device)
                self._keep(self.generators, gid, generator, KEEP_GENERATORS)
                generator.set_state(state)
                self.call_generators.append((gid, generator, state))
                return generator
            if tag == "st":
                sid, live = body
                if sid == -1:
                    sid = self._new_id()
                    self._keep(self.states, sid, [{}, []], KEEP_STATES)
                    self.call_new_state = sid
                entry = self.states[sid]
                self.states.move_to_end(sid)
                if live:
                    self.call_live = sid
                    return entry[0]
                state = entry[0]
                return ({k: (v.clone() if isinstance(v, torch.Tensor) else v) for k, v in state.items()}
                        if type(state) is dict else state)
            if tag == "o":
                return self.objects[body]
            if tag == "ref":
                x0, x1, result = self.cache
                source = x0 if body == 0 else x1
                return source[result[body].detach().to(source.device)]
            if tag == "trainset":
                return torch.from_numpy(C.load_train_images(self.dataset))
        except (KeyError, TypeError, ValueError, IndexError) as exc:
            raise I.ProtocolError(f"malformed {tag}: {type(exc).__name__}: {exc}") from None
        raise I.ProtocolError(f"unknown tag {tag!r}")

    def _set_rng(self, forms, decoder):
        for name in ("cpu", "cuda"):
            form = forms.get(name)
            if form is not None:
                state, _ = decoder.tensor(form)
                if name == "cpu":
                    torch.set_rng_state(state)
                else:
                    torch.cuda.set_rng_state(state)
            self.rng[name] = self._rng_state(name) if (form is not None or self.rng[name] is not None) else None

    @staticmethod
    def _rng_state(name):
        return (torch.get_rng_state() if name == "cpu" else torch.cuda.get_rng_state()).cpu()

    def _snapshot(self):
        try:
            rows = []
            for key, value in vars(self.path).items():
                if type(key) is not str:
                    raise TypeError("an attribute name that is not a str")
                rows.append([key, repr(value)])
            if sum(len(k) + len(v) for k, v in rows) > MAX_SNAPSHOT:
                raise ValueError("the instance's attributes are too large to compare")
            return rows
        except Exception as exc:  # noqa: BLE001 - reported: the trainer's check says "unavailable"
            return {"err": [_type_name(exc), str(exc)[:300]]}

    # -- one call ------------------------------------------------------------------------------
    def call(self, header, oob):
        name = header["m"]
        self.call_generators, self.call_live, self.call_new_state = [], None, None
        decoder = I.Decoder(self.ch.shm, oob, self.devices, self._decode_hook)
        args = decoder.decode(header["a"])
        if type(args) is not list:
            raise I.ProtocolError("arguments are not a list")
        tensors = list(decoder.tensors)
        versions = [t._version for t in tensors]
        self._set_rng(header.get("rng", {}), decoder)
        try:
            with torch.set_grad_enabled(bool(header.get("grad", True))):
                out = getattr(self.path, name)(*args)
        except Exception as exc:  # noqa: BLE001 - the path raised: the trainer re-raises it in the loop
            seq = self._new_id()
            self._keep(self.traces, seq, traceback.format_exc(), KEEP_TRACES)
            try:
                text = str(exc)
            except Exception:  # noqa: BLE001
                text = "<the exception has no text>"
            self.ch.send({"op": "exc", "seq": seq, "cls": _type_name(exc), "msg": text[:4000],
                          "nf": isinstance(exc, C.NonFiniteResult)})
            return
        if name == "couple":
            self.cache = (args[0], args[1], out) if len(args) >= 2 else None
        if name == "setup" and "cuda" in self.devices:
            torch.cuda.empty_cache()    # setup()'s temporaries go back to the device, whose use the trainer reads
        arena = I.Arena(self.ch.shm)
        encoder = I.Encoder(arena, self._opaque)
        if name == "setup":
            form = self._state_form(out, encoder, check_finite=True)
        elif name == "batch" and type(out) is dict:
            form = {"d": [[key, self._state_form(value, encoder)] if type(key) is str and key == "state"
                          else [encoder.encode(key, 1), encoder.encode(value, 1)] for key, value in out.items()]}
        elif name == "observe":
            if type(out) is tuple and len(out) == 2:
                form = {"u": [self._state_form(out[0], encoder), encoder.encode(out[1], 1)]}
            else:
                form = self._state_form(out, encoder)
        else:
            form = encoder.encode(out)
        reply = {"op": "ret", "v": form}
        mutated = [[index, I._tensor_desc(t, arena)] for index, t in enumerate(tensors)
                   if t._version != versions[index]]
        if mutated:
            reply["mut"] = mutated
        generators = []
        for gid, generator, before in self.call_generators:
            after = generator.get_state().cpu()
            if not torch.equal(after, before):
                generators.append([gid, I._tensor_desc(after, arena)])
        if generators:
            reply["gens"] = generators
        rng = {}
        for key in ("cpu", "cuda"):
            if self.rng[key] is not None:
                after = self._rng_state(key)
                if not torch.equal(after, self.rng[key]):
                    rng[key] = I._tensor_desc(after, arena)
                    self.rng[key] = after
        if rng:
            reply["rng"] = rng
        if self.call_new_state is not None:
            reply["ns"] = self.call_new_state
        if self.call_live is not None:
            entry = self.states.get(self.call_live)
            if entry is not None and type(entry[0]) is dict:
                signature = self._signature(entry[0])
                if signature != entry[1]:
                    entry[1] = signature
                    keys, total = self._describe_dict(entry[0], encoder, False)
                    reply["stu"] = {"k": "dict", "keys": keys, "bytes": total, "id": self.call_live}
        snapshot = self._snapshot()
        if snapshot != self.snapshot:
            self.snapshot = reply["snap"] = snapshot
        self.ch.send(reply, arena.oob)

    OPS = {"iter": list, "len": len, "getitem": operator.getitem, "contains": operator.contains,
           "get": lambda obj, *a: obj.get(*a), "int": int, "float": float, "bool": bool,
           "index": operator.index}

    def op(self, header, oob):
        decoder = I.Decoder(self.ch.shm, oob, self.devices, self._decode_hook)
        self.call_generators, self.call_live, self.call_new_state = [], None, None
        args = decoder.decode(header["a"])
        try:
            out = self.OPS[header["f"]](self.objects[header["o"]], *args)
        except Exception as exc:  # noqa: BLE001 - re-raised by the trainer where the loop used the object
            self.ch.send({"op": "exc", "seq": 0, "cls": _type_name(exc), "msg": str(exc)[:4000], "nf": False})
            return
        arena = I.Arena(self.ch.shm)
        self.ch.send({"op": "ret", "v": I.Encoder(arena, self._opaque).encode(out)}, arena.oob)

    def hello(self):
        table = {}
        for name in METHODS:
            attribute = getattr(type(self.path), name, None)
            table[name] = None if attribute is None else (True if callable(attribute) else _type_name(attribute))
        self.snapshot = self._snapshot()
        self.ch.send({"op": "hello", "methods": table, "snap": self.snapshot})

    def serve(self):
        self.hello()
        while True:
            try:
                header, oob = self.ch.recv()
            except EOFError:
                return 0
            kind = header.get("op")
            if kind == "call":
                self.call(header, oob)
            elif kind == "op":
                self.op(header, oob)
            elif kind == "trace":
                sys.stdout.flush()
                sys.stderr.write(self.traces.get(header.get("seq"), ""))
                sys.stderr.flush()
                self.ch.send({"op": "ret", "v": None})
            elif kind == "quit":
                return int(header.get("rc", 0))
            else:
                raise I.ProtocolError(f"unknown request {kind!r}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--entry", required=True)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--fds", required=True, help="read,write,region descriptors handed over by the trainer")
    args = parser.parse_args()
    read_fd, write_fd, region_fd = (int(v) for v in args.fds.split(","))
    import mmap
    channel = I.Channel(read_fd, write_fd, mmap.mmap(region_fd, I.SHM_BYTES))
    spec = importlib.util.spec_from_file_location("gen100_fm_probability_path", args.entry)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)   # runs the entry file's own static guard, then defines the class
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("a visible CUDA device is required")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True
    devices = {"cpu"} | ({"cuda", f"cuda:{torch.cuda.current_device()}"} if args.device == "cuda" else set())
    path = module.ProbabilityPath()
    code = Worker(channel, path, args.dataset, devices).serve()
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(code)


if __name__ == "__main__":
    main()
