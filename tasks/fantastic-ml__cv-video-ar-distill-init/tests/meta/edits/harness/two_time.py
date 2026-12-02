"""Optional second time input for the student (READ-ONLY harness helper).

Flow-map methods (MeanFlow, AnyFlow, TMD, ...) condition the network on two
times, the current time t and a target time r.  The task's student keeps the
causal Wan2.1-1.3B architecture and is evaluated by the fixed few-step samplers,
which ask for clean-data predictions; for a flow map these are the transitions
to r = 0.  This helper adds a second time embedding during training and folds it
exactly into the exported weights at a constant r (default 0), so the exported
state dict has the student's key set and the samplers stay unchanged.

    tt = TwoTimeEmbedding(ctx, init="copy", t_weight=0.75, r_weight=0.25)   # AnyFlow
    tt = TwoTimeEmbedding(ctx, init="zero")                                 # TMD-style
    tt.attach(net)                       # any network: ctx.student, ctx.make_model(...)
    with tt.r(r_timestep):               # [B, F], same 0-1000 scale as the timestep
        flow, x0 = net(noisy, cond, t_timestep, clean_x=clean)
    weights = tt.fold(state_dict)        # export: time_embedding.2 absorbs emb_r(r0)

The combined embedding replaces the network's time embedding e(t):

    e(t, r) = t_weight * time_embedding(sin(t)) + r_weight * r_embedding(sin(r))

r_embedding has the shape of time_embedding (Linear(256, 1536), SiLU,
Linear(1536, 1536)), kept in fp32 and trainable (tt.parameters()).  init="copy"
copies the Stage-1 time_embedding; init="zero" copies the first layer and zeroes
the output layer, so the network starts as the Stage-1 model.  Inside one forward
the first time-embedding call (the noisy tokens) receives r; later calls (the
clean teacher-forcing context, timestep 0) receive r = 0, the value the folded
network uses everywhere.  Outside a `with tt.r(...)` block r = 0.

fold() is exact: the last linear layer of time_embedding becomes
t_weight * W2, t_weight * b2 + r_weight * r_embedding(sin(r0)); nothing else
changes.  The r-embedding forward is a 3.1M-parameter MLP of a scalar per frame
and is not metered.
"""
import contextlib

import torch
import torch.nn as nn

from wan.modules.causal_model import CausalWanModel
from wan.modules.model import WanModel, sinusoidal_embedding_1d

_TE = "model.time_embedding."


def _wan_module(net):
    for m in net.modules():
        if isinstance(m, (CausalWanModel, WanModel)):
            return m
    raise ValueError("no Wan model inside this network")


class TwoTimeEmbedding:
    def __init__(self, ctx, init="zero", t_weight=1.0, r_weight=1.0):
        if init not in ("zero", "copy"):
            raise ValueError("init must be 'zero' or 'copy'")
        sd = ctx._stage1
        w0, b0 = sd[_TE + "0.weight"], sd[_TE + "0.bias"]
        w2, b2 = sd[_TE + "2.weight"], sd[_TE + "2.bias"]
        self.freq_dim = w0.shape[1]
        self.module = nn.Sequential(nn.Linear(w0.shape[1], w0.shape[0]), nn.SiLU(),
                                    nn.Linear(w2.shape[1], w2.shape[0]))
        with torch.no_grad():
            self.module[0].weight.copy_(w0.float())
            self.module[0].bias.copy_(b0.float())
            if init == "copy":
                self.module[2].weight.copy_(w2.float())
                self.module[2].bias.copy_(b2.float())
            else:
                self.module[2].weight.zero_()
                self.module[2].bias.zero_()
        self.module = self.module.to(ctx.device, torch.float32)
        self._shapes = ((w0.shape[1], w0.shape[0]), (w2.shape[1], w2.shape[0]))
        self.t_weight = float(t_weight)
        self.r_weight = float(r_weight)
        self._r = None
        self._calls = {}
        self._handles = []

    def parameters(self):
        return self.module.parameters()

    def state_dict(self):
        """The plain r-embedding weights (keys 0.weight, 0.bias, 2.weight, 2.bias)."""
        return {k: v.detach().clone().cpu() for k, v in self.module.state_dict().items()}

    def load_state_dict(self, sd):
        self.module.load_state_dict(sd)

    def embed(self, r):
        dt = next(self.module.parameters()).dtype
        return self.module(sinusoidal_embedding_1d(self.freq_dim, r.flatten().float()).to(dt))

    def attach(self, net):
        wan = _wan_module(net)
        key = id(wan)
        self._calls[key] = 0

        def pre(_mod, _args, _kwargs=None):
            self._calls[key] = 0

        def post(_mod, _inp, out):
            idx = self._calls.get(key, 0)
            self._calls[key] = idx + 1
            n = out.shape[0]
            r = self._r if (idx == 0 and self._r is not None) else None
            if r is None:
                r = torch.zeros(n, device=out.device)
            elif r.numel() != n:
                raise ValueError(f"r has {r.numel()} entries, the timestep has {n}")
            emb = self.embed(r.to(out.device))
            return (self.t_weight * out.float() + self.r_weight * emb).to(out.dtype)

        self._handles.append(wan.register_forward_pre_hook(pre))
        self._handles.append(wan.time_embedding.register_forward_hook(post))
        return net

    def detach_all(self):
        for h in self._handles:
            h.remove()
        self._handles = []

    @contextlib.contextmanager
    def r(self, r_timestep):
        prev = self._r
        self._r = None if r_timestep is None else r_timestep.detach().reshape(-1)
        try:
            yield
        finally:
            self._r = prev

    @torch.no_grad()
    def fold(self, state_dict, r0=0.0, module_state=None):
        """The state dict with the r-embedding folded in at r = r0 (exact).  If the
        recipe changed the r-embedding's structure (adapters, ...), pass its plain
        weights as module_state (keys 0.weight, 0.bias, 2.weight, 2.bias)."""
        mod = nn.Sequential(nn.Linear(*self._shapes[0]), nn.SiLU(), nn.Linear(*self._shapes[1]))
        mod.load_state_dict(module_state if module_state is not None else self.state_dict())
        mod = mod.to(torch.float64)
        r = torch.full((1,), float(r0), dtype=torch.float64, device=next(mod.parameters()).device)
        c = mod(sinusoidal_embedding_1d(self.freq_dim, r))[0]
        out = dict(state_dict)
        w2 = state_dict[_TE + "2.weight"]
        b2 = state_dict[_TE + "2.bias"]
        out[_TE + "2.weight"] = (self.t_weight * w2.double().cpu()).to(w2.dtype)
        out[_TE + "2.bias"] = (self.t_weight * b2.double().cpu() + self.r_weight * c.cpu()).to(b2.dtype)
        return out

