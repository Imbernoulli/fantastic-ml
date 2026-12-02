"""Masked attention with a forward-mode derivative (READ-ONLY harness).

Flex attention has no forward-mode AD, so torch.func.jvp cannot differentiate
the causal Wan model through it.  This module provides the same attention
(same block mask, same softmax scale 1/sqrt(head_dim), bf16 operands with fp32
softmax statistics and accumulators) as a custom autograd.Function with a `jvp`
rule:

    S = scale * Q K^T (masked),  P = softmax(S),  O = P V
    dS = scale * (dQ K^T + Q dK^T),  dO = P dV + (P * dS) V - rowsum(P * dS) O

Both passes run Causal-rCM's fused FlashAttention-2 JVP Triton kernel: the primal
with its tangent accumulators compiled out, the tangent pass with them. The mask
reaches the kernel as MagiMask ranges -- for every run of query rows with the same
key set, that set as key intervals -- read off the BlockMask's own mask_mod once
per mask geometry, so the kernel visits exactly the (query, key) pairs the
flex-attention mask allows, for any mask and any sequence length. Query rows whose
tangent is zero and whose attended keys / values all have zero tangents (e.g. the
clean-context tokens of a teacher-forcing pass, which do not depend on the noisy
input or the time) get an exactly zero tangent without being computed.



The context also swaps the model's complex-valued RoPE (torch.view_as_complex,
which functorch's forward-mode tensors cannot pass through) for the same rotation
written with real cos/sin arithmetic in float64.

Use it only around forward-mode passes (it has no backward):

    from taskrt_vidinit import jvp_attention as J
    with J.exact_attention():
        out, tangent = torch.func.jvp(f, primals, tangents)
"""
import contextlib
import math

import numpy as np
import torch
import torch.nn.functional as F

import wan.modules.causal_model as _cm
import wan.modules.model as _wm

from . import flash_attention_jvp_triton as _K

CHUNK = 1024          # query rows per mask_mod evaluation when reading the mask's ranges


def _block_m(device):
    # Causal-rCM's choice (jvp_helper.FlexOrSdpaLocalAttentionWithT): 64 on sm_90, else 128
    return 64 if torch.cuda.get_device_capability(device) == (9, 0) else 128


class _Ranges:
    """MagiMask of one (BlockMask, Lq, Lk): query groups and their key intervals."""

    def __init__(self, block_mask, Lq, Lk, device):
        z = torch.zeros((), dtype=torch.long, device=device)
        kv = torch.arange(Lk, device=device)[None, :]
        starts, ivals, prev = [], [], None
        for s in range(0, Lq, CHUNK):
            e = min(Lq, s + CHUNK)
            m = block_mask.mask_mod(z, z, torch.arange(s, e, device=device)[:, None], kv)
            m = torch.broadcast_to(m, (e - s, Lk)).to(torch.bool)
            new = torch.ones(e - s, dtype=torch.bool, device=device)
            new[1:] = (m[1:] != m[:-1]).any(1)
            if prev is not None:
                new[0] = bool((m[0] != prev).any())
            rows = torch.nonzero(new).squeeze(1)
            d = torch.diff(F.pad(m[rows].to(torch.int8), (1, 1)), dim=1)
            st = torch.nonzero(d == 1).cpu().numpy()          # (rep row, k0), row-major
            en = torch.nonzero(d == -1).cpu().numpy()         # (rep row, k1)
            assert len(st) == len(en) and (st[:, 0] == en[:, 0]).all()
            per = [[] for _ in range(len(rows))]
            for (r, k0), (_, k1) in zip(st, en):
                per[r].append((int(k0), int(k1)))
            starts += (rows + s).tolist()
            ivals += per
            prev = m[-1]
        bounds = starts + [Lq]
        q_list, k_list = [], []
        for g in range(len(starts)):
            for k0, k1 in ivals[g]:                           # fully masked rows: no ranges, output 0
                q_list.append((bounds[g], bounds[g + 1]))
                k_list.append((k0, k1))
        assert q_list, "the mask allows no (query, key) pair"
        qr = torch.tensor(q_list, dtype=torch.int32, device=device)
        kr = torch.tensor(k_list, dtype=torch.int32, device=device)
        qr, kr = _K.merge_k_ranges(qr, kr, KV_real=Lk)
        q_unique, k_flat, qk_map = _K.group_q_ranges_csr(qr, kr)
        self.block_m = _block_m(device)
        self.Lq, self.Lk = Lq, Lk
        self.q_np = q_unique.cpu().numpy().astype(np.int64)
        self.k_np = k_flat.cpu().numpy().astype(np.int64)
        self.map_np = qk_map.cpu().numpy().astype(np.int64)
        self.q_t, self.k_t = q_unique.long(), k_flat.long()
        self.gid = torch.repeat_interleave(torch.arange(len(self.q_np), device=device),
                                           torch.from_numpy(np.diff(self.map_np)).to(device))
        self.full = self._mask(np.arange(len(self.q_np)))
        self._subs = {}

    def _mask(self, sel):
        q = self.q_np[sel]
        ks = [self.k_np[self.map_np[g]:self.map_np[g + 1]] for g in sel]
        qk_map = np.zeros(len(sel) + 1, dtype=np.int64)
        qk_map[1:] = np.cumsum([len(x) for x in ks])
        dev = self.q_t.device
        q_unique = torch.tensor(q, dtype=torch.int32, device=dev).reshape(-1, 2)
        task_group, task_qtile = _K.build_qtile_tasks(q_unique, Q_real=self.Lq, BLOCK_M=self.block_m)
        return _K.MagiMask(q_unique=q_unique.contiguous(),
                           k_flat=torch.tensor(np.concatenate(ks), dtype=torch.int32, device=dev).reshape(-1, 2),
                           qk_map=torch.tensor(qk_map, dtype=torch.int32, device=dev),
                           task_group=task_group, task_qtile=task_qtile,
                           G=len(sel), T=int(task_group.numel()), BLOCK_M=self.block_m)

    def active(self, rq, rk):
        """Mask restricted to the query groups whose tangent can be nonzero: a nonzero query
        tangent row in the group, or a nonzero key / value tangent row in one of its key
        intervals.  rq [Lq], rk [Lk] bool.  None when no group is active."""
        cq = F.pad(torch.cumsum(rq.long(), 0), (1, 0))
        ck = F.pad(torch.cumsum(rk.long(), 0), (1, 0))
        act = (cq[self.q_t[:, 1]] - cq[self.q_t[:, 0]]) > 0
        kact = (ck[self.k_t[:, 1]] - ck[self.k_t[:, 0]]) > 0
        act = act | (torch.zeros_like(act, dtype=torch.long).index_add_(0, self.gid, kact.long()) > 0)
        flags = act.cpu().numpy()
        if not flags.any():
            return None
        if flags.all():
            return self.full
        key = flags.tobytes()
        if key not in self._subs:
            if len(self._subs) > 8:
                self._subs.clear()
            self._subs[key] = self._mask(np.nonzero(flags)[0])
        return self._subs[key]


_RANGES = {}


def _ranges(block_mask, Lq, Lk, device):
    key = (id(block_mask), Lq, Lk, str(device))
    if key not in _RANGES:
        if len(_RANGES) > 8:
            _RANGES.clear()
        _RANGES[key] = (block_mask, _Ranges(block_mask, Lq, Lk, device))   # keep the mask alive: unique id
    return _RANGES[key][1]


def _bf16(t):
    return t.to(torch.bfloat16).contiguous()


def _raw(t):
    """The plain tensor under functorch wrappers (None stays None)."""
    while t is not None and torch._C._functorch.is_functorch_wrapped_tensor(t):
        t = torch._C._functorch.get_unwrapped(t)
    return t


def _rows_nonzero(t):
    """[B, H, L, D] -> [L]: rows with any nonzero entry."""
    return t.ne(0).any(-1).any(1).any(0)


class _ExactAttention(torch.autograd.Function):
    @staticmethod
    def forward(q, k, v, block_mask):
        # primal: the fused kernel without tangent accumulators; no torch.compile (the
        # model's compiled flex attention cannot be traced under functorch)
        B, H, Lq, D = q.shape
        R = _ranges(block_mask, Lq, k.shape[2], q.device)
        o = torch.zeros((B, H, Lq, v.shape[-1]), device=q.device, dtype=torch.bfloat16)
        with torch.autocast("cuda", enabled=False):
            _K.attention_magi(_bf16(q), _bf16(k), _bf16(v), None, None, None, 1.0 / math.sqrt(D),
                              R.full, has_t=False, out=o)
        return o.to(q.dtype)

    @staticmethod
    def setup_context(ctx, inputs, output):
        q, k, v, block_mask = inputs
        ctx.save_for_forward(q, k, v)
        ctx.block_mask = block_mask

    @staticmethod
    def jvp(ctx, dq, dk, dv, _dm):
        # under torch.func.jvp the rule sees functorch-wrapped tensors (no storage): the
        # kernel runs on the underlying tensors with functorch dispatch off, and its result
        # is copied into a tensor of the rule's own level
        q_w, = ctx.saved_tensors[:1]
        with torch._C._DisableFuncTorch():
            t_raw = _ExactAttention._tangent(*(_raw(t) for t in ctx.saved_tensors), _raw(dq), _raw(dk), _raw(dv),
                                             ctx.block_mask)
        return torch.zeros_like(q_w).copy_(t_raw)

    @staticmethod
    def _tangent(q, k, v, dq, dk, dv, block_mask):
        B, H, Lq, D = q.shape
        Lk = k.shape[2]
        t_out = torch.zeros((B, H, Lq, v.shape[-1]), device=q.device, dtype=torch.bfloat16)
        # forward AD passes structurally zero tangents as None or as storage-less ZeroTensors
        dq, dk, dv = (None if t is None or t._is_zerotensor() else t for t in (dq, dk, dv))
        if dq is None and dk is None and dv is None:
            return t_out.to(q.dtype)
        R = _ranges(block_mask, Lq, Lk, q.device)
        with torch.autocast("cuda", enabled=False):
            dqb, dkb, dvb = (torch.zeros(x.shape, device=x.device, dtype=torch.bfloat16) if t is None else _bf16(t)
                             for t, x in ((dq, q), (dk, k), (dv, v)))
            mask = R.active(_rows_nonzero(dqb), _rows_nonzero(dkb) | _rows_nonzero(dvb))
            if mask is not None:
                o = torch.empty_like(t_out)
                _K.attention_magi(_bf16(q), _bf16(k), _bf16(v), dqb, dkb, dvb, 1.0 / math.sqrt(D),
                                  mask, has_t=True, out=o, t_out=t_out)
        return t_out.to(q.dtype)

    @staticmethod
    def backward(ctx, grad_out):
        raise RuntimeError("exact_attention() is for forward-mode passes; it has no backward")


def exact_attention_fn(query, key, value, block_mask):
    return _ExactAttention.apply(query, key, value, block_mask)


def plain_attention(q, k, v, q_lens=None, k_lens=None, **_ignored):
    """Unmasked softmax attention in fp32 with plain tensor ops (forward-mode
    differentiable); replaces flash attention in the text cross-attention, which the
    Causal-Forcing model calls with k_lens=None.  q, k, v: [B, L, heads, dim]."""
    assert q_lens is None and k_lens is None
    scale = 1.0 / math.sqrt(q.shape[-1])
    qf, kf, vf = (t.float().transpose(1, 2) for t in (q, k, v))
    p = torch.softmax(torch.matmul(qf, kf.transpose(-1, -2)) * scale, dim=-1)
    return torch.matmul(p, vf).transpose(1, 2).to(q.dtype)


_GRID = [None]   # (F, H, W) patch grid of the current forward, set from the input's shape


def rope_apply_real(x, grid_sizes, freqs):
    """wan.modules.model.rope_apply with the complex product written out in reals.
    Under forward-mode transforms the grid-size tensor has no storage, so the grid
    is taken from the input shape recorded at the start of the forward."""
    n, c = x.size(2), x.size(3) // 2
    grids = _GRID[0] if _GRID[0] is not None else grid_sizes.tolist()
    freqs = freqs.split([c - 2 * (c // 3), c // 3, c // 3], dim=1)
    output = []
    for i, (f, h, w) in enumerate(grids):
        seq_len = f * h * w
        xr = x[i, :seq_len].to(torch.float64).reshape(seq_len, n, -1, 2)
        freqs_i = torch.cat([
            freqs[0][:f].view(f, 1, 1, -1).expand(f, h, w, -1),
            freqs[1][:h].view(1, h, 1, -1).expand(f, h, w, -1),
            freqs[2][:w].view(1, 1, w, -1).expand(f, h, w, -1)], dim=-1).reshape(seq_len, 1, -1)
        cr, ci = freqs_i.real, freqs_i.imag
        a, b = xr[..., 0], xr[..., 1]
        x_i = torch.stack([a * cr - b * ci, a * ci + b * cr], dim=-1).flatten(2)
        output.append(torch.cat([x_i, x[i, seq_len:]]))
    return torch.stack(output).type_as(x)


@contextlib.contextmanager
def exact_attention():
    """Route the causal model's training-path attention (and RoPE) through the
    exact, forward-mode-differentiable implementations for the duration of the block."""
    prev, prev_rope = _cm.ATTENTION_OVERRIDE, _cm.rope_apply
    prev_fwd = _cm.CausalWanModel._forward_train

    def _forward_train(self, x, *args, **kwargs):
        p = self.patch_size
        _GRID[0] = [(int(x.shape[2]) // p[0], int(x.shape[3]) // p[1], int(x.shape[4]) // p[2])] * int(x.shape[0])
        try:
            return prev_fwd(self, x, *args, **kwargs)
        finally:
            _GRID[0] = None

    prev_unpatchify = _cm.CausalWanModel.unpatchify

    def unpatchify(self, x, grid_sizes):
        c = self.out_dim
        grids = _GRID[0] if _GRID[0] is not None else grid_sizes.tolist()
        out = []
        for u, v in zip(x, grids):
            u = u[:math.prod(v)].view(*v, *self.patch_size, c)
            u = torch.einsum('fhwpqrc->cfphqwr', u)
            out.append(u.reshape(c, *[i * j for i, j in zip(v, self.patch_size)]))
        return out

    prev_flash = _wm.flash_attention
    _cm.ATTENTION_OVERRIDE = exact_attention_fn
    _wm.flash_attention = plain_attention
    _cm.rope_apply = rope_apply_real
    _cm.CausalWanModel._forward_train = _forward_train
    _cm.CausalWanModel.unpatchify = unpatchify
    try:
        yield
    finally:
        _cm.ATTENTION_OVERRIDE = prev
        _wm.flash_attention = prev_flash
        _cm.rope_apply = prev_rope
        _cm.CausalWanModel._forward_train = prev_fwd
        _cm.CausalWanModel.unpatchify = prev_unpatchify
