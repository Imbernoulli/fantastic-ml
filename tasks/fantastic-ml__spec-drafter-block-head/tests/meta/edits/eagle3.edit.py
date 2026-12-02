"""EAGLE-3 (arXiv:2503.01840): one-layer autoregressive drafter trained with training-time test.

The reference implementation, its provenance and any deviations are in the
docstring of `CustomBlockHead` below."""

_FILE = "speculative-sampling/taskrt_blockhead.py"

_CONTENT = '''def _submit_len(survival, cost_c):
    """The verification-length rule every reference drafter uses (DSpark's
    hardware-aware prefix scheduler, Algorithm 1, for one request under a
    per-position verification price): admit draft positions in order while the
    expected tokens per unit cost, (1 + sum_{i<=n} S_i) / (1 + c n), still rises.
    `survival` (B, L) is the drafter's own estimate that drafts 1..j are all
    accepted -- a calibrated confidence head where the method has one, else the
    product of its top-1 draft probabilities.  With c = 0 every position is
    submitted."""
    B, L = survival.shape
    n = torch.full((B,), L, dtype=torch.long, device=survival.device)
    if cost_c <= 0:
        return n
    thr = (1.0 + survival.float().cumsum(-1)) / (
        1.0 + cost_c * torch.arange(1, L + 1, device=survival.device).float())
    n = torch.ones(B, dtype=torch.long, device=survival.device)
    alive = torch.ones(B, dtype=torch.bool, device=survival.device)
    for j in range(1, L):
        alive = alive & (thr[:, j] > thr[:, j - 1])
        n = torch.where(alive, torch.full_like(n, j + 1), n)
    return n

from transformers.models.qwen3.modeling_qwen3 import (
    Qwen3MLP, Qwen3RMSNorm, Qwen3RotaryEmbedding, rotate_half)
import copy as _copy
from torch.utils.checkpoint import checkpoint as _ckpt


def _rope(q, k, cos, sin, q_pos_from_end=None):
    cos, sin = cos.unsqueeze(1), sin.unsqueeze(1)
    return q * cos + rotate_half(q) * sin, k * cos + rotate_half(k) * sin


class _Attention(nn.Module):
    """Qwen3Eagle3Attention: input is [norm(embed) ; norm(hidden)] (2d wide)."""

    def __init__(self, config):
        super().__init__()
        self.head_dim = getattr(config, "head_dim", config.hidden_size // config.num_attention_heads)
        self.n_h, self.n_kv = config.num_attention_heads, config.num_key_value_heads
        self.scaling = self.head_dim ** -0.5
        d, b = config.hidden_size, config.attention_bias
        self.q_proj = nn.Linear(2 * d, self.n_h * self.head_dim, bias=b)
        self.k_proj = nn.Linear(2 * d, self.n_kv * self.head_dim, bias=b)
        self.v_proj = nn.Linear(2 * d, self.n_kv * self.head_dim, bias=b)
        self.o_proj = nn.Linear(self.n_h * self.head_dim, d, bias=b)
        self.q_norm = Qwen3RMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.k_norm = Qwen3RMSNorm(self.head_dim, eps=config.rms_norm_eps)

    def qkv(self, x, cos, sin):
        B, n = x.shape[:2]
        q = self.q_norm(self.q_proj(x).view(B, n, self.n_h, self.head_dim)).transpose(1, 2)
        k = self.k_norm(self.k_proj(x).view(B, n, self.n_kv, self.head_dim)).transpose(1, 2)
        v = self.v_proj(x).view(B, n, self.n_kv, self.head_dim).transpose(1, 2)
        q, k = _rope(q, k, cos, sin)
        return q, k, v

    def attend(self, q, k, v, mask):
        rep = self.n_h // self.n_kv
        o = F.scaled_dot_product_attention(q, k.repeat_interleave(rep, 1), v.repeat_interleave(rep, 1),
                                           attn_mask=mask, scale=self.scaling)
        B, _, n, _ = o.shape
        return self.o_proj(o.transpose(1, 2).reshape(B, n, -1))


class _Eagle3(nn.Module):
    """Qwen3Eagle3Model (DeepSpec @005e03b, after SpecForge): fc fuses the
    target's feature layers; one decoder layer reads [embed(x_{i+1}) ;
    hidden_i]; the frozen target head scores norm(output)."""

    def __init__(self, config, n_feat_layers):
        super().__init__()
        d = config.hidden_size
        self.fc = nn.Linear(n_feat_layers * d, d, bias=False)
        self.self_attn = _Attention(config)
        self.mlp = Qwen3MLP(config)
        self.hidden_norm = Qwen3RMSNorm(d, eps=config.rms_norm_eps)
        self.input_layernorm = Qwen3RMSNorm(d, eps=config.rms_norm_eps)
        self.post_attention_layernorm = Qwen3RMSNorm(d, eps=config.rms_norm_eps)
        self.norm = Qwen3RMSNorm(d, eps=config.rms_norm_eps)
        self.rotary_emb = Qwen3RotaryEmbedding(config)
        for m in self.modules():
            if isinstance(m, nn.Linear):
                m.weight.data.normal_(0.0, config.initializer_range)
                if m.bias is not None:
                    m.bias.data.zero_()

    def layer_in(self, emb, hidden):
        return torch.cat([self.input_layernorm(emb), self.hidden_norm(hidden)], -1)

    def layer_out(self, residual, attn_out):
        x = residual + attn_out
        return x + self.mlp(self.post_attention_layernorm(x))


def _neg_mask(allowed, dtype):
    z = torch.zeros((), dtype=dtype, device=allowed.device)
    return torch.where(allowed, z, torch.full((), torch.finfo(dtype).min, dtype=dtype, device=allowed.device))


def _soft_ce(norm, head, h, tp, mask):
    lp = torch.log_softmax(head(norm(h)).float(), -1)
    return -((tp * lp).sum(-1) * mask).sum()


class CustomBlockHead:
    """EAGLE-3 (arXiv:2503.01840, NeurIPS 2025): an autoregressive one-layer
    drafter over fused target features, trained with training-time test (TTT).
    Ported from deepseek-ai/DeepSpec @005e03b (deepspec/modeling/eagle3, the
    SpecForge implementation; config/eagle3/eagle3_qwen3_4b.py), TTT horizon =
    the block length, as DSpark aligns it."""

    STEP_LOSS_DECAY = 0.8
    TRAIN_OVERRIDES = {"lr": 6e-4, "warmup_ratio": 0.04, "weight_decay": 0.0, "max_grad_norm": 1.0}

    def build(self, cfg):
        self.cfg = cfg
        dc = _copy.deepcopy(cfg["target_config"])
        dc.num_hidden_layers = 1
        self._emb = [cfg["embed_tokens"]]
        self._head = [cfg["lm_head"]]
        return _Eagle3(dc, len(cfg["feature_layers"])).to(cfg["device"])

    def loss(self, module, batch, aux):
        m = module
        ttt = int(self.cfg["block_len"])
        ids, lmask = batch["input_ids"], batch["loss_mask"]
        B, S = ids.shape
        dev = ids.device
        pad0 = lambda t: torch.cat([t[:, 1:], torch.zeros_like(t[:, :1])], 1)   # shift left, zero fill
        cur = pad0(ids)
        pm = lmask.float().clone()
        pm[:, S - 1] = 0                                     # last token has no next-token target
        with torch.no_grad():
            tprob = torch.softmax(self._head[0](batch["target_last_hidden"]).float(), -1)
            tprob = torch.cat([tprob[:, 1:], tprob.new_full((B, ttt + 1, tprob.shape[-1]),
                                                            1.0 / tprob.shape[-1])], 1)
        hidden = m.fc(batch["target_hidden"])
        base_pos = torch.arange(S, device=dev).unsqueeze(0).expand(B, -1)
        ks, vs = [], []
        q_idx = torch.arange(S, device=dev)
        total = hidden.new_zeros((), dtype=torch.float32)
        for k in range(ttt):
            emb = self._emb[0](cur)
            x = m.layer_in(emb, hidden)
            cos, sin = m.rotary_emb(x, base_pos + k)         # rope_cache_step_offset
            q, kk, vv = m.self_attn.qkv(x, cos, sin)
            ks.append(kk)
            vs.append(vv)
            K = torch.cat(ks, 2)
            V = torch.cat(vs, 2)
            # create_eagle3_attention_mask: causal over step 0, diagonal over
            # steps 1..k; the last k queries have no target (masked by pm) and
            # attend only to themselves here (flex leaves them empty)
            n_valid = S - k
            kv = torch.arange((k + 1) * S, device=dev)
            causal = (kv[None, :] < S) & (q_idx[:, None] >= kv[None, :]) & (kv[None, :] < n_valid)
            diag = (kv[None, :] >= S) & ((kv[None, :] % S) < n_valid) & (((kv[None, :] - q_idx[:, None]) % S) == 0)
            allowed = (causal | diag) & (q_idx[:, None] < n_valid)
            allowed = allowed | ((q_idx[:, None] >= n_valid) & (kv[None, :] == q_idx[:, None] + k * S))
            out = m.self_attn.attend(q, K, V, _neg_mask(allowed, x.dtype)[None, None])
            hidden = m.layer_out(hidden, out)
            tp = tprob[:, k:k + S]
            step = _ckpt(_soft_ce, m.norm, self._head[0], hidden, tp, pm, use_reentrant=False) / float(B * S)
            total = total + (self.STEP_LOSS_DECAY ** k) * step
            cur = pad0(cur)
            pm = pad0(pm)
        return total

    @torch.no_grad()
    def propose(self, module, ctx):
        """One round with the draft KV cache kept in the per-sequence state, as
        DeepSpec's EAGLE-3 decoder does (deepspec/eval/eagle3/evaluator.py:83-168:
        extend_draft_cache over the newly committed positions, drafting on top of
        it, the drafted positions cropped again).  Position i of the prefix pairs
        the target's features at i with token i+1; only positions not yet in the
        cache are projected.  Without a state (a stateless call) the whole prefix
        is projected -- the same values."""
        m = module
        L, K = self.cfg["block_len"], self.cfg["top_k"]
        ids, lens = ctx["input_ids"], ctx["lengths"]
        B, T = ids.shape
        dev = ids.device
        a = lens - 1
        states = ctx.get("state") or [{} for _ in range(B)]
        c0 = torch.tensor([int(st.get("n", 0)) for st in states], dtype=torch.long, device=dev)
        nnew = a - c0                                         # >= 1 new prefix positions per row
        N = int(nnew.max())
        rows = torch.arange(B, device=dev)
        jj = torch.arange(N, device=dev)
        pos = torch.minimum(c0[:, None] + jj[None, :], (a - 1)[:, None])
        hidden = m.fc(ctx["target_hidden"][rows[:, None], pos])          # (B, N, d)
        x = m.layer_in(self._emb[0](ids[rows[:, None], pos + 1]), hidden)
        cos, sin = m.rotary_emb(x, pos)
        q, kk, vv = m.self_attn.qkv(x, cos, sin)
        Ks, Vs = [], []
        for b in range(B):
            n_b, st = int(nnew[b]), states[b]
            kb, vb = kk[b:b + 1, :, :n_b], vv[b:b + 1, :, :n_b]
            st["K"] = kb if "K" not in st else torch.cat([st["K"], kb], 2)
            st["V"] = vb if "V" not in st else torch.cat([st["V"], vb], 2)
            st["n"] = int(a[b])
            Ks.append(st["K"])
            Vs.append(st["V"])
        A = int(a.max())
        Kc = torch.zeros((B, kk.shape[1], A, kk.shape[3]), dtype=kk.dtype, device=dev)
        Vc = torch.zeros_like(Kc)
        for b in range(B):
            Kc[b, :, :Ks[b].shape[2]] = Ks[b][0]
            Vc[b, :, :Vs[b].shape[2]] = Vs[b][0]
        last = nnew - 1                                       # position a - 1
        qa = q[rows, :, last].unsqueeze(2)                    # (B, H, 1, hd)
        key_ok = torch.arange(A, device=dev)[None, :] < a[:, None]
        out = m.self_attn.attend(qa, Kc, Vc, _neg_mask(key_ok, x.dtype)[:, None, None, :])
        h_last = m.layer_out(hidden[rows, last].unsqueeze(1), out)     # (B, 1, d)
        toks, lps = [], []
        for s in range(L):
            lp = torch.log_softmax(self._head[0](m.norm(h_last)).float()[:, 0], -1)
            v, ix = torch.topk(lp, K, -1)
            toks.append(ix)
            lps.append(v)
            if s == L - 1:
                break
            x = m.layer_in(self._emb[0](ix[:, :1]), h_last)
            p = (a - 1 + s + 1).unsqueeze(1)                 # next_position = start + s
            cos, sin = m.rotary_emb(x, p)
            q1, k1, v1 = m.self_attn.qkv(x, cos, sin)
            Kc = torch.cat([Kc, k1], 2)                      # drafted positions: this round only
            Vc = torch.cat([Vc, v1], 2)
            key_ok = torch.cat([key_ok, torch.ones((B, 1), dtype=torch.bool, device=dev)], 1)
            out = m.self_attn.attend(q1, Kc, Vc, _neg_mask(key_ok, x.dtype)[:, None, None, :])
            h_last = m.layer_out(h_last, out)
        cand, logp = torch.stack(toks, 1), torch.stack(lps, 1)
        return cand, logp, _submit_len(logp[:, :, 0].exp().cumprod(-1), float(self.cfg["cost_c"]))

    # ----- the static contract: the same drafting function over harness-owned fixed-shape state -----
    def static_state(self, module, cfg):
        """Per-row key/value cache of the one decoder layer, one slot per position (+ the block width's slack)."""
        at = module.self_attn
        S = int(cfg["max_positions"])
        return {"K": ((S, at.n_kv, at.head_dim), torch.bfloat16), "V": ((S, at.n_kv, at.head_dim), torch.bfloat16)}

    @torch.no_grad()
    def prefill_static(self, module, ctx, state):
        """Fill the cache for the prompt positions 0 .. lengths - 2 (feature i pairs with token i + 1); eager, once per batch."""
        m = module
        ids, lens = ctx["input_ids"], ctx["lengths"]
        B, T = ids.shape
        n = T - 1
        dev = ids.device
        hidden = m.fc(ctx["target_hidden"][:, :n])
        x = m.layer_in(self._emb[0](ids[:, 1:T]), hidden)
        cos, sin = m.rotary_emb(x, torch.arange(n, device=dev)[None, :].expand(B, n))
        _, kk, vv = m.self_attn.qkv(x, cos, sin)
        ok = (torch.arange(n, device=dev)[None, :] < (lens - 1)[:, None])[:, :, None, None]
        zero = torch.zeros((), dtype=kk.dtype, device=dev)
        state["K"][:, :n] = torch.where(ok, kk.transpose(1, 2), zero)
        state["V"][:, :n] = torch.where(ok, vv.transpose(1, 2), zero)

    @torch.no_grad()
    def propose_static(self, module, ctx, state):
        """One round at a fixed width: extend the cache with the new positions (scattered at each row's own position), then
        draft L tokens one at a time on top of it.  No host synchronisation, no shape that depends on the data."""
        m = module
        L, cost = self.cfg["block_len"], float(self.cfg["cost_c"])
        ids, n_new = ctx["new_ids"], ctx["n_new"].long()
        B, W = ids.shape
        dev = ids.device
        rows = torch.arange(B, device=dev)
        pos = ctx["pos"].long()[:, None] + torch.arange(W, device=dev)[None, :]
        hidden = m.fc(ctx["new_hidden"])
        x = m.layer_in(self._emb[0](ids), hidden)
        cos, sin = m.rotary_emb(x, pos)
        q, kk, vv = m.self_attn.qkv(x, cos, sin)
        Kc, Vc = state["K"], state["V"]
        Kc[rows[:, None], pos] = kk.transpose(1, 2)
        Vc[rows[:, None], pos] = vv.transpose(1, 2)
        kview, vview = Kc.transpose(1, 2), Vc.transpose(1, 2)
        a = ctx["pos"].long() + n_new                                       # committed positions after this round
        last = (n_new - 1).clamp(min=0)
        keys = torch.arange(Kc.shape[1], device=dev)[None, :]
        out = m.self_attn.attend(q[rows, :, last].unsqueeze(2), kview, vview,
                                 _neg_mask(keys < a[:, None], x.dtype)[:, None, None, :])
        h_last = m.layer_out(hidden[rows, last].unsqueeze(1), out)
        toks, tops = [], []
        for s in range(L):
            lp = torch.log_softmax(self._head[0](m.norm(h_last)).float()[:, 0], -1)
            top = lp.argmax(-1)
            toks.append(top)
            if cost > 0:
                tops.append(lp.max(-1).values)
            if s == L - 1:
                break
            x = m.layer_in(self._emb[0](top[:, None]), h_last)
            p = (a + s)[:, None]
            cos, sin = m.rotary_emb(x, p)
            q1, k1, v1 = m.self_attn.qkv(x, cos, sin)
            Kc[rows[:, None], p] = k1.transpose(1, 2)                       # drafted positions: overwritten next round
            Vc[rows[:, None], p] = v1.transpose(1, 2)
            out = m.self_attn.attend(q1, kview, vview, _neg_mask(keys <= (a + s)[:, None], x.dtype)[:, None, None, :])
            h_last = m.layer_out(h_last, out)
        if cost > 0:
            nsub = _submit_len(torch.stack(tops, 1).exp().cumprod(-1), cost)
        else:
            nsub = torch.full((B,), L, dtype=torch.long, device=dev)
        return torch.stack(toks, 1), nsub
'''

OPS = [
    {"op": "replace", "file": _FILE, "start_line": 166, "end_line": 191,
     "content": _CONTENT},
]
