"""Lrt.
Huang et al., "Latent Recurrent Transformer", arXiv:2605.26797, 2026.































































"""
import torch
import torch.nn as nn

from moe_lm import routing as R
from moe_lm.model import _ChunkedLinearCE


def shift_reset(m, starts):
    """Memory for each position: the previous position's state, zero at document starts."""
    prev = torch.cat([torch.zeros_like(m[:, :1]), m[:, :-1]], dim=1)
    return torch.where(starts[..., None], torch.zeros_like(prev), prev)


def ce_sum(bb, h, labels, weight, ce_chunk=4096):
    """sum_t w_t CE(readout(final(h_t)), labels_t): the trainer's fused loss with explicit labels."""
    hn = R.final(bb, h)
    B, S, D = hn.shape
    return _ChunkedLinearCE.apply(hn.reshape(B * S, D), R.cdt(bb.output_proj), labels.reshape(-1),
                                  weight.reshape(-1).float(), ce_chunk)


class LRT(nn.Module):
    S_SUBSETS = 2                 # interleaved subsets
    SRC_FRAC = 0.6                # source layer: 12 of 20 (Table 2)
    GAMMA0 = 0.1
    EVAL = "recurrent"

    def __init__(self, cfg, backbone):
        super().__init__()
        self.backbone = backbone
        L, D = cfg.num_layers, cfg.hidden_dim
        a0 = backbone.blocks[0].attn
        self.m_heads, self.hd = a0.m, a0.h
        self.L = L
        self.src = min(L, max(1, int(round(self.SRC_FRAC * L))))       # memory = output of block src-1
        std = cfg.initializer_std
        kv = self.m_heads * self.hd
        self.w_k = nn.ParameterList([R.tag(nn.Parameter(torch.nn.init.trunc_normal_(
            torch.empty(D, kv), std=1.0, a=-3.0, b=3.0) * std), "mechanism_matrix") for _ in range(L)])
        self.w_v = nn.ParameterList([R.tag(nn.Parameter(torch.nn.init.trunc_normal_(
            torch.empty(D, kv), std=1.0, a=-3.0, b=3.0) * std), "mechanism_matrix") for _ in range(L)])
        self.w_g = nn.ParameterList([R.tag(nn.Parameter(torch.zeros(D, 2 * self.m_heads)), "mechanism_vector")
                                     for _ in range(L)])
        self.alpha = R.tag(nn.Parameter(torch.ones(L)), "mechanism_vector")
        self.gamma = R.tag(nn.Parameter(torch.full((L,), self.GAMMA0)), "mechanism_vector")

    # ---- one layer: projections with memory injection (shared by all paths) ----
    def _inject(self, l, x, m):
        """x_bar, attention input a, raw q, mixed raw k (pre qk-norm / RoPE), mixed v."""
        bb = self.backbone
        blk = bb.blocks[l]
        attn = blk.attn
        xb = R.cdt(self.alpha[l]) * x + R.cdt(self.gamma[l]) * m
        a = R.attn_in(blk, xb)
        q, k, v = R.qkv(attn, a)
        g = 2 * torch.sigmoid(a @ R.cdt(self.w_g[l]))
        gl, gr = g[..., :self.m_heads, None], g[..., self.m_heads:, None]
        B, S = x.shape[:2]
        k = gl * k + gr * (m @ R.cdt(self.w_k[l])).view(B, S, self.m_heads, self.hd)
        v = gl * v + gr * (m @ R.cdt(self.w_v[l])).view(B, S, self.m_heads, self.hd)
        return xb, a, q, k, v

    def _layer_full(self, l, x, m, seq):
        attn = self.backbone.blocks[l].attn
        xb, a, q, k, v = self._inject(l, x, m)
        qn, kn = R.qk_finish(attn, q, k)
        x = xb + R.attn_out(attn, R.attend(attn, qn, kn, v, seq), v, a)
        x, _ = R.mlp_half(self.backbone.blocks[l], x)
        return x, k, v

    def _layer_subset(self, l, x, m, kbuf, vbuf, idx, seq):
        """Subset positions idx only: fresh K/V written into the buffer, queries at idx attend
        to the updated full-length buffer (gpt.py forward_interleaved)."""
        attn = self.backbone.blocks[l].attn
        xb, a, q, k, v = self._inject(l, x, m)
        kfull = kbuf.index_copy(1, idx, k)
        vfull = vbuf.index_copy(1, idx, v)
        B, S = kbuf.shape[:2]
        qfull = q.new_zeros(B, S, q.shape[2], q.shape[3]).index_copy(1, idx, q)
        qn, kn = R.qk_finish(attn, qfull, kfull)
        y = R.attend(attn, qn, kn, vfull, seq).index_select(1, idx)
        x = xb + R.attn_out(attn, y, v, a)
        x, _ = R.mlp_half(self.backbone.blocks[l], x)
        return x, kfull, vfull

    def _ckpt(self, fn, *args):
        bb = self.backbone
        if bb.remat and self.training and torch.is_grad_enabled():
            return torch.utils.checkpoint.checkpoint(fn, *args, use_reentrant=False)
        return fn(*args)

    # ---- full-sequence forward on a given (already shifted) memory ----
    def _full(self, tokens, mem, seq, capture=False):
        x = R.embed(self.backbone, tokens)
        src_state, kvs = None, []
        for l in range(self.L):
            x, k, v = self._ckpt(self._layer_full, l, x, mem, seq)
            if capture:
                kvs.append((k, v))
            if l == self.src - 1:
                src_state = R.rms_norm_np(x)
        return x, src_state, kvs

    def refine(self, tokens, seq, passes):
        """Full-sequence refinement (S = 1 case): init forward on a zero memory, then `passes`
        forwards each fed shift(source states of the previous one).  Returns all final states."""
        starts = R.segment_start_mask(seq)
        x0 = R.embed(self.backbone, tokens)
        h, m, _ = self._full(tokens, torch.zeros_like(x0), seq)
        outs = [h]
        for _ in range(passes):
            h, m, _ = self._full(tokens, shift_reset(m, starts), seq)
            outs.append(h)
        return outs

    def hidden(self, tokens, seq, passes=1):
        return self.refine(tokens, seq, passes)[-1]

    def interleaved_losses(self, tokens, loss_weight, seq, S_sub=None):
        """[L_init, L_I1, ..., L_IS] as weighted CE SUMS (gpt.py forward_interleaved_train)."""
        bb = self.backbone
        S_sub = S_sub or self.S_SUBSETS
        B, S = tokens.shape
        starts = R.segment_start_mask(seq)
        labels = R.next_labels(tokens)
        e = R.embed(bb, tokens)
        h, m, kvs = self._full(tokens, torch.zeros_like(e), seq, capture=True)
        losses = [ce_sum(bb, h, labels, loss_weight)]
        pos = torch.arange(S, device=tokens.device)
        for s in range(S_sub):
            idx = pos[(pos % S_sub) == s]
            mem = shift_reset(m, starts).index_select(1, idx)          # latest state of t-1
            x = e.index_select(1, idx)
            m_sub = None
            for l in range(self.L):
                kb, vb = kvs[l]
                x, kb, vb = self._ckpt(self._layer_subset, l, x, mem, kb, vb, idx, seq)
                kvs[l] = (kb, vb)                                        # written back for the next subset
                if l == self.src - 1:
                    m_sub = R.rms_norm_np(x)
            m = m.index_copy(1, idx, m_sub)                              # merged states
            losses.append(ce_sum(bb, x, labels.index_select(1, idx), loss_weight.index_select(1, idx)))
        return losses

    def loss(self, tokens, loss_weight, seq, ctx):
        S_sub = self.S_SUBSETS
        ls = self.interleaved_losses(tokens, loss_weight, seq, S_sub)
        # per-forward MEAN CE averaged over the S + 1 forwards; as a sum over positions (the
        # trainer divides by the weighted position count N): subset sums count S-fold (|I_s| = N/S)
        return (ls[0] + S_sub * torch.stack(ls[1:]).sum()) / (S_sub + 1)

    # ---- exact recurrence ----
    def decode_init(self, batch, max_len, device):
        bb = self.backbone
        return {"kv": R.new_caches(bb, range(self.L), batch, max_len, device), "m": None}

    def decode_step(self, tok, pos, seg_start, state):
        bb = self.backbone
        x = R.embed(bb, tok[:, None])
        if state["m"] is None:
            m = torch.zeros_like(x)
        else:
            m = torch.where((seg_start == pos)[:, None, None], torch.zeros_like(state["m"]), state["m"])
        m_new = None
        for l in range(self.L):
            attn = bb.blocks[l].attn
            cache = state["kv"][l]
            xb, a, q, k, v = self._inject(l, x, m)
            q, k = R.rms_norm_np(q), R.rms_norm_np(k)
            if not attn.nope:
                q, k = R.rope_at(q, pos, attn.theta), R.rope_at(k, pos, attn.theta)
            q = q * attn.qk_mult
            cache.k[:, :, pos] = k[:, 0].to(cache.k.dtype)
            cache.v[:, :, pos] = v[:, 0].to(cache.v.dtype)
            y = R.attend_step(attn, q, cache, pos, seg_start)
            x = xb + R.attn_out(attn, y, v, a)
            x, _ = R.mlp_half(bb.blocks[l], x)
            if l == self.src - 1:
                m_new = R.rms_norm_np(x)
        state["m"] = m_new
        return x[:, 0], state


def make_model(cfg, backbone):
    return LRT(cfg, backbone)
