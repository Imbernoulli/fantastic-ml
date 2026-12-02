"""Lrt.
Huang et al., "Latent Recurrent Transformer", arXiv:2605.26797, 2026.

































































"""
_FILE = 'moe-lm/moe_plugin.py'

_CONTENT = '"""Lrt.\nHuang et al., "Latent Recurrent Transformer", arXiv:2605.26797, 2026.\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n"""\nimport torch\nimport torch.nn as nn\n\nfrom moe_lm import routing as R\nfrom moe_lm.model import _ChunkedLinearCE\n\n\ndef shift_reset(m, starts):\n    """Memory for each position: the previous position\'s state, zero at document starts."""\n    prev = torch.cat([torch.zeros_like(m[:, :1]), m[:, :-1]], dim=1)\n    return torch.where(starts[..., None], torch.zeros_like(prev), prev)\n\n\ndef ce_sum(bb, h, labels, weight, ce_chunk=4096):\n    """sum_t w_t CE(readout(final(h_t)), labels_t): the trainer\'s fused loss with explicit labels."""\n    hn = R.final(bb, h)\n    B, S, D = hn.shape\n    return _ChunkedLinearCE.apply(hn.reshape(B * S, D), R.cdt(bb.output_proj), labels.reshape(-1),\n                                  weight.reshape(-1).float(), ce_chunk)\n\n\nclass LRT(nn.Module):\n    S_SUBSETS = 2                 # interleaved subsets\n    SRC_FRAC = 0.6                # source layer: 12 of 20 (Table 2)\n    GAMMA0 = 0.1\n    EVAL = "recurrent"\n\n    def __init__(self, cfg, backbone):\n        super().__init__()\n        self.backbone = backbone\n        L, D = cfg.num_layers, cfg.hidden_dim\n        a0 = backbone.blocks[0].attn\n        self.m_heads, self.hd = a0.m, a0.h\n        self.L = L\n        self.src = min(L, max(1, int(round(self.SRC_FRAC * L))))       # memory = output of block src-1\n        std = cfg.initializer_std\n        kv = self.m_heads * self.hd\n        self.w_k = nn.ParameterList([R.tag(nn.Parameter(torch.nn.init.trunc_normal_(\n            torch.empty(D, kv), std=1.0, a=-3.0, b=3.0) * std), "mechanism_matrix") for _ in range(L)])\n        self.w_v = nn.ParameterList([R.tag(nn.Parameter(torch.nn.init.trunc_normal_(\n            torch.empty(D, kv), std=1.0, a=-3.0, b=3.0) * std), "mechanism_matrix") for _ in range(L)])\n        self.w_g = nn.ParameterList([R.tag(nn.Parameter(torch.zeros(D, 2 * self.m_heads)), "mechanism_vector")\n                                     for _ in range(L)])\n        self.alpha = R.tag(nn.Parameter(torch.ones(L)), "mechanism_vector")\n        self.gamma = R.tag(nn.Parameter(torch.full((L,), self.GAMMA0)), "mechanism_vector")\n\n    # ---- one layer: projections with memory injection (shared by all paths) ----\n    def _inject(self, l, x, m):\n        """x_bar, attention input a, raw q, mixed raw k (pre qk-norm / RoPE), mixed v."""\n        bb = self.backbone\n        blk = bb.blocks[l]\n        attn = blk.attn\n        xb = R.cdt(self.alpha[l]) * x + R.cdt(self.gamma[l]) * m\n        a = R.attn_in(blk, xb)\n        q, k, v = R.qkv(attn, a)\n        g = 2 * torch.sigmoid(a @ R.cdt(self.w_g[l]))\n        gl, gr = g[..., :self.m_heads, None], g[..., self.m_heads:, None]\n        B, S = x.shape[:2]\n        k = gl * k + gr * (m @ R.cdt(self.w_k[l])).view(B, S, self.m_heads, self.hd)\n        v = gl * v + gr * (m @ R.cdt(self.w_v[l])).view(B, S, self.m_heads, self.hd)\n        return xb, a, q, k, v\n\n    def _layer_full(self, l, x, m, seq):\n        attn = self.backbone.blocks[l].attn\n        xb, a, q, k, v = self._inject(l, x, m)\n        qn, kn = R.qk_finish(attn, q, k)\n        x = xb + R.attn_out(attn, R.attend(attn, qn, kn, v, seq), v, a)\n        x, _ = R.mlp_half(self.backbone.blocks[l], x)\n        return x, k, v\n\n    def _layer_subset(self, l, x, m, kbuf, vbuf, idx, seq):\n        """Subset positions idx only: fresh K/V written into the buffer, queries at idx attend\n        to the updated full-length buffer (gpt.py forward_interleaved)."""\n        attn = self.backbone.blocks[l].attn\n        xb, a, q, k, v = self._inject(l, x, m)\n        kfull = kbuf.index_copy(1, idx, k)\n        vfull = vbuf.index_copy(1, idx, v)\n        B, S = kbuf.shape[:2]\n        qfull = q.new_zeros(B, S, q.shape[2], q.shape[3]).index_copy(1, idx, q)\n        qn, kn = R.qk_finish(attn, qfull, kfull)\n        y = R.attend(attn, qn, kn, vfull, seq).index_select(1, idx)\n        x = xb + R.attn_out(attn, y, v, a)\n        x, _ = R.mlp_half(self.backbone.blocks[l], x)\n        return x, kfull, vfull\n\n    def _ckpt(self, fn, *args):\n        bb = self.backbone\n        if bb.remat and self.training and torch.is_grad_enabled():\n            return torch.utils.checkpoint.checkpoint(fn, *args, use_reentrant=False)\n        return fn(*args)\n\n    # ---- full-sequence forward on a given (already shifted) memory ----\n    def _full(self, tokens, mem, seq, capture=False):\n        x = R.embed(self.backbone, tokens)\n        src_state, kvs = None, []\n        for l in range(self.L):\n            x, k, v = self._ckpt(self._layer_full, l, x, mem, seq)\n            if capture:\n                kvs.append((k, v))\n            if l == self.src - 1:\n                src_state = R.rms_norm_np(x)\n        return x, src_state, kvs\n\n    def refine(self, tokens, seq, passes):\n        """Full-sequence refinement (S = 1 case): init forward on a zero memory, then `passes`\n        forwards each fed shift(source states of the previous one).  Returns all final states."""\n        starts = R.segment_start_mask(seq)\n        x0 = R.embed(self.backbone, tokens)\n        h, m, _ = self._full(tokens, torch.zeros_like(x0), seq)\n        outs = [h]\n        for _ in range(passes):\n            h, m, _ = self._full(tokens, shift_reset(m, starts), seq)\n            outs.append(h)\n        return outs\n\n    def hidden(self, tokens, seq, passes=1):\n        return self.refine(tokens, seq, passes)[-1]\n\n    def interleaved_losses(self, tokens, loss_weight, seq, S_sub=None):\n        """[L_init, L_I1, ..., L_IS] as weighted CE SUMS (gpt.py forward_interleaved_train)."""\n        bb = self.backbone\n        S_sub = S_sub or self.S_SUBSETS\n        B, S = tokens.shape\n        starts = R.segment_start_mask(seq)\n        labels = R.next_labels(tokens)\n        e = R.embed(bb, tokens)\n        h, m, kvs = self._full(tokens, torch.zeros_like(e), seq, capture=True)\n        losses = [ce_sum(bb, h, labels, loss_weight)]\n        pos = torch.arange(S, device=tokens.device)\n        for s in range(S_sub):\n            idx = pos[(pos % S_sub) == s]\n            mem = shift_reset(m, starts).index_select(1, idx)          # latest state of t-1\n            x = e.index_select(1, idx)\n            m_sub = None\n            for l in range(self.L):\n                kb, vb = kvs[l]\n                x, kb, vb = self._ckpt(self._layer_subset, l, x, mem, kb, vb, idx, seq)\n                kvs[l] = (kb, vb)                                        # written back for the next subset\n                if l == self.src - 1:\n                    m_sub = R.rms_norm_np(x)\n            m = m.index_copy(1, idx, m_sub)                              # merged states\n            losses.append(ce_sum(bb, x, labels.index_select(1, idx), loss_weight.index_select(1, idx)))\n        return losses\n\n    def loss(self, tokens, loss_weight, seq, ctx):\n        S_sub = self.S_SUBSETS\n        ls = self.interleaved_losses(tokens, loss_weight, seq, S_sub)\n        # per-forward MEAN CE averaged over the S + 1 forwards; as a sum over positions (the\n        # trainer divides by the weighted position count N): subset sums count S-fold (|I_s| = N/S)\n        return (ls[0] + S_sub * torch.stack(ls[1:]).sum()) / (S_sub + 1)\n\n    # ---- exact recurrence ----\n    def decode_init(self, batch, max_len, device):\n        bb = self.backbone\n        return {"kv": R.new_caches(bb, range(self.L), batch, max_len, device), "m": None}\n\n    def decode_step(self, tok, pos, seg_start, state):\n        bb = self.backbone\n        x = R.embed(bb, tok[:, None])\n        if state["m"] is None:\n            m = torch.zeros_like(x)\n        else:\n            m = torch.where((seg_start == pos)[:, None, None], torch.zeros_like(state["m"]), state["m"])\n        m_new = None\n        for l in range(self.L):\n            attn = bb.blocks[l].attn\n            cache = state["kv"][l]\n            xb, a, q, k, v = self._inject(l, x, m)\n            q, k = R.rms_norm_np(q), R.rms_norm_np(k)\n            if not attn.nope:\n                q, k = R.rope_at(q, pos, attn.theta), R.rope_at(k, pos, attn.theta)\n            q = q * attn.qk_mult\n            cache.k[:, :, pos] = k[:, 0].to(cache.k.dtype)\n            cache.v[:, :, pos] = v[:, 0].to(cache.v.dtype)\n            y = R.attend_step(attn, q, cache, pos, seg_start)\n            x = xb + R.attn_out(attn, y, v, a)\n            x, _ = R.mlp_half(bb.blocks[l], x)\n            if l == self.src - 1:\n                m_new = R.rms_norm_np(x)\n        state["m"] = m_new\n        return x[:, 0], state\n\n\ndef make_model(cfg, backbone):\n    return LRT(cfg, backbone)\n'

OPS = [
    {
        "op": "replace",
        "file": _FILE,
        "start_line": 39,
        "end_line": 59,
        "content": _CONTENT,
    },
]
