"""FusedKV — Lin et al., "Reconstructing KV Caches with Cross-layer Fusion For Enhanced Transformers", arXiv:2512.03870 (ICLR 2026).










































"""
_FILE = 'moe-lm/moe_plugin.py'

_CONTENT = '"""FusedKV — Lin et al., "Reconstructing KV Caches with Cross-layer Fusion For Enhanced Transformers", arXiv:2512.03870 (ICLR 2026).\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n"""\nimport torch\nimport torch.nn as nn\n\nfrom moe_lm import routing as R\nfrom moe_lm.model import rotary_cache\n\n\ndef _q_only(attn, a):\n    B, S, _ = a.shape\n    return (a @ R.cdt(attn.w_q)).view(B, S, attn.n, attn.h)\n\n\nclass KVCoeff(nn.Module):\n    """One reconstruction layer\'s fusion weights (old: the accumulated / first source, new: the other source)."""\n\n    def __init__(self, m, hd):\n        super().__init__()\n        self.hd = hd\n        nk = hd // 4 + hd // 2\n        self.k_old = R.tag(nn.Parameter(torch.randn(m, nk)), "mechanism_vector")\n        self.k_new = R.tag(nn.Parameter(torch.randn(m, nk)), "mechanism_vector")\n        self.v_old = R.tag(nn.Parameter(torch.randn(m, hd)), "mechanism_vector")\n        self.v_new = R.tag(nn.Parameter(torch.randn(m, hd)), "mechanism_vector")\n\n    def _kw(self, w):\n        r = self.hd // 4\n        return torch.cat([w[:, :r], w[:, :r], w[:, r:]], dim=-1)            # tie the rotation pairs\n\n    @staticmethod\n    def _fuse(w_old, old, w_new, new):\n        return (old.float() * w_old + new.float() * w_new).to(new.dtype)\n\n    def keys(self, old, new):\n        return self._fuse(self._kw(self.k_old), old, self._kw(self.k_new), new)\n\n    def values(self, old, new):\n        return self._fuse(self.v_old, old, self.v_new, new)\n\n\nclass FusedKV(nn.Module):\n    def __init__(self, cfg, backbone):\n        super().__init__()\n        self.backbone = backbone\n        self.L = cfg.num_layers\n        self.n = self.L // 2\n        m, hd = cfg.num_kv_heads, cfg.inferred_head_dim\n        self.coeff = nn.ModuleList([KVCoeff(m, hd) for _ in range(self.L - self.n)])\n\n    def hidden(self, tokens, seq):\n        bb = self.backbone\n        x = R.embed(bb, tokens)\n        for i, blk in enumerate(bb.blocks):\n            attn = blk.attn\n            a = R.attn_in(blk, x)\n            rope = not attn.nope\n            if i < self.n:                                       # storage layer\n                q, k, v = R.qkv(attn, a)\n                q, k = R.rms_norm_np(q), R.rms_norm_np(k)        # k_layernorm; fused before RoPE\n                if i == 0:\n                    k0, v0 = k, v\n                if i == self.n - 1:\n                    kn, vn = k, v\n            else:                                                # reconstruction layer\n                c = self.coeff[i - self.n]\n                if i == self.n:\n                    k, v = c.keys(k0, kn), c.values(v0, vn)\n                else:\n                    k, v = c.keys(k, kn), c.values(v, v0)\n                q = R.rms_norm_np(_q_only(attn, a))\n            kr = k\n            if rope:\n                q, kr = R.apply_half_rope(q, attn.theta), R.apply_half_rope(k, attn.theta)\n            q = q * attn.qk_mult\n            x = x + R.attn_out(attn, R.attend(attn, q, kr, v, seq), v, a)\n            x, _ = R.mlp_half(blk, x)\n        return x\n\n    def loss(self, tokens, loss_weight, seq, ctx):\n        return R.lm_loss_sum(self.backbone, self.hidden(tokens, seq), tokens, loss_weight)\n\n    def decode_init(self, batch, max_len, device):\n        """Decoding state: the storage layers\' caches only.  Layers 0 and n-1 keep their\n        normed, pre-RoPE keys and values (the fusion sources) as long as any layer that reads them looks back;\n        the other storage layers keep their window; a reconstruction layer stores nothing (its keys / values are\n        fused from the sources at every step)."""\n        bb = self.backbone\n        wins = [blk.attn.window for blk in bb.blocks]\n        out = {}\n        for i in range(self.n):\n            if i in (0, self.n - 1):\n                rd = [wins[i]] + wins[self.n:]\n                slots = None if any(w is None for w in rd) else max(rd)\n            else:\n                slots = wins[i]\n            out[i] = R.KVCache(bb.blocks[i].attn, batch, max_len, device, slots=slots)\n        return out\n\n    def decode_step(self, tok, pos, seg_start, state):\n        bb = self.backbone\n        x = R.embed(bb, tok[:, None])\n        for i, blk in enumerate(bb.blocks):\n            attn = blk.attn\n            a = R.attn_in(blk, x)\n            rope = not attn.nope\n            if i < self.n:\n                q, k, v = R.qkv(attn, a)\n                q, k = R.rms_norm_np(q), R.rms_norm_np(k)\n                cache = state[i]\n                if i in (0, self.n - 1):                         # a fusion source: cached before RoPE\n                    cache.write(pos, k[:, 0], v[:, 0])\n                    kk, vv, sp = cache.slots(pos)\n                    if rope:\n                        q, kk = R.rope_at(q, pos, attn.theta), _rope_pos(kk, sp, attn.theta)\n                    y = R.attend_kv(attn, q * attn.qk_mult, kk, vv, sp, pos, seg_start)\n                else:\n                    if rope:\n                        q, k = R.rope_at(q, pos, attn.theta), R.rope_at(k, pos, attn.theta)\n                    cache.write(pos, k[:, 0], v[:, 0])\n                    y = R.attend_step(attn, q * attn.qk_mult, cache, pos, seg_start)\n                x = x + R.attn_out(attn, y, v, a)\n            else:\n                if i == self.n:                                  # the fused keys / values over the sources\' slots\n                    s0, sn = state[0], state[self.n - 1]\n                    k0, v0, sp = s0.slots(pos)\n                    kn, vn = sn.at(sp)\n                    t = lambda z: z.transpose(1, 2)              # noqa: E731  [B, m, L, hd] <-> [B, L, m, hd]\n                    k0, v0, kn, vn = t(k0), t(v0), t(kn), t(vn)\n                    fk, fv = k0, v0\n                c = self.coeff[i - self.n]\n                if i == self.n:\n                    fk, fv = c.keys(k0, kn), c.values(v0, vn)\n                else:\n                    fk, fv = c.keys(fk, kn), c.values(fv, v0)\n                kk, vv = fk.transpose(1, 2), fv.transpose(1, 2)\n                q = R.rms_norm_np(_q_only(attn, a))\n                if rope:\n                    q, kk = R.rope_at(q, pos, attn.theta), _rope_pos(kk, sp, attn.theta)\n                y = R.attend_kv(attn, q * attn.qk_mult, kk, vv, sp, pos, seg_start)\n                vcur = vv[:, :, (sp == pos).nonzero()[0, 0]][:, None]          # this position\'s fused value\n                x = x + R.attn_out(attn, y, vcur, a)\n            x, _ = R.mlp_half(blk, x)\n        return x[:, 0], state\n\n\ndef _rope_pos(x, positions, theta):\n    """Half-RoPE of cached keys x [B, m, L, hd] at their absolute positions (= apply_half_rope at those rows)."""\n    half = x.shape[-1] // 2\n    n = max(8192, int(positions.max()) + 1)\n    cos, sin = rotary_cache(n, half, theta, x.device)\n    p = positions.clamp(min=0)\n    cos, sin = cos[p][None, None], sin[p][None, None]\n    xr = x[..., :half]\n    x1, x2 = xr[..., : half // 2], xr[..., half // 2:]\n    rot = torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], dim=-1).to(x.dtype)\n    return torch.cat([rot, x[..., half:]], dim=-1)\n\n\ndef make_model(cfg, backbone):\n    return FusedKV(cfg, backbone)\n'

OPS = [
    {
        "op": "replace",
        "file": _FILE,
        "start_line": 45,
        "end_line": 79,
        "content": _CONTENT,
    },
]
