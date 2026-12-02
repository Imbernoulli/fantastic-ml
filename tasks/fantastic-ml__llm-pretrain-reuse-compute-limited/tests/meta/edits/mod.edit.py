"""Mixture-of-Depths — Raposo et al., arXiv:2404.02258 (2024).














































"""
_FILE = 'moe-lm/moe_plugin.py'

_CONTENT = '"""Mixture-of-Depths — Raposo et al., arXiv:2404.02258 (2024).\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n"""\nimport math\n\nimport torch\nimport torch.nn as nn\nimport torch.nn.functional as F\n\nfrom moe_lm import routing as R\nfrom moe_lm.model import rotary_cache, trunc_normal_\n\nCAPACITY = 0.125\n\n\ndef _rope_at(x, pos, theta, S):\n    """Half-RoPE of x [B, k, H, hd] at the absolute positions pos [B, k] (= apply_half_rope at those rows)."""\n    half = x.shape[-1] // 2\n    cos, sin = rotary_cache(S, half, theta, x.device)\n    cos, sin = cos[pos][:, :, None, :], sin[pos][:, :, None, :]\n    xr = x[..., :half]\n    x1, x2 = xr[..., : half // 2], xr[..., half // 2:]\n    rot = torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], dim=-1).to(x.dtype)\n    return torch.cat([rot, x[..., half:]], dim=-1)\n\n\nclass RoutedBlockParams(nn.Module):\n    def __init__(self, cfg, hidden=128):\n        super().__init__()\n        D, std = cfg.hidden_dim, cfg.initializer_std\n        self.router = R.tag(nn.Parameter(trunc_normal_(torch.empty(D), std)), "mechanism_vector")\n        self.p_w1 = R.tag(nn.Parameter(trunc_normal_(torch.empty(D, hidden), std)), "mechanism_matrix")\n        self.p_b1 = R.tag(nn.Parameter(torch.zeros(hidden)), "mechanism_vector")\n        self.p_w2 = R.tag(nn.Parameter(trunc_normal_(torch.empty(hidden), std)), "mechanism_vector")\n        self.p_b2 = R.tag(nn.Parameter(torch.zeros(1)), "mechanism_vector")\n\n    def weight(self, x):\n        return (x @ R.cdt(self.router)).float()                                  # [B, S]\n\n    def predict(self, x):\n        h = F.silu(x.detach() @ R.cdt(self.p_w1) + R.cdt(self.p_b1))\n        return (h @ R.cdt(self.p_w2)).float() + self.p_b2.float()               # [B, S] logits\n\n\nclass MoD(nn.Module):\n    def __init__(self, cfg, backbone):\n        super().__init__()\n        self.backbone = backbone\n        # every other block routes; a full-attention block always runs at full capacity\n        self.routed = {i: j for j, i in enumerate(b for b in range(0, cfg.num_layers, 2) if not cfg.is_long_layer(b))}\n        self.mod = nn.ModuleList([RoutedBlockParams(cfg, cfg.gated_norm_rank) for _ in self.routed])\n\n    def _routed_block(self, blk, x, idx, valid, r, seq):\n        """x + r * f(selected) scattered back; idx [B, k] sorted positions, valid [B, k] or None."""\n        B, S, D = x.shape\n        attn = blk.attn\n        ix = idx[..., None].expand(-1, -1, D)\n        xs = x.gather(1, ix)\n        pos = idx\n        segs = seq.segment_ids.gather(1, idx)\n        a = R.attn_in(blk, xs)\n        q, k, v = R.qkv(attn, a)\n        q, k = R.rms_norm_np(q), R.rms_norm_np(k)\n        if not attn.nope:\n            q, k = _rope_at(q, pos, attn.theta, S), _rope_at(k, pos, attn.theta, S)\n        q = q * attn.qk_mult\n        allowed = (pos[:, None, :] <= pos[:, :, None]) & (segs[:, None, :] == segs[:, :, None])\n        if attn.window is not None:\n            allowed = allowed & (pos[:, None, :] > pos[:, :, None] - attn.window)\n        if valid is not None:\n            allowed = (allowed & valid[:, None, :]) | torch.eye(idx.shape[1], dtype=torch.bool, device=x.device)\n        rep = attn.n // attn.m\n        y = F.scaled_dot_product_attention(q.transpose(1, 2), k.repeat_interleave(rep, 2).transpose(1, 2),\n                                           v.repeat_interleave(rep, 2).transpose(1, 2), attn_mask=allowed[:, None],\n                                           scale=1.0 / math.sqrt(attn.h)).transpose(1, 2)\n        att = R.attn_out(attn, y, v, a)\n        mo, _ = R.mlp_delta(blk, xs + att)\n        upd = r.gather(1, idx)[..., None].to(xs.dtype) * (att + mo)\n        if valid is not None:\n            upd = upd * valid[..., None].to(upd.dtype)\n        return x.scatter_add(1, ix, upd)\n\n    def _forward(self, tokens, seq):\n        bb = self.backbone\n        x = R.embed(bb, tokens)\n        B, S, _ = x.shape\n        bce = x.new_zeros((), dtype=torch.float32)\n        for i in range(len(bb.blocks)):\n            if i not in self.routed:\n                x, _ = R.block(bb, i, x, seq)\n                continue\n            p = self.mod[self.routed[i]]\n            r = p.weight(x)\n            logit = p.predict(x)\n            if self.training:\n                C = max(1, round(CAPACITY * S))\n                idx = torch.topk(r, C, dim=1).indices.sort(dim=1).values\n                valid = None\n                target = torch.zeros_like(logit).scatter(1, idx, 1.0)\n                bce = bce + F.binary_cross_entropy_with_logits(logit, target, reduction="sum")\n            else:\n                sel = logit > 0\n                cnt = sel.sum(1)\n                kmax = max(1, int(cnt.max()))\n                order = torch.argsort((~sel).to(torch.int8), dim=1, stable=True)   # selected first, in order\n                idx = order[:, :kmax]\n                valid = torch.arange(kmax, device=x.device)[None, :] < cnt[:, None]\n            x = self._routed_block(bb.blocks[i], x, idx, valid, r, seq)\n        return x, bce\n\n    def hidden(self, tokens, seq):\n        return self._forward(tokens, seq)[0]\n\n    def decode_init(self, batch, max_len, device):\n        """Decoding state: an ordinary key / value cache per unrouted block (a windowed layer\n        keeping its window), and per routed block and row only the ROUTED positions\' keys / values (within the\n        block\'s window), grown as tokens are routed."""\n        bb = self.backbone\n        out = {}\n        for i, blk in enumerate(bb.blocks):\n            if i in self.routed:\n                out[i] = [{"k": None, "v": None, "pos": None} for _ in range(batch)]\n            else:\n                out[i] = R.KVCache(blk.attn, batch, max_len, device, slots=blk.attn.window)\n        return out\n\n    def decode_step(self, tok, pos, seg_start, state):\n        bb = self.backbone\n        x = R.embed(bb, tok[:, None])\n        B = x.shape[0]\n        for i, blk in enumerate(bb.blocks):\n            if i not in self.routed:\n                x = R.block_step(bb, i, x, pos, seg_start, state[i])\n                continue\n            p = self.mod[self.routed[i]]\n            r = p.weight(x)[:, 0]                                               # [B]\n            sel = (p.predict(x) > 0)[:, 0]                                      # [B] routed at evaluation\n            if not bool(sel.any()):\n                continue\n            attn = blk.attn\n            a = R.attn_in(blk, x)\n            q, k, v = R.qkv(attn, a)\n            q, k = R.rms_norm_np(q), R.rms_norm_np(k)\n            if not attn.nope:\n                q, k = R.rope_at(q, pos, attn.theta), R.rope_at(k, pos, attn.theta)\n            q = q * attn.qk_mult\n            ys = []\n            for b in range(B):\n                if not bool(sel[b]):\n                    ys.append(torch.zeros_like(q[b:b + 1]))\n                    continue\n                c = state[i][b]\n                kb, vb = k[b:b + 1, 0, :, None], v[b:b + 1, 0, :, None]      # [1, m, 1, hd]\n                pb = torch.tensor([pos], device=x.device)\n                if c["k"] is None:\n                    c["k"], c["v"], c["pos"] = kb, vb, pb\n                else:\n                    c["k"], c["v"], c["pos"] = (torch.cat([c["k"], kb], 2), torch.cat([c["v"], vb], 2),\n                                                torch.cat([c["pos"], pb]))\n                if attn.window is not None:                                     # drop what the window cannot see\n                    keep = c["pos"] > pos - attn.window\n                    if not bool(keep.all()):\n                        c["k"], c["v"], c["pos"] = c["k"][:, :, keep], c["v"][:, :, keep], c["pos"][keep]\n                ys.append(R.attend_kv(attn, q[b:b + 1], c["k"], c["v"], c["pos"], pos, seg_start[b:b + 1]))\n            y = torch.cat(ys, 0)\n            att = R.attn_out(attn, y, v, a)\n            mo, _ = R.mlp_delta(blk, x + att)\n            upd = r[:, None, None].to(x.dtype) * (att + mo)\n            x = x + upd * sel[:, None, None].to(x.dtype)\n        return x[:, 0], state\n\n    def loss(self, tokens, loss_weight, seq, ctx):\n        h, bce = self._forward(tokens, seq)\n        return R.lm_loss_sum(self.backbone, h, tokens, loss_weight) + bce\n\n\ndef make_model(cfg, backbone):\n    return MoD(cfg, backbone)\n'

OPS = [
    {
        "op": "replace",
        "file": _FILE,
        "start_line": 45,
        "end_line": 79,
        "content": _CONTENT,
    },
]
