"""SambaY-A — Ren et al., "Decoder-Hybrid-Decoder Architecture for Efficient Reasoning with Long Generation", arXiv:2507.06607 (2025).













































"""
_FILE = 'moe-lm/moe_plugin.py'

_CONTENT = '"""SambaY-A — Ren et al., "Decoder-Hybrid-Decoder Architecture for Efficient Reasoning with Long Generation", arXiv:2507.06607 (2025).\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n"""\nimport math\n\nimport torch\nimport torch.nn as nn\nimport torch.nn.functional as F\n\nfrom moe_lm import routing as R\n\nCHUNK = 256\nGATE_NORMALIZER = 16.0\nSUBLN_EPS = 1e-5\n\n\ndef _xavier(shape, gain):\n    fan_in, fan_out = shape\n    bound = gain * math.sqrt(6.0 / (fan_in + fan_out))\n    return torch.empty(shape).uniform_(-bound, bound)\n\n\ndef gated_retention(q, k, v, g, seg, chunk=CHUNK):\n    """Chunkwise gated retention with document resets."""\n    B, S, H, dk = q.shape\n    dv = v.shape[-1]\n    C = min(chunk, S)\n    N = -(-S // C)\n    P = N * C - S\n    if P:                                           # pad at the end: later positions never reach earlier ones\n        q = F.pad(q, (0, 0, 0, 0, 0, P))\n        k = F.pad(k, (0, 0, 0, 0, 0, P))\n        v = F.pad(v, (0, 0, 0, 0, 0, P))\n        g = F.pad(g, (0, 0, 0, P))\n        seg = torch.cat([seg, seg[:, -1:].expand(B, P)], 1)\n    qc = q.view(B, N, C, H, dk).permute(0, 3, 1, 2, 4)                 # [B, H, N, C, dk]\n    kc = k.view(B, N, C, H, dk).permute(0, 3, 1, 2, 4)\n    vc = v.view(B, N, C, H, dv).permute(0, 3, 1, 2, 4)\n    gc = g.view(B, N, C, H).permute(0, 3, 1, 2).cumsum(-1)              # in-chunk inclusive cumsum, fp32\n    sc = seg.view(B, N, C)\n    # intra-chunk: (q_i . k_j) exp(G_i - G_j), j <= i, same document\n    causal = torch.ones(C, C, dtype=torch.bool, device=q.device).tril()\n    same = (sc[:, :, :, None] == sc[:, :, None, :]) & causal               # [B, N, C, C]\n    dec = (gc[..., :, None] - gc[..., None, :]).masked_fill(~same[:, None], float("-inf")).exp()\n    att = (qc @ kc.transpose(-1, -2)) * dec.to(qc.dtype)\n    o = att @ vc                                                          # [B, H, N, C, dv]\n    # cross-chunk: the state entering chunk n holds the keys of the document open at its first position\n    seg_first, seg_last = sc[:, :, 0], sc[:, :, -1]                       # [B, N]\n    last = gc[..., -1:]\n    wk = (last - gc).exp() * (sc == seg_last[..., None])[:, None]         # decay of key j to its chunk end\n    U = (kc.float() * wk[..., None]).transpose(-1, -2) @ vc.float()       # [B, H, N, dk, dv]\n    A = gc[..., -1].double()                                              # total log-decay of each chunk\n    cA = A.cumsum(-1)\n    dc = (cA - A)[..., :, None] - cA[..., None, :]                        # sum of A over chunks m < t < n\n    n_i = torch.arange(N, device=q.device)\n    reach = (n_i[None, :] < n_i[:, None])[None] & (seg_last[:, None, :] == seg_first[:, :, None])   # [B, n, m]\n    Dc = dc.masked_fill(~reach[:, None], float("-inf")).exp().float()\n    St = torch.einsum("bhnm,bhmkv->bhnkv", Dc, U)                         # state at the start of chunk n\n    qd = qc.float() * (gc.exp() * (sc == seg_first[..., None])[:, None])[..., None]\n    o = o + (qd @ St).to(o.dtype)\n    return o.permute(0, 2, 3, 1, 4).reshape(B, N * C, H, dv)[:, :S]\n\n\nclass GatedRetention(nn.Module):\n    def __init__(self, cfg):\n        super().__init__()\n        D, H, hd = cfg.hidden_dim, cfg.num_heads, cfg.inferred_head_dim\n        gain = 2 ** -2.5\n        self.k_proj = R.tag(nn.Parameter(_xavier((D, H * hd), gain)), "mechanism_matrix")\n        self.v_proj = R.tag(nn.Parameter(_xavier((D, H * hd), gain)), "mechanism_matrix")\n        self.g_proj = R.tag(nn.Parameter(_xavier((D, D), gain)), "mechanism_matrix")\n        self.gt_proj = R.tag(nn.Parameter(_xavier((D, H), gain)), "mechanism_vector")\n\n    def delta(self, blk, x, seq):\n        """Gated-retention output using the block\'s w_q / w_o."""\n        attn = blk.attn\n        a = R.attn_in(blk, x)\n        B0, S0, _ = a.shape\n        q = (a @ R.cdt(attn.w_q)).view(B0, S0, attn.n, attn.h)\n        k = (a @ R.cdt(self.k_proj)).view(B0, S0, attn.n, attn.h)\n        v = (a @ R.cdt(self.v_proj)).view(B0, S0, attn.n, attn.h)\n        q, k = R.qk_finish(attn, q, k, rope=True)\n        k = k * (attn.h ** -0.5)\n        g = F.logsigmoid((a @ R.cdt(self.gt_proj)).float()) / GATE_NORMALIZER\n        o = gated_retention(q, k, v, g, seq.segment_ids)\n        o = R.rms_norm_np(o, SUBLN_EPS)\n        B, S = x.shape[:2]\n        o = F.silu(a @ R.cdt(self.g_proj)) * o.reshape(B, S, attn.n * attn.h)\n        return o @ R.cdt(attn.w_o)\n\n    def step(self, blk, x, pos, seg_start, S):\n        """One position of the retention (decoding): S [B, H, hd, hd] fp32 is the recurrent state\n        S_t = exp(g_t) S_{t-1} + k_t^T v_t (reset at each document start), o_t = q_t S_t."""\n        attn = blk.attn\n        a = R.attn_in(blk, x)\n        B = a.shape[0]\n        q = (a @ R.cdt(attn.w_q)).view(B, 1, attn.n, attn.h)\n        k = (a @ R.cdt(self.k_proj)).view(B, 1, attn.n, attn.h)\n        v = (a @ R.cdt(self.v_proj)).view(B, 1, attn.n, attn.h)\n        q, k = R.rms_norm_np(q), R.rms_norm_np(k)\n        q, k = R.rope_at(q, pos, attn.theta), R.rope_at(k, pos, attn.theta)\n        q = q * attn.qk_mult\n        k = k * (attn.h ** -0.5)\n        g = F.logsigmoid((a @ R.cdt(self.gt_proj)).float()) / GATE_NORMALIZER          # [B, 1, H]\n        keep = (seg_start != pos).float()[:, None, None, None]                        # a document starts: reset\n        S.mul_(keep * g[:, 0, :, None, None].exp()).add_(k[:, 0, :, :, None].float() * v[:, 0, :, None, :].float())\n        o = (q[:, 0, :, None, :].float() @ S)[:, :, 0].to(q.dtype)                     # [B, H, hd]\n        o = R.rms_norm_np(o[:, None], SUBLN_EPS)\n        o = F.silu(a @ R.cdt(self.g_proj)) * o.reshape(B, 1, attn.n * attn.h)\n        return o @ R.cdt(attn.w_o)\n\n\n\ndef gmu_blocks(L):\n    """The cross layers (L//2+1 .. L-1) that become GMUs: every other one counted back from L-2."""\n    return set(range(L - 2, L // 2, -2))\n\n\nclass SambaYA(nn.Module):\n    def __init__(self, cfg, backbone):\n        super().__init__()\n        self.backbone = backbone\n        self.L = cfg.num_layers\n        self.half = self.L // 2\n        self.gmu = gmu_blocks(self.L)\n        self.gret = nn.ModuleList([GatedRetention(cfg) for _ in range(self.half)])\n\n    def hidden(self, tokens, seq):\n        bb = self.backbone\n        x = R.embed(bb, tokens)\n        for i in range(self.half):\n            blk = bb.blocks[i]\n            x = x + self.gret[i].delta(blk, x, seq)\n            x, _ = R.mlp_half(blk, x)\n        blk = bb.blocks[self.half]\n        attn = blk.attn\n        a = R.attn_in(blk, x)\n        q, kg, vg = R.qkv(attn, a)\n        q, kg = R.qk_finish(attn, q, kg, rope=False)\n        y = R.attend(attn, q, kg, vg, seq, window=None)\n        B, S = x.shape[:2]\n        mem = y.reshape(B, S, attn.n * attn.h)                      # M = A V of the last full-attention layer\n        x = x + R.attn_out(attn, y, vg, a)\n        x, _ = R.mlp_half(blk, x)\n        for i in range(self.half + 1, self.L):\n            blk = bb.blocks[i]\n            attn = blk.attn\n            a = R.attn_in(blk, x)\n            if i in self.gmu:\n                x = x + (mem * F.silu(a @ R.cdt(attn.w_q))) @ R.cdt(attn.w_o)\n            else:\n                q = R.rms_norm_np((a @ R.cdt(attn.w_q)).view(B, S, attn.n, attn.h)) * attn.qk_mult\n                x = x + R.attn_out(attn, R.attend(attn, q, kg, vg, seq, window=None), vg, a)\n            x, _ = R.mlp_half(blk, x)\n        return x\n\n    def loss(self, tokens, loss_weight, seq, ctx):\n        return R.lm_loss_sum(self.backbone, self.hidden(tokens, seq), tokens, loss_weight)\n\n    def decode_init(self, batch, max_len, device):\n        """Decoding state: one retention state per self-decoder layer and the single global\n        key / value cache (a GMU reads the memory of its own position only)."""\n        bb = self.backbone\n        H, hd = bb.blocks[0].attn.n, bb.blocks[0].attn.h\n        return {"S": [torch.zeros(batch, H, hd, hd, device=device) for _ in range(self.half)],\n                "kv": R.KVCache(bb.blocks[self.half].attn, batch, max_len, device)}\n\n    def decode_step(self, tok, pos, seg_start, state):\n        bb = self.backbone\n        x = R.embed(bb, tok[:, None])\n        for i in range(self.half):\n            blk = bb.blocks[i]\n            x = x + self.gret[i].step(blk, x, pos, seg_start, state["S"][i])\n            x, _ = R.mlp_half(blk, x)\n        return _cross_step(bb, self.half, self.L, x, pos, seg_start, state["kv"], gmu=self.gmu)[:, 0], state\n\n\ndef _q_only(attn, a):\n    B, S, _ = a.shape\n    return (a @ R.cdt(attn.w_q)).view(B, S, attn.n, attn.h)\n\ndef _cross_step(bb, half, L, x, pos, seg_start, kv, gmu=()):\n    """The cross-decoder at one position: block ``half`` makes this position\'s global key / value (NoPE) and\n    attends to the cache; the later blocks compute only their query.  Returns x (and nothing else is stored)."""\n    blk = bb.blocks[half]\n    attn = blk.attn\n    a = R.attn_in(blk, x)\n    q, kg, vg = R.qkv(attn, a)\n    q, kg = R.rms_norm_np(q) * attn.qk_mult, R.rms_norm_np(kg)\n    kv.write(pos, kg[:, 0], vg[:, 0])\n    y = R.attend_step(attn, q, kv, pos, seg_start, window=None)\n    mem = y.reshape(y.shape[0], 1, attn.n * attn.h)\n    x = x + R.attn_out(attn, y, vg, a)\n    x, _ = R.mlp_half(blk, x)\n    for i in range(half + 1, L):\n        blk = bb.blocks[i]\n        attn = blk.attn\n        a = R.attn_in(blk, x)\n        if i in gmu:\n            x = x + (mem * F.silu(a @ R.cdt(attn.w_q))) @ R.cdt(attn.w_o)\n        else:\n            q = R.rms_norm_np(_q_only(attn, a)) * attn.qk_mult\n            x = x + R.attn_out(attn, R.attend_step(attn, q, kv, pos, seg_start, window=None), vg, a)\n        x, _ = R.mlp_half(blk, x)\n    return x\n\n\ndef make_model(cfg, backbone):\n    return SambaYA(cfg, backbone)\n'

OPS = [
    {
        "op": "replace",
        "file": _FILE,
        "start_line": 45,
        "end_line": 79,
        "content": _CONTENT,
    },
]
