"""YOCO-SWA — Sun et al., "You Only Cache Once: Decoder-Decoder Architectures for Language Models", arXiv:2405.05254 (NeurIPS 2024).





























"""
_FILE = 'moe-lm/moe_plugin.py'

_CONTENT = '"""YOCO-SWA — Sun et al., "You Only Cache Once: Decoder-Decoder Architectures for Language Models", arXiv:2405.05254 (NeurIPS 2024).\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n"""\nimport torch.nn as nn\nimport torch.nn.functional as F\n\nfrom moe_lm import routing as R\n\n\ndef _q_only(attn, a):\n    B, S, _ = a.shape\n    return (a @ R.cdt(attn.w_q)).view(B, S, attn.n, attn.h)\n\n\nclass YOCOSWA(nn.Module):\n    def __init__(self, cfg, backbone):\n        super().__init__()\n        self.backbone = backbone\n        self.L = cfg.num_layers\n        self.half = self.L // 2\n        self.window = cfg.sliding_window\n\n    def self_decoder(self, x, seq):\n        bb = self.backbone\n        for i in range(self.half):\n            blk = bb.blocks[i]\n            attn = blk.attn\n            a = R.attn_in(blk, x)\n            q, k, v = R.qkv(attn, a)\n            q, k = R.qk_finish(attn, q, k, rope=True)\n            x = x + R.attn_out(attn, R.attend(attn, q, k, v, seq, window=self.window), v, a)\n            x, _ = R.mlp_half(blk, x)\n        return x\n\n    def cross_decoder(self, x, seq):\n        bb = self.backbone\n        blk = bb.blocks[self.half]\n        attn = blk.attn\n        a = R.attn_in(blk, x)\n        q, kg, vg = R.qkv(attn, a)\n        q, kg = R.qk_finish(attn, q, kg, rope=False)\n        x = x + R.attn_out(attn, R.attend(attn, q, kg, vg, seq, window=None), vg, a)\n        x, _ = R.mlp_half(blk, x)\n        for i in range(self.half + 1, self.L):\n            blk = bb.blocks[i]\n            attn = blk.attn\n            a = R.attn_in(blk, x)\n            q = R.rms_norm_np(_q_only(attn, a)) * attn.qk_mult\n            x = x + R.attn_out(attn, R.attend(attn, q, kg, vg, seq, window=None), vg, a)\n            x, _ = R.mlp_half(blk, x)\n        return x\n\n    def hidden(self, tokens, seq):\n        return self.cross_decoder(self.self_decoder(R.embed(self.backbone, tokens), seq), seq)\n\n    def loss(self, tokens, loss_weight, seq, ctx):\n        return R.lm_loss_sum(self.backbone, self.hidden(tokens, seq), tokens, loss_weight)\n\n    def decode_init(self, batch, max_len, device):\n        """Decoding state: each self-decoder block\'s window of keys / values and the single\n        global key / value cache."""\n        bb = self.backbone\n        return {"self": [R.KVCache(bb.blocks[i].attn, batch, max_len, device, slots=self.window)\n                         for i in range(self.half)],\n                "kv": R.KVCache(bb.blocks[self.half].attn, batch, max_len, device)}\n\n    def decode_step(self, tok, pos, seg_start, state):\n        bb = self.backbone\n        x = R.embed(bb, tok[:, None])\n        for i in range(self.half):\n            x = R.block_step(bb, i, x, pos, seg_start, state["self"][i], window=self.window, rope=True)\n        return _cross_step(bb, self.half, self.L, x, pos, seg_start, state["kv"])[:, 0], state\n\n\ndef _cross_step(bb, half, L, x, pos, seg_start, kv, gmu=()):\n    """The cross-decoder at one position: block ``half`` makes this position\'s global key / value (NoPE) and\n    attends to the cache; the later blocks compute only their query.  Returns x (and nothing else is stored)."""\n    blk = bb.blocks[half]\n    attn = blk.attn\n    a = R.attn_in(blk, x)\n    q, kg, vg = R.qkv(attn, a)\n    q, kg = R.rms_norm_np(q) * attn.qk_mult, R.rms_norm_np(kg)\n    kv.write(pos, kg[:, 0], vg[:, 0])\n    y = R.attend_step(attn, q, kv, pos, seg_start, window=None)\n    mem = y.reshape(y.shape[0], 1, attn.n * attn.h)\n    x = x + R.attn_out(attn, y, vg, a)\n    x, _ = R.mlp_half(blk, x)\n    for i in range(half + 1, L):\n        blk = bb.blocks[i]\n        attn = blk.attn\n        a = R.attn_in(blk, x)\n        if i in gmu:\n            x = x + (mem * F.silu(a @ R.cdt(attn.w_q))) @ R.cdt(attn.w_o)\n        else:\n            q = R.rms_norm_np(_q_only(attn, a)) * attn.qk_mult\n            x = x + R.attn_out(attn, R.attend_step(attn, q, kv, pos, seg_start, window=None), vg, a)\n        x, _ = R.mlp_half(blk, x)\n    return x\n\n\ndef make_model(cfg, backbone):\n    return YOCOSWA(cfg, backbone)\n'

OPS = [
    {
        "op": "replace",
        "file": _FILE,
        "start_line": 45,
        "end_line": 79,
        "content": _CONTENT,
    },
]
