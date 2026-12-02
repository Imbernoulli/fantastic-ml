"""SWA — Beltagy et al., "Longformer", arXiv:2004.05150 (2020).

















"""
_FILE = 'moe-lm/moe_plugin.py'

_CONTENT = '"""SWA — Beltagy et al., "Longformer", arXiv:2004.05150 (2020).\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n"""\nimport torch.nn as nn\n\nfrom moe_lm import routing as R\n\n\nclass SWA(nn.Module):\n    def __init__(self, cfg, backbone):\n        super().__init__()\n        self.backbone = backbone\n        self.window = cfg.sliding_window\n\n    def hidden(self, tokens, seq):\n        bb = self.backbone\n        x = R.embed(bb, tokens)\n        for blk in bb.blocks:\n            attn = blk.attn\n            a = R.attn_in(blk, x)\n            q, k, v = R.qkv(attn, a)\n            q, k = R.qk_finish(attn, q, k, rope=True)\n            x = x + R.attn_out(attn, R.attend(attn, q, k, v, seq, window=self.window), v, a)\n            x, _ = R.mlp_half(blk, x)\n        return x\n\n    def loss(self, tokens, loss_weight, seq, ctx):\n        return R.lm_loss_sum(self.backbone, self.hidden(tokens, seq), tokens, loss_weight)\n\n    def decode_init(self, batch, max_len, device):\n        """Decoding state: every block keeps only its window of keys / values."""\n        bb = self.backbone\n        return [R.KVCache(blk.attn, batch, max_len, device, slots=self.window) for blk in bb.blocks]\n\n    def decode_step(self, tok, pos, seg_start, state):\n        bb = self.backbone\n        x = R.embed(bb, tok[:, None])\n        for i in range(R.n_blocks(bb)):\n            x = R.block_step(bb, i, x, pos, seg_start, state[i], window=self.window, rope=True)\n        return x[:, 0], state\n\n\ndef make_model(cfg, backbone):\n    return SWA(cfg, backbone)\n'

OPS = [
    {
        "op": "replace",
        "file": _FILE,
        "start_line": 45,
        "end_line": 79,
        "content": _CONTENT,
    },
]
