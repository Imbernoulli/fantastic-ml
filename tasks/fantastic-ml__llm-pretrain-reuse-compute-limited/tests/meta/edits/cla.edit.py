"""Cross-Layer Attention — Brandon et al., arXiv:2405.12981 (2024).






























"""
_FILE = 'moe-lm/moe_plugin.py'

_CONTENT = '"""Cross-Layer Attention — Brandon et al., arXiv:2405.12981 (2024).\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n"""\nimport torch.nn as nn\n\nfrom moe_lm import routing as R\n\n\ndef cla2_pairs(cfg):\n    """{consumer block: producer block}: strictly adjacent pairs (0,1), (2,3), ... (CLA2, Sec. 2.1)."""\n    return {i + 1: i for i in range(0, cfg.num_layers - 1, 2)}\n\n\ndef _q_only(attn, a):\n    B, S, _ = a.shape\n    return (a @ R.cdt(attn.w_q)).view(B, S, attn.n, attn.h)\n\n\nclass CLA(nn.Module):\n    def __init__(self, cfg, backbone):\n        super().__init__()\n        self.backbone = backbone\n        self.producer_of = cla2_pairs(cfg)\n        self.producers = set(self.producer_of.values())\n\n    def hidden(self, tokens, seq):\n        bb = self.backbone\n        x = R.embed(bb, tokens)\n        kept = {}\n        for i, blk in enumerate(bb.blocks):\n            attn = blk.attn\n            a = R.attn_in(blk, x)\n            if i in self.producer_of:\n                k, v = kept.pop(self.producer_of[i])\n                q = R.rms_norm_np(_q_only(attn, a))\n                pattn = bb.blocks[self.producer_of[i]].attn      # the producer\'s positional scheme\n                if not pattn.nope:\n                    q = R.apply_half_rope(q, pattn.theta)\n                q = q * attn.qk_mult\n            else:\n                q, k, v = R.qkv(attn, a)\n                q, k = R.qk_finish(attn, q, k)\n                if i in self.producers:\n                    kept[i] = (k, v)\n            x = x + R.attn_out(attn, R.attend(attn, q, k, v, seq), v, a)\n            x, _ = R.mlp_half(blk, x)\n        return x\n\n    def loss(self, tokens, loss_weight, seq, ctx):\n        return R.lm_loss_sum(self.backbone, self.hidden(tokens, seq), tokens, loss_weight)\n\n    def decode_init(self, batch, max_len, device):\n        """Decoding state: one key / value cache per producer (and per unpaired block), as\n        long as the longer window of the producer and its consumer; a consumer stores nothing."""\n        bb = self.backbone\n        out = {}\n        for i, blk in enumerate(bb.blocks):\n            if i in self.producer_of:\n                continue\n            wins = [blk.attn.window] + [bb.blocks[c].attn.window for c, p in self.producer_of.items() if p == i]\n            slots = None if any(w is None for w in wins) else max(wins)\n            out[i] = R.KVCache(blk.attn, batch, max_len, device, slots=slots)\n        return out\n\n    def decode_step(self, tok, pos, seg_start, state):\n        bb = self.backbone\n        x = R.embed(bb, tok[:, None])\n        vcur = {}\n        for i, blk in enumerate(bb.blocks):\n            attn = blk.attn\n            a = R.attn_in(blk, x)\n            if i in self.producer_of:\n                p = self.producer_of[i]\n                q = R.rms_norm_np(_q_only(attn, a))\n                pattn = bb.blocks[p].attn\n                if not pattn.nope:\n                    q = R.rope_at(q, pos, pattn.theta)\n                q = q * attn.qk_mult\n                cache, v = state[p], vcur[p]\n            else:\n                q, k, v = R.qkv(attn, a)\n                q, k = R.rms_norm_np(q), R.rms_norm_np(k)\n                if not attn.nope:\n                    q, k = R.rope_at(q, pos, attn.theta), R.rope_at(k, pos, attn.theta)\n                q = q * attn.qk_mult\n                cache = state[i]\n                cache.write(pos, k[:, 0], v[:, 0])\n                vcur[i] = v\n            x = x + R.attn_out(attn, R.attend_step(attn, q, cache, pos, seg_start), v, a)\n            x, _ = R.mlp_half(blk, x)\n        return x[:, 0], state\n\n\ndef make_model(cfg, backbone):\n    return CLA(cfg, backbone)\n'

OPS = [
    {
        "op": "replace",
        "file": _FILE,
        "start_line": 45,
        "end_line": 79,
        "content": _CONTENT,
    },
]
