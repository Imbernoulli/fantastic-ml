"""SVFormer — Zhou et al., "Value Residual Learning", arXiv:2410.17897 (2024).





















"""
_FILE = 'moe-lm/moe_plugin.py'

_CONTENT = '"""SVFormer — Zhou et al., "Value Residual Learning", arXiv:2410.17897 (2024).\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n"""\nimport torch.nn as nn\n\nfrom moe_lm import routing as R\n\n\nclass SVFormer(nn.Module):\n    def __init__(self, cfg, backbone):\n        super().__init__()\n        self.backbone = backbone\n\n    def hidden(self, tokens, seq):\n        bb = self.backbone\n        x = R.embed(bb, tokens)\n        for i, blk in enumerate(bb.blocks):\n            attn = blk.attn\n            a = R.attn_in(blk, x)\n            if i == 0:\n                q, k, v1 = R.qkv(attn, a)\n            else:\n                B, S, _ = a.shape\n                q = (a @ R.cdt(attn.w_q)).view(B, S, attn.n, attn.h)\n                k = (a @ R.cdt(attn.w_k)).view(B, S, attn.m, attn.h)\n            q, k = R.qk_finish(attn, q, k)\n            x = x + R.attn_out(attn, R.attend(attn, q, k, v1, seq), v1, a)\n            x, _ = R.mlp_half(blk, x)\n        return x\n\n    def loss(self, tokens, loss_weight, seq, ctx):\n        return R.lm_loss_sum(self.backbone, self.hidden(tokens, seq), tokens, loss_weight)\n\n    def decode_init(self, batch, max_len, device):\n        """Decoding state: each block\'s keys over its own window, and one cache of block 0\'s\n        values over the longest window any block reads."""\n        bb = self.backbone\n        wins = [blk.attn.window for blk in bb.blocks]\n        vslots = None if any(w is None for w in wins) else max(wins)\n        return {"k": [R.KVCache(blk.attn, batch, max_len, device, slots=blk.attn.window, parts="k")\n                      for blk in bb.blocks],\n                "v": R.KVCache(bb.blocks[0].attn, batch, max_len, device, slots=vslots, parts="v")}\n\n    def decode_step(self, tok, pos, seg_start, state):\n        bb = self.backbone\n        x = R.embed(bb, tok[:, None])\n        vc = state["v"]\n        for i, blk in enumerate(bb.blocks):\n            attn = blk.attn\n            a = R.attn_in(blk, x)\n            B = a.shape[0]\n            q = (a @ R.cdt(attn.w_q)).view(B, 1, attn.n, attn.h)\n            k = (a @ R.cdt(attn.w_k)).view(B, 1, attn.m, attn.h)\n            if i == 0:\n                v1 = (a @ R.cdt(attn.w_v)).view(B, 1, attn.m, attn.h)\n                vc.write(pos, None, v1[:, 0])\n            q, k = R.rms_norm_np(q), R.rms_norm_np(k)\n            if not attn.nope:\n                q, k = R.rope_at(q, pos, attn.theta), R.rope_at(k, pos, attn.theta)\n            q = q * attn.qk_mult\n            kc = state["k"][i]\n            kc.write(pos, k[:, 0], None)\n            kk, _, kpos = kc.slots(pos)\n            _, vsel = vc.at(kpos)                                # block 0\'s values at the key slots\' positions\n            y = R.attend_kv(attn, q, kk, vsel, kpos, pos, seg_start)\n            x = x + R.attn_out(attn, y, v1, a)\n            x, _ = R.mlp_half(blk, x)\n        return x[:, 0], state\n\n\ndef make_model(cfg, backbone):\n    return SVFormer(cfg, backbone)\n'

OPS = [
    {
        "op": "replace",
        "file": _FILE,
        "start_line": 45,
        "end_line": 79,
        "content": _CONTENT,
    },
]
