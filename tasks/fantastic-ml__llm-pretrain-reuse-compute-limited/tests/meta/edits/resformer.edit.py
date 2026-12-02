"""ResFormer — Zhou et al., "Value Residual Learning", arXiv:2410.17897 (2024).
























"""
_FILE = 'moe-lm/moe_plugin.py'

_CONTENT = '"""ResFormer — Zhou et al., "Value Residual Learning", arXiv:2410.17897 (2024).\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n"""\nimport torch.nn as nn\n\nfrom moe_lm import routing as R\n\nLAMBDA_1, LAMBDA_2 = 0.5, 0.5        # modeling_llama_resformer.py:382\n\n\nclass ResFormer(nn.Module):\n    def __init__(self, cfg, backbone):\n        super().__init__()\n        self.backbone = backbone\n\n    def hidden(self, tokens, seq):\n        bb = self.backbone\n        x = R.embed(bb, tokens)\n        for i, blk in enumerate(bb.blocks):\n            attn = blk.attn\n            a = R.attn_in(blk, x)\n            q, k, v = R.qkv(attn, a)\n            if i == 0:\n                v1 = v\n            else:\n                v = LAMBDA_2 * v1 + LAMBDA_1 * v\n            q, k = R.qk_finish(attn, q, k)\n            x = x + R.attn_out(attn, R.attend(attn, q, k, v, seq), v, a)\n            x, _ = R.mlp_half(blk, x)\n        return x\n\n    def loss(self, tokens, loss_weight, seq, ctx):\n        return R.lm_loss_sum(self.backbone, self.hidden(tokens, seq), tokens, loss_weight)\n\n\ndef make_model(cfg, backbone):\n    return ResFormer(cfg, backbone)\n'

OPS = [
    {
        "op": "replace",
        "file": _FILE,
        "start_line": 45,
        "end_line": 79,
        "content": _CONTENT,
    },
]
