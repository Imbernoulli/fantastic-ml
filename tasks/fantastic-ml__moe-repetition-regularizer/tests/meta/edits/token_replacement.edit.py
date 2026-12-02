"""token_replacement.

Chen et al., "Demystifying Training-Time Augmentation for Data-Constrained LM Pretraining", arXiv:2606.16246.

Plan: 4 of the 8 passes over the pool.


"""
_FILE = 'moe-lm/moe_plugin.py'

_CONTENT = '"""token_replacement.\n\nChen et al., "Demystifying Training-Time Augmentation for Data-Constrained LM Pretraining", arXiv:2606.16246.\n\nPlan: 4 of the 8 passes over the pool.\n"""\nRATE = 0.15\nN_REGULAR = 128000\n\n\nclass Hooks(HK.Hooks):\n    pass\n\n\nclass Trainer(nn.Module):\n    def __init__(self, cfg, backbone):\n        super().__init__()\n        self.backbone = backbone\n        self.dec = HK.HookedDecoder(backbone, Hooks())\n\n    def loss(self, tokens, loss_weight, seq, ctx):\n        repl = torch.randint(0, N_REGULAR, tokens.shape, device=tokens.device)\n        x = torch.where(torch.rand(tokens.shape, device=tokens.device) < RATE, repl, tokens)\n        h = self.dec.states(x, seq, ctx)\n        return HK.lm_loss(self.backbone, h, HK.next_labels(tokens), loss_weight)\n\n    def hidden(self, tokens, seq):\n        return R.stack(self.backbone, R.embed(self.backbone, tokens), seq)\n\n\ndef make_model(cfg, backbone):\n    return Trainer(cfg, backbone)\n\n\nPER_PARAMETER = True\n\n\ndef build_optimizer(groups, ctx):\n    return O.MuonHRecipe(groups, ctx)\n\n\ndef _plan_full(ctx):\n    return [ctx.batch_size] * ctx.num_steps\n\n\nPLAN_SCALE = 0.5\n\n\ndef batch_sizes(ctx):\n    plan = _plan_full(ctx)\n    return plan[:max(1, round(PLAN_SCALE * len(plan)))]\n'

OPS = [
    {
        "op": "replace",
        "file": _FILE,
        "start_line": 46,
        "end_line": 84,
        "content": _CONTENT,
    },
]
