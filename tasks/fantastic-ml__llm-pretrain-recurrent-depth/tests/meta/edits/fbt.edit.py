"""Fbt.
Wang et al., "Full-bandwidth Transformer", arXiv:2608.08888, 2026.





































"""
_FILE = 'moe-lm/moe_plugin.py'

_CONTENT = '"""Fbt.\nWang et al., "Full-bandwidth Transformer", arXiv:2608.08888, 2026.\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n"""\nimport math\n\nimport torch\nimport torch.nn as nn\n\nfrom moe_lm import routing as R\n\n\ndef feedback_mask(starts, prefix_mixin):\n    """[B,S] True where the fused (feedback) input is used, as build_feedback_mask:\n    every document start stays plain; with prefix_mixin each document also keeps an\n    independently sampled non-empty plain prefix."""\n    B, T = starts.shape\n    positions = torch.arange(T, device=starts.device).view(1, T).expand(B, T)\n    if not prefix_mixin:\n        return ~starts\n    doc_ids = starts.long().cumsum(dim=1) - 1\n    start_pos = torch.where(starts, positions, -1).cummax(dim=1).values\n    cand = torch.where(starts, positions, T)\n    fut = torch.cat((cand[:, 1:], torch.full((B, 1), T, device=starts.device, dtype=positions.dtype)), dim=1)\n    end_pos = torch.flip(torch.flip(fut, dims=(1,)).cummin(dim=1).values, dims=(1,))\n    doc_len = end_pos - start_pos\n    dr = torch.rand((B, T), device=starts.device).gather(1, doc_ids)\n    plain_len = 1 + (dr * doc_len).floor().to(torch.long)\n    return (positions - start_pos) >= plain_len\n\n\nclass FBT(nn.Module):\n    SCHEDULE = ((1.0, 3),)        # (end fraction of the optimizer steps, passes K) stages, in order\n    PASSES = 3                    # K used by hidden()\n    JITTER = 0.02\n    PREFIX_MIXIN = True\n    EVAL = "recurrent"\n\n    def __init__(self, cfg, backbone):\n        super().__init__()\n        self.backbone = backbone\n        D = cfg.hidden_dim\n        a = math.sqrt(3.0) / math.sqrt(D)                      # uniform with std 1/sqrt(D)\n        self.w_h = R.tag(nn.Parameter(torch.empty(D, D).uniform_(-a, a)), "mechanism_matrix")\n        self.w_g = R.tag(nn.Parameter(torch.empty(D, D).uniform_(-a, a)), "mechanism_matrix")\n\n    def fuse(self, h_prev, e_raw):\n        g = torch.sigmoid(R.rms_norm_np(e_raw) @ R.cdt(self.w_g))\n        return R.rms_norm_np((h_prev @ R.cdt(self.w_h)) * g)\n\n    def _passes(self, tokens, seq, passes, train):\n        bb = self.backbone\n        xp = R.embed(bb, tokens)\n        e = R.embed_raw(bb, tokens)\n        h = R.stack(bb, xp, seq)\n        outs = [h]\n        starts = R.segment_start_mask(seq)\n        for _ in range(passes - 1):\n            prev = R.final(bb, h)[:, :-1]\n            if train and self.JITTER:\n                prev = prev + torch.empty_like(prev).uniform_(-self.JITTER, self.JITTER)\n            fused = torch.cat((xp[:, :1], self.fuse(prev, e[:, 1:])), dim=1)\n            mask = feedback_mask(starts, self.PREFIX_MIXIN and train)\n            h = R.stack(bb, torch.where(mask.unsqueeze(-1), fused, xp), seq)\n            outs.append(h)\n        return outs\n\n    def hidden(self, tokens, seq, passes=None):\n        return self._passes(tokens, seq, passes or self.PASSES, train=False)[-1]\n\n    def passes_at(self, ctx):\n        """K for this optimizer step (the same on every micro-batch and rank)."""\n        if ctx is None:\n            return self.PASSES\n        for end, k in self.SCHEDULE:\n            if ctx.step < math.ceil(end * ctx.num_steps):\n                return k\n        return self.SCHEDULE[-1][1]\n\n    def loss(self, tokens, loss_weight, seq, ctx):\n        bb = self.backbone\n        outs = self._passes(tokens, seq, self.passes_at(ctx), train=True)\n        l1 = R.lm_loss_sum(bb, outs[0], tokens, loss_weight)\n        if len(outs) == 1:\n            return l1\n        return l1 + torch.stack([R.lm_loss_sum(bb, h, tokens, loss_weight) for h in outs[1:]]).mean()\n\n    # ---- exact recurrence ----\n    def decode_init(self, batch, max_len, device):\n        bb = self.backbone\n        return {"kv": R.new_caches(bb, range(R.n_blocks(bb)), batch, max_len, device), "h": None}\n\n    def decode_step(self, tok, pos, seg_start, state):\n        bb = self.backbone\n        t = tok[:, None]\n        x = R.embed(bb, t)\n        if pos > 0:\n            plain = (seg_start == pos)[:, None, None]\n            x = torch.where(plain, x, self.fuse(state["h"], R.embed_raw(bb, t)))\n        for i in range(R.n_blocks(bb)):\n            x = R.block_step(bb, i, x, pos, seg_start, state["kv"][i])\n        state["h"] = R.final(bb, x)\n        return x[:, 0], state\n\n\ndef make_model(cfg, backbone):\n    return FBT(cfg, backbone)\n'

OPS = [
    {
        "op": "replace",
        "file": _FILE,
        "start_line": 39,
        "end_line": 59,
        "content": _CONTENT,
    },
]
