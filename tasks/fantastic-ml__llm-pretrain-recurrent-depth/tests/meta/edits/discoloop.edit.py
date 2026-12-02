"""Discoloop.
Fu et al., "DiscoLoop: Looping Discrete Embeddings and Continuous Hidden States for Multi-hop Reasoning", arXiv:2607.00341, 2026.











































"""
_FILE = 'moe-lm/moe_plugin.py'

_CONTENT = '"""Discoloop.\nFu et al., "DiscoLoop: Looping Discrete Embeddings and Continuous Hidden States for Multi-hop Reasoning", arXiv:2607.00341, 2026.\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n"""\nimport torch\nimport torch.nn as nn\nimport torch.nn.functional as F\n\nfrom moe_lm import routing as R\nfrom moe_lm.model import _mm_f32\n\n\ndef _gather_dot(E, idx, g):\n    """[t, k] = <g_t, E[idx_t,k]>: bf16 operands, fp32 accumulate and output (torch >= 2.8), without an\n    fp32 [t, k, D] copy; exact fp32 einsum otherwise (CPU tests, older torch)."""\n    if g.dtype == torch.bfloat16 and E.dtype == torch.bfloat16 and g.is_cuda:\n        try:\n            return torch.bmm(E[idx], g[:, :, None], out_dtype=torch.float32).squeeze(-1)\n        except (TypeError, RuntimeError):\n            pass\n    return torch.einsum("td,tkd->tk", g.float(), E[idx].float())\n\n\nclass _TopKDecodeEncode(torch.autograd.Function):\n    """phi[t] = sum_{v in topk(h_t W)} softmax_topk(h_t W / tau)_v * E[v], chunked; exact\n    gradients with respect to h, W and E (the selection is held fixed)."""\n\n    @staticmethod\n    def forward(ctx, h, W, E, k: int, tau: float, chunk: int):\n        T, D = h.shape\n        out = torch.empty(T, D, dtype=h.dtype, device=h.device)\n        P = torch.empty(T, k, dtype=torch.float32, device=h.device)\n        I = torch.empty(T, k, dtype=torch.long, device=h.device)\n        Ef = E.float()                                    # fp32 table: the weighted sum is the fp32 one\n        for a in range(0, T, chunk):\n            b = min(T, a + chunk)\n            logits = _mm_f32(h[a:b], W)\n            if tau != 1.0:\n                logits = logits / tau\n            vals, idx = torch.topk(logits, k, dim=-1, sorted=False)   # the support is a set; softmax is order-free\n            del logits\n            p = torch.softmax(vals, dim=-1)\n            out[a:b] = F.embedding_bag(idx, Ef, per_sample_weights=p, mode="sum").to(h.dtype)\n            P[a:b] = p\n            I[a:b] = idx\n        ctx.save_for_backward(h, W, E, P, I)\n        ctx.tau, ctx.chunk = tau, chunk\n        return out\n\n    @staticmethod\n    def backward(ctx, g):\n        h, W, E, P, I = ctx.saved_tensors\n        T, D = h.shape\n        need_h, need_W, need_E = ctx.needs_input_grad[:3]\n        dh = torch.empty_like(h) if need_h else None\n        dWt = torch.zeros(W.shape[1], W.shape[0], dtype=torch.float32, device=W.device) if need_W else None\n        dE = torch.zeros(E.shape, dtype=torch.float32, device=E.device) if need_E else None\n        Wt = W.t().contiguous()                           # [V, D]: gathered rows are contiguous (coalesced)\n        Wtf = Wt.float() if need_h else None\n        for a in range(0, T, ctx.chunk):\n            b = min(T, a + ctx.chunk)\n            p, idx, gg = P[a:b], I[a:b], g[a:b].float()\n            dp = _gather_dot(E, idx, g[a:b])                 # <g_t, E[v]> for the k selected v, fp32\n            dv = p * (dp - (p * dp).sum(-1, keepdim=True))\n            if ctx.tau != 1.0:\n                dv = dv / ctx.tau\n            flat = idx.reshape(-1)\n            if dh is not None:\n                dh[a:b] = F.embedding_bag(idx, Wtf, per_sample_weights=dv, mode="sum").to(h.dtype)\n            if dWt is not None:\n                dWt.index_add_(0, flat, (dv[..., None] * h[a:b, None, :].float()).reshape(-1, D))\n            if dE is not None:\n                dE.index_add_(0, flat, (p[..., None] * gg[:, None, :]).reshape(-1, D))\n        return (dh, dWt.t().to(W.dtype) if dWt is not None else None,\n                dE.to(E.dtype) if dE is not None else None, None, None, None)\n\n\ndef decode_encode(bb, n, k, tau=1.0, chunk=4096):\n    """Phi of Eq. 5 over the top-k support, for normed states n [B, S, D] (the readout\'s input)."""\n    B, S, D = n.shape\n    return _TopKDecodeEncode.apply(n.reshape(B * S, D), R.cdt(bb.output_proj), R.cdt(bb.token_embed),\n                                   int(k), float(tau), int(chunk)).view(B, S, D)\n\n\nclass DiscoLoop(nn.Module):\n    K = 4\n    TOPK = 128\n    TAU = 1.0\n\n    def __init__(self, cfg, backbone):\n        super().__init__()\n        self.backbone = backbone\n        D = cfg.hidden_dim\n        self.topk = min(self.TOPK, cfg.vocab_size)\n        self.w_alpha = R.tag(nn.Parameter(torch.zeros(D)), "mechanism_vector")\n        self.b_alpha = R.tag(nn.Parameter(torch.zeros(1)), "mechanism_vector")\n\n    def _forward(self, tokens, seq):\n        bb = self.backbone\n        x = R.embed(bb, tokens)\n        for k in range(self.K):\n            h = R.stack(bb, x, seq)\n            if k == self.K - 1:\n                return h                                  # return the final iterate\n            n = R.final(bb, h)                            # the normed state feeds the next input\n            phi = decode_encode(bb, n, self.topk, self.TAU)\n            alpha = torch.sigmoid((phi @ R.cdt(self.w_alpha))[..., None] + R.cdt(self.b_alpha))\n            x = n + alpha * R.rms_norm_np(phi)\n        return x\n\n    def hidden(self, tokens, seq):\n        return self._forward(tokens, seq)\n\n    def loss(self, tokens, loss_weight, seq, ctx):\n        return R.lm_loss_sum(self.backbone, self._forward(tokens, seq), tokens, loss_weight)\n\n\ndef make_model(cfg, backbone):\n    return DiscoLoop(cfg, backbone)\n'

OPS = [
    {
        "op": "replace",
        "file": _FILE,
        "start_line": 39,
        "end_line": 59,
        "content": _CONTENT,
    },
]
