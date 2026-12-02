"""Gumiho (arXiv:2503.10135, ICML 2025): a serial two-layer Transformer head for
drafts 1-2 and five parallel MLP heads for drafts 3-7.

The reference implementation, its provenance and any deviations are in the
docstring of `CustomBlockHead` below."""

_FILE = "speculative-sampling/taskrt_blockhead.py"

_CONTENT = '''def _submit_len(survival, cost_c):
    """The verification-length rule every reference drafter uses (DSpark's
    hardware-aware prefix scheduler, Algorithm 1, for one request under a
    per-position verification price): admit draft positions in order while the
    expected tokens per unit cost, (1 + sum_{i<=n} S_i) / (1 + c n), still rises.
    `survival` (B, L) is the drafter's own estimate that drafts 1..j are all
    accepted -- a calibrated confidence head where the method has one, else the
    product of its top-1 draft probabilities.  With c = 0 every position is
    submitted."""
    B, L = survival.shape
    n = torch.full((B,), L, dtype=torch.long, device=survival.device)
    if cost_c <= 0:
        return n
    thr = (1.0 + survival.float().cumsum(-1)) / (
        1.0 + cost_c * torch.arange(1, L + 1, device=survival.device).float())
    n = torch.ones(B, dtype=torch.long, device=survival.device)
    alive = torch.ones(B, dtype=torch.bool, device=survival.device)
    for j in range(1, L):
        alive = alive & (thr[:, j] > thr[:, j - 1])
        n = torch.where(alive, torch.full_like(n, j + 1), n)
    return n

import math as _math
from torch.utils.checkpoint import checkpoint as _ckpt


# ---------------------------------------------------------------------------
# Gumiho's draft model, gumiho/model/cnets.py (Model, LlamaDecoderLayer,
# LlamaAttention, LlamaMLP, LlamaRMSNorm, ParallelMLPs, ResBlock, noResBlock).
# Parameter names follow the official module so its state_dict maps 1:1 (the
# frozen embed_tokens is the target's, handed in by the harness, not held).
# ---------------------------------------------------------------------------

class _RMSNorm(nn.Module):
    """LlamaRMSNorm (cnets.py:381-395)."""

    def __init__(self, d, eps):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))
        self.variance_epsilon = eps

    def forward(self, x):
        dt = x.dtype
        x = x.to(torch.float32)
        x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.variance_epsilon)
        return self.weight * x.to(dt)


def _rotate_half(x):
    x1, x2 = x[..., : x.shape[-1] // 2], x[..., x.shape[-1] // 2:]
    return torch.cat((-x2, x1), dim=-1)


def _rope_cos_sin(pos, head_dim, base, dtype):
    """LlamaRotaryEmbedding (cnets.py:116-149): inv_freq and the cos/sin table in
    fp32, cast to the activation dtype.  Computed from the positions on the fly
    (no buffer, so the harness's bf16 cast cannot round inv_freq)."""
    inv = 1.0 / (base ** (torch.arange(0, head_dim, 2, device=pos.device).float() / head_dim))
    f = pos.float().unsqueeze(-1) * inv
    emb = torch.cat((f, f), dim=-1)
    return emb.cos().to(dtype)[:, None], emb.sin().to(dtype)[:, None]   # (B, 1, n, hd)


class _Attention(nn.Module):
    """LlamaAttention (cnets.py:197-344): head_dim = hidden // heads, GQA, no
    bias, explicit matmul attention with an fp32 additive mask and an fp32
    softmax."""

    def __init__(self, d, n_h, n_kv, base):
        super().__init__()
        self.n_h, self.n_kv = n_h, n_kv
        self.head_dim = d // n_h
        self.base = base
        self.q_proj = nn.Linear(d, n_h * self.head_dim, bias=False)
        self.k_proj = nn.Linear(d, n_kv * self.head_dim, bias=False)
        self.v_proj = nn.Linear(d, n_kv * self.head_dim, bias=False)
        self.o_proj = nn.Linear(n_h * self.head_dim, d, bias=False)

    def qkv(self, x, pos):
        B, n, _ = x.shape
        q = self.q_proj(x).view(B, n, self.n_h, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(B, n, self.n_kv, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(B, n, self.n_kv, self.head_dim).transpose(1, 2)
        cos, sin = _rope_cos_sin(pos, self.head_dim, self.base, v.dtype)
        return q * cos + _rotate_half(q) * sin, k * cos + _rotate_half(k) * sin, v

    def attend(self, q, k, v, mask):
        """mask: fp32 additive (B, 1, n_q, n_k)."""
        rep = self.n_h // self.n_kv
        B, _, n, _ = q.shape
        k = k[:, :, None].expand(B, self.n_kv, rep, k.shape[2], self.head_dim).reshape(B, self.n_h, -1, self.head_dim)
        v = v[:, :, None].expand(B, self.n_kv, rep, v.shape[2], self.head_dim).reshape(B, self.n_h, -1, self.head_dim)
        # the same per-row arithmetic, over query chunks so a long batched first
        # round never materialises the whole (B, H, n_q, n_k) score tensor at once
        step = max(1, int((1 << 29) // max(1, B * self.n_h * k.shape[2])))
        outs = []
        for i in range(0, n, step):
            w = torch.matmul(q[:, :, i:i + step], k.transpose(2, 3)) / _math.sqrt(self.head_dim)
            mk = mask if mask.shape[2] == 1 else mask[:, :, i:i + step]
            w = torch.softmax(w + mk, dim=-1, dtype=torch.float32).to(q.dtype)
            outs.append(torch.matmul(w, v))
        o = torch.cat(outs, 2).transpose(1, 2).reshape(B, n, self.n_h * self.head_dim)
        return self.o_proj(o)


class _MLP(nn.Module):
    """LlamaMLP (cnets.py:347-378), SiLU."""

    def __init__(self, d, inter):
        super().__init__()
        self.gate_proj = nn.Linear(d, inter, bias=False)
        self.up_proj = nn.Linear(d, inter, bias=False)
        self.down_proj = nn.Linear(inter, d, bias=False)

    def forward(self, x):
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class _Layer(nn.Module):
    """LlamaDecoderLayer (cnets.py:398-462): layer 0 has no input_layernorm."""

    def __init__(self, cfg, index):
        super().__init__()
        d = cfg.hidden_size
        self.index = index
        self.self_attn = _Attention(d, cfg.num_attention_heads, cfg.num_key_value_heads,
                                    float(getattr(cfg, "rope_theta", 10000.0)))
        self.mlp = _MLP(d, cfg.intermediate_size)
        if index != 0:
            self.input_layernorm = _RMSNorm(d, cfg.rms_norm_eps)
        self.post_attention_layernorm = _RMSNorm(d, cfg.rms_norm_eps)

    def pre(self, x):
        return self.input_layernorm(x) if self.index != 0 else x

    def post(self, x, attn_out):
        x = x + attn_out
        return x + self.mlp(self.post_attention_layernorm(x))


class _Res(nn.Module):
    """ResBlock (cnets.py:478-492): x + SiLU(W x + b), W zero-initialised."""

    def __init__(self, d):
        super().__init__()
        self.linear = nn.Linear(d, d)
        nn.init.zeros_(self.linear.weight)

    def forward(self, x):
        return x + F.silu(self.linear(x))


class _NoRes(nn.Module):
    """noResBlock (cnets.py:495-504): SiLU(W x + b), W zero-initialised."""

    def __init__(self, d_in, d_out):
        super().__init__()
        self.linear = nn.Linear(d_in, d_out)
        nn.init.zeros_(self.linear.weight)

    def forward(self, x):
        return F.silu(self.linear(x))


class _ParallelMLPs(nn.Module):
    """ParallelMLPs (cnets.py:520-538): mlp_num heads, each noResBlock(2d -> d)
    followed by five ResBlock(d)."""

    def __init__(self, d, n):
        super().__init__()
        self.mlp = nn.ModuleList([nn.Sequential(_NoRes(2 * d, d), *[_Res(d) for _ in range(5)])
                                  for _ in range(n)])


class _Gumiho(nn.Module):
    def __init__(self, cfg, n_layers, mlp_num):
        super().__init__()
        d = cfg.hidden_size
        self.layers = nn.ModuleList([_Layer(cfg, i) for i in range(n_layers)])
        self.mlp = _ParallelMLPs(d, mlp_num)
        self.fc = nn.Linear(2 * d, d, bias=True)          # Model(bias=True), cnets.py:585


def _neg(allowed):
    z = torch.zeros((), dtype=torch.float32, device=allowed.device)
    return torch.where(allowed, z, torch.full((), torch.finfo(torch.float32).min, device=allowed.device))


def _soft_ce(head, h, tp, mask):
    """-sum(mask * sum_v p_target log p_draft) (main_deepspeed.py:272-275, 302-305)."""
    lp = torch.log_softmax(head(h).float(), dim=2)
    return -torch.sum(torch.sum(mask * (tp * lp), 2))


class CustomBlockHead:
    """Gumiho (Li, Xu, Huang, Yin, Li, Ngai, Barsoum, "Gumiho: A Hybrid
    Architecture to Prioritize Early Tokens in Speculative Decoding", ICML 2025,
    arXiv:2503.10135).  A serial two-layer Transformer over [embed(token) ;
    hidden] (EAGLE-2 style, its own KV cache) drafts tokens 1-2; five parallel
    MLP heads read the two serial outputs and draft tokens 3-7 at once
    (L = 7 = 2 + 5, the paper's Sec. 4.1 configuration).

    Ported from AMD-AIG-AIMA/Gumiho:
      * model -- gumiho/model/cnets.py:116-149 (RoPE), 197-462 (attention, MLP,
        RMSNorm, decoder layer: layer 0 has no input_layernorm), 478-538
        (ResBlock / noResBlock / ParallelMLPs, zero-initialised weights),
        541-590 (Model: fc = Linear(2d, d, bias=True), frozen target embedding,
        no final norm, the target's frozen lm_head scores the hidden states),
        645-749 (forward: "train", "gumiho_generate" and "mlp_generate" modes);
        config = the target's config with num_hidden_layers = 2
        (gumiho/train/Gumiho-LLaMA3-Instruct-8B.json, vicuna_7B_config.json):
        for Qwen3-4B, hidden 2560, 32 query / 8 key-value heads of
        head_dim = hidden // heads = 80 (LlamaAttention computes it so and
        ignores config.head_dim), intermediate 9728, rope_theta 1e6, RMSNorm
        eps 1e-6, no q/k norm, no attention bias.
      * features -- the target's last hidden state, HF hidden_states[-1], which
        is after the final norm (gumiho/ge_data/ge_data_all_llama3.py:159-164):
        here target_last_hidden.  The concatenated multi-layer features are not
        read (Gumiho, like EAGLE-2, does not use them).
      * loss -- gumiho/train/main_deepspeed.py:255-316 (compute_loss) and
        389-437 (weights): for the Transformer, SmoothL1 feature regression to
        the target's next hidden state (v_w 1.0) + soft cross-entropy to the
        target's next-token distribution (p_w 0.1); MLP head i (i = 0..4) is
        aligned 2 + i positions further, weighted 0.8^(i+1)
        (mlp_loss_decay_coefficient), regression weight mlp_v_w 1.0 and soft-CE
        weight mlp_p_w, both divided by mlp_loss_weight 9 (argparse defaults,
        main_deepspeed.py:21,28,34); scripts/train.sh sets p_w 0.1, mlp_v_w
        1.0, mlp_p_w 100, which main_deepspeed.py:387-394 reads as a flag:
        mlp_p_w = 0 for the first 2 epochs, then 0.1.  The input hidden states
        carry uniform noise (rand - 0.5) * 0.2 * 512 / seq_len (AddUniformNoise,
        main_deepspeed.py:56-59, 146-155, 333-338); the regression/CE targets
        are the clean states.  MLP inputs in training are fc(cat(embed(next
        token), transformer output)) at t and t + 1 (cnets.py:723-732,
        serial_head_num 2).  Two defects of the released training path are
        repaired in the obvious way: Model.forward(mode="train") indexes
        self.mlp[i] on a ParallelMLPs (cnets.py:731-732, a TypeError) -- head
        i is used, i.e. ParallelMLPs.forward's i-th output; main_deepspeed.py
        defines no --serial_head_num although Model reads it (cnets.py:579)
        -- 2, the evaluation scripts' value, is used.
      * drafting -- the chain form of the official decoder (the greedy path the
        training-time evaluator walks, gumiho/train/main.py:318-355
        getkacc.generate): the cached prefix pass gives draft 1, one serial step
        on (its output, draft 1) gives draft 2 (cnets.py:774-833, KV cache of
        the committed prefix = stable_kv), then mlp_generate on [(output_1,
        draft 1), (output_2, draft 2)] gives drafts 3-7 (cnets.py:669-675,
        849-863).  Each position returns its top-K tokens on that greedy chain.
        depth 6 / mlp_num 5 / serial_head_num 2: scripts/eval_*.sh and
        gumiho/evaluation/gen_gumiho_answer_*.py:404-405.
      * recipe -- lr 2e-4 (paper Table 5, 7B-13B column; ds_config.json),
        AdamW betas (0.9, 0.95), weight decay 0, gradient clipping (norm) 0.5
        (gumiho/train/ds_config.json), 200 warm-up steps (ds_config.json) ->
        warmup_ratio 0.02 of this harness's ~9.3k steps; 4 sequences per GPU
        x 8 GPUs = 32 per step (ds_config.json, scripts/train.sh) = this
        harness's 32 conversations per step; max_len 2048 (scripts/train.sh) =
        the training data's cap.

    Scope, not a deviation: the official decoder verifies a token tree (EAGLE-2
    dynamic tree + Full Tree Attention, cnets.py:755-991); this task verifies
    one chain of L drafts, so the drafter submits its greedy chain.

    Deviations (all forced by the fixed harness):
      * 10 epochs (paper Table 5) -> the harness's 1 epoch; the epoch-based
        mlp_p_w schedule (0 for epochs 0-1 of 10) is applied over the same
        fraction of training: 0 for the first 20% of optimiser steps, 0.1
        after.
      * WarmupDecayLR (linear warm-up, linear decay towards 0 at 200k steps)
        -> the harness's warm-up + cosine to 0; fp16 DeepSpeed ZeRO-3 -> bf16
        weights with an fp32 AdamW master.
      * Loss normalisation per conversation (the harness calls loss() once per
        conversation and averages 32), not per 4-sequence micro-batch.
      * Paper Sec. 3 text says the MLPs are "two FC layers with a ReLU"; the
        released code (and Table 5's "[2h, h]*1 -> [h, h]*5") is followed:
        one 2d -> d SiLU layer and five residual SiLU layers.
    """

    N_LAYERS = 2              # Transformer layer number (paper Table 5; *config.json num_hidden_layers)
    MLP_NUM = 5               # MLP head number (paper Table 5; --mlp_num 5)
    SERIAL = 2                # serial_head_num (gen_gumiho_answer_*.py:405)
    V_W, P_W = 1.0, 0.1       # v_w (main_deepspeed.py:27), p_w (scripts/train.sh)
    MLP_V_W = 1.0             # scripts/train.sh
    MLP_P_W_AFTER = 0.1       # main_deepspeed.py:390-394 (flag 100)
    MLP_P_W_FRAC = 0.2        # 2 of 10 epochs at mlp_p_w = 0
    MLP_LOSS_WEIGHT = 9.0     # main_deepspeed.py:21
    MLP_DECAY = 0.8           # main_deepspeed.py:34
    NOISE_STD = 0.2           # main_deepspeed.py:59 (uniform)
    TRAIN_OVERRIDES = {"lr": 2e-4, "warmup_ratio": 0.02, "weight_decay": 0.0, "max_grad_norm": 0.5,
                       "beta1": 0.9, "beta2": 0.95}

    def build(self, cfg):
        self.cfg = cfg
        if int(cfg["block_len"]) != self.SERIAL + self.MLP_NUM:
            raise ValueError("Gumiho drafts serial_head_num + mlp_num = %d tokens, block_len is %d"
                             % (self.SERIAL + self.MLP_NUM, cfg["block_len"]))
        self._emb = [cfg["embed_tokens"]]
        self._head = [cfg["lm_head"]]
        return _Gumiho(cfg["target_config"], self.N_LAYERS, self.MLP_NUM).to(cfg["device"])

    # ----- training -----

    def _forward_train(self, m, hidden, ids_t):
        """Model.forward(mode="train") (cnets.py:660-746) for one sequence:
        hidden = the target's states h_0..h_{S-1}, ids_t = x_1..x_{S-1}, 0."""
        B, S, _ = hidden.shape
        dev = hidden.device
        with torch.no_grad():
            emb = self._emb[0](ids_t)
        emb = emb.to(hidden.dtype)
        x = m.fc(torch.cat((emb, hidden), dim=-1))
        pos = torch.arange(S, device=dev).unsqueeze(0).expand(B, -1)
        i = torch.arange(S, device=dev)
        mask = _neg(i[None, :] <= i[:, None])[None, None]
        for layer in m.layers:
            q, k, v = layer.self_attn.qkv(layer.pre(x), pos)
            x = layer.post(x, layer.self_attn.attend(q, k, v, mask))
        emb_s = torch.roll(emb, shifts=-1, dims=1)
        hm = m.fc(torch.cat((emb_s, x), dim=-1))
        mlp_in = torch.cat([torch.roll(hm, shifts=-j, dims=1) for j in range(self.SERIAL)], dim=-1)
        return [mlp(mlp_in) for mlp in m.mlp.mlp], x

    def _compute_loss(self, target, target_p, outs_mlp, out, loss_mask, mlp_p_w):
        """compute_loss + the weighted sum (main_deepspeed.py:255-316, 433-437)."""
        head = self._head[0]
        vloss_mlp = ploss_mlp = 0.0
        for idx, pred in enumerate(outs_mlp):
            s = 2 + idx
            h = pred[:, :-s]
            t, tp, lm = target[:, s:], target_p[:, s:], loss_mask[:, s:]
            v = F.smooth_l1_loss(h.float(), t.float(), reduction="none")
            v = torch.sum(torch.mean(lm * v, 2)) / (lm.sum() + 1e-5)
            p = _ckpt(_soft_ce, head, h, tp, lm, use_reentrant=False) / (lm.sum() + 1e-5)
            w = self.MLP_DECAY ** (idx + 1)
            vloss_mlp = vloss_mlp + v * w
            ploss_mlp = ploss_mlp + p * w
        ploss = _ckpt(_soft_ce, head, out, target_p, loss_mask, use_reentrant=False) / (loss_mask.sum() + 1e-5)
        vloss = F.smooth_l1_loss(out.float(), target.float(), reduction="none")
        vloss = torch.sum(torch.mean(loss_mask * vloss, 2)) / (loss_mask.sum() + 1e-5)
        loss = self.V_W * vloss + self.P_W * ploss + self.MLP_V_W * vloss_mlp / self.MLP_LOSS_WEIGHT
        if mlp_p_w != 0:
            loss = loss + mlp_p_w * ploss_mlp / self.MLP_LOSS_WEIGHT
        return loss

    def _mlp_p_w(self, aux):
        return 0.0 if aux["step"] < self.MLP_P_W_FRAC * aux["total_steps"] else self.MLP_P_W_AFTER

    def loss(self, module, batch, aux):
        ids = batch["input_ids"]
        hid = batch["target_last_hidden"]
        B, S = ids.shape
        dev = ids.device
        # CustomDataset.__getitem__ (main_deepspeed.py:166-198)
        lm = batch["loss_mask"].clone()
        lm[:, -1] = 0
        ids_t = torch.cat([ids[:, 1:], torch.zeros_like(ids[:, :1])], 1)
        target = torch.cat([hid[:, 1:], torch.zeros_like(hid[:, :1])], 1)
        # AddUniformNoise (main_deepspeed.py:146-155): tensor.shape[1] is the sequence length
        u = torch.rand(hid.shape, generator=aux["generator"], device=dev, dtype=torch.float32)
        hin = (hid.float() + (u - 0.5) * self.NOISE_STD * 512 / S).to(hid.dtype)
        outs_mlp, out = self._forward_train(module, hin, ids_t)
        with torch.no_grad():
            target_p = torch.softmax(self._head[0](target).float(), dim=2)
        return self._compute_loss(target, target_p, outs_mlp, out, lm[:, :, None].float(), self._mlp_p_w(aux))

    # ----- drafting -----

    @torch.no_grad()
    def propose(self, module, ctx):
        """One round, the draft KV cache of the committed prefix kept in the
        per-sequence state (the official stable_kv, cnets.py:774-780): position
        i of the prefix pairs the target's state h_i with token x_{i+1}; only
        positions not yet cached are run.  Without a state the whole prefix is
        run -- the same values."""
        m = module
        L, K = self.cfg["block_len"], self.cfg["top_k"]
        emb_f, head = self._emb[0], self._head[0]
        ids, lens = ctx["input_ids"], ctx["lengths"]
        B = ids.shape[0]
        dev = ids.device
        a = lens - 1                                           # prefix positions 0 .. a-1
        states = ctx.get("state") or [{} for _ in range(B)]
        c0 = torch.tensor([int(st.get("n", 0)) for st in states], dtype=torch.long, device=dev)
        nnew = a - c0
        N = int(nnew.max())
        C = int(c0.max())
        rows = torch.arange(B, device=dev)
        jj = torch.arange(N, device=dev)
        pos = torch.minimum(c0[:, None] + jj[None, :], (a - 1)[:, None])           # (B, N)
        hid = ctx["target_last_hidden"][rows[:, None], pos]
        e = emb_f(ids[rows[:, None], pos + 1]).to(hid.dtype)
        x = m.fc(torch.cat((e, hid), dim=-1))                                        # (B, N, d)
        # keys: cached prefix (valid j < c0_b) then the new positions (causal, j < nnew_b)
        kc_ok = torch.arange(C, device=dev)[None, None, :] < c0[:, None, None]
        kn_ok = (jj[None, None, :] <= jj[None, :, None]) & (jj[None, None, :] < nnew[:, None, None])
        mask = _neg(torch.cat([kc_ok.expand(B, N, C), kn_ok], 2))[:, None]
        new_kv = []
        for li, layer in enumerate(m.layers):
            q, k, v = layer.self_attn.qkv(layer.pre(x), pos)
            if C > 0:
                kcache = torch.zeros((B, k.shape[1], C, k.shape[3]), dtype=k.dtype, device=dev)
                vcache = torch.zeros_like(kcache)
                for b in range(B):
                    if int(c0[b]) > 0:
                        kcache[b, :, :int(c0[b])] = states[b]["K%d" % li][0]
                        vcache[b, :, :int(c0[b])] = states[b]["V%d" % li][0]
                kk, vv = torch.cat([kcache, k], 2), torch.cat([vcache, v], 2)
            else:
                kk, vv = k, v
            x = layer.post(x, layer.self_attn.attend(q, kk, vv, mask))
            new_kv.append((k, v))
        for b in range(B):
            st, n_b = states[b], int(nnew[b])
            for li, (k, v) in enumerate(new_kv):
                kb, vb = k[b:b + 1, :, :n_b], v[b:b + 1, :, :n_b]
                st["K%d" % li] = kb if "K%d" % li not in st else torch.cat([st["K%d" % li], kb], 2)
                st["V%d" % li] = vb if "V%d" % li not in st else torch.cat([st["V%d" % li], vb], 2)
            st["n"] = int(a[b])
        out1 = x[rows, nnew - 1].unsqueeze(1)                 # output at position a-1 -> draft 1
        lp1 = torch.log_softmax(head(out1).float()[:, 0], -1)
        v1, i1 = torch.topk(lp1, K, -1)
        # serial step on (output_1, draft 1) at position a, over the whole cached prefix
        A = int(a.max())
        x1 = m.fc(torch.cat((emb_f(i1[:, :1]).to(out1.dtype), out1), dim=-1))   # (B, 1, d)
        p1 = a.unsqueeze(1)
        key_ok = torch.cat([torch.arange(A, device=dev)[None, :] < a[:, None],
                            torch.ones((B, 1), dtype=torch.bool, device=dev)], 1)
        m1 = _neg(key_ok)[:, None, None, :]
        h = x1
        for li, layer in enumerate(m.layers):
            q, k, v = layer.self_attn.qkv(layer.pre(h), p1)
            kc = torch.zeros((B, k.shape[1], A, k.shape[3]), dtype=k.dtype, device=dev)
            vc = torch.zeros_like(kc)
            for b in range(B):
                kc[b, :, :int(a[b])] = states[b]["K%d" % li][0]
                vc[b, :, :int(a[b])] = states[b]["V%d" % li][0]
            h = layer.post(h, layer.self_attn.attend(q, torch.cat([kc, k], 2), torch.cat([vc, v], 2), m1))
        out2 = h
        lp2 = torch.log_softmax(head(out2).float()[:, 0], -1)
        v2, i2 = torch.topk(lp2, K, -1)
        # mlp_generate on [(output_1, draft 1), (output_2, draft 2)]; fc(cat(e(d1), output_1)) is x1
        x2 = m.fc(torch.cat((emb_f(i2[:, :1]).to(out2.dtype), out2), dim=-1))
        mlp_in = torch.cat([x1, x2], dim=-1)                                       # (B, 1, 2d)
        toks, lps = [i1, i2], [v1, v2]
        for mlp in m.mlp.mlp:
            lp = torch.log_softmax(head(mlp(mlp_in)).float()[:, 0], -1)
            v_, i_ = torch.topk(lp, K, -1)
            toks.append(i_)
            lps.append(v_)
        cand, logp = torch.stack(toks, 1), torch.stack(lps, 1)
        return cand, logp, _submit_len(logp[:, :, 0].exp().cumprod(-1), float(self.cfg["cost_c"]))

    # ----- the static contract: the same drafting function over harness-owned fixed-shape state -----
    @staticmethod
    def _static_attend(at, q, kc, vc, mask):
        """_Attention.attend's arithmetic (bf16 scores / sqrt(head_dim), fp32 additive mask, fp32 softmax, bf16 weights)
        over a static per-layer cache kc, vc (B, KV, S, hd), the query heads grouped by key-value head instead of the
        cache expanded to every query head.  q (B, H, n, hd); mask fp32 additive (B, 1, n or 1, S)."""
        B, H, n, hd = q.shape
        kv = at.n_kv
        rep, S = H // kv, kc.shape[2]
        w = torch.matmul(q.reshape(B, kv, rep * n, hd), kc.transpose(2, 3)) / _math.sqrt(hd)
        w = torch.softmax(w.view(B, kv, rep, n, S) + mask[:, :, None], dim=-1, dtype=torch.float32).to(q.dtype)
        o = torch.matmul(w.view(B, kv, rep * n, S), vc).view(B, H, n, hd)
        return at.o_proj(o.transpose(1, 2).reshape(B, n, H * hd))

    def static_state(self, module, cfg):
        """Per-row key/value cache of each of the two layers, layout (KV, S, hd), one slot per position."""
        at = module.layers[0].self_attn
        S = int(cfg["max_positions"])
        dt = module.fc.weight.dtype
        spec = {}
        for li in range(len(module.layers)):
            spec["K%d" % li] = ((at.n_kv, S, at.head_dim), dt)
            spec["V%d" % li] = ((at.n_kv, S, at.head_dim), dt)
        return spec

    @torch.no_grad()
    def prefill_static(self, module, ctx, state):
        """The standard first round (no cache, causal over the prompt) on positions 0 .. lengths - 2 (state h_i paired with
        token x_{i+1}): every layer's keys/values go to the cache, the positions beyond a row's length are zeroed."""
        m = module
        ids, lens = ctx["input_ids"], ctx["lengths"]
        B, T = ids.shape
        n = T - 1
        dev = ids.device
        hid = ctx["target_last_hidden"][:, :n]
        x = m.fc(torch.cat((self._emb[0](ids[:, 1:T]).to(hid.dtype), hid), dim=-1))
        i = torch.arange(n, device=dev)
        pos = i[None, :].expand(B, n)
        mask = _neg(i[None, :] <= i[:, None])[None, None]
        ok = (i[None, :] < (lens - 1)[:, None])[:, None, :, None]                # (B, 1, n, 1)
        for li, layer in enumerate(m.layers):
            q, k, v = layer.self_attn.qkv(layer.pre(x), pos)
            zero = torch.zeros((), dtype=k.dtype, device=dev)
            state["K%d" % li][:, :, :n] = torch.where(ok, k, zero)
            state["V%d" % li][:, :, :n] = torch.where(ok, v, zero)
            x = layer.post(x, layer.self_attn.attend(q, k, v, mask))

    @torch.no_grad()
    def propose_static(self, module, ctx, state):
        """One round at a fixed width: both layers ingest the new positions (scattered at each row's own position,
        causal by position over the cache), output_1 at position a - 1 gives draft 1, the serial step on (output_1,
        draft 1) at position a (its keys written at slot a, overwritten next round) gives draft 2, the five MLP heads
        give drafts 3-7.  No host synchronisation, no shape that depends on the data."""
        m = module
        L, cost = self.cfg["block_len"], float(self.cfg["cost_c"])
        emb_f, head = self._emb[0], self._head[0]
        ids, n_new = ctx["new_ids"], ctx["n_new"].long()
        B, W = ids.shape
        dev = ids.device
        rows = torch.arange(B, device=dev)
        p0 = ctx["pos"].long()
        pos = p0[:, None] + torch.arange(W, device=dev)[None, :]
        hid = ctx["new_last"]
        x = m.fc(torch.cat((emb_f(ids).to(hid.dtype), hid), dim=-1))             # (B, W, d)
        keys = torch.arange(state["K0"].shape[2], device=dev)
        mask = _neg(keys[None, None, :] <= pos[:, :, None])[:, None]             # (B, 1, W, S)
        for li, layer in enumerate(m.layers):
            at = layer.self_attn
            q, k, v = at.qkv(layer.pre(x), pos)
            Kc, Vc = state["K%d" % li], state["V%d" % li]
            Kc[rows[:, None], :, pos] = k.transpose(1, 2)
            Vc[rows[:, None], :, pos] = v.transpose(1, 2)
            x = layer.post(x, self._static_attend(at, q, Kc, Vc, mask))
        a = p0 + n_new                                                           # committed positions after this round
        out1 = x[rows, (n_new - 1).clamp(min=0)].unsqueeze(1)                    # output at position a - 1
        top1, d1 = torch.log_softmax(head(out1).float()[:, 0], -1).max(-1)
        x1 = m.fc(torch.cat((emb_f(d1[:, None]).to(out1.dtype), out1), dim=-1))   # (B, 1, d)
        pa = a[:, None]
        m1 = _neg(keys[None, :] <= pa)[:, None, None, :]
        h = x1
        for li, layer in enumerate(m.layers):
            at = layer.self_attn
            q, k, v = at.qkv(layer.pre(h), pa)
            Kc, Vc = state["K%d" % li], state["V%d" % li]
            Kc[rows[:, None], :, pa] = k.transpose(1, 2)
            Vc[rows[:, None], :, pa] = v.transpose(1, 2)
            h = layer.post(h, self._static_attend(at, q, Kc, Vc, m1))
        top2, d2 = torch.log_softmax(head(h).float()[:, 0], -1).max(-1)
        x2 = m.fc(torch.cat((emb_f(d2[:, None]).to(h.dtype), h), dim=-1))
        mlp_in = torch.cat([x1, x2], dim=-1)
        toks, tops = [d1, d2], [top1, top2]
        for mlp in m.mlp.mlp:
            t_, i_ = torch.log_softmax(head(mlp(mlp_in)).float()[:, 0], -1).max(-1)
            toks.append(i_)
            tops.append(t_)
        if cost > 0:
            nsub = _submit_len(torch.stack(tops, 1).exp().cumprod(-1), cost)
        else:
            nsub = torch.full((B,), L, dtype=torch.long, device=dev)
        return torch.stack(toks, 1), nsub
'''

OPS = [
    {"op": "replace", "file": _FILE, "start_line": 166, "end_line": 191,
     "content": _CONTENT},
]
