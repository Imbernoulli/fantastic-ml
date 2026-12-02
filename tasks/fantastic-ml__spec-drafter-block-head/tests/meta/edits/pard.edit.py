"""PARD (arXiv:2504.18583): a target-independent parallel draft model -- Qwen3-0.6B
adapted with mask tokens and conditional drop-token (COD) training -- that
drafts the whole block in one forward.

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

import json as _json
import os as _os


# Qwen/Qwen3-0.6B config.json (the draft model PARD adapts; amd/PARD-Qwen3-0.6B
# config.json is the same architecture plus pard_token 151670). Used to build the
# skeleton when no weights are loaded (the meta-device parameter count) and checked
# against the staged config.json otherwise.
_PARD_REPO = "Qwen/Qwen3-0.6B"
_QWEN3_06B = dict(vocab_size=151936, hidden_size=1024, intermediate_size=3072, num_hidden_layers=28,
                  num_attention_heads=16, num_key_value_heads=8, head_dim=128, hidden_act="silu",
                  max_position_embeddings=40960, rms_norm_eps=1e-06, rope_theta=1000000, rope_scaling=None,
                  attention_bias=False, attention_dropout=0.0, tie_word_embeddings=True, use_sliding_window=False,
                  sliding_window=None, max_window_layers=28, bos_token_id=151643, eos_token_id=151645,
                  initializer_range=0.02)


class _Rope(nn.Module):
    """Qwen3RotaryEmbedding (default rope) with inv_freq computed in fp32 on the
    fly instead of held as a buffer: the harness casts every buffer to bf16, which
    would round the pretrained model's rotary frequencies.  Same values as the
    HF module in its native fp32."""

    def __init__(self, head_dim, theta):
        super().__init__()
        self.head_dim, self.theta = int(head_dim), float(theta)

    @torch.no_grad()
    def forward(self, x, position_ids):
        inv = 1.0 / (self.theta ** (torch.arange(0, self.head_dim, 2, dtype=torch.int64).to(
            device=x.device, dtype=torch.float) / self.head_dim))
        inv = inv[None, :, None].expand(position_ids.shape[0], -1, 1)
        freqs = (inv @ position_ids[:, None, :].float()).transpose(1, 2)
        emb = torch.cat((freqs, freqs), dim=-1)
        return emb.cos().to(dtype=x.dtype), emb.sin().to(dtype=x.dtype)


def _rotate_half(x):
    x1, x2 = x[..., : x.shape[-1] // 2], x[..., x.shape[-1] // 2:]
    return torch.cat((-x2, x1), dim=-1)


def _rope_on_device(rope, x, position_ids):
    """`_Rope.forward` for a captured call: the same values, with the frequency table
    built on the device (the module's own forward builds it on the host and copies it
    over, a host-to-device copy that a CUDA graph cannot record)."""
    inv = 1.0 / (rope.theta ** (torch.arange(0, rope.head_dim, 2, dtype=torch.int64, device=x.device).to(
        dtype=torch.float) / rope.head_dim))
    inv = inv[None, :, None].expand(position_ids.shape[0], -1, 1)
    freqs = (inv @ position_ids[:, None, :].float()).transpose(1, 2)
    emb = torch.cat((freqs, freqs), dim=-1)
    return emb.cos().to(dtype=x.dtype), emb.sin().to(dtype=x.dtype)


class _Pard(nn.Module):
    def __init__(self, lm):
        super().__init__()
        self.lm = lm


def _cod_index_mask(n, P, r, r_min, gen, device):
    """warp_data_collator COD (pard_train.py:87-100): copy 0 keeps every position,
    copy i keeps int(n * max(r^i, r_min)) positions drawn among (previous copy's
    kept positions + 1) mod n, so every kept mask token has its whole prefix."""
    index_mask = torch.zeros(P, n, dtype=torch.bool, device=device)
    index_mask[0, :] = 1
    prev = torch.arange(n, device=device)
    for i in range(1, P):
        num = int(n * max(r ** i, r_min))
        if num == 0:
            break
        sel = prev[torch.randperm(len(prev), generator=gen, device=gen.device).to(device)[:num]]
        index_mask[i, sel] = 1
        prev = (sel + 1) % n
    return index_mask.reshape(-1)


def _pard_allowed(rows, cols, n, P):
    """The PARD attention pattern (pard_train.py:71-77) at absolute positions of
    the P-copy layout: a query in copy j at position t sees the real tokens
    0 .. t - j, the mask tokens (j - k, t - k) for k = 1 .. j-1, and itself."""
    r, c = rows[:, None], cols[None, :]
    allowed = c == r
    for i in range(P):
        allowed = allowed | (c == r - n * i - i)
        allowed = allowed | ((c < r - i * n - (i - 1)) & (r < (i + 1) * n))
    return allowed


class CustomBlockHead:
    """PARD (An, Bai, Liu, Li, Barsoum, "PARD: Accelerating LLM Inference with
    Low-Cost PARallel Draft Model Adaptation", arXiv:2504.18583, ICLR 2026).
    A target-independent draft model: a small autoregressive LM of the target's
    tokenizer family (Qwen3-0.6B) adapted to predict the next k tokens at once by
    appending k-1 shared mask tokens, trained with mask-token targets and the
    COnditional Drop-token (COD) sparsification.  It does not read the target's
    features; it keeps its own KV cache of the committed tokens.

    Ported from AMD-AIG-AIMA/PARD @6f279bf3:
      * model -- AutoModelForCausalLM of the draft LM (pard_train.py:25-29):
        Qwen/Qwen3-0.6B loaded from cfg["pretrained"], every weight trained
        (embedding tied to its own output head; the target's embedding and
        head are not used).
      * mask token -- pard_token 151670, the value in amd/PARD-Qwen3-0.6B
        config.json and config/train/example_pard2_qwen3.yaml (an unused row of
        the Qwen3 vocabulary, beyond the last added token 151668; the harness's
        mask_token_id 151669 is the neighbouring unused row); one id shared by
        all positions (paper Sec. 4.3, "shared mask token ID").
      * objective -- pard_train.py:55-108 (warp_data_collator) + HF causal-LM
        loss: the sequence is laid out in K = para_num = 8 copies -- copy 0 the
        tokens, copies 1..7 the mask token -- with positions 0..n-1 in every copy,
        the PARD attention mask, and labels of copy i = the tokens with the first
        i positions ignored, so the query of copy i at position t predicts token
        t + 1 from x_0..x_{t-i} and i mask tokens (paper Eq. 8).  COD keeps
        int(n max(0.7^i, 0.2)) positions of copy i (down_sample_ration 0.7,
        down_sample_ration_min 0.2), each with its complete prefix; the labels
        are pre-shifted so the HF shift lands on the kept successors
        (pard_train.py:105).  Labels come from DataCollatorForLanguageModeling
        with pad = eos (pard_train.py:27, 62): every token is a target --
        prompt and answer, loss_mask is not used -- except the eos id
        <|im_end|> 151645, which the collator ignores.  Sequences are truncated
        to max_seq_length 512 (config/train/example_qwen.yaml, paper Table 4,
        Qwen column).  Mean cross-entropy over the kept, labelled positions.
      * drafting -- pard_infer.py:170-194 and 242-257 in --para mode: one draft
        forward over the newly committed tokens followed by L - 1 mask tokens on
        top of the draft KV cache of the committed prefix; the logits of the
        last committed token and the L - 1 masks are drafts 1..L (argmax = the
        submitted block, top-K the candidates); the mask entries are dropped
        from the cache again (remove_kv_num = draft_k - 1).
      * recipe (config/train/example_qwen.yaml + HF TrainingArguments
        defaults): lr 3e-5, AdamW betas (0.9, 0.999), weight decay 0,
        max_grad_norm 1.0, no warm-up, bf16, gradient checkpointing; the
        released Qwen yaml's lr is 3e-5 (paper Table 4 lists 8e-5 for Qwen and
        3e-5 for DeepSeek-R1-Qwen, the reverse of the two yamls).

    Deviations (all forced by the fixed harness):
      * lr schedule 'constant' -> the harness's cosine decay to 0 (warm-up
        ratio 0, as in the yaml).
      * 4 epochs at 64 sequences per step (8 per device x 8 devices) -> the
        harness's 1 epoch at 32 conversations per step; the training text is
        the harness's conversations (the target's own answers), not
        Magpie-Qwen2-Pro-1M + Evol-CodeAlpaca with regenerated answers.
      * bf16 autocast over fp32 weights -> bf16 weights with an fp32 AdamW
        master; the mean CE is per conversation (the harness calls loss() once
        per conversation and averages 32), not per 8-sequence device batch.
    """

    PARD_TOKEN = 151670        # amd/PARD-Qwen3-0.6B config.json pard_token
    EOS = 151645               # Qwen3 tokenizer eos (<|im_end|>) = the collator's pad id
    PARA_NUM = 8               # para_num (example_qwen.yaml; paper "k = 8")
    COD_R, COD_R_MIN = 0.7, 0.2  # down_sample_ration / _min (example_qwen.yaml; paper Sec. 4.1)
    MAX_SEQ_LEN = 512          # max_seq_length (example_qwen.yaml; paper Table 4)
    TRAIN_OVERRIDES = {"lr": 3e-5, "warmup_ratio": 0.0, "weight_decay": 0.0, "max_grad_norm": 1.0,
                       "beta1": 0.9, "beta2": 0.999}

    def build(self, cfg):
        from transformers import Qwen3Config, Qwen3ForCausalLM
        self.cfg = cfg
        conf = Qwen3Config(**_QWEN3_06B)
        conf._attn_implementation = "sdpa"
        lm = Qwen3ForCausalLM(conf)
        lm.model.rotary_emb = _Rope(conf.head_dim, conf.rope_theta)
        if str(cfg["device"]) != "meta":
            path = (cfg.get("pretrained") or {}).get(_PARD_REPO)
            if path is None:
                raise RuntimeError("PARD adapts %s: cfg['pretrained'] has no local copy of it" % _PARD_REPO)
            staged = _json.load(open(_os.path.join(path, "config.json")))
            for k, v in _QWEN3_06B.items():
                if k in staged and staged[k] != v:
                    raise RuntimeError("%s config.json: %s = %r, expected %r" % (_PARD_REPO, k, staged[k], v))
            from safetensors.torch import load_file
            files = [f for f in sorted(_os.listdir(path)) if f.endswith(".safetensors")]
            sd = {}
            for f in files:
                sd.update(load_file(_os.path.join(path, f)))
            missing, unexpected = lm.load_state_dict(sd, strict=False)
            if unexpected or set(missing) - {"lm_head.weight"}:
                raise RuntimeError("loading %s: missing %s, unexpected %s" % (_PARD_REPO, missing, unexpected))
            lm.tie_weights()
        lm.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        lm.config.use_cache = False
        return _Pard(lm).to(cfg["device"])

    # ----- training -----

    def loss(self, module, batch, aux):
        lm = module.lm
        ids = batch["input_ids"][:, :self.MAX_SEQ_LEN]
        bs, n = ids.shape
        dev = ids.device
        P = self.PARA_NUM
        labels = ids.clone()
        labels[labels == self.EOS] = -100                        # DataCollatorForLanguageModeling, pad = eos
        input_ids = torch.cat([ids, torch.cat([ids * 0 + self.PARD_TOKEN for _ in range(P - 1)], 1)], 1)
        position_ids = torch.cat([torch.arange(n, dtype=torch.long, device=dev) for _ in range(P)]).unsqueeze(0)
        lab = torch.cat([torch.cat([labels[:, :i] * 0 - 100, labels[:, i:]], 1) for i in range(P)], 1)
        idx = _cod_index_mask(n, P, self.COD_R, self.COD_R_MIN, aux["generator"], dev).nonzero(as_tuple=True)[0]
        input_ids = input_ids[:, idx].contiguous()
        position_ids = position_ids[:, idx].contiguous()
        lab = torch.roll(torch.roll(lab, shifts=-1, dims=1)[:, idx], shifts=1, dims=1).contiguous()
        dt = lm.model.embed_tokens.weight.dtype
        mask = torch.full((idx.numel(), idx.numel()), torch.finfo(dt).min, dtype=dt, device=dev)
        mask.masked_fill_(_pard_allowed(idx, idx, n, P), 0)
        out = lm(input_ids=input_ids, attention_mask=mask[None, None], position_ids=position_ids,
                 labels=lab, use_cache=False)
        return out.loss

    # ----- drafting -----

    @torch.no_grad()
    def propose(self, module, ctx):
        """One round: the committed tokens not yet in this sequence's draft cache
        (the whole prefix on its first round) followed by L - 1 mask tokens, in
        one forward over the cached keys/values; only the committed tokens'
        keys/values are kept.  Without a state the whole prefix is run -- the
        same values."""
        lm = module.lm
        L, K = self.cfg["block_len"], self.cfg["top_k"]
        ids, lens = ctx["input_ids"], ctx["lengths"]
        B = ids.shape[0]
        dev = ids.device
        states = ctx.get("state") or [{} for _ in range(B)]
        c0 = torch.tensor([int(st.get("n", 0)) for st in states], dtype=torch.long, device=dev)
        m_new = lens - c0                                     # committed tokens to add (>= 1)
        q_len = m_new + (L - 1)
        Q, C = int(q_len.max()), int(c0.max())
        jj = torch.arange(Q, device=dev)
        rows = torch.arange(B, device=dev)
        real = jj[None, :] < m_new[:, None]
        tok_pos = torch.minimum(c0[:, None] + jj[None, :], (lens - 1)[:, None])
        x_ids = torch.where(real, ids[rows[:, None], tok_pos], torch.full_like(tok_pos, self.PARD_TOKEN))
        pos = c0[:, None] + jj[None, :]
        h = lm.model.embed_tokens(x_ids)
        cos, sin = lm.model.rotary_emb(h, pos)
        cos, sin = cos.unsqueeze(1), sin.unsqueeze(1)
        dt = h.dtype
        kc_ok = torch.arange(C, device=dev)[None, None, :] < c0[:, None, None]
        kq_ok = (jj[None, None, :] <= jj[None, :, None]) & (jj[None, None, :] < q_len[:, None, None])
        allowed = torch.cat([kc_ok.expand(B, Q, C), kq_ok], 2)
        mask = torch.where(allowed, torch.zeros((), dtype=dt, device=dev),
                           torch.full((), torch.finfo(dt).min, dtype=dt, device=dev))[:, None]
        new_k, new_v = [], []
        for li, layer in enumerate(lm.model.layers):
            at = layer.self_attn
            hn = layer.input_layernorm(h)
            shp = (B, Q, -1, at.head_dim)
            q = at.q_norm(at.q_proj(hn).view(shp)).transpose(1, 2)
            k = at.k_norm(at.k_proj(hn).view(shp)).transpose(1, 2)
            v = at.v_proj(hn).view(shp).transpose(1, 2)
            q, k = q * cos + _rotate_half(q) * sin, k * cos + _rotate_half(k) * sin
            new_k.append(k)
            new_v.append(v)
            if C > 0:
                kc = torch.zeros((B, k.shape[1], C, k.shape[3]), dtype=k.dtype, device=dev)
                vc = torch.zeros_like(kc)
                for b in range(B):
                    c = int(c0[b])
                    if c > 0:
                        kc[b, :, :c] = states[b]["K"][li, :, :c]
                        vc[b, :, :c] = states[b]["V"][li, :, :c]
                k, v = torch.cat([kc, k], 2), torch.cat([vc, v], 2)
            rep = at.num_key_value_groups
            o = F.scaled_dot_product_attention(q.contiguous(), k.repeat_interleave(rep, 1).contiguous(),
                                               v.repeat_interleave(rep, 1).contiguous(), attn_mask=mask,
                                               dropout_p=0.0, scale=at.scaling)
            h = h + at.o_proj(o.transpose(1, 2).reshape(B, Q, -1))
            h = h + layer.mlp(layer.post_attention_layernorm(h))
        h = lm.model.norm(h)
        sel = (m_new - 1)[:, None] + torch.arange(L, device=dev)[None, :]      # last committed token + L-1 masks
        logits = lm.lm_head(h[rows[:, None], sel])
        lp = torch.log_softmax(logits.float(), -1)
        logp, cand = torch.topk(lp, K, -1)
        nk = torch.stack(new_k, 0)                                              # (layers, B, kvH, Q, hd)
        nv = torch.stack(new_v, 0)
        for b in range(B):
            st, mb = states[b], int(m_new[b])
            kb, vb = nk[:, b, :, :mb], nv[:, b, :, :mb]
            st["K"] = kb.contiguous() if "K" not in st else torch.cat([st["K"], kb], 2)
            st["V"] = vb.contiguous() if "V" not in st else torch.cat([st["V"], vb], 2)
            st["n"] = int(lens[b])
        return cand, logp, _submit_len(logp[:, :, 0].exp().cumprod(-1), float(self.cfg["cost_c"]))

    # ----- the static contract: the same drafting function over harness-owned fixed-shape state -----
    def static_state(self, module, cfg):
        """Per-row key/value cache of every draft-LM layer, one slot per position.  L - 1 slots of slack beyond
        max_positions: a round writes its L - 1 mask tokens' keys/values after the committed ones (visible to that
        round only, overwritten by the next)."""
        c = module.lm.config
        S = int(cfg["max_positions"]) + int(self.cfg["block_len"]) - 1
        shp = (c.num_hidden_layers, S, c.num_key_value_heads, c.head_dim)
        dt = module.lm.model.embed_tokens.weight.dtype
        return {"K": (shp, dt), "V": (shp, dt)}

    @torch.no_grad()
    def prefill_static(self, module, ctx, state):
        """The committed prompt tokens x_0 .. x_{P-1} (P = lengths) into the cache slots 0 .. P-1, zero beyond each row's
        length; no mask tokens.  Eager, once per batch."""
        lm = module.lm
        ids, lens = ctx["input_ids"], ctx["lengths"].long()
        B, T = ids.shape
        dev = ids.device
        Kst, Vst = state["K"], state["V"]
        jj = torch.arange(T, device=dev)
        h = lm.model.embed_tokens(ids)
        cos, sin = lm.model.rotary_emb(h, jj[None, :].expand(B, T))
        cos, sin = cos.unsqueeze(1), sin.unsqueeze(1)
        dt = h.dtype
        allowed = (jj[None, None, :] <= jj[None, :, None]) & (jj[None, None, :] < lens[:, None, None])
        mask = torch.where(allowed, torch.zeros((), dtype=dt, device=dev),
                           torch.full((), torch.finfo(dt).min, dtype=dt, device=dev))[:, None]
        ok = (jj[None, :] < lens[:, None])[:, :, None, None]
        zero = torch.zeros((), dtype=Kst.dtype, device=dev)
        for li, layer in enumerate(lm.model.layers):
            at = layer.self_attn
            hn = layer.input_layernorm(h)
            shp = (B, T, -1, at.head_dim)
            q = at.q_norm(at.q_proj(hn).view(shp)).transpose(1, 2)
            k = at.k_norm(at.k_proj(hn).view(shp)).transpose(1, 2)
            v = at.v_proj(hn).view(shp).transpose(1, 2)
            q, k = q * cos + _rotate_half(q) * sin, k * cos + _rotate_half(k) * sin
            Kst[:, li, :T] = torch.where(ok, k.transpose(1, 2), zero)
            Vst[:, li, :T] = torch.where(ok, v.transpose(1, 2), zero)
            rep = at.num_key_value_groups
            o = F.scaled_dot_product_attention(q.contiguous(), k.repeat_interleave(rep, 1).contiguous(),
                                               v.repeat_interleave(rep, 1).contiguous(), attn_mask=mask,
                                               dropout_p=0.0, scale=at.scaling)
            h = h + at.o_proj(o.transpose(1, 2).reshape(B, T, -1))
            h = h + layer.mlp(layer.post_attention_layernorm(h))

    @torch.no_grad()
    def propose_static(self, module, ctx, state):
        """One round at a fixed width, the computation of `propose`: Q = W + L - 1 query slots per row -- the n_new newly
        committed tokens, then L - 1 mask tokens right after them -- at positions pos + 1 + j, on top of the cached
        committed tokens 0 .. pos.  Every query's keys/values are scattered into the cache at its own position; the
        position mask (key slot <= query position) shows each query the committed prefix and the earlier queries of
        this round, so the mask tokens' entries are seen by this round only and are overwritten by the next round's
        committed tokens (the standard cache drops them).  Drafts 1..L = the logits of the last committed token and the
        L - 1 masks.  No host synchronisation, no shape that depends on the data."""
        lm = module.lm
        L, cost = self.cfg["block_len"], float(self.cfg["cost_c"])
        ids, n_new = ctx["new_ids"], ctx["n_new"].long()
        B, W = ids.shape
        dev = ids.device
        Kst, Vst = state["K"], state["V"]
        S = Kst.shape[2]
        Q = W + L - 1
        rows = torch.arange(B, device=dev)
        jj = torch.arange(Q, device=dev)
        pos = (ctx["pos"].long() + 1)[:, None] + jj[None, :]                 # positions of the query slots
        slot = pos.clamp(max=S - 1)                                           # only an idle row at full capacity is clamped
        x_ids = torch.where(jj[None, :] < n_new[:, None], ids[:, jj.clamp(max=W - 1)],
                            torch.full((), self.PARD_TOKEN, dtype=ids.dtype, device=dev))
        h = lm.model.embed_tokens(x_ids)
        cos, sin = _rope_on_device(lm.model.rotary_emb, h, pos)
        cos, sin = cos.unsqueeze(1), sin.unsqueeze(1)
        dt = h.dtype
        allowed = torch.arange(S, device=dev)[None, None, :] <= pos[:, :, None]       # (B, Q, S)
        mask = torch.where(allowed, torch.zeros((), dtype=dt, device=dev),
                           torch.full((), torch.finfo(dt).min, dtype=dt, device=dev))
        rep = lm.model.layers[0].self_attn.num_key_value_groups
        mask = mask[:, None, None].expand(B, 1, rep, Q, S).reshape(B, 1, rep * Q, S)   # grouped query rows
        for li, layer in enumerate(lm.model.layers):
            at = layer.self_attn
            hn = layer.input_layernorm(h)
            shp = (B, Q, -1, at.head_dim)
            q = at.q_norm(at.q_proj(hn).view(shp)).transpose(1, 2)
            k = at.k_norm(at.k_proj(hn).view(shp)).transpose(1, 2)
            v = at.v_proj(hn).view(shp).transpose(1, 2)
            q, k = q * cos + _rotate_half(q) * sin, k * cos + _rotate_half(k) * sin
            Kl, Vl = Kst[:, li], Vst[:, li]                                   # (B, S, KV, hd) views of the state
            Kl[rows[:, None], slot] = k.transpose(1, 2)
            Vl[rows[:, None], slot] = v.transpose(1, 2)
            H, hd = q.shape[1], q.shape[3]
            KV = H // rep
            # grouped-query attention without repeating the cache: the rep heads sharing key/value head g (head h reads
            # g = h // rep, as repeat_interleave does) become rep * Q query rows of that head
            o = F.scaled_dot_product_attention(q.reshape(B, KV, rep * Q, hd), Kl.transpose(1, 2), Vl.transpose(1, 2),
                                               attn_mask=mask, dropout_p=0.0, scale=at.scaling)
            h = h + at.o_proj(o.reshape(B, H, Q, hd).transpose(1, 2).reshape(B, Q, -1))
            h = h + layer.mlp(layer.post_attention_layernorm(h))
        sel = (n_new - 1).clamp(min=0)[:, None] + torch.arange(L, device=dev)[None, :]
        lp = torch.log_softmax(lm.lm_head(lm.model.norm(h[rows[:, None], sel])).float(), -1)
        top_v, top_i = lp.max(-1)
        if cost > 0:
            nsub = _submit_len(top_v.exp().cumprod(-1), cost)
        else:
            nsub = torch.full((B,), L, dtype=torch.long, device=dev)
        return top_i, nsub
'''

OPS = [
    {"op": "replace", "file": _FILE, "start_line": 166, "end_line": 191,
     "content": _CONTENT},
]
