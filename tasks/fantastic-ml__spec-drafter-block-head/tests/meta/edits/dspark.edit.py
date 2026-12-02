"""DSpark (arXiv:2607.05147): DFlash + sequential Markov head + calibrated confidence schedule.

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

from transformers.models.qwen3.modeling_qwen3 import (
    Qwen3MLP, Qwen3RMSNorm, Qwen3RotaryEmbedding, rotate_half)
import copy as _copy


# ---------------------------------------------------------------------------
# The DFlash-family parallel drafter (DFlash / DSpark / DFlash 2 / Domino all
# share it): a few Qwen3 decoder layers whose block queries attend to the
# target's fused features through KV injection (context keys/values projected
# from fc(target_hidden), block keys/values from the block itself, non-causal
# inside the block).  deepseek-ai/DeepSpec deepspec/modeling/dspark/qwen3,
# z-lab/dflash dflash/model.py, sgl-project/SpecForge modeling/draft/dflash*.py.
# ---------------------------------------------------------------------------

def _rope(q, k, cos, sin):
    # q takes the last q_len positions of the (context + block) rotary table
    cos, sin = cos.unsqueeze(1), sin.unsqueeze(1)
    q_len = q.size(-2)
    q = q * cos[..., -q_len:, :] + rotate_half(q) * sin[..., -q_len:, :]
    k = k * cos + rotate_half(k) * sin
    return q, k


class _Attention(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.head_dim = getattr(config, "head_dim", config.hidden_size // config.num_attention_heads)
        self.n_h, self.n_kv = config.num_attention_heads, config.num_key_value_heads
        self.scaling = self.head_dim ** -0.5
        d, b = config.hidden_size, config.attention_bias
        self.q_proj = nn.Linear(d, self.n_h * self.head_dim, bias=b)
        self.k_proj = nn.Linear(d, self.n_kv * self.head_dim, bias=b)
        self.v_proj = nn.Linear(d, self.n_kv * self.head_dim, bias=b)
        self.o_proj = nn.Linear(self.n_h * self.head_dim, d, bias=b)
        self.q_norm = Qwen3RMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.k_norm = Qwen3RMSNorm(self.head_dim, eps=config.rms_norm_eps)

    def forward(self, x, ctx, cos, sin, mask):
        B, q_len = x.shape[:2]
        c_len = ctx.shape[1]
        q = self.q_norm(self.q_proj(x).view(B, q_len, self.n_h, self.head_dim)).transpose(1, 2)
        k = torch.cat([self.k_proj(ctx), self.k_proj(x)], 1).view(B, c_len + q_len, self.n_kv, self.head_dim)
        v = torch.cat([self.v_proj(ctx), self.v_proj(x)], 1).view(B, c_len + q_len, self.n_kv, self.head_dim)
        k = self.k_norm(k).transpose(1, 2)
        v = v.transpose(1, 2)
        q, k = _rope(q, k, cos, sin)
        rep = self.n_h // self.n_kv
        o = F.scaled_dot_product_attention(q, k.repeat_interleave(rep, 1), v.repeat_interleave(rep, 1),
                                           attn_mask=mask, scale=self.scaling)
        return self.o_proj(o.transpose(1, 2).reshape(B, q_len, -1))

    def ctx_kv(self, ctx, cos, sin):
        """The context keys (normed, rotated at their positions) and values: what a
        decoder caches once per committed position."""
        B, c_len = ctx.shape[:2]
        k = self.k_norm(self.k_proj(ctx).view(B, c_len, self.n_kv, self.head_dim)).transpose(1, 2)
        v = self.v_proj(ctx).view(B, c_len, self.n_kv, self.head_dim).transpose(1, 2)
        cos, sin = cos.unsqueeze(1), sin.unsqueeze(1)
        return k * cos + rotate_half(k) * sin, v

    def forward_kv(self, x, kc, vc, cos, sin, mask):
        """forward() with the context keys/values already computed (cos/sin: block positions)."""
        B, q_len = x.shape[:2]
        q = self.q_norm(self.q_proj(x).view(B, q_len, self.n_h, self.head_dim)).transpose(1, 2)
        kx = self.k_norm(self.k_proj(x).view(B, q_len, self.n_kv, self.head_dim)).transpose(1, 2)
        vx = self.v_proj(x).view(B, q_len, self.n_kv, self.head_dim).transpose(1, 2)
        c, s_ = cos.unsqueeze(1), sin.unsqueeze(1)
        q, kx = q * c + rotate_half(q) * s_, kx * c + rotate_half(kx) * s_
        k, v = torch.cat([kc, kx], 2), torch.cat([vc, vx], 2)
        rep = self.n_h // self.n_kv
        o = F.scaled_dot_product_attention(q, k.repeat_interleave(rep, 1), v.repeat_interleave(rep, 1),
                                           attn_mask=mask, scale=self.scaling)
        return self.o_proj(o.transpose(1, 2).reshape(B, q_len, -1))


class _GroupedConv(nn.Module):
    """DFlash 2 grouped dynamic depthwise convolution inside each block
    (SpecForge DFlashGroupedConv; z-lab GroupedDynamicCausalConv at inference):
    coefficient = base kernel (identity at init) + a per-group dynamic delta
    projected from the sublayer input (zero at init); tap t reads the position
    t slots earlier in the same block."""

    def __init__(self, d, block, taps, group):
        super().__init__()
        self.block, self.taps, self.group = int(block), int(taps), int(group)
        self.n_groups = d // self.group
        base = torch.zeros(2, self.taps, d)
        base[:, 0] = 1.0
        self.base_kernel = nn.Parameter(base)
        self.kernel_projection = nn.Linear(d, 2 * self.taps * self.n_groups, bias=False)
        nn.init.zeros_(self.kernel_projection.weight)

    def _convolve(self, x, delta, side):
        B, n, d = x.shape
        nb = n // self.block
        blocks = x.reshape(B, nb, self.block, self.n_groups, self.group)
        dyn = delta.reshape(B, nb, self.block, self.taps, self.n_groups)
        coef = self.base_kernel[side].reshape(1, 1, 1, self.taps, self.n_groups, self.group) + dyn.unsqueeze(-1)
        out = coef[:, :, :, 0] * blocks
        for t in range(1, self.taps):
            shifted = F.pad(blocks[:, :, :self.block - t], (0, 0, 0, 0, t, 0))
            out = out + coef[:, :, :, t] * shifted
        return out.reshape(B, n, d)

    def prepare(self, x):
        c = self.kernel_projection(x).reshape(*x.shape[:-1], 2, self.taps, self.n_groups)
        return self._convolve(x, c[..., 0, :, :], 0), c[..., 1, :, :]

    def finish(self, x, c):
        return self._convolve(x, c, 1)


class _Layer(nn.Module):
    def __init__(self, config, conv=None):
        super().__init__()
        self.self_attn = _Attention(config)
        self.mlp = Qwen3MLP(config)
        self.input_layernorm = Qwen3RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = Qwen3RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.attention_conv = self.mlp_conv = None
        if conv is not None:
            self.attention_conv = _GroupedConv(config.hidden_size, *conv)
            self.mlp_conv = _GroupedConv(config.hidden_size, *conv)

    def forward(self, x, ctx, cos, sin, mask, kv=None):
        h = self.input_layernorm(x)
        if self.attention_conv is not None:
            h, kc = self.attention_conv.prepare(h)
        if kv is None:
            h = self.self_attn(h, ctx, cos, sin, mask)
        else:                        # context keys/values from the draft cache
            h = self.self_attn.forward_kv(h, kv[0], kv[1], cos, sin, mask)
        if self.attention_conv is not None:
            h = self.attention_conv.finish(h, kc)
        x = x + h
        h = self.post_attention_layernorm(x)
        if self.mlp_conv is not None:
            h, kc = self.mlp_conv.prepare(h)
        h = self.mlp(h)
        if self.mlp_conv is not None:
            h = self.mlp_conv.finish(h, kc)
        return x + h


class _Drafter(nn.Module):
    """Backbone + the method-specific heads it can carry."""

    def __init__(self, config, n_feat_layers, markov_rank=0, confidence=False, conv=None,
                 selector=None, domino=None):
        super().__init__()
        d = config.hidden_size
        self.layers = nn.ModuleList([_Layer(config, conv) for _ in range(config.num_hidden_layers)])
        self.norm = Qwen3RMSNorm(d, eps=config.rms_norm_eps)
        self.rotary_emb = Qwen3RotaryEmbedding(config)
        self.fc = nn.Linear(n_feat_layers * d, d, bias=False)
        self.hidden_norm = Qwen3RMSNorm(d, eps=config.rms_norm_eps)
        self.markov_rank = int(markov_rank)
        if self.markov_rank > 0:     # DSpark VanillaMarkov: B(x_{k-1}, .) = W1[x_{k-1}] W2
            self.markov_w1 = nn.Embedding(config.vocab_size, self.markov_rank)
            self.markov_w2 = nn.Linear(self.markov_rank, config.vocab_size, bias=False)
        self.confidence = nn.Linear(d + self.markov_rank, 1) if confidence else None
        self.selector_top_k = 0
        if selector is not None:     # DFlash 2 CandidateSelector (rank, top_k)
            rank, self.selector_top_k = int(selector[0]), int(selector[1])
            self.predecessor_codebook = nn.Parameter(torch.empty(config.vocab_size, rank))
            self.successor_codebook = nn.Parameter(torch.empty(config.vocab_size, rank))
            self.hidden_projection = nn.Linear(d, rank, bias=False)
        self.domino = domino is not None
        if self.domino:              # Domino head: GRU over draft-token embeddings + low-rank correction
            gru_h, emb = int(domino[0]), int(domino[1])
            self.prefix_gru = nn.GRU(input_size=d, hidden_size=gru_h, num_layers=1, batch_first=True, bias=False)
            self.embed_proj = nn.Sequential(nn.Linear(d + gru_h, emb, bias=False), nn.SiLU(),
                                            nn.Linear(emb, config.vocab_size, bias=False))
        std = config.initializer_range
        for m in self.modules():     # Qwen3PreTrainedModel._init_weights
            if isinstance(m, nn.Linear):
                m.weight.data.normal_(0.0, std)
                if m.bias is not None:
                    m.bias.data.zero_()
            elif isinstance(m, nn.Embedding):
                m.weight.data.normal_(0.0, std)
        for m in self.modules():     # module-specific initialisation after post_init
            if isinstance(m, _GroupedConv):
                nn.init.zeros_(m.kernel_projection.weight)
        if selector is not None:
            nn.init.normal_(self.predecessor_codebook, std=std)
            nn.init.zeros_(self.successor_codebook)

    def backbone(self, noise, ctx_feat, pos, mask):
        ctx = self.hidden_norm(self.fc(ctx_feat))
        cos, sin = self.rotary_emb(noise, pos)
        x = noise
        for layer in self.layers:
            x = layer(x, ctx, cos, sin, mask)
        return self.norm(x)

    def ctx_kvs(self, ctx_feat, pos):
        """Per-layer context keys/values of the given positions (the draft cache)."""
        ctx = self.hidden_norm(self.fc(ctx_feat))
        cos, sin = self.rotary_emb(ctx, pos)
        return [layer.self_attn.ctx_kv(ctx, cos, sin) for layer in self.layers]

    def backbone_kv(self, noise, kvs, pos, mask):
        """backbone() over cached context keys/values; pos = the block positions."""
        cos, sin = self.rotary_emb(noise, pos)
        x = noise
        for layer, kv in zip(self.layers, kvs):
            x = layer(x, None, cos, sin, mask, kv=kv)
        return self.norm(x)

    def bias(self, prev):
        return self.markov_w2(self.markov_w1(prev))

    def score_candidates(self, candidate_ids, unary_logits, hidden, predecessor_ids):
        pred = self.predecessor_codebook[predecessor_ids]
        succ = self.successor_codebook[candidate_ids]
        ctx = pred * self.hidden_projection(hidden)
        return unary_logits + torch.einsum("...r,...kr->...k", ctx, succ)


def _neg_mask(allowed, dtype):
    z = torch.zeros((), dtype=dtype, device=allowed.device)
    return torch.where(allowed, z, torch.full((), torch.finfo(dtype).min, dtype=dtype, device=allowed.device))


def _sample_anchors(lmask, num_anchors, gen):
    """Anchors whose own token and next token are answer tokens, a random subset
    of at most num_anchors, sorted (DeepSpec sample_anchor_positions)."""
    bsz, S = lmask.shape
    dev = lmask.device
    nc = max(S - 1, 0)
    valid = (lmask[:, :nc] > 0) & (lmask[:, 1:nc + 1] > 0)
    cnt = valid.sum(1)
    idx = torch.arange(nc, device=dev).unsqueeze(0).expand(bsz, -1)
    masked = torch.where(valid, idx, torch.full_like(idx, S + 1))
    r = torch.rand((bsz, nc), device=dev, generator=gen)
    r = torch.where(valid, r, torch.full_like(r, 2.0))
    g = torch.gather(masked, 1, r.sort(1).indices)
    A = int(num_anchors)
    if nc < A:
        g = torch.cat([g, torch.full((bsz, A - nc), S + 1, device=dev, dtype=g.dtype)], 1)
    anchors = g[:, :A].sort(1).values
    keep = torch.arange(A, device=dev).unsqueeze(0) < cnt.clamp(max=A).unsqueeze(1)
    return torch.where(keep, anchors, torch.zeros_like(anchors)), keep


def _train_blocks(m, emb, batch, anchors, keep, block, mask_id):
    """One training forward over every sampled block: noise = [anchor, MASK...],
    block positions anchor .. anchor+block-1, context strictly before the
    anchor (create_dspark_attention_mask / create_dflash_sdpa_mask).  A dropped
    block attends to itself only (its loss weight is zero)."""
    ids = batch["input_ids"]
    bsz, S = ids.shape
    A = anchors.shape[1]
    dev = ids.device
    noise_ids = torch.full((bsz, A * block), mask_id, dtype=torch.long, device=dev)
    starts = (torch.arange(A, device=dev) * block).unsqueeze(0).expand(bsz, -1)
    bi = torch.arange(bsz, device=dev).unsqueeze(1).expand(bsz, A)
    noise_ids[bi, starts] = torch.where(keep, torch.gather(ids, 1, anchors), torch.full_like(anchors, mask_id))
    noise = emb(noise_ids)
    pos = torch.cat([torch.arange(S, device=dev).unsqueeze(0).expand(bsz, -1),
                     (anchors.unsqueeze(-1) + torch.arange(block, device=dev)).view(bsz, A * block)], 1)
    qb = torch.arange(A * block, device=dev) // block
    kv = torch.arange(S + A * block, device=dev)
    anc_q = anchors[:, qb]
    ctx_ok = (kv[None, None, :] < S) & (kv[None, None, :] < anc_q[:, :, None]) & keep[:, qb][:, :, None]
    blk_ok = (kv[None, None, :] >= S) & (((kv - S).clamp(min=0) // block)[None, None, :] == qb[None, :, None])
    out = m.backbone(noise, batch["target_hidden"], pos, _neg_mask(ctx_ok | blk_ok, noise.dtype)[:, None])
    return out.view(bsz, A, block, -1)


def _propose_blocks(m, emb, ctx, block, mask_id):
    """One decoding round per row: noise = [anchor, MASK...] at positions
    a .. a+block-1 over the target features at 0 .. a-1 (padding masked).
    With a per-sequence state the context keys/values of every layer are kept
    there (the draft KV cache of the official DFlash / DSpark decoders) and only
    the newly committed positions are projected; without one the whole context
    is projected -- the same values."""
    if ctx.get("state") is not None:
        return _propose_blocks_cached(m, emb, ctx, block, mask_id)
    ids, lens = ctx["input_ids"], ctx["lengths"]
    B = ids.shape[0]
    dev = ids.device
    C = ctx["target_hidden"].shape[1]
    a = lens - 1
    anchor = ids[torch.arange(B, device=dev), a]
    noise_ids = torch.full((B, block), mask_id, dtype=torch.long, device=dev)
    noise_ids[:, 0] = anchor
    noise = emb(noise_ids)
    pos = torch.cat([torch.arange(C, device=dev).unsqueeze(0).expand(B, -1),
                     a.unsqueeze(1) + torch.arange(block, device=dev)], 1)
    kv = torch.arange(C + block, device=dev)
    allowed = (kv[None, :] < a[:, None]) | (kv[None, :] >= C)
    mask = _neg_mask(allowed[:, None, :].expand(B, block, C + block), noise.dtype)[:, None]
    return m.backbone(noise, ctx["target_hidden"], pos, mask), anchor


def _propose_blocks_cached(m, emb, ctx, block, mask_id):
    ids, lens, states = ctx["input_ids"], ctx["lengths"], ctx["state"]
    B = ids.shape[0]
    dev = ids.device
    a = lens - 1
    c0 = torch.tensor([int(st.get("n", 0)) for st in states], dtype=torch.long, device=dev)
    nnew = a - c0
    N = int(nnew.max())
    rows = torch.arange(B, device=dev)
    pos_new = torch.minimum(c0[:, None] + torch.arange(N, device=dev)[None, :], (a - 1)[:, None])
    kv_new = m.ctx_kvs(ctx["target_hidden"][rows[:, None], pos_new], pos_new)
    A = int(a.max())
    kvs = []
    for li, (kn, vn) in enumerate(kv_new):
        Kc = torch.zeros((B, kn.shape[1], A, kn.shape[3]), dtype=kn.dtype, device=dev)
        Vc = torch.zeros_like(Kc)
        for b in range(B):
            n_b, st = int(nnew[b]), states[b]
            cache = st.setdefault("kv", [])
            if len(cache) <= li:
                cache.append((kn[b:b + 1, :, :n_b], vn[b:b + 1, :, :n_b]))
            else:
                cache[li] = (torch.cat([cache[li][0], kn[b:b + 1, :, :n_b]], 2),
                             torch.cat([cache[li][1], vn[b:b + 1, :, :n_b]], 2))
            n_c = cache[li][0].shape[2]
            Kc[b, :, :n_c] = cache[li][0][0]
            Vc[b, :, :n_c] = cache[li][1][0]
        kvs.append((Kc, Vc))
    for b in range(B):
        states[b]["n"] = int(a[b])
    anchor = ids[rows, a]
    noise_ids = torch.full((B, block), mask_id, dtype=torch.long, device=dev)
    noise_ids[:, 0] = anchor
    noise = emb(noise_ids)
    pos = a.unsqueeze(1) + torch.arange(block, device=dev)
    kv = torch.arange(A + block, device=dev)
    allowed = (kv[None, :] < a[:, None]) | (kv[None, :] >= A)
    mask = _neg_mask(allowed[:, None, :].expand(B, block, A + block), noise.dtype)[:, None]
    return m.backbone_kv(noise, kvs, pos, mask), anchor


def _gamma(block_drafts):
    # DFlash's position-decay constant: 4 at block 7/8 (DeepSpec), 7 at block 16 (DFlash Sec. 4.2)
    return 4.0 if block_drafts <= 8 else 7.0

class CustomBlockHead:
    """DSpark (Cheng et al., arXiv:2607.05147): a DFlash parallel drafter plus a
    sequential low-rank Markov head and a confidence head that schedules how
    many drafts to submit.

    Ported from deepseek-ai/DeepSpec @005e03b -- deepspec/modeling/dspark
    (Qwen3DSparkModel, VanillaMarkov, AcceptRatePredictor), loss.py
    (compute_dspark_loss) and config/dspark/dspark_qwen3_4b.py (5 layers,
    markov_rank 256, 512 anchors, loss 0.1 CE + 0.9 TV + 1.0 confidence BCE,
    position decay gamma 4 at block 7; lr 6e-4, warmup 4%, no weight decay,
    clip 1).  Sequential Temperature Scaling and the throughput-maximising
    prefix scheduler are the paper's Sec. 3.2.1-3.2.2 (not in DeepSpec): the
    scheduler admits draft positions while expected tokens / (1 + c * n) still
    rises, the single-request form of Algorithm 1 under this benchmark's
    verification price.
    """

    NUM_LAYERS = 5
    NUM_ANCHORS = 512
    MARKOV_RANK = 256
    CONFIDENCE = True
    CE_ALPHA, L1_ALPHA, CONF_ALPHA = 0.1, 0.9, 1.0
    TRAIN_OVERRIDES = {"lr": 6e-4, "warmup_ratio": 0.04, "weight_decay": 0.0, "max_grad_norm": 1.0}
    STS_GRID = [0.25 * (1.08 ** i) for i in range(60)]
    ECE_BINS = 20

    def build(self, cfg):
        self.cfg = cfg
        dc = _copy.deepcopy(cfg["target_config"])
        dc.num_hidden_layers = self.NUM_LAYERS
        self._emb = [cfg["embed_tokens"]]
        self._head = [cfg["lm_head"]]
        m = _Drafter(dc, len(cfg["feature_layers"]), markov_rank=self.MARKOV_RANK, confidence=self.CONFIDENCE)
        if self.CONFIDENCE:
            m.register_buffer("sts_temp", torch.ones(cfg["block_len"]))
        return m.to(cfg["device"])

    def _forward_train(self, m, batch, gen):
        L = self.cfg["block_len"]
        ids, lmask = batch["input_ids"], batch["loss_mask"]
        bsz, S = ids.shape
        dev = ids.device
        anchors, keep = _sample_anchors(lmask, self.NUM_ANCHORS, gen)
        A = anchors.shape[1]
        out = _train_blocks(m, self._emb[0], batch, anchors, keep, L, self.cfg["mask_token_id"])
        lab = anchors.unsqueeze(-1) + torch.arange(1, L + 1, device=dev).view(1, 1, -1)
        safe = torch.where(keep.unsqueeze(-1), lab.clamp(max=S - 1), torch.zeros_like(lab))
        target_ids = torch.gather(ids.unsqueeze(1).expand(-1, A, -1), 2, safe)
        lm_t = torch.gather(lmask.unsqueeze(1).expand(-1, A, -1), 2, safe)
        eval_mask = ((lab < S) & (lm_t > 0) & keep.unsqueeze(-1)).int().cumprod(-1).bool()
        prev = torch.cat([torch.gather(ids, 1, anchors).unsqueeze(-1), target_ids[:, :, :-1]], -1)
        logits = self._head[0](out)
        if m.markov_rank > 0:
            logits = logits + m.bias(prev)
        aligned = None
        if self.L1_ALPHA > 0 or m.confidence is not None:
            tl = torch.gather(batch["target_last_hidden"].unsqueeze(1).expand(-1, A, -1, -1), 2,
                              (safe - 1).clamp(min=0).unsqueeze(-1).expand(-1, -1, -1, out.shape[-1]))
            aligned = self._head[0](tl)
        conf = None
        if m.confidence is not None:
            feat = out
            if m.markov_rank > 0:
                feat = torch.cat([feat, m.markov_w1(prev).to(feat.dtype)], -1)
            conf = m.confidence(feat).squeeze(-1).float()
        return logits, target_ids, eval_mask, conf, aligned

    def loss(self, module, batch, aux):
        logits, target_ids, eval_mask, conf, aligned = self._forward_train(module, batch, aux["generator"])
        L = logits.shape[2]
        w = eval_mask.float() * torch.exp(-torch.arange(L, device=logits.device).float() / _gamma(L)).view(1, 1, -1)
        V = logits.shape[-1]
        ce = F.cross_entropy(logits.reshape(-1, V).float(), target_ids.reshape(-1), reduction="none")
        den = w.sum() + 1e-6
        total = self.CE_ALPHA * (ce * w.reshape(-1)).sum() / den
        if aligned is not None:
            dp = torch.softmax(logits.float(), -1)
            tp = torch.softmax(aligned.float(), -1)
            l1 = (dp - tp).abs().sum(-1)
            if self.L1_ALPHA > 0:
                total = total + self.L1_ALPHA * (l1 * w).sum() / den
            if conf is not None:
                acc = (1.0 - 0.5 * l1).clamp(0.0, 1.0).detach()
                bce = F.binary_cross_entropy_with_logits(conf, acc, reduction="none")
                total = total + self.CONF_ALPHA * (bce * w).sum() / den
        return total

    @torch.no_grad()
    def calibrate(self, module, batches):
        """Sequential Temperature Scaling (DSpark Sec. 3.2.1) on held-out
        conversations: left to right, per position, the temperature minimising
        the ECE of the cumulative survival product, earlier positions fixed.
        Survival = greedy acceptance (draft argmax == target argmax)."""
        if module.confidence is None:
            return
        preds, labels = [], []
        gen = torch.Generator(device=self.cfg["device"])
        gen.manual_seed(0)
        for batch in batches:
            logits, target_ids, eval_mask, conf, aligned = self._forward_train(module, batch, gen)
            ok = (logits.argmax(-1) == aligned.argmax(-1)).float()
            first = eval_mask[..., 0]
            preds.append(conf[first].float().cpu())
            labels.append((ok * eval_mask.float())[first].cpu())
        z = torch.cat(preds)
        y = torch.cat(labels).cumprod(-1)
        temps = torch.ones(z.shape[1])
        run = torch.ones(z.shape[0])
        for j in range(z.shape[1]):
            best, best_t = None, 1.0
            for t in self.STS_GRID:
                e = _ece(run * torch.sigmoid(z[:, j] / t), y[:, j], self.ECE_BINS)
                if best is None or e < best:
                    best, best_t = e, t
            temps[j] = best_t
            run = run * torch.sigmoid(z[:, j] / best_t)
        module.sts_temp.copy_(temps.to(module.sts_temp.device, module.sts_temp.dtype))

    @torch.no_grad()
    def propose(self, module, ctx):
        L, K = self.cfg["block_len"], self.cfg["top_k"]
        h, anchor = _propose_blocks(module, self._emb[0], ctx, L, self.cfg["mask_token_id"])
        B = h.shape[0]
        dev = h.device
        base = self._head[0](h)
        toks, lps, prevs = [], [], []
        prev = anchor
        for j in range(L):           # sample_block_tokens: greedy, Markov bias on the chosen prefix
            lg = base[:, j]
            if module.markov_rank > 0:
                lg = lg + module.bias(prev)
            lp = torch.log_softmax(lg.float(), -1)
            v, i = torch.topk(lp, K, -1)
            toks.append(i)
            lps.append(v)
            prevs.append(prev)
            prev = i[:, 0]
        cand, logp = torch.stack(toks, 1), torch.stack(lps, 1)
        c = float(self.cfg["cost_c"])
        if module.confidence is not None:
            feat = h
            if module.markov_rank > 0:
                feat = torch.cat([h, module.markov_w1(torch.stack(prevs, 1)).to(h.dtype)], -1)
            z = module.confidence(feat).squeeze(-1).float() / module.sts_temp.float().view(1, -1)
            surv = torch.sigmoid(z).cumprod(-1)          # calibrated prefix survival
        else:
            surv = logp[:, :, 0].exp().cumprod(-1)
        return cand, logp, _submit_len(surv, c)


    # ----- the static contract: the same drafting function over harness-owned fixed-shape state -----
    def static_state(self, module, cfg):
        """Per-layer draft KV cache of the context positions (the standard per-sequence cache, fixed capacity)."""
        return _static_kv_spec(module, cfg)

    @torch.no_grad()
    def prefill_static(self, module, ctx, state):
        """Feature positions 0 .. lengths - 2 of the truncated prompt into the cache; eager, once per batch."""
        _static_prefill(module, ctx, state)

    @torch.no_grad()
    def propose_static(self, module, ctx, state):
        """propose() at a fixed width over the static cache, no host synchronisation: the submitted (top-1) block and
        the same n_submit (the calibrated confidence where the head has one, else the top-1 probabilities)."""
        L, c = self.cfg["block_len"], float(self.cfg["cost_c"])
        h, anchor = _static_block(module, self._emb[0], ctx, state, L, self.cfg["mask_token_id"])
        B = h.shape[0]
        base = self._head[0](h)
        toks, tops, prevs = [], [], []
        prev = anchor
        for j in range(L):
            lg = base[:, j]
            if module.markov_rank > 0:
                lg = lg + module.bias(prev)
            v, i = torch.topk(torch.log_softmax(lg.float(), -1), 1, -1)
            toks.append(i[:, 0])
            tops.append(v[:, 0])
            prevs.append(prev)
            prev = i[:, 0]
        if c <= 0:
            nsub = torch.full((B,), L, dtype=torch.long, device=h.device)
        elif module.confidence is not None:
            feat = h
            if module.markov_rank > 0:
                feat = torch.cat([h, module.markov_w1(torch.stack(prevs, 1)).to(h.dtype)], -1)
            z = module.confidence(feat).squeeze(-1).float() / module.sts_temp.float().view(1, -1)
            nsub = _submit_len(torch.sigmoid(z).cumprod(-1), c)
        else:
            nsub = _submit_len(torch.stack(tops, 1).exp().cumprod(-1), c)
        return torch.stack(toks, 1), nsub

def _ece(p, y, bins):
    edges = torch.linspace(0, 1, bins + 1)
    e = torch.zeros(())
    for b in range(bins):
        sel = (p >= edges[b]) & ((p < edges[b + 1]) | (b == bins - 1))
        if sel.any():
            e = e + sel.float().mean() * (p[sel].mean() - y[sel].mean()).abs()
    return float(e)


# ----- the static contract: the same drafting function over harness-owned fixed-shape state -----
def _static_kv_spec(m, cfg):
    """Per-layer context key/value cache, one slot per position (S = max_positions covers the block's slack):
    K<l>, V<l> of shape (S, KV, hd) per row, in the drafter's own dtype."""
    at = m.layers[0].self_attn
    S, dt = int(cfg["max_positions"]), m.fc.weight.dtype
    spec = {}
    for li in range(len(m.layers)):
        spec["K%d" % li] = ((S, at.n_kv, at.head_dim), dt)
        spec["V%d" % li] = ((S, at.n_kv, at.head_dim), dt)
    return spec


def _static_prefill(m, ctx, state):
    """The context keys/values of the prompt's feature positions 0 .. lengths - 2 (zero beyond), batched over positions."""
    ids, lens = ctx["input_ids"], ctx["lengths"]
    B, T = ids.shape
    n = T - 1
    dev = ids.device
    p = torch.arange(n, device=dev)[None, :].expand(B, n)
    kvs = m.ctx_kvs(ctx["target_hidden"][:, :n], p)
    ok = (p < (torch.as_tensor(lens, device=dev).long() - 1)[:, None])[:, :, None, None]
    for li, (k, v) in enumerate(kvs):
        Kc, Vc = state["K%d" % li], state["V%d" % li]
        zero = torch.zeros((), dtype=Kc.dtype, device=dev)
        Kc[:, :n] = torch.where(ok, k.transpose(1, 2).to(Kc.dtype), zero)
        Vc[:, :n] = torch.where(ok, v.transpose(1, 2).to(Vc.dtype), zero)


def _static_attend(at, x, Kc, Vc, rows, bidx, cos, sin, mask):
    """_Attention.forward_kv over the static cache: the block's own keys/values are written at the block positions
    (slots at or beyond the committed length: masked for the context, overwritten next round) and grouped-query
    SDPA (the rep query heads of one KV head folded into the query axis) reads the cache under a position mask."""
    B, q_len = x.shape[:2]
    hd = at.head_dim
    q = at.q_norm(at.q_proj(x).view(B, q_len, at.n_h, hd)).transpose(1, 2)
    kx = at.k_norm(at.k_proj(x).view(B, q_len, at.n_kv, hd)).transpose(1, 2)
    vx = at.v_proj(x).view(B, q_len, at.n_kv, hd).transpose(1, 2)
    c, s_ = cos.unsqueeze(1), sin.unsqueeze(1)
    q, kx = q * c + rotate_half(q) * s_, kx * c + rotate_half(kx) * s_
    Kc[rows, bidx] = kx.transpose(1, 2).to(Kc.dtype)
    Vc[rows, bidx] = vx.transpose(1, 2).to(Vc.dtype)
    rep = at.n_h // at.n_kv
    o = F.scaled_dot_product_attention(q.reshape(B, at.n_kv, rep * q_len, hd), Kc.transpose(1, 2), Vc.transpose(1, 2),
                                       attn_mask=mask, scale=at.scaling)
    return at.o_proj(o.reshape(B, at.n_h, q_len, hd).transpose(1, 2).reshape(B, q_len, -1))


def _static_layers(m, x, state, rows, bpos, bidx, mask):
    """_Drafter.backbone_kv (each _Layer.forward with its optional grouped convolutions) over the static cache."""
    cos, sin = m.rotary_emb(x, bpos)
    for li, layer in enumerate(m.layers):
        h = layer.input_layernorm(x)
        if layer.attention_conv is not None:
            h, kc = layer.attention_conv.prepare(h)
        h = _static_attend(layer.self_attn, h, state["K%d" % li], state["V%d" % li], rows, bidx, cos, sin, mask)
        if layer.attention_conv is not None:
            h = layer.attention_conv.finish(h, kc)
        x = x + h
        h = layer.post_attention_layernorm(x)
        if layer.mlp_conv is not None:
            h, kc = layer.mlp_conv.prepare(h)
        h = layer.mlp(h)
        if layer.mlp_conv is not None:
            h = layer.mlp_conv.finish(h, kc)
        x = x + h
    return m.norm(x)


def _static_block(m, emb, ctx, state, block, mask_id):
    """_propose_blocks over the static state, fixed shapes: ingest the new feature positions pos .. pos+W-1 (the
    tail beyond n_new is padding: masked, overwritten later), then one block [anchor, MASK...] at positions
    a .. a+block-1 (a = pos + n_new, anchor = the last new token) over the context keys < a and the block itself."""
    ids, n_new = ctx["new_ids"], ctx["n_new"].long()
    B, W = ids.shape
    dev = ids.device
    S = state["K0"].shape[1]
    rows = torch.arange(B, device=dev)[:, None]
    p0 = ctx["pos"].long()
    pnew = p0[:, None] + torch.arange(W, device=dev)[None, :]
    kvs = m.ctx_kvs(ctx["new_hidden"], pnew)
    pidx = pnew.clamp(max=S - 1)
    for li, (k, v) in enumerate(kvs):
        Kc, Vc = state["K%d" % li], state["V%d" % li]
        Kc[rows, pidx] = k.transpose(1, 2).to(Kc.dtype)
        Vc[rows, pidx] = v.transpose(1, 2).to(Vc.dtype)
    a = p0 + n_new
    anchor = ids[rows[:, 0], (n_new - 1).clamp(min=0)]
    noise_ids = torch.cat([anchor[:, None], torch.full((B, block - 1), mask_id, dtype=torch.long, device=dev)], 1)
    noise = emb(noise_ids)
    bpos = a[:, None] + torch.arange(block, device=dev)[None, :]
    keys = torch.arange(S, device=dev)[None, :]
    mask = _neg_mask(keys < (a + block)[:, None], noise.dtype)[:, None, None, :]
    return _static_layers(m, noise, state, rows, bpos, bpos.clamp(max=S - 1), mask), anchor
'''

OPS = [
    {"op": "replace", "file": _FILE, "start_line": 166, "end_line": 191,
     "content": _CONTENT},
]
