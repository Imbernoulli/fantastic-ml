#!/usr/bin/env python3
"""CPU checks (fp32, tiny decoder) of the loop-family ports discoloop / lrt / t2mlr and the parked sps.

For every port: the compute guard accepts the file; the loss is finite and the mechanism's
parameters get gradient; parameter overhead at d512 / d768; prefix causality.
  discoloop  the chunked top-k decode-then-encode autograd function == dense masked-softmax
             autograd (values and gradients w.r.t. the hidden state, the head and the
             embedding)
  lrt        exact token-by-token decoding == the full-sequence refinement iterated to its
             fixed point; interleaved training with S = 1 == full-sequence refinement K = 1;
             the interleaved S = 2 losses == an independent full-length formulation (fresh
             projections at every position, K/V outside the subset taken from the buffer)
  t2mlr      exact decoding == the Jacobi form iterated to its fixed point; the 16-iteration
             training form is exact on its first 16 positions only
  sps        the port (two streams, attend_parts) == a dense reference on the interleaved
             2S sequence with the paper's Eq. 5 mask, for w = 5 (window binding) and w = 64

    python
"""
import importlib.util
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
sys.path.insert(0, str(ROOT / "vendor" / "pkg_configs" / "moe-lm"))
import torch  # noqa: E402

from moe_lm import config as C  # noqa: E402
from moe_lm import guard as G  # noqa: E402
from moe_lm import routing as R  # noqa: E402
from moe_lm.model import Precision, SeqInfo, Transformer, reference_attention  # noqa: E402

FAIL = []
TOTALS = {"d512": 746_605_568, "d768": 2_039_268_864}


def check(name, ok, detail=""):
    print(("PASS " if ok else "FAIL ") + name + ("  " + detail if detail else ""))
    if not ok:
        FAIL.append(name)


def load(name):
    path = HERE / f"{name}.py"
    if not path.exists():                      # parked ports (sps: not depth recurrence, unscored)
        path = HERE / "parked" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"port_{name}", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


Precision.compute = torch.float32
torch.set_num_threads(1)
torch.manual_seed(0)
S = 48
cfg = C.replace(C.level("d512").model, vocab_size=300, hidden_dim=64, intermediate_dim=32,
                shared_expert_intermediate_dim=64, num_experts=16, num_layers=4, num_heads=4, num_kv_heads=2,
                max_seq_len=S, sliding_window=12, initializer_std=0.5 / 64 ** 0.5)
EOS = 7
bb = Transformer(cfg)
with torch.no_grad():
    for b in bb.blocks:
        b.mlp.router_bias.normal_(0, 0.3)
        b.attn.attn_gate.normal_(0, 0.5)
B = 3
tokens = torch.randint(10, 300, (B, S))
tokens[0, 5] = EOS
tokens[0, 20] = EOS
tokens[2, 30] = EOS
seq = SeqInfo.from_tokens(tokens, EOS)
ss = R.segment_start_pos(seq)
lw = torch.ones(B, S)
lw[:, -1] = 0
bb.eval()


def logits_of(m, toks):
    with torch.no_grad():
        h = m.hidden(toks, SeqInfo.from_tokens(toks, EOS))
        return R.final(bb, h) @ bb.output_proj


def causal_ok(m, name, cut=23):
    m.eval()
    t2 = tokens.clone()
    t2[:, cut:] = torch.randint(10, 300, (B, S - cut))
    a, b2 = logits_of(m, tokens), logits_of(m, t2)
    d_before = float((a[:, :cut] - b2[:, :cut]).abs().max())
    d_after = float((a[:, cut:] - b2[:, cut:]).abs().max())
    check(f"{name}: prefix causality (logits before the cut unchanged when later tokens change)",
          d_before < 1e-5 and d_after > 1e-3, f"before {d_before:.1e}, after {d_after:.1e}")


def decode_all(m):
    m.eval()
    with torch.no_grad():
        st = m.decode_init(B, S, "cpu")
        out = []
        for t in range(S):
            h, st = m.decode_step(tokens[:, t].clone(), t, ss[:, t].clone(), st)
            out.append(h)
    return torch.stack(out, 1)


def grads_of(m, ctx=None):
    m.train()
    m.zero_grad()
    lo = m.loss(tokens, lw, seq, ctx or R.TrainContext(step=0, num_steps=10, level="t"))
    lo.backward()
    got = {n for n, p in m.named_parameters() if p.grad is not None and float(p.grad.abs().sum()) > 0}
    return lo, got


def overhead(name):
    """Mechanism parameters at the d512 / d768 shapes (tiny vocabulary / expert count: the
    mechanism does not depend on them)."""
    res = {}
    for lv in ("d512", "d768"):
        c = C.replace(C.level(lv).model, vocab_size=300, num_experts=4, max_seq_len=64)
        b_ = Transformer(c)
        m = load(name).make_model(c, b_)
        res[lv] = sum(p.numel() for p in m.parameters()) - sum(p.numel() for p in b_.parameters())
    return res


def report_overhead(name, expect):
    got = overhead(name)
    ok = all(got[lv] == expect(C.level(lv).model) for lv in got)
    pct = ", ".join(f"{lv} +{got[lv]:,} = {100 * got[lv] / TOTALS[lv]:.4f}%" for lv in got)
    check(f"{name}: parameter overhead", ok, pct)


# ---------------------------------------------------------------------------------------------
# compute guard
for name in ("discoloop", "lrt", "t2mlr", "sps"):
    bad = G.check_plugin_source(str(HERE / f"{name}.py" if (HERE / f"{name}.py").exists() else HERE / "parked" / f"{name}.py"), G.COMPUTE_DENY_MODULES, G.COMPUTE_DENY_NAMES)
    check(f"{name}: compute guard accepts the plugin source", bad == [], str(bad))

# ---------------------------------------------------------------------------------------------
# discoloop
dl_mod = load("discoloop")
T_, D_, V_, k_ = 37, 16, 90, 11
h0 = torch.randn(T_, D_, requires_grad=True)
W0 = torch.randn(D_, V_, requires_grad=True)
E0 = torch.randn(V_, D_, requires_grad=True)
g0 = torch.randn(T_, D_)
out = dl_mod._TopKDecodeEncode.apply(h0, W0, E0, k_, 1.0, 8)
(out * g0).sum().backward()
ga = [t.grad.clone() for t in (h0, W0, E0)]
for t in (h0, W0, E0):
    t.grad = None
lg = h0 @ W0
thr = lg.topk(k_, -1).values[:, -1:]
ref = torch.softmax(lg.masked_fill(lg < thr, float("-inf")), -1) @ E0
(ref * g0).sum().backward()
gd = max(float((a - t.grad).abs().max()) for a, t in zip(ga, (h0, W0, E0)))
check("discoloop: chunked top-k decode-then-encode == dense masked softmax (values)",
      float((out - ref).abs().max()) < 1e-5, f"{float((out - ref).abs().max()):.1e}")
check("discoloop: ... and gradients w.r.t. hidden, head and embedding", gd < 1e-4, f"{gd:.1e}")
dl = dl_mod.make_model(cfg, bb)
lo, got = grads_of(dl)
check("discoloop: loss finite, gate (w, b) and the blocks get gradient",
      bool(torch.isfinite(lo)) and {"w_alpha", "b_alpha"} <= got and any("blocks.0." in n for n in got)
      and "backbone.token_embed" in got, f"loss/token {float(lo) / lw.sum():.3f}")
causal_ok(dl, "discoloop")
report_overhead("discoloop", lambda c: c.hidden_dim + 1)

# ---------------------------------------------------------------------------------------------
# lrt
lrt_mod = load("lrt")
lrt = lrt_mod.make_model(cfg, bb)
check("lrt: source layer round(0.6 L): block 4 of 6 (d512), 5 of 8 (d768)",
      [int(round(0.6 * L)) for L in (6, 8)] == [4, 5])
with torch.no_grad():
    for l in range(lrt.L):
        lrt.w_g[l].normal_(0, 0.5)
    lrt.gamma.uniform_(0.2, 0.6)
    lrt.alpha.uniform_(0.8, 1.2)
rec = decode_all(lrt)
with torch.no_grad():
    fixp = lrt.hidden(tokens, seq, passes=S + 1)
    one = lrt.hidden(tokens, seq, passes=1)
d = float((rec - fixp).abs().max())
check("lrt: exact token-by-token decoding == full-sequence refinement at its fixed point", d < 1e-4,
      f"max |diff| {d:.1e} (scale {float(fixp.abs().max()):.1f})")
d1 = float((rec - one).abs().max())
check("lrt: one refinement differs from the recurrence (training is an approximation)", d1 > 1e-3, f"{d1:.2e}")
lrt.eval()
with torch.no_grad():
    ls1 = lrt.interleaved_losses(tokens, lw, seq, S_sub=1)
    outs = lrt.refine(tokens, seq, 1)
    labels = R.next_labels(tokens)
    rf = [lrt_mod.ce_sum(bb, h, labels, lw) for h in outs]
d = max(abs(float(a) - float(b2)) for a, b2 in zip(ls1, rf))
check("lrt: interleaved training with S = 1 == full-sequence refinement K = 1 (Sec. 3.1)", d < 1e-3,
      f"{[round(float(x), 3) for x in ls1]} vs {[round(float(x), 3) for x in rf]}")


def lrt_interleaved_reference(m, toks, sq, S_sub):
    """Independent form: every subset forward computes fresh projections at ALL positions, then
    uses them only at the subset positions (K/V elsewhere from the buffer); attention by the
    dense reference kernel over full-length queries; the subset rows are read out."""
    bbm = m.backbone
    Bq, Sq = toks.shape
    starts = R.segment_start_mask(sq)
    labels = R.next_labels(toks)
    e = R.embed(bbm, toks)
    x = e
    mem = torch.zeros_like(e)
    bufs, msrc = [], None
    for l in range(m.L):
        attn = bbm.blocks[l].attn
        xb, a, q, k, v = m._inject(l, x, mem)
        qn, kn = R.qk_finish(attn, q, k)
        x = xb + R.attn_out(attn, reference_attention(qn, kn, v, sq, attn.window), v, a)
        x, _ = R.mlp_half(bbm.blocks[l], x)
        bufs.append((k, v))
        if l == m.src - 1:
            msrc = R.rms_norm_np(x)
    losses = [lrt_mod.ce_sum(bbm, x, labels, lw)]
    pos = torch.arange(Sq)
    for s_ in range(S_sub):
        sel = ((pos % S_sub) == s_)[None, :, None, None]
        mem = lrt_mod.shift_reset(msrc, starts)
        x = e
        for l in range(m.L):
            attn = bbm.blocks[l].attn
            xb, a, q, k, v = m._inject(l, x, mem)
            kb, vb = bufs[l]
            k = torch.where(sel, k, kb)
            v = torch.where(sel, v, vb)
            qn, kn = R.qk_finish(attn, q, k)
            x = xb + R.attn_out(attn, reference_attention(qn, kn, v, sq, attn.window), v, a)
            x, _ = R.mlp_half(bbm.blocks[l], x)
            bufs[l] = (k, v)
            if l == m.src - 1:
                msrc = torch.where(sel[:, :, :, 0], R.rms_norm_np(x), msrc)
        w_ = lw * sel[:, :, 0, 0]
        losses.append(lrt_mod.ce_sum(bbm, x, labels, w_))
    return losses


with torch.no_grad():
    got_l = lrt.interleaved_losses(tokens, lw, seq, S_sub=2)
    ref_l = lrt_interleaved_reference(lrt, tokens, seq, 2)
d = max(abs(float(a) - float(b2)) for a, b2 in zip(got_l, ref_l))
check("lrt: interleaved S = 2 losses == independent full-length formulation", d < 1e-3,
      f"{[round(float(x), 3) for x in got_l]} vs {[round(float(x), 3) for x in ref_l]}")
lrt = lrt_mod.make_model(cfg, bb)                         # fresh init (gates neutral) for the gradient check
lo, got = grads_of(lrt)
want = {f"w_k.{lrt.L - 1}", "w_v.0", "w_g.0", "alpha", "gamma"}
check("lrt: loss finite, K/V projections, gates, alpha, gamma get gradient (from the init)",
      bool(torch.isfinite(lo)) and want <= got, f"loss/token {float(lo) / lw.sum():.3f}, missing {want - got}")
m_ = lrt_mod.make_model(cfg, bb)
causal_ok(m_, "lrt (parallel refinement form)")
report_overhead("lrt", lambda c: c.num_layers * (2 * c.hidden_dim * c.num_kv_heads * c.inferred_head_dim
                                                 + c.hidden_dim * 2 * c.num_kv_heads + 2))

# ---------------------------------------------------------------------------------------------
# t2mlr
t2_mod = load("t2mlr")
check("t2mlr: recurrence block 2/2/2 at d512, 2/4/2 at d768 (prelude = coda = round(8 L / 30))",
      [(round(8 * L / 30), L - 2 * round(8 * L / 30)) for L in (6, 8)] == [(2, 2), (2, 4)])
t2 = t2_mod.make_model(cfg, bb)
lo, got = grads_of(t2)
check("t2mlr: from the init (ReZero gammas = 0) the gammas get gradient", {"g_cur", "g_rec"} <= got,
      f"|dL/dg_cur| {float(t2.g_cur.grad.abs()):.2e}, |dL/dg_rec| {float(t2.g_rec.grad.abs()):.2e}")
with torch.no_grad():
    t2.g_cur.fill_(0.4)
    t2.g_rec.fill_(0.7)
lo, got = grads_of(t2)
want = {"w_rec", "f_cur", "f_rec", "b_cur", "b_rec", "g_cur", "g_rec"}
check("t2mlr: loss finite, every mechanism parameter gets gradient (gammas != 0)",
      bool(torch.isfinite(lo)) and want <= got, f"loss/token {float(lo) / lw.sum():.3f}, missing {want - got}")
rec = decode_all(t2)
with torch.no_grad():
    fixp = t2.hidden(tokens, seq, d_forward=S + 1)
    j16 = t2.hidden(tokens, seq)
d = float((rec - fixp).abs().max())
check("t2mlr: exact token-by-token decoding == Jacobi form at its fixed point", d < 1e-4,
      f"max |diff| {d:.1e} (scale {float(fixp.abs().max()):.1f})")
d16a = float((rec[:, :16] - j16[:, :16]).abs().max())
d16b = float((rec[:, 16:] - j16[:, 16:]).abs().max())
check("t2mlr: d_forward = 16 form exact on positions 0-15 only", d16a < 1e-4 and d16b > 1e-6,
      f"first 16 {d16a:.1e}, later {d16b:.1e}")
causal_ok(t2, "t2mlr (Jacobi form)")
report_overhead("t2mlr", lambda c: 5 * c.hidden_dim ** 2 + 2 * c.hidden_dim + 2)

# ---------------------------------------------------------------------------------------------
# sps
sps_mod = load("sps")


def sps_reference(m, toks, sq, w):
    """Interleaved (x1, p, x2, p, ...) sequence, one dense attention per layer with the mask of
    Eq. 5: causal in slot order, same document, input keys within the layer's window, <predict>
    keys within w positions; both slots of pair i at RoPE position i."""
    bbm = m.backbone
    Bq, Sq = toks.shape
    x = R.embed(bbm, toks)
    r = R.embed(bbm, torch.full_like(toks, m.predict_id))
    z = torch.stack([x, r], 2).reshape(Bq, 2 * Sq, -1)
    slot = torch.arange(2 * Sq)
    tok = slot // 2
    inp = (slot % 2) == 0
    seg2 = sq.segment_ids.repeat_interleave(2, dim=1)
    for blk in bbm.blocks:
        attn = blk.attn
        a = R.attn_in(blk, z)
        q, k, v = R.qkv(attn, a)
        qe, ke = R.qk_finish(attn, q[:, 0::2], k[:, 0::2])
        qo, ko = R.qk_finish(attn, q[:, 1::2], k[:, 1::2])
        qn = torch.stack([qe, qo], 2).reshape(q.shape)
        kn = torch.stack([ke, ko], 2).reshape(k.shape)
        rel = tok[:, None] - tok[None, :]
        win_in = torch.ones_like(rel, dtype=torch.bool) if attn.window is None else rel <= attn.window - 1
        allowed = (slot[None, :] <= slot[:, None]) & torch.where(inp[None, :], win_in, rel <= w)
        allowed = allowed[None] & (seg2[:, :, None] == seg2[:, None, :])
        rep = attn.n // attn.m
        kk, vv = kn.repeat_interleave(rep, 2), v.repeat_interleave(rep, 2)
        sc = torch.einsum("bqhd,bkhd->bhqk", qn / math.sqrt(attn.h), kk).masked_fill(~allowed[:, None], float("-inf"))
        y = torch.einsum("bhqk,bkhd->bqhd", torch.softmax(sc, -1), vv)
        z = z + R.attn_out(attn, y, v, a)
        z, _ = R.mlp_half(blk, z)
    return z[:, 1::2]


sps = sps_mod.make_model(cfg, bb)
sps.eval()
for w in (5, 64):
    sps.w_pred = w
    with torch.no_grad():
        a_, r_ = sps.hidden(tokens, seq), sps_reference(sps, tokens, seq, w)
    d = float((a_ - r_).abs().max())
    check(f"sps: two-stream port (attend_parts) == dense Eq. 5 reference on the interleaved sequence, w = {w}",
          d < 1e-4, f"max |diff| {d:.1e} (scale {float(r_.abs().max()):.1f})")
sps.w_pred = 5
causal_ok(sps, "sps (w = 5)")
sps.w_pred = sps.W_PRED
check("sps: w = 64 (paper), predict = reserved Llama-3.1 id 128002 at the real vocabulary",
      sps.W_PRED == 64 and sps_mod.make_model(C.level("d512").model.__class__(vocab_size=128256), bb).predict_id == 128002)
lo, got = grads_of(sps)
check("sps: loss finite, gradient reaches the blocks and the embedding",
      bool(torch.isfinite(lo)) and any("blocks.0." in n for n in got) and "backbone.token_embed" in got,
      f"loss/token {float(lo) / lw.sum():.3f}")
emb_g = float(bb.token_embed.grad[sps.predict_id].abs().sum())
check("sps: the <predict> embedding row is trained", emb_g > 0, f"|grad| {emb_g:.2e}")
report_overhead("sps", lambda c: 0)

print("\nALL PASS" if not FAIL else f"\n{len(FAIL)} FAILED: {FAIL}")
sys.exit(1 if FAIL else 0)
