#!/usr/bin/env python3
"""CPU checks of the compute-limited (reuse) ports and the shared residual-routing ports (fp32, tiny decoder).

For every port (this directory: null, yoco, yoco_swa, cla, fusedkv, resformer, svformer, mod, sambay_a; the
residual-routing ports mhc, hc, attnres):
  1. training loss finite; every parameter the port adds gets a non-zero gradient;
  2. evaluation is causal and row-independent: hidden() before a cut is unchanged when the later tokens of
     every row change, and row 0 is unchanged when the other rows change (MoD in eval mode: predictor routing);
  3. the compute guard (moe_lm.guard, COMPUTE_DENY_*) accepts the file;
  4. parameter overhead at d512 / d768 / d1024 (meta device) against the level totals;
  5. the trusted FlopCounter on one training forward + backward: ratio to null; the projections a reuse
     method skips are exactly the matmul FLOPs it saves (cla, svformer, fusedkv).
Also: YOCO's chunkwise gated retention equals the token-by-token recurrence (several chunks, padding,
document resets).

    CUDA_VISIBLE_DEVICES= PYTHONPATH=<moe-lm package directory> python test_ports_reuse.py
    ... test_ports_reuse.py --full d512,d768   # + counted FLOP ratios at the real widths, S = 8192, with
                                               #   attention charged as on the GPU (flash, causal + window)
"""
import importlib.util
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
sys.path.insert(0, str(ROOT / "vendor" / "pkg_configs" / "moe-lm"))
import torch  # noqa: E402
from torch.utils._python_dispatch import _disable_current_modes  # noqa: E402

import moe_lm.model as MM  # noqa: E402
from moe_lm import config as C  # noqa: E402
from moe_lm import guard as G  # noqa: E402
from moe_lm import routing as R  # noqa: E402
from moe_lm.flopcount import FlopCounter  # noqa: E402
from moe_lm.model import Precision, SeqInfo, Transformer  # noqa: E402

SHARED = HERE   # mhc / hc / attnres live in this directory
REUSE = ["null", "yoco", "yoco_swa", "cla", "fusedkv", "resformer", "svformer", "mod", "sambay_a"]
SHARED_PORTS = ["mhc", "hc", "attnres"]
TOTALS = {"d512": 746_605_568, "d768": 2_039_268_864, "d1024": 4_764_581_888}
FAIL = []


def check(name, ok, detail=""):
    print(("PASS " if ok else "FAIL ") + name + ("  " + detail if detail else ""), flush=True)
    if not ok:
        FAIL.append(name)


def path_of(name):
    return (SHARED if name in SHARED_PORTS else HERE) / f"{name}.py"


def load(name):
    spec = importlib.util.spec_from_file_location(f"port_{name}", path_of(name))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def build(name, cfg, seed=0):
    torch.manual_seed(seed)
    bb = Transformer(cfg, remat=False)
    with torch.no_grad():
        for b in bb.blocks:
            b.mlp.router_bias.normal_(0, 0.3)
            b.attn.attn_gate.normal_(0, 0.5)
    torch.manual_seed(seed + 1)
    return load(name).make_model(cfg, bb)


def added_params(m):
    return [(n, p) for n, p in m.named_parameters() if not n.startswith("backbone.")]


# ----------------------------------------------------------------------------
# GPU-style attention accounting for the full-width runs: the reference attention is computed with the
# counter paused and charged as flash-attn would be (keys each query actually attends: causal, window,
# documents), forward and backward as the trusted counter's own flash rule charges them.
# ----------------------------------------------------------------------------
ACTIVE = []


def _charge(q, seq, window, mult):
    fc = ACTIVE[-1]
    keys = FlopCounter._keys_attended(seq.cu_seqlens, -1 if window is None else window - 1)
    fc._charge("attention", mult * 4.0 * q.shape[2] * q.shape[3] * keys)


class _FlashCharged(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, seq, window):
        with _disable_current_modes():
            out = MM.reference_attention(q, k, v, seq, window)
        ctx.save_for_backward(q, k, v)
        ctx.seq, ctx.window = seq, window
        if ACTIVE:
            _charge(q, seq, window, 1.0)
        return out

    @staticmethod
    def backward(ctx, g):
        q, k, v = ctx.saved_tensors
        with _disable_current_modes(), torch.enable_grad():
            qq, kk, vv = [t.detach().requires_grad_() for t in (q, k, v)]
            o = MM.reference_attention(qq, kk, vv, ctx.seq, ctx.window)
            dq, dk, dv = torch.autograd.grad(o, (qq, kk, vv), g)
        if ACTIVE:
            _charge(q, ctx.seq, ctx.window, 2.5)
        return dq, dk, dv, None, None


def flash_charged_attention(q, k, v, seq, window, impl="auto"):
    return _FlashCharged.apply(q, k, v, seq, window)


def count_step(m, tokens, seq, lw, vocab):
    m.train()
    with FlopCounter(vocab) as fc:
        ACTIVE.append(fc)
        try:
            m.loss(tokens, lw, seq, R.TrainContext(step=0, num_steps=10, level="t")).backward()
        finally:
            ACTIVE.pop()
    return fc


def gated_retention_reference(q, k, v, g, seg):
    B, S, H, dk = q.shape
    st = torch.zeros(B, H, dk, v.shape[-1], dtype=torch.float64)
    out = []
    for t in range(S):
        if t > 0:
            new_doc = (seg[:, t] != seg[:, t - 1]).double()[:, None, None, None]
            st = st * (1 - new_doc)
            st = st * g[:, t].double().exp()[..., None, None]
        st = st + k[:, t].double()[..., :, None] * v[:, t].double()[..., None, :]
        out.append((q[:, t].double()[..., None, :] @ st).squeeze(-2))
    return torch.stack(out, 1)


def main():
    full = sys.argv[sys.argv.index("--full") + 1].split(",") if "--full" in sys.argv else []
    Precision.compute = torch.float32
    torch.set_num_threads(8)

    # 0. YOCO gated retention: chunkwise == recurrence (chunk 16 over S 70: 5 chunks, padding, resets)
    yoco = load("yoco")
    torch.manual_seed(0)
    Bq, Sq, Hq, dq = 2, 70, 3, 8
    q, k, v = torch.randn(Bq, Sq, Hq, dq), torch.randn(Bq, Sq, Hq, dq), torch.randn(Bq, Sq, Hq, dq)
    g = torch.nn.functional.logsigmoid(torch.randn(Bq, Sq, Hq)) / 4
    seg = torch.zeros(Bq, Sq, dtype=torch.int32)
    seg[0, 9:] = 1
    seg[0, 40:] = 2                       # a document starting mid-chunk and one at a chunk edge
    seg[1, 32:] = 1
    for C_ in (16, 256):
        got = yoco.gated_retention(q, k, v, g, seg, chunk=C_)
        ref = gated_retention_reference(q, k, v, g, seg)
        d0 = float((got.double() - ref).abs().max())
        check(f"yoco: chunkwise gated retention (chunk {C_}) == token recurrence with document resets", d0 < 1e-4,
              f"max |diff| {d0:.1e}")
    sam = load("sambay_a")
    d0 = float((sam.gated_retention(q, k, v, g, seg, chunk=16) - yoco.gated_retention(q, k, v, g, seg, chunk=16))
               .abs().max())
    check("sambay_a: its gated retention is the yoco arm's", d0 == 0.0)
    src_y, src_s = path_of("yoco").read_text(), path_of("sambay_a").read_text()
    body = lambda s_: s_[s_.index("def gated_retention"):s_.index("class GatedRetention")]  # noqa: E731
    check("sambay_a: gated_retention source identical to yoco's", body(src_y).split('"""')[2] == body(src_s).split('"""')[2])

    # tiny decoder with the d512 layer pattern (S S S L S L), GQA 4:2, window 12 < S, documents
    S, B, V, EOS = 64, 3, 300, 7
    cfg = C.replace(C.level("d512").model, vocab_size=V, hidden_dim=64, intermediate_dim=32,
                    shared_expert_intermediate_dim=64, num_experts=16, num_layers=6, num_heads=4, num_kv_heads=2,
                    max_seq_len=S, sliding_window=12, initializer_std=0.5 / 64 ** 0.5, gated_norm_rank=16)
    torch.manual_seed(1)
    tokens = torch.randint(10, V, (B, S))
    tokens[0, 5] = EOS
    tokens[0, 30] = EOS
    tokens[2, 41] = EOS
    seq = SeqInfo.from_tokens(tokens, EOS)
    lw = torch.ones(B, S)
    lw[:, -1] = 0
    cut = 37
    t2 = tokens.clone()
    t2[:, cut:] = torch.randint(10, V, (B, S - cut))
    t2[1, 50] = EOS
    t3 = tokens.clone()
    t3[1:] = torch.randint(10, V, (B - 1, S))

    torch.set_num_threads(1)                  # deterministic CPU reductions (exact comparisons)
    names = REUSE + SHARED_PORTS
    flops = {}
    for name in names:
        m = build(name, cfg)
        # 1. training
        m.train()
        lo = m.loss(tokens, lw, seq, R.TrainContext(step=0, num_steps=10, level="t"))
        lo.backward()
        mech = added_params(m)
        got = {n for n, p in mech if p.grad is not None and float(p.grad.abs().sum()) > 0}
        # zero-initialised dynamic weights (HC / mHC phi, AttnRes pseudo-queries) make their gating scalars'
        # / norm weights' gradient exactly 0 at step 0: one sign step on the added parameters, then again
        with torch.no_grad():
            for n, p in mech:
                if p.grad is not None:
                    p -= 1e-2 * p.grad.sign()
        m.zero_grad()
        m.loss(tokens, lw, seq, R.TrainContext(step=1, num_steps=10, level="t")).backward()
        got |= {n for n, p in mech if p.grad is not None and float(p.grad.abs().sum()) > 0}
        nograd = [n for n, p in mech if n not in got]
        bb_grad = sum(1 for n, p in m.backbone.named_parameters() if p.grad is not None)
        check(f"{name}: loss finite, every added parameter gets gradient (steps 0-1)", bool(torch.isfinite(lo)) and not nograd,
              f"loss/token {float(lo) / float(lw.sum()):.3f}; {len(mech)} added tensors"
              f"{'; no grad: ' + str(nograd[:4]) if nograd else ''}; {bb_grad} backbone tensors with grad")
        # 2. causality / row independence (eval)
        m.eval()
        with torch.no_grad():
            h1 = m.hidden(tokens, seq)
            h2 = m.hidden(t2, SeqInfo.from_tokens(t2, EOS))
            h3 = m.hidden(t3, SeqInfo.from_tokens(t3, EOS))
            h1b = m.hidden(tokens, seq)
        dc = float((h1[:, :cut] - h2[:, :cut]).abs().max())
        dr = float((h1[0] - h3[0]).abs().max())
        dl = float((h1[:, cut:] - h2[:, cut:]).abs().max())
        tol = 1e-5     # fp32 CPU: the MoE expert GEMMs see different row counts (null shows the same ~3e-7)
        check(f"{name}: hidden() before the cut unchanged when later tokens change", dc <= tol and dl > 0,
              f"max |diff| before {dc:.1e} (after {dl:.1e})")
        check(f"{name}: row 0 unchanged when the other rows change; evaluation deterministic",
              dr <= tol and float((h1 - h1b).abs().max()) == 0.0, f"max |diff| {dr:.1e}")
        # 3. compute guard
        bad = G.check_plugin_source(str(path_of(name)), G.COMPUTE_DENY_MODULES, G.COMPUTE_DENY_NAMES)
        check(f"{name}: compute guard accepts the file", not bad, "; ".join(bad)[:160])
        # 5. FLOPs (tiny, CPU attention as computed: dense reference) + GPU-style flash accounting
        fc = count_step(build(name, cfg), tokens, seq, lw, V)
        MM.attention_core, R.attention_core, orig = flash_charged_attention, flash_charged_attention, MM.attention_core
        try:
            fg = count_step(build(name, cfg), tokens, seq, lw, V)
        finally:
            MM.attention_core = R.attention_core = orig
        flops[name] = (fc, fg)

    # MoD evaluation really uses the causal predictor: train the predictor briefly, then the routed set at
    # evaluation is the predictor's (and differs from the training top-k only through prediction errors)
    m = build("mod", cfg)
    m.train()
    opt = torch.optim.Adam([p for n, p in added_params(m) if ".p_" in n], lr=3e-2)
    for _ in range(60):
        opt.zero_grad()
        x = R.embed(m.backbone, tokens)
        p = m.mod[0]
        r = p.weight(x)
        idx = torch.topk(r, max(1, round(0.125 * S)), dim=1).indices
        tgt = torch.zeros_like(r).scatter(1, idx, 1.0)
        torch.nn.functional.binary_cross_entropy_with_logits(p.predict(x), tgt).backward()
        opt.step()
    with torch.no_grad():
        x = R.embed(m.backbone, tokens)
        acc = float(((m.mod[0].predict(x) > 0).float() == tgt).float().mean())
    check("mod: the causal predictor learns the top-12.5% membership (block 0, 60 Adam steps)", acc > 0.9,
          f"accuracy {acc:.3f}")

    # 3b. decoding (inference memory): decode_step token by token == hidden(), and the state it keeps
    print()
    ss = R.segment_start_pos(seq)
    numbers = {}
    for name in ["null", "swa", "yoco", "yoco_swa", "sambay_a", "cla", "fusedkv", "svformer", "mod"]:
        m = build(name, cfg)
        m.eval()
        with torch.no_grad():
            if name == "mod":                      # route about half the tokens at evaluation
                for pm in m.mod:
                    pm.p_b2.fill_(0.0)
            hp = m.hidden(tokens, seq)
            st = m.decode_init(B, S, "cpu")
            hd_ = []
            for t in range(S):
                h_t, st = m.decode_step(tokens[:, t].clone(), t, ss[:, t].clone(), st)
                hd_.append(h_t)
            hd_ = torch.stack(hd_, 1)
        err = float((hd_ - hp).abs().max() / hp.abs().max())
        numbers[name] = R.state_numbers(st)
        check(f"{name}: decode_step token by token == hidden() (rel max err)", err < 1e-4, f"{err:.2e}")
    # exact-keys decoding (the trusted inference-memory measurement): one row, no mask, so the counter charges the
    # attention by the keys each query may see (window, its own document), under "attention"
    R.EXACT_DECODE_KEYS = True
    try:
        for name in ["null", "swa", "yoco", "yoco_swa", "sambay_a", "cla", "fusedkv", "svformer", "mod"]:
            m = build(name, cfg)
            m.eval()
            with torch.no_grad():
                if name == "mod":
                    for pm in m.mod:
                        pm.p_b2.fill_(0.0)
                hp = m.hidden(tokens[:1], SeqInfo.from_tokens(tokens[:1], EOS))
                st = m.decode_init(1, S, "cpu")
                hd_ = []
                for t in range(S):
                    if name == "null" and t == S - 1:
                        with FlopCounter(V, include_vocab=True) as fct:
                            h_t, st = m.decode_step(tokens[:1, t].clone(), t, ss[:1, t].clone(), st)
                    else:
                        h_t, st = m.decode_step(tokens[:1, t].clone(), t, ss[:1, t].clone(), st)
                    hd_.append(h_t)
                hd_ = torch.stack(hd_, 1)
            err = float((hd_ - hp).abs().max() / hp.abs().max())
            check(f"{name}: exact-keys decoding (one row) == hidden()", err < 1e-4, f"{err:.2e}")
        Hq, hdq = cfg.num_heads, cfg.inferred_head_dim
        s0 = int(ss[0, S - 1])
        keys = sum(min(S - s0, cfg.sliding_window) if not cfg.is_long_layer(i) else S - s0 for i in range(cfg.num_layers))
        check("exact-keys decoding: the counter charges attention = 4 Hq hd x the keys allowed (window, document)",
              fct.by_kind["attention"] == 4 * Hq * hdq * keys, f"{fct.by_kind['attention']:.0f} vs {4 * Hq * hdq * keys}")
    finally:
        R.EXACT_DECODE_KEYS = False
    m_kv, hd = cfg.num_kv_heads, cfg.inferred_head_dim
    want = sum((2 * B * m_kv * hd * cfg.sliding_window + cfg.sliding_window) if not cfg.is_long_layer(i)
               else 2 * B * m_kv * hd * S for i in range(cfg.num_layers))
    check("null: decoding state = every block's keys / values over its window (+ ring slot positions)",
          numbers["null"] == want, f"{numbers['null']} vs {want}")
    for name, n_ in numbers.items():
        print(f"state {name:9s} {n_:8d} numbers  ({n_ / numbers['null']:.3f} x null)")
    for name in ("swa", "yoco", "yoco_swa", "cla", "fusedkv", "svformer", "mod"):
        check(f"{name}: keeps less decoding state than null", numbers[name] < numbers["null"])

    print()
    for name in names:
        row = []
        for lvl, total in TOTALS.items():
            lc = C.level(lvl).model
            with torch.device("meta"):
                mm = load(name).make_model(lc, Transformer(lc))
            n_bb = sum(p.numel() for p in mm.backbone.parameters())
            n_add = sum(p.numel() for n, p in added_params(mm))
            assert n_bb == total, (lvl, n_bb)
            row.append(f"{lvl} +{n_add:,} (+{100 * n_add / total:.4f}%)")
        print(f"params {name:10s} " + "  ".join(row))

    # 5. FLOP ratios and exact projection savings
    print()
    D, m_kv, hd, L, T = cfg.hidden_dim, cfg.num_kv_heads, cfg.inferred_head_dim, cfg.num_layers, B * S
    n0, g0 = flops["null"]
    for name in names:
        fc, fg = flops[name]
        print(f"flops {name:10s} counted/null {fc.total / n0.total:.4f} (CPU dense attention)   "
              f"{fg.total / g0.total:.4f} (flash accounting)   matmul {fc.by_kind['matmul'] / n0.by_kind['matmul']:.4f}")
    kv_proj = 3 * 2 * D * m_kv * hd * T                              # one K (or V) projection, forward + backward
    n_cons = len(load("cla").cla2_pairs(cfg))
    for name, want in (("cla", 2 * n_cons * kv_proj), ("svformer", (L - 1) * kv_proj),
                       ("fusedkv", 2 * (L - L // 2) * kv_proj)):
        saved = n0.by_kind["matmul"] - flops[name][0].by_kind["matmul"]
        check(f"{name}: matmul FLOPs saved == the skipped K/V projections exactly", abs(saved - want) < 1e-6 * want,
              f"saved {saved:.4g}, expected {want:.4g}")
    for name in ("cla", "fusedkv", "svformer", "mod"):
        check(f"{name}: counted training FLOPs below null (flash accounting)", flops[name][1].total < g0.total,
              f"{flops[name][1].total / g0.total:.4f}")

    # full widths, S = 8192, flash accounting
    for lvl in full:
        lc = C.level(lvl).model
        Sf = lc.max_seq_len
        torch.set_num_threads(64)
        tf = torch.randint(10, lc.vocab_size, (1, Sf))
        sf = SeqInfo.from_tokens(tf, None)
        lwf = torch.ones(1, Sf)
        lwf[:, -1] = 0
        MM.attention_core, R.attention_core, orig = flash_charged_attention, flash_charged_attention, MM.attention_core
        res = {}
        try:
            for name in names:
                fcf = count_step(build(name, lc), tf, sf, lwf, lc.vocab_size)
                res[name] = fcf
                b = res["null"]
                print(f"{lvl} {name:10s} train FLOPs/token {fcf.total / Sf:.4e}  ratio {fcf.total / b.total:.4f}  "
                      f"(matmul {fcf.by_kind['matmul'] / Sf:.3e}, attention {fcf.by_kind['attention'] / Sf:.3e}, "
                      f"elementwise {fcf.by_kind['elementwise'] / Sf:.3e})", flush=True)
        finally:
            MM.attention_core = R.attention_core = orig

    print("\nALL PASS" if not FAIL else f"\n{len(FAIL)} FAILED: {FAIL}")
    sys.exit(1 if FAIL else 0)


if __name__ == "__main__":
    main()
