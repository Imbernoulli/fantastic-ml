"""dataless_ls_val for llm-model-merge-lineage.

Dataless Localize-and-Stitch (He et al., TMLR 2025, arXiv:2408.13656), validation-tuned: the base arm's merge law, with its hyper-parameters chosen inside
merge() over MergeBench's own search grid (He et al. 2025, Appendix C.2 / Table 7):
sparsity in {0.1, ..., 0.5} (5 points).  Every grid point is scored by the mean over domains of the mean per-token NLL of the
reference response on ctx.validation_examples (labelled rows, up to 64 per domain; never
evaluation data) and the lowest is returned; each point and the selection are printed
("[val-tune]").  MergeBench tuned on surrogate generation tasks and did not publish its choices;
this is the closest in-harness analogue.  The grid includes the base arm's merge.sh point, where
the law is identical to the base arm.

Replaces the editable merge() region (lines 332-347) of edits/custom_template.py.
"""
_FILE = "mergekit/merge_lab.py"

_CONTENT = """\
def merge(lineage, ctx):
    NVAL, BATCH, MAXLEN = 64, 8, 1024
    experts = [lineage.labels(role="expert", domain=d)[0] for d in lineage.domains]
    P = lineage.nodes[lineage.target].weights
    W = [lineage.nodes[e].weights for e in experts]
    dev = ctx.device
    keys = sorted(P.keys())
    # task vectors over every parameter whose name has no "embed"; the parent's embeddings
    # are kept.
    tv_keys = [k for k in keys if "embed" not in k and "lm_head" not in k]
    base = {k: P.get(k, device=dev, dtype=torch.float32) for k in tv_keys}

    # selection criterion: mean over domains of the mean per-token NLL of the reference
    # response on the labelled validation split (never evaluation data)
    tok = ctx.tokenizer
    val = {}
    for d in lineage.domains:
        rows = [e for e in ctx.validation_examples(d) if e.get("response")][:NVAL]
        ntok = []
        for e in rows:
            prompt, full = ctx.format_example(e)
            n = (len(tok(full, truncation=True, max_length=MAXLEN)["input_ids"])
                 - len(tok(prompt, truncation=True, max_length=MAXLEN)["input_ids"]))
            ntok.append(max(n, 1))
        val[d] = (rows, ntok)
    model = ctx.build_model(lineage.target)
    msd = model.state_dict()

    def set_weights(mtv, lam):
        with torch.no_grad():
            for k in tv_keys:
                msd[k].copy_((base[k] + lam * mtv[k]).to(msd[k].dtype))

    def val_nll():
        per_domain = []
        for d, (rows, ntok) in val.items():
            nll = []
            for i in range(0, len(rows), BATCH):
                lp = ctx.response_logprob(model, rows[i:i + BATCH], max_length=MAXLEN)
                nll += [-float(l) / n for l, n in zip(lp.tolist(), ntok[i:i + BATCH])]
            per_domain.append(sum(nll) / max(len(nll), 1))
        return sum(per_domain) / len(per_domain)

    best = None   # (nll, label, mtv, lam)

    def consider(mtv, lams, label):
        nonlocal best
        for lam in lams:
            set_weights(mtv, lam)
            s = val_nll()
            print(f"[val-tune] {label} lambda={lam} val_nll={s:.5f}", flush=True)
            if best is None or s < best[0]:
                best = (s, label, mtv, lam)

    def kth_largest_abs(i, kk):
        bits = torch.cat([(W[i].get(k, device=dev, dtype=torch.float32) - base[k]).abs().reshape(-1)
                          for k in tv_keys]).view(torch.int32)
        target = bits.numel() - kk + 1
        lo, hi = 0, int(bits.max())
        while lo < hi:
            mid = (lo + hi) // 2
            cnt = 0
            for c in bits.split(1 << 28):
                cnt += int((c <= mid).sum())
            if cnt >= target:
                hi = mid
            else:
                lo = mid + 1
        return torch.tensor([lo], dtype=torch.int32).view(torch.float32).item()

    n_all = sum(base[k].numel() for k in tv_keys)
    for sp in (0.1, 0.2, 0.3, 0.4, 0.5):
        # dataless Localize-and-Stitch at sparsity sp: top-sp |tau| per task over the whole
        # task vector, each kept coordinate averaged over the tasks keeping it, no scaling
        thr = [kth_largest_abs(i, int(sp * n_all)) for i in range(len(W))]
        mtv = {}
        for k in tv_keys:
            tvs = [w.get(k, device=dev, dtype=torch.float32) - base[k] for w in W]
            masks = [(t.abs() >= thr[i]).float() for i, t in enumerate(tvs)]
            cnt = sum(masks)
            mtv[k] = sum(m * t for m, t in zip(masks, tvs)) / cnt.clamp(min=1.0)
        consider(mtv, [1.0], f"dataless_ls sparsity={sp}")
        if best[2] is not mtv:
            del mtv

    s, label, mtv, lam = best
    print(f"[val-tune] SELECTED {label} lambda={lam} val_nll={s:.5f}", flush=True)
    out = {}
    for k in keys:
        if k in tv_keys:
            out[k] = (base[k] + lam * mtv[k]).to("cpu", dtype=P[k].dtype)
        else:
            out[k] = P[k].clone()
    return out
"""

OPS = [
    {"op": "replace", "file": _FILE, "start_line": 332, "end_line": 347, "content": _CONTENT},
]
