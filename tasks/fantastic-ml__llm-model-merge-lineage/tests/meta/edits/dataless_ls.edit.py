"""dataless_ls for llm-model-merge-lineage.

Dataless Localize-and-Stitch (He et al., TMLR 2025, arXiv:2408.13656) as MergeBench
runs it: per task keep the top-10% |tau| entries of the WHOLE task vector (sparsity 0.1,
scripts/merge.sh), then stitch with overlap-averaged masks and no scaling.  Port of
merging_methods/localize_and_stitch.py + localize_utils.py (Localizer.create_topk_mask with
sigmoid(+-3) rounded to 1/0), EXCEPT the overlap averaging, which follows the authors' own
Stitcher.get_average_masks (uiuctml/Localize-and-Stitch@109d2067 localize_utils.py): every
kept coordinate is averaged over all tasks keeping it.  MergeBench's port mis-indents that
loop (`output_mask + intersect` after the inner loop), so it counts only the overlap with
the LAST other task and a coordinate kept by all five tasks receives ~2.5 task vectors.

Replaces the editable merge() region (lines 332-347) of edits/custom_template.py.
"""
_FILE = "mergekit/merge_lab.py"

_CONTENT = """\
def merge(lineage, ctx):
    SPARSITY = 0.1
    # task vectors over every parameter whose name has no "embed"; the parent's embeddings
    # are kept.
    experts = [lineage.labels(role="expert", domain=d)[0] for d in lineage.domains]
    P = lineage.nodes[lineage.target].weights
    W = [lineage.nodes[e].weights for e in experts]
    dev = ctx.device
    keys = sorted(P.keys())
    tv_keys = [k for k in keys if "embed" not in k and "lm_head" not in k]
    def tv(i, k):
        return W[i].get(k, device=dev, dtype=torch.float32) - P.get(k, device=dev, dtype=torch.float32)

    def kth_largest_abs(i, kk):
        bits = torch.cat([tv(i, k).abs().reshape(-1) for k in tv_keys]).view(torch.int32)
        n = bits.numel()
        target = n - kk + 1          # k-th largest == (n-k+1)-th smallest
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

    n_all = sum(P[k].numel() for k in tv_keys)
    thr = [kth_largest_abs(i, int(SPARSITY * n_all)) for i in range(len(W))]
    out = {}
    for k in keys:
        if k not in tv_keys:
            out[k] = P[k].clone()
            continue
        base = P.get(k, device=dev, dtype=torch.float32)
        tvs = [tv(i, k) for i in range(len(W))]
        masks = [(t.abs() >= thr[i]).float() for i, t in enumerate(tvs)]
        merged = torch.zeros_like(base)
        for i in range(len(masks)):
            # authors' Stitcher.get_average_masks: mask_i + sum_{j != i} (mask_i AND mask_j),
            # reciprocal where non-zero -> each kept coordinate is AVERAGED over the tasks keeping it
            om = masks[i].clone()
            for j in range(len(masks)):
                if j != i:
                    om += torch.logical_and(masks[i].bool(), masks[j].bool()).float()
            om = torch.where(om == 0, torch.zeros_like(om), 1.0 / om)
            merged += om * tvs[i]
        out[k] = (base + merged).to("cpu", dtype=P[k].dtype)
    return out
"""

OPS = [
    {"op": "replace", "file": _FILE, "start_line": 332, "end_line": 347, "content": _CONTENT},
]
