"""ties for llm-model-merge-lineage.

TIES-Merging (Yadav et al., NeurIPS 2023, arXiv:2306.01708) as MergeBench runs it:
K 0.3 (keep the top 30% of each task vector by magnitude, over the whole vector),
sign election, disjoint SUM, scaling 0.4 (scripts/merge.sh '--algo TIES --K 0.3
--scaling-coef 0.4', merge_func default 'sum' in prepare_args.py).  Port of MergeBench
merging_methods/TIES.py + ties_merging_utils.py.

Replaces the editable merge() region (lines 332-347) of edits/custom_template.py.
"""
_FILE = "mergekit/merge_lab.py"

_CONTENT = """\
def merge(lineage, ctx):
    K, SCALING_COEF = 0.3, 0.4
    # task vectors tau_i = theta_i - theta_parent over every parameter whose name does
    # not contain "embed" (select_trainable_params); the merged model keeps the
    # parent's token embeddings (vector_to_state_dict skips embed / lm_head).
    experts = [lineage.labels(role="expert", domain=d)[0] for d in lineage.domains]
    P = lineage.nodes[lineage.target].weights
    W = [lineage.nodes[e].weights for e in experts]
    dev = ctx.device
    keys = sorted(P.keys())
    tv_keys = [k for k in keys if "embed" not in k and "lm_head" not in k]
    # TIES (ties_merging_utils.py): per task, keep
    # entries with |tau| >= the k-th smallest |tau| of the WHOLE flattened task vector,
    # k = d - int(d * K); elect the sign of the summed trimmed vectors (a zero sign takes
    # the sign of the sum of all elected signs); sum the entries that agree with it
    # (merge_func "sum"); scale by SCALING_COEF.
    def flat_abs_bits(w):
        parts = [(w.get(k, device=dev, dtype=torch.float32)
                  - P.get(k, device=dev, dtype=torch.float32)).abs().reshape(-1) for k in tv_keys]
        return torch.cat(parts).view(torch.int32)          # |x| >= 0: int order == float order

    def kth_smallest(bits, k):
        # exact k-th smallest (1-based) by bisection on the IEEE bit pattern
        lo, hi = 0, int(bits.max())
        while lo < hi:
            mid = (lo + hi) // 2
            cnt = 0
            for c in bits.split(1 << 28):
                cnt += int((c <= mid).sum())
            if cnt >= k:
                hi = mid
            else:
                lo = mid + 1
        return torch.tensor([lo], dtype=torch.int32).view(torch.float32).item()

    thr = []
    for w in W:
        bits = flat_abs_bits(w)
        d = bits.numel()
        thr.append(kth_smallest(bits, d - int(d * K)))
        del bits

    def trimmed(k):
        base = P.get(k, device=dev, dtype=torch.float32)
        t = torch.stack([w.get(k, device=dev, dtype=torch.float32) - base for w in W], 0)
        th = torch.tensor(thr, device=dev).view(-1, *([1] * (t.dim() - 1)))
        return base, t * (t.abs() >= th)

    total_sign = 0.0
    for k in tv_keys:
        _, t = trimmed(k)
        total_sign += float(torch.sign(t.sum(0)).sum())
    majority = 1.0 if total_sign > 0 else (-1.0 if total_sign < 0 else 0.0)

    out = {}
    for k in keys:
        if k not in tv_keys:
            out[k] = P[k].clone()
            continue
        base, t = trimmed(k)
        sign = torch.sign(t.sum(0))
        sign[sign == 0] = majority
        keep = torch.where(sign.unsqueeze(0) > 0, t > 0, t < 0)
        merged_tv = (t * keep).sum(0)
        out[k] = (base + SCALING_COEF * merged_tv).to("cpu", dtype=P[k].dtype)
    return out
"""

OPS = [
    {"op": "replace", "file": _FILE, "start_line": 332, "end_line": 347, "content": _CONTENT},
]
