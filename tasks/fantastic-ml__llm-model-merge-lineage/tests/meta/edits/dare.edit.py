"""dare for llm-model-merge-lineage.

DARE (Yu et al., ICML 2024, arXiv:2311.03099) as MergeBench runs it: per task vector a
Bernoulli keep-mask with prob 1-p, survivors rescaled by 1/(1-p), summed, times the
scaling coefficient.  p 0.9, lambda 0.4 (scripts/merge.sh 'DARE ... --p 0.9 --scaling-coef
0.4').  Port of merging_methods/DARE.py; RNG seeded by ctx.seed, fixed key order.

Replaces the editable merge() region (lines 332-347) of edits/custom_template.py.
"""
_FILE = "mergekit/merge_lab.py"

_CONTENT = """\
def merge(lineage, ctx):
    p, SCALING_COEF = 0.9, 0.4
    # task vectors over every parameter whose name has no "embed"; the parent's embeddings
    # are kept.
    experts = [lineage.labels(role="expert", domain=d)[0] for d in lineage.domains]
    P = lineage.nodes[lineage.target].weights
    W = [lineage.nodes[e].weights for e in experts]
    dev = ctx.device
    keys = sorted(P.keys())
    tv_keys = [k for k in keys if "embed" not in k and "lm_head" not in k]
    torch.manual_seed(ctx.seed)
    out = {}
    for k in keys:
        if k not in tv_keys:
            out[k] = P[k].clone()
            continue
        base = P.get(k, device=dev, dtype=torch.float32)
        tv = torch.zeros_like(base)
        for w in W:
            t = w.get(k, device=dev, dtype=torch.float32) - base
            mask = torch.bernoulli(torch.full(t.shape, 1 - p, device=dev))
            tv += t * mask / (1 - p)
        out[k] = (base + SCALING_COEF * tv).to("cpu", dtype=P[k].dtype)
    return out
"""

OPS = [
    {"op": "replace", "file": _FILE, "start_line": 332, "end_line": 347, "content": _CONTENT},
]
