"""consensus_ta for llm-model-merge-lineage.

Consensus Task Arithmetic / TALL masks (Wang et al., ICML 2024, arXiv:2405.07813) as
MergeBench runs it: tau_MTL = sum tau_i; per task mask m_i = |tau_i| > lambda_i |tau_MTL - tau_i|
(lambda_i 0.2, hard-coded in merging_methods/consensus.py); keep coordinates selected by
>= k=2 masks; scale 0.4 (scripts/merge.sh).  Port of merging_methods/consensus.py.

Replaces the editable merge() region (lines 332-347) of edits/custom_template.py.
"""
_FILE = "mergekit/merge_lab.py"

_CONTENT = """\
def merge(lineage, ctx):
    K_AGREE, SCALING_COEF, LAMDAS = 2, 0.4, [0.2, 0.2, 0.2, 0.2, 0.2]
    # task vectors over every parameter whose name has no "embed"; the parent's embeddings
    # are kept.
    experts = [lineage.labels(role="expert", domain=d)[0] for d in lineage.domains]
    P = lineage.nodes[lineage.target].weights
    W = [lineage.nodes[e].weights for e in experts]
    dev = ctx.device
    keys = sorted(P.keys())
    tv_keys = [k for k in keys if "embed" not in k and "lm_head" not in k]
    out = {}
    for k in keys:
        if k not in tv_keys:
            out[k] = P[k].clone()
            continue
        base = P.get(k, device=dev, dtype=torch.float32)
        tvs = [w.get(k, device=dev, dtype=torch.float32) - base for w in W]
        mtl = sum(tvs)
        votes = torch.zeros(base.shape, dtype=torch.int16, device=dev)
        for i, tv in enumerate(tvs):
            votes += (tv.abs() > (mtl - tv).abs() * LAMDAS[i]).to(torch.int16)
        merged_tv = mtl * (votes >= K_AGREE) * SCALING_COEF
        out[k] = (base + merged_tv).to("cpu", dtype=P[k].dtype)
    return out
"""

OPS = [
    {"op": "replace", "file": _FILE, "start_line": 332, "end_line": 347, "content": _CONTENT},
]
