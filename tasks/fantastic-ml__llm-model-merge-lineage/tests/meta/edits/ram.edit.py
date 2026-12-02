"""ram for llm-model-merge-lineage.

RAM, Reinforced Agent Merging (Yuan et al., 2026, arXiv:2601.13572), the variant without
rescaling (r = 0; sec. 4.1, Eq. 1 and Eq. 7): per coordinate, a specialist's update counts
as active when |tau| > 1e-5; a coordinate updated by two or more specialists takes the mean
of the active updates, a coordinate updated by exactly one keeps that update at full
magnitude, an untouched coordinate keeps the parent's value.  Same law as the authors'
`agentic_reinforcement_merge` (xiangchi-yuan/mrl@7c2df061 ram-main.py:226-255) and as
MergeKit's `ram`.  Task vectors are taken from the pool's parent over the non-embedding
parameters, as for the other weight-space methods here; the authors' script merges every
tensor.

Replaces the editable merge() region (lines 332-347) of edits/custom_template.py.
"""
_FILE = "mergekit/merge_lab.py"

_CONTENT = """\
def merge(lineage, ctx):
    EPS = 1e-5
    # task vectors tau_i = theta_i - theta_parent over every parameter whose name does
    # not contain "embed"; the merged model keeps the parent's token embeddings.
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
        acc = torch.zeros_like(base)
        cnt = torch.zeros_like(base)
        for w in W:
            t = w.get(k, device=dev, dtype=torch.float32) - base
            m = (t.abs() > EPS).to(t.dtype)       # active update of this specialist
            acc += t * m
            cnt += m
        # shared coordinates (cnt >= 2): mean of the active updates; unique ones
        # (cnt == 1): the single update, unscaled; untouched ones: the parent's value
        out[k] = (base + acc / cnt.clamp(min=1.0)).to("cpu", dtype=P[k].dtype)
    return out
"""

OPS = [
    {"op": "replace", "file": _FILE, "start_line": 332, "end_line": 347, "content": _CONTENT},
]
