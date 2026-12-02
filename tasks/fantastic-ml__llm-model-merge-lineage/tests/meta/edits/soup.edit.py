"""soup for llm-model-merge-lineage.

Model soup (Wortsman et al., ICML 2022, arXiv:2203.05482) as MergeBench runs it:
TaskArithmetic with scaling 0.2 over the five specialists (scripts/merge.sh line 2),
i.e. the element-wise mean of the specialists on every non-embedding parameter,
with the parent's embeddings.  Port of MergeBench merging_methods/task_arithmetic.py.

Replaces the editable merge() region (lines 332-347) of edits/custom_template.py.
"""
_FILE = "mergekit/merge_lab.py"

_CONTENT = """\
def merge(lineage, ctx):
    SCALING_COEF = 0.2
    # task vectors tau_i = theta_i - theta_parent over every parameter whose name does
    # not contain "embed" (select_trainable_params); the merged model keeps the
    # parent's token embeddings (vector_to_state_dict skips embed / lm_head).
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
        tv = sum(w.get(k, device=dev, dtype=torch.float32) - base for w in W)
        out[k] = (base + SCALING_COEF * tv).to("cpu", dtype=P[k].dtype)
    return out
"""

OPS = [
    {"op": "replace", "file": _FILE, "start_line": 332, "end_line": 347, "content": _CONTENT},
]
