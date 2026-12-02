"""wudi for llm-model-merge-lineage.

WUDI-Merging (Cheng et al., ICML 2025, arXiv:2503.08099), data-free.  The authors' code
(nathanielyvo/WUDI-Merging@dc3cd120 vit/wudi_main.py) exists only for ViT and RoBERTa; this is
that procedure applied to an LLM's blocks: per block weight matrix (q|k|v stacked jointly, as
the authors stack open_clip's fused in_proj; o, gate, up, down each alone) the merged task
matrix starts at the SUM of the task matrices and is optimised with Adam (lr 1e-5, weight
decay 0, 300 steps, setup_seed(0)) on sum_i ||(tau_m - tau_i) tau_i^T||_F^2 / ||tau_i||_F^2,
applied with scaling 1; every other tensor keeps the parent's value (apply_to skips it).
DEVIATES only in being an LLM application of the ViT code.

Replaces the editable merge() region (lines 332-347) of edits/custom_template.py.
"""
_FILE = "mergekit/merge_lab.py"

_CONTENT = """\
def merge(lineage, ctx):
    ITERS, LR = 300, 1e-5
    import random
    # task vectors over every parameter whose name has no "embed"; the parent's embeddings
    # are kept.
    experts = [lineage.labels(role="expert", domain=d)[0] for d in lineage.domains]
    P = lineage.nodes[lineage.target].weights
    W = [lineage.nodes[e].weights for e in experts]
    dev = ctx.device
    keys = sorted(P.keys())
    tv_keys = [k for k in keys if "embed" not in k and "lm_head" not in k]
    # 2-D weights of the transformer blocks (attention q/k/v/o, MLP gate/up/down)
    mats = [k for k in tv_keys if k.startswith("model.layers.") and k.endswith(".weight") and P[k].dim() == 2]
    torch.manual_seed(0)
    random.seed(0)
    groups, seen = [], set()
    for k in mats:
        if k in seen:
            continue
        if k.endswith("self_attn.q_proj.weight"):
            pre = k[: -len("q_proj.weight")]
            g = [pre + "q_proj.weight", pre + "k_proj.weight", pre + "v_proj.weight"]
        else:
            g = [k]
        groups.append(g)
        seen.update(g)
    out = {k: P[k].clone() for k in keys}
    for g in groups:
        base = torch.cat([P.get(k, device=dev, dtype=torch.float32) for k in g], 0)
        vecs = torch.stack([torch.cat([w.get(k, device=dev, dtype=torch.float32) for k in g], 0) - base for w in W])
        mv = torch.nn.Parameter(vecs.sum(0))
        opt = torch.optim.Adam([mv], lr=LR, weight_decay=0)
        l2 = vecs.reshape(vecs.shape[0], -1).norm(dim=-1).square()
        for _ in range(ITERS):
            inner = torch.matmul(mv.unsqueeze(0) - vecs, vecs.transpose(1, 2))
            loss = (inner.square() / l2.view(-1, 1, 1)).sum()
            opt.zero_grad()
            loss.backward()
            opt.step()
        merged = (base + mv.detach())
        off = 0
        for k in g:
            n = P[k].shape[0]
            out[k] = merged[off:off + n].to("cpu", dtype=P[k].dtype)
            off += n
        del vecs, mv, opt
    return out
"""

OPS = [
    {"op": "replace", "file": _FILE, "start_line": 332, "end_line": 347, "content": _CONTENT},
]
