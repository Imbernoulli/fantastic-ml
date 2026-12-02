"""doge_ta for llm-model-merge-lineage.

DOGE TA (Wei et al., ICML 2025, arXiv:2501.01230), the data-free variant.  The authors' code
(WalkerWorldPeace/DOGE@ca0a0a10 DOGE_TA.py) targets CLIP; this is that procedure on an LLM's
block weight matrices: lambda_i^l = eta / ||tau_i^l|| with eta = 0.15, the paper's global
magnitude for language tasks (sec. 5.1 and App. B: 0.07 for vision tasks, 0.15 for NLP
tasks, set so that the mean lambda is close to 0.3; the released config carries the vision
value); a shared subspace per matrix from the top
int(r/N) left singular vectors of every task matrix, re-decomposed, P = U[:, :int(r/6)] U^T; one
delta per matrix shared by all tasks, zero-init, ONE Adam(lr 1e-4) over all deltas, 400 steps per
matrix on the task-vector loss with the gradient projected off P; global top-30% magnitude mask
per task vector; merged = sum_i lambda_i^l ((tau_i + delta) * mask_i).  Other tensors keep the
parent's value.  DEVIATES only in being an LLM application of the CLIP code.

Replaces the editable merge() region (lines 332-347) of edits/custom_template.py.
"""
_FILE = "mergekit/merge_lab.py"

_CONTENT = """\
def merge(lineage, ctx):
    SUBSPACE, K, LAMDA, ITERS, LR = 6, 0.3, 0.15, 400, 1e-4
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
    def tv(i, k):
        return W[i].get(k, device=dev, dtype=torch.float32) - P.get(k, device=dev, dtype=torch.float32)

    n = len(W)
    lam = {k: torch.stack([LAMDA / tv(i, k).norm() for i in range(n)]) for k in mats}
    deltas = {k: torch.nn.Parameter(torch.zeros(P[k].shape, device=dev)) for k in mats}
    opt = torch.optim.Adam(list(deltas.values()), lr=LR)
    for k in mats:
        vecs = torch.stack([tv(i, k) for i in range(n)])
        with torch.no_grad():
            r = min(vecs.shape[1:]) // n
            us = [torch.linalg.svd(v, full_matrices=False)[0][:, :r] for v in vecs]
            uu = torch.linalg.svd(torch.cat(us, 1), full_matrices=False)[0]
            m = min(vecs.shape[1:]) // SUBSPACE
            proj = uu[:, :m] @ uu[:, :m].t()
        lk = lam[k].view(-1, 1, 1)
        for _ in range(ITERS):
            opt.zero_grad()
            s_v = (vecs * lk).sum(0)
            s_d = (deltas[k].unsqueeze(0) * lk).sum(0)
            loss = sum((-v * s_v - v * s_d + v * v).sum(dim=1).pow(2).sum() for v in vecs)
            loss.backward()
            g = deltas[k].grad
            g.sub_(proj @ g)
            opt.step()
            deltas[k].grad = None
        del vecs, proj

    def kth_smallest(bits, kk):
        lo, hi = 0, int(bits.max())
        while lo < hi:
            mid = (lo + hi) // 2
            cnt = 0
            for c in bits.split(1 << 28):
                cnt += int((c <= mid).sum())
            if cnt >= kk:
                hi = mid
            else:
                lo = mid + 1
        return torch.tensor([lo], dtype=torch.int32).view(torch.float32).item()

    thr = []
    for i in range(n):
        bits = torch.cat([tv(i, k).abs().reshape(-1) for k in sorted(mats)]).view(torch.int32)
        d = bits.numel()
        thr.append(kth_smallest(bits, d - int(d * K)))
        del bits
    out = {k: P[k].clone() for k in keys}
    for k in mats:
        acc = torch.zeros(P[k].shape, device=dev)
        for i in range(n):
            t = tv(i, k)
            acc += lam[k][i] * ((t + deltas[k].detach()) * (t.abs() >= thr[i]))
        out[k] = (P.get(k, device=dev, dtype=torch.float32) + acc).to("cpu", dtype=P[k].dtype)
    return out
"""

OPS = [
    {"op": "replace", "file": _FILE, "start_line": 332, "end_line": 347, "content": _CONTENT},
]
