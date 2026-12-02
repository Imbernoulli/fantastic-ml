"""adamerging for llm-model-merge-lineage.

AdaMerging, layer-wise (Yang et al., ICLR 2024, arXiv:2310.02575), adapted to LLMs:
merged = parent + sum_i lambda_{l,i} tau_i with one coefficient per (transformer block, task)
plus one per task for the remaining non-embedding tensors, init 0.3 (the paper's prior), Adam
lr 1e-3, 500 steps, coefficients clamped to [0, 1]; the objective is the authors' entropy
minimisation, here the mean entropy of the next-token distribution over the prompt tokens of
UNLABELLED calibration prompts (one per domain per step, 512 tokens max).  NO-REFERENCE for
LLMs: the authors' code (EnnengYang/AdaMerging) is image classification, where the entropy is
over class logits of test images; MergeBench does not include AdaMerging.

Replaces the editable merge() region (lines 332-347) of edits/custom_template.py.
"""
_FILE = "mergekit/merge_lab.py"

_CONTENT = """\
def merge(lineage, ctx):
    STEPS, LR, INIT, MAXLEN = 500, 1e-3, 0.3, 512
    import random
    # task vectors over every parameter whose name has no "embed"; the parent's embeddings
    # are kept.
    experts = [lineage.labels(role="expert", domain=d)[0] for d in lineage.domains]
    P = lineage.nodes[lineage.target].weights
    W = [lineage.nodes[e].weights for e in experts]
    dev = ctx.device
    keys = sorted(P.keys())
    tv_keys = [k for k in keys if "embed" not in k and "lm_head" not in k]
    torch.manual_seed(ctx.seed)
    rng = random.Random(ctx.seed)
    model = ctx.build_model(lineage.target)
    n = len(W)
    nblk = 1 + max(int(k.split(".")[2]) for k in tv_keys if k.startswith("model.layers."))
    def grp(k):
        return int(k.split(".")[2]) if k.startswith("model.layers.") else nblk
    lam = torch.nn.Parameter(torch.full((nblk + 1, n), INIT, device=dev))
    base = {k: P.get(k, device=dev) for k in keys}
    tvs = {k: torch.stack([w.get(k, device=dev) - base[k] for w in W]) for k in tv_keys}
    prompts = {d: [ctx.format_example(e)[0] for e in ctx.calibration_examples(d)] for d in lineage.domains}
    opt = torch.optim.Adam([lam], lr=LR)
    def params():
        p = dict(base)
        for k in tv_keys:
            c = lam[grp(k)].to(tvs[k].dtype).view(-1, *([1] * (tvs[k].dim() - 1)))
            p[k] = base[k] + (c * tvs[k]).sum(0)
        return p
    tok = ctx.tokenizer
    for step in range(STEPS):
        batch = [rng.choice(prompts[d]) for d in lineage.domains]
        enc = tok(batch, return_tensors="pt", padding=True, truncation=True, max_length=MAXLEN).to(dev)
        logits = torch.func.functional_call(model, params(), (enc["input_ids"],), {"attention_mask": enc["attention_mask"]}).logits.float()
        lp = torch.log_softmax(logits, -1)
        ent = -(lp.exp() * lp).sum(-1)
        loss = (ent * enc["attention_mask"]).sum() / enc["attention_mask"].sum()
        opt.zero_grad()
        loss.backward()
        opt.step()
        with torch.no_grad():
            lam.clamp_(0.0, 1.0)
    with torch.no_grad():
        p = params()
    return {k: p[k].detach().to("cpu", dtype=P[k].dtype) for k in keys}
"""

OPS = [
    {"op": "replace", "file": _FILE, "start_line": 332, "end_line": 347, "content": _CONTENT},
]
