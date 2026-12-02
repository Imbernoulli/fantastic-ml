"""regmean for llm-model-merge-lineage.

RegMean (Jin et al., ICLR 2023, arXiv:2212.09849) as MergeBench runs it: for every nn.Linear (lm_head
excepted) the closed form W = (sum_i G_i)^-1 sum_i G_i W_i^T with the input Gram matrices G_i of specialist i
on its OWN domain's data, off-diagonals scaled by alpha = 0.5 (scripts/merge.sh '--reduction 0.5'); pinv when
cond > 1e8; every other non-embedding tensor is the plain average of the specialists; the parent's embeddings
are kept. Port of merging_methods/regmean.py + regmean_utils.py, except that Grams and the solve run in fp32.
Data: the calibration split (80% of MergeBench's 1000 pairs per domain after dropping eval-overlapping rows;
MergeBench samples all 1000), formatted with MergeBench's formatting_prompts_func, max length 2048, one
example per forward.



Replaces the editable merge() region (lines 332-347) of edits/custom_template.py.
"""
_FILE = "mergekit/merge_lab.py"

_CONTENT = """\
def merge(lineage, ctx):
    ALPHA, MAXLEN = 0.5, 2048
    # task vectors over every parameter whose name has no "embed"; the parent's embeddings
    # are kept.
    experts = [lineage.labels(role="expert", domain=d)[0] for d in lineage.domains]
    P = lineage.nodes[lineage.target].weights
    W = [lineage.nodes[e].weights for e in experts]
    dev = ctx.device
    keys = sorted(P.keys())
    tv_keys = [k for k in keys if "embed" not in k and "lm_head" not in k]
    def fmt(ex):
        # the specialists' training prompt format (verbatim layout, incl. its indentation)
        return ("Below is an instruction that describes a task, paired with an input that provides further context. Write a response that appropriately completes the request." + chr(10)
                + "        " + chr(10) + "        ### Instruction:" + chr(10) + "        " + ex["prompt"] + chr(10)
                + "        " + chr(10) + "        ### Response:" + chr(10) + "        " + str(ex["response"]) + chr(10) + "        ")
    lin_w = [k for k in tv_keys if k.endswith(".weight") and P[k].dim() == 2]
    sum_g, sum_gw = {}, {}
    for e, d in zip(experts, lineage.domains):
        model = ctx.build_model(e)
        grams, cnt, hooks = {}, {}, []
        mods = dict(model.named_modules())
        for k in lin_w:
            name = k[: -len(".weight")]
            if name not in mods:
                continue
            def hook(mod, inp, outp, name=name):
                # Grams and the closed-form solve in fp32: a bf16 running mean stops absorbing new
                # tokens once many have been seen, and the stalled Grams degrade the merge
                x = inp[0].detach().reshape(-1, inp[0].shape[-1]).float()  # fp32 Gram
                xtx = x.t() @ x
                if name not in grams:
                    grams[name], cnt[name] = xtx / x.shape[0], x.shape[0]
                else:
                    grams[name] = (grams[name] * cnt[name] + xtx) / (cnt[name] + x.shape[0])
                    cnt[name] += x.shape[0]
            hooks.append(mods[name].register_forward_hook(hook))
        for ex in ctx.calibration_examples(d):
            ctx.forward(model, [fmt(ex)], max_length=MAXLEN)
        for h in hooks:
            h.remove()
        for name, g in grams.items():
            eye = torch.eye(g.shape[0], dtype=g.dtype, device=g.device)
            g = g * (eye * (1 - ALPHA) + ALPHA)   # reduce_non_diag: diagonal x1, off-diagonal x ALPHA
            w = lineage.nodes[e].weights.get(name + ".weight", device=dev, dtype=g.dtype)
            gw = g @ w.t()
            if name in sum_g:
                sum_g[name] += g
                sum_gw[name] += gw
            else:
                sum_g[name], sum_gw[name] = g, gw
        del model, grams
    out = {}
    for k in keys:
        name = k[: -len(".weight")] if k.endswith(".weight") else None
        if name in sum_g:
            g = sum_g[name].float()
            inv = torch.linalg.pinv(g) if (torch.linalg.cond(g) > 1e8 or bool((torch.diag(g) == 0).any())) else torch.inverse(g)
            out[k] = (inv.to(sum_gw[name].dtype) @ sum_gw[name]).t().to("cpu", dtype=P[k].dtype)
        elif k in tv_keys:
            out[k] = (sum(w.get(k, device=dev, dtype=torch.float32) for w in W) / len(W)).to("cpu", dtype=P[k].dtype)
        else:
            out[k] = P[k].clone()
    return out
"""

OPS = [
    {"op": "replace", "file": _FILE, "start_line": 332, "end_line": 347, "content": _CONTENT},
]
