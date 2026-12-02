"""fisher for llm-model-merge-lineage.

Fisher-weighted averaging (Matena & Raffel, NeurIPS 2022, arXiv:2111.09832) as MergeBench
runs it: per specialist, the diagonal empirical Fisher of the 'hard' last-token objective
(NLL of the arg-max next token at the final position; fisher_utils.FisherTrainer) averaged
over its own domain's data, then theta = sum_i c F_i theta_i / sum_i c F_i (+1e-10) with
c = 1 (scripts/merge.sh '--model_coeff 1') on every non-embedding tensor; the parent's
embeddings are kept.  Port of merging_methods/fisher.py.  DEVIATES: MergeBench gathers the
gradients inside an SFT Trainer loop that also takes optimiser steps (lr 1e-5); here the
specialist stays fixed while its Fisher is accumulated.  Data: the calibration split
(80% of the 1000 pairs per domain after dropping eval-overlapping
rows; MergeBench uses all 1000), MergeBench's formatting, max length 2048, batch 1.

Replaces the editable merge() region (lines 332-347) of edits/custom_template.py.
"""
_FILE = "mergekit/merge_lab.py"

_CONTENT = """\
def merge(lineage, ctx):
    COEFF, MAXLEN = 1.0, 2048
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
    num, den = {}, {}
    for e, d in zip(experts, lineage.domains):
        model = ctx.build_model(e, trainable=True)
        named = {n: p for n, p in model.named_parameters() if n in tv_keys}
        fis = {n: torch.zeros(p.shape, dtype=torch.float32, device=dev) for n, p in named.items()}
        exs = ctx.calibration_examples(d)
        for ex in exs:
            logits, _ = ctx.forward(model, [fmt(ex)], max_length=MAXLEN, grad=True)
            last = logits[:, -1, :].float()
            loss = torch.nn.functional.nll_loss(torch.log_softmax(last, -1), last.argmax(-1))
            model.zero_grad(set_to_none=True)
            loss.backward()
            for n, p in named.items():
                if p.grad is not None:
                    fis[n] += p.grad.float() ** 2
        for n in named:
            f = fis[n] / len(exs) + 1e-10
            th = lineage.nodes[e].weights.get(n, device=dev, dtype=torch.float32)
            num[n] = num.get(n, 0) + COEFF * f * th
            den[n] = den.get(n, 0) + COEFF * f
        del model, fis, named
    out = {}
    for k in keys:
        if k in num:
            out[k] = (num[k] / den[k]).to("cpu", dtype=P[k].dtype)
        elif k in tv_keys:
            out[k] = (sum(w.get(k, device=dev, dtype=torch.float32) for w in W) / len(W)).to("cpu", dtype=P[k].dtype)
        else:
            out[k] = P[k].clone()
    return out
"""

OPS = [
    {"op": "replace", "file": _FILE, "start_line": 332, "end_line": 347, "content": _CONTENT},
]
