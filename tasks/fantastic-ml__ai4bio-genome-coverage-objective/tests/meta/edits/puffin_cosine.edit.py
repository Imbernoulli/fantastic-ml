"""puffin_cosine: the Puffin reference objective with a modified training recipe.

The objective is the puffin arm unchanged (Puffin's KL-on-normalised-profile loss + 1e-3 pseudo-Poisson
term, select = validation KL; every line of the inserted region equals edits/recipes/puffin.objective.txt,
which edits/puffin.edit.py inserts, except its final return line). The only difference is the optional
trainer "recipe" the objective returns:

    recipe = {"schedule": "cosine", "warmup_frac": 0.05, "lr": 2e-3, "batch": 64,
              "max_epochs": 40, "patience": 40}

= linear warm-up over 5% of the steps then cosine decay to 0 by epoch 40 (default: ReduceLROnPlateau),
peak lr 2e-3 (default 1e-3), batch 64 (= default), at most 40 epochs (default 50) and patience 40, i.e.
no early stop before the cosine ends (default 10). The recipe is not part of Puffin; the citation is
the base arm's.
"""

_START, _END = 52, 101   # the editable region of bpnet-lite/coverage_train.py (= recipes/compose.region_lines("bpnet"))

_REGION = '''\
def make_objective(data, kit):
    """Puffin profile-shape objective (see the provenance block below)."""
    import math

    import torch

    # ------------------------------------------------------------------------
    # Objective: Puffin (Dudnyk, Cai, Shi, Xu & Zhou, Science 384:eadj0116, 2024;
    # training code jzhoulab/puffin_manuscript@5a638526 train/train_puffin_stage1.py
    # lines 232-297, the same data terms in stages 2-3). The main term is a KL
    # divergence between the target and predicted signals, each normalised to sum
    # to 1 over the window per channel (strand), which "is sensitive to the shape
    # but not the magnitude"; an auxiliary pseudo-Poisson term weighted 1e-3 ties the
    # magnitude:
    #   KL(pred, target) = t_n * (log(t_n + 1e-10) - log(p_n + 1e-10)),
    #     x_n = (x + 1e-10) / sum_window(x + 1e-10), averaged over batch x channels x
    #     positions;
    #   loss = KL + 1e-3 * PseudoPoissonKL(pred / ln 10, target).
    # Puffin's output is the ln(count + 1) signal (puffin/README: "can be interpreted
    # as ln(count-scale signal+1)") and its target the log10(x + 1) signal; here the
    # predicted ln-signal is ln(1 + rate) of the fixed model's per-base count and the
    # target is log10(1 + y). Puffin trains on windows centred on TSSs only, so only
    # peak examples carry the loss.
    # Model selection as Puffin (train_puffin_stage1.py lines 304-332): the
    # checkpoint with the lowest validation KL term alone (loss0, without the
    # pseudo-Poisson term) is kept (`select`).
    # Not ported: the L1 / smoothness penalties on Puffin's motif and effect layers
    # (they act on Puffin's own interpretable architecture, which is not used here),
    # the three-stage motif pruning, and AdamW lr 5e-4 (the trainer is fixed here).
    # ------------------------------------------------------------------------
    ln10 = math.log(10.0)

    def norm(x):
        x = x + 1e-10
        return x / x.sum(-1, keepdim=True)

    def terms(logits, logcounts, y):
        pred = torch.log1p(kit.rates(logits, logcounts))               # ln(1 + rate)
        tgt = torch.log1p(y) / ln10                                    # log10(1 + y)
        tn, pn = norm(tgt), norm(pred)
        kl = (tn * (torch.log(tn + 1e-10) - torch.log(pn + 1e-10))).mean()
        p10 = pred / ln10
        ppkl = (tgt * torch.log((tgt + 1e-10) / (p10 + 1e-10)) + p10 - tgt).mean()
        return kl, ppkl

    def loss(logits, logcounts, y, labels, progress):
        pk = labels == 1
        if not bool(pk.any()):
            return logits.sum() * 0.0
        kl, ppkl = terms(logits[pk], logcounts[pk], y[pk])
        return kl + 1e-3 * ppkl

    def select(logits, logcounts, y, labels):
        pk = labels == 1
        return terms(logits[pk], logcounts[pk], y[pk])[0]

    # Training recipe (not part of Puffin): warm-up + cosine schedule, lr 2e-3, at most 40 epochs,
    # patience 40.
    recipe = {"schedule": "cosine", "warmup_frac": 0.05, "lr": 2e-3, "batch": 64,
              "max_epochs": 40, "patience": 40}
    return {"loss": loss, "select": select, "recipe": recipe}
'''

OPS = [
    {
        "op": "replace",
        "file": "bpnet-lite/coverage_train.py",
        "start_line": _START,
        "end_line": _END,
        "content": _REGION,
    },
]
