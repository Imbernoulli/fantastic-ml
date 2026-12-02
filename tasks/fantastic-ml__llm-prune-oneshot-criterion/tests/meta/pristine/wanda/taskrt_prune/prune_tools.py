"""Optional helpers for `custom_pruner.py`. FIXED CODE (read-only context).

Nothing here is called unless a pruner calls it. Import what you need:

    Import dense_lm_gradients from the pruning package's prune_tools module.

dense_lm_gradients(model, batches, device, ...)
    Per-linear gradient statistics of the DENSE model's language-modelling loss
    on the calibration windows, computed without holding the model on the GPU:
    a forward pass block by block (block inputs checkpointed on the CPU every
    ~sqrt(L) blocks), the loss at the head, then a backward pass block by block
    in reverse, re-computing each segment's inputs from its checkpoint. For each
    calibration window b, g_b = d CE_b / d W, where CE_b is the mean next-token
    cross-entropy over window b (the loss `model(ids, labels=ids)` reports), the
    model in eval mode and in the dtype it was loaded in. Returned per linear,
    keyed "decoder.<block>.<name>", on the CPU:

        reduce="l2"   sqrt(sum_b (scale * g_b)^2)
        reduce="l1"   sum_b |scale * g_b|
        reduce="sum"  sum_b scale * g_b

    accumulated in float32 and stored as `out_dtype`. The defaults (l2,
    scale 100, float16) are editable call arguments; with `reduce` a tuple
    the result is
    {reduce: {name: tensor}}.

The block-level helpers (`block_statistics`, `run_block`) live in `pipeline.py`
and are bound to each block on the context `prune_block` receives
(`ctx.collect`, `ctx.run`).
"""

import math

import torch
import torch.nn.functional as F

from . import modelio
from .pipeline import collect_block_inputs


def _head_modules(model):
    """The modules between the last decoder block and the logits."""
    if modelio._is_llama(model):
        return [model.model.norm, model.lm_head]
    dec = model.model.decoder
    mods = []
    if getattr(dec, "final_layer_norm", None) is not None:
        mods.append(dec.final_layer_norm)
    if getattr(dec, "project_out", None) is not None:
        mods.append(dec.project_out)
    mods.append(model.lm_head)
    return mods


@torch.no_grad()
def dense_lm_gradients(model, batches, device, *, reduce="l2", scale=100.0,
                       out_dtype=torch.float16, inputs=None, kwargs=None,
                       names=None, progress=True):
    reduces = (reduce,) if isinstance(reduce, str) else tuple(reduce)
    for r in reduces:
        if r not in ("l2", "l1", "sum"):
            raise ValueError(f"unknown reduce {r!r}")
    if inputs is None or kwargs is None:
        inputs, kwargs = collect_block_inputs(model, batches, device)
        kwargs = {k: (v.to(device) if torch.is_tensor(v) else v)
                  for k, v in kwargs.items()}
    layers = modelio.decoder_layers(model)
    L = len(layers)
    k = max(1, int(math.ceil(math.sqrt(L))))
    N = inputs.shape[0]

    def fwd(l, x):
        layer = layers[l].to(device)
        y = torch.empty_like(x)
        for j in range(N):
            y[j] = layer(x[j].unsqueeze(0).to(device), **kwargs)[0].to("cpu")
        layers[l] = layer.cpu()
        return y

    # Forward, checkpointing every k-th block input.
    ckpt = {}
    x = inputs
    for l in range(L):
        if l % k == 0:
            ckpt[l] = x if l == 0 else x.clone()
        x = fwd(l, x)

    # Loss at the head; G = d CE_b / d (last block output), per window.
    head = _head_modules(model)
    for m in head:
        m.to(device)
    G = torch.empty_like(x)
    with torch.enable_grad():
        for j in range(N):
            h = x[j].unsqueeze(0).to(device).requires_grad_(True)
            z = h
            for m in head:
                z = m(z)
            ids = batches[j].to(device).reshape(1, -1)
            loss = F.cross_entropy(z[0, :-1, :].float(), ids[0, 1:])
            G[j] = torch.autograd.grad(loss, h)[0][0].to("cpu")
    for m in head:
        m.to("cpu")
    del x

    out = {r: {} for r in reduces}
    for seg_start in reversed(range(0, L, k)):
        seg = list(range(seg_start, min(seg_start + k, L)))
        xs = {seg_start: ckpt.pop(seg_start)}
        for l in seg[:-1]:
            xs[l + 1] = fwd(l, xs[l])
        for l in reversed(seg):
            layer = layers[l].to(device)
            lins = modelio.find_target_linears(layer)
            lnames = [n for n in lins if names is None or f"decoder.{l}.{n}" in names]
            params = [lins[n].weight for n in lnames]
            acc = {r: {n: torch.zeros_like(lins[n].weight, dtype=torch.float32)
                       for n in lnames} for r in reduces}
            G_in = torch.empty_like(G) if l > 0 else None
            with torch.enable_grad():
                for j in range(N):
                    xin = xs[l][j].unsqueeze(0).to(device).requires_grad_(l > 0)
                    y = layer(xin, **kwargs)[0]
                    wrt = ([xin] if l > 0 else []) + params
                    grads = torch.autograd.grad(
                        y, wrt, grad_outputs=G[j].unsqueeze(0).to(device, y.dtype))
                    if l > 0:
                        G_in[j] = grads[0][0].to("cpu")
                        grads = grads[1:]
                    for n, g in zip(lnames, grads):
                        g = g.detach().to(torch.float32) * scale
                        for r in reduces:
                            if r == "l2":
                                acc[r][n] += g ** 2
                            elif r == "l1":
                                acc[r][n] += g.abs()
                            else:
                                acc[r][n] += g
                    del grads, y, xin
            for r in reduces:
                for n in lnames:
                    a = acc[r][n]
                    if r == "l2":
                        a = torch.sqrt(a)
                    out[r][f"decoder.{l}.{n}"] = a.to(out_dtype).to("cpu")
            del acc
            layers[l] = layer.cpu()
            del layer, xs[l]
            if G_in is not None:
                G = G_in
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            if progress:
                print(f"TRAIN_METRICS pass=gradients block={l}", flush=True)
    return out[reduces[0]] if isinstance(reduce, str) else out
