"""AWQ -- Lin, Tang, Tang, Yang, Chen, Wang, Xiao, Dang, Gan, Han, "AWQ: Activation-aware
Weight Quantization for LLM Compression and Acceleration", MLSys 2024 (arXiv:2306.00978).

Run through llm-compressor's AWQModifier (llm-compressor 0.14.0.1,
src/llmcompressor/modifiers/transform/awq) exactly as its own example recipe
(examples/awq/llama_example.py): AWQModifier(duo_scaling="both") followed by
round-to-nearest QuantizationModifier in the fixed scheme, 256 calibration samples of
open-perfectblend train[:512] (chat template), max sequence length 512. The library's
built-in smoothing mappings are used (Llama: input_layernorm -> q/k/v, v_proj -> o_proj,
post_attention_layernorm -> gate/up, up_proj -> down_proj; the Gated DeltaNet hybrid:
its registered hybrid-attention mappings). The smoothing scales are folded into the
norms / producing layers, i.e. a function-preserving change of BF16-side tensors, so the
smoothed dense weights are saved as the transformed weights before rounding.

Weight clipping (AWQ Sec. 3.2; mit-han-lab/llm-awq awq/quantize/auto_clip.py), which
llm-compressor's AWQModifier does not implement, is ported here and applied after the
smoothing, as llm-awq does: for every quantized Linear except the query/key projections
(llm-awq skips q/k "due to qk bmm"; the Gated DeltaNet's fused in_proj_qkv is skipped for
the same reason, as llm-awq skips fused Wqkv), each group's clipping range is searched over
max_val = (1 - i/20) * max|w| for i = 0..9 (n_grid 20, max_shrink 0.5), minimising the mean
squared error of the group's partial output on 512 calibration tokens (every
(N // 512)-th token of the smoothed model's inputs to that layer, as llm-awq subsamples them),
with the format's own symmetric grid. The best range becomes the group scale
(max_val / ((qmax - qmin) / 2)); the export clamps the codes to the grid, which is llm-awq's
clamp of the weights followed by min-max quantization.
"""
import random

import torch
from datasets import Dataset
from compressed_tensors.quantization import disable_quantization
from llmcompressor import oneshot
from llmcompressor.modifiers.quantization import QuantizationModifier
from llmcompressor.modifiers.transform.awq import AWQModifier

import calib
import ptq_io

SCHEME = {"w3a16": "W3A16", "w4a8": "W4AFP8"}
N_SAMPLES, SEQ_LEN = 256, 512
N_GRID, MAX_SHRINK, N_SAMPLE_TOKEN = 20, 0.5, 512
NO_CLIP = ("q_proj", "k_proj", "in_proj_qkv")


def hf_target_regex(ctx):
    return "re:" + ctx.model.target_regex.replace(r"model\.language_model\.", r"model\.")


def run_ptq(ctx):
    tok = ctx.load_tokenizer()
    texts = calib.texts_from(ctx, "perfectblend", tok)
    random.Random(42).shuffle(texts)
    ids = [tok(t, add_special_tokens=False, truncation=True, max_length=SEQ_LEN)["input_ids"]
           for t in texts[:N_SAMPLES]]
    ds = Dataset.from_dict({"input_ids": ids, "attention_mask": [[1] * len(x) for x in ids]})
    model = ctx.load_model()
    recipe = [
        AWQModifier(duo_scaling="both"),
        QuantizationModifier(targets=[hf_target_regex(ctx)], scheme=SCHEME[ctx.fmt.name], ignore=["lm_head"]),
    ]
    oneshot(model=model, processor=tok, dataset=ds, recipe=recipe, max_seq_length=SEQ_LEN,
            num_calibration_samples=N_SAMPLES, shuffle_calibration_samples=False)
    ctx.log(f"AWQ smoothing + min-max scales done, {ctx.time_left():.0f}s left")
    # RTN leaves the smoothed weights dense: they are the transformed weights
    ptq_io.save_transformed_from_model(ctx, model)
    n = auto_clip(ctx, model, ids)
    ctx.log(f"AWQ clipping search on {n} layers done, {ctx.time_left():.0f}s left")
    ptq_io.export_from_model(ctx, model)


@torch.no_grad()
def clip_scales(w, x, fmt, oc_batch=256):
    """llm-awq auto_clip_layer on the format's symmetric grid: w [oc, ic], x [n_tok, ic] ->
    best per-group max_val [oc, n_group]."""
    g = fmt.group_size
    half = (fmt.qmax - fmt.qmin) / 2.0
    x = x.float().reshape(1, x.shape[0], -1, g)
    w = w.float().reshape(w.shape[0], 1, -1, g)
    out = []
    for b in range(0, w.shape[0], oc_batch):
        wb = w[b:b + oc_batch]
        org_max = wb.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8)
        best = org_max.clone()
        min_err = torch.full_like(org_max, float("inf"))
        org_out = (x * wb).sum(dim=-1)
        for i in range(int(MAX_SHRINK * N_GRID)):
            mv = org_max * (1 - i / N_GRID)
            s = mv / half
            q = torch.clamp(torch.round(torch.clamp(wb, -mv, mv) / s), fmt.qmin, fmt.qmax) * s
            err = ((x * q).sum(dim=-1) - org_out).pow(2).mean(dim=1).view(min_err.shape)
            upd = err < min_err
            min_err[upd] = err[upd]
            best[upd] = mv[upd]
        out.append(best.squeeze(1).squeeze(-1))
    return torch.cat(out, 0)


@torch.no_grad()
def auto_clip(ctx, model, ids):
    """Capture every quantized Linear's input on the calibration set (the smoothed, unquantized
    model), subsampled to N_SAMPLE_TOKEN tokens, and set its group scales from clip_scales."""
    dev = ctx.device
    model.apply(disable_quantization)
    model.to(dev)
    mods = dict(model.named_modules())
    names = [ctx.to_hf(t) for t in ctx.targets if not any(k in t for k in NO_CLIP)]
    total = sum(len(x) for x in ids)
    stride = max(1, total // N_SAMPLE_TOKEN)
    feats = {n: [] for n in names}
    pos = {"off": 0}

    def hook(name):
        def h(_m, inp):
            x = inp[0].reshape(-1, inp[0].shape[-1])
            off = pos["off"]
            first = (-off) % stride
            feats[name].append(x[first::stride].detach().to("cpu", torch.bfloat16))
        return h

    hs = [mods[n].register_forward_pre_hook(hook(n)) for n in names]
    for x in ids:
        model(input_ids=torch.tensor([x], device=dev))
        pos["off"] += len(x)
    for h in hs:
        h.remove()
    for n in names:
        lin = mods[n]
        xin = torch.cat(feats.pop(n), 0).to(dev)
        mv = clip_scales(lin.weight.to(dev), xin, ctx.fmt)
        s = (mv / ((ctx.fmt.qmax - ctx.fmt.qmin) / 2.0)).to(lin.weight_scale.dtype)
        lin.weight_scale.data.copy_(s.reshape(lin.weight_scale.shape).to(lin.weight_scale.device))
    model.cpu()
    torch.cuda.empty_cache()
    return len(names)
