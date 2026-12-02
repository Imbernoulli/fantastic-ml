"""QuaRot + GPTQ -- Ashkboos, Mohtashami, Croci, Li, Cameron, Jaggi, Alistarh, Hoefler,
Hensman, "QuaRot: Outlier-Free 4-Bit Inference in Rotated LLMs", NeurIPS 2024
(arXiv:2404.00456; code spcl/QuaRot, quarot/rotation_utils.py + quarot/gptq_utils.py).

Only the rotations that fold into the weights offline are applied, since the serving
kernel is fixed (no online Hadamard): QuaRot's fuse_layer_norms, then R1 -- one random
Hadamard Q (H . diag(+-1) / sqrt(d), d = hidden size) on the residual stream: embeddings
E Q, every reader of the residual W Q (q/k/v or the GDN in_proj_*; gate/up; LM head after
fusing the final norm), every writer Q^T W (o_proj / out_proj; down_proj) -- and, where
it is function-preserving, R2: a head-dim Hadamard on v_proj's outputs and o_proj's inputs
(rotate_ov_proj). The Gated DeltaNet hybrid gets R1 only: its full-attention output gate
and its GDN gated output norm act elementwise per head, so a per-head rotation of V/O
does not commute with them. Rotations are computed in float64 and stored in BF16
(QuaRot does the same in float64 -> fp16).

Then GPTQ on the rotated model. QuaRot's own GPTQ step (paper Sec. 5 "Setup") uses 128
WikiText-2 windows of 2048 tokens and a squared-error clipping search; the paper compares
QuaRot-GPTQ with GPTQ under one calibration set (its weight-only table). For this task, the
approved comparison fixes the GPTQ arm's step in all three arms: 512 open-perfectblend
conversations rendered with the model's chat template, truncated at 2048 tokens, activation
ordering "static", dampening 0.01, and the fixed symmetric min-max group-scale scheme. The
rotation is therefore the comparison factor.
Reasoning models are sensitive to the GPTQ calibration domain (Liu et al., COLM 2025,
arXiv:2504.04823, Table 2), and plain-text windows carry neither the chat template nor a
beginning-of-sequence token. Run through llm-compressor's GPTQModifier, group 128,
symmetric, in the fixed scheme.
"""
import math
import random

import torch
from datasets import Dataset
from llmcompressor import oneshot
from llmcompressor.modifiers.gptq import GPTQModifier

import calib
import ptq_io

N_SAMPLES, SEQ_LEN, SEED = 512, 2048, 0


def hf_target_regex(ctx):
    return "re:" + ctx.model.target_regex.replace(r"model\.language_model\.", r"model\.")


def hadamard(n, device):
    assert n & (n - 1) == 0, "power-of-two size"
    h = torch.ones(1, 1, dtype=torch.float64, device=device)
    while h.shape[0] < n:
        h = torch.cat([torch.cat([h, h], 1), torch.cat([h, -h], 1)], 0)
    return h / math.sqrt(n)


def random_hadamard(n, seed, device):
    g = torch.Generator().manual_seed(seed)
    s = (torch.randint(0, 2, (n,), generator=g) * 2 - 1).to(torch.float64).to(device)
    return hadamard(n, device) * s[None, :]          # H diag(s) / sqrt(n), orthogonal


@torch.no_grad()
def _mul_right(lin, Q, dev):          # W <- W Q   (rotate a reader's input)
    w = lin.weight.data
    lin.weight.data = (w.to(dev, torch.float64) @ Q).to(w.dtype).cpu()


@torch.no_grad()
def _mul_left(lin, Q, dev):           # W <- Q^T W (rotate a writer's output)
    w = lin.weight.data
    lin.weight.data = (Q.T @ w.to(dev, torch.float64)).to(w.dtype).cpu()


@torch.no_grad()
def _fuse_norm(norm, linears, offset, dev):
    """Fold an RMSNorm scale into the following linears (QuaRot fuse_ln_linear)."""
    g = norm.weight.data.to(dev, torch.float64) + (1.0 if offset else 0.0)
    for lin in linears:
        w = lin.weight.data
        lin.weight.data = (w.to(dev, torch.float64) * g[None, :]).to(w.dtype).cpu()
    norm.weight.data.fill_(0.0 if offset else 1.0)


@torch.no_grad()
def rotate(ctx, model):
    dev = ctx.device
    m = model.model
    qwen = ctx.model.family == "qwen3_5"
    cfg = model.config.get_text_config() if hasattr(model.config, "get_text_config") else model.config
    d = cfg.hidden_size
    layers = m.layers
    is_gdn = lambda layer: qwen and getattr(layer, "block_type", "") == "linear_attention"  # noqa: E731
    # 1. fuse norms (Qwen3.5 RMSNorm is the offset form x * (1 + w))
    for layer in layers:
        if is_gdn(layer):
            la = layer.linear_attn
            readers = [la.in_proj_qkv, la.in_proj_z, la.in_proj_a, la.in_proj_b]
        else:
            at = layer.self_attn
            readers = [at.q_proj, at.k_proj, at.v_proj]
        _fuse_norm(layer.input_layernorm, readers, qwen, dev)
        _fuse_norm(layer.post_attention_layernorm, [layer.mlp.gate_proj, layer.mlp.up_proj], qwen, dev)
    _fuse_norm(m.norm, [model.lm_head], qwen, dev)
    # 2. R1 on the residual stream
    Q = random_hadamard(d, SEED, dev)
    e = m.embed_tokens.weight.data
    m.embed_tokens.weight.data = (e.to(dev, torch.float64) @ Q).to(e.dtype).cpu()
    _mul_right(model.lm_head, Q, dev)
    for layer in layers:
        if is_gdn(layer):
            la = layer.linear_attn
            for lin in (la.in_proj_qkv, la.in_proj_z, la.in_proj_a, la.in_proj_b):
                _mul_right(lin, Q, dev)
            _mul_left(la.out_proj, Q, dev)
        else:
            at = layer.self_attn
            for lin in (at.q_proj, at.k_proj, at.v_proj):
                _mul_right(lin, Q, dev)
            _mul_left(at.o_proj, Q, dev)
        for lin in (layer.mlp.gate_proj, layer.mlp.up_proj):
            _mul_right(lin, Q, dev)
        _mul_left(layer.mlp.down_proj, Q, dev)
    # 3. R2 (dense attention only): per-head Hadamard on V outputs / O inputs
    if not qwen:
        hd = getattr(cfg, "head_dim", None) or d // cfg.num_attention_heads
        H = hadamard(hd, dev)
        for layer in layers:
            at = layer.self_attn
            v = at.v_proj.weight.data.to(dev, torch.float64)          # [kv*hd, d]
            v = (H.T @ v.reshape(-1, hd, v.shape[1])).reshape(v.shape)
            at.v_proj.weight.data = v.to(at.v_proj.weight.dtype).cpu()
            o = at.o_proj.weight.data.to(dev, torch.float64)          # [d, heads*hd]
            o = (o.reshape(o.shape[0], -1, hd) @ H).reshape(o.shape)
            at.o_proj.weight.data = o.to(at.o_proj.weight.dtype).cpu()
    torch.cuda.empty_cache()


def chat_dataset(ctx, tok, corpus, n, seqlen, seed=42):
    texts = calib.texts_from(ctx, corpus, tok)
    random.Random(seed).shuffle(texts)
    ids = [tok(t, add_special_tokens=False, truncation=True, max_length=seqlen)["input_ids"]
           for t in texts[:n]]
    return Dataset.from_dict({"input_ids": ids, "attention_mask": [[1] * len(x) for x in ids]})


def run_ptq(ctx):
    tok = ctx.load_tokenizer()
    ds = chat_dataset(ctx, tok, "perfectblend", N_SAMPLES, SEQ_LEN)
    model = ctx.load_model()
    rotate(ctx, model)
    ctx.log("rotations fused")
    ptq_io.save_transformed_from_model(ctx, model)      # rotated dense weights, before rounding
    recipe = GPTQModifier(targets=[hf_target_regex(ctx)], scheme={"w3a16": "W3A16", "w4a8": "W4AFP8"}[ctx.fmt.name],
                          ignore=["lm_head"], dampening_frac=0.01, actorder="static")
    oneshot(model=model, processor=tok, dataset=ds, recipe=recipe, max_seq_length=SEQ_LEN,
            num_calibration_samples=N_SAMPLES, shuffle_calibration_samples=False)
    ctx.log(f"GPTQ done, {ctx.time_left():.0f}s left")
    ptq_io.export_from_model(ctx, model)
