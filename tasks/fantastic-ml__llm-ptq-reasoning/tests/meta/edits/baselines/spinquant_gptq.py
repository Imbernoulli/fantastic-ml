"""SpinQuant + GPTQ -- Liu, Zhao, Fedorov, Soran, Choudhary, Krishnamoorthi, Chandra, Tian,
Blankevoort, "SpinQuant: LLM Quantization with Learned Rotations", ICLR 2025
(arXiv:2405.16406; code facebookresearch/SpinQuant @ 8f47aa3f, optimize_rotation.py,
train_utils/{optimizer.py, quant_linear.py}, utils/quant_utils.py, ptq.py).

SpinQuant learns the rotations that QuaRot draws at random. The serving kernel is fixed (no
online Hadamard), so this is SpinQuant's no-online-rotation variant: R1 on the residual
stream and, where it is function-preserving, R2 per attention head on V / O, both folded
into the weights. The Gated DeltaNet hybrid gets R1 only, for the reason given in the QuaRot
baseline (its full-attention output gate and its GDN gated norm act elementwise per head).

1. Fuse the RMSNorm scales into the following linears (QuaRot fuse_layer_norms).
2. Learn R1 (hidden x hidden) and R2 (head_dim x head_dim, one per layer), initialised as
   random Hadamard matrices, with SpinQuant's Cayley SGD on the Stiefel manifold (SGDG,
   stiefel=True, momentum 0, ported verbatim below), lr 1.5, cosine schedule, no warm-up,
   batch 8 sequences of 2048 tokens (8 GPUs x 1 in 10_optimize_rotation.sh; here one GPU with
   8 accumulation steps), consecutive 2048-token blocks of WikiText-2 train. Rotations act on
   the weights and on the layer input; the rest of the network runs unchanged, which is the
   same function as the rotated network. What is quantized while the rotations are learned
   follows the paper per format:
   - W4A8 (weights and activations quantized, GPTQ afterwards): "we optimize the rotation with
     respect to the activation quantized network, where the weights remain 16-bit" (Sec. 4.1;
     Sec. 4.3.2, Table 3). Every quantized Linear sees its rotated weight in 16 bits and its
     rotated input fake-quantized to FP8 E4M3 per token with a straight-through estimator, as
     the fixed kernel does.
   - W3A16 (weight-only): no activation is quantized, so the rotation is learned against the
     weight-quantized network, the paper's weight-only setting (Table 4, row 4-16-16;
     `10_optimize_rotation.sh <model> <w_bits> 16 16`). Every quantized Linear sees its rotated
     weight fake-quantized with a straight-through estimator on the fixed grid (symmetric, group
     128, the format's bit width; scales from the MSE clipping search of `--w_clip`, norm 2.4,
     80 shrink steps, recomputed once per optimizer step), as SpinQuant's QuantizeLinear does.
3. Fold the learned rotations into the weights in float64 (embeddings, every reader W R1,
   every writer R1^T W, LM head; R2 on V outputs / O inputs), after projecting each learned
   matrix to the nearest orthogonal matrix (polar factor) so the fold is exact.
4. GPTQ on the rotated model, via llm-compressor's GPTQModifier, in the fixed scheme. The
   paper's GPTQ step uses 128 WikiText-2 windows of 2048 tokens and compares with GPTQ under
   that one calibration set. The same is done here with the GPTQ reference's own step: 512
   open-perfectblend conversations rendered with the model's chat template, truncated at 2048
   tokens, activation ordering "static", dampening 0.01 and the fixed scheme's symmetric
   min-max group scales -- so GPTQ is the quantizer in both and the two differ by the learned
   rotation only. Reasoning models are sensitive to the GPTQ calibration domain (Liu et al.,
   COLM 2025, arXiv:2504.04823, Table 2), and plain-text windows carry neither the chat
   template nor a beginning-of-sequence token.

Deviation from the paper, required by the task's rule that learned transforms take the BF16
model's own output distribution as their only target: the rotation objective is the
token-mean KL divergence from the BF16 model's next-token distribution (computed by the same
network with quantization switched off) instead of the next-token cross-entropy on the
WikiText-2 labels. Both are minimised by reproducing the full-precision model's predictions.

Recipe: the paper's own, 100 optimizer steps of 8 sequences (STEPS x ACCUM). It fits the build
budget on one GPU as published (50 to 65 s per step, about 2 h with GPTQ), so the scored recipe
and the published one are the same; the budget guard below would only shorten the cosine
schedule if a step became slower than measured.
"""
import math
import random
import time

import torch
import torch.nn.functional as F
from datasets import Dataset
from llmcompressor import oneshot
from llmcompressor.modifiers.gptq import GPTQModifier

import calib
import ptq_io

STEPS, ACCUM = 100, 8
SEQ_LEN, LR, SEED = 2048, 1.5, 0
GPTQ_SAMPLES = 512
RESERVE_S = 5400          # fold + GPTQ + export after the rotation training


def hf_target_regex(ctx):
    return "re:" + ctx.model.target_regex.replace(r"model\.language_model\.", r"model\.")


# ----------------------------------------------------------------------------- Hadamard init

def hadamard(n, device):
    assert n & (n - 1) == 0, "power-of-two size"
    h = torch.ones(1, 1, dtype=torch.float64, device=device)
    while h.shape[0] < n:
        h = torch.cat([torch.cat([h, h], 1), torch.cat([h, -h], 1)], 0)
    return h / math.sqrt(n)


def random_hadamard(n, gen, device):
    s = (torch.randint(0, 2, (n,), generator=gen) * 2 - 1).to(torch.float64).to(device)
    return s[:, None] * hadamard(n, device)          # diag(s) H, orthogonal (SpinQuant: matmul_hadU(diag(s)))


# ----------------------------------------------------------------------------- SpinQuant SGDG
# train_utils/optimizer.py (from JunLi-Galios/Optimization-on-Stiefel-Manifold-via-Cayley-Transform)

def _unit(v, eps=1e-8):
    vnorm = v.norm(p=2, dim=1, keepdim=True)
    return v / vnorm.add(eps), vnorm


def _matrix_norm_one(W):
    return torch.max(torch.sum(torch.abs(W), dim=0))


def _cayley_loop(X, W, tan_vec, t):
    Y = X + t * tan_vec
    for _ in range(5):
        Y = X + t * torch.matmul(W, 0.5 * (X + Y))
    return Y.t()


def _qr_retraction(tan_vec):
    tan_vec.t_()
    q, r = torch.linalg.qr(tan_vec)
    ph = torch.diag(r, 0).sign()
    q *= ph.expand_as(q)
    q.t_()
    return q


class SGDG(torch.optim.Optimizer):
    def __init__(self, params, lr, momentum=0):
        super().__init__(params, dict(lr=lr, momentum=momentum))

    @torch.no_grad()
    def step(self):
        for group in self.param_groups:
            momentum = group["momentum"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                unity, _ = _unit(p.data.view(p.size()[0], -1))
                if random.randint(1, 101) == 1:
                    unity = _qr_retraction(unity)
                g = p.grad.data.view(p.size()[0], -1)
                st = self.state[p]
                if "momentum_buffer" not in st:
                    st["momentum_buffer"] = torch.zeros_like(g.t())
                V = st["momentum_buffer"]
                V = momentum * V - g.t()
                MX = torch.mm(V, unity)
                XMX = torch.mm(unity, MX)
                XXMX = torch.mm(unity.t(), XMX)
                W_hat = MX - 0.5 * XXMX
                W = W_hat - W_hat.t()
                t = 0.5 * 2 / (_matrix_norm_one(W) + 1e-8)
                alpha = min(t, group["lr"])
                p_new = _cayley_loop(unity.t(), W, V, alpha)
                V_new = torch.mm(W, unity.t())
                p.data.copy_(p_new.view(p.size()))
                V.copy_(V_new)


# ----------------------------------------------------------------------------- fake quantizers

def mse_group_scales(w, qmax, group, grid=100, maxshrink=0.8, norm=2.4):
    """SpinQuant/GPTQ WeightQuantizer.find_params_weight_groupwise, sym, mse=True: [out, in/g]."""
    out_f, in_f = w.shape
    x = w.float().reshape(out_f, in_f // group, group)
    xmax = x.abs().amax(-1).clamp(min=1e-5)
    best = torch.full_like(xmax, float("inf"))
    scale = xmax / qmax
    for i in range(int(maxshrink * grid)):
        s1 = (1 - i / grid) * xmax / qmax
        q = torch.clamp(torch.round(x / s1[..., None]), -(qmax + 1), qmax) * s1[..., None]
        err = (q - x).abs_().pow_(norm).sum(-1)
        tmp = err < best
        best = torch.where(tmp, err, best)
        scale = torch.where(tmp, s1, scale)
    return scale


def ste_quant(w, scale, qmax, group):
    out_f, in_f = w.shape
    s = scale.repeat_interleave(group, dim=1).to(w.dtype)
    q = torch.clamp(torch.round(w / s), -(qmax + 1), qmax) * s
    return w + (q - w).detach()


def ste_fp8_tokens(x):
    """FP8 E4M3 dynamic per-token fake quantization (the fixed W4A8 kernel's input quantizer)."""
    fp8 = torch.float8_e4m3fn
    xf = x.float()
    s = (xf.abs().amax(-1, keepdim=True) / torch.finfo(fp8).max).clamp(min=1e-12)
    q = (xf / s).to(fp8).float() * s
    return x + (q.to(x.dtype) - x).detach()


# ----------------------------------------------------------------------------- rotation ops
# A rotation is either a full [n, n] matrix or ("block", R) = blockdiag(R, R, ...) over heads.

def _in_w(W, R):          # W R   (input side)
    if R is None:
        return W
    if isinstance(R, tuple):
        hd = R[1].shape[0]
        return (W.reshape(W.shape[0], -1, hd) @ R[1]).reshape(W.shape)
    return W @ R


def _out_w(W, R):         # R^T W (output side)
    if R is None:
        return W
    if isinstance(R, tuple):
        hd = R[1].shape[0]
        return (R[1].t() @ W.reshape(-1, hd, W.shape[1])).reshape(W.shape)
    return R.t() @ W


def _in_x(x, R):          # x R
    if R is None:
        return x
    if isinstance(R, tuple):
        hd = R[1].shape[0]
        return (x.reshape(*x.shape[:-1], -1, hd) @ R[1]).reshape(x.shape)
    return x @ R


def _out_y(y, R):         # y R^T (back to the unrotated basis)
    if R is None:
        return y
    if isinstance(R, tuple):
        hd = R[1].shape[0]
        return (y.reshape(*y.shape[:-1], -1, hd) @ R[1].t()).reshape(y.shape)
    return y @ R.t()


class RotState:
    def __init__(self):
        self.enabled = False
        self.scales = {}


def install_wrappers(ctx, model, R1, R2s, state):
    """Patch every quantized Linear: forward = rotate -> fake-quant -> rotate back."""
    fmt = ctx.fmt
    qmax, group, act = fmt.qmax, fmt.group_size, fmt.act_fp8
    wq = not act          # weight-only format: the rotation is learned against the quantized weights
    mods = dict(model.named_modules())
    plan = {}
    for name in ctx.targets:
        hf = ctx.to_hf(name)
        lin = mods[hf]
        li = int(hf.split(".layers.")[1].split(".")[0])
        leaf = hf.rsplit(".", 1)[1]
        r2 = ("block", R2s[li]) if R2s is not None else None
        if leaf in ("q_proj", "k_proj", "gate_proj", "up_proj", "in_proj_qkv", "in_proj_z"):
            rin, rout = "R1", None
        elif leaf == "v_proj":
            rin, rout = "R1", ("R2", li) if r2 is not None else None
        elif leaf == "o_proj":
            rin, rout = (("R2", li) if r2 is not None else None), "R1"
        elif leaf in ("down_proj", "out_proj"):
            rin, rout = None, "R1"
        else:
            raise ValueError(f"no rotation role for {hf}")
        plan[hf] = (rin, rout)

        def resolve(tag):
            if tag is None:
                return None
            if tag == "R1":
                return R1.weight
            return ("block", R2s[tag[1]].weight)

        def fwd(x, _lin=lin, _hf=hf, _rin=rin, _rout=rout):
            if not state.enabled:
                return F.linear(x, _lin.weight, _lin.bias)
            Rin, Rout = resolve(_rin), resolve(_rout)
            Wq = _out_w(_in_w(_lin.weight.float(), Rin), Rout).to(_lin.weight.dtype)
            if wq:
                Wq = ste_quant(Wq, state.scales[_hf], qmax, group)
            xr = _in_x(x.float(), Rin).to(x.dtype) if Rin is not None else x
            if act:
                xr = ste_fp8_tokens(xr)
            y = F.linear(xr, Wq)
            if Rout is not None:
                y = _out_y(y.float(), Rout).to(x.dtype)
            return y
        lin.forward = fwd
    return plan, mods


@torch.no_grad()
def refresh_scales(ctx, plan, mods, R1, R2s, state):
    for hf, (rin, rout) in plan.items():
        res = lambda t: None if t is None else (R1.weight if t == "R1" else ("block", R2s[t[1]].weight))  # noqa: E731
        lin = mods[hf]
        Wr = _out_w(_in_w(lin.weight.float(), res(rin)), res(rout)).to(lin.weight.dtype)
        state.scales[hf] = mse_group_scales(Wr, ctx.fmt.qmax, ctx.fmt.group_size)


class RotateModule(torch.nn.Module):
    def __init__(self, R):
        super().__init__()
        self.weight = torch.nn.Parameter(R.to(torch.float32))


# ----------------------------------------------------------------------------- norm fusion / fold

def _layers_info(ctx, model):
    qwen = ctx.model.family == "qwen3_5"
    cfg = model.config.get_text_config() if hasattr(model.config, "get_text_config") else model.config
    is_gdn = lambda layer: qwen and getattr(layer, "block_type", "") == "linear_attention"  # noqa: E731
    return qwen, cfg, is_gdn


@torch.no_grad()
def fuse_norms(ctx, model):
    qwen, cfg, is_gdn = _layers_info(ctx, model)
    m = model.model

    def fuse(norm, linears):
        g = norm.weight.data.to(torch.float64) + (1.0 if qwen else 0.0)
        for lin in linears:
            w = lin.weight.data
            lin.weight.data = (w.to(torch.float64) * g.to(w.device)[None, :]).to(w.dtype)
        norm.weight.data.fill_(0.0 if qwen else 1.0)

    for layer in m.layers:
        if is_gdn(layer):
            la = layer.linear_attn
            readers = [la.in_proj_qkv, la.in_proj_z, la.in_proj_a, la.in_proj_b]
        else:
            at = layer.self_attn
            readers = [at.q_proj, at.k_proj, at.v_proj]
        fuse(layer.input_layernorm, readers)
        fuse(layer.post_attention_layernorm, [layer.mlp.gate_proj, layer.mlp.up_proj])
    fuse(m.norm, [model.lm_head])


def polar(R):
    u, _, vh = torch.linalg.svd(R.to(torch.float64))
    return u @ vh


@torch.no_grad()
def fold(ctx, model, Q, H2s, dev):
    """Fold R1 = Q (and R2 = H2s[layer]) into the weights, in float64, results on CPU."""
    qwen, cfg, is_gdn = _layers_info(ctx, model)
    m = model.model

    def right(lin, R):
        w = lin.weight.data
        lin.weight.data = (w.to(dev, torch.float64) @ R).to(w.dtype).cpu()

    def left(lin, R):
        w = lin.weight.data
        lin.weight.data = (R.T @ w.to(dev, torch.float64)).to(w.dtype).cpu()

    e = m.embed_tokens.weight.data
    m.embed_tokens.weight.data = (e.to(dev, torch.float64) @ Q).to(e.dtype).cpu()
    right(model.lm_head, Q)
    for li, layer in enumerate(m.layers):
        if is_gdn(layer):
            la = layer.linear_attn
            for lin in (la.in_proj_qkv, la.in_proj_z, la.in_proj_a, la.in_proj_b):
                right(lin, Q)
            left(la.out_proj, Q)
        else:
            at = layer.self_attn
            for lin in (at.q_proj, at.k_proj, at.v_proj):
                right(lin, Q)
            left(at.o_proj, Q)
            if H2s is not None:
                H = H2s[li]
                hd = H.shape[0]
                v = at.v_proj.weight.data.to(dev, torch.float64)
                at.v_proj.weight.data = (H.T @ v.reshape(-1, hd, v.shape[1])).reshape(v.shape).to(
                    at.v_proj.weight.dtype).cpu()
                o = at.o_proj.weight.data.to(dev, torch.float64)
                at.o_proj.weight.data = (o.reshape(o.shape[0], -1, hd) @ H).reshape(o.shape).to(
                    at.o_proj.weight.dtype).cpu()
        for lin in (layer.mlp.gate_proj, layer.mlp.up_proj):
            right(lin, Q)
        left(layer.mlp.down_proj, Q)
    for n, p in model.named_parameters():
        if p.device.type != "cpu":
            p.data = p.data.cpu()
    torch.cuda.empty_cache()


# ----------------------------------------------------------------------------- rotation training

def wikitext_blocks(ctx, tok, n):
    """Consecutive SEQ_LEN-token blocks of WikiText-2 train, in order (CustomJsonDataset)."""
    ids = []
    for t in calib.texts_from(ctx, "wikitext2_train", tok):
        ids.extend(tok(t, add_special_tokens=False)["input_ids"])
        if len(ids) >= (n + 1) * SEQ_LEN:
            break
    nb = len(ids) // SEQ_LEN
    if nb < n:
        raise ValueError(f"only {nb} WikiText-2 blocks, need {n}")
    return torch.tensor(ids[: n * SEQ_LEN], dtype=torch.long).reshape(n, SEQ_LEN)


def learn_rotations(ctx, model, tok):
    dev = ctx.device
    steps, accum = STEPS, ACCUM
    qwen, cfg, is_gdn = _layers_info(ctx, model)
    d = cfg.hidden_size
    gen = torch.Generator().manual_seed(SEED)
    R1 = RotateModule(random_hadamard(d, gen, "cpu")).to(dev)
    R2s = None
    if not qwen:
        hd = getattr(cfg, "head_dim", None) or d // cfg.num_attention_heads
        R2s = torch.nn.ModuleList([RotateModule(random_hadamard(hd, gen, "cpu"))
                                   for _ in range(cfg.num_hidden_layers)]).to(dev)
    state = RotState()
    plan, mods = install_wrappers(ctx, model, R1, R2s, state)
    params = [R1.weight] + ([r.weight for r in R2s] if R2s is not None else [])
    opt = SGDG(params, lr=LR)
    data = wikitext_blocks(ctx, tok, steps * accum)
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.train()
    random.seed(SEED)
    t_start = time.monotonic()
    step = 0
    while step < steps:
        lr = LR * 0.5 * (1.0 + math.cos(math.pi * step / steps))     # cosine, no warm-up
        for g in opt.param_groups:
            g["lr"] = lr
        if not ctx.fmt.act_fp8:
            refresh_scales(ctx, plan, mods, R1, R2s, state)
        opt.zero_grad(set_to_none=True)
        tot = 0.0
        for k in range(accum):
            ids = data[step * accum + k][None].to(dev)
            with torch.no_grad():
                state.enabled = False
                t_logp = F.log_softmax(model(input_ids=ids).logits.float(), dim=-1)
            state.enabled = True
            s_logp = F.log_softmax(model(input_ids=ids).logits.float(), dim=-1)
            loss = (t_logp.exp() * (t_logp - s_logp)).sum(-1).mean()
            (loss / accum).backward()
            tot += float(loss) / accum
            del t_logp, s_logp, loss
        opt.step()
        step += 1
        el = time.monotonic() - t_start
        if step == 1:
            t_first = el                 # the first step also pays for kernel compilation
        if step == 1 or step % 10 == 0 or step == steps:
            ctx.log(f"spinquant step {step}/{steps} kl={tot:.5f} lr={lr:.4f} {el / step:.1f}s/step")
        if step == 5:
            per = (el - t_first) / (step - 1)
            afford = int((ctx.time_left() - RESERVE_S) / per) + step
            if afford < steps:     # budget guard (keeps the build inside ctx.deadline)
                ctx.log(f"budget guard: {steps} -> {afford} steps")
                steps = max(afford, step)
    state.enabled = False
    model.gradient_checkpointing_disable()
    model.eval()
    Q = polar(R1.weight.detach())
    H2s = [polar(r.weight.detach()) for r in R2s] if R2s is not None else None
    ctx.log("orthogonality drift before projection: R1 %.2e" % float(
        (R1.weight.detach().double().T @ R1.weight.detach().double() - torch.eye(d, device=dev, dtype=torch.float64)).abs().max()))
    for lin in (mods[hf] for hf in plan):
        del lin.forward             # back to nn.Linear.forward
    return Q, H2s


def chat_dataset(ctx, tok, corpus, n, seqlen, seed=42):
    texts = calib.texts_from(ctx, corpus, tok)
    random.Random(seed).shuffle(texts)
    ids = [tok(t, add_special_tokens=False, truncation=True, max_length=seqlen)["input_ids"]
           for t in texts[:n]]
    return Dataset.from_dict({"input_ids": ids, "attention_mask": [[1] * len(x) for x in ids]})


def run_ptq(ctx):
    tok = ctx.load_tokenizer()
    dev = ctx.device
    model = ctx.load_model()
    model.to(dev)
    fuse_norms(ctx, model)
    Q, H2s = learn_rotations(ctx, model, tok)
    model.cpu()
    torch.cuda.empty_cache()
    fold(ctx, model, Q, H2s, dev)
    ctx.log(f"learned rotations folded, {ctx.time_left():.0f}s left")
    ptq_io.save_transformed_from_model(ctx, model)      # rotated dense weights, before rounding
    ds = chat_dataset(ctx, tok, "perfectblend", GPTQ_SAMPLES, SEQ_LEN)
    recipe = GPTQModifier(targets=[hf_target_regex(ctx)], scheme={"w3a16": "W3A16", "w4a8": "W4AFP8"}[ctx.fmt.name],
                          ignore=["lm_head"], dampening_frac=0.01, actorder="static")
    oneshot(model=model, processor=tok, dataset=ds, recipe=recipe, max_seq_length=SEQ_LEN,
            num_calibration_samples=GPTQ_SAMPLES, shuffle_calibration_samples=False)
    ctx.log(f"GPTQ done, {ctx.time_left():.0f}s left")
    ptq_io.export_from_model(ctx, model)
