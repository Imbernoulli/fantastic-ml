"""GSQ -- Dadgarnia, Tabesh, Nikdan, Helcig, Kurtic, Kleinegger, Alistarh, "GSQ: Highly-Accurate
Low-Precision Scalar Quantization for LLMs via Gumbel-Softmax Sampling", arXiv:2604.18556 (2026).

Runs the authors' code, IST-DASLab/GSQ at commit 03fc16484c (vendored read-only at /opt/gsq):
its decoder-layer loop (main.py::train_all_layers), model wrappers (src/models/llama.py,
src/models/qwen35.py), GPTQ initialisation (src/prior/gptq.py), Gumbel-Softmax quantizer
(src/quantization/gumbel_quantizer_int.py) and trainer (src/trainer.py: Lion, MSE
reconstruction, linear temperature / logit-scale annealing, cosine learning rate). This file
only replaces main.py's driver (no wandb, no resume, no torch.distributed) and turns the
per-layer shards into the export.

Per decoder layer, the paper's staged schedule for dense models (Sec. 4, App. C; the
code's `self_attn: true` path): GPTQ initialises every projection on 512 calibration
sequences (symmetric INT grid of the format, MSE scale search, damping 0.1, block 128,
group 128); q_proj / k_proj (and the Gated DeltaNet in_proj_qkv) are then refined alone by
Gumbel-Softmax against their GPTQ (Hessian) reconstruction loss, 2000 Lion steps; v_proj +
o_proj (GDN: in_proj_z + out_proj) are refined jointly against the attention-output
reconstruction; the MLP projections last against the full block output. Each weight learns
logits over the 5 shifts {-2..2} of its GPTQ code (kept on the grid) and every group scale
is learned; the hard argmax is the result. Layers are quantized sequentially on the
already-quantized prefix.

Recipe (paper Table 7, Llama-3.1-8B, 2/3-bit): logits lr 1e-4, group-scale lr 5e-5, weight
decay 1.0, Lion betas (0.9, 0.95), batch 64 sequences of 4096 tokens, temperature 2 -> 0.05,
logit scale 100 -> 500, strength 6, std 0.01, group 128; GPTQ settings and the 2-sequence
microbatch from the repo's Llama config (configs/local/config.yaml). The published run
uses 4096 sequences for 20 epochs (RECIPE = "published"; about 80 GPU-hours, beyond the
build budget). The default RECIPE = "budget" changes only the number of training
sequences and epochs so that the build fits the budget on one GPU (RECIPES below).

Calibration: OpenThoughts-114k reasoning traces (the `open_thoughts` corpus is the authors'
selection, shuffle(seed=42).select(10000)), each rendered with the model's chat template --
problem as the user turn, the trace inside the model's thinking block, then the solution
-- and cut into 4096-token chunks that each start at a conversation start (see the
deviations); the first chunks train, then validation, then the 512 GPTQ sequences, as in
their loader. The
authors calibrate their reasoning models (Kimi-K2.5) on OpenThoughts and their Llama runs
on FineWeb-Edu.

Deviations, all outside the optimisation itself:
  * the open_thoughts loader's Kimi system prompt ("You are Kimi, ...") is not added, and
    for templates that drop `reasoning_content` (R1-Distill) the thinking block is written
    out explicitly, so the trace is part of the text as the authors intended;
  * gptq.py builds the q/k (and in_proj_qkv) quantizer as GumbelQuantizerInt(...) without
    `bits`, i.e. always a 3-bit grid; at 4 bits that would confine q/k codes to [-4, 3], so
    the format's bit width is passed;
  * the per-layer shards store the integer codes directly instead of compressed-tensors'
    bit-packing (lossless: reloading gives the same BF16 weights), which also removes the
    dependency on a compressed-tensors API version (qwen35.py uses the pre-0.15 one);
  * Qwen3.5 decoder layers get `layer_type` as an alias of transformers 5.17's `block_type`
    (the authors' pinned transformers version calls it `layer_type`);
  * validation (logging only) uses 16 sequences in the budget recipe; no perplexity
    evaluation (logging only, needs WikiText-2 online);
  * activation caches get distinct backing directories: the pinned driver's file name
    uses only PID and shape, so the equal-sized train and GPTQ buffers would alias;
  * a budget guard lowers the number of epochs of the remaining layers if, from the
    layers done so far, the build would not finish before the deadline;
  * calibration chunks start at a conversation start (BOS at position 0, then the following
    conversations until 4096 tokens; the part of a conversation that overflows a chunk is
    dropped) instead of the authors' make_concat_chunks, which packs the token stream across
    documents so that no chunk starts with BOS and almost no token has a short context.
    With that packing, layer 0's v/o projections (initialised by GPTQ on long-context
    attention outputs, then trained on the attention output) are constrained only on
    context-averaged inputs: at the first positions of a real prompt (the BOS attention sink,
    the chat-template tokens) their output error reaches 1.1-1.6x the signal, and on
    R1-Distill-Llama-8B at 3 bits the model stops working. Same data, same sequence length
    and counts, same optimisation.
Weight-only, as GSQ is (W4A8: activations are quantized by the serving kernel). No
transformation; BF16-side tensors unchanged.
"""
import functools
import importlib.util
import math
import sys
import time
import types
from pathlib import Path

import torch
import yaml
from safetensors import safe_open
from torch.utils.data import DataLoader

import formats

GSQ_ROOT = Path("/opt/gsq")
RECIPE = "budget"
RECIPES = {
    "published": {"num_samples": 4096, "num_epochs": 20, "val_samples": 128},
    "budget": {"num_samples": 512, "num_epochs": 6, "val_samples": 16},
}
SEQ_LEN, BATCH, GPTQ_SAMPLES, MICROBATCH = 4096, 64, 512, 2
MAX_LAYERS = None          # smoke tests only: quantize the first N layers, RTN the rest
EXPORT_RESERVE_S = 900     # reading the shards + writing the export


def _import_gsq():
    """GSQ's modules with a do-nothing `wandb` (imported unconditionally, disabled by the
    config). The stub exists only while they are imported, after transformers / accelerate
    have run their own optional-package checks."""
    import accelerate  # noqa: F401
    import datasets  # noqa: F401
    from transformers import AutoModelForCausalLM, GenerationMixin  # noqa: F401
    sys.path.insert(0, str(GSQ_ROOT))
    stub = types.ModuleType("wandb")
    stub.run = None
    stub.log = stub.init = stub.finish = lambda *a, **k: None
    had = sys.modules.get("wandb")
    sys.modules["wandb"] = had or stub
    try:
        import src
        assert Path(src.__file__).resolve().parent == GSQ_ROOT / "src", src.__file__
        import src.trainer  # noqa: F401
        spec = importlib.util.spec_from_file_location("gsq_main", GSQ_ROOT / "main.py")
        gsq_main = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(gsq_main)
    finally:
        if had is None:
            del sys.modules["wandb"]
    return gsq_main


class CodesCodec:
    """Stands in for compressed-tensors' PackedQuantizationCompressor in GSQ's per-layer
    shards: `weight_packed` holds the int8 grid codes themselves."""

    def __init__(self, fmt):
        self.qmin, self.qmax = fmt.qmin, fmt.qmax

    def _encode(self, weight, scale):
        s = scale.float().repeat_interleave(weight.shape[1] // scale.shape[1], dim=1)
        q = torch.where(s == 0, torch.zeros_like(s), weight.float() / s)
        c = torch.round(q)
        off = float((q - c).abs().max())
        if off > 0.1 or c.min() < self.qmin or c.max() > self.qmax:
            raise ValueError(f"GSQ weight not on the grid (off={off:.3g}, range [{c.min()}, {c.max()}])")
        return {"weight_packed": c.to(torch.int8), "weight_shape": torch.tensor(list(weight.shape))}

    def compress(self, state_dict, scheme=None):
        return self._encode(state_dict["weight"], state_dict["weight_scale"])

    def compress_weight(self, weight, scale, quantization_args=None, **_kw):
        return self._encode(weight, scale)

    def decompress(self, data, scheme=None):
        c, s = data["weight_packed"], data["weight_scale"]
        return {"weight": c.to(s.dtype) * s.repeat_interleave(c.shape[1] // s.shape[1], dim=1)}


def ot_text(tok, rec):
    """An OpenThoughts record in the model's chat template, trace in the thinking block."""
    msgs = [{"role": "user", "content": rec["problem"]},
            {"role": "assistant", "content": rec["solution"], "reasoning_content": rec["thought"]}]
    text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False)
    if rec["thought"] and rec["thought"][:200] not in text:
        prompt = tok.apply_chat_template(msgs[:1], tokenize=False, add_generation_prompt=True)
        if not prompt.rstrip().endswith("<think>"):
            prompt += "<think>\n"
        text = prompt + rec["thought"] + "\n</think>\n\n" + rec["solution"] + (tok.eos_token or "")
    return text


def docstart_chunks(texts, tok, max_length, num_samples):
    """Chunks of max_length tokens, each starting at the start of a text (its BOS at position 0,
    as every prompt at inference) and filled with the following texts; a text's overflow past
    the chunk end is dropped. Tokenised as the authors' make_concat_chunks does."""
    chunks, buf = [], []
    for text in texts:
        buf.extend(tok(text, return_tensors=None)["input_ids"])
        if len(buf) >= max_length:
            chunks.append(torch.tensor(buf[:max_length], dtype=torch.long))
            buf = []
            if len(chunks) >= num_samples:
                break
    return chunks


def loaders(ctx, tok, cfg):
    n_train, n_val = cfg.data.num_samples, cfg.data.val_samples
    need = n_train + n_val + cfg.gptq.nsamples
    recs = ctx.calib_records("open_thoughts")
    chunks = docstart_chunks((ot_text(tok, r) for r in recs), tok, cfg.data.max_length, need)
    if len(chunks) < need:
        raise RuntimeError(f"only {len(chunks)} calibration chunks, need {need}")
    parts = chunks[:n_train], chunks[n_train:n_train + n_val], chunks[n_train + n_val:need]
    return [DataLoader(p, batch_size=cfg.data.batch_size, shuffle=False, num_workers=0) for p in parts]


def gsq_config(ctx, recipe, run_dir):
    bits = ctx.fmt.weight_bits
    return {
        "model": {"name": str(ctx.model_dir), "device": "cuda", "dtype": "bfloat16"},
        "data": {"dataset_name": "open_thoughts", "batch_size": BATCH, "num_samples": recipe["num_samples"],
                 "max_length": SEQ_LEN, "num_workers": 0, "val_samples": recipe["val_samples"]},
        "quantization": {"gsq_bits": bits, "init_method": "gptq", "gsq_enabled": True, "start_layer": 0,
                         "self_attn": True, "std": 0.01, "temperature": [2, 0.05], "scale": [100, 500],
                         "groupsize": ctx.fmt.group_size, "strength": 6, "logits_dtype": "bfloat16"},
        "training": {"num_epochs": recipe["num_epochs"], "device_microbatch_size": MICROBATCH,
                     "lr1": 1e-4, "lr2": 5e-5, "weight_decay": 1.0, "lion_betas": [0.9, 0.95],
                     "checkpoint_dir": str(run_dir), "log_dir": str(ctx.work_dir / "gsq_logs"),
                     "act_cache_dir": str(ctx.work_dir / "act_cache"), "eval_baseline": False,
                     "ppl_eval_every_n_layers": 0},
        "gptq": {"nsamples": GPTQ_SAMPLES, "wbits": bits, "sym": True, "trits": False, "percdamp": 0.1,
                 "blocksize": 128, "groupsize": ctx.fmt.group_size, "static_groups": False,
                 "prunen": 0, "prunem": 0},
        "wandb": {"enabled": False},
    }


def install_budget_guard(ctx, model, cfg, trainer_cls):
    """Lower the epochs of the remaining layers if the projected build would miss the deadline."""
    done = []                                   # completion time of each layer
    t_start = time.monotonic()
    orig_offload, orig_train = model.offload_to_meta, trainer_cls.train_layer

    def offload_to_meta(layer_name):
        orig_offload(layer_name)
        done.append(time.monotonic())
        n = len(done)
        ctx.log(f"GSQ layer {n}/{model.num_layers} done in {done[-1] - (done[-2] if n > 1 else t_start):.0f}s "
                f"(epochs {cfg.training.num_epochs}), {ctx.time_left():.0f}s left")

    def train_layer(self, *a, **kw):
        if done and not self.train_attn:
            per_layer = (done[-1] - t_start) / len(done)
            remaining = model.num_layers - len(done)
            avail = ctx.time_left() - EXPORT_RESERVE_S
            if remaining * per_layer > avail:
                e_old = cfg.training.num_epochs
                e_new = max(1, int(e_old * avail / (remaining * per_layer)))
                if e_new < e_old:
                    cfg.training.num_epochs = e_new
                    ctx.log(f"GSQ budget guard: epochs {e_old} -> {e_new} for the remaining {remaining} layers")
        return orig_train(self, *a, **kw)

    model.offload_to_meta = offload_to_meta
    trainer_cls.train_layer = train_layer


def install_unique_activation_caches(gsq_main):
    """Keep equal-shaped activation buffers independent in the pinned GSQ driver.

    Its create_dict names a mmap by PID and shape. Both training and GPTQ use 512
    samples here, so they otherwise share storage and layer propagation updates the
    same buffer twice. Keep the upstream allocator, with one directory per mmap.
    The driver's cleanup still unlinks each file; the build workspace owns the dirs.
    """
    import tempfile

    create_dict = gsq_main.create_dict

    def create_distinct_dict(num_samples, seqlen, hidden_size, dtype, mmap_dir=None,
                             mmap_threshold_bytes=2 * 1024 ** 3):
        nbytes = num_samples * seqlen * hidden_size * 2
        if mmap_dir is not None and nbytes > mmap_threshold_bytes:
            Path(mmap_dir).mkdir(parents=True, exist_ok=True)
            mmap_dir = tempfile.mkdtemp(prefix="buffer-", dir=mmap_dir)
        return create_dict(num_samples, seqlen, hidden_size, dtype, mmap_dir,
                           mmap_threshold_bytes)

    gsq_main.create_dict = create_distinct_dict


def run_ptq(ctx):
    torch.manual_seed(0)
    gsq_main = _import_gsq()
    install_unique_activation_caches(gsq_main)
    from src.config import load_config
    from src.quantization import GumbelQuantizerInt
    from src.trainer import QuantizationTrainer
    from src.utils import progress_reporter
    from src.utils.logging_utils import QuantizationLogger
    import src.prior.gptq as gsq_gptq

    recipe = RECIPES[RECIPE]
    run_dir = ctx.work_dir / "gsq_run"
    cfg_path = ctx.work_dir / "gsq_config.yaml"
    cfg_path.write_text(yaml.safe_dump(gsq_config(ctx, recipe, run_dir)))
    cfg = load_config(str(cfg_path))
    progress_reporter.init(cfg)
    gsq_gptq.GumbelQuantizerInt = functools.partial(GumbelQuantizerInt, bits=ctx.fmt.weight_bits)
    ctx.log(f"GSQ recipe {RECIPE}: {recipe}, {ctx.fmt.weight_bits}-bit")

    tok = ctx.load_tokenizer()
    model = gsq_main.get_model_wrapper(cfg.model.name, tok, cfg.data.batch_size, cfg.data.max_length,
                                       "cuda", cfg.model.dtype, 1)
    model.meta_init_std = cfg.training.meta_init_std
    model.calib_report_divisor = cfg.logging.calib_report_divisor
    model.batch_report_divisor = cfg.logging.batch_report_divisor
    model.compressor = CodesCodec(ctx.fmt)
    for layer in model.model.model.layers:     # transformers 5.17 calls Qwen3.5's layer_type block_type
        if not hasattr(layer, "layer_type") and hasattr(layer, "block_type"):
            layer.layer_type = layer.block_type
    logger = QuantizationLogger(cfg.training.log_dir)
    train_loader, val_loader, gpt_loader = loaders(ctx, tok, cfg)
    ctx.log(f"calibration: {len(train_loader.dataset)} train / {len(val_loader.dataset)} val / "
            f"{len(gpt_loader.dataset)} GPTQ sequences of {SEQ_LEN} tokens")
    if RECIPE != "published":
        install_budget_guard(ctx, model, cfg, QuantizationTrainer)
    gsq_main.train_all_layers(model, train_loader, val_loader, gpt_loader, logger, cfg,
                              resume_from_layer=-1, run_id="ptq", max_layers=MAX_LAYERS)
    ctx.log(f"GSQ done, {ctx.time_left():.0f}s left")
    del model, train_loader, val_loader, gpt_loader
    torch.cuda.empty_cache()

    codes, scales = {}, {}
    for f in sorted(run_dir.glob("*.safetensors")):
        with safe_open(str(f), "pt") as h:
            for k in h.keys():
                if k.endswith(".weight_packed"):
                    base = k[: -len(".weight_packed")]
                    codes[base] = h.get_tensor(k)
                    scales[base] = h.get_tensor(base + ".weight_scale").to(torch.bfloat16)
    missing = [t for t in ctx.targets if t not in codes]
    if missing and MAX_LAYERS is None:
        raise RuntimeError(f"GSQ produced no codes for {len(missing)} modules, e.g. {missing[:3]}")
    for t in missing:                                     # smoke tests only
        w = ctx.load_original_tensor(t + ".weight").to(ctx.device, torch.float32)
        s = formats.absmax_scales(w, ctx.fmt)
        codes[t], scales[t] = formats.rtn_codes(w, s, ctx.fmt).cpu(), s.cpu()
    zero = 0
    for t in ctx.targets:                                 # a learned scale may round to 0 in BF16
        z = scales[t] == 0
        if z.any():
            zero += int(z.sum())
            scales[t] = torch.where(z, torch.full_like(scales[t], 2.0 ** -100), scales[t])
    ctx.log(f"GSQ codes for {len(ctx.targets) - len(missing)} modules ({len(missing)} RTN), "
            f"{zero} zero group scales replaced")
    ctx.export({t: codes[t] for t in ctx.targets}, {t: scales[t] for t in ctx.targets})
