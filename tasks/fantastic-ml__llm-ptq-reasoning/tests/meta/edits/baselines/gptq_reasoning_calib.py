"""GPTQ calibrated on the model's own reasoning traces -- Liu, Sun, Yuan, Zhou, Zhou, Hou, Lu,
"Quantization Hurts Reasoning? An Empirical Study on Quantized Reasoning Models", COLM 2025
(arXiv:2504.04823; code ruikangliu/Quantized-Reasoning-Models).

The paper's weight-only recipe (scripts/data/gen_calib.sh + scripts/quantization/gptq.sh,
methods/utils/data_utils.py::get_reasoning_data): the BF16 model answers 256 NuminaMath-1.5
problems (inference.py defaults: temperature 0.6, top-p 0.95, up to 32,768 new tokens,
seed 42); the prompts and generated reasoning are concatenated into one token stream and
128 random windows of 2048 tokens are the calibration set; GPTQ with act_order, MSE
clipping search (w_clip), percdamp 0.01, group size 128. The paper quantizes
asymmetrically (--w_asym); the formats here are symmetric, so the fixed symmetric grid is
used. GPTQ runs through llm-compressor's GPTQModifier (actorder "static", MSE observer).
"""
import torch
from datasets import Dataset
from llmcompressor import oneshot
from llmcompressor.modifiers.gptq import GPTQModifier
from compressed_tensors.quantization import QuantizationArgs, QuantizationScheme

import calib
import ptq_io

N_PROBLEMS, MAX_NEW = 256, 32768
N_SAMPLES, SEQ_LEN, SEED = 128, 2048, 0


def hf_target_regex(ctx):
    return "re:" + ctx.model.target_regex.replace(r"model\.language_model\.", r"model\.")


def scheme(ctx):
    w = QuantizationArgs(num_bits=ctx.fmt.weight_bits, type="int", symmetric=True, strategy="group",
                         group_size=ctx.fmt.group_size, observer="mse")
    a = None
    if ctx.fmt.act_fp8:
        a = QuantizationArgs(num_bits=8, type="float", symmetric=True, strategy="token", dynamic=True)
    return QuantizationScheme(targets=[hf_target_regex(ctx)], weights=w, input_activations=a)


def run_ptq(ctx):
    tok = ctx.load_tokenizer()
    probs = [r["problem"] for r in ctx.calib_records("numina_math", n=N_PROBLEMS, seed=42)]
    outs = ctx.generate(probs, max_tokens=MAX_NEW, temperature=0.6, top_p=0.95, n=1, seed=42,
                        max_model_len=MAX_NEW + 4096)
    texts = []
    for p, o in zip(probs, outs):
        prompt = tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False,
                                         add_generation_prompt=True)
        texts.append(prompt + o[0])
    ctx.log(f"generated {len(texts)} reasoning traces, {ctx.time_left():.0f}s left")
    win = calib.token_windows(tok, texts, N_SAMPLES, SEQ_LEN, seed=SEED)
    ds = Dataset.from_dict({"input_ids": win.tolist(), "attention_mask": [[1] * SEQ_LEN] * N_SAMPLES})
    model = ctx.load_model()
    recipe = GPTQModifier(config_groups={"group_0": scheme(ctx)}, ignore=["lm_head"],
                          dampening_frac=0.01, actorder="static")
    oneshot(model=model, processor=tok, dataset=ds, recipe=recipe, max_seq_length=SEQ_LEN,
            num_calibration_samples=N_SAMPLES, shuffle_calibration_samples=False)
    ctx.log(f"GPTQ done, {ctx.time_left():.0f}s left")
    ptq_io.export_from_model(ctx, model)
