"""GPTQ -- Frantar, Ashkboos, Hoefler, Alistarh, "GPTQ: Accurate Post-Training Quantization
for Generative Pre-trained Transformers", ICLR 2023 (arXiv:2210.17323).

Run through llm-compressor's GPTQModifier (vllm-project/llm-compressor 0.14.0.1,
src/llmcompressor/modifiers/gptq), with the library's defaults and the recipe of its own
examples (examples/quantization_w4a16/llama3_example.py, examples/quantization_w4a8_fp8/
llama3_example.py): 512 calibration samples of open-perfectblend train[:512] rendered with
the model's chat template, max sequence length 2048; GPTQModifier defaults block_size 128,
dampening_frac 0.01, actorder "static"; the fixed format as the scheme (W3A16 = INT3 g128
symmetric; W4AFP8 = INT4 g128 symmetric weights + FP8 dynamic per-token activations, so the
sequential pipeline calibrates later layers on FP8-quantized inputs). Min-max group scales.
No transformation; BF16-side tensors unchanged.
"""
import random

from datasets import Dataset
from llmcompressor import oneshot
from llmcompressor.modifiers.gptq import GPTQModifier

import calib
import ptq_io

SCHEME = {"w3a16": "W3A16", "w4a8": "W4AFP8"}
N_SAMPLES, SEQ_LEN = 512, 2048


def hf_target_regex(ctx):
    """ctx.model.target_regex rewritten for the module names of ctx.load_model()."""
    return "re:" + ctx.model.target_regex.replace(r"model\.language_model\.", r"model\.")


def chat_dataset(ctx, tok, corpus, n, seqlen, seed=42):
    texts = calib.texts_from(ctx, corpus, tok)
    random.Random(seed).shuffle(texts)     # oneshot's shuffle_calibration_samples
    ids = [tok(t, add_special_tokens=False, truncation=True, max_length=seqlen)["input_ids"]
           for t in texts[:n]]
    return Dataset.from_dict({"input_ids": ids, "attention_mask": [[1] * len(x) for x in ids]})


def run_ptq(ctx):
    tok = ctx.load_tokenizer()
    ds = chat_dataset(ctx, tok, "perfectblend", N_SAMPLES, SEQ_LEN)
    model = ctx.load_model()
    recipe = GPTQModifier(targets=[hf_target_regex(ctx)], scheme=SCHEME[ctx.fmt.name], ignore=["lm_head"])
    oneshot(model=model, processor=tok, dataset=ds, recipe=recipe, max_seq_length=SEQ_LEN,
            num_calibration_samples=N_SAMPLES, shuffle_calibration_samples=False)
    ctx.log(f"GPTQ done, {ctx.time_left():.0f}s left")
    ptq_io.export_from_model(ctx, model)
