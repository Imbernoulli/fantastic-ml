"""AutoRound -- Cheng, Zhang, Shen, Meng, Guo, Lv, Liu, "Optimize Weight Rounding via Signed
Gradient Descent for the Quantization of LLMs", Findings of EMNLP 2024 (arXiv:2309.05516;
code intel/auto-round).

Run through llm-compressor's AutoRoundModifier (llm-compressor 0.14.0.1, which drives
auto-round 0.15.1) with the recipe of its own example
(examples/autoround/quantization_wNa16/llama3_example.py) and auto-round's defaults:
signed-gradient descent on the rounding offsets and the min/max clipping of each group,
block by block against the BF16 block output, 200 iterations, 128 calibration samples of
2048 tokens from auto-round's default calibration set NeelNanda/pile-10k
(auto_round.calib_dataset.get_dataset, seed 42, the baked copy of that dataset), in the
fixed scheme. BF16-side tensors unchanged.

Targets follow the library's own convention, every Linear with the BF16 set in `ignore`
(LM head; Gated DeltaNet in_proj_a / in_proj_b): AutoRoundModifier hands auto-round, as
layers to skip, the target-matching modules that carry no scheme, so a name regex as
`targets` would leave in_proj_a / in_proj_b off that list and auto-round would quantize
them with the block.
"""
from llmcompressor import oneshot
from llmcompressor.modifiers.autoround import AutoRoundModifier

import ptq_io

SCHEME = {"w3a16": "W3A16", "w4a8": "W4AFP8"}
N_SAMPLES, SEQ_LEN, ITERS = 128, 2048, 200


def pile10k_dataset(ctx, tok):
    """auto-round's own get_dataset on its default set, served from the baked copy."""
    import datasets
    import auto_round.calib_dataset as acd
    local = datasets.Dataset.from_list([{"text": r["text"]} for r in ctx.calib_records("pile10k")])
    real = datasets.load_dataset

    def fake_load(name, *a, **k):
        if name == "NeelNanda/pile-10k":
            return local
        return real(name, *a, **k)

    acd.load_dataset = fake_load       # get_pile_dataset imports load_dataset locally
    datasets.load_dataset = fake_load
    try:
        return acd.get_dataset(tokenizer=tok, seqlen=SEQ_LEN, nsamples=N_SAMPLES)
    finally:
        datasets.load_dataset = real


def run_ptq(ctx):
    tok = ctx.load_tokenizer()
    ds = pile10k_dataset(ctx, tok)
    model = ctx.load_model()
    recipe = AutoRoundModifier(targets=["Linear"], scheme=SCHEME[ctx.fmt.name],
                               ignore=["lm_head", "re:.*in_proj_a$", "re:.*in_proj_b$"], iters=ITERS)
    oneshot(model=model, processor=tok, dataset=ds, recipe=recipe, max_seq_length=SEQ_LEN,
            num_calibration_samples=N_SAMPLES, shuffle_calibration_samples=False)
    ctx.log(f"AutoRound done, {ctx.time_left():.0f}s left")
    ptq_io.export_from_model(ctx, model)
