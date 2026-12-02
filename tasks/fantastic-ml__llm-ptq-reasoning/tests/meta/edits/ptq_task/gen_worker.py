"""vLLM generation worker for PTQContext.generate (serving environment). Read-only.

    /opt/venv-serve/bin/python -I -B gen_worker.py spec.json out.json
"""
import json
import os
import sys


def main() -> int:
    spec = json.load(open(sys.argv[1]))
    os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    tok = AutoTokenizer.from_pretrained(spec["tokenizer_dir"])
    from vllm.inputs import TokensPrompt
    if spec["chat"]:
        texts = [tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False,
                                         add_generation_prompt=True) for p in spec["prompts"]]
        texts = [TokensPrompt(prompt_token_ids=tok(t, add_special_tokens=False)["input_ids"]) for t in texts]
    else:
        texts = list(spec["prompts"])
    kw = dict(model=spec["model_dir"], tokenizer=spec["tokenizer_dir"], seed=spec["seed"],
              gpu_memory_utilization=spec["gpu_memory_utilization"], enable_prefix_caching=True)
    if spec.get("max_model_len"):
        kw["max_model_len"] = spec["max_model_len"]
    if spec["family"] == "qwen3_5":
        kw["limit_mm_per_prompt"] = {"image": 0, "video": 0}
    llm = LLM(**kw)
    sp = SamplingParams(n=spec["n"], temperature=spec["temperature"], top_p=spec["top_p"],
                        top_k=spec["top_k"], max_tokens=spec["max_tokens"], seed=spec["seed"],
                        **spec.get("extra_sampling", {}))
    outs = llm.generate(texts, sp)
    json.dump({"outputs": [[c.text for c in o.outputs] for o in outs]}, open(sys.argv[2], "w"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
