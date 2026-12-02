"""Method-neutral calibration-data helpers (read-only).

    texts_from(ctx, corpus, tokenizer, n=None, seed=0, chat=True)  -> list[str]
    token_windows(tokenizer, texts, n, seqlen, seed=0, concat=True) -> LongTensor [n, seqlen]
    as_hf_dataset(windows)                                          -> datasets.Dataset(input_ids, attention_mask)

A record of a corpus becomes text as follows: {text} as is; {messages} through the
model's chat template; {problem, solution} / {problem, thought, solution} as a user
turn and an assistant turn (the thought inside the model's thinking block when the
template supports `reasoning_content`).
"""
from __future__ import annotations

import random

import torch


def record_text(rec: dict, tokenizer, chat: bool = True) -> str:
    if "text" in rec:
        return rec["text"]
    if "messages" in rec:
        msgs = rec["messages"]
    elif "problem" in rec:
        asst = {"role": "assistant", "content": rec.get("solution", "")}
        if rec.get("thought"):
            asst["reasoning_content"] = rec["thought"]
        msgs = [{"role": "user", "content": rec["problem"]}, asst]
    else:
        raise ValueError(f"unknown record schema {sorted(rec)}")
    if not chat:
        return "\n\n".join(m["content"] for m in msgs)
    try:
        return tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False)
    except Exception:
        return "\n\n".join(m["content"] for m in msgs)


def texts_from(ctx, corpus: str, tokenizer, n: int | None = None, seed: int = 0, chat: bool = True) -> list[str]:
    return [record_text(r, tokenizer, chat) for r in ctx.calib_records(corpus, n=n, seed=seed)]


def token_windows(tokenizer, texts: list[str], n: int, seqlen: int, seed: int = 0,
                  concat: bool = True) -> torch.Tensor:
    """n windows of exactly seqlen tokens.

    concat=True: the texts are tokenized, concatenated, and n random windows are cut from
    the stream (the GPTQ / AWQ papers' recipe). concat=False: one window per text, from
    texts at least seqlen tokens long, truncated (the llm-compressor examples' recipe
    pads/truncates per sample instead; use the texts directly for that).
    """
    rng = random.Random(seed)
    if concat:
        ids = []
        for t in texts:
            ids.extend(tokenizer(t, add_special_tokens=False)["input_ids"])
            if tokenizer.eos_token_id is not None:
                ids.append(tokenizer.eos_token_id)
            if len(ids) > 4 * n * seqlen:
                break
        if len(ids) <= seqlen:
            raise ValueError("not enough calibration tokens")
        out = []
        for _ in range(n):
            i = rng.randint(0, len(ids) - seqlen - 1)
            out.append(ids[i:i + seqlen])
        return torch.tensor(out, dtype=torch.long)
    out = []
    order = list(range(len(texts)))
    rng.shuffle(order)
    for j in order:
        ids = tokenizer(texts[j], add_special_tokens=False)["input_ids"]
        if len(ids) >= seqlen:
            out.append(ids[:seqlen])
        if len(out) == n:
            break
    if len(out) < n:
        raise ValueError(f"only {len(out)} texts reach {seqlen} tokens")
    return torch.tensor(out, dtype=torch.long)


def as_hf_dataset(windows: torch.Tensor):
    from datasets import Dataset
    ids = windows.tolist()
    return Dataset.from_dict({"input_ids": ids, "attention_mask": [[1] * len(x) for x in ids]})
