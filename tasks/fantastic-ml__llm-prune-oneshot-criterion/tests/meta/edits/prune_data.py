"""Calibration data for the pruning pipeline. FIXED CODE.

Ported from the reference repo's own data pipeline (SparseGPT's `datautils.py`), with
one deliberate change: the corpus is read from baked raw text instead of a `datasets`
cache, so the offline path does not depend on a cache layout.

  * calibration = `nsamples` random `seqlen`-token windows from the baked calibration
    pool (pick a random document longer than `seqlen`, then a random window inside it);
  * evaluation is done by a separate process on held-out data that is never passed to
    the pruning code.
"""

import json
import os
import random
from pathlib import Path

import torch


def data_root() -> Path:
    return Path(os.environ.get("WANDA_DATA_ROOT", "/data/wanda"))


def corpora_dir() -> Path:
    return data_root() / "corpora"


def model_dir(model_name: str) -> Path:
    d = data_root() / "models" / model_name
    if not (d / "config.json").is_file():
        raise FileNotFoundError(f"no baked checkpoint at {d}")
    return d


def _read_pool(name: str):
    path = corpora_dir() / name
    docs = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            docs.append(json.loads(line)["text"])
    if not docs:
        raise RuntimeError(f"{path} is empty")
    return docs


def calibration_batches(tokenizer, nsamples: int = 128, seqlen: int = 2048,
                        seed: int = 0):
    """`nsamples` random calibration windows of `seqlen` tokens, as [1, seqlen] Long.

    The reference pipeline seeds `random` once and then, per sample, rejection-samples
    a document until one tokenises longer than `seqlen` and cuts
    `randint(0, len - seqlen - 1)`. The baked pool is pre-filtered to documents
    long enough for that window, so the rejection loop is a no-op here; the draw
    itself is `randrange`, one candidate offset short of upstream's inclusive
    `randint`, which is immaterial out of ~2000 offsets and keeps the reported
    numbers reproducible from the shipped code.
    """
    docs = _read_pool("calib_pool.jsonl")
    rng = random.Random(seed)
    out = []
    tries = 0
    while len(out) < nsamples:
        tries += 1
        if tries > 50 * nsamples:
            raise RuntimeError("calibration pool has too few long documents")
        enc = tokenizer(docs[rng.randrange(len(docs))], return_tensors="pt").input_ids
        if enc.shape[1] <= seqlen + 1:
            continue
        i = rng.randrange(enc.shape[1] - seqlen - 1)
        out.append(enc[:, i:i + seqlen])
    return out


def candidate_pool(tokenizer, npool: int = 512, seqlen: int = 2048,
                   seed: int = 0):
    """`npool` candidate calibration windows, drawn exactly as `calibration_batches`
    draws its `nsamples`.

    The task that asks WHICH calibration windows a quantiser should use hands
    the whole pool to the submission and lets it choose; drawing the pool with
    the same seeded procedure means the first `nsamples` of it ARE the reference
    draw, so "take the first n" is literally the papers' default and every other
    rule is measured against it on the same candidates.
    """
    return calibration_batches(tokenizer, nsamples=npool, seqlen=seqlen,
                               seed=seed)


def eval_text_ids(tokenizer) -> torch.Tensor:
    text = (corpora_dir() / "eval_text.txt").read_text(encoding="utf-8")
    return tokenizer(text, return_tensors="pt").input_ids


def corpora_manifest() -> dict:
    path = corpora_dir() / "MANIFEST.json"
    return json.loads(path.read_text()) if path.is_file() else {}
