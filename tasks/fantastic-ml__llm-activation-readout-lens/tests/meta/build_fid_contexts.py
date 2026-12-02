#!/usr/bin/env python
"""Build the held-out context pool for the perturbation-fidelity target.

The fidelity target of llm-activation-readout-lens is the model's downstream
response to a perturbed residual AVERAGED OVER GENERIC TEXT CONTEXTS: the
residual is implanted at its own position inside a passage of held-out text.
This pool is that text: WikiText-103 (raw) VALIDATION and TEST paragraphs
(``Salesforce/wikitext`` @ b08601e0, the same revision as the fitting corpus,
whose TRAIN split it is disjoint from), headings dropped, at least MIN_CHARS
characters, cut to MAX_CHARS (only the first 64 tokens are ever used), shuffled
with a fixed seed.  Deterministic; prints the sha256 the evaluator pins.

    python3 build_fid_contexts.py --out fid_contexts.jsonl
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import tempfile

REPO = "Salesforce/wikitext"
REVISION = "b08601e04326c79dfdd32d625aee71d232d685c3"
FILES = (
    "wikitext-103-raw-v1/validation-00000-of-00001.parquet",
    "wikitext-103-raw-v1/test-00000-of-00001.parquet",
)
MIN_CHARS = 400
MAX_CHARS = 1000


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    paras = []
    with tempfile.TemporaryDirectory() as td:
        for f in FILES:
            p = hf_hub_download(REPO, f, repo_type="dataset", revision=REVISION, local_dir=td)
            for t in pq.read_table(p, columns=["text"]).column("text").to_pylist():
                t = (t or "").strip()
                if len(t) < MIN_CHARS or t.startswith("="):
                    continue
                paras.append(t[:MAX_CHARS])
    random.Random(args.seed).shuffle(paras)
    body = "".join(json.dumps(t, ensure_ascii=False) + "\n" for t in paras)
    with open(args.out, "w", encoding="utf-8") as fh:
        fh.write(body)
    print(f"[fid-contexts] {len(paras)} paragraphs -> {args.out} "
          f"sha256={hashlib.sha256(body.encode('utf-8')).hexdigest()}")


if __name__ == "__main__":
    main()
