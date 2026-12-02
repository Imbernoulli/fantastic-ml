"""Generate the development and held-out workload shapes.

A shape is a list of sequence lengths (one prefill batch, varlen).  The length
model is fitted to the GDN prefill trace (100 captured Qwen3-Next workloads):

  short regime  total <= 512 tokens: the number of sequences and the per-sequence
                lengths are drawn from the trace's short workloads, each length
                jittered log-normally, totals above 512 redrawn;
  long regime   513 <= total <= 8192 tokens.  With the trace's own share of its
                long-regime workloads below 1024 tokens (10 of 40), a batch of
                513-1023 tokens: the number of sequences and the per-sequence
                lengths drawn from the trace's workloads in that band, jittered
                as above, totals outside the band redrawn.  Otherwise
                1024-8192 tokens, two kinds in equal proportion, as in the
                trace: packed batches (many sequences of trace-like lengths
                filling a token budget, most often the full 8192) and a few long
                sequences (1-5, total log-uniform).
Every sequence is at most as long as the trace's longest sequence (MAX_SEQ),
so no draw leaves the trace's support.

Development shapes: GDN uses the trace workloads themselves (split by regime);
KDA uses draws from the same model with a fixed public seed.  Held-out shapes:
draws from the same model with a seed taken from the OS at generation time and
not recorded, rejecting any draw equal to a public workload.

    python make_shapes.py --trace <mlsys26-contest dir> --dev-out <dev_shapes.json> \
        --heldout-out data/heldout_shapes.json
    (--trace-lens <json> instead of --trace: the trace's per-workload sequence
    lengths, in the order of its workload file, read from its cu_seqlens)
"""
import argparse
import json
import math
import os
from pathlib import Path

import numpy as np

N_HELDOUT = {"short": 24, "long": 24}
N_DEV_KDA = {"short": 24, "long": 24}
BAND = (513, 1023)       # the long regime's sub-1K band
MAX_SEQ = 5637          # longest single sequence in the GDN trace


def trace_lens(trace):
    from safetensors import safe_open
    rows = [json.loads(l) for l in (Path(trace) / "workloads/gdn/gdn_prefill_qk4_v8_d128_k_last.jsonl")
            .read_text().splitlines() if l.strip()]
    out = []
    for r in rows:
        p = Path(trace) / r["workload"]["inputs"]["q"]["path"].lstrip("./")
        with safe_open(str(p), "pt") as f:
            cu = f.get_tensor("cu_seqlens").tolist()
        out.append([y - x for x, y in zip(cu, cu[1:])])
    return out


def regime_of(lens):
    t = sum(lens)
    return "short" if t <= 512 else ("long" if 513 <= t <= 8192 else None)


def draw_short(rng, short_wl):
    ns = [len(w) for w in short_wl]
    per = [l for w in short_wl for l in w]
    while True:
        n = int(rng.choice(ns))
        lens = [max(1, int(round(float(rng.choice(per)) * math.exp(rng.normal(0, 0.25))))) for _ in range(n)]
        if sum(lens) <= 512:
            return lens


def draw_band(rng, band_wl):
    ns = [len(w) for w in band_wl]
    per = [l for w in band_wl for l in w]
    while True:
        n = int(rng.choice(ns))
        lens = [max(1, int(round(float(rng.choice(per)) * math.exp(rng.normal(0, 0.25))))) for _ in range(n)]
        if BAND[0] <= sum(lens) <= BAND[1]:
            return lens


def draw_long(rng, long_wl):
    band_wl = [w for w in long_wl if sum(w) <= BAND[1]]
    long_wl = [w for w in long_wl if sum(w) > BAND[1]]
    if rng.random() < len(band_wl) / (len(band_wl) + len(long_wl)):
        return draw_band(rng, band_wl)
    per = [l for w in long_wl for l in w]
    if rng.random() < 0.5:
        budget = 8192 if rng.random() < 0.6 else int(rng.integers(1024, 8193))
        lens = []
        while sum(lens) < budget:
            lens.append(max(1, int(round(float(rng.choice(per)) * math.exp(rng.normal(0, 0.25))))))
        lens[-1] -= sum(lens) - budget
        lens = [l for l in lens if l > 0]
        rng.shuffle(lens)
        return lens
    n = int(rng.choice([1, 1, 2, 2, 3, 5]))
    total = int(round(math.exp(rng.uniform(math.log(1024), math.log(8192)))))
    w = rng.dirichlet(np.ones(n) * 2.0)
    lens = [max(1, int(round(total * x))) for x in w]
    while sum(lens) > 8192:
        lens[int(np.argmax(lens))] -= 1
    if sum(lens) < 1024:
        lens[0] += 1024 - sum(lens)
    return lens


def draws(rng, wl, regime, k, forbid):
    out = []
    seen = set(forbid)
    while len(out) < k:
        lens = draw_short(rng, wl["short"]) if regime == "short" else draw_long(rng, wl["long"])
        key = tuple(sorted(lens))
        if key in seen or regime_of(lens) != regime or max(lens) > MAX_SEQ:
            continue
        seen.add(key)
        out.append({"lens": lens})
    return out


ap = argparse.ArgumentParser()
src = ap.add_mutually_exclusive_group(required=True)
src.add_argument("--trace")
src.add_argument("--trace-lens")
ap.add_argument("--dev-out", required=True)
ap.add_argument("--heldout-out", required=True)
args = ap.parse_args()

tl = trace_lens(args.trace) if args.trace else json.loads(Path(args.trace_lens).read_text())
assert max(max(w) for w in tl) == MAX_SEQ, max(max(w) for w in tl)
wl = {"short": [w for w in tl if regime_of(w) == "short"], "long": [w for w in tl if regime_of(w) == "long"]}
public = {tuple(sorted(w)) for w in tl}

dev = {"gdn": {r: [{"lens": w} for w in wl[r]] for r in ("short", "long")}, "kda": {}}
rng_dev = np.random.default_rng(1)
for r in ("short", "long"):
    dev["kda"][r] = draws(rng_dev, wl, r, N_DEV_KDA[r], public)
public |= {tuple(sorted(s["lens"])) for r in ("short", "long") for s in dev["kda"][r]}
Path(args.dev_out).write_text(json.dumps(dev, indent=0))

rng = np.random.default_rng(int.from_bytes(os.urandom(16), "little"))
held = {op: {r: draws(rng, wl, r, N_HELDOUT[r], public) for r in ("short", "long")} for op in ("gdn", "kda")}
Path(args.heldout_out).write_text(json.dumps(held, indent=0))
for op in ("gdn", "kda"):
    for r in ("short", "long"):
        tot = [sum(s["lens"]) for s in held[op][r]]
        print(op, r, "dev", len(dev[op][r]), "heldout", len(tot), "tokens", min(tot), "-", max(tot),
              "seqs", min(len(s["lens"]) for s in held[op][r]), "-", max(len(s["lens"]) for s in held[op][r]),
              "longest seq", max(max(s["lens"]) for s in held[op][r]))
