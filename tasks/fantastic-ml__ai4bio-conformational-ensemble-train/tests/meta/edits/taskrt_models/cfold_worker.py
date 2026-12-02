#!/usr/bin/env python3
"""Trusted Cfold (Bryant & Noe, Nat Commun 2024) inference worker.

The image carries the pinned Cfold source tree and the Zenodo ``params10000.npy``
prediction checkpoint.  This worker keeps the submission process from importing
JAX directly: it receives the verifier's temporary A3M, runs the published feature
and prediction entry points, converts the resulting PDBs to the driver's backbone
format, and returns an NPZ through the existing JSON-lines worker protocol.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

MODELS = Path("/opt/taskrt_models")
CFOLD = MODELS / "src" / "cfold"
SRC = CFOLD / "src"
PARAMS = MODELS / "cfold" / "params10000.npy"
MAX_SAMPLES = 256

# Keep stdout reserved for one JSON response per request.  JAX/TF diagnostics go
# to stderr, which the parent already forwards to the evaluation log.
_REPLY = os.fdopen(os.dup(1), "w", buffering=1)
os.dup2(2, 1)
sys.stdout = sys.stderr
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")


def _query_from_a3m(path: Path) -> str:
    seq = ""
    seen = False
    for line in path.read_text().splitlines():
        if line.startswith(">"):
            if seen:
                break
            seen = True
        elif seen:
            seq += line.strip()
    return "".join(c for c in seq if c.isupper() or c == "-").replace("-", "")


_ATOM = {"N": 0, "CA": 1, "C": 2, "O": 3}
_AA = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C",
    "GLN": "Q", "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I",
    "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P",
    "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V",
}


def _read_pdb(path: Path, length: int):
    bb = np.full((length, 4, 3), np.nan, dtype=np.float32)
    plddt = np.zeros(length, dtype=np.float32)
    for line in path.read_text().splitlines():
        if not line.startswith("ATOM"):
            continue
        atom = line[12:16].strip()
        if atom not in _ATOM:
            continue
        try:
            i = int(line[22:26]) - 1
            if not (0 <= i < length):
                continue
            bb[i, _ATOM[atom]] = [float(line[30:38]), float(line[38:46]), float(line[46:54])]
            if atom == "CA":
                plddt[i] = float(line[60:66])
        except (TypeError, ValueError):
            continue
    return bb, plddt


def _run(req):
    if req.get("op") != "sample" or req.get("model") != "cfold":
        raise ValueError("only sample(model=cfold) is supported")
    a3m = Path(req["a3m"])
    out = Path(req["out"])
    n = int(req.get("n", 1))
    if not (1 <= n <= MAX_SAMPLES) or not a3m.is_file():
        raise ValueError("invalid sample request")
    if not PARAMS.is_file():
        raise FileNotFoundError(PARAMS)
    length = len(_query_from_a3m(a3m))
    if length < 1:
        raise ValueError("empty query sequence")
    work = Path(tempfile.mkdtemp(prefix="cfold_req_"))
    t0 = time.perf_counter()
    try:
        fasta = work / "query.fasta"
        fasta.write_text(f">query\n{_query_from_a3m(a3m)}\n")
        feat = subprocess.run(
            [sys.executable, str(SRC / "make_msa_seq_feats.py"),
             "--input_fasta_path", str(fasta), "--input_msas", str(a3m),
             "--outdir", str(work)], cwd=str(SRC), env=dict(os.environ),
            text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False)
        if feat.returncode:
            raise RuntimeError(f"Cfold feature generation failed: {feat.stderr[-2000:]}")
        samples = max(1, min(13, (n + 7) // 8))
        pred = subprocess.run(
            [sys.executable, str(SRC / "predict_with_clusters.py"),
             "--feature_dir", str(work), "--predict_id", "query",
             "--ckpt_params", str(PARAMS), "--num_recycles", str(int(req.get("num_recycles", 3))),
             "--num_samples_per_cluster", str(samples), "--outdir", str(work)],
            cwd=str(SRC), env=dict(os.environ), text=True,
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False)
        if pred.returncode:
            raise RuntimeError(f"Cfold prediction failed: {pred.stderr[-2000:]}")
        paths = sorted(work.glob("query_*_pred.pdb"))[:n]
        if not paths:
            raise RuntimeError("Cfold produced no PDBs")
        bbs, conf = zip(*(_read_pdb(p, length) for p in paths))
        np.savez(out, bb=np.stack(bbs), plddt=np.stack(conf), seconds=time.perf_counter() - t0)
        return {"ok": True, "n": len(paths), "n_raw": len(paths), "L": length,
                "seconds": time.perf_counter() - t0}
    finally:
        shutil.rmtree(work, ignore_errors=True)


for line in sys.stdin:
    try:
        result = _run(json.loads(line))
        _REPLY.write(json.dumps(result) + "\n")
    except Exception as exc:  # keep the persistent worker alive after a bad request
        _REPLY.write(json.dumps({"ok": False, "error": str(exc)}) + "\n")
    _REPLY.flush()
