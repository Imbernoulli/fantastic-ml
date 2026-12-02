#!/usr/bin/env python3
"""Fixed BioEmu2 worker: local fixed MSA, official equilibrium sampler, metered requests.

Official API pinned at microsoft/bioemu2@6d1ca744fa8ed285edafae7b98da65205bf00fd3.
Only sequence + the supplied alignment are inputs; no PDB, templates or contacts.
All raw frames reach the task's existing validity evaluator (no free resampling).
Imports/model initialization are lazy so first-use GPU work is inside the request clock.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import sys
import time
import traceback

import numpy as np

MODEL = "bioemu2-preview"
CHECKPOINT = Path("/opt/taskrt_models/bioemu2/checkpoints/bioemu2-preview/checkpoint.ckpt")
KEYS = {"op", "model", "a3m", "n", "seed", "batch_size", "sampler", "out"}
AA20 = set("ACDEFGHIKLMNPQRSTVWY")
THREE_TO_ONE = dict(zip(
    "ALA ARG ASN ASP CYS GLN GLU GLY HIS ILE LEU LYS MET PHE PRO SER THR TRP TYR VAL".split(),
    "ARNDCQEGHILKMFPSTWYV"))
BB_ATOMS = ("N", "CA", "C", "O")
_model = None
_torch = None


class BadRequest(ValueError):
    pass


def _integer(req, key, lo, hi, optional=False):
    value = req.get(key)
    if value is None and optional:
        return None
    if type(value) is not int or not lo <= value <= hi:
        raise BadRequest(f"{key} must be an integer in [{lo}, {hi}]")
    return value


def read_query(path):
    if not isinstance(path, str) or not os.path.isabs(path) or not Path(path).is_file():
        raise BadRequest("a3m must be an absolute local file path")
    parts, started = [], False
    for line in Path(path).read_text().splitlines():
        if line.startswith(">"):
            if started:
                break
            started = True
        elif started:
            parts.append(line.strip())
    query = "".join(parts)
    if not query or not set(query) <= AA20 or len(query) > 2000:
        raise BadRequest("first a3m record must be an ungapped 20-AA query of length 1..2000")
    return query


def validate(req):
    if not isinstance(req, dict):
        raise BadRequest("request must be a JSON object")
    unknown = set(req) - KEYS
    missing = {"op", "model", "a3m", "n", "seed", "out"} - set(req)
    if unknown or missing:
        raise BadRequest(f"unknown keys: {sorted(unknown)}; missing keys: {sorted(missing)}")
    if req["op"] != "sample" or req["model"] != MODEL:
        raise BadRequest(f"only sample({MODEL}) is supported")
    if req.get("sampler", "edm") != "edm":
        raise BadRequest("sampler must be the official equilibrium default 'edm'")
    out = req["out"]
    if (not isinstance(out, str) or not os.path.isabs(out) or not out.endswith(".npz")
            or not Path(out).parent.is_dir()):
        raise BadRequest("out must be an absolute .npz path in an existing directory")
    return dict(model=MODEL, query=read_query(req["a3m"]), a3m=req["a3m"], out=out,
                n=_integer(req, "n", 1, 2000), seed=_integer(req, "seed", 0, 2**31 - 1),
                batch_size=_integer(req, "batch_size", 1, 2000, optional=True))


def backbone_from_trajectory(trajectory, query):
    """Map official MDTraj topology order to query N/CA/C/O, nm -> Angstrom.

    Missing/duplicate atoms or a different sequence fail explicitly; coordinates
    are never repaired or silently renumbered. Nonfinite frames are retained for
    the task's unchanged trusted physical-validity check.
    """
    topology = trajectory.topology
    residues = list(topology.residues)
    if len(list(topology.chains)) != 1 or len(residues) != len(query):
        raise ValueError("BioEmu2 returned a different chain/residue count")
    sequence = "".join(THREE_TO_ONE.get(r.name, "X") for r in residues)
    if sequence != query:
        raise ValueError("BioEmu2 topology sequence does not match the query")
    indices = []
    for residue in residues:
        atoms = list(residue.atoms)
        per_residue = []
        for name in BB_ATOMS:
            matches = [a.index for a in atoms if a.name == name]
            if len(matches) != 1:
                raise ValueError(f"expected exactly one {name} in residue {residue.index}")
            per_residue.append(matches[0])
        indices.append(per_residue)
    xyz = np.asarray(trajectory.xyz)
    if xyz.ndim != 3 or xyz.shape[-1] != 3:
        raise ValueError("BioEmu2 returned malformed Cartesian coordinates")
    return np.ascontiguousarray(xyz[:, np.asarray(indices), :] * 10.0, dtype=np.float32)


def sample(v):
    global _model, _torch
    # No implicit Hugging Face/MSA download and no persistent embedding cache.
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ.pop("BIOEMU2_EMBEDS_CACHE", None)
    if _torch is None:
        import torch
        _torch = torch
        torch.set_num_threads(1)
    if not _torch.cuda.is_available():
        raise RuntimeError("BioEmu2 worker requires its allocated CUDA device")
    from bioemu2 import EmuSession, MSA, Protein, System, load_model
    if _model is None:
        if not CHECKPOINT.is_file() or not CHECKPOINT.with_name("config.yaml").is_file():
            raise RuntimeError("BioEmu2 checkpoint/config were not baked into the image")
        _model = load_model(checkpoint_path=CHECKPOINT, device="cuda")
    _torch.cuda.reset_peak_memory_stats()
    system = System([Protein(sequence=v["query"], asym_ids=["A"])])
    msa = MSA({"A": Path(v["a3m"]).read_text()})
    # A fresh session for each request charges its own trunk embedding, like
    # the existing BioEmu worker's fresh per-request embedding directory.
    session = EmuSession(system, model=_model, mode="equilibrium", msa=msa)
    trajectory = session.sample(num_samples=v["n"], batch_size=v["batch_size"],
                                sampler="edm", seed=v["seed"], progress=False)
    bb = backbone_from_trajectory(trajectory, v["query"])
    if bb.shape[0] != v["n"]:
        raise RuntimeError(f"expected {v['n']} raw frames, received {bb.shape[0]}")
    return {"bb": bb, "kept": np.ones(v["n"], dtype=bool)}, {
        "n": v["n"], "n_raw": v["n"], "L": len(v["query"]), "model": MODEL,
        "torch_peak_gpu_gib": _torch.cuda.max_memory_allocated() / 2**30}


def synchronize():
    if _torch is not None and _torch.cuda.is_available():
        _torch.cuda.synchronize()


def process(req, *, sampler=sample, clock=time.perf_counter, sync=synchronize):
    """Always return elapsed seconds, including failed validation/GPU work/output writes."""
    start = clock()
    temporary = None
    try:
        v = validate(req)
        arrays, info = sampler(v)
        sync()  # includes asynchronous CUDA failures in the timed/error path
        temporary = Path(v["out"]).with_suffix(f".tmp{os.getpid()}.npz")
        np.savez(temporary, **arrays)
        os.replace(temporary, v["out"])
        response = dict(ok=True, **info)
    except Exception as exc:
        # GPU work may already have been issued before an exception.
        try:
            sync()
        except Exception:
            pass
        traceback.print_exc(file=sys.stderr)
        response = dict(ok=False, error=f"{type(exc).__name__}: {exc}")
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    response["seconds"] = max(0.0, clock() - start)
    return response


def main():
    # Reserve fd 1 for JSON replies; library output (including C stdio) goes to stderr.
    reply = os.fdopen(os.dup(1), "w", buffering=1)
    os.dup2(2, 1)
    sys.stdout = sys.stderr
    for line in sys.stdin:
        try:
            req = json.loads(line)
        except Exception as exc:
            reply.write(json.dumps(dict(ok=False, error=str(exc), seconds=0.0)) + "\n")
            continue
        reply.write(json.dumps(process(req)) + "\n")


if __name__ == "__main__":
    main()
