#!/usr/bin/env python3
"""Trusted MSA Transformer worker (fixed harness file; not editable by the agent).

Launched by the parent harness as
    /opt/venv-torch/bin/python -I -B msat_worker.py
with CUDA_VISIBLE_DEVICES set to one GPU. Persistent: newline-delimited JSON requests on
stdin, exactly ONE JSON line per request on stdout, all logging on stderr.

Model: esm_msa1b_t12_100M_UR50S through EvoSplit's vendored esm (PepperLee-sm/EvoSplit@6eedfcd5,
evosplit/esm, which adds the per-sequence `row_att_all` output), weights from the baked torch hub
dir. The forward call is evosplit/infer.py msatr()'s call verbatim:
    model(tokens, repr_layers=[11], return_contacts=True, row_att_all=<see below>)
in fp32, eval mode, under torch.no_grad(). The only difference from msatr() is that the model is
loaded once instead of per call; row_att_all=True is passed only when a requested output needs
it (it adds a side output and does not change the others -- checked bitwise, EQUIVALENCE.txt).

Request:
  {"op": "embed",
   "rows": ["QUERY...", "SEQ2...", ...],   # a3m match-state rows (uppercase ESM letters, '-'),
                                            # query first, 1..1024 rows, equal length L <= 1023
   "need": [subset of "row_attentions", "row_attentions_all", "col_attentions", "contacts",
            "embeddings", "embeddings_query", "evosplit_features"],
   "topL": 7.5,                            # optional, only for evosplit_features (EvoSplit --topL)
   "out": "/abs/path.npz"}
Output arrays (float32 unless noted; R = rows, L = columns, index 0 of every length-(L+1) axis
is the BOS token -- the MSA Transformer alphabet prepends BOS and appends no EOS):
  row_attentions      [12 layers, 12 heads, L+1, L+1]  results["row_attentions"][0] (tied row
                                                       attention, all layers)
  row_attentions_all  [R, 12 heads, L+1, L+1]          results["row_attentions_all"][:, 0], last
                                                       layer, untied per-sequence (EvoSplit);
                                                       R*12*(L+1)^2*4 bytes, ~18 GB at R=1024,L=612
  col_attentions      [12 heads, L+1, R]               last-layer column attention of the QUERY
                                                       row over all rows (query-row slice of the
                                                       [H, L+1, 1, R, R] tensor the last layer
                                                       returns; captured with a forward hook)
  contacts            [L, L]                           results["contacts"][0]
  embeddings          [R, L+1, 768]                    results["representations"][11][0]
  embeddings_query    [L+1, 768]                       results["representations"][11][0, 0]
  evosplit_features   float64 [R, K]                   run_evosplit.py data_r (lines 70-171:
                                                       APC(sym(row_att_all)), diag 0, top-topL*L
                                                       mask from the summed last-layer row
                                                       attention, negatives 0, head sum, upper
                                                       triangle) restricted to its K columns
                                                       that can be non-zero
  evosplit_row_maps   [R, L, L]                        the same per-row map before the upper-
                                                       triangle flattening: run_evosplit.py's
                                                       row_att_all_apc_norm_topn_sumhead =
                                                       weight_filter(top-masked, diag-zeroed
                                                       APC(symmetrize(last-layer per-row row
                                                       attention, BOS stripped))).sum(heads)
  evosplit_feature_index int64 [K]                     those columns' indices into
                                                       np.triu_indices(L, k=1) (all other
                                                       data_r columns are exactly 0)
  seconds             float64 []
Response: {"ok": true, "n": R, "L": L, "seconds": s, "need": [...]} or {"ok": false, ...}
"""
from __future__ import annotations

import os
import sys

MODELS = "/opt/taskrt_models"
os.environ["TORCH_HOME"] = f"{MODELS}/torch_hub"

_REPLY = os.fdopen(os.dup(1), "w", buffering=1)
os.dup2(2, 1)
sys.stdout = sys.stderr

sys.path.insert(0, f"{MODELS}/src/evosplit")

import gc  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import re  # noqa: E402
import shutil  # noqa: E402
import tempfile  # noqa: E402
import time  # noqa: E402
import traceback  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402

from evosplit.esm import pretrained  # noqa: E402


def log(msg, *a):
    sys.stderr.write("[msat_worker %s] %s\n" % (time.strftime("%H:%M:%S"), msg % a))
    sys.stderr.flush()


NEEDS = ("row_attentions", "row_attentions_all", "col_attentions", "contacts", "embeddings",
         "embeddings_query", "evosplit_features", "evosplit_row_maps")
ROW_RE = re.compile(r"^[ACDEFGHIKLMNPQRSTVWYXBUZO-]+$")  # MSA Transformer alphabet + gap


class BadRequest(ValueError):
    pass


def _out(req):
    out = req["out"]
    if not isinstance(out, str) or not out.endswith(".npz") or not os.path.isabs(out):
        raise BadRequest("out must be an absolute path ending in .npz")
    if not os.path.isdir(os.path.dirname(out)):
        raise BadRequest("directory of out does not exist")
    return out


def _num(req, k, default, lo, hi, integer=False):
    v = req.get(k, default)
    if isinstance(v, bool) or not isinstance(v, int if integer else (int, float)) \
            or (not integer and not math.isfinite(v)) or not (lo <= v <= hi):
        raise BadRequest(f"{k} must be {'an int' if integer else 'a number'} in [{lo}, {hi}]")
    return v


CLUSTER_KEYS = {"op", "rows", "ids", "gap_cutoff", "subfamily_depth", "mean_cluster", "topL", "seed", "out"}
CLUSTER_ROW_RE = re.compile(r"^[ACDEFGHIKLMNPQRSTVWYXBUZOa-z-]+$")
QUERY_RE = re.compile(r"^[ACDEFGHIKLMNPQRSTVWYXBUZO]+$")


def validate_cluster(req: dict) -> dict:
    unknown = set(req) - CLUSTER_KEYS
    if unknown:
        raise BadRequest(f"unknown keys: {sorted(unknown)}")
    missing = {"op", "rows", "seed", "out"} - set(req)
    if missing:
        raise BadRequest(f"missing keys: {sorted(missing)}")
    rows = req["rows"]
    if not isinstance(rows, list) or not (1 <= len(rows) <= 500000):
        raise BadRequest("rows must be a list of 1..500000 strings")
    if not all(isinstance(r, str) and CLUSTER_ROW_RE.match(r) for r in rows):
        raise BadRequest("rows must be a3m rows: ESM amino-acid letters, '-', lowercase insertions")
    q = rows[0]
    if not QUERY_RE.match(q) or len(q) > 1023:
        raise BadRequest("query (first row) must be 1..1023 uppercase residues without gaps/insertions")
    L = len(q)
    for r in rows[1:]:
        if sum(1 for c in r if c.isupper() or c == "-") != L:
            raise BadRequest("every row must have exactly L match-state columns (uppercase or '-')")
    ids = req.get("ids")
    if ids is not None:
        if not isinstance(ids, list) or len(ids) != len(rows) or not all(
                isinstance(x, str) and x.strip() and "\n" not in x and "\r" not in x for x in ids):
            raise BadRequest("ids must be null or one non-empty single-line header string per row "
                             "(the a3m '>' line without '>'; its first word is the record id)")
    return {
        "rows": rows, "ids": ids, "L": L, "out": _out(req),
        "gap_cutoff": float(_num(req, "gap_cutoff", 0.25, 1e-9, 1.0)),
        "subfamily_depth": _num(req, "subfamily_depth", 1024, 2, 1024, integer=True),
        "mean_cluster": _num(req, "mean_cluster", 32, 1, 100000, integer=True),
        "topL": float(_num(req, "topL", 15 / 2, 1e-9, float(L))),
        "seed": _num(req, "seed", 0, 0, 2**32 - 1, integer=True),
    }


def validate(req: dict) -> dict:
    if req.get("op") == "evosplit_cluster":
        return {"op": "evosplit_cluster", **validate_cluster(req)}
    allowed = {"op", "rows", "need", "topL", "out"}
    unknown = set(req) - allowed
    if unknown:
        raise BadRequest(f"unknown keys: {sorted(unknown)}")
    missing = {"op", "rows", "need", "out"} - set(req)
    if missing:
        raise BadRequest(f"missing keys: {sorted(missing)}")
    if req["op"] != "embed":
        raise BadRequest("op must be 'embed' or 'evosplit_cluster'")
    rows = req["rows"]
    if not isinstance(rows, list) or not (1 <= len(rows) <= 1024):
        raise BadRequest("rows must be a list of 1..1024 strings")
    if not all(isinstance(r, str) and ROW_RE.match(r) for r in rows):
        raise BadRequest("rows must be a3m match states: uppercase ESM amino-acid letters (20 + XBUZO) and '-'")
    L = len(rows[0])
    if not (1 <= L <= 1023) or any(len(r) != L for r in rows):
        raise BadRequest("rows must all have the same length L, 1 <= L <= 1023")
    if "-" in rows[0]:
        raise BadRequest("the query (first row) must not contain gaps")
    need = req["need"]
    if not isinstance(need, list) or not need or not all(isinstance(x, str) for x in need) \
            or len(set(need)) != len(need) or not set(need) <= set(NEEDS):
        raise BadRequest(f"need must be a non-empty list of distinct names from {NEEDS}")
    topl = req.get("topL", 15 / 2)
    if isinstance(topl, bool) or not isinstance(topl, (int, float)) or not math.isfinite(topl) \
            or not (0 < topl <= L):
        raise BadRequest("topL must be a number in (0, L]")
    if "topL" in req and not ({"evosplit_features", "evosplit_row_maps"} & set(need)):
        raise BadRequest("topL is only used with evosplit_features / evosplit_row_maps")
    out = req["out"]
    if not isinstance(out, str) or not out.endswith(".npz") or not os.path.isabs(out):
        raise BadRequest("out must be an absolute path ending in .npz")
    if not os.path.isdir(os.path.dirname(out)):
        raise BadRequest("directory of out does not exist")
    return {"op": "embed", "rows": rows, "need": need, "topL": float(topl), "out": out, "L": L}


# ---------------------------------------------------------------- model (evosplit/infer.py msatr)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
t0 = time.time()
msa_transformer, msa_alphabet = pretrained.esm_msa1b_t12_100M_UR50S()
msa_batch_converter = msa_alphabet.get_batch_converter()
msa_transformer = msa_transformer.to(device)
msa_transformer = msa_transformer.eval()
LOAD_SECONDS = time.time() - t0

_hook_store: dict = {}


def _last_layer_hook(module, inputs, output):
    if _hook_store.get("want_col") and isinstance(output, tuple) and len(output) >= 3:
        # output = (x, column_attn [H, C, B, R, R], row_attn[, row_attn_all])
        _hook_store["col"] = output[1][:, :, 0, 0, :].detach().float().cpu()


msa_transformer.layers[-1].register_forward_hook(_last_layer_hook)


# ---------------------------------------------------------------- EvoSplit post-processing
# verbatim from evosplit/infer.py (apc, symmetrize, map_top, map_filter, weight_filter)
def apc(x):
    a1 = x.sum(-1, keepdims=True)
    a2 = x.sum(-2, keepdims=True)
    a12 = x.sum((-1, -2), keepdims=True)
    avg = a1 * a2
    avg.div_(a12)
    normalized = x - avg
    return normalized


def symmetrize(x):
    return x + x.transpose(-1, -2)


def map_filter(m, filter_id):
    tmp = m.flatten()
    tmp[filter_id] = 0
    tmp = tmp.reshape(m.shape[0], m.shape[1])
    return tmp


def map_top(m, top_L=15 / 2):
    L = m.shape[-1]
    top_n = math.floor(top_L * L)
    filter_id = torch.argsort(m.flatten(), descending=True)[top_n:]
    return map_filter(m, filter_id), filter_id


def weight_filter(map, theta=0):
    tmp = map.float()
    tmp[torch.where(map < theta)] = 0
    return tmp


def evosplit_features(results, L: int, N: int, topL: float, want_feats: bool = True):
    """run_evosplit.py lines 70-171 (no ground truth branch, no plotting)."""
    row_att = results["row_attentions"].cpu()[:, -1, :, :, :]
    row_att_all = results["row_attentions_all"].cpu()
    if msa_alphabet.prepend_bos:
        row_att_all = row_att_all[:, 0, :, 1:, 1:]
        row_att = row_att[..., 1:, 1:]
    row_att_apc = apc(symmetrize(row_att))
    row_att_all_apc = apc(symmetrize(row_att_all))
    diag_m = torch.ones((L, L)) - torch.eye(L)
    row_att_apc_diag = torch.mul(row_att_apc, diag_m)
    row_att_all_apc_diag = torch.mul(row_att_all_apc, diag_m)
    row_att_apc_sum = torch.einsum("abcd->cd", row_att_apc_diag)
    row_att_apc_sum_ = row_att_apc_sum.clone()
    _, filter_id = map_top(row_att_apc_sum_, topL)
    s, h = row_att_all_apc_diag.shape[0:2]
    row_att_all_apc_norm_topn = torch.zeros_like(row_att_all_apc_diag)
    for i in range(s):
        for j in range(h):
            row_att_all_apc_norm_topn[i, j] = map_filter(row_att_all_apc_diag[i, j], filter_id)
    row_att_all_apc_norm_topn_sumhead = weight_filter(row_att_all_apc_norm_topn).sum(1)
    if not want_feats:
        return row_att_all_apc_norm_topn_sumhead, None, None, None
    tri_id = np.triu_indices(L, k=1)
    data_r = np.zeros((N, tri_id[0].shape[0]))
    for i in range(row_att_all_apc_norm_topn_sumhead.shape[0]):
        data_r[i] = row_att_all_apc_norm_topn_sumhead[i][tri_id]
    # columns outside the top mask are zero for every row: return only the others
    keep_flat = torch.ones(L * L, dtype=torch.bool)
    keep_flat[filter_id] = False
    keep_tri = keep_flat.reshape(L, L).numpy()[tri_id]
    idx = np.nonzero(keep_tri)[0].astype(np.int64)
    return row_att_all_apc_norm_topn_sumhead, data_r, data_r[:, idx], idx


# ---------------------------------------------------------------- request
def handle(v: dict):
    t_start = time.time()
    need = set(v["need"])
    data = [(str(i), r) for i, r in enumerate(v["rows"])]
    want_all = bool(need & {"row_attentions_all", "evosplit_features", "evosplit_row_maps"})
    _hook_store.clear()
    _hook_store["want_col"] = "col_attentions" in need
    gc.collect()
    torch.cuda.empty_cache()
    msa_batch_labels, msa_batch_strs, msa_batch_tokens = msa_batch_converter(data)
    msa_batch_tokens = msa_batch_tokens.to(device)
    with torch.no_grad():
        if want_all:
            results = msa_transformer(msa_batch_tokens, repr_layers=[11], return_contacts=True,
                                      row_att_all=True)
        else:
            results = msa_transformer(msa_batch_tokens, repr_layers=[11], return_contacts=True)
    N, L = len(v["rows"]), v["L"]
    arrays = {}
    if "row_attentions" in need:
        arrays["row_attentions"] = results["row_attentions"][0].float().cpu().numpy()
    if "row_attentions_all" in need:
        arrays["row_attentions_all"] = results["row_attentions_all"][:, 0].float().cpu().numpy()
    if "col_attentions" in need:
        arrays["col_attentions"] = _hook_store["col"].numpy()
    if "contacts" in need:
        arrays["contacts"] = results["contacts"][0].float().cpu().numpy()
    if "embeddings" in need:
        arrays["embeddings"] = results["representations"][11][0].float().cpu().numpy()
    if "embeddings_query" in need:
        arrays["embeddings_query"] = results["representations"][11][0, 0].float().cpu().numpy()
    if need & {"evosplit_features", "evosplit_row_maps"}:
        maps, _, feats, idx = evosplit_features(results, L, N, v["topL"], "evosplit_features" in need)
        if "evosplit_row_maps" in need:
            arrays["evosplit_row_maps"] = maps.float().numpy()
        if "evosplit_features" in need:
            arrays["evosplit_features"] = feats
            arrays["evosplit_feature_index"] = idx
    del results, msa_batch_tokens
    _hook_store.clear()
    gc.collect()
    torch.cuda.empty_cache()
    secs = time.time() - t_start
    arrays["seconds"] = np.float64(secs)
    return arrays, {"n": N, "L": L, "seconds": secs, "need": v["need"]}


def handle_cluster(v: dict):
    """run_evosplit.py (KMeans path, no ground truth) on the given rows, through EvoSplit's own
    load_fasta / QID_filter (hhfilter + greedy_select) and the msatr forward call; KMeans gets
    random_state=seed (run_evosplit.py leaves it unseeded)."""
    from sklearn.cluster import KMeans
    from evosplit.utils import QID_filter, load_fasta
    t_start = time.time()
    work = tempfile.mkdtemp(prefix="evosplit_cluster_")
    try:
        fasta = os.path.join(work, "input.a3m")
        if v["ids"] is None:
            headers = [str(i) for i in range(len(v["rows"]))]  # record id = row index
        else:
            headers = [h.strip() for h in v["ids"]]  # EvoSplit drops later rows whose id repeats
        first_index = {}
        for i, h in enumerate(headers):
            first_index.setdefault(h.split()[0], i)
        with open(fasta, "w") as fh:
            for h, r in zip(headers, v["rows"]):
                fh.write(f">{h}\n{r}\n")
        with open(os.path.join(work, "evosplit.log"), "w") as flog:
            IDs, seqs = load_fasta(fasta, flog, v["gap_cutoff"])
            L = len(seqs[0])
            N = len(seqs)
            if N > v["subfamily_depth"]:
                seqs, IDs = QID_filter(seqs, IDs, num_seqs=v["subfamily_depth"],
                                       tmp_dir=os.path.join(work, "tmp"))
                N = len(seqs)
        data = list(zip(IDs, seqs))
        msa_batch_labels, msa_batch_strs, msa_batch_tokens = msa_batch_converter(data)
        msa_batch_tokens = msa_batch_tokens.to(device)
        _hook_store.clear()
        with torch.no_grad():
            results = msa_transformer(msa_batch_tokens, repr_layers=[11], return_contacts=True,
                                      row_att_all=True)
        del msa_batch_tokens
        _, data_r, _, _ = evosplit_features(results, L, N, v["topL"], True)
        del results
        gc.collect()
        torch.cuda.empty_cache()
        num_cluster = math.floor(N / v["mean_cluster"])
        labels = np.full(N, -1, dtype=np.int32)
        if num_cluster > 1:
            clustering = KMeans(n_clusters=num_cluster, random_state=v["seed"]).fit(data_r[1:])
            labels[1:] = clustering.labels_.astype(np.int32)
            n_clusters = len(set(int(x) for x in clustering.labels_ if x >= 0))
        else:  # run_evosplit.py: 'MSA depth is too low to cluster' -> exit, no clusters
            n_clusters = 0
        selected = np.array([first_index[i] for i in IDs], dtype=np.int32)
        if selected[0] != 0:
            raise RuntimeError("EvoSplit selection did not keep the query first")
        secs = time.time() - t_start
        arrays = {"labels": labels, "selected": selected, "n_clusters": np.int32(n_clusters),
                  "seconds": np.float64(secs)}
        return arrays, {"n": int(N), "L": L, "n_clusters": int(n_clusters), "seconds": secs,
                        "too_shallow": num_cluster <= 1}
    finally:
        shutil.rmtree(work, ignore_errors=True)


def reply(obj: dict) -> None:
    _REPLY.write(json.dumps(obj) + "\n")
    _REPLY.flush()


def save_npz(path: str, arrays: dict) -> None:
    tmp = path[:-4] + f".tmp{os.getpid()}.npz"
    np.savez(tmp, **arrays)
    os.replace(tmp, path)


def main() -> None:
    log("ready: torch %s device %s, model loaded in %.1fs", torch.__version__, device, LOAD_SECONDS)
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
            if not isinstance(req, dict):
                raise BadRequest("request must be a JSON object")
            v = validate(req)
            if torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats()
            arrays, info = handle_cluster(v) if v["op"] == "evosplit_cluster" else handle(v)
            if torch.cuda.is_available():
                info["peak_gpu_gib"] = torch.cuda.max_memory_allocated() / 2**30
            save_npz(v["out"], arrays)
            reply({"ok": True, **info})
        except Exception as e:  # noqa: BLE001
            traceback.print_exc(file=sys.stderr)
            reply({"ok": False, "error": f"{type(e).__name__}: {e}"})


if __name__ == "__main__":
    main()
