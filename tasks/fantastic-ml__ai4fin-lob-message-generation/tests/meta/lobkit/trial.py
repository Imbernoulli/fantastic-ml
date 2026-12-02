"""One trial = fit -> sampling -> scoring.

  python -m lobkit.trial --gen arms/<arm>/generator.py --work WORKDIR \
      --train-root DATA --eval-root EVAL --cuts cuts.json --secret-file S \
      [--fit-hours 4] [--gpus 0,1,2,3] [--replicas 4] [--per-gpu 4] [--sample-hours 1.5]
      [--settings a,b] [--skip-fit] [--cpu-only]

Writes WORKDIR/{ckpt,fit.log,shards/,out/,real/,scores.json}.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    __package__ = "lobkit"

from . import driver  # noqa: E402
from .cuts import shards as make_shards  # noqa: E402


def sample(args, cuts, days):
    secret = open(args.secret_file).read().strip()
    shs = make_shards({k: v for k, v in cuts.items() if k in args.settings}, max_streams=args.max_streams)
    for i, sh in enumerate(shs):
        sh["id"] = i
    idx_all = []
    # shard INPUTS (pre-cut data) and realised continuations depend only on the frozen cuts, so
    # they live in a shared cache; each trial writes its rollouts under WORK/shards.
    cache_root = args.shard_cache or os.path.join(args.work, "shardcache")
    base_in = os.path.join(cache_root, "shards")
    base = os.path.join(args.work, "shards")
    real = os.path.join(cache_root, "real")
    rows2books = os.environ.get("LOB_ROWS2BOOKS", "rows2books")
    cache = os.environ.get("LOB_EVAL_BOOK_CACHE", os.environ.get("LOB_BOOK_CACHE", os.path.join(args.work, "bookcache")))
    t0 = time.time()
    def _prep(sh):
        sd = os.path.join(base_in, f"s{sh['id']:03d}")
        d = os.path.join(sd, "in")
        os.makedirs(sd, exist_ok=True)
        lock = os.path.join(sd, ".lock")
        while True:
            if os.path.exists(os.path.join(sd, "index_full.json")):
                idx = json.load(open(os.path.join(sd, "index_full.json")))
                break
            try:
                os.mkdir(lock)
            except FileExistsError:
                time.sleep(10)
                continue
            try:
                idx = driver.prepare_shard(args.eval_root, days, sh, cuts, secret, d, real, rows2books, cache)
                tmpf = os.path.join(sd, "index_full.json.tmp")
                json.dump(idx, open(tmpf, "w"))
                os.replace(tmpf, os.path.join(sd, "index_full.json"))
            finally:
                os.rmdir(lock)  # never leave a stale lock behind a failed preparation
            break
        for x in idx:
            x["shard"] = sh["id"]
        return idx

    with ThreadPoolExecutor(max_workers=args.prep_workers) as ex:
        for idx in ex.map(_prep, shs):
            idx_all += idx
    prep_s = time.time() - t0
    if args.sandbox_mode != "off":
        from . import sandbox
        sandbox.lock_root(real)  # realised continuations: root only
    gpus = args.gpus.split(",") if args.gpus else [""]
    # a generator may declare how many sampling processes it wants per GPU (cap 8)
    per_gpu = args.per_gpu
    try:
        import importlib.util as _ilu
        spec = _ilu.spec_from_file_location("lobgen_probe", args.gen)
        src = open(args.gen, encoding="utf-8", errors="replace").read()
        import re as _re
        m = _re.search(r"^\s*PROCESSES_PER_GPU\s*=\s*(\d+)", src, _re.M)
        if m and args.per_gpu_from_generator:
            per_gpu = max(1, min(8, int(m.group(1))))
    except Exception:
        pass
    jobs = [(sh["id"], r) for sh in shs for r in range(args.replicas)]
    # largest shards first, so the long tail is short
    nstreams = {sh["id"]: sh["n"] for sh in shs}
    jobs.sort(key=lambda j: -nstreams[j[0]])
    deadline = time.time() + args.sample_hours * 3600
    slots = len(gpus) * per_gpu
    import queue as _q
    tokens = _q.Queue()
    for _ in range(per_gpu):
        for g in gpus:
            tokens.put(g)

    def launch(job):
        gpu = tokens.get()  # one GPU token per running child: never more than per_gpu on a GPU
        try:
            return _launch(job, gpu)
        finally:
            tokens.put(gpu)

    def _launch(job, gpu):
        sid, r = job
        sdir = os.path.join(base, f"s{sid:03d}")
        sin = os.path.join(base_in, f"s{sid:03d}", "in")
        out = os.path.join(sdir, f"r{r}")
        if os.path.exists(os.path.join(out, "child_stats.json")):
            ck = os.path.join(args.work, "ckpt")
            if os.path.getmtime(os.path.join(out, "child_stats.json")) >= max(
                    [os.path.getmtime(ck)] + [os.path.getmtime(os.path.join(ck, f)) for f in os.listdir(ck)]
                    if os.path.isdir(ck) else [0]):
                return 0  # finished with the current checkpoint: reuse
            raise RuntimeError(f"stale sampling output {out} predates the checkpoint; use a fresh --work")
        from . import sandbox
        os.makedirs(out, exist_ok=True)
        uid = sandbox.UID_BASE + 1 + sid * 16 + r  # one uid per (shard, replica)
        gid = sandbox.UID_BASE + 5000 + sid        # one group per shard (its replicas)
        sandbox.give(out, uid, private=True)
        if args.sandbox_mode != "off":
            # this shard's inputs: readable by its replicas only (group = shard), nobody else
            subprocess.run(["chown", "-R", f"0:{gid}", sin], check=False)
            subprocess.run(["chmod", "-R", "u=rwX,g=rX,o-rwx", sin], check=False)
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=gpu, LOB_CHILD_TMP=os.path.join(out, ".tmp"),
                   HOME=out, TMPDIR=out)
        env.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", str(round(0.9 / per_gpu, 3)))
        env["LOB_PROCESSES_PER_GPU"] = str(per_gpu)
        seed = int.from_bytes(driver._key(secret, "seed", sid, r)[:8].encode(), "little") % (2 ** 31)
        cmd = sandbox.wrap([sys.executable, "-m", "lobkit.driver", "child", "--inputs", sin,
               "--gen", args.gen, "--ckpt", os.path.join(args.work, "ckpt"), "--out", out,
               "--replica", str(r), "--seed", str(seed), "--deadline", str(deadline)], args.sandbox_mode, uid, gid)
        os.makedirs(out, exist_ok=True)
        with open(os.path.join(out, "child.log"), "w") as lf:
            p = subprocess.Popen(cmd, env=env, stdout=lf, stderr=subprocess.STDOUT, start_new_session=True,
                                 cwd=os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
            try:
                return p.wait(timeout=max(5.0, deadline - time.time() + 120))
            except subprocess.TimeoutExpired:
                os.killpg(p.pid, 15)
                time.sleep(20)
                try:
                    os.killpg(p.pid, 9)
                except ProcessLookupError:
                    pass
                return "killed"

    t1 = time.time()
    with ThreadPoolExecutor(max_workers=slots) as ex:
        rcs = list(ex.map(launch, jobs))
    samp_s = time.time() - t1
    return idx_all, shs, dict(prepare_s=prep_s, sample_s=samp_s, children=len(jobs), per_gpu=per_gpu,
                              rcs={str(j): str(rc) for j, rc in zip(jobs, rcs)})


def _collect_one(x, work, cache_root, replicas, tmp, rows2books):
    base = os.path.join(work, "shards")
    real = os.path.join(cache_root, "real")
    sdir = os.path.join(base, f"s{x['shard']:03d}")
    cdir = os.path.join(cache_root, "shards", f"s{x['shard']:03d}", "in", x["key"])
    meta = json.load(open(os.path.join(cdir, "meta.json")))
    rolls = []
    acc = dict(actions=0, rejected=0, fallback_rows=0, rows=0, reasons={})
    hb = None
    for r in range(replicas):
        o = os.path.join(sdir, f"r{r}")
        try:
            rr = np.load(os.path.join(o, f"{x['key']}.rows.npy"))
            bp = os.path.join(o, f"{x['key']}.books.npy")
            if os.path.exists(bp):
                bb = np.load(bp)
            else:  # rows-only archive: rebuild the books by replaying from the cut
                from .rescore import rebuild_books
                rr, bb = rebuild_books(meta, np.load(os.path.join(cdir, "l3.npy")), rr)
            stt = json.load(open(os.path.join(o, f"{x['key']}.stats.json")))
        except FileNotFoundError:
            rr, bb, stt = np.zeros((0, 6), np.int64), np.zeros((0, 40), np.int64), dict(actions=0, rejected=0, reasons={})
        n_new = int(np.sum((rr[:, 1] >= 1) & (rr[:, 1] <= 4))) if len(rr) else 0
        fb = 0
        if n_new < meta["target"]:
            if hb is None:
                hr_all = np.load(os.path.join(cdir, "hist_rows.npy"))
                st0 = int(np.searchsorted(hr_all[:, 0], -driver.FALLBACK_WINDOW_S * 10 ** 9, side="left"))
                hb = driver.hist_books(hr_all, rows2books, tmp, x["key"], st0)
                hr = hr_all[st0:]
            rr, bb, fb = driver.complete_with_fallback(meta, np.load(os.path.join(cdir, "l3.npy")), hr, hb,
                                                       rr, bb, seed=1000 + r)
        rolls.append((rr, bb))
        acc["actions"] += stt.get("actions", 0)
        acc["rejected"] += stt.get("rejected", 0)
        acc["fallback_rows"] += fb
        acc["rows"] += meta["target"]
        for k, v in stt.get("reasons", {}).items():
            acc["reasons"][k] = acc["reasons"].get(k, 0) + v
    x2 = dict(x, tick=meta["tick"], tod_s=meta["tod_s"])
    return x["key"], dict(index=x2, rollouts=rolls, acc=acc, p0=meta["p0"],
                         real=(np.load(os.path.join(real, f"{x['key']}.rows.npy")),
                               np.load(os.path.join(real, f"{x['key']}.books.npy"))),
                         cut=dict(t=0, mid=None, l3=np.load(os.path.join(cdir, "l3.npy")),
                                  book=np.load(os.path.join(cdir, "books.npy"))[-1]))

def collect(args, idx_all):
    """Per context: R rollouts (rows, books), fallback rows, actions/rejects. Contexts are
    completed in parallel (the CST fallback is CPU-bound)."""
    from concurrent.futures import ProcessPoolExecutor
    rows2books = os.environ.get("LOB_ROWS2BOOKS", "rows2books")
    cache_root = args.shard_cache or os.path.join(args.work, "shardcache")
    base = os.path.join(args.work, "shards")
    tmp = os.path.join(args.work, "fbtmp")
    os.makedirs(tmp, exist_ok=True)
    out = {}
    workers = int(os.environ.get("LOB_COLLECT_WORKERS", max(1, min(48, (os.cpu_count() or 2) - 2))))
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(_collect_one, x, args.work, cache_root, args.replicas, tmp, rows2books) for x in idx_all]
        for f in futs:
            k, v = f.result()
            out[k] = v
    import shutil
    for d in os.listdir(base):
        shutil.rmtree(os.path.join(base, d, ".tmp"), ignore_errors=True)
    shutil.rmtree(tmp, ignore_errors=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gen", required=True)
    ap.add_argument("--work", required=True)
    ap.add_argument("--train-root", required=True)
    ap.add_argument("--eval-root", required=True)
    ap.add_argument("--cuts", required=True)
    ap.add_argument("--secret-file", required=True)
    ap.add_argument("--fit-hours", type=float, default=4.0)
    ap.add_argument("--sample-hours", type=float, default=1.5)
    ap.add_argument("--gpus", default="0,1,2,3")
    ap.add_argument("--replicas", type=int, default=4)
    ap.add_argument("--per-gpu", type=int, default=4)
    ap.add_argument("--max-streams", type=int, default=256)
    ap.add_argument("--settings", default="nextday-1212,largetick-2026,smalltick-2026,unseen-2026,halfday-1128,long-2026")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--skip-fit", action="store_true")
    ap.add_argument("--fit-only", action="store_true", help="fit, keep the checkpoint, no sampling")
    ap.add_argument("--shard-cache", default=None, help="shared dir for shard inputs + realised data")
    ap.add_argument("--prep-workers", type=int, default=12)
    ap.add_argument("--no-lint", action="store_true", help="development only")
    ap.add_argument("--per-gpu-from-generator", type=int, default=1,
                    help="honour a PROCESSES_PER_GPU = n line in generator.py (1..8)")
    args = ap.parse_args()
    args.settings = args.settings.split(",")
    args.gen = os.path.abspath(args.gen)
    os.makedirs(args.work, exist_ok=True)
    rep = {}
    from . import lint, sandbox
    errs = lint.lint_source(open(args.gen, encoding="utf-8", errors="replace").read())
    rep["lint"] = errs or "ok"
    if errs and not args.no_lint:
        json.dump(rep, open(os.path.join(args.work, "scores.json"), "w"), indent=1)
        print("LINT FAILED", errs)
        sys.exit(2)
    args.sandbox_mode = sandbox.detect()
    rep["sandbox"] = args.sandbox_mode
    if not args.skip_fit:
        t = time.time()
        rep["fit_rc"] = driver.run_fit(args.gen, os.path.join(args.work, "ckpt"), args.train_root, args.seed,
                                       args.fit_hours, args.gpus, os.path.join(args.work, "fit.log"),
                                       sandbox_mode=args.sandbox_mode)
        rep["fit_s"] = time.time() - t
    if getattr(args, "fit_only", False):
        rep["scores"] = {}
        json.dump(rep, open(os.path.join(args.work, "scores.json"), "w"), indent=1, default=str)
        print("fit-only", json.dumps({k: rep.get(k) for k in ("fit_rc", "fit_s", "sandbox")}, default=str))
        return
    cuts = json.load(open(args.cuts))["cuts"]
    days = {d["day"]: d for d in json.load(open(os.path.join(args.eval_root, "days.json")))}
    idx_all, shs, srep = sample(args, cuts, days)
    rep.update(srep)
    data = collect(args, idx_all)
    from .score import score_all
    rep["scores"] = score_all(data, cuts)
    json.dump(rep, open(os.path.join(args.work, "scores.json"), "w"), indent=1, default=str)
    print(json.dumps(rep["scores"], indent=1, default=str))


if __name__ == "__main__":
    main()
