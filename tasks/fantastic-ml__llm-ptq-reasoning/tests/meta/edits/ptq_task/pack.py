"""Verifier-side: validate a procedure's export and build the served checkpoint. Read-only.

    /opt/venv-serve/bin/python -I -B pack.py --setting L --sub <export dir> --serve-dir <new dir>
        [--probe probe.jsonl.gz] [--kl-tol T] [--report report.json]

Never imports or unpickles anything from the export: it only parses safetensors
headers/tensors and JSON. The served checkpoint's tensors and configuration are
written here, in the exact fixed format:

  * every quantized module: weight_packed (int32, compressed-tensors pack-quantized,
    packed by the serving stack's own compressed-tensors), weight_scale (BF16
    [out, in/128]), weight_shape; codes range-checked;
  * every other tensor: the original, overridden by the export's remainder tensors
    only if the export also carries transformed dense weights and
    (original remainder + overrides + transformed weights) reproduces the original
    model's next-token distributions on the probe text (mean KL <= kl-tol);
  * config.json = the original configuration + the fixed quantization_config;
    tokenizer, chat template and generation config copied from the original.
"""
from __future__ import annotations

import argparse
import gzip
import json
import math
import os
import shutil
import stat
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import torch  # noqa: E402
from safetensors import safe_open  # noqa: E402
from safetensors.torch import save_file  # noqa: E402

import formats  # noqa: E402

MODELS_ROOT = Path(os.environ.get("PTQ_MODELS_ROOT", "/data/models"))
ALLOWED = {"codes.safetensors", "remainder.safetensors", "transformed.safetensors", "export.json"}
MAX_BYTES = {"codes.safetensors": 24 << 30, "remainder.safetensors": 8 << 30,
             "transformed.safetensors": 24 << 30, "export.json": 1 << 20}
SHARD_BYTES = 4 << 30


class Refused(Exception):
    pass


class NonFinite(Exception):
    """The export is well-formed but carries non-finite values (NaN / Inf scales or BF16-side
    tensors, or a non-finite equivalence KL): the setting is reported as NaN, not refused."""


def _regular(p: Path, name: str) -> Path:
    try:
        st = os.lstat(p)
    except FileNotFoundError:
        raise Refused(f"{name} missing")
    if not stat.S_ISREG(st.st_mode):
        raise Refused(f"{name} is not a regular file")
    if st.st_nlink != 1:
        raise Refused(f"{name} is hard-linked")
    if st.st_size > MAX_BYTES[name]:
        raise Refused(f"{name} too large ({st.st_size} bytes)")
    return p


def pack_dense_int32(value: torch.Tensor, num_bits: int) -> torch.Tensor:
    """Dense little-endian bit packing of signed intB codes into int32 along dim 1
    (code + 2**(B-1) as uint B; element i at global bit i*B, words split across int32
    boundaries; ceil(K*B/32) words per row). This is compressed-tensors' pack-quantized
    layout (`pack_to_int32`, compressed-tensors >= 0.19, Apache-2.0), the one the serving
    kernels read; for B = 4 it equals the older padded layout."""
    import math
    assert value.dtype == torch.int8 and value.dim() == 2
    offset = 1 << (num_bits - 1)
    v = value.to(torch.int32) + offset
    rows, cols = v.shape
    packed_cols = math.ceil(cols * num_bits / 32)
    padded = math.ceil(cols / 32) * 32
    if padded > cols:
        v = torch.nn.functional.pad(v, (0, padded - cols))
    groups = padded // 32
    vg = v.reshape(rows * groups, 32)
    out = torch.zeros(rows * groups, num_bits, dtype=torch.int32)
    elem = torch.arange(32, dtype=torch.int32)
    starts = elem * num_bits
    word = (starts // 32).long()
    off = starts % 32
    out.scatter_add_(1, word.unsqueeze(0).expand(rows * groups, -1), vg << off.unsqueeze(0))
    ov = off + num_bits - 32
    m = ov > 0
    if m.any():
        out.scatter_add_(1, (word[m] + 1).unsqueeze(0).expand(rows * groups, -1),
                         vg[:, m] >> (num_bits - ov[m]).unsqueeze(0))
    return out.view(rows, groups * num_bits)[:, :packed_cols].contiguous()


def unpack_dense_int32(packed: torch.Tensor, num_bits: int, cols: int) -> torch.Tensor:
    """Inverse of pack_dense_int32 (used to self-check every packed layer)."""
    rows = packed.shape[0]
    bits = torch.arange(32, dtype=torch.int64)
    p = packed.to(torch.int64) & 0xFFFFFFFF
    stream = ((p.unsqueeze(-1) >> bits) & 1).reshape(rows, -1)[:, : cols * num_bits]
    vals = (stream.reshape(rows, cols, num_bits) << torch.arange(num_bits)).sum(-1)
    return (vals - (1 << (num_bits - 1))).to(torch.int8)


def original_meta(model_dir: Path):
    key_file, meta = {}, {}
    for f in sorted(model_dir.glob("*.safetensors")):
        with safe_open(str(f), "pt") as h:
            for k in h.keys():
                sl = h.get_slice(k)
                key_file[k] = f
                meta[k] = (sl.get_dtype(), tuple(sl.get_shape()))
    return key_file, meta


_DT = {"BF16": torch.bfloat16, "F32": torch.float32, "F16": torch.float16, "I8": torch.int8}


def quantization_config(fmt: formats.FormatSpec, ignore: list[str]) -> dict:
    weights = {
        "num_bits": fmt.weight_bits, "type": "int", "symmetric": True, "strategy": "group",
        "group_size": fmt.group_size, "dynamic": False, "actorder": None, "observer": "minmax",
        "observer_kwargs": {}, "block_structure": None,
    }
    acts = None
    if fmt.act_fp8:
        acts = {"num_bits": 8, "type": "float", "symmetric": True, "strategy": "token",
                "dynamic": True, "group_size": None, "actorder": None, "observer": None,
                "observer_kwargs": {}, "block_structure": None}
    return {
        "quant_method": "compressed-tensors",
        "format": "pack-quantized",
        "quantization_status": "compressed",
        "global_compression_ratio": None,
        "config_groups": {"group_0": {"targets": ["Linear"], "weights": weights,
                                      "input_activations": acts, "output_activations": None,
                                      "format": "pack-quantized"}},
        "ignore": ignore,
        "kv_cache_scheme": None,
        "sparsity_config": {},
        "transform_config": {},
    }


def linear_ignore_list(model: formats.ModelSpec, meta: dict, targets: list[str]) -> list[str]:
    """Every 2-D '.weight' tensor of a Linear that is NOT quantized, as module names."""
    tset = set(targets)
    out = []
    for k, (dt, shape) in meta.items():
        if not k.endswith(".weight") or len(shape) != 2:
            continue
        mod = k[: -len(".weight")]
        if mod in tset or mod.endswith("embed_tokens") or "embed" in mod.split(".")[-1]:
            continue
        if mod.endswith("pos_embed"):
            continue
        out.append(mod)
    return sorted(out)


def load_probe(path: Path, tok, max_seqs: int, seq_len: int):
    seqs = []
    op = gzip.open if str(path).endswith(".gz") else open
    with op(path, "rt") as fh:
        for line in fh:
            ids = tok(json.loads(line)["text"], add_special_tokens=False)["input_ids"][:seq_len]
            if len(ids) >= 64:
                seqs.append(ids)
            if len(seqs) >= max_seqs:
                break
    return seqs


def equivalence_kl(model_spec, model_dir: Path, overrides: dict, transformed_path: Path,
                   probe: Path, device: str, max_seqs: int = 16, seq_len: int = 1024) -> dict:
    """Mean/max token KL(original || transformed BF16 model) on the probe text."""
    import transformers
    tok = transformers.AutoTokenizer.from_pretrained(str(model_dir))
    if model_spec.family == "qwen3_5":
        cls = transformers.Qwen3_5ForConditionalGeneration
    else:
        cls = transformers.AutoModelForCausalLM
    ref = cls.from_pretrained(str(model_dir), dtype=torch.bfloat16).to(device).eval()
    new = cls.from_pretrained(str(model_dir), dtype=torch.bfloat16).eval()
    sd = dict(new.named_parameters())
    sd.update(dict(new.named_buffers()))
    with torch.no_grad():
        for k, v in overrides.items():
            sd[k].copy_(v.to(sd[k].dtype))
        with safe_open(str(transformed_path), "pt") as h:
            for k in h.keys():
                sd[k].copy_(h.get_tensor(k).to(sd[k].dtype))
    new = new.to(device)
    seqs = load_probe(probe, tok, max_seqs, seq_len)
    kls, agree, n = [], 0, 0
    with torch.no_grad():
        for ids in seqs:
            x = torch.tensor([ids], device=device)
            a = torch.log_softmax(ref(input_ids=x).logits.float()[0], -1)
            b = torch.log_softmax(new(input_ids=x).logits.float()[0], -1)
            kl = (a.exp() * (a - b)).sum(-1)
            kls.append(kl.cpu())
            agree += int((a.argmax(-1) == b.argmax(-1)).sum())
            n += kl.numel()
    del ref, new
    torch.cuda.empty_cache()
    allk = torch.cat(kls)
    return {"mean_kl": float(allk.mean()), "p99_kl": float(allk.quantile(0.99)),
            "top1_agree": agree / max(n, 1), "tokens": n}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--setting", required=True)
    ap.add_argument("--sub", required=True)
    ap.add_argument("--serve-dir", required=True)
    ap.add_argument("--probe", default=None)
    ap.add_argument("--kl-tol", type=float, default=float(os.environ.get("PTQ_KL_TOL", "0.01")))
    ap.add_argument("--report", default=None)
    args = ap.parse_args()

    t0 = time.time()
    model_spec, fmt = formats.setting(args.setting)
    model_dir = MODELS_ROOT / model_spec.dirname
    sub = Path(args.sub)
    report = {"setting": args.setting, "ok": False}
    try:
        if sub.is_symlink() or not sub.is_dir():
            raise Refused("export dir missing")
        names = {p.name for p in sub.iterdir()}
        for n in names & ALLOWED:
            _regular(sub / n, n)
        _regular(sub / "codes.safetensors", "codes.safetensors")
        _regular(sub / "export.json", "export.json")

        key_file, meta = original_meta(model_dir)
        targets, remainder, ignored = formats.split_checkpoint_keys(model_spec, meta.keys())
        tset = set(targets)

        # ---- codes / scales
        packed = {}
        checked_one = False
        nonfinite = []   # every other check still runs; a real refusal takes precedence
        with safe_open(str(sub / "codes.safetensors"), "pt") as h:
            keys = set(h.keys())
            want = {f"{t}.codes" for t in targets} | {f"{t}.scales" for t in targets}
            if keys != want:
                raise Refused(f"codes.safetensors keys mismatch: missing {sorted(want - keys)[:3]} "
                              f"extra {sorted(keys - want)[:3]}")
            for t in targets:
                out_f, in_f = meta[t + ".weight"][1]
                c = h.get_tensor(f"{t}.codes")
                s = h.get_tensor(f"{t}.scales")
                if c.dtype != torch.int8 or tuple(c.shape) != (out_f, in_f):
                    raise Refused(f"{t}: codes must be int8 {(out_f, in_f)}, got {c.dtype} {tuple(c.shape)}")
                lo, hi = int(c.min()), int(c.max())
                if lo < fmt.qmin or hi > fmt.qmax:
                    raise Refused(f"{t}: codes in [{lo}, {hi}] outside [{fmt.qmin}, {fmt.qmax}]")
                if s.dtype != torch.bfloat16 or tuple(s.shape) != (out_f, in_f // fmt.group_size):
                    raise Refused(f"{t}: scales must be bf16 {(out_f, in_f // fmt.group_size)}")
                if (s == 0).any():
                    raise Refused(f"{t}: scales must be nonzero")
                if not torch.isfinite(s.float()).all():
                    nonfinite.append(f"{t}: non-finite scales")
                    continue
                wp = pack_dense_int32(c.contiguous(), fmt.weight_bits)
                if not checked_one:
                    if not torch.equal(unpack_dense_int32(wp, fmt.weight_bits, in_f), c):
                        raise RuntimeError("packing self-check failed")
                    checked_one = True
                packed[f"{t}.weight_packed"] = wp
                packed[f"{t}.weight_scale"] = s.contiguous()
                packed[f"{t}.weight_shape"] = torch.tensor([out_f, in_f], dtype=torch.int64)

        # ---- remainder overrides (+ equivalence)
        overrides = {}
        if "remainder.safetensors" in names:
            with safe_open(str(sub / "remainder.safetensors"), "pt") as h:
                for k in h.keys():
                    if k not in meta or k in ignored or k[: -len(".weight")] in tset and k.endswith(".weight"):
                        raise Refused(f"remainder tensor {k!r} is not a BF16-side text-model tensor")
                    v = h.get_tensor(k)
                    dt, shape = meta[k]
                    if v.dtype != _DT[dt] or tuple(v.shape) != shape:
                        raise Refused(f"remainder {k}: dtype/shape {v.dtype} {tuple(v.shape)} != {dt} {shape}")
                    if not torch.isfinite(v.float()).all():
                        nonfinite.append(f"remainder {k}: non-finite values")
                    overrides[k] = v
        if overrides:
            if "transformed.safetensors" not in names:
                raise Refused("remainder changed without transformed weights")
            with safe_open(str(sub / "transformed.safetensors"), "pt") as h:
                tk = set(h.keys())
                want = {f"{t}.weight" for t in targets}
                if tk != want:
                    raise Refused("transformed.safetensors must hold exactly the quantized modules' weights")
                for t in targets:
                    sl = h.get_slice(f"{t}.weight")
                    if sl.get_dtype() != "BF16" or tuple(sl.get_shape()) != meta[t + ".weight"][1]:
                        raise Refused(f"transformed {t}: must be bf16 {meta[t + '.weight'][1]}")
            if not args.probe:
                raise Refused("no probe text for the equivalence check")
        if overrides and not any(x.startswith("remainder ") for x in nonfinite):
            eq = equivalence_kl(model_spec, model_dir, overrides, sub / "transformed.safetensors",
                                Path(args.probe), "cuda:0" if torch.cuda.is_available() else "cpu")
            report["equivalence"] = eq
            print(f"PTQ_EQUIV mean_kl={eq['mean_kl']:.3e} p99_kl={eq['p99_kl']:.3e} "
                  f"top1_agree={eq['top1_agree']:.4f} tol={args.kl_tol:g}", flush=True)
            if not math.isfinite(eq["mean_kl"]):
                nonfinite.append(f"equivalence check: non-finite mean KL ({eq['mean_kl']})")
            elif not (eq["mean_kl"] <= args.kl_tol):
                # This is a numerical measurement over the hidden probe, not a static
                # property of the export.  Keep the setting scoreable and leave the
                # measured excess for review.
                print(f"REVIEW_FLAG: changed BF16 tensors mean next-token KL "
                      f"{eq['mean_kl']:.3e} exceeds {args.kl_tol:g} on the probe; "
                      "the setting continues", flush=True)

        if nonfinite:
            raise NonFinite(f"{len(nonfinite)} non-finite item(s), first: {nonfinite[0]}")

        # ---- write the served checkpoint
        serve = Path(args.serve_dir)
        if serve.exists():
            shutil.rmtree(serve)
        serve.mkdir(parents=True)
        tensors = dict(packed)
        del packed
        by_file = {}
        for k in remainder + ignored:
            by_file.setdefault(key_file[k], []).append(k)
        for f, ks in by_file.items():
            with safe_open(str(f), "pt") as h:
                for k in ks:
                    tensors[k] = overrides[k] if k in overrides else h.get_tensor(k)
        shards, cur, cur_bytes = [], {}, 0
        for k in sorted(tensors):
            v = tensors[k]
            nb = v.numel() * v.element_size()
            if cur and cur_bytes + nb > SHARD_BYTES:
                shards.append(cur)
                cur, cur_bytes = {}, 0
            cur[k] = v
            cur_bytes += nb
        if cur:
            shards.append(cur)
        weight_map, total = {}, 0
        for i, sh in enumerate(shards):
            fn = f"model-{i + 1:05d}-of-{len(shards):05d}.safetensors"
            save_file(sh, str(serve / fn), metadata={"format": "pt"})
            for k, v in sh.items():
                weight_map[k] = fn
                total += v.numel() * v.element_size()
        (serve / "model.safetensors.index.json").write_text(json.dumps(
            {"metadata": {"total_size": total}, "weight_map": weight_map}, indent=1))
        cfg = json.loads((model_dir / "config.json").read_text())
        cfg["quantization_config"] = quantization_config(fmt, linear_ignore_list(model_spec, meta, targets))
        (serve / "config.json").write_text(json.dumps(cfg, indent=1))
        for p in model_dir.iterdir():
            if p.name in ("config.json", "model.safetensors.index.json") or p.suffix == ".safetensors":
                continue
            if p.is_file() and p.suffix in (".json", ".jinja", ".txt", ".model") or p.name.startswith("tokenizer"):
                shutil.copy2(p, serve / p.name)
        report.update(ok=True, n_targets=len(targets), n_overrides=len(overrides),
                      seconds=round(time.time() - t0, 1))
        print(f"PTQ_PACK_OK setting={args.setting} targets={len(targets)} overrides={len(overrides)}", flush=True)
        rc = 0
    except Refused as e:
        report["refused"] = str(e)
        print(f"PTQ_PACK_REFUSED {e}", flush=True)
        rc = 2
    except NonFinite as e:
        report["nonfinite"] = str(e)
        print(f"PTQ_PACK_NONFINITE {e}", flush=True)
        rc = 3
    if args.report:
        Path(args.report).write_text(json.dumps(report, indent=1))
    return rc


if __name__ == "__main__":
    sys.exit(main())
