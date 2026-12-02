"""Fixed entry point of the build phase: runs the PTQ procedure for one setting.

    python -I -B ptq_task/runner.py --setting qwen35-9b-w3a16 --out <dir> [--budget-s N]

Builds a PTQContext, imports ptq_task/procedure.py and calls run_ptq(ctx). The
procedure must leave an export (ptq_io) in ctx.out_dir before ctx.deadline.
Read-only.
"""
from __future__ import annotations

import argparse
import gzip
import json
import os
import random
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))          # formats, ptq_io, procedure
sys.path.insert(0, str(HERE.parent))   # `import ptq_task.*` also works

import torch  # noqa: E402
from safetensors import safe_open  # noqa: E402

import formats  # noqa: E402
import ptq_io  # noqa: E402

MODELS_ROOT = Path(os.environ.get("PTQ_MODELS_ROOT", "/data/models"))
CALIB_ROOT = Path(os.environ.get("PTQ_CALIB_ROOT", "/data/calib"))
SERVE_PYTHON = os.environ.get("PTQ_SERVE_PYTHON", "/opt/venv-serve/bin/python")
EXPORT_RESERVE_S = 0  # the deadline handed to the procedure is the budget itself
# development default for the build budget (seconds) when neither --budget-s nor PTQ_BUDGET_S is
# given; it is not the evaluation's budget (the evaluation passes each setting's own with --budget-s)
DEV_BUILD_BUDGET_S = 86400


class PTQContext:
    """Everything a procedure gets. Attributes:

    setting          label, e.g. "qwen35-9b-w3a16"
    model, fmt       formats.ModelSpec / formats.FormatSpec of this setting
    model_dir        BF16 checkpoint directory (read-only)
    out_dir          where the export goes (the only place your files survive)
    work_dir         scratch space (deleted after the build)
    targets          module names to quantize (checkpoint naming == HF module names)
    target_shapes    {module: (out, in)}
    remainder_meta   {tensor: (dtype, shape)} for every BF16-side text-model tensor
    calib_root       offline calibration corpora (see calib_sources())
    device           "cuda:0" (one GPU)
    deadline         time.monotonic() value by which the export must be written
    """

    def __init__(self, setting: str, out_dir: Path, budget_s: float, work_dir: Path):
        self.setting = setting
        self.model, self.fmt = formats.setting(setting)
        self.model_dir = MODELS_ROOT / self.model.dirname
        self.out_dir = Path(out_dir)
        self.work_dir = Path(work_dir)
        self.calib_root = CALIB_ROOT
        self.device = "cuda:0" if torch.cuda.is_available() else "cpu"
        self.t0 = time.monotonic()
        self.budget_s = float(budget_s)
        self.deadline = self.t0 + self.budget_s - EXPORT_RESERVE_S
        self._key_file = {}
        meta = {}
        for f in sorted(self.model_dir.glob("*.safetensors")):
            with safe_open(str(f), "pt") as h:
                for k in h.keys():
                    sl = h.get_slice(k)
                    self._key_file[k] = f
                    meta[k] = (sl.get_dtype(), tuple(sl.get_shape()))
        targets, remainder, _ignored = formats.split_checkpoint_keys(self.model, meta.keys())
        self.targets = targets
        self.target_shapes = {t: meta[t + ".weight"][1] for t in targets}
        _dt = {"BF16": torch.bfloat16, "F32": torch.float32, "F16": torch.float16}
        self.remainder_meta = {k: (_dt[meta[k][0]], meta[k][1]) for k in remainder}

    # -------------------------------------------------------------- time
    def time_left(self) -> float:
        return self.deadline - time.monotonic()

    def log(self, msg: str) -> None:
        print(f"[ptq {time.monotonic() - self.t0:8.1f}s] {msg}", flush=True)

    # -------------------------------------------------------------- model access
    def load_tokenizer(self):
        from transformers import AutoTokenizer
        return AutoTokenizer.from_pretrained(str(self.model_dir))

    def load_model(self, device_map=None, dtype=torch.bfloat16, text_only: bool = True, **kw):
        """The BF16 HF model.

        text_only=True (default): the causal LM alone (for the hybrid model this is
        Qwen3_5ForCausalLM, without the unused vision tower); its module names are
        the checkpoint names with the language-model prefix shortened -- translate
        with ctx.to_hf(name) / ctx.to_ckpt(name). text_only=False: the full
        checkpoint class, names identical to the checkpoint.
        """
        import transformers
        if self.model.family == "qwen3_5":
            cls = transformers.Qwen3_5ForCausalLM if text_only else transformers.Qwen3_5ForConditionalGeneration
        else:
            cls = transformers.AutoModelForCausalLM
        self._text_only = bool(text_only)
        return cls.from_pretrained(str(self.model_dir), dtype=dtype, device_map=device_map, **kw)

    def to_hf(self, ckpt_name: str) -> str:
        """Checkpoint tensor/module name -> name in the model load_model() returned."""
        if self.model.family == "qwen3_5" and getattr(self, "_text_only", True) \
                and ckpt_name.startswith("model.language_model."):
            return "model." + ckpt_name[len("model.language_model."):]
        return ckpt_name

    def to_ckpt(self, hf_name: str) -> str:
        if self.model.family == "qwen3_5" and getattr(self, "_text_only", True) \
                and hf_name.startswith("model.") and not hf_name.startswith("model.language_model."):
            return "model.language_model." + hf_name[len("model."):]
        return hf_name

    def load_original_tensor(self, name: str) -> torch.Tensor:
        with safe_open(str(self._key_file[name]), "pt") as h:
            return h.get_tensor(name)

    # -------------------------------------------------------------- calibration data
    def calib_sources(self) -> dict:
        """{name: description} of the offline corpora under calib_root (see its README.json)."""
        p = self.calib_root / "README.json"
        return json.loads(p.read_text()) if p.exists() else {}

    def calib_records(self, name: str, n: int | None = None, seed: int = 0) -> list[dict]:
        """Records of corpus `name` (jsonl.gz), optionally a seeded random sample of n."""
        recs = []
        with gzip.open(self.calib_root / f"{name}.jsonl.gz", "rt") as fh:
            for line in fh:
                recs.append(json.loads(line))
        if n is not None and n < len(recs):
            recs = random.Random(seed).sample(recs, n)
        return recs

    # -------------------------------------------------------------- generation helper
    def generate(self, prompts: list, max_tokens: int, temperature: float = 0.6, top_p: float = 0.95,
                 top_k: int = -1, n: int = 1, seed: int = 0, chat: bool = True,
                 max_model_len: int | None = None, gpu_memory_utilization: float = 0.85,
                 model_dir: str | None = None, extra_sampling: dict | None = None) -> list[list[str]]:
        """Generate with vLLM from the BF16 model (or any model dir you wrote) in a subprocess.

        Free the GPU memory you hold before calling it. `prompts` are user messages
        (chat=True: the model's chat template, thinking mode) or raw strings
        (chat=False). Returns n completions per prompt (decoded text).
        """
        job = self.work_dir / f"gen_{time.monotonic_ns()}"
        job.mkdir(parents=True, exist_ok=True)
        spec = {
            "model_dir": str(model_dir or self.model_dir), "tokenizer_dir": str(self.model_dir),
            "prompts": prompts, "max_tokens": int(max_tokens), "temperature": temperature,
            "top_p": top_p, "top_k": top_k, "n": int(n), "seed": int(seed), "chat": bool(chat),
            "max_model_len": max_model_len, "gpu_memory_utilization": gpu_memory_utilization,
            "family": self.model.family, "extra_sampling": extra_sampling or {},
        }
        (job / "spec.json").write_text(json.dumps(spec))
        cmd = [SERVE_PYTHON, "-I", "-B", str(HERE / "gen_worker.py"), str(job / "spec.json"), str(job / "out.json")]
        timeout = max(60.0, self.time_left())
        subprocess.run(cmd, check=True, timeout=timeout)
        return json.loads((job / "out.json").read_text())["outputs"]

    # -------------------------------------------------------------- export
    def save_transformed(self, weights: dict) -> None:
        ptq_io.save_transformed(self, weights)

    def export(self, codes: dict, scales: dict, remainder: dict | None = None) -> None:
        ptq_io.export(self, codes, scales, remainder)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--setting", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--budget-s", type=float, default=None,
                    help="default: $PTQ_BUDGET_S, else DEV_BUILD_BUDGET_S (a development default)")
    ap.add_argument("--work", default=None)
    args = ap.parse_args()
    if args.budget_s is None:
        args.budget_s = float(os.environ.get("PTQ_BUDGET_S", DEV_BUILD_BUDGET_S))

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for f in (ptq_io.CODES_FILE, ptq_io.REMAINDER_FILE, ptq_io.TRANSFORMED_FILE, ptq_io.EXPORT_JSON):
        if (out / f).exists():
            os.unlink(out / f)
    work = Path(args.work) if args.work else out / "_work"
    work.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

    ctx = PTQContext(args.setting, out, args.budget_s, work)
    ctx.log(f"setting={ctx.setting} model={ctx.model.dirname} format={ctx.fmt.name} "
            f"targets={len(ctx.targets)} budget={ctx.budget_s:.0f}s device={ctx.device}")
    import procedure  # the editable module
    procedure.run_ptq(ctx)
    elapsed = time.monotonic() - ctx.t0
    if not (out / ptq_io.CODES_FILE).exists() or not (out / ptq_io.EXPORT_JSON).exists():
        print("PTQ_BUILD_FAILED no export written", flush=True)
        return 3
    print(f"PTQ_BUILD_DONE setting={ctx.setting} seconds={elapsed:.1f}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
