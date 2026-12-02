"""The pruned-weight artifact and the sparsity-budget check. FIXED CODE.

Weights are stored in the model's dtype. The artifact contains the sparse core
and its removal mask, plus optional block-diagonal pre/post factors and a dense
low-rank branch. The effective weight is Post @ C @ Pre + U @ V.
The mask budget and N:M pattern constrain C only. Extra-component parameters
are capped model-wide at the sum of 128 * (m + n) over pruned linear layers.
Extra zero weights outside the mask are allowed and do not spend its budget.

pruned.safetensors stores weights and bit-packed masks; prune_manifest.json
stores layer descriptions and diagnostics. When quant_bits is supplied by a
calling task, integer grid codes replace float weights. The fixed per-row grid
has an integer zero point, so a removed weight reconstructs to exactly zero.

check_layer_budget requires each layer's removed fraction to match the target
within SPARSITY_TOL = 0.01 in both directions. It also requires finite weights,
zeros at removed positions, and the N:M pattern in the declared input order.






















































"""

import json
from pathlib import Path

import torch

# Absolute tolerance on the per-layer sparsity, both directions.
#   lower bound  -- a pruner that under-prunes is not solving the task;
#   upper bound  -- keeps the per-layer budget UNIFORM. Redistributing sparsity
#                   across layers is a different research question (OWL,
#                   arXiv:2310.05175) and is deliberately not available here.
SPARSITY_TOL = 0.01

# Absolute tolerance on the GLOBAL sparsity, used by the tasks whose research
# question IS the per-layer allocation (`llm-prune-layerwise-allocation`). There
# the per-layer figure is the submission's own choice and only the global budget
# is a constraint, so it is held far tighter than the per-layer tolerance above:
# the whole point of the task is that a method may move sparsity between layers,
# and a loose global bound would let it move sparsity out of the model entirely.
#
# GLOBAL_SPARSITY_TOL applies only when a calling task enables a global budget.






GLOBAL_SPARSITY_TOL = 0.0005

ARTIFACT = "pruned.safetensors"
MANIFEST = "prune_manifest.json"

# Extra (non-core) parameters allowed per pruned linear, summed over the model:
# EXTRA_PARAM_BLOCK * (m + n), i.e. two block-diagonal factors of block size 128
# The same cap is used when reading the stored artifact.

EXTRA_PARAM_BLOCK = 128
EXTRA_KEYS = ("pre", "post", "lu", "lv")


def extra_param_cap(shapes) -> int:
    """The model-wide cap for an iterable of (m, n) layer shapes."""
    return int(sum(EXTRA_PARAM_BLOCK * (int(m) + int(n)) for m, n in shapes))


def extra_param_count(extras) -> int:
    if not extras:
        return 0
    return int(sum(int(extras[k].numel()) for k in EXTRA_KEYS
                   if extras.get(k) is not None))


def pack_mask(mask):
    """Bit-pack a bool mask into uint8, row-major. Mirrored in evaluate.py."""
    import numpy as np
    flat = mask.detach().to(torch.bool).cpu().reshape(-1).numpy()
    return torch.from_numpy(np.packbits(flat))


def unpack_mask(packed, shape):
    import numpy as np
    n = int(shape[0]) * int(shape[1])
    bits = np.unpackbits(packed.cpu().numpy().astype("uint8"))[:n]
    return torch.from_numpy(bits.astype(bool)).reshape(shape)


def nm_violations(mask, prune_n: int, prune_m: int, perm=None) -> int:
    """Count row/group blocks with fewer than prune_n removed inputs; perm, when supplied, defines the input order.












    """
    if prune_n <= 0:
        return 0
    n = mask.shape[1]
    if n % prune_m:
        raise ValueError(f"in_features {n} is not a multiple of {prune_m}")
    if perm is not None:
        mask = mask[:, perm]
    groups = mask.reshape(-1, prune_m).sum(dim=1)
    return int((groups < prune_n).sum().item())


def check_permutation(perm, n: int):
    """Return (ok, message). A permutation must be exactly a reordering of [0, n)."""
    if perm is None:
        return True, ""
    if not torch.is_tensor(perm):
        return False, f"the permutation must be a torch tensor, got {type(perm)}"
    if perm.dtype not in (torch.int16, torch.int32, torch.int64):
        return False, f"the permutation must be an integer tensor, got {perm.dtype}"
    if perm.dim() != 1 or perm.numel() != n:
        return False, (f"the permutation must have exactly {n} entries, got "
                       f"{tuple(perm.shape)}")
    srt = torch.sort(perm.to(torch.int64).cpu())[0]
    if not bool(torch.equal(srt, torch.arange(n, dtype=torch.int64))):
        return False, "the permutation is not a bijection of the input channels"
    return True, ""


def layer_stats(W, mask, prune_n: int, prune_m: int, perm=None) -> dict:
    removed = int(mask.sum().item())
    return {
        "numel": int(mask.numel()),
        "removed": removed,
        "zeros": int((W == 0).sum().item()),
        "sparsity": removed / max(mask.numel(), 1),
        "nm_violations": nm_violations(mask, prune_n, prune_m, perm),
        "finite": bool(torch.isfinite(W).all().item()),
        "mask_applied": bool((W[mask] == 0).all().item()) if removed else True,
    }


def check_layer_budget(name: str, W, mask, sparsity: float, prune_n: int,
                       prune_m: int, perm=None):
    """Return (ok, message). Applied to the FINAL weight and mask of one layer."""
    ok, msg = check_permutation(perm, mask.shape[1])
    if not ok:
        return False, f"{name}: {msg}"
    st = layer_stats(W, mask, prune_n, prune_m, perm)
    if not st["finite"]:
        return False, f"{name}: weight is not finite"
    if not st["mask_applied"]:
        return False, f"{name}: the weight is non-zero where the mask removes it"
    if st["sparsity"] < sparsity - SPARSITY_TOL:
        return False, (f"{name}: sparsity {st['sparsity']:.4f} is below the "
                       f"required {sparsity:.4f} (tol {SPARSITY_TOL})")
    if st["sparsity"] > sparsity + SPARSITY_TOL:
        return False, (f"{name}: sparsity {st['sparsity']:.4f} exceeds "
                       f"{sparsity:.4f}+{SPARSITY_TOL}; the per-layer budget is "
                       f"uniform and fixed")
    if st["nm_violations"]:
        where = ("input channels" if perm is None
                 else "input channels IN THE ORDER THE PERMUTATION DECLARES")
        return False, (f"{name}: {st['nm_violations']} groups of {prune_m} "
                       f"consecutive {where} hold fewer than {prune_n} zeros")
    return True, ""


def check_global_budget(overall: float, sparsity: float,
                        tol: float = GLOBAL_SPARSITY_TOL):
    """Return (ok, message) for the model-wide sparsity. Mirrored in evaluate.py."""
    if overall < sparsity - tol:
        return False, (f"global sparsity {overall:.5f} is below the required "
                       f"{sparsity:.5f} (tol {tol})")
    if overall > sparsity + tol:
        return False, (f"global sparsity {overall:.5f} exceeds "
                       f"{sparsity:.5f}+{tol}")
    return True, ""


class PrunedModel:
    """The artifact: model-dtype weights for every pruned linear, plus a manifest."""

    def __init__(self, model_name: str, sparsity: float, prune_n: int, prune_m: int,
                 quant_bits=None, quant_sym: bool = False, dtype=torch.float16):
        self.model_name = model_name
        self.dtype = dtype
        self.sparsity = float(sparsity)
        self.prune_n = int(prune_n)
        self.prune_m = int(prune_m)
        # None selects the ordinary weight-and-mask artifact.


        self.quant_bits = None if quant_bits is None else int(quant_bits)
        self.quant_sym = bool(quant_sym)
        self.tensors = {}
        self.layers = {}
        self.extra = {}

    def add(self, name: str, W, mask, perm=None, codes=None, extras=None):
        if self.quant_bits is None:
            if codes is not None:
                raise ValueError(f"{name}: codes given but the artifact is not "
                                 f"quantised")
            self.tensors[f"w/{name}"] = W.detach().to(self.dtype).contiguous().cpu()
        else:
            if codes is None:
                raise ValueError(f"{name}: a quantised artifact stores codes, "
                                 f"not weights")
            maxq = 2 ** self.quant_bits - 1
            lo, hi = int(codes.min().item()), int(codes.max().item())
            if lo < 0 or hi > maxq:
                raise ValueError(f"{name}: code range [{lo}, {hi}] leaves the "
                                 f"{self.quant_bits}-bit grid [0, {maxq}]")
            self.tensors[f"c/{name}"] = codes.detach().to(torch.uint8).contiguous().cpu()
        self.tensors[f"m/{name}"] = pack_mask(mask)
        if perm is not None:
            self.tensors[f"p/{name}"] = perm.detach().to(torch.int32).cpu()
        n_extra = 0
        if extras:
            if self.quant_bits is not None:
                raise ValueError(f"{name}: extra components are not available on "
                                 f"a quantised artifact")
            for key in EXTRA_KEYS:
                t = extras.get(key)
                if t is not None:
                    self.tensors[f"{key}/{name}"] = t.detach().to(self.dtype).contiguous().cpu()
            n_extra = extra_param_count(extras)
        self.layers[name] = layer_stats(W, mask, self.prune_n, self.prune_m, perm)
        self.layers[name]["extra_params"] = n_extra
        self.layers[name]["shape"] = [int(mask.shape[0]), int(mask.shape[1])]

    def extra_params(self) -> int:
        return int(sum(v.get("extra_params", 0) for v in self.layers.values()))

    def extra_cap(self) -> int:
        return extra_param_cap(v["shape"] for v in self.layers.values())

    def overall_sparsity(self) -> float:
        r = sum(v["removed"] for v in self.layers.values())
        n = sum(v["numel"] for v in self.layers.values())
        return r / max(n, 1)

    def save(self, run_dir):
        from safetensors.torch import save_file

        run_dir = Path(run_dir)
        run_dir.mkdir(parents=True, exist_ok=True)
        save_file(self.tensors, str(run_dir / ARTIFACT))
        manifest = {
            "model_name": self.model_name,
            "sparsity": self.sparsity,
            "prune_n": self.prune_n,
            "prune_m": self.prune_m,
            "quant_bits": self.quant_bits,
            "quant_sym": self.quant_sym,
            "overall_sparsity": self.overall_sparsity(),
            "layers": self.layers,
            "extra": self.extra,
        }
        (run_dir / MANIFEST).write_text(json.dumps(manifest, indent=1))
        return run_dir
