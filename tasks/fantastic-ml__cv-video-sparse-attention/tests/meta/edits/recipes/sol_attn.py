"""Reference baseline `sol_attn` (Sol-Attn) for this task, as a SparseSelfAttention."""





















































































































from __future__ import annotations

import torch

try:
    import sol_attn
except ImportError as _exc:
    sol_attn = None
    _SOL_ATTN_IMPORT_ERROR = f"{type(_exc).__name__}: {_exc}"
else:
    _SOL_ATTN_IMPORT_ERROR = None




_MODEL_CONFIGS = {
    12: {"model": "Wan2.1-T2V-1.3B", "num_layers": 30, "tau": 1.0, "thresh_type": "diag", "kv_splits": "auto",
         "dense_steps": 10, "reference_num_steps": 50, "dense_layers": "0", "morton_reorder": True},
    40: {"model": "Wan2.1-T2V-14B", "num_layers": 40, "tau": 1.0, "thresh_type": "diag", "kv_splits": "auto",
         "dense_steps": 10, "reference_num_steps": 50, "dense_layers": "0", "morton_reorder": True},
}


def _model_config(num_heads: int) -> dict:
    cfg = _MODEL_CONFIGS.get(int(num_heads))
    if cfg is None:
        raise ValueError(f"no released Sol-Attn configuration for a Wan2.1 model with {num_heads} heads "
                         f"(known: {sorted(_MODEL_CONFIGS)})")
    return cfg

BLOCK_SIZE = 64
REQUIRED_BACKEND = "cute_sm90"
DENSE_BACKEND = "fa3"


HEAD_DIM = 128
DEFAULT_TAU = 1.0
DEFAULT_THRESH_TYPE = "diag"





def _cute_runtime_available() -> bool:


    try:
        import cuda.bindings.driver
        import cutlass.cute
    except ImportError:
        return False
    return True



def _resolve_kv_splits(q, kv_splits: int | str | None) -> int:


    import torch

    if kv_splits not in (None, "auto"):
        return int(kv_splits)
    if q.device.type == "mps":
        return 1
    arch = tuple(torch.cuda.get_device_capability(q.device))
    if arch == (9, 0) and q.shape[1] >= 65536 and _cute_runtime_available():
        return 4
    return 1



def _dense_bthd(q, k, v):
    import torch

    return torch.nn.functional.scaled_dot_product_attention(
        q.transpose(1, 2),
        k.transpose(1, 2),
        v.transpose(1, 2),
    ).transpose(1, 2)



def _run_sol_attn_bthd(
    q,
    k,
    v,
    *,
    tau: float = DEFAULT_TAU,
    thresh_type: str = DEFAULT_THRESH_TYPE,
    kv_splits: int | str | None = "auto",
    sink_start: int | None = None,
    sink_tokens: int = 0,
):


    q0, k0, v0 = q.contiguous(), k.contiguous(), v.contiguous()

    kernel = sol_attn.sol_attn
    out = kernel(
        q0,
        k0,
        v0,
        tau=float(tau),
        thresh_type=str(thresh_type),
        kv_splits=_resolve_kv_splits(q0, kv_splits),
        sink_start=sink_start,
        sink_tokens=int(sink_tokens),
    )
    return out



_MORTON_CACHE: dict[tuple[int, int, int], tuple] = {}


def _morton3d_perm(grid, device):


    import torch

    key = tuple(int(x) for x in grid)
    hit = _MORTON_CACHE.get(key)
    if hit is None:
        frames, height, width = key
        total = frames * height * width
        linear = torch.arange(total, dtype=torch.long)
        frame_area = height * width
        z = linear // frame_area
        rem = linear - z * frame_area
        y = rem // width
        x = rem - y * width

        def part1by2(value):
            value = value & 0x1FFFFF
            value = (value | (value << 32)) & 0x1F00000000FFFF
            value = (value | (value << 16)) & 0x1F0000FF0000FF
            value = (value | (value << 8)) & 0x100F00F00F00F00F
            value = (value | (value << 4)) & 0x10C30C30C30C30C3
            value = (value | (value << 2)) & 0x1249249249249249
            return value

        code = part1by2(x) | (part1by2(y) << 1) | (part1by2(z) << 2)
        perm = linear[torch.argsort(code)]
        hit = (perm, torch.argsort(perm))
        _MORTON_CACHE[key] = hit
    return hit[0].to(device), hit[1].to(device)



def _parse_layer_ranges(spec: str) -> frozenset[int]:
    layers: set[int] = set()
    for item in str(spec or "").split(","):
        item = item.strip()
        if not item:
            continue
        if "-" in item:
            start, end = item.split("-", 1)
            layers.update(range(int(start), int(end) + 1))
        else:
            layers.add(int(item))
    return frozenset(layers)




def _morton_tables(grid, device):

    perm, inverse = _morton3d_perm(grid, device)
    key = tuple(int(x) for x in grid)
    if _MORTON_CACHE[key][0].device != perm.device:
        _MORTON_CACHE[key] = (perm, inverse)
    return perm, inverse


def _dense_attention(q, k, v):

    if DENSE_BACKEND == "fa3":
        from flash_attn_interface import flash_attn_func

        o = flash_attn_func(q, k, v)
        if isinstance(o, tuple):
            o = o[0]
        return o
    return _dense_bthd(q, k, v).contiguous()





class SparseSelfAttention:


    def __init__(self, layer_idx: int, num_heads: int, head_dim: int, grid: tuple, num_steps: int):
        if sol_attn is None:
            raise ImportError(f"the Sol-Attn library `sol_attn` is not importable ({_SOL_ATTN_IMPORT_ERROR}); "
                              "this arm needs sol_attn with its CuTe DSL stack in the image and has no dense fallback")
        if int(head_dim) != HEAD_DIM:
            raise ValueError(f"Sol-Attn kernels need head_dim {HEAD_DIM}, got {head_dim}")
        cfg = _model_config(num_heads)
        self.layer_idx = int(layer_idx)
        self.num_heads = int(num_heads)
        self.head_dim = int(head_dim)
        self.grid = tuple(int(g) for g in grid)
        self.seq_len = self.grid[0] * self.grid[1] * self.grid[2]
        self.num_steps = int(num_steps)
        self.num_layers = cfg["num_layers"]
        self.tau = cfg["tau"]
        self.thresh_type = cfg["thresh_type"]
        self.kv_splits = cfg["kv_splits"]
        self.morton_reorder = cfg["morton_reorder"]
        self.dense_layers = _parse_layer_ranges(cfg["dense_layers"])
        self.dense_steps = round(self.num_steps * cfg["dense_steps"] / cfg["reference_num_steps"])
        self.backend = None

    def reset(self) -> None:
        pass

    def is_dense(self, step: int) -> bool:

        return int(step) < self.dense_steps or self.layer_idx in self.dense_layers

    def __call__(self, q, k, v, step: int, timestep: float, state: dict):
        if self.is_dense(step):
            return _dense_attention(q, k, v)
        if self.backend is None:
            backend = sol_attn.get_sol_attn_backend(q.device)
            if backend != REQUIRED_BACKEND:
                raise RuntimeError(f"Sol-Attn selected backend {backend!r} on {q.device}, expected "
                                   f"{REQUIRED_BACKEND!r} (CuTe DSL / cuda-python not importable?); no fallback")
            self.backend = backend
        if not self.morton_reorder:
            return _run_sol_attn_bthd(q, k, v, tau=self.tau, thresh_type=self.thresh_type, kv_splits=self.kv_splits)
        perm, inverse = _morton_tables(self.grid, q.device)

        out = _run_sol_attn_bthd(
            q.index_select(1, perm),
            k.index_select(1, perm),
            v.index_select(1, perm),
            tau=self.tau,
            thresh_type=self.thresh_type,
            kv_splits=self.kv_splits,
        )
        return out.index_select(1, inverse)
