"""The fixed quantized formats, the fixed set of quantized modules, and the settings.

Read-only. Everything here is part of the task definition: which Linear layers are
quantized, the bit width, the group size, the scale precision and the serving kernel
are identical for every submission, so the score depends on the quantization
procedure alone.

Grid convention (symmetric integer grid, as the serving kernels read it):

    W_hat[o, i] = code[o, i] * scale[o, i // GROUP]      code in [QMIN, QMAX]

    INT3: codes in [-4, 3]      INT4: codes in [-8, 7]

`scale` is stored in BF16, shape [out_features, in_features // 128]. Any nonzero
scale is accepted (its sign is yours to choose).

W4A8 only: at load time the CUTLASS W4A8 kernel re-encodes each output row of
BF16 group scales as FP8 E4M3 group scales times an FP32 per-row factor (see
`kernel_effective_scales`), and quantizes the layer's input activations to FP8
E4M3 per token, dynamically. Both happen inside the fixed kernel; a procedure
may model them, it cannot change them.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

import torch

GROUP_SIZE = 128


@dataclass(frozen=True)
class FormatSpec:
    name: str
    weight_bits: int
    group_size: int
    qmin: int
    qmax: int
    activations: str          # "bf16" or "fp8_e4m3_dynamic_per_token"
    scale_dtype: torch.dtype = torch.bfloat16
    kernel: str = ""

    @property
    def act_fp8(self) -> bool:
        return self.activations.startswith("fp8")


FORMATS = {
    "w3a16": FormatSpec(
        name="w3a16", weight_bits=3, group_size=GROUP_SIZE, qmin=-4, qmax=3,
        activations="bf16", kernel="humming",
    ),
    "w4a8": FormatSpec(
        name="w4a8", weight_bits=4, group_size=GROUP_SIZE, qmin=-8, qmax=7,
        activations="fp8_e4m3_dynamic_per_token", kernel="cutlass_w4a8",
    ),
}


@dataclass(frozen=True)
class ModelSpec:
    key: str
    dirname: str              # under the models root
    family: str               # "llama" or "qwen3_5"
    text_prefix: str          # prefix of the language-model tensors in the checkpoint
    target_regex: str         # module names (checkpoint naming) that are quantized
    # tensors of the checkpoint that belong to neither the language model nor the
    # LM head (vision tower, multi-token-prediction head). They are not used by the
    # text evaluation and the verifier always copies them from the original.
    ignored_prefixes: tuple = field(default_factory=tuple)


MODELS = {
    "r1llama-8b": ModelSpec(
        key="r1llama-8b",
        dirname="DeepSeek-R1-Distill-Llama-8B",
        family="llama",
        text_prefix="model.",
        target_regex=r"^model\.layers\.\d+\.(self_attn\.(q|k|v|o)_proj|mlp\.(gate|up|down)_proj)$",
    ),
    "qwen35-9b": ModelSpec(
        key="qwen35-9b",
        dirname="Qwen3.5-9B",
        family="qwen3_5",
        text_prefix="model.language_model.",
        target_regex=(
            r"^model\.language_model\.layers\.\d+\."
            r"(self_attn\.(q|k|v|o)_proj"
            r"|linear_attn\.(in_proj_qkv|in_proj_z|out_proj)"
            r"|mlp\.(gate|up|down)_proj)$"
        ),
        ignored_prefixes=("model.visual.", "mtp."),
    ),
}

# setting label -> (model key, format key)
SETTINGS = {
    "qwen35-9b-w3a16": ("qwen35-9b", "w3a16"),
    "qwen35-9b-w4a8": ("qwen35-9b", "w4a8"),
    "r1llama-8b-w3a16": ("r1llama-8b", "w3a16"),
    "r1llama-8b-w4a8": ("r1llama-8b", "w4a8"),
}


def setting(label: str) -> tuple[ModelSpec, FormatSpec]:
    if label not in SETTINGS:
        raise KeyError(f"unknown setting {label!r}; known: {sorted(SETTINGS)}")
    m, f = SETTINGS[label]
    return MODELS[m], FORMATS[f]


def is_target(model: ModelSpec, module_name: str) -> bool:
    return re.match(model.target_regex, module_name) is not None


def split_checkpoint_keys(model: ModelSpec, keys) -> tuple[list[str], list[str], list[str]]:
    """Partition checkpoint tensor names into (targets, remainder, ignored).

    targets   : module names (without '.weight') of the quantized Linear layers
    remainder : tensor names that stay BF16 and are part of the text model
                (embeddings, norms, LM head, small GDN tensors, ...)
    ignored   : tensors the text evaluation never uses (always taken from the original)
    """
    targets, remainder, ignored = [], [], []
    for k in sorted(keys):
        if any(k.startswith(p) for p in model.ignored_prefixes):
            ignored.append(k)
        elif k.endswith(".weight") and is_target(model, k[: -len(".weight")]):
            targets.append(k[: -len(".weight")])
        else:
            remainder.append(k)
    return targets, remainder, ignored


# ----------------------------------------------------------------------------- grid helpers

def dequantize(codes: torch.Tensor, scales: torch.Tensor, group_size: int = GROUP_SIZE) -> torch.Tensor:
    """codes [out, in] (integer), scales [out, in // g] -> dense float32 weight."""
    out_f, in_f = codes.shape
    s = scales.float().repeat_interleave(group_size, dim=1)[:, :in_f]
    return codes.float() * s


def rtn_codes(weight: torch.Tensor, scales: torch.Tensor, fmt: FormatSpec) -> torch.Tensor:
    """Round-to-nearest codes of `weight` on the grid given by `scales`."""
    s = scales.float().repeat_interleave(fmt.group_size, dim=1)[:, : weight.shape[1]]
    return torch.clamp(torch.round(weight.float() / s), fmt.qmin, fmt.qmax).to(torch.int8)


def absmax_scales(weight: torch.Tensor, fmt: FormatSpec) -> torch.Tensor:
    """The plain symmetric per-group scale max|w| / ((qmax - qmin) / 2)."""
    out_f, in_f = weight.shape
    g = weight.float().reshape(out_f, in_f // fmt.group_size, fmt.group_size)
    amax = g.abs().amax(dim=-1).clamp(min=1e-8)
    return (amax / ((fmt.qmax - fmt.qmin) / 2.0)).to(fmt.scale_dtype)


def kernel_effective_scales(scales: torch.Tensor, fmt: FormatSpec) -> torch.Tensor:
    """The group scales the serving kernel actually multiplies by.

    W3A16 (Humming): the BF16 scales themselves.
    W4A8 (CUTLASS): per output row r, s_r = max_g |scale[r, g]| / 448; the kernel
    stores fp8(fp8(scale / s_r) / 8) and multiplies by 8 * s_r (FP32), i.e. the
    scales pass through two E4M3 roundings. Mirrors vLLM's
    `convert_bf16_scales_to_fp8` + `CutlassW4A8LinearKernel`.
    """
    sc = scales.to(torch.bfloat16).float()
    if not fmt.act_fp8:
        return sc
    fp8 = torch.float8_e4m3fn
    fmax = torch.finfo(fp8).max
    row = sc.abs().amax(dim=1, keepdim=True).clamp(min=1e-12) / fmax
    q = (sc / row).clamp(-fmax, fmax).to(fp8).float()
    q = (q / 8.0).to(fp8).float()
    return q * (row * 8.0)
