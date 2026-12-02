"""OAT: Ordered Action Tokenization (the praxis-vla implementation of the full paper).

PROVENANCE
  method : Liu et al., "Ordered Action Tokens for Visuomotor Policy Learning",
           arXiv:2607.21670. A transformer autoencoder turns an action chunk (H_a
           steps) into H_l ordered latent tokens: learned register queries attend to
           the embedded chunk with a causal mask among themselves (token i sees only
           registers <= i), each register is projected to 4 dims and finite-scalar
           quantised (FSQ [8, 8, 6, 5] = 1920 codes). The decoder is trained with
           nested ("prefix") dropout: a random power-of-two prefix of the latents is
           kept and the rest is replaced by a learned MASK embedding, so any prefix
           decodes to a coarse chunk and every extra token refines it. The policy emits
           the H_l tokens one by one ("OAT16 token-wise", Sec. 6.3.2).
  code   : Chaoqi-LIU/praxis-vla (the paper's maintained code base),
           ported verbatim and inlined (paths under src/praxis/):
             codecs/tokens/oat/tokenizer.py:24-92      OATTokenizer (tokenize / detokenize)
             codecs/tokens/oat/prefix.py:17-67         prefix strings -> zero-padded + keep_k
             codecs/tokens/core/autoencoder.py:49-80   loss = MSE(recon, norm actions)
             codecs/latents/oat/autoencoder.py:21-149  OATAutoencoder (_decay_weight_decay = 0)
             codecs/latents/oat/modeling.py:41-411     LinearLayer, LinearHead, SampleEmbedder,
                                                       MaskedNestedDropout, RegisterQueryEncoder,
                                                       SinglePassDecoder
             codecs/latents/oat/schedule.py:26-146     pow2 sizes, unit schedule, register mask
             nn/quantization/fsq.py:26-182             FiniteScalarQuantization
             nn/architectures/transformer.py:26-222    TransformerDecoder + init
             nn/blocks/transformer_block.py:246-471    DecoderBlock
             nn/blocks/attention.py:20-140             Self/CrossAttention (qk RMSNorm, SDPA)
             nn/blocks/mlp.py:40-63                    GatedMlp (SwiGLU)
             nn/layers/norm.py:35-60                   Fp32RMSNorm
             nn/layers/drop_path.py                    DropPath (rate 0: never active)
             nn/embeddings/positional/sinusoid.py      1-D interleaved sin/cos embedding
             codecs/core/base.py:212-297 + core/normalizer.py + lerobot==0.4.4
             processor/normalize_processor.py:340-358  MIN_MAX action normalisation
           Unchanged except: torch.compiler.disable decorators dropped (no-op in eager),
           only the 1-D branch of SinusoidPosEmbed and the 'absolute' scaling kept, the
           Hub / PolicyIO / checkpoint plumbing dropped. Module names are upstream's, so
           an upstream OATTokenizer state_dict loads into this port with strict=True.
  config : configs/codecs/tokens/oat.yaml: emb_dim 256, head_dim 32 (= 8 heads),
           encoder_depth 6, decoder_depth 6, dropout 0.1, latent_dropout_mode pow2,
           quantizer_levels [8, 8, 6, 5], drop_quant_p 0, corrupt_tokens_p 0 (so token
           corruption never fires); paper App. C.2 (6 layers, 8 heads, dim 256, FSQ
           [8,8,6,5]). action_horizon = H (spec.horizon). latent_horizon:
             chunk32: 16 = oat.yaml's latent_horizon and the paper's VLM token count
                      (Sec. 4.4 "H_l = 16 in our VLM experiments"; OAT16 token-wise).
             chunk8 : 8 = min(16, H). The paper's horizon sweep (Sec. 6.4.2) trains
                      H_a = 8 with H_l in {1, 2, 4, 8}: 8 is its largest H_l at H_a = 8,
                      it keeps the pow2 schedule valid (a power of two) and does not ask
                      for more latent tokens than actions. No praxis config or paper
                      table gives a VLM H_l for an 8-step chunk.
           Training recipe = Hydra composition of configs/train_codecs.yaml:
           trainer/common.yaml (EMA 0.995 on parameters, bf16 autocast, clip 1.0,
           AdamW eps 1e-8) overridden by train_recipe/codecs/default.yaml, which is
           composed later at the global level (max_steps 300000, batch 512, lr 5e-5,
           weight_decay 0, betas (0.9, 0.95), lr_scheduler constant, warmup_steps 200;
           paper App. C.4 Table 8: AdamW 5e-5, batch 512, constant, WD 0, clip 1.0);
           seed 42 (train_codecs.yaml). Optimiser groups = split_decay_param_groups with
           decay WD 0 (OATAutoencoder._decay_weight_decay); schedule =
           training/core/lr_schedulers.py:get_constant_warmup_scheduler (LambdaLR,
           step/200 during warm-up); step = training/core/trainer.py:train_step (autocast
           forward, backward, clip_grad_norm_ 1.0, AdamW step, zero_grad, scheduler step,
           EMAModel.update = shadow.lerp_(param, 1 - 0.995)). The exported tokenizer
           carries the EMA weights (checkpoints are saved with apply_ema_weights).
  string : exactly H_l codes in [0, 1920) (allowed_codes), then the end. decode = the
           codec's detokenize: a string of k < H_l codes is decoded by the paper's prefix
           decoding (zero-pad, decode_keep_k = k, i.e. MASK the missing tokens); longer
           strings are cut to H_l; codes >= 1920 (never emitted under the mask) are clipped.
  departures:
           * steps (FAITHFUL):
             the recipe's 300k steps at batch 512, on one GPU as upstream's trainer runs
             (praxis-train device=cuda). One step costs ~27 ms compiled on an H100, so the
             fit takes ~2-2.5 h; the fit stage's limit covers it. No wall-clock
             cap: a run that cannot finish fails instead of being truncated.
             The loss is wrapped in torch.compile (same math, fused
             kernels; ~1.8x faster steps; falls back to eager if the graph
             cannot be built). The eager step is bitwise identical to the upstream loop.
           * data: the harness's training chunks (all frames of the train[:95%] split,
             normalised as the VLA sees them), reshuffled every epoch, instead of the
             LeRobot LIBERO frames through the episode-aware sampler. Upstream drops the
             last H-1 frames of every episode (no padded chunks); here the padded tail
             chunks are kept because the VLA is trained on them and must encode them.
             MIN_MAX stats are fit on these chunks inside fit().
           * checkpoint: the final EMA weights; upstream additionally keeps the 3 best
             EMA checkpoints by validation reconstruction MSE (5% held-out episodes).
           * encode memo: encoding runs on the CPU for every VLA training sample, so fit
             also encodes every training chunk once (batched, GPU, fp32, TF32 off) and
             stores the codes keyed by a 64-bit hash of the chunk's bytes; chunks whose
             pre-rounding FSQ value lies within 1e-4 of a rounding boundary are re-encoded
             with the CPU single-chunk path, so a hit returns exactly what the network on
             the CPU returns. Misses run the network.
"""

_FILE = "minivla/taskkit/custom_action_tokenizer.py"

_CONTENT = '''\
import hashlib
import math
import random
import time
from collections.abc import Callable, Sequence
from contextlib import nullcontext
from functools import lru_cache, partial
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from torch.nn.init import trunc_normal_

from taskkit.atok_runtime import ActionChunkTokenizer, TokenizerSpec


# =============================================================================
# praxis-vla, ported verbatim (src/praxis/...). See the edit's PROVENANCE.
# =============================================================================

# --- nn/layers/norm.py ---------------------------------------------------------
class Fp32RMSNorm(nn.Module):
    """RMSNorm with fp32 statistics and optional affine scale."""

    def __init__(self, normalized_shape, eps: float = 1e-6, elementwise_affine: bool = True) -> None:
        super().__init__()
        if isinstance(normalized_shape, int):
            normalized_shape = (normalized_shape,)
        self.normalized_shape = tuple(normalized_shape)
        self.eps = float(eps)
        self.elementwise_affine = bool(elementwise_affine)
        if self.elementwise_affine:
            self.weight = nn.Parameter(torch.ones(self.normalized_shape))
        else:
            self.register_parameter("weight", None)

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        dims = tuple(range(-len(self.normalized_shape), 0))
        x = input.float()
        variance = x.pow(2).mean(dim=dims, keepdim=True)
        output = x * torch.rsqrt(variance + self.eps)
        if self.weight is not None:
            output = output * self.weight.float()
        return output.to(dtype=input.dtype)


_DEFAULT_NORM_LAYER = partial(Fp32RMSNorm, elementwise_affine=False)


# --- nn/layers/drop_path.py ----------------------------------------------------
def drop_path(x: torch.Tensor, drop_prob: float = 0.0, training: bool = False) -> torch.Tensor:
    if drop_prob == 0.0 or not training:
        return x
    keep_prob = 1.0 - float(drop_prob)
    mask_shape = (x.shape[0],) + (1,) * (x.ndim - 1)
    keep_mask = torch.empty(mask_shape, dtype=x.dtype, device=x.device).bernoulli_(keep_prob)
    return x * keep_mask.div(keep_prob)


class DropPath(nn.Module):
    def __init__(self, drop_prob: float = 0.0) -> None:
        super().__init__()
        self.drop_prob = float(drop_prob)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return drop_path(x, self.drop_prob, self.training)


# --- nn/blocks/mlp.py ----------------------------------------------------------
class Mlp(nn.Module):
    def __init__(self, in_features, hidden_features=None, out_features=None,
                 act_layer=nn.GELU, drop: float = 0.0, bias: bool = True) -> None:
        super().__init__()
        hidden_features = int(hidden_features or in_features)
        out_features = int(out_features or in_features)
        self.fc1 = nn.Linear(in_features, hidden_features, bias=bias)
        self.act = act_layer()
        self.fc2 = nn.Linear(hidden_features, out_features, bias=bias)
        self.drop = nn.Dropout(drop)

    def forward(self, x: Tensor) -> Tensor:
        return self.drop(self.fc2(self.act(self.fc1(x))))


class GatedMlp(nn.Module):
    """SwiGLU-style feed-forward network with separate gate projection."""

    def __init__(self, in_features, hidden_features=None, out_features=None,
                 act_layer=nn.SiLU, drop: float = 0.0, bias: bool = True) -> None:
        super().__init__()
        out_features = int(out_features or in_features)
        hidden_features = int(2 * (hidden_features or in_features) / 3)
        self.fc1 = nn.Linear(in_features, hidden_features, bias=bias)
        self.act = act_layer()
        self.fc2 = nn.Linear(hidden_features, out_features, bias=bias)
        self.fc3 = nn.Linear(in_features, hidden_features, bias=bias)
        self.drop = nn.Dropout(drop)

    def forward(self, x: Tensor) -> Tensor:
        return self.drop(self.fc2(self.act(self.fc1(x)) * self.fc3(x)))


# --- nn/blocks/attention.py ----------------------------------------------------
class Attention(nn.Module):
    """Shared scaled-dot-product attention core."""

    def __init__(self, dim: int, num_heads: int = 8, proj_bias: bool = False, proj_drop: float = 0.0,
                 qk_norm: bool = True, norm_layer=_DEFAULT_NORM_LAYER) -> None:
        super().__init__()
        if dim % num_heads != 0:
            raise ValueError(f"dim={dim} must be divisible by num_heads={num_heads}.")
        self.num_heads = int(num_heads)
        self.head_dim = dim // self.num_heads
        self.proj = nn.Linear(dim, dim, bias=proj_bias)
        self.proj_drop = nn.Dropout(proj_drop)
        if qk_norm:
            self.q_norm = norm_layer(self.head_dim)
            self.k_norm = norm_layer(self.head_dim)
        else:
            self.q_norm = nn.Identity()
            self.k_norm = nn.Identity()

    def _split_heads(self, x: torch.Tensor) -> torch.Tensor:
        batch, seq_len, _ = x.shape
        return x.view(batch, seq_len, self.num_heads, self.head_dim).transpose(1, 2)

    def _merge_heads(self, x: torch.Tensor) -> torch.Tensor:
        batch, _, seq_len, _ = x.shape
        return x.transpose(1, 2).reshape(batch, seq_len, self.num_heads * self.head_dim)

    def _attend(self, q, k, v, block_mask=None) -> torch.Tensor:
        q = self.q_norm(self._split_heads(q))
        k = self.k_norm(self._split_heads(k))
        v = self._split_heads(v)
        attended = F.scaled_dot_product_attention(q, k, v, attn_mask=block_mask)
        return self.proj_drop(self.proj(self._merge_heads(attended)))


class SelfAttention(Attention):
    """Self-attention with a fused QKV projection."""

    def __init__(self, dim: int, num_heads: int = 8, qkv_bias: bool = False, proj_bias: bool = False,
                 proj_drop: float = 0.0, qk_norm: bool = True, norm_layer=_DEFAULT_NORM_LAYER) -> None:
        super().__init__(dim=dim, num_heads=num_heads, proj_bias=proj_bias, proj_drop=proj_drop,
                         qk_norm=qk_norm, norm_layer=norm_layer)
        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)

    def forward(self, x, block_mask=None, **kwargs):
        del kwargs
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        return self._attend(q, k, v, block_mask=block_mask)


class CrossAttention(Attention):
    """Cross-attention with separate query and fused key/value projections."""

    def __init__(self, dim: int, num_heads: int = 8, qkv_bias: bool = False, proj_bias: bool = False,
                 proj_drop: float = 0.0, qk_norm: bool = True, norm_layer=_DEFAULT_NORM_LAYER) -> None:
        super().__init__(dim=dim, num_heads=num_heads, proj_bias=proj_bias, proj_drop=proj_drop,
                         qk_norm=qk_norm, norm_layer=norm_layer)
        self.q_proj = nn.Linear(dim, dim, bias=qkv_bias)
        self.kv_proj = nn.Linear(dim, dim * 2, bias=qkv_bias)

    def forward(self, x, context, block_mask=None, **kwargs):
        del kwargs
        q = self.q_proj(x)
        k, v = self.kv_proj(context).chunk(2, dim=-1)
        return self._attend(q, k, v, block_mask=block_mask)


# --- nn/blocks/transformer_block.py --------------------------------------------
def _resolve_num_heads(*, dim: int, num_heads, head_dim) -> int:
    if num_heads is None and head_dim is None:
        raise ValueError("Either num_heads or head_dim must be provided.")
    if num_heads is None:
        if dim % head_dim != 0:
            raise ValueError(f"dim={dim} must be divisible by head_dim={head_dim}.")
        return dim // head_dim
    return int(num_heads)


def _drop_path_module(drop_path: float) -> nn.Module:
    return DropPath(drop_path) if drop_path > 0.0 else nn.Identity()


class DecoderBlock(nn.Module):
    """Pre-norm decoder block with optional self-attention and cross-attention."""

    def __init__(self, dim: int, num_heads=None, head_dim=None, mlp_ratio: float = 4.0,
                 qkv_bias: bool = False, proj_bias: bool = False, mlp_bias: bool = False,
                 drop: float = 0.0, drop_path: float = 0.0, act_layer=nn.GELU,
                 norm_layer=_DEFAULT_NORM_LAYER, gated_mlp: bool = False, qk_norm: bool = False,
                 enable_self_attn: bool = True, **kwargs) -> None:
        super().__init__()
        del kwargs
        self.dim = int(dim)
        self.enable_self_attn = bool(enable_self_attn)
        resolved_heads = _resolve_num_heads(dim=self.dim, num_heads=num_heads, head_dim=head_dim)
        self.norm1 = norm_layer(self.dim)
        self.self_attn = None
        if self.enable_self_attn:
            self.self_attn = SelfAttention(self.dim, num_heads=resolved_heads, qkv_bias=qkv_bias,
                                           proj_bias=proj_bias, proj_drop=drop, qk_norm=qk_norm,
                                           norm_layer=norm_layer)
        self.cross_attn = CrossAttention(self.dim, num_heads=resolved_heads, qkv_bias=qkv_bias,
                                         proj_bias=proj_bias, proj_drop=drop, qk_norm=qk_norm,
                                         norm_layer=norm_layer)
        self.query_norm = norm_layer(self.dim)
        self.context_norm = norm_layer(self.dim)
        self.drop_path = _drop_path_module(drop_path)
        self.norm2 = norm_layer(self.dim)
        mlp_cls = GatedMlp if gated_mlp else Mlp
        self.mlp = mlp_cls(in_features=self.dim, hidden_features=int(self.dim * mlp_ratio),
                           act_layer=act_layer, bias=mlp_bias, drop=drop)

    def forward(self, x, context, block_mask=None, context_block_mask=None, **kwargs):
        del kwargs
        if self.self_attn is not None:
            x = x + self.drop_path(self.self_attn(self.norm1(x), block_mask=block_mask))
        x = x + self.drop_path(self.cross_attn(self.query_norm(x), self.context_norm(context),
                                               block_mask=context_block_mask))
        x = x + self.drop_path(self.mlp(self.norm2(x)))
        return x


# --- nn/architectures/transformer.py -------------------------------------------
def _zero_query_projection(module: nn.Module) -> None:
    if isinstance(module, SelfAttention):
        query_dim = module.qkv.out_features // 3
        nn.init.zeros_(module.qkv.weight[:query_dim])
        if module.qkv.bias is not None:
            nn.init.zeros_(module.qkv.bias[:query_dim])
    elif isinstance(module, CrossAttention):
        nn.init.zeros_(module.q_proj.weight)
        if module.q_proj.bias is not None:
            nn.init.zeros_(module.q_proj.bias)


def _init_transformer_module(module: nn.Module, *, name: str, weight_init_style: str) -> None:
    if isinstance(module, nn.Linear):
        if "adaLN_modulation" in name:
            nn.init.zeros_(module.weight)
        elif weight_init_style == "xavier":
            nn.init.xavier_uniform_(module.weight)
        elif weight_init_style == "trunc_normal":
            nn.init.trunc_normal_(module.weight, std=0.02)
        else:
            raise ValueError(f"Unsupported weight init: {weight_init_style}")
        if module.bias is not None:
            nn.init.zeros_(module.bias)
    elif isinstance(module, nn.LayerNorm):
        if module.weight is not None:
            nn.init.ones_(module.weight)
        if module.bias is not None:
            nn.init.zeros_(module.bias)


class TransformerDecoder(nn.Module):
    """Stack of decoder blocks with cross-attention to a context sequence."""

    def __init__(self, dim: int = 768, depth: int = 12, head_dim: int = 64, mlp_ratio: float = 4.0,
                 qkv_bias: bool = False, proj_bias: bool = False, mlp_bias: bool = False,
                 drop: float = 0.0, drop_path_rate: float = 0.0, act_layer=nn.SiLU,
                 norm_layer=_DEFAULT_NORM_LAYER, gated_mlp: bool = True, qk_norm: bool = True,
                 weight_init_style: str = "xavier", zero_init_query_proj: bool = False,
                 enable_self_attn: bool = True) -> None:
        super().__init__()
        drop_rates = torch.linspace(0, drop_path_rate, depth).tolist()
        self.blocks = nn.ModuleList([
            DecoderBlock(dim=dim, head_dim=head_dim, mlp_ratio=mlp_ratio, qkv_bias=qkv_bias,
                         proj_bias=proj_bias, mlp_bias=mlp_bias, drop=drop,
                         drop_path=float(drop_rates[idx]), act_layer=act_layer,
                         norm_layer=norm_layer, gated_mlp=gated_mlp, qk_norm=qk_norm,
                         enable_self_attn=enable_self_attn)
            for idx in range(depth)
        ])
        self.weight_init_style = weight_init_style
        self.zero_init_query_proj = bool(zero_init_query_proj)
        self.init_weights_sp()

    def init_weights_sp(self) -> None:
        for name, module in self.named_modules():
            _init_transformer_module(module, name=name, weight_init_style=self.weight_init_style)
        if self.zero_init_query_proj:
            for module in self.modules():
                _zero_query_projection(module)

    def forward(self, x, context, block_mask=None, context_block_mask=None):
        for block in self.blocks:
            x = block(x, context=context, block_mask=block_mask, context_block_mask=context_block_mask)
        return x


# --- nn/embeddings/positional/sinusoid.py (1-D, absolute) ----------------------
def _build_interleaved_sincos(pos: torch.Tensor, dim: int, temperature: float) -> torch.Tensor:
    if dim % 2 != 0:
        raise ValueError(f"dim must be even for sin/cos interleaving, got {dim}.")
    scale = -math.log(temperature) / dim
    div_term = torch.exp(torch.arange(0, dim, 2, device=pos.device, dtype=pos.dtype) * scale)
    angles = pos.unsqueeze(-1) * div_term
    emb = torch.empty(*angles.shape[:-1], dim, device=pos.device, dtype=pos.dtype)
    emb[..., 0::2] = torch.sin(angles)
    emb[..., 1::2] = torch.cos(angles)
    return emb


def build_1d_sinusoid_pos_embed(length: int, dim: int = 1024, *, temperature: float = 10000.0,
                                device=None, dtype=torch.float32) -> torch.Tensor:
    pos = torch.arange(length, device=device, dtype=dtype)
    return _build_interleaved_sincos(pos, dim, temperature).unsqueeze(0)


class SinusoidPosEmbed(nn.Module):
    """Fixed sinusoid absolute position embeddings shaped [1, L, D]."""

    def __init__(self, dim: int, max_shape: Sequence[int], *, temperature: float = 10000.0) -> None:
        super().__init__()
        if len(max_shape) != 1:
            raise NotImplementedError("this port keeps the 1-D embedding only")
        self.dim = int(dim)
        self.max_shape = tuple(int(size) for size in max_shape)
        self.temperature = float(temperature)
        self.register_buffer("pos_embed", build_1d_sinusoid_pos_embed(
            self.max_shape[0], dim=self.dim, temperature=self.temperature), persistent=True)

    def forward(self, shape, *, device=None, dtype=None) -> torch.Tensor:
        shape = tuple(int(size) for size in shape)
        if shape[0] > self.max_shape[0]:
            raise ValueError(f"Requested shape {shape} exceeds max_shape {self.max_shape}.")
        pos_embed = self.pos_embed[:, : shape[0], :]
        if device is not None or dtype is not None:
            return pos_embed.to(device=device or pos_embed.device, dtype=dtype or pos_embed.dtype)
        return pos_embed


# --- codecs/latents/oat/schedule.py --------------------------------------------
@lru_cache(maxsize=128)
def is_power_of_two(value: int) -> bool:
    n = int(value)
    return n > 0 and (n & (n - 1)) == 0


@lru_cache(maxsize=128)
def powers_of_two(start: int, end: int) -> tuple:
    lo, hi = int(start), int(end)
    if lo <= 0 or hi < lo:
        return ()
    return tuple(2**i for i in range(lo.bit_length() - 1, hi.bit_length()))


def unit_register_schedule(latent_horizon: int) -> tuple:
    """OAT's unit register schedule."""
    return (1,) * int(latent_horizon)


def create_register_schedule_mask(register_schedule, device) -> torch.Tensor:
    """A register attends to every earlier schedule level and to itself (unit schedule:
    the causal lower-triangular mask)."""
    return _create_register_schedule_mask_cached(tuple(int(v) for v in register_schedule), str(device))


@lru_cache(maxsize=128)
def _create_register_schedule_mask_cached(register_schedule: tuple, device: str) -> torch.Tensor:
    level_ids = torch.repeat_interleave(
        torch.arange(len(register_schedule), dtype=torch.long, device=device),
        torch.as_tensor(register_schedule, dtype=torch.long, device=device))
    positions = torch.arange(int(sum(register_schedule)), dtype=torch.long, device=device)
    earlier_levels = level_ids.unsqueeze(0) < level_ids.unsqueeze(1)
    same_register = positions.unsqueeze(0) == positions.unsqueeze(1)
    return earlier_levels | same_register


# --- codecs/latents/oat/modeling.py --------------------------------------------
def _str_to_dtype(value):
    if value is None:
        return None
    if isinstance(value, torch.dtype):
        return value
    mapping = {"float16": torch.float16, "fp16": torch.float16, "float32": torch.float32,
               "fp32": torch.float32, "float64": torch.float64, "bf16": torch.bfloat16,
               "bfloat16": torch.bfloat16}
    return mapping[str(value).strip().lower()]


def _get_autocast_context(x, dtype_override):
    if isinstance(x, (list, tuple)):
        if len(x) == 0:
            return nullcontext()
        device_type = x[0].device.type
    else:
        device_type = x.device.type
    if dtype_override is None or dtype_override == torch.float32:
        return nullcontext()
    return torch.autocast(device_type=device_type, dtype=dtype_override, enabled=True)


class LinearLayer(nn.Module):
    def __init__(self, dim_in: int, dim_out: int, weight_init_style: str = "xavier",
                 dtype_override=None, proj_bias: bool = True):
        super().__init__()
        self.dim_in, self.dim_out = int(dim_in), int(dim_out)
        self.dtype_override = _str_to_dtype(dtype_override)
        self.proj = nn.Linear(self.dim_in, self.dim_out, bias=proj_bias)
        self.weight_init_style = weight_init_style
        self.init_weights_sp()

    def init_weights_sp(self) -> None:
        if self.weight_init_style == "zero":
            nn.init.constant_(self.proj.weight, 0)
        elif self.weight_init_style == "xavier":
            nn.init.xavier_uniform_(self.proj.weight)
        elif self.weight_init_style == "trunc_normal":
            nn.init.trunc_normal_(self.proj.weight, std=0.02)
        if self.proj.bias is not None:
            nn.init.constant_(self.proj.bias, 0)

    def forward(self, x):
        with _get_autocast_context(x, self.dtype_override):
            return self.proj(x)


class LinearHead(nn.Module):
    def __init__(self, dim: int, dim_out: int, weight_init_style: str = "zero",
                 norm_layer=_DEFAULT_NORM_LAYER, dtype_override=None, proj_bias: bool = True):
        super().__init__()
        self.dim_in, self.dim_out = int(dim), int(dim_out)
        self.dtype_override = _str_to_dtype(dtype_override)
        self.norm = norm_layer(self.dim_in) if norm_layer is not None else nn.Identity()
        self.proj = nn.Linear(self.dim_in, self.dim_out, bias=proj_bias)
        self.weight_init_style = weight_init_style
        self.init_weights_sp()

    def init_weights_sp(self) -> None:
        for name, module in self.named_modules():
            if isinstance(module, nn.Linear):
                if self.weight_init_style == "zero" or "adaLN_modulation" in name:
                    nn.init.constant_(module.weight, 0)
                elif self.weight_init_style == "xavier":
                    nn.init.xavier_uniform_(module.weight)
                elif self.weight_init_style == "trunc_normal":
                    nn.init.trunc_normal_(module.weight, std=0.02)
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)
            elif isinstance(module, nn.LayerNorm):
                if module.weight is not None:
                    nn.init.constant_(module.weight, 1.0)
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)

    def forward(self, x):
        with _get_autocast_context(x, self.dtype_override):
            return self.proj(self.norm(x))


class SampleEmbedder(nn.Module):
    def __init__(self, dim_in: int, dim_out=None, weight_init_style: str = "xavier"):
        super().__init__()
        self.dim_in = int(dim_in)
        self.dim_out = int(dim_out) if dim_out is not None else None
        if self.dim_out is not None:
            self.patch_proj = nn.Linear(self.dim_in, self.dim_out, bias=True)
        else:
            self.dim_out = self.dim_in
            self.patch_proj = nn.Identity()
        self.weight_init_style = weight_init_style
        self.init_weights_sp()

    def init_weights_sp(self) -> None:
        patch_proj = self.patch_proj
        if not isinstance(patch_proj, nn.Linear):
            return
        if self.weight_init_style == "zero":
            nn.init.constant_(patch_proj.weight, 0)
        elif self.weight_init_style == "xavier":
            nn.init.xavier_uniform_(patch_proj.weight)
        elif self.weight_init_style == "trunc_normal":
            nn.init.trunc_normal_(patch_proj.weight, std=0.02)
        if patch_proj.bias is not None:
            nn.init.constant_(patch_proj.bias, 0)

    def forward(self, x):
        return self.patch_proj(x)


@lru_cache(maxsize=128)
def _compute_power_biased_weights(sample_horizon: int, power: float, device: str) -> torch.Tensor:
    weights = torch.arange(1, sample_horizon + 1, dtype=torch.float32, device=device) ** power
    return weights / weights.sum()


class MaskedNestedDropout(nn.Module):
    """Nested latent dropout for prefix-trained OAT-family decoders."""

    def __init__(self, dim: int, size_sampling_mode: str = "uniform"):
        super().__init__()
        self.dim = int(dim)
        self.size_sampling_mode = size_sampling_mode
        if self.size_sampling_mode != "disable":
            self.dropout_mask_token = nn.Parameter(torch.randn(self.dim), requires_grad=True)
            trunc_normal_(self.dropout_mask_token, std=0.02)

    def sample_keep_k(self, batch_size: int, sample_horizon: int, device) -> torch.Tensor:
        if self.size_sampling_mode == "uniform":
            keep_ks = torch.randint(low=1, high=sample_horizon + 1, size=(batch_size,), device=device)
        elif self.size_sampling_mode == "pow2":
            if not is_power_of_two(sample_horizon):
                raise ValueError("pow2 nested dropout requires a power-of-two latent horizon.")
            pow2_vals = torch.tensor(powers_of_two(1, sample_horizon), device=device)
            idx = torch.randint(0, len(pow2_vals), (batch_size,), device=device)
            keep_ks = pow2_vals[idx]
        elif self.size_sampling_mode == "uniform_pow2":
            ks = torch.randint(1, sample_horizon + 1, (batch_size,), device=device)
            keep_ks = torch.pow(2, torch.ceil(torch.log2(ks.float()))).to(dtype=ks.dtype)
        elif self.size_sampling_mode.endswith("_biased"):
            power = {"linear_biased": 1.0, "quadratic_biased": 2.0, "cubic_biased": 3.0}[self.size_sampling_mode]
            weights = _compute_power_biased_weights(sample_horizon, power, str(device))
            keep_ks = torch.multinomial(weights, batch_size, replacement=True) + 1
        else:
            raise ValueError(f"size_sampling_mode {self.size_sampling_mode} not defined.")
        return keep_ks

    def forward(self, x: torch.Tensor, decode_keep_k=None) -> torch.Tensor:
        if self.size_sampling_mode == "disable":
            return x
        batch_size, horizon, _ = x.shape
        mask_token = self.dropout_mask_token.to(device=x.device, dtype=x.dtype)
        mask = None
        if decode_keep_k is not None:
            mask = torch.tensor(decode_keep_k, device=x.device).unsqueeze(1) <= torch.arange(
                horizon, device=x.device).unsqueeze(0)
        elif self.training:
            keep_ks = self.sample_keep_k(batch_size, horizon, x.device)
            mask = keep_ks.unsqueeze(1) <= torch.arange(horizon, device=x.device).unsqueeze(0)
        if mask is None:
            return x
        return torch.where(mask.unsqueeze(-1), mask_token.view(1, 1, -1), x)


class RegisterQueryEncoder(nn.Module):
    """Schedule-aware register-query encoder for OAT-family codecs."""

    def __init__(self, sample_dim: int, sample_horizon: int, emb_dim: int, head_dim: int, depth: int,
                 pdropout: float, latent_dim: int, register_schedule):
        super().__init__()
        schedule = tuple(int(v) for v in register_schedule)
        self.sample_emb = SampleEmbedder(sample_dim, emb_dim)
        self.pos_emb = SinusoidPosEmbed(emb_dim, max_shape=[sample_horizon])
        self.registers = nn.Parameter(torch.randn(sum(schedule), emb_dim))
        self.register_pos_emb = SinusoidPosEmbed(emb_dim, max_shape=[sum(schedule)])
        self.transformer = TransformerDecoder(dim=emb_dim, depth=depth, head_dim=head_dim, drop=pdropout)
        self.head = LinearHead(emb_dim, latent_dim)
        self.register_schedule = schedule
        self.latent_horizon = sum(schedule)

    def forward(self, sample: torch.Tensor) -> torch.Tensor:
        batch_size, _, _ = sample.shape
        sample_emb = self.sample_emb(sample)
        sample_emb = sample_emb + self.pos_emb([sample.shape[1]], device=sample_emb.device,
                                               dtype=sample_emb.dtype)
        registers = self.registers.unsqueeze(0).expand(batch_size, -1, -1)
        registers = registers + self.register_pos_emb([self.latent_horizon], device=registers.device,
                                                      dtype=registers.dtype)
        register_mask = create_register_schedule_mask(self.register_schedule, sample.device)
        x = self.transformer(x=registers, context=sample_emb, block_mask=register_mask,
                             context_block_mask=None)
        return self.head(x)


class SinglePassDecoder(nn.Module):
    """OAT-family decoder with latent-only action cross-attention."""

    def __init__(self, sample_dim: int, sample_horizon: int, emb_dim: int, head_dim: int, depth: int,
                 pdropout: float, latent_dropout_mode: str, latent_dim: int, latent_horizon: int):
        super().__init__()
        self.sample_pos_emb = SinusoidPosEmbed(emb_dim, max_shape=[sample_horizon])
        self.latent_pos_emb = SinusoidPosEmbed(emb_dim, max_shape=[latent_horizon])
        self.nested_dropout = MaskedNestedDropout(emb_dim, size_sampling_mode=latent_dropout_mode)
        self.decoder = TransformerDecoder(dim=emb_dim, depth=depth, head_dim=head_dim, drop=pdropout,
                                          enable_self_attn=False)
        self.latent_proj = LinearLayer(latent_dim, emb_dim)
        self.head = LinearHead(emb_dim, sample_dim)
        self.sample_dim = int(sample_dim)
        self.sample_horizon = int(sample_horizon)
        self.latent_horizon = int(latent_horizon)
        self.emb_dim = int(emb_dim)

    def forward(self, latents: torch.Tensor, decode_keep_k=None) -> torch.Tensor:
        latents = self.latent_proj(latents)
        x = self.sample_pos_emb([self.sample_horizon], device=latents.device,
                                dtype=latents.dtype).expand(latents.shape[0], -1, -1)
        latents = self.nested_dropout(latents, decode_keep_k=decode_keep_k)
        latents = latents + self.latent_pos_emb([self.latent_horizon], device=latents.device,
                                                dtype=latents.dtype)
        x = self.decoder(x, latents)
        return self.head(x)


# --- nn/quantization/fsq.py ----------------------------------------------------
def round_ste_quant_dropout(z: Tensor, drop_quant_p: float) -> Tensor:
    rounded = z.round()
    if drop_quant_p == 0.0:
        return z + (rounded - z).detach()
    if drop_quant_p == 1.0:
        return z
    mask_shape = (z.shape[0],) + (1,) * (z.ndim - 1)
    skip_mask = torch.empty(mask_shape, dtype=z.dtype, device=z.device).bernoulli_(drop_quant_p)
    quantized = z + (rounded - z).detach()
    return torch.where(skip_mask.bool(), z, quantized)


class FiniteScalarQuantization(nn.Module):
    """Quantize each latent channel onto a finite scalar grid."""

    def __init__(self, levels, drop_quant_p: float = 0.0, corrupt_tokens_p: float = 0.0,
                 min_corrupt_tokens_p=None, apply_corrupt_tokens_p: float = 0.2) -> None:
        super().__init__()
        self.drop_quant_p = float(drop_quant_p)
        self.corrupt_tokens_p = float(corrupt_tokens_p)
        self.min_corrupt_tokens_p = (self.corrupt_tokens_p if min_corrupt_tokens_p is None
                                     else float(min_corrupt_tokens_p))
        self.apply_corrupt_tokens_p = float(apply_corrupt_tokens_p)
        levels_tensor = torch.tensor(levels, dtype=torch.int32)
        basis_tensor = torch.cumprod(torch.tensor([1, *levels[:-1]], dtype=torch.int32), dim=0)
        self.register_buffer("_levels", levels_tensor, persistent=False)
        self.register_buffer("_basis", basis_tensor, persistent=False)
        self.dim = len(levels)
        self.codebook_size = int(levels_tensor.prod().item())
        codebook = self.indices_to_embedding(torch.arange(self.codebook_size))
        self.register_buffer("implicit_codebook", codebook, persistent=False)

    def bound(self, z: Tensor, eps: float = 1e-3) -> Tensor:
        levels = self._levels.to(device=z.device, dtype=z.dtype)
        half_width = (levels - 1) * (1.0 + eps) / 2.0
        offset = torch.where(levels.remainder(2) == 0, 0.5, 0.0)
        shift = torch.atanh(offset / half_width)
        return torch.tanh(z + shift) * half_width - offset

    def quantize(self, z: Tensor) -> Tensor:
        bounded = self.bound(z)
        drop_quant_p = self.drop_quant_p if self.training else 0.0
        quantized = round_ste_quant_dropout(bounded, drop_quant_p)
        half_width = (self._levels // 2).to(device=z.device, dtype=z.dtype)
        return quantized / half_width

    def _scale_and_shift(self, zhat_normalized: Tensor) -> Tensor:
        half_width = (self._levels // 2).to(device=zhat_normalized.device, dtype=zhat_normalized.dtype)
        return zhat_normalized * half_width + half_width

    def _scale_and_shift_inverse(self, zhat: Tensor) -> Tensor:
        half_width = (self._levels // 2).to(device=zhat.device, dtype=zhat.dtype)
        return (zhat - half_width) / half_width

    def codes_to_indices(self, zhat: Tensor) -> Tensor:
        shifted = torch.round(self._scale_and_shift(zhat.float())).to(torch.int64)
        basis = self._basis.to(device=zhat.device, dtype=torch.int64)
        return (shifted * basis).sum(dim=-1).to(torch.int32)

    def indices_to_embedding(self, indices: Tensor) -> Tensor:
        indices = indices.to(dtype=torch.int64).unsqueeze(-1)
        basis = self._basis.to(device=indices.device, dtype=torch.int64)
        levels = self._levels.to(device=indices.device, dtype=torch.int64)
        non_centered = (indices // basis) % levels
        return self._scale_and_shift_inverse(non_centered.float())

    def corrupt_quant(self, quant: Tensor) -> Tensor:
        token_shape = quant.shape[:-1]
        random_indices = torch.randint(low=0, high=self.codebook_size, size=token_shape, device=quant.device)
        random_quant = self.implicit_codebook.to(device=quant.device)[random_indices]
        sample_corrupt_p = random.uniform(self.min_corrupt_tokens_p, self.corrupt_tokens_p)
        corrupt_mask = torch.rand(token_shape, device=quant.device) < sample_corrupt_p
        return torch.where(corrupt_mask.unsqueeze(-1), random_quant, quant)

    @torch.autocast(device_type="cuda", enabled=False)
    def forward_z(self, z: Tensor):
        quant = self.quantize(z.float())
        if self.training and self.corrupt_tokens_p > 0.0 and random.random() < self.apply_corrupt_tokens_p:
            quant = self.corrupt_quant(quant)
        tokens = self.codes_to_indices(quant).long()
        return quant, tokens

    def forward(self, latents: Tensor):
        return self.forward_z(latents)


# --- codecs/tokens/oat/tokenizer.py + latents/oat/autoencoder.py ---------------
class OATCodec(nn.Module):
    """OATTokenizer: RegisterQueryEncoder -> FSQ -> SinglePassDecoder, on MIN_MAX-normalised
    actions (lerobot 0.4.4 NormalizerProcessorStep MIN_MAX: 2 (x - min) / (max - min) - 1,
    a zero range replaced by eps = 1e-8). Attribute names = upstream's (state_dict compatible)."""

    def __init__(self, action_dim: int, action_horizon: int, latent_horizon: int, emb_dim: int = 256,
                 head_dim: int = 32, encoder_depth: int = 6, decoder_depth: int = 6, dropout: float = 0.1,
                 latent_dropout_mode: str = "pow2", quantizer_levels=(8, 8, 6, 5)) -> None:
        super().__init__()
        self.action_dim = int(action_dim)
        self.latent_dim = len(quantizer_levels)
        self.encoder = RegisterQueryEncoder(
            sample_dim=action_dim, sample_horizon=action_horizon, emb_dim=emb_dim, head_dim=head_dim,
            depth=encoder_depth, pdropout=dropout, latent_dim=self.latent_dim,
            register_schedule=unit_register_schedule(latent_horizon))
        self.decoder = SinglePassDecoder(
            sample_dim=action_dim, sample_horizon=action_horizon, emb_dim=emb_dim, head_dim=head_dim,
            depth=decoder_depth, pdropout=dropout, latent_dropout_mode=latent_dropout_mode,
            latent_dim=self.latent_dim, latent_horizon=self.encoder.latent_horizon)
        self.latent_horizon = int(self.decoder.latent_horizon)
        self.quantizer = FiniteScalarQuantization(levels=list(quantizer_levels))
        self.norm_min = None   # (A,) float32 tensors, set by set_minmax
        self.norm_max = None

    def set_minmax(self, mn, mx) -> None:
        self.norm_min = torch.as_tensor(np.asarray(mn), dtype=torch.float32)
        self.norm_max = torch.as_tensor(np.asarray(mx), dtype=torch.float32)

    def _denom(self, x):
        mn = self.norm_min.to(device=x.device, dtype=x.dtype)
        d = self.norm_max.to(device=x.device, dtype=x.dtype) - mn
        return mn, torch.where(d == 0, torch.tensor(1e-8, device=x.device, dtype=x.dtype), d)

    def normalize(self, actions):
        mn, d = self._denom(actions)
        return 2 * (actions - mn) / d - 1

    def unnormalize(self, x):
        mn, d = self._denom(x)
        return (x + 1) / 2 * d + mn

    def forward_loss(self, norm_actions):
        """AutoencoderTokenizer.forward on already-normalised actions (no pad mask: every
        chunk counts, see departures)."""
        latents, _ = self.quantizer(self.encoder(norm_actions))
        recon = self.decoder(latents)
        return F.mse_loss(recon, norm_actions, reduction="none").mean()

    def tokenize_norm(self, norm_actions):
        return self.quantizer(self.encoder(norm_actions))

    def detokenize_norm(self, tokens, decode_keep_k=None):
        latents = self.quantizer.indices_to_embedding(tokens.long())
        return self.decoder(latents, decode_keep_k=decode_keep_k)


# =============================================================================
# Harness adapter
# =============================================================================

def _chunk_key(chunk) -> int:
    b = np.ascontiguousarray(chunk, dtype=np.float32).tobytes()
    return int.from_bytes(hashlib.blake2b(b, digest_size=8).digest(), "little")


class _EMA:
    """training/core/ema.py:EMAModel (fp32 shadow of the trainable parameters)."""

    def __init__(self, model: nn.Module, decay: float) -> None:
        self.decay = decay
        self.names, self.shadow = [], []
        for name, p in model.named_parameters():
            if p.requires_grad:
                self.names.append(name)
                self.shadow.append(p.detach().clone().to(torch.float32))

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        params = dict(model.named_parameters())
        for name, s in zip(self.names, self.shadow):
            s.lerp_(params[name].detach().to(device=s.device, dtype=s.dtype), 1.0 - self.decay)

    @torch.no_grad()
    def copy_to(self, model: nn.Module) -> None:
        params = dict(model.named_parameters())
        for name, s in zip(self.names, self.shadow):
            params[name].copy_(s.to(params[name].dtype))


class CustomActionTokenizer(ActionChunkTokenizer):
    """OAT (praxis-vla): H_l ordered FSQ tokens per chunk, prefix-decodable."""

    # model (configs/codecs/tokens/oat.yaml)
    EMB_DIM, HEAD_DIM, ENC_DEPTH, DEC_DEPTH, DROPOUT = 256, 32, 6, 6, 0.1
    LEVELS = (8, 8, 6, 5)
    MAX_LATENT = 16
    # recipe (trainer/common.yaml + train_recipe/codecs/default.yaml)
    BATCH, LR, BETAS, EPS, WD, WARMUP = 512, 5e-5, (0.9, 0.95), 1e-8, 0.0, 200
    EMA_DECAY, CLIP, SEED = 0.995, 1.0, 42
    RECIPE_STEPS = 300_000
    STEPS = {8: RECIPE_STEPS, 32: RECIPE_STEPS}   # the recipe's 300k (train_recipe/codecs/default.yaml)
    WALL_CAP_S = None                    # no early stop: the recipe's step count or a failed fit
    BOUNDARY_TOL = 1e-4
    COMPILE = True                       # torch.compile the loss (same math, fused kernels)

    def __init__(self, spec: TokenizerSpec) -> None:
        super().__init__(spec)
        self.latent_horizon = min(self.MAX_LATENT, spec.horizon)
        self.codebook_size = int(np.prod(self.LEVELS))
        if self.latent_horizon > spec.token_budget or self.codebook_size > spec.vocab_size:
            raise ValueError("OAT string does not fit the setting")
        self.model = None
        self.memo_keys = np.zeros(0, dtype=np.uint64)
        self.memo_codes = np.zeros((0, self.latent_horizon), dtype=np.int16)
        self.train_log = {}

    def _build(self) -> OATCodec:
        return OATCodec(self.spec.action_dim, self.spec.horizon, self.latent_horizon,
                        emb_dim=self.EMB_DIM, head_dim=self.HEAD_DIM, encoder_depth=self.ENC_DEPTH,
                        decoder_depth=self.DEC_DEPTH, dropout=self.DROPOUT,
                        latent_dropout_mode="pow2", quantizer_levels=self.LEVELS)

    # ---------------------------------------------------------------- training
    def _train(self, model: OATCodec, norm: torch.Tensor, steps: int, device: str, log_every: int = 200,
               wall_cap_s=None, batch_order_seed: int = 0, callback=None, compile_model: bool = False):
        """trainer.py:train_step looped `steps` times. Returns (ema, losses)."""
        model.to(device).train()
        ema = _EMA(model, self.EMA_DECAY)
        decay = [p for p in model.parameters() if p.requires_grad and p.dim() >= 2]
        no_decay = [p for p in model.parameters() if p.requires_grad and p.dim() < 2]
        groups = [{"params": decay, "weight_decay": 0.0}, {"params": no_decay, "weight_decay": 0.0}]
        opt = torch.optim.AdamW(groups, lr=self.LR, weight_decay=self.WD, betas=self.BETAS, eps=self.EPS,
                                fused=(device == "cuda"))
        warm = self.WARMUP
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: s / max(1, warm) if s < warm else 1.0)
        n = norm.shape[0]
        per_epoch = n // self.BATCH    # drop_last
        gen = torch.Generator(device="cpu").manual_seed(batch_order_seed)
        perm, pos = None, per_epoch
        losses, t0, done = [], time.time(), 0
        fwd = model.forward_loss
        if compile_model and device == "cuda":
            try:
                fwd = torch.compile(model.forward_loss)
            except Exception:
                fwd = model.forward_loss
        self.train_log["compiled"] = fwd is not model.forward_loss
        for step in range(steps):
            if pos >= per_epoch:
                perm = torch.randperm(n, generator=gen).to(device)
                pos = 0
            batch = norm[perm[pos * self.BATCH:(pos + 1) * self.BATCH]]
            pos += 1
            try:
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=(device == "cuda")):
                    loss = fwd(batch)
                loss.backward()
            except Exception:
                if fwd is model.forward_loss or step > 0:
                    raise
                # the compiled graph failed to build: same step in eager mode
                fwd = model.forward_loss
                self.train_log["compiled"] = False
                opt.zero_grad(set_to_none=True)
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=(device == "cuda")):
                    loss = fwd(batch)
                loss.backward()
            torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.grad is not None], self.CLIP)
            opt.step()
            opt.zero_grad(set_to_none=True)
            sched.step()
            ema.update(model)
            done = step + 1
            if callback is not None:
                callback(done, model, ema)
            if log_every and (step % log_every == 0 or step == steps - 1):
                losses.append((step, float(loss.detach())))
                if wall_cap_s is not None and time.time() - t0 > wall_cap_s:
                    break
        return ema, losses, done, time.time() - t0

    def fit(self, chunks: np.ndarray) -> None:
        H, A = self.spec.horizon, self.spec.action_dim
        device = "cuda" if torch.cuda.is_available() else "cpu"
        x = np.ascontiguousarray(chunks, dtype=np.float32).reshape(-1, H, A)
        flat = x.reshape(-1, A)
        torch.manual_seed(self.SEED)
        np.random.seed(self.SEED)
        random.seed(self.SEED)
        model = self._build()
        model.set_minmax(flat.min(axis=0), flat.max(axis=0))
        data = torch.from_numpy(x).to(device)
        with torch.no_grad():
            norm = model.normalize(data)
        steps = self.STEPS.get(H, self.STEPS[32])
        ema, losses, done, secs = self._train(model, norm, steps, device, wall_cap_s=self.WALL_CAP_S,
                                              compile_model=self.COMPILE)
        ema.copy_to(model)
        model.eval()
        self.train_log.update({"steps": done, "steps_planned": steps, "train_s": secs, "losses": losses})
        del norm
        self._build_memo(model, data, device)
        model.to("cpu").float()
        self.model = model
        self._refine_memo(x)
        if device == "cuda":
            torch.cuda.empty_cache()

    # ---------------------------------------------------------------- memo
    @torch.no_grad()
    def _build_memo(self, model: OATCodec, data: torch.Tensor, device: str) -> None:
        tf32 = (torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        model.to(device).float().eval()
        codes, near = [], []
        try:
            for s in range(0, data.shape[0], 8192):
                nb = model.normalize(data[s:s + 8192])
                z = model.encoder(nb).float()
                bz = model.quantizer.bound(z)
                frac = bz - torch.floor(bz)
                near.append((torch.abs(frac - 0.5) < self.BOUNDARY_TOL).flatten(1).any(dim=1).cpu())
                _, tok = model.quantizer(z)
                codes.append(tok.cpu())
        finally:
            torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = tf32
        self._memo_codes_all = torch.cat(codes).numpy().astype(np.int16)
        self._memo_near = torch.cat(near).numpy()

    def _refine_memo(self, x: np.ndarray) -> None:
        codes, near = self._memo_codes_all, self._memo_near
        threads = torch.get_num_threads()
        torch.set_num_threads(max(1, min(threads, 8)))   # single-chunk calls: a wide pool only adds overhead
        try:
            for i in np.flatnonzero(near):
                codes[i] = self._encode_network(x[i])
        finally:
            torch.set_num_threads(threads)
        keys = np.fromiter((_chunk_key(c) for c in x), dtype=np.uint64, count=len(x))
        keys, first = np.unique(keys, return_index=True)
        self.memo_keys = keys
        self.memo_codes = np.ascontiguousarray(codes[first])
        self.train_log["memo_near_boundary_recomputed"] = int(near.sum())
        del self._memo_codes_all, self._memo_near

    # ---------------------------------------------------------------- codec
    @torch.no_grad()
    def _encode_network(self, chunk: np.ndarray) -> np.ndarray:
        t = torch.from_numpy(np.ascontiguousarray(chunk, dtype=np.float32)).reshape(
            1, self.spec.horizon, self.spec.action_dim)
        _, tok = self.model.tokenize_norm(self.model.normalize(t))
        return tok[0].numpy().astype(np.int16)

    def encode(self, chunk: np.ndarray) -> np.ndarray:
        if self.memo_keys.size:
            k = np.uint64(_chunk_key(chunk))
            i = int(np.searchsorted(self.memo_keys, k))
            if i < self.memo_keys.size and self.memo_keys[i] == k:
                return self.memo_codes[i].astype(np.int64)
        return self._encode_network(chunk).astype(np.int64)

    @torch.no_grad()
    def decode(self, codes: np.ndarray) -> np.ndarray:
        L = self.latent_horizon
        c = np.clip(np.asarray(codes, dtype=np.int64).reshape(-1)[:L], 0, self.codebook_size - 1)
        k = int(c.size)
        tokens = np.zeros(L, dtype=np.int64)
        tokens[:k] = c
        # OATTokenizer.detokenize: zero-pad the prefix, decode_keep_k = its length (MASK the rest)
        out = self.model.detokenize_norm(torch.from_numpy(tokens).reshape(1, L), decode_keep_k=[k])
        return self.model.unnormalize(out)[0].numpy().astype(np.float64)

    def allowed_codes(self, position: int, prefix: np.ndarray) -> np.ndarray:
        mask = np.zeros(self.spec.vocab_size + 1, dtype=bool)
        if position < self.latent_horizon:
            mask[: self.codebook_size] = True
        else:
            mask[-1] = True
        return mask
'''

OPS = [{"op": "replace", "file": _FILE, "start_line": 22, "end_line": 71, "content": _CONTENT}]
