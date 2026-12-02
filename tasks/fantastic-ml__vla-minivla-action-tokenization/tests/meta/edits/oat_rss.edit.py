"""OAT: Ordered Action Tokenization (RSS 2026) -- 8 ordered FSQ tokens per action chunk.

PROVENANCE
  method : Liu et al., "OAT: Ordered Action Tokenization", RSS 2026, arXiv:2602.04215. A transformer
           encoder appends H_l = 8 learned register tokens to the action chunk (actions attend to
           actions, registers to all actions and causally to earlier registers), projects the
           registers to 4-d latents and quantises each with FSQ [8, 5, 5, 5] (1000 codes): a chunk is
           8 ordered tokens. A single-pass causal transformer decoder cross-attends to the token
           latents; nested dropout (keep the first k in {1, 2, 4, 8} tokens, replace the rest by a
           learned mask token) during training orders the tokens coarse-to-fine, so any prefix
           decodes to a chunk (prefix detokenisation). Loss: MSE of the reconstruction in the
           normalised action space.
  code   : the authors' release Chaoqi-LIU/oat @4bb0c01 (1da9269 only archives it), inlined:
           oat/tokenizer/oat/tokenizer.py:28-143 (OATTok), encoder/register_encoder.py:11-92,
           decoder/single_pass_decoder.py:14-91, quantizer/fsq.py:51-215, model/{attention,block,
           transformer,mlp,norm,pos_emb,sample_emb,head,linear,token_dropout}.py, model/common/
           misc.py:29-36, model/common/normalizer.py:182-278 (limits mode), model/diffusion/
           ema_model.py:5-77; the training loop = oat/workspace/train_oattok.py:85-219.
           Module code is unchanged (unused branches dropped, see the in-file comments).
  config : oat/config/train_oattok.yaml: encoder depth 2, decoder depth 4, emb 256, head_dim 64,
           pdropout 0.1, 8 registers, FSQ [8,5,5,5], token_dropout_mode pow2, use_causal_decoder
           true; AdamW lr 5e-5 betas (0.9, 0.95) wd 0; lr_scheduler "constant" (get_scheduler,
           model/common/lr_scheduler.py:31-33, passes no warmup for "constant", so the yaml's
           lr_warmup_steps 100 is inert: constant lr from step 0, reproduced); batch 256,
           drop_last, reshuffled every epoch; bf16 autocast (accelerate mixed_precision bf16);
           clip_grad_norm 1.0; EMA power 0.75 inv_gamma 1 max 0.9999 update_after_step 0, the EMA
           model is the tokenizer (base_tokenizer.py:22-23); seed 42; normaliser LinearNormalizer
           limits (per action dimension, min/max -> [-1, 1]) fitted on every action frame
           (zarr_dataset.py:95-102) -- here on the frames of the training chunks; val split 10%
           (val_ratio 0.1, seed 42) and checkpoint selection on the EMA model's
           test_reconst_mse (checkpoint.topk, train_oattok.py:295-359).
           sample_horizon = H (8 or 32); 8 registers at both horizons (the RSS default).
  string : exactly 8 codes in [0, 1000) (allowed_codes), then the end. decode = detokenize
           (tokenizer.py:121-143): a string of k < 8 codes is right-padded with code 0 and decoded
           with eval_keep_k = k (padding replaced by the mask token) -- RSS prefix detokenisation;
           codes past 8 are dropped, codes >= 1000 clipped to 999.
  departures:
           * training length: 600k steps at the
             official batch 256 at both horizons. The paper trains "while not converged" (Alg.
             1); the release's config caps it at num_epochs 5001 of LIBERO-10 N500 (about 2-2.6M
             steps), which on the 491k LIBERO-90 training chunks would be 9.6M steps (15-24 h).
             The OAT authors' own later mapping of the OAT training defaults
             (Chaoqi-LIU/praxis-vla src/praxis/configs/train_recipe/codecs/default.yaml: "Match
             OAT original train defaults", max_steps 300000 at batch 512 = 153.6M chunk samples)
             is used, at this recipe's batch 256: 600k steps (~313 epochs at H = 8). About 1 h at
             H = 8 and 1.5 h at H = 32 (5.9 / 9.0 ms per graphed step on an H100). No wall-clock
             cap. The EMA model is evaluated on the val split every 10000 steps and the best kept
             (the top-k checkpointing of the original, k = 1).

           * val split (DEVIATES, minor): the chunk arrays carry no episode ids, so the 10% val
             split is drawn as contiguous blocks of 128 chunks (about one LIBERO-90 episode) instead
             of whole episodes.
           * execution (FAITHFUL math): the training step is captured once as a CUDA graph (the
             model is launch-bound in eager mode: ~25-30 ms/step eager vs 5.9 / 9.0 ms graphed at
             chunk8 / chunk32). For capture, the nested dropout uses torch.where and a cached pow2
             table instead of a boolean index_put (same values, gradients and RNG draws), AdamW runs
             with capturable=True, autocast's weight cache is off, and the EMA update is batched
             with torch._foreach ops. If capture fails the same step runs eagerly.
           * fit() caps torch's intra-op threads at 4 for the rest of the fit process (the CPU
             reconstruction report that follows): runtime setting only, outputs unchanged.
           * the Bernoulli draw of FSQ's quantisation dropout (p = 0) is kept so the CUDA RNG stream
             matches the official one draw for draw.
  parity : the port reproduces the official modules (imported unmodified from the clone):
           * model, CPU fp32, identical weights: identical tokens, identical detokenised chunks
             (8 tokens and every prefix k = 1..8) and autoencoded chunks; identical FSQ tokens /
             values / indices_to_embedding.
           * training: the eager step with the inlined modules equals the official step bitwise
             (same init / seed / batches); the real fit() (CUDA graph) equals the official eager
             loop run with AdamW(capturable=True) up to floating-point rounding; against the
             official loop with the default AdamW the trajectories separate only by AdamW's
             floating-point rounding.
"""

_FILE = "minivla/taskkit/custom_action_tokenizer.py"

_CONTENT = '''\
import copy
import time
from functools import lru_cache, partial
from typing import List, Optional, Tuple

import einops
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor, int32
from torch.nn.init import trunc_normal_

from taskkit.atok_runtime import ActionChunkTokenizer, TokenizerSpec


# =============================================================================
# Official OAT tokenizer modules, Chaoqi-LIU/oat @4bb0c01, ported verbatim (code
# unchanged; branches the OATTok config never takes -- adaLN, learnable / 2-D positional
# embeddings, packed list calls, FSQ token corruption (0 in the config) -- dropped;
# docstrings shortened). File:line of each piece in the comments.
# =============================================================================

# oat/model/common/misc.py:29-36
def is_power_of_two(n):
    return n > 0 and (n & (n - 1)) == 0


def powers_of_two(min_val, max_val):
    return [2**i for i in range(int(min_val).bit_length() - 1, int(max_val).bit_length())]


# oat/tokenizer/oat/model/norm.py:15-32
class Fp32LayerNorm(nn.LayerNorm):
    """Mixed precision friendly LayerNorm (torchtune.modules.Fp32LayerNorm)."""

    def forward(self, input):
        output = F.layer_norm(
            input.float(),
            self.normalized_shape,
            self.weight.float() if self.weight is not None else None,
            self.bias.float() if self.bias is not None else None,
            self.eps,
        )
        return output.type_as(input)


_NORM = partial(Fp32LayerNorm, bias=False, elementwise_affine=False)


# oat/tokenizer/oat/model/attention.py:22-121
class Attention(nn.Module):
    def __init__(self, dim, num_heads=8, qkv_bias=False, proj_bias=False, proj_drop=0.0,
                 qk_norm=True, norm_layer=_NORM):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.wq = nn.Linear(dim, dim, bias=qkv_bias)
        self.wk = nn.Linear(dim, dim, bias=qkv_bias)
        self.wv = nn.Linear(dim, dim, bias=qkv_bias)
        self.proj = nn.Linear(dim, dim, bias=proj_bias)
        self.proj_drop = nn.Dropout(proj_drop)
        if qk_norm:
            self.q_norm = norm_layer(self.head_dim)
            self.k_norm = norm_layer(self.head_dim)
        else:
            self.q_norm = self.k_norm = nn.Identity()

    def forward(self, xq, xk, xv, block_mask=None):
        q, k, v = self.wq(xq), self.wk(xk), self.wv(xv)
        q = einops.rearrange(q, "b n (h d) -> b h n d", h=self.num_heads)
        k = einops.rearrange(k, "b n (h d) -> b h n d", h=self.num_heads)
        v = einops.rearrange(v, "b n (h d) -> b h n d", h=self.num_heads)
        q = self.q_norm(q)
        k = self.k_norm(k)
        x = F.scaled_dot_product_attention(q, k, v, attn_mask=block_mask)
        x = einops.rearrange(x, "b h n d -> b n (h d)")
        x = self.proj_drop(self.proj(x))
        return x


class SelfAttention(Attention):
    def forward(self, x, block_mask=None, **kwargs):
        return super().forward(xq=x, xk=x, xv=x, block_mask=block_mask)


# oat/tokenizer/oat/model/mlp.py:14-59
class Mlp(nn.Module):
    def __init__(self, in_features, hidden_features=None, out_features=None, act_layer=nn.GELU,
                 drop=0.0, bias=True):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.fc1 = nn.Linear(in_features, hidden_features, bias=bias)
        self.act = act_layer()
        self.fc2 = nn.Linear(hidden_features, out_features, bias=bias)
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        return self.drop(self.fc2(self.act(self.fc1(x))))


class GatedMlp(nn.Module):
    """SwiGLU (Shazeer, arXiv:2002.05202)."""

    def __init__(self, in_features, hidden_features=None, out_features=None, act_layer=nn.SiLU,
                 drop=0.0, bias=True):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = int(2 * (hidden_features or in_features) / 3)
        self.fc1 = nn.Linear(in_features, hidden_features, bias=bias)
        self.act = act_layer()
        self.fc2 = nn.Linear(hidden_features, out_features, bias=bias)
        self.fc3 = nn.Linear(in_features, hidden_features, bias=bias)
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        return self.drop(self.fc2(self.act(self.fc1(x)) * self.fc3(x)))


# oat/tokenizer/oat/model/block.py:35-107 (drop_path is 0 in the config -> Identity)
class Block(nn.Module):
    def __init__(self, dim, num_heads=None, head_dim=None, mlp_ratio=4.0, qkv_bias=False,
                 proj_bias=False, mlp_bias=False, drop=0.0, drop_path=0.0, act_layer=nn.GELU,
                 norm_layer=_NORM, gated_mlp=False, qk_norm=False, **kwargs):
        super().__init__()
        assert drop_path == 0.0
        self.dim = dim
        self.norm1 = norm_layer(dim)
        num_heads = num_heads or dim // head_dim
        self.attn = SelfAttention(dim, num_heads=num_heads, qkv_bias=qkv_bias, proj_bias=proj_bias,
                                  proj_drop=drop, qk_norm=qk_norm, norm_layer=norm_layer)
        self.drop_path = nn.Identity()
        self.norm2 = norm_layer(dim)
        mlp_hidden_dim = int(dim * mlp_ratio)
        mlp_layer = GatedMlp if gated_mlp else Mlp
        self.mlp = mlp_layer(in_features=dim, hidden_features=mlp_hidden_dim, act_layer=act_layer,
                             bias=mlp_bias, drop=drop)

    def forward(self, x, block_mask=None, **kwargs):
        x = x + self.drop_path(self.attn(self.norm1(x), block_mask=block_mask))
        x = x + self.drop_path(self.mlp(self.norm2(x)))
        return x


# oat/tokenizer/oat/model/transformer.py:27-144 (use_adaLN False, drop_path_rate 0)
class Transformer(nn.Module):
    def __init__(self, dim=768, depth=12, head_dim=64, mlp_ratio=4.0, qkv_bias=False,
                 proj_bias=False, mlp_bias=False, drop=0.0, drop_path_rate=0.0, act_layer=nn.SiLU,
                 norm_layer=_NORM, gated_mlp=True, qk_norm=True, weight_init_style="xavier",
                 zero_init_query_proj=False):
        super().__init__()
        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, depth)]
        self.blocks = nn.ModuleList([
            Block(dim=dim, head_dim=head_dim, mlp_ratio=mlp_ratio, qkv_bias=qkv_bias,
                  proj_bias=proj_bias, mlp_bias=mlp_bias, drop=drop, drop_path=dpr[i],
                  act_layer=act_layer, norm_layer=norm_layer, gated_mlp=gated_mlp, qk_norm=qk_norm)
            for i in range(depth)
        ])
        self.weight_init_style = weight_init_style
        self.zero_init_query_proj = zero_init_query_proj
        self.init_weights_sp()

    def init_weights_sp(self):
        for name, m in self.named_modules():
            if isinstance(m, nn.Linear):
                if "adaLN_modulation" in name:
                    nn.init.constant_(m.weight, 0)
                elif "wq" in name and self.zero_init_query_proj:
                    nn.init.constant_(m.weight, 0)
                elif self.weight_init_style == "xavier":
                    nn.init.xavier_uniform_(m.weight)
                elif self.weight_init_style == "trunc_normal":
                    nn.init.trunc_normal_(m.weight, std=0.02)
                else:
                    raise ValueError(f"Unsupported weight init: {self.weight_init_style}")
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.LayerNorm):
                if m.weight is not None:
                    nn.init.constant_(m.weight, 1.0)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)

    def forward(self, x, block_mask=None):
        for block in self.blocks:
            x = block(x, block_mask=block_mask)
        return x


# oat/tokenizer/oat/model/pos_emb.py:22-35, 63-194 (posemb_type "sincos", 1-D, "absolute")
def build_1d_sincos_posemb(L, embed_dim=1024, temperature=10000.0):
    assert embed_dim % 2 == 0
    pos = torch.arange(L, dtype=torch.float32)
    dim_t = torch.arange(embed_dim // 2, dtype=torch.float32)
    omega = 1.0 / (temperature ** (dim_t / (embed_dim // 2)))
    out = torch.einsum("n,d->nd", pos, omega)
    pos_emb = torch.cat([torch.sin(out), torch.cos(out)], dim=1)
    pos_emb = pos_emb.transpose(0, 1).unsqueeze(0)  # (1, D, L)
    return pos_emb


class PositionalEmbedding(nn.Module):
    def __init__(self, dim, max_sizes):
        super().__init__()
        assert len(max_sizes) == 1
        self.dim = dim
        self.max_sizes = list(max_sizes)
        self.posembs = nn.Parameter(build_1d_sincos_posemb(*self.max_sizes, embed_dim=self.dim),
                                    requires_grad=False)

    def forward(self, shape: List[int]) -> torch.Tensor:
        slices = tuple([slice(None), slice(None)] + [slice(0, n) for n in shape])
        return self.posembs[slices]


class PositionalEmbeddingAdder(PositionalEmbedding):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        posembs = super(PositionalEmbeddingAdder, self).forward(list(x.shape[1:-1]))
        posembs = einops.rearrange(posembs, "B D ... -> B ... D")
        return x + posembs


# oat/tokenizer/oat/model/sample_emb.py:5-55 (weight_init_style "xavier")
class SampleEmbedder(nn.Module):
    def __init__(self, dim_in, dim_out):
        super().__init__()
        self.patch_proj = nn.Linear(dim_in, dim_out, bias=True)
        nn.init.xavier_uniform_(self.patch_proj.weight)
        nn.init.constant_(self.patch_proj.bias, 0)

    def forward(self, x):
        return self.patch_proj(x)


# oat/tokenizer/oat/model/head.py:33-134 (LinearHead, weight_init_style "zero", no adaLN)
class LinearHead(nn.Module):
    def __init__(self, dim, dim_out, norm_layer=_NORM, proj_bias=True):
        super().__init__()
        self.norm = norm_layer(dim) if norm_layer is not None else nn.Identity()
        self.proj = nn.Linear(dim, dim_out, bias=proj_bias)
        nn.init.constant_(self.proj.weight, 0)
        if self.proj.bias is not None:
            nn.init.constant_(self.proj.bias, 0)

    def forward(self, x):
        return self.proj(self.norm(x))


# oat/tokenizer/oat/model/linear.py:18-69 (weight_init_style "xavier")
class LinearLayer(nn.Module):
    def __init__(self, dim_in, dim_out, proj_bias=True):
        super().__init__()
        self.proj = nn.Linear(dim_in, dim_out, bias=proj_bias)
        nn.init.xavier_uniform_(self.proj.weight)
        if self.proj.bias is not None:
            nn.init.constant_(self.proj.bias, 0)

    def forward(self, x):
        return self.proj(x)


# oat/tokenizer/oat/model/token_dropout.py:43-128 (size_sampling_mode "pow2")
class MaskedNestedDropout(nn.Module):
    """Nested dropout: keep the first k tokens, replace the rest by a learned mask token."""

    def __init__(self, dim, size_sampling_mode="uniform"):
        super().__init__()
        self.dim = dim
        self.size_sampling_mode = size_sampling_mode
        if self.size_sampling_mode != "disable":
            self.dropout_mask_token = nn.Parameter(torch.randn(self.dim), requires_grad=True)
            trunc_normal_(self.dropout_mask_token, std=0.02)

    # Set by CustomActionTokenizer.fit for CUDA-graph training: the pow2 table is built once and
    # the masked tokens are replaced with torch.where instead of a boolean index_put (which syncs
    # with the host). Same values, same gradients, same RNG draws.
    graph_safe = False

    def _pow2_table(self, sample_horizon, device):
        key = (sample_horizon, str(device))
        cache = self.__dict__.setdefault("_pow2_cache", {})
        if key not in cache:
            cache[key] = torch.tensor(powers_of_two(1, sample_horizon), device=device)
        return cache[key]

    def sample_keep_k(self, batch_size, sample_horizon, device):
        if self.size_sampling_mode == "uniform":
            keep_ks = torch.randint(low=1, high=sample_horizon + 1, size=(batch_size,), device=device)
        elif self.size_sampling_mode == "pow2":
            assert is_power_of_two(sample_horizon)
            if self.graph_safe:
                pow2_vals = self._pow2_table(sample_horizon, device)
            else:
                pow2_vals = torch.tensor(powers_of_two(1, sample_horizon), device=device)
            idx = torch.randint(0, len(pow2_vals), (batch_size,), device=device)
            keep_ks = pow2_vals[idx]
        else:
            raise ValueError(f"size_sampling_mode {self.size_sampling_mode} not defined.")
        return keep_ks

    def forward(self, x, eval_keep_k=None):
        if self.size_sampling_mode == "disable":
            return x
        B, N, _ = x.shape
        if self.training:
            keep_ks = self.sample_keep_k(B, N, x.device)
            mask = keep_ks.unsqueeze(1) <= torch.arange(N, device=x.device).unsqueeze(0)  # (B, N)
            if self.graph_safe:
                x = torch.where(mask.unsqueeze(-1), self.dropout_mask_token, x)
            else:
                x[mask] = self.dropout_mask_token
        else:
            if eval_keep_k is not None:
                mask = torch.tensor(eval_keep_k, device=x.device).unsqueeze(1) <= torch.arange(
                    N, device=x.device).unsqueeze(0)
                x[mask] = self.dropout_mask_token
        return x


# oat/tokenizer/oat/encoder/register_encoder.py:11-92
@lru_cache(maxsize=32)
def create_causal_last_mask(action_len: int, register_len: int, device: str) -> torch.Tensor:
    """Actions attend to all actions; registers attend to all actions + causally to registers."""
    total_len = action_len + register_len
    mask = torch.zeros((total_len, total_len), dtype=torch.bool, device=device)
    causal_reg_mask = torch.triu(torch.ones((register_len, register_len), dtype=torch.bool,
                                            device=device), diagonal=1)
    mask[action_len:, action_len:] = causal_reg_mask
    mask[:action_len, action_len:] = True
    return ~mask


class RegisterEncoder(nn.Module):
    def __init__(self, sample_dim, sample_horizon, emb_dim, head_dim, depth, pdropout, latent_dim,
                 num_registers):
        super().__init__()
        self.sample_emb = SampleEmbedder(sample_dim, emb_dim)
        self.pos_emb = PositionalEmbeddingAdder(emb_dim, max_sizes=[sample_horizon])
        self.registers = nn.Parameter(torch.randn(num_registers, emb_dim))
        self.transformer = Transformer(dim=emb_dim, depth=depth, head_dim=head_dim, drop=pdropout)
        self.head = LinearHead(emb_dim, latent_dim)
        self.num_registers = num_registers

    def forward(self, sample: torch.Tensor) -> torch.Tensor:
        B, T, _ = sample.shape
        sample_emb = self.sample_emb(sample)
        sample_emb = self.pos_emb(sample_emb)
        x = torch.cat([sample_emb, self.registers.unsqueeze(0).expand(B, -1, -1)], dim=1)
        causal_last_attn_mask = create_causal_last_mask(T, self.num_registers, str(sample.device))
        x = self.transformer(x, block_mask=causal_last_attn_mask)
        latents = self.head(x[:, T:])  # (B, num_registers, latent_dim)
        return latents


# oat/tokenizer/oat/decoder/single_pass_decoder.py:14-91
class SinglePassDecoder(nn.Module):
    def __init__(self, sample_dim, sample_horizon, emb_dim, head_dim, depth, pdropout,
                 token_dropout_mode, use_causal_decoder, latent_dim, latent_horizon):
        super().__init__()
        self.sample_pos_emb = PositionalEmbedding(emb_dim, max_sizes=[sample_horizon])
        self.latent_pos_emb = PositionalEmbeddingAdder(emb_dim, max_sizes=[latent_horizon])
        self.nested_dropout = MaskedNestedDropout(emb_dim, size_sampling_mode=token_dropout_mode)
        self.decoder = nn.TransformerDecoder(
            nn.TransformerDecoderLayer(d_model=emb_dim, nhead=emb_dim // head_dim,
                                       dim_feedforward=4 * emb_dim, dropout=pdropout,
                                       activation="gelu", batch_first=True, norm_first=True),
            num_layers=depth,
        )
        self.latent_proj = LinearLayer(latent_dim, emb_dim)
        self.head = LinearHead(emb_dim, sample_dim)
        self.sample_dim = sample_dim
        self.sample_horizon = sample_horizon
        self.latent_horizon = latent_horizon
        self.emb_dim = emb_dim
        self.use_causal_decoder = use_causal_decoder

    def forward(self, latents: torch.Tensor, eval_keep_k: Optional[List[int]] = None) -> torch.Tensor:
        x = self.sample_pos_emb(shape=[self.sample_horizon]).expand(latents.shape[0], -1, -1)
        x = einops.rearrange(x, "B D T -> B T D")
        latents = self.latent_proj(latents)
        latents = self.latent_pos_emb(latents)
        latents = self.nested_dropout(latents, eval_keep_k=eval_keep_k)
        if self.use_causal_decoder:
            mask = nn.Transformer.generate_square_subsequent_mask(x.size(1), device=x.device)
            x = self.decoder(x, latents, tgt_mask=mask, tgt_is_causal=True)
        else:
            x = self.decoder(x, latents)
        return self.head(x)  # (B, T, sample_dim)


# oat/tokenizer/oat/quantizer/fsq.py:51-215 (corrupt_tokens_p 0, single tensor)
def round_ste_quant_dropout(z: Tensor, drop_quant_p: float) -> Tensor:
    """Round with straight through gradients, randomly skip quantization per sample (fsq.py:57-68;
    with drop_quant_p = 0 this is plain rounding, but the Bernoulli draw is kept: it advances the
    CUDA RNG exactly as the official quantizer does)."""
    zhat = z.round()
    batch_size = z.shape[0]
    device = z.device
    mask = torch.bernoulli(torch.full((batch_size,), drop_quant_p, device=device))
    mask = mask.view(batch_size, *([1] * (z.ndim - 1)))
    output = z + ((1 - mask) * (zhat - z)).detach()
    return output


class FSQ(nn.Module):
    """Finite Scalar Quantization (Mentzer et al., arXiv:2309.15505)."""

    def __init__(self, levels: List[int], drop_quant_p: float = 0.0):
        super().__init__()
        self.drop_quant_p = drop_quant_p
        _levels = torch.tensor(levels, dtype=int32)
        self.register_buffer("_levels", _levels, persistent=False)
        _basis = torch.cumprod(torch.tensor([1] + levels[:-1]), dim=0, dtype=int32)
        self.register_buffer("_basis", _basis, persistent=False)
        self.dim = len(levels)
        self.codebook_size = self._levels.prod().item()

    def bound(self, z: Tensor, eps: float = 1e-3) -> Tensor:
        half_l = (self._levels - 1) * (1 + eps) / 2
        offset = torch.where(self._levels % 2 == 0, 0.5, 0.0)
        shift = (offset / half_l).atanh()
        return (z + shift).tanh() * half_l - offset

    def quantize(self, z: Tensor) -> Tensor:
        bounded = self.bound(z)
        drop_quant_p = self.drop_quant_p if self.training else 0.0
        quantized = round_ste_quant_dropout(bounded, drop_quant_p)
        half_width = self._levels // 2
        return quantized / half_width

    def _scale_and_shift(self, zhat_normalized: Tensor) -> Tensor:
        half_width = self._levels // 2
        return (zhat_normalized * half_width) + half_width

    def _scale_and_shift_inverse(self, zhat: Tensor) -> Tensor:
        half_width = self._levels // 2
        return (zhat - half_width) / half_width

    def codes_to_indices(self, zhat: Tensor) -> Tensor:
        assert zhat.shape[-1] == self.dim
        zhat = self._scale_and_shift(zhat)
        return (zhat * self._basis).sum(dim=-1).to(int32)

    def indices_to_embedding(self, indices: Tensor) -> Tensor:
        indices = einops.rearrange(indices, "... -> ... 1")
        codes_non_centered = (indices // self._basis) % self._levels
        return self._scale_and_shift_inverse(codes_non_centered)

    def forward(self, z: torch.Tensor) -> Tuple[torch.Tensor, torch.LongTensor]:
        assert z.shape[-1] == self.dim
        with torch.autocast(device_type="cuda", enabled=False):
            quant = self.quantize(z.float())
            tokens = self.codes_to_indices(quant)
        return quant, tokens.long()


# oat/model/common/normalizer.py:182-278 (LinearNormalizer, mode "limits", fit_offset True,
# output range [-1, 1], range_eps 1e-4; fitted per action dimension on every action frame)
class LimitsNormalizer(nn.Module):
    def __init__(self, action_dim: int):
        super().__init__()
        self.scale = nn.Parameter(torch.ones(action_dim), requires_grad=False)
        self.offset = nn.Parameter(torch.zeros(action_dim), requires_grad=False)

    @torch.no_grad()
    def fit(self, data: torch.Tensor, output_max=1.0, output_min=-1.0, range_eps=1e-4):
        data = data.reshape(-1, data.shape[-1]).float()
        input_min, _ = data.min(axis=0)
        input_max, _ = data.max(axis=0)
        input_range = input_max - input_min
        ignore_dim = input_range < range_eps
        input_range[ignore_dim] = output_max - output_min
        scale = (output_max - output_min) / input_range
        offset = output_min - scale * input_min
        offset[ignore_dim] = (output_max + output_min) / 2 - input_min[ignore_dim]
        self.scale.data.copy_(scale)
        self.offset.data.copy_(offset)

    def normalize(self, x):
        x = x.to(device=self.scale.device, dtype=self.scale.dtype)
        return x * self.scale + self.offset

    def unnormalize(self, x):
        x = x.to(device=self.scale.device, dtype=self.scale.dtype)
        return (x - self.offset) / self.scale


# oat/tokenizer/oat/tokenizer.py:11-143 (OATTok)
class OATTok(nn.Module):
    def __init__(self, encoder: RegisterEncoder, decoder: SinglePassDecoder, quantizer: FSQ,
                 action_dim: int):
        super().__init__()
        self.encoder = encoder
        self.decoder = decoder
        self.quantizer = quantizer
        self.normalizer = LimitsNormalizer(action_dim)
        self.latent_horizon = self.decoder.latent_horizon

    def get_optimizer(self, learning_rate, weight_decay, betas):
        decay_params = [p for n, p in self.named_parameters() if p.requires_grad and p.dim() >= 2]
        nodecay_params = [p for n, p in self.named_parameters() if p.requires_grad and p.dim() < 2]
        optim_groups = [{"params": decay_params, "weight_decay": weight_decay},
                        {"params": nodecay_params, "weight_decay": 0.0}]
        return torch.optim.AdamW(optim_groups, lr=learning_rate, betas=betas)

    def forward(self, samples: torch.Tensor) -> torch.Tensor:
        nsamples = self.normalizer.normalize(samples)
        latents = self.encoder(nsamples)
        latents, _ = self.quantizer(latents)
        recons = self.decoder(latents)
        return F.mse_loss(recons, nsamples)

    def encode(self, samples):
        nsamples = self.normalizer.normalize(samples)
        latents = self.encoder(nsamples)
        return self.quantizer(latents)

    def decode(self, latents, eval_keep_k=None):
        if eval_keep_k is None:
            eval_keep_k = [latents.shape[1]] * latents.shape[0]
        assert all([k <= self.latent_horizon for k in eval_keep_k])
        nsamples = self.decoder(latents, eval_keep_k=eval_keep_k)
        return self.normalizer.unnormalize(nsamples)

    def autoencode(self, samples, eval_keep_k=None):
        latents, _ = self.encode(samples)
        return self.decode(latents, eval_keep_k=eval_keep_k)

    def tokenize(self, samples):
        _, tokens = self.encode(samples)
        return tokens

    def detokenize(self, tokens: torch.Tensor, token_lens: List[int]) -> torch.Tensor:
        """tokenizer.py:121-143: right-pad with code 0 to latent_horizon, decode keeping the
        first len(tokens) latents (the rest replaced by the nested-dropout mask token)."""
        if tokens.shape[-1] < self.latent_horizon:
            pad = torch.zeros((tokens.shape[0], self.latent_horizon - tokens.shape[1]),
                              device=tokens.device, dtype=tokens.dtype)
            tokens = torch.cat([tokens, pad], dim=1)
        latents = self.quantizer.indices_to_embedding(tokens)
        return self.decode(latents, eval_keep_k=token_lens)


# oat/model/diffusion/ema_model.py:5-77 (EMAModel)
class EMAModel:
    def __init__(self, model, update_after_step=0, inv_gamma=1.0, power=2 / 3, min_value=0.0,
                 max_value=0.9999):
        self.averaged_model = model
        self.averaged_model.eval()
        self.averaged_model.requires_grad_(False)
        self.update_after_step = update_after_step
        self.inv_gamma = inv_gamma
        self.power = power
        self.min_value = min_value
        self.max_value = max_value
        self.decay = 0.0
        self.optimization_step = 0
        self._pairs = None

    def get_decay(self, optimization_step):
        step = max(0, optimization_step - self.update_after_step - 1)
        value = 1 - (1 + step / self.inv_gamma) ** -self.power
        if step <= 0:
            return 0.0
        return max(self.min_value, min(value, self.max_value))

    @torch.no_grad()
    def step(self, new_model):
        self.decay = self.get_decay(self.optimization_step)
        if self._pairs is None:
            # ema_model.py:60-73 walks module by module; no BatchNorm in OATTok, so every
            # parameter is either trainable (EMA-averaged) or frozen (copied).
            avg, cpy = ([], []), ([], [])
            for module, ema_module in zip(new_model.modules(), self.averaged_model.modules()):
                for p, ep in zip(module.parameters(recurse=False), ema_module.parameters(recurse=False)):
                    tgt = avg if p.requires_grad else cpy
                    tgt[0].append(p)
                    tgt[1].append(ep)
            self._pairs = (avg, cpy)
        (src, dst), (csrc, cdst) = self._pairs
        for p, ep in zip(csrc, cdst):
            ep.copy_(p.data)
        # ema_param.mul_(decay); ema_param.add_(param, alpha=1 - decay), batched with foreach
        torch._foreach_mul_(dst, self.decay)
        torch._foreach_add_(dst, [p.data for p in src], alpha=1 - self.decay)
        self.optimization_step += 1


def _val_mask(n_chunks: int, ratio: float, block: int, seed: int) -> np.ndarray:
    """Hold out ``ratio`` of the chunks as contiguous blocks of ``block`` chunks (the chunks come
    in episode order; a block of 128 is about one LIBERO-90 episode), the stand-in for OAT's
    episode-level val split (seq_sampler.py:53-63, val_ratio 0.1, seed 42): the chunk arrays
    carry no episode ids."""
    n_blocks = (n_chunks + block - 1) // block
    n_val = min(max(1, round(n_blocks * ratio)), n_blocks - 1)
    val_blocks = np.zeros(n_blocks, dtype=bool)
    val_blocks[np.random.default_rng(seed=seed).choice(n_blocks, size=n_val, replace=False)] = True
    return np.repeat(val_blocks, block)[:n_chunks]


class CustomActionTokenizer(ActionChunkTokenizer):
    """OAT: 8 ordered FSQ tokens per chunk (register encoder + nested-dropout causal decoder)."""

    # oat/config/train_oattok.yaml
    EMB_DIM = 256
    HEAD_DIM = 64
    ENC_DEPTH = 2
    DEC_DEPTH = 4
    PDROPOUT = 0.1
    NUM_REGISTERS = 8
    FSQ_LEVELS = [8, 5, 5, 5]          # 1000 codes
    TOKEN_DROPOUT_MODE = "pow2"
    USE_CAUSAL_DECODER = True
    LR = 5.0e-5
    BETAS = (0.9, 0.95)
    WEIGHT_DECAY = 0.0
    BATCH = 256
    MAX_GRAD_NORM = 1.0
    EMA = dict(update_after_step=0, inv_gamma=1.0, power=0.75, min_value=0.0, max_value=0.9999)
    SEED = 42
    VAL_RATIO = 0.1
    VAL_BLOCK = 128
    # training length: the authors' praxis mapping of the OAT defaults (153.6M samples) at batch
    # 256, see PROVENANCE
    TRAIN_STEPS = {8: 600000, 32: 600000}
    VAL_EVERY = 10000
    TRACE_LOSS = False   # parity checks only: keep every step's loss
    WALL_CAP_SEC = None  # no early stop

    def __init__(self, spec: TokenizerSpec) -> None:
        super().__init__(spec)
        self.model = None
        self.n_codes = int(np.prod(self.FSQ_LEVELS))
        self.fit_log = {}

    def _build(self) -> OATTok:
        H, A = self.spec.horizon, self.spec.action_dim
        latent_dim = len(self.FSQ_LEVELS)
        encoder = RegisterEncoder(sample_dim=A, sample_horizon=H, emb_dim=self.EMB_DIM,
                                  head_dim=self.HEAD_DIM, depth=self.ENC_DEPTH, pdropout=self.PDROPOUT,
                                  latent_dim=latent_dim, num_registers=self.NUM_REGISTERS)
        decoder = SinglePassDecoder(sample_dim=A, sample_horizon=H, emb_dim=self.EMB_DIM,
                                    head_dim=self.HEAD_DIM, depth=self.DEC_DEPTH, pdropout=self.PDROPOUT,
                                    token_dropout_mode=self.TOKEN_DROPOUT_MODE,
                                    use_causal_decoder=self.USE_CAUSAL_DECODER,
                                    latent_dim=latent_dim, latent_horizon=self.NUM_REGISTERS)
        quantizer = FSQ(levels=list(self.FSQ_LEVELS))
        return OATTok(encoder, decoder, quantizer, A)

    @torch.no_grad()
    def _val_mse(self, model: OATTok, val: torch.Tensor) -> float:
        model.eval()
        tot = 0.0
        for s in range(0, val.shape[0], 1024):
            x = val[s:s + 1024]
            tot += float(F.mse_loss(model.autoencode(x), x)) * x.shape[0]
        return tot / max(val.shape[0], 1)

    def fit(self, chunks: np.ndarray) -> None:
        t_start = time.time()
        chunks = np.ascontiguousarray(chunks, dtype=np.float32)
        device = "cuda" if torch.cuda.is_available() else "cpu"
        is_val = _val_mask(len(chunks), self.VAL_RATIO, self.VAL_BLOCK, self.SEED)
        torch.manual_seed(self.SEED)
        model = self._build().to(device)
        ema_model = copy.deepcopy(model)
        data = torch.from_numpy(chunks).to(device)
        # normaliser on the action frames (zarr_dataset.py:95-102: every action of the dataset)
        model.normalizer.fit(data)
        ema_model.normalizer.load_state_dict(model.normalizer.state_dict())
        train = data[torch.from_numpy(~is_val).to(device)]
        val = data[torch.from_numpy(is_val).to(device)]
        optimizer = model.get_optimizer(learning_rate=self.LR, weight_decay=self.WEIGHT_DECAY,
                                        betas=self.BETAS)
        ema = EMAModel(ema_model, **self.EMA)
        gen = torch.Generator(device=device).manual_seed(self.SEED)
        n = train.shape[0]
        steps_per_epoch = n // self.BATCH       # drop_last
        cuda = device == "cuda"
        use_bf16 = cuda and torch.cuda.get_device_capability(0)[0] >= 8
        H, A = self.spec.horizon, self.spec.action_dim
        batch = torch.empty((self.BATCH, H, A), device=device)
        order = {"perm": None, "b": steps_per_epoch}

        def next_batch():   # a fresh permutation every epoch, drop_last (DataLoader shuffle=True)
            if order["b"] >= steps_per_epoch:
                order["perm"] = torch.randperm(n, device=device, generator=gen)
                order["b"] = 0
            b = order["b"]
            torch.index_select(train, 0, order["perm"][b * self.BATCH:(b + 1) * self.BATCH], out=batch)
            order["b"] += 1

        def forward_backward_step():   # train_oattok.py:192-215
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_bf16,
                                cache_enabled=False):
                loss = model(batch)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), self.MAX_GRAD_NORM)
            optimizer.step()
            return loss

        graph, static_loss, mode = None, None, "eager"
        if cuda:
            # CUDA-graph the whole step (the 2.6M-parameter model is launch-bound in eager mode).
            model.decoder.nested_dropout.graph_safe = True
            for grp in optimizer.param_groups:
                grp["capturable"] = True
        ts = self.TRAIN_STEPS
        total_steps = int(ts.get(H, max(ts.values())) if isinstance(ts, dict) else ts)
        best = (float("inf"), None, -1)
        log = []
        trace = [] if self.TRACE_LOSS else None
        step = 0
        model.train()
        while True:
            next_batch()
            if graph is not None:
                graph.replay()
                loss = static_loss
            else:
                side = torch.cuda.Stream() if cuda else None
                if side is not None:
                    side.wait_stream(torch.cuda.current_stream())
                    with torch.cuda.stream(side):
                        loss = forward_backward_step()
                    torch.cuda.current_stream().wait_stream(side)
                else:
                    loss = forward_backward_step()
                optimizer.zero_grad(set_to_none=True)
            ema.step(model)
            if trace is not None:
                trace.append(loss.detach().clone())
            step += 1
            if cuda and graph is None and step == 3:     # 3 eager warm-up steps, then capture
                try:
                    g = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(g):
                        static_loss = forward_backward_step()
                    graph, mode = g, "cuda_graph"
                except Exception as e:  # pragma: no cover - fall back to eager on any capture error
                    graph, mode = None, f"eager (capture failed: {type(e).__name__}: {e})"
                    optimizer.zero_grad(set_to_none=True)
            last = step >= total_steps or (self.WALL_CAP_SEC is not None
                                           and (time.time() - t_start) > self.WALL_CAP_SEC)
            if step % self.VAL_EVERY == 0 or last:
                mse = self._val_mse(ema_model, val)
                log.append((step, float(loss), mse, time.time() - t_start))
                if mse < best[0]:
                    best = (mse, copy.deepcopy(ema_model.state_dict()), step)
                model.train()
            if last:
                break
        del graph, static_loss
        model.decoder.nested_dropout.graph_safe = False
        ema_model.load_state_dict(best[1])
        self.model = ema_model.to("cpu").eval()
        # The rest of this (fit) process runs single-chunk CPU encode / decode round trips; torch's
        # default of one intra-op thread per core thrashes on such tiny ops on a shared host
        # (orders of magnitude slower without a cap), so cap it. Outputs unchanged.
        torch.set_num_threads(min(torch.get_num_threads(), 4))
        self.fit_log = dict(mode=mode, steps=step, best_step=best[2], best_val_mse=best[0], n_train=int(n),
                            n_val=int(val.shape[0]), log=log,
                            sec=time.time() - t_start)
        if trace is not None:
            self.fit_log["loss_trace"] = torch.stack(trace).float().cpu().tolist()

    @torch.no_grad()
    def encode(self, chunk: np.ndarray) -> np.ndarray:
        x = torch.from_numpy(np.array(chunk, dtype=np.float32)).reshape(
            1, self.spec.horizon, self.spec.action_dim)
        return self.model.tokenize(x)[0].numpy().astype(np.int64)

    @torch.no_grad()
    def decode(self, codes: np.ndarray) -> np.ndarray:
        # Prefix detokenisation (tokenizer.py:121-143): the first k <= 8 tokens, the rest replaced
        # by the nested-dropout mask token. Codes outside the 1000-code FSQ book are clipped.
        c = np.clip(np.asarray(codes, dtype=np.int64).reshape(-1)[: self.NUM_REGISTERS], 0, self.n_codes - 1)
        t = torch.from_numpy(c).reshape(1, -1)
        out = self.model.detokenize(t, [int(c.shape[0])])
        return out[0].numpy().astype(np.float64)

    def allowed_codes(self, position: int, prefix: np.ndarray) -> np.ndarray:
        mask = np.zeros(self.spec.vocab_size + 1, dtype=bool)
        if position < self.NUM_REGISTERS:
            mask[: self.n_codes] = True
        else:
            mask[-1] = True
        return mask
'''

OPS = [{"op": "replace", "file": _FILE, "start_line": 22, "end_line": 71, "content": _CONTENT}]
