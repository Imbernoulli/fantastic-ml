"""ActionCodec: a Perceiver VQ tokenizer, 16 mutually independent codes per chunk from a 2048-code book.

PROVENANCE
  method : Dong et al., "ActionCodec: What Makes for Good Action Tokenizers",
           arXiv:2602.15397 (Sec. 3 Eq. 1, Sec. 4.2, Sec. 5, App. A.2/A.3/B). A Perceiver encoder
           whose 16 learnable query tokens (an embodiment soft-prompt) cross-attend to the
           timestamped action sequence, a single-codebook VQ (S = 2048) on the 16 latents, and a
           Perceiver decoder whose H queries cross-attend to the 16 quantised latents. Cross-attention
           only (no self-attention), so the codes carry no "residual grammar" (Sec. 4.3).
  code   : ZibinDong/actioncodec (identical, up to
           formatting, to the HF release ZibinDong/ActionCodec-Base @65b16211 code files):
             modular_actioncodec.py:34-69 attention_op, :77-148 Attention, :151-224
             PositionalEmbedding, :235-253 FeedForward / LayerScale, :256-343
             PerceiverTransformerBlock, :346-380 EmbodimentEmbedding, :383-504 PerceiverEncoder,
             :507-641 PerceiverDecoder;
             modeling_actioncodec.py:85-103 (VectorQuantize(dim=z_dim, codebook_size, commitment_weight,
             decay, kmeans_init, threshold_ema_dead_code, rotation_trick=False, straight_through=True)),
             :178-304 _encode / _quantize / _dequantize / _decode, :307-435 encode, :438-601 decode;
           the quantiser = vector-quantize-pytorch==1.27.15 (the repo's requirements.txt pin),
             vector_quantize_pytorch.py: cdist :55-59, gumbel_sample :118-147, laplace_smoothing
             :149-151, sample_vectors :153-163, batched_bincount :228-233, kmeans :235-277,
             straight_through :279-280, ema_inplace :73-94, Codebook :346-752 (Euclidean, EMA,
             k-means init, dead-code expiry), VectorQuantize.forward :1034-1290.
           Ported VERBATIM, keeping only the code path this configuration executes (one embodiment,
           no padding mask, no self-attention, single VQ, no DDP/affine/cosine/top-k/rotation
           branches); module and buffer names are the official ones, so an official state_dict
           loads unchanged. Equivalence with the official ActionCodec + vector-quantize-pytorch
           1.27.15: same weights + real chunks -> identical codes and decoded chunks (CPU fp32),
           identical construction-time init under the same seed, and a bit-identical CPU training
           trajectory (loss, codebook, weights).
  config : the released ActionCodec-Base (HF ZibinDong/ActionCodec-Base @65b16211 config.json, the same
           as the action processor of the released LIBERO VLA ZibinDong/SmolVLM2-2.2B-ActionCodec-AR-LIBERO):
           encoder / decoder dim 384, 12 layers, 6 heads; n_tokens 16, n_quantizers 1, z_dim 512, vq_type
           "vq", vq_codebook_size 2048, vq_commitment_weight 0.25, vq_decay 0.99, vq_kmeans_init True,
           vq_threshold_ema_dead_code 2, no self-attention, no causal mask, Fourier timestamps,
           decoder_cls_size 1 (vq_quantizer_dropout 0.25 only acts on the RVQ type). Three embodiment
           entries as in the release: a_franka_libero_20hz {7, 20 Hz, duration H / 20 s -- the encoder
           reads and the decoder writes exactly the task's H-step chunk}, b_widowx_bridge_5hz {7, 5 Hz,
           3 s}, c_franka_droid_15hz {7, 15 Hz, 1 s}. The task's chunks use embodiment 0.
           Normalisation (HF model card): deltas / max(|q01|, |q99|), gripper * 2 - 1, clipped to
           [-1, 1] -- applied to Bridge / DROID; the task's chunks are already q01/q99-normalised and
           clipped deltas in [-1, 1], used as they are, the {0, 1} gripper mapped to {-1, 1}.
  pre-training (the official repo ships no codec trainer; the recipe is the paper's, App. B.3):
           data: LIBERO + BridgeData V2 + DROID, the release's three embodiments. LIBERO = the task's
             LIBERO-90 training chunks at the setting's H; Bridge = IPEC-COMMUNITY's LeRobot
             bridge_orig (OpenVLA-standardised 7-d EEF actions), 3 s windows at 5 Hz; DROID =
             lerobot/droid_1.0.1 through OpenVLA's droid_baseact_transform (cartesian velocity +
             1 - gripper position), 1 s windows at 15 Hz. Each sample's embodiment drawn uniformly
             (OURS: the paper gives no mixture).
           loss = Eq. 1 (||A - A_hat||^2 on the valid steps + the VQ terms as the official module
             configures them: EMA codebook, commitment 0.25, straight-through) + Eq. 5 (TCL: cosine
             similarity of a chunk's continuous embedding with its one-step-later neighbour against the
             other chunks of the batch) + Eq. 6 (sigmoid pairwise loss between the chunk embedding and
             its instruction's language embedding, learnable t, b). OURS where the paper is silent:
             weight 1 on Eq. 1 and 0.01 on Eq. 5 and Eq. 6 (at unit weight the alignment terms are ~500x
             the reconstruction loss and collapse the codec; 0.01 puts them at the reconstruction
             loss's scale); t, b initialised as SigLIP (t = 10, b = -10); the chunk
             embedding Z = the mean of the 16 continuous latents, projected linearly to the text
             dimension for Eq. 6; language embeddings = CLIP ViT-B/32 text features
             (openai/clip-vit-base-patch32) of the instruction, precomputed; the neighbour = the chunk
             starting one control step later in the same episode; in-batch negatives per GPU (2048);
             the "L1 penalty regulation" (form and weight not given) is not added.
           batch 8192, lr 2e-4, 100k steps (App. B.3); optimiser AdamW (torch defaults), constant lr,
             fp32 (TF32 matmuls), no grad clipping -- the paper names none of these. Data-parallel over
             the visible GPUs: each rank computes 1/world of the global batch, gradients averaged, the
             VQ's EMA / k-means / dead-code statistics synchronised by vector-quantize-pytorch's DDP
             code (a 2-rank step matches the official model + library).
           The weights are pre-trained once per H (``CustomActionTokenizer.pretrain``, run by
             scripts/pretrain_tokenizer.py) and baked into the image, sha256-pinned (MANIFEST.json);
             fit() loads them for the setting's H and memoises the training chunks' codes.
  departures:
           * the RVQ decoder post-training of App. C (Table 5: 95.2 -> 95.5 avg. success) is not
             applied (the released ActionCodec-Base is also the single-VQ model).
           * invalid strings: the paper substitutes a zero-action chunk for an invalid token
             sequence (App. A.2); decode does the same (zeros in the codec's space: zero deltas,
             gripper 0.5) for a string that is not 16 codes in [0, 2048). allowed_codes makes the
             policy emit exactly 16 codes in [0, 2048), so this never triggers at evaluation.
           * encode precision + memo: encode() evaluates the official encode (encoder forward,
             positional embeddings and the nearest-code distance) in float64; fit() runs that path
             on the GPU for every training chunk and memoises the 16 codes by a 128-bit BLAKE2b
             digest of the chunk's bytes; encode() returns the memo on a hit and runs the same
             float64 path on the CPU on a miss. The memo equals the CPU path on every training
             chunk (in float32 the GPU and CPU paths disagree on a small fraction of strings,
             fp32 near-ties of the distance formula); the float64 codes equal the official fp32
             encode() except at such near-ties.
             The codec is trained, and decodes, in float32 exactly as the official code.
"""

_FILE = "minivla/taskkit/custom_action_tokenizer.py"

_CONTENT = '''\
import dataclasses
import hashlib
import json
import math
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import time
from copy import deepcopy

import einops
import numpy as np
import torch
import torch.nn as nn
import torch.distributed as distributed
import torch.nn.functional as F
from einops import pack, rearrange, reduce, repeat, unpack

from taskkit.atok_runtime import ActionChunkTokenizer, TokenizerSpec


# =============================================================================
# Official ActionCodec modules: ZibinDong/actioncodec actioncodec/modular_actioncodec.py, verbatim
# on the code path of the default configuration (cross-attention only, qk_norm "ln",
# Fourier timestamps on the action side, sincos on the latent side).
# =============================================================================

def attention_op(q, k, v, mask=None, is_causal=False):
    heads, kv_heads = q.shape[-3], k.shape[-3]
    if heads != kv_heads:
        assert heads % kv_heads == 0
        heads_per_kv_head = heads // kv_heads
        k, v = map(lambda t: t.repeat_interleave(heads_per_kv_head, dim=1), (k, v))

    if mask is not None:
        if mask.dim() == 3:
            mask = mask.unsqueeze(1)
            mask = mask.expand(mask.shape[0], heads, -1, -1)

    out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, dropout_p=0.0, is_causal=is_causal)
    return out


class Attention(nn.Module):
    def __init__(self, hidden_size, num_heads, num_kv_heads=None, qk_norm="none", bias=False,
                 zero_init_output=False):
        super().__init__()
        num_kv_heads = num_heads if num_kv_heads is None else num_kv_heads
        self.dim = hidden_size // num_heads
        self.num_heads, self.num_kv_heads = num_heads, num_kv_heads

        self.q_proj = nn.Linear(hidden_size, hidden_size, bias=bias)
        self.k_proj = nn.Linear(hidden_size, self.dim * num_kv_heads, bias=bias)
        self.v_proj = nn.Linear(hidden_size, self.dim * num_kv_heads, bias=bias)
        self.out_proj = nn.Linear(hidden_size, hidden_size, bias=bias)

        if qk_norm == "ln":
            self.q_norm = nn.LayerNorm(self.dim, elementwise_affine=False)
            self.k_norm = nn.LayerNorm(self.dim, elementwise_affine=False)
        else:
            raise NotImplementedError(qk_norm)   # the official blocks always use "ln"

        if zero_init_output:
            nn.init.zeros_(self.out_proj.weight)
            if self.out_proj.bias is not None:
                nn.init.zeros_(self.out_proj.bias)

    def forward(self, x, context=None, mask=None, rotary_pos_emb=None, is_causal=False):
        context = x if context is None else context

        q = self.q_proj(x)
        k, v = self.k_proj(context), self.v_proj(context)

        q = einops.rearrange(q, "b l (h d) -> b h l d", h=self.num_heads)
        k = einops.rearrange(k, "b s (h d) -> b h s d", h=self.num_kv_heads)
        v = einops.rearrange(v, "b s (h d) -> b h s d", h=self.num_kv_heads)

        q, k = self.q_norm(q), self.k_norm(k)
        assert rotary_pos_emb is None   # never used by the Perceiver blocks

        out = attention_op(q, k, v, mask=mask, is_causal=is_causal)
        out = einops.rearrange(out, "b h l d -> b l (h d)")
        out = self.out_proj(out)

        return out


class PositionalEmbedding(nn.Module):
    def __init__(self, dim, encoding_type="sincos", scale=2.0):
        super().__init__()
        self.dim = dim
        self.encoding_type = encoding_type

        if encoding_type == "fourier":
            self.register_buffer("freqs", torch.randn(dim // 2) * scale, persistent=True)
        elif encoding_type == "sincos":
            pass
        else:
            raise ValueError(encoding_type)

    def _create_sincos_emb(self, seq_len, device, dtype):
        position = torch.arange(seq_len, device=device, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, self.dim, 2, device=device, dtype=torch.float32)
            * -(math.log(10000.0) / self.dim)
        )

        pos_emb = torch.zeros(seq_len, self.dim, device=device, dtype=dtype)
        pos_emb[:, 0::2] = torch.sin(position * div_term).to(dtype)
        pos_emb[:, 1::2] = torch.cos(position * div_term).to(dtype)

        return pos_emb

    def _create_fourier_emb(self, timestamps, device, dtype):
        freqs = self.freqs.to(device)
        pos_emb = torch.einsum("b t, d -> b t d", timestamps, 2 * np.pi * freqs).to(device, torch.float32)
        pos_emb = torch.cat([pos_emb.cos(), pos_emb.sin()], dim=-1).to(dtype)
        return pos_emb

    def forward(self, x, freq=None, dtype=torch.float32):
        b, t = x.shape[0], x.shape[1]
        device = x.device

        if self.encoding_type == "sincos":
            pos_emb = self._create_sincos_emb(t, device, dtype)
            pos_emb = pos_emb.unsqueeze(0).expand(b, -1, -1)
            return pos_emb * 0.1

        if freq is None:
            raise ValueError("freq must be provided when encoding_type is 'fourier'")
        if isinstance(freq, float):
            freq = torch.tensor(freq, dtype=dtype, device=device)[None].expand(b)
        timestamps = torch.einsum("t, b -> b t", torch.arange(t, dtype=dtype, device=device), 1 / freq)
        pos_emb = self._create_fourier_emb(timestamps, device, dtype)
        return pos_emb * 0.1


class FeedForward(nn.Module):
    def __init__(self, hidden_size, intermediate_size, bias=False):
        super().__init__()
        self.up_proj = nn.Linear(hidden_size, intermediate_size, bias=bias)
        self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=bias)
        self.act_fn = nn.GELU()

    def forward(self, x):
        return self.down_proj(self.act_fn(self.up_proj(x)))


class LayerScale(nn.Module):
    def __init__(self, dim, init_val=1e-2):
        super().__init__()
        self.scale = nn.Parameter(torch.full([dim], init_val))

    def forward(self, x):
        return x * self.scale


class PerceiverTransformerBlock(nn.Module):
    def __init__(self, dim, num_heads, mlp_ratio=4, dropout=0.0, qk_norm="ln", layer_scale=True,
                 zero_init_output=False, add_self_attn=False, add_causal_mask=False):
        super().__init__()
        assert not add_self_attn   # the default (and released) ActionCodec: cross-attention only
        self.add_self_attn = add_self_attn
        self.add_causal_mask = add_causal_mask

        self.norm1 = nn.LayerNorm(dim, eps=1e-2)
        self.cross_attn = Attention(hidden_size=dim, num_heads=num_heads, qk_norm=qk_norm, bias=False,
                                    zero_init_output=zero_init_output)
        self.self_attn = None

        self.norm2 = nn.LayerNorm(dim, eps=1e-2)
        self.mlp = FeedForward(hidden_size=dim, intermediate_size=int(mlp_ratio * dim), bias=True)
        self.dropout = nn.Dropout(dropout)

        self.attn_scale = LayerScale(dim) if layer_scale else nn.Identity()
        self.mlp_scale = LayerScale(dim) if layer_scale else nn.Identity()

        if zero_init_output:
            nn.init.zeros_(self.mlp.down_proj.weight)
            if self.mlp.down_proj.bias is not None:
                nn.init.zeros_(self.mlp.down_proj.bias)

    def forward(self, x, context, context_mask=None, rotary_pos_emb=None):
        residual = x
        x = self.norm1(x)
        x = self.cross_attn(x=x, context=context, mask=context_mask, rotary_pos_emb=rotary_pos_emb,
                            is_causal=False)
        x = self.dropout(x)
        x = self.attn_scale(x)
        x = x + residual

        residual = x
        x = self.norm2(x)
        x = self.mlp(x)
        x = self.dropout(x)
        x = self.mlp_scale(x)
        x = x + residual

        return x


class EmbodimentEmbedding(nn.Module):
    def __init__(self, embodiment_config, out_len, out_dim):
        super().__init__()
        self.out_len, self.out_dim = out_len, out_dim
        self.embodiment_config = embodiment_config
        self.num_embodiments = len(self.embodiment_config)
        self.embedding = nn.Embedding(self.num_embodiments, out_dim * out_len)

    def forward(self, x):
        return einops.rearrange(self.embedding(x), "b (l d) -> b l d", d=self.out_dim)


class PerceiverEncoder(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.embodiment_config = deepcopy(config.embodiment_config)

        out_len = int(config.n_tokens // config.n_quantizers)
        dim = config.encoder_dim

        _action_dim, _freq, _duration = list(), list(), list()
        for k, v in self.embodiment_config.items():
            _action_dim.append(v["action_dim"])
            _freq.append(v["freq"])
            _duration.append(v["duration"])
        self.register_buffer("_action_dim", torch.tensor(_action_dim), persistent=False)
        self.register_buffer("_freq", torch.tensor(_freq), persistent=False)
        self.register_buffer("_duration", torch.tensor(_duration), persistent=False)

        self.max_action_dim = max(v["action_dim"] for v in self.embodiment_config.values())
        self.input_proj = nn.Linear(self.max_action_dim, dim)

        self.cls_tokens = EmbodimentEmbedding(self.embodiment_config, out_len, dim)

        self.pos_emb_q = PositionalEmbedding(dim, encoding_type="sincos")
        self.pos_emb_kv = PositionalEmbedding(dim, encoding_type=config.encoder_pos_encoding_type)

        self.layers = nn.ModuleList([
            PerceiverTransformerBlock(dim=dim, num_heads=config.encoder_n_heads,
                                      add_self_attn=config.encoder_add_self_attn,
                                      add_causal_mask=config.encoder_add_causal_mask)
            for _ in range(config.encoder_n_layers)
        ])

        self.output_proj = nn.Linear(dim, config.z_dim)
        self._init_weights()

    def _init_weights(self):
        nn.init.trunc_normal_(self.input_proj.weight, std=0.02)
        if self.input_proj.bias is not None:
            nn.init.zeros_(self.input_proj.bias)
        nn.init.trunc_normal_(self.output_proj.weight, std=0.02)
        if self.output_proj.bias is not None:
            nn.init.zeros_(self.output_proj.bias)
        nn.init.trunc_normal_(self.cls_tokens.embedding.weight, std=0.02)

    def forward(self, x, embodiment_ids, padding_mask=None):
        b, seq_len, _ = x.shape

        x = self.input_proj(x)

        if isinstance(embodiment_ids, int):
            embodiment_ids = torch.tensor([embodiment_ids], dtype=torch.long, device=x.device).repeat(b)

        cls_tokens = self.cls_tokens(embodiment_ids)

        freqs = self._freq[embodiment_ids].to(x.device, x.dtype)

        pos_emb_q = self.pos_emb_q(cls_tokens)
        pos_emb_kv = self.pos_emb_kv(x, freqs)

        cls_tokens = cls_tokens + pos_emb_q
        x = x + pos_emb_kv

        if padding_mask is not None:
            padding_mask = padding_mask.unsqueeze(1).expand(-1, cls_tokens.shape[1], -1)

        for layer in self.layers:
            cls_tokens = layer(x=cls_tokens, context=x, context_mask=padding_mask)

        return self.output_proj(cls_tokens)


class PerceiverDecoder(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.embodiment_config = deepcopy(config.embodiment_config)

        dim = config.decoder_dim

        _action_dim, _freq, _duration = list(), list(), list()
        for k, v in self.embodiment_config.items():
            _action_dim.append(v["action_dim"])
            _freq.append(v["freq"])
            _duration.append(v["duration"])
        self.register_buffer("_action_dim", torch.tensor(_action_dim), persistent=False)
        self.register_buffer("_freq", torch.tensor(_freq), persistent=False)
        self.register_buffer("_duration", torch.tensor(_duration), persistent=False)

        self.max_action_dim = max(v["action_dim"] for v in self.embodiment_config.values())
        self.input_proj = nn.Linear(config.z_dim, dim)

        self.cls_tokens = EmbodimentEmbedding(self.embodiment_config, config.decoder_cls_size, dim)

        self.pos_emb_q = PositionalEmbedding(dim, encoding_type=config.decoder_pos_encoding_type)
        self.pos_emb_kv = PositionalEmbedding(dim, encoding_type="sincos")

        self.layers = nn.ModuleList([
            PerceiverTransformerBlock(dim=dim, num_heads=config.decoder_n_heads,
                                      add_self_attn=config.decoder_add_self_attn,
                                      add_causal_mask=config.decoder_add_causal_mask)
            for _ in range(config.decoder_n_layers)
        ])

        self.output_proj = nn.Linear(dim, self.max_action_dim)
        self._init_weights()

    def _init_weights(self):
        nn.init.trunc_normal_(self.input_proj.weight, std=0.02)
        if self.input_proj.bias is not None:
            nn.init.zeros_(self.input_proj.bias)
        nn.init.trunc_normal_(self.output_proj.weight, std=0.02)
        if self.output_proj.bias is not None:
            nn.init.zeros_(self.output_proj.bias)
        nn.init.trunc_normal_(self.cls_tokens.embedding.weight, std=0.02)

    def forward(self, x, embodiment_ids, durations=None):
        b, seq_len, _ = x.shape
        x = self.input_proj(x)

        if isinstance(embodiment_ids, int):
            embodiment_ids = torch.tensor([embodiment_ids], dtype=torch.long, device=x.device).repeat(b)

        cls_tokens = self.cls_tokens(embodiment_ids)

        freqs = self._freq[embodiment_ids]
        if freqs.device != x.device:
            freqs = freqs.to(x.device)

        durations = self._duration[embodiment_ids] if durations is None else durations
        if isinstance(durations, torch.Tensor) and durations.device != x.device:
            durations = durations.to(x.device)

        action_horizons = (durations * freqs).long()
        max_horizon = action_horizons.max().item()
        padding_mask = torch.arange(max_horizon, device=x.device).expand(b, -1) < action_horizons.unsqueeze(1)

        if self.config.decoder_cls_size == 1:
            cls_tokens = cls_tokens.repeat(1, max_horizon, 1)

        pos_emb_q = self.pos_emb_q(cls_tokens, freqs)
        pos_emb_kv = self.pos_emb_kv(x)

        cls_tokens = cls_tokens + pos_emb_q
        x = x + pos_emb_kv

        for layer in self.layers:
            cls_tokens = layer(x=cls_tokens, context=x)

        output = self.output_proj(cls_tokens)

        return output, padding_mask


# =============================================================================
# vector-quantize-pytorch==1.27.15 (the official requirements pin), vector_quantize_pytorch.py,
# verbatim on the path ActionCodec configures: Euclidean codebook, one head, EMA updates,
# k-means init, dead-code expiry, straight_through=True gumbel argmax, STE, commitment MSE.
# =============================================================================

def cdist(x, y, eps=1e-8):
    x2 = reduce(x ** 2, "b n d -> b n", "sum")
    y2 = reduce(y ** 2, "b n d -> b n", "sum")
    xy = torch.einsum("b i d, b j d -> b i j", x, y) * -2
    return (rearrange(x2, "b i -> b i 1") + rearrange(y2, "b j -> b 1 j") + xy).clamp(min=eps).sqrt()


def pack_one(t, pattern):
    packed, ps = pack([t], pattern)

    def unpack_one(to_unpack, unpack_pattern=None):
        unpacked, = unpack(to_unpack, ps, pattern if unpack_pattern is None else unpack_pattern)
        return unpacked

    return packed, unpack_one


def ema_inplace(old, new, decay):
    new = new.to(old)
    old.data.lerp_(new, (1. - decay) * 1.)


def gumbel_sample(logits, temperature=1., straight_through=False, dim=-1, training=True):
    # stochastic=False and topk=None, as VectorQuantize builds it for ActionCodec
    dtype, size = logits.dtype, logits.shape[dim]
    ind = logits.argmax(dim=dim)
    one_hot = F.one_hot(ind, size).type(dtype)

    if not straight_through or temperature <= 0. or not training:
        return ind, one_hot

    pi1 = (logits / temperature).softmax(dim=dim)
    one_hot = one_hot + pi1 - pi1.detach()

    return ind, one_hot


def laplace_smoothing(x, n_categories, eps=1e-5, dim=-1):
    denom = x.sum(dim=dim, keepdim=True)
    return (x + eps) / (denom + n_categories * eps)


def noop(*args, **kwargs):
    pass


def sample_vectors(samples, num):
    num_samples, device = samples.shape[0], samples.device
    if num_samples >= num:
        indices = torch.randperm(num_samples, device=device)[:num]
    else:
        indices = torch.randint(0, num_samples, (num,), device=device)

    return samples[indices]


def batched_sample_vectors(samples, num):
    return torch.stack([sample_vectors(sample, num) for sample in samples.unbind(dim=0)], dim=0)


def pad_shape(shape, size, dim=0):
    return [size if i == dim else s for i, s in enumerate(shape)]


def sample_multinomial(total_count, probs):
    device = probs.device
    probs = probs.cpu()

    total_count = probs.new_full((), total_count)
    remainder = probs.new_ones(())
    sample = torch.empty_like(probs, dtype=torch.long)

    num_probs = len(probs)

    for i, prob in enumerate(probs):
        is_last = i == (num_probs - 1)

        s = torch.binomial(total_count, prob / remainder) if not is_last else total_count
        sample[i] = s
        total_count -= s
        remainder -= prob

    assert total_count == 0, f"invalid total count {total_count}"

    return sample.to(device)


def all_gather_sizes(x, dim):
    size = torch.tensor(x.shape[dim], dtype=torch.long, device=x.device)
    all_sizes = [torch.empty_like(size) for _ in range(distributed.get_world_size())]
    distributed.all_gather(all_sizes, size)
    return torch.stack(all_sizes)


def all_gather_variably_sized(x, sizes, dim=0):
    rank = distributed.get_rank()
    all_x, works = [], []

    for i, size in enumerate(sizes):
        t = x if i == rank else x.new_empty(pad_shape(x.shape, size, dim))
        works.append(distributed.broadcast(t, src=i, async_op=True))
        all_x.append(t)

    for w in works:   # the library relies on the barrier alone; waiting on each broadcast is explicit
        w.wait()
    distributed.barrier()
    return all_x


def sample_vectors_distributed(local_samples, num):
    local_samples = rearrange(local_samples, "1 ... -> ...")

    rank = distributed.get_rank()
    all_num_samples = all_gather_sizes(local_samples, dim=0)

    if rank == 0:
        samples_per_rank = sample_multinomial(num, all_num_samples / all_num_samples.sum())
    else:
        samples_per_rank = torch.empty_like(all_num_samples)

    distributed.broadcast(samples_per_rank, src=0)
    samples_per_rank = samples_per_rank.tolist()

    local_samples = sample_vectors(local_samples, samples_per_rank[rank])
    all_samples = all_gather_variably_sized(local_samples, samples_per_rank, dim=0)
    out = torch.cat(all_samples, dim=0)

    return rearrange(out, "... -> 1 ...")


def is_distributed():
    return distributed.is_available() and distributed.is_initialized() and distributed.get_world_size() > 1


def batched_bincount(x, *, minlength):
    batch, dtype, device = x.shape[0], x.dtype, x.device
    target = torch.zeros(batch, minlength, dtype=dtype, device=device)
    values = torch.ones_like(x)
    target.scatter_add_(-1, x, values)
    return target


def kmeans(samples, num_clusters, num_iters=10, sample_fn=batched_sample_vectors, all_reduce_fn=noop):
    num_codebooks, dim, dtype, device = samples.shape[0], samples.shape[-1], samples.dtype, samples.device

    means = sample_fn(samples, num_clusters)

    for _ in range(num_iters):
        dists = -cdist(samples, means)

        buckets = torch.argmax(dists, dim=-1)
        bins = batched_bincount(buckets, minlength=num_clusters)
        all_reduce_fn(bins)

        zero_mask = bins == 0
        bins_min_clamped = bins.masked_fill(zero_mask, 1)

        new_means = buckets.new_zeros(num_codebooks, num_clusters, dim, dtype=dtype)

        new_means.scatter_add_(1, repeat(buckets, "h n -> h n d", d=dim), samples)
        new_means = new_means / rearrange(bins_min_clamped, "... -> ... 1")
        all_reduce_fn(new_means)

        means = torch.where(rearrange(zero_mask, "... -> ... 1"), means, new_means)

    return means, bins


def straight_through(src, tgt):
    return src + (tgt - src).detach()


class Codebook(nn.Module):
    def __init__(self, dim, codebook_size, num_codebooks=1, kmeans_init=False, kmeans_iters=10,
                 decay=0.8, eps=1e-5, threshold_ema_dead_code=2, straight_through=False, use_ddp=False):
        super().__init__()
        assert kmeans_init   # ActionCodec: vq_kmeans_init=True
        self.decay = decay
        embed = torch.zeros(num_codebooks, codebook_size, dim)

        self.codebook_size = codebook_size
        self.num_codebooks = num_codebooks
        self.kmeans_iters = kmeans_iters
        self.eps = eps
        self.threshold_ema_dead_code = threshold_ema_dead_code
        self.reset_cluster_size = threshold_ema_dead_code
        self.straight_through = straight_through

        # use_ddp (sync_kmeans=True): codebook statistics are summed over the ranks of a data-parallel run
        self.sample_fn = sample_vectors_distributed if use_ddp else batched_sample_vectors
        self.replace_sample_fn = sample_vectors_distributed if use_ddp else batched_sample_vectors
        self.kmeans_all_reduce_fn = distributed.all_reduce if use_ddp else noop
        self.all_reduce_fn = distributed.all_reduce if use_ddp else noop

        self.register_buffer("initted", torch.tensor(not kmeans_init))
        self.register_buffer("cluster_size", torch.ones(num_codebooks, codebook_size))
        self.register_buffer("embed_avg", embed.clone())
        self.register_buffer("embed", embed)

    @torch.jit.ignore
    def init_embed_(self, data):
        if self.initted:
            return

        embed, cluster_size = kmeans(data, self.codebook_size, self.kmeans_iters, sample_fn=self.sample_fn,
                                     all_reduce_fn=self.kmeans_all_reduce_fn)

        embed_sum = embed * rearrange(cluster_size, "... -> ... 1")

        self.embed_avg.data.copy_(embed_sum)
        self.cluster_size.data.copy_(cluster_size)
        self.update_ema()
        self.initted.data.copy_(torch.tensor(True))

    def replace(self, batch_samples, batch_mask):
        for ind, (samples, mask) in enumerate(zip(batch_samples, batch_mask)):
            sampled = self.replace_sample_fn(rearrange(samples, "... -> 1 ..."), mask.sum().item())
            sampled = rearrange(sampled, "1 ... -> ...")

            sampled = sampled.to(self.embed.data)

            self.embed.data[ind][mask] = sampled
            self.cluster_size.data[ind][mask] = self.reset_cluster_size
            self.embed_avg.data[ind][mask] = sampled * self.reset_cluster_size

    def expire_codes_(self, batch_samples):
        if self.threshold_ema_dead_code == 0:
            return

        expired_codes = self.cluster_size < self.threshold_ema_dead_code

        if not torch.any(expired_codes):
            return

        batch_samples = rearrange(batch_samples, "h ... d -> h (...) d")
        self.replace(batch_samples, batch_mask=expired_codes)

    def update_ema(self):
        cluster_size = (laplace_smoothing(self.cluster_size, self.codebook_size, self.eps)
                        * self.cluster_size.sum(dim=-1, keepdim=True))

        embed_normalized = self.embed_avg / rearrange(cluster_size, "... -> ... 1")

        self.embed.data.copy_(embed_normalized)

    def update_ema_part(self, flatten, embed_onehot):
        cluster_size = embed_onehot.sum(dim=1)
        self.all_reduce_fn(cluster_size)

        embed_sum = torch.einsum("h n d, h n c -> h c d", flatten, embed_onehot)
        embed_sum = embed_sum.contiguous()
        self.all_reduce_fn(embed_sum)

        ema_inplace(self.cluster_size, cluster_size, self.decay)
        ema_inplace(self.embed_avg, embed_sum, self.decay)

        self.update_ema()
        self.expire_codes_(flatten)

    @torch.autocast("cuda", enabled=False)
    def forward(self, x):
        needs_codebook_dim = x.ndim < 4

        x = x.float()

        if needs_codebook_dim:
            x = rearrange(x, "... -> 1 ...")

        dtype = x.dtype
        flatten, unpack_one = pack_one(x, "h * d")

        self.init_embed_(flatten)

        embed = self.embed.detach()
        embed = embed.to(dtype)

        dist = -cdist(flatten, embed)

        embed_ind, embed_onehot = gumbel_sample(dist, dim=-1, temperature=1.,
                                                straight_through=self.straight_through,
                                                training=self.training)

        embed_ind = unpack_one(embed_ind, "h *")

        if self.training:
            unpacked_onehot = unpack_one(embed_onehot, "h * c")
            quantize = torch.einsum("h b n ... c, h c d -> h b n ... d", unpacked_onehot, embed)
        else:
            repeated_embed = repeat(embed, "h c d -> h b c d", b=embed_ind.shape[1])
            repeated_embed_ind = repeat(embed_ind, "h b n -> h b n d", d=embed.shape[-1])
            quantize = repeated_embed.gather(-2, repeated_embed_ind)

        if self.training:
            self.update_ema_part(flatten, embed_onehot)

        if needs_codebook_dim:
            quantize, embed_ind = map(lambda t: rearrange(t, "1 ... -> ..."), (quantize, embed_ind))

        return quantize, embed_ind


class VectorQuantize(nn.Module):
    def __init__(self, dim, codebook_size, decay=0.8, eps=1e-5, kmeans_init=False, kmeans_iters=10,
                 threshold_ema_dead_code=0, commitment_weight=1., straight_through=False,
                 rotation_trick=None, sync_codebook=None):
        super().__init__()
        assert rotation_trick is False   # ActionCodec passes rotation_trick=False
        self.dim = dim
        self.heads = 1
        self.separate_codebook_per_head = False
        self.has_commitment_loss = commitment_weight > 0.
        self.commitment_weight = commitment_weight
        self.learnable_codebook = False
        self.rotation_trick = rotation_trick
        if sync_codebook is None:
            sync_codebook = is_distributed()
        self._codebook = Codebook(dim=dim, codebook_size=codebook_size, num_codebooks=1,
                                  kmeans_init=kmeans_init, kmeans_iters=kmeans_iters, decay=decay,
                                  eps=eps, threshold_ema_dead_code=threshold_ema_dead_code,
                                  straight_through=straight_through, use_ddp=sync_codebook)
        self.codebook_size = codebook_size
        self.register_buffer("zero", torch.tensor(0.), persistent=False)

    @property
    def codebook(self):
        return rearrange(self._codebook.embed, "1 ... -> ...")

    def get_output_from_indices(self, indices):
        return self.codebook[indices]   # project_out is the identity (codebook_dim == dim)

    def forward(self, x):
        orig_input, input_requires_grad = x, x.requires_grad
        device = x.device
        dtype = x.dtype

        quantize, embed_ind = self._codebook(x)

        quantize = quantize.type(dtype)

        commit_loss = self.zero

        if self.training:
            commit_quantize = torch.detach(quantize)
            if input_requires_grad:
                quantize = straight_through(x, quantize)

        loss = torch.tensor(0., device=device, requires_grad=self.training)

        if self.training and self.has_commitment_loss:
            commit_loss = F.mse_loss(commit_quantize, x)
            loss = loss + commit_loss * self.commitment_weight

        return quantize, embed_ind, loss


# =============================================================================
# ActionCodec (modeling_actioncodec.py), the methods on the single-VQ path.
# =============================================================================

class ActionCodecConfig:
    """configuration_actioncodec.py:10-37 defaults (only the fields the model reads)."""

    def __init__(self, embodiment_config, n_tokens=16, n_quantizers=1, z_dim=512, vq_type="vq",
                 vq_codebook_size=2048, vq_commitment_weight=0.25, vq_decay=0.99, vq_kmeans_init=True,
                 vq_threshold_ema_dead_code=2, encoder_dim=256, encoder_n_layers=6, encoder_n_heads=8,
                 encoder_add_self_attn=False, encoder_add_causal_mask=False,
                 encoder_pos_encoding_type="fourier", decoder_dim=256, decoder_n_layers=6,
                 decoder_n_heads=8, decoder_add_self_attn=False, decoder_add_causal_mask=False,
                 decoder_pos_encoding_type="fourier", decoder_cls_size=1):
        self.embodiment_config = deepcopy(embodiment_config)
        self.n_tokens, self.n_quantizers, self.z_dim, self.vq_type = n_tokens, n_quantizers, z_dim, vq_type
        self.vq_codebook_size, self.vq_commitment_weight = vq_codebook_size, vq_commitment_weight
        self.vq_decay, self.vq_kmeans_init = vq_decay, vq_kmeans_init
        self.vq_threshold_ema_dead_code = vq_threshold_ema_dead_code
        self.encoder_dim, self.encoder_n_layers, self.encoder_n_heads = encoder_dim, encoder_n_layers, encoder_n_heads
        self.encoder_add_self_attn, self.encoder_add_causal_mask = encoder_add_self_attn, encoder_add_causal_mask
        self.encoder_pos_encoding_type = encoder_pos_encoding_type
        self.decoder_dim, self.decoder_n_layers, self.decoder_n_heads = decoder_dim, decoder_n_layers, decoder_n_heads
        self.decoder_add_self_attn, self.decoder_add_causal_mask = decoder_add_self_attn, decoder_add_causal_mask
        self.decoder_pos_encoding_type = decoder_pos_encoding_type
        self.decoder_cls_size = decoder_cls_size


class ActionCodec(nn.Module):
    def __init__(self, config):
        super().__init__()
        assert config.vq_type == "vq" and config.n_quantizers == 1 and config.n_tokens % config.n_quantizers == 0
        self.config = config
        self.default_embodiment_id = 0

        self.encoder = PerceiverEncoder(config)
        self.decoder = PerceiverDecoder(config)

        self.vq = VectorQuantize(
            dim=config.z_dim,
            codebook_size=config.vq_codebook_size,
            commitment_weight=config.vq_commitment_weight,
            decay=config.vq_decay,
            kmeans_init=config.vq_kmeans_init,
            threshold_ema_dead_code=config.vq_threshold_ema_dead_code,
            rotation_trick=False,
            straight_through=True,
        )

        self.vocab_size = config.vq_codebook_size
        self.num_quantizers = config.n_quantizers
        self.n_tokens_per_quantizer = config.n_tokens // config.n_quantizers

    def _encode(self, x, embodiment_ids=None, padding_mask=None):
        embodiment_ids = embodiment_ids if embodiment_ids is not None else self.default_embodiment_id
        return self.encoder(x, embodiment_ids, padding_mask)

    def _quantize(self, z_e):
        z_q, indices, commit_loss = self.vq(z_e)
        return z_q, indices, commit_loss

    def _dequantize(self, indices):
        if len(indices.size()) == 3:
            indices = indices.squeeze(-1)
        return self.vq.get_output_from_indices(indices)

    def _decode(self, z_q, embodiment_ids=None, durations=None):
        embodiment_ids = embodiment_ids if embodiment_ids is not None else self.default_embodiment_id
        return self.decoder(z_q, embodiment_ids, durations)

    @torch.no_grad()
    def encode_tensor(self, x):
        """modeling_actioncodec.py:351-435 (eval mode, embodiment 0): (b, H, A) -> (b, 16) codes."""
        self.eval()
        ids = torch.zeros(x.shape[0], dtype=torch.long, device=x.device)
        z_e = self._encode(x, ids, None)
        _, indices, _ = self._quantize(z_e)
        return indices

    @torch.no_grad()
    def decode_tensor(self, tokens):
        """modeling_actioncodec.py:487-601 (eval mode, embodiment 0): (b, 16) codes -> (b, H, A)."""
        self.eval()
        ids = torch.zeros(tokens.shape[0], dtype=torch.long, device=tokens.device)
        indices = einops.rearrange(tokens, "b (n m) -> b m n", m=self.n_tokens_per_quantizer)
        z_q = self._dequantize(indices)
        x_recon, _ = self._decode(z_q, ids, None)
        return x_recon.float()


# =============================================================================
# The task's tokenizer: the ActionCodec-Base configuration, pre-trained once per H on the
# paper's data (LIBERO + BridgeData V2 + DROID) with the reconstruction, VQ, TCL and CLIP
# objectives; fit() loads the baked weights for the setting's H.
# =============================================================================

PRETRAINED_DIR = os.environ.get("ATOK_PRETRAINED_DIR", "/data/atok/pretrained")


def _digest(chunk):
    return hashlib.blake2b(np.ascontiguousarray(chunk, dtype=np.float32).tobytes(), digest_size=16).digest()


class _Windows:
    """Fixed-length windows (and their one-step-later neighbours) from a corpus .npz; past an episode's
    end: zero deltas and the last gripper (the task's chunk padding). Codec space per the ActionCodec-Base
    model card: deltas / max(|q01|, |q99|), clipped to [-1, 1], gripper * 2 - 1."""

    def __init__(self, path, length):
        d = np.load(path, allow_pickle=False)
        a = d["actions"].astype(np.float32)
        scale = np.maximum(np.abs(d["q01"]), np.abs(d["q99"]))[:6]
        a[:, :6] = np.clip(a[:, :6] / np.maximum(scale, 1e-8), -1.0, 1.0)
        a[:, 6] = np.clip(a[:, 6], 0.0, 1.0) * 2.0 - 1.0
        self.a, self.starts, self.L = a, d["ep_starts"].astype(np.int64), length
        lens = np.diff(self.starts)
        self.frame_ep = np.repeat(np.arange(len(lens)), lens)
        self.ep_lang = d["ep_lang"].astype(np.int64)
        self.langs = [str(x) for x in d["langs"]]
        self.lang_emb = d["lang_emb"].astype(np.float32) if "lang_emb" in d.files else None

    def _win(self, f):
        ep = self.frame_ep[f]
        end = self.starts[ep + 1]
        idx = f[:, None] + np.arange(self.L)[None]
        over = idx >= end[:, None]
        w = self.a[np.minimum(idx, (end - 1)[:, None])]
        w[..., :6] = np.where(over[..., None], 0.0, w[..., :6])
        return w

    def sample(self, rng, b):
        f = rng.integers(0, len(self.a), b)
        ep = self.frame_ep[f]
        nxt = np.where(f + 1 < self.starts[ep + 1], f + 1, np.maximum(f - 1, self.starts[ep]))
        return self._win(f), self._win(nxt), self.ep_lang[ep]


def _siglip_loss(u, y, key, valid, t, b, norm="per_row"):
    """Eq. 6 (sigmoid pairwise loss): l_ij = +1 iff chunk i and instruction j are paired (same
    instruction), -1 otherwise; rows / columns without an instruction are left out. The paper writes a
    plain double sum; norm "per_row" divides it by n (SigLIP's normalisation: grows with the batch),
    "per_pair" by n^2 (the mean over pairs: independent of the per-rank batch and the world size)."""
    if valid.sum() < 2:
        return u.sum() * 0.0
    u, y, key = u[valid], y[valid], key[valid]
    logits = t.exp() * (F.normalize(u, dim=-1) @ F.normalize(y, dim=-1).t()) + b
    lab = (key[:, None] == key[None, :]).float() * 2.0 - 1.0
    s = -F.logsigmoid(lab * logits).sum()
    return s / (u.shape[0] ** 2 if norm == "per_pair" else u.shape[0])


def _tcl_loss(z, zp):
    """Eq. 5: -log e^{S(Z^i, Z^{i+})} / (e^{S(Z^i, Z^{i+})} + sum_j e^{S(Z^i, Z^{j})}) with S the
    cosine similarity, the neighbours of the other chunks of the batch as negatives."""
    s = F.normalize(z, dim=-1) @ F.normalize(zp, dim=-1).t()
    return F.cross_entropy(s, torch.arange(s.shape[0], device=s.device))


def _pretrain_worker(cfg_path):
    """One rank of the data-parallel pre-training (spawned by CustomActionTokenizer.pretrain)."""
    with open(cfg_path) as f:
        cfg = json.load(f)
    rank, world = int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"])
    if torch.cuda.is_available():
        torch.cuda.set_device(rank)
        device = torch.device("cuda", rank)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        distributed.init_process_group("nccl", rank=rank, world_size=world)
    else:   # CPU (development checks only)
        device = torch.device("cpu")
        distributed.init_process_group("gloo", rank=rank, world_size=world)
    try:
        tok = CustomActionTokenizer(TokenizerSpec(**cfg["spec"]))
        torch.manual_seed(cfg["seed"])
        codec = tok._build().to(device).train()
        H, Lmax = tok.spec.horizon, cfg["max_len"]
        z_dim = codec.config.z_dim
        lib = np.load(cfg["libero"], allow_pickle=False)
        lx = tok._to_codec(lib["chunks"].astype(np.float32))
        lep, llang = lib["episode_ids"].astype(np.int64), lib["lang_ids"].astype(np.int64)
        lemb = lib["lang_emb"].astype(np.float32)
        nxt = np.arange(len(lx)) + 1
        nxt = np.where((nxt < len(lx)) & (lep[np.minimum(nxt, len(lx) - 1)] == lep), nxt, np.arange(len(lx)) - 1)
        nxt = np.maximum(nxt, 0)
        bridge = _Windows(cfg["bridge"], 15)       # widowx_bridge_5hz, 3 s
        droid = _Windows(cfg["droid"], 15)         # franka_droid_15hz, 1 s
        proj = nn.Linear(z_dim, lemb.shape[1]).to(device)
        t_log = nn.Parameter(torch.tensor(math.log(10.0), device=device))   # SigLIP init
        b_bias = nn.Parameter(torch.tensor(-10.0, device=device))
        params = list(codec.parameters()) + list(proj.parameters()) + [t_log, b_bias]
        opt = torch.optim.AdamW(params, lr=cfg["lr"])
        rng = np.random.default_rng(cfg["seed"] * 1000 + rank)
        bl = cfg["batch"] // world
        durations = torch.tensor([H / 20.0, 3.0, 1.0], device=device)
        offsets = [0, len(lemb), len(lemb) + len(bridge.langs)]
        hist, t0 = [], time.time()
        for step in range(cfg["steps"]):
            e = rng.integers(0, 3, bl)
            x = np.zeros((bl, Lmax, 7), np.float32)
            xp = np.zeros((bl, Lmax, 7), np.float32)
            mask = np.zeros((bl, Lmax), bool)
            key = np.full(bl, -1, np.int64)
            emb = np.zeros((bl, lemb.shape[1]), np.float32)
            i0 = np.flatnonzero(e == 0)
            if i0.size:
                k = rng.integers(0, len(lx), i0.size)
                x[i0, :H], xp[i0, :H], mask[i0, :H] = lx[k], lx[nxt[k]], True
                key[i0] = llang[k]
                emb[i0] = lemb[llang[k]]
            for eid, src in ((1, bridge), (2, droid)):
                ii = np.flatnonzero(e == eid)
                if not ii.size:
                    continue
                w, wp, lang = src.sample(rng, ii.size)
                x[ii, :15], xp[ii, :15], mask[ii, :15] = w, wp, True
                ok = lang >= 0
                key[ii] = np.where(ok, lang + offsets[eid], -1)
                emb[ii[ok]] = src.lang_emb[lang[ok]]
            X, XP = torch.from_numpy(x).to(device), torch.from_numpy(xp).to(device)
            M, E = torch.from_numpy(mask).to(device), torch.from_numpy(e).to(device)
            z_e = codec._encode(X, E, M)
            z_q, _, commit = codec._quantize(z_e)
            rec, dmask = codec._decode(z_q, E, durations[E])
            T = rec.shape[1]
            m = dmask.unsqueeze(-1).float()
            mse = ((rec - X[:, :T]) ** 2 * m).sum() / (m.sum() * 7)
            zp = codec._encode(XP, E, M)
            Z, ZP = z_e.mean(dim=1), zp.mean(dim=1)
            tcl = _tcl_loss(Z, ZP)
            key_t = torch.from_numpy(key).to(device)
            clip = _siglip_loss(proj(Z), torch.from_numpy(emb).to(device), key_t, key_t >= 0, t_log, b_bias,
                                cfg.get("clip_norm", "per_row"))
            loss = mse + commit + cfg["w_tcl"] * tcl + cfg["w_clip"] * clip
            opt.zero_grad(set_to_none=True)
            loss.backward()
            flat = torch.cat([p.grad.reshape(-1) if p.grad is not None else torch.zeros_like(p).reshape(-1)
                              for p in params])
            distributed.all_reduce(flat)
            flat /= world
            off = 0
            for p in params:
                n = p.numel()
                if p.grad is None:
                    p.grad = torch.zeros_like(p)
                p.grad.copy_(flat[off:off + n].view_as(p))
                off += n
            opt.step()
            if step % 500 == 0 or step == cfg["steps"] - 1:
                v = torch.stack([loss, mse, commit, tcl, clip]).detach()
                distributed.all_reduce(v)
                v = (v / world).tolist()
                hist.append([step] + v)
                if rank == 0:
                    print(f"[actioncodec pretrain H={H}] step {step} loss {v[0]:.5f} mse {v[1]:.5f} commit {v[2]:.5f} "
                          f"tcl {v[3]:.4f} clip {v[4]:.4f} ({time.time() - t0:.0f}s)", flush=True)
        if rank == 0:
            torch.save({"state": {k: v.detach().cpu() for k, v in codec.state_dict().items()},
                        "align": {"proj": {k: v.detach().cpu() for k, v in proj.state_dict().items()},
                                  "t_log": float(t_log), "b": float(b_bias)},
                        "steps": cfg["steps"], "history": hist, "train_sec": time.time() - t0,
                        "world": world}, cfg["out"])
        distributed.barrier()
    finally:
        distributed.destroy_process_group()


class CustomActionTokenizer(ActionChunkTokenizer):
    """ActionCodec-Base (pre-trained on LIBERO + Bridge + DROID with TCL / CLIP); 16 codes in [0, 2048)."""

    PRETRAINED_NAME = "actioncodec_base_h{H}.pt"     # baked weights: PRETRAINED_DIR/<name>, sha256 in MANIFEST.json
    FREQ = 20                         # LIBERO control rate (official "franka_libero_20hz")
    BATCH = 8192                      # App. B.3
    LR = 2e-4                         # App. B.3
    STEPS = 100_000                   # App. B.3
    # Alignment terms (Eq. 5 TCL, Eq. 6 CLIP): weights and reductions are not given in the paper or any release;
    # ours, the same at every horizon: 0.01 each, CLIP normalised per row (SigLIP), TCL the mean over anchors.
    # The paper sets the contrastive weight by the temporal token overlap it produces (Sec. 3.2; overlap rate,
    # App. B.2.1 Eq. 7; ActionCodec 72%, Table 2); at this weight the codes of chunks one step apart stay largely
    # the same, and the codec does not collapse.
    ALIGN = {H: dict(w_tcl=0.01, w_clip=0.01, clip_norm="per_row") for H in (8, 32)}
    SEED = 0
    # the released ActionCodec-Base (HF ZibinDong/ActionCodec-Base @65b16211 config.json; the same in the
    # action processor of the released LIBERO VLA, ZibinDong/SmolVLM2-2.2B-ActionCodec-AR-LIBERO)
    BASE = dict(encoder_dim=384, encoder_n_layers=12, encoder_n_heads=6,
                decoder_dim=384, decoder_n_layers=12, decoder_n_heads=6)

    def __init__(self, spec: TokenizerSpec) -> None:
        super().__init__(spec)
        self.codec = None
        self.n_codes = 16
        self.codebook_size = 2048
        assert self.n_codes <= spec.token_budget and self.codebook_size <= spec.vocab_size
        self.memo_keys = None
        self.memo_codes = None
        self._memo = None
        self.fit_log = {}

    def _config(self):
        H = self.spec.horizon
        A = self.spec.action_dim
        return ActionCodecConfig(embodiment_config={
            "a_franka_libero_20hz": {"action_dim": A, "freq": self.FREQ, "duration": H / self.FREQ},
            "b_widowx_bridge_5hz": {"action_dim": 7, "freq": 5, "duration": 3},
            "c_franka_droid_15hz": {"action_dim": 7, "freq": 15, "duration": 1},
        }, **self.BASE)

    def _build(self):
        codec = ActionCodec(self._config())
        H = self.spec.horizon
        steps = int((codec.decoder._duration[0] * codec.decoder._freq[0]).round().long().item())
        assert steps == H, (steps, H)
        return codec

    # chunk <-> the codec's [-1, 1] space
    @staticmethod
    def _to_codec(x):
        x = x.copy() if isinstance(x, np.ndarray) else x.clone()
        x[..., -1] = x[..., -1] * 2.0 - 1.0
        return x

    @staticmethod
    def _from_codec(x):
        x = np.array(x, dtype=np.float64)
        x[..., -1] = (x[..., -1] + 1.0) / 2.0
        return x

    # ------------------------------------------------------------ pre-training (off the verifier)
    def pretrain(self, libero_chunks, language_ids, languages, episode_ids, corpus_dir, out_path,
                 log=print, world=None, **_):
        """App. B.3: batch 8192, lr 2e-4, 100k steps on LIBERO (here the task's LIBERO-90 training chunks
        at the setting's H) + BridgeData V2 + DROID, one embodiment each (the released model's three
        embodiment entries), each sample's embodiment drawn uniformly. Loss = Eq. 1 (MSE + commitment;
        EMA codebook) + w x Eq. 5 (TCL) + w x Eq. 6 (CLIP-style sigmoid loss); w = 0.01 and the per-row CLIP normalisation at every H (ALIGN, ours)."""
        world = world or max(1, torch.cuda.device_count())
        steps = int(os.environ.get("ATOK_PRETRAIN_STEPS_OVERRIDE", self.STEPS))   # development checks only
        batch = int(os.environ.get("ATOK_PRETRAIN_BATCH_OVERRIDE", self.BATCH))
        tmp = tempfile.mkdtemp(prefix="actioncodec_pretrain_")
        procs = []
        try:
            emb = np.load(os.path.join(corpus_dir, "libero90_lang.npz"), allow_pickle=False)
            index = {str(s): i for i, s in enumerate(emb["langs"])}
            missing = [s for s in languages if s.lower() not in index]
            if missing:
                raise RuntimeError(f"no text embedding for LIBERO instructions {missing[:3]}")
            lang_emb = np.stack([emb["lang_emb"][index[s.lower()]] for s in languages]).astype(np.float32)
            np.savez(os.path.join(tmp, "libero.npz"), chunks=np.ascontiguousarray(libero_chunks, dtype=np.float32),
                     episode_ids=np.asarray(episode_ids), lang_ids=np.asarray(language_ids), lang_emb=lang_emb)
            cfg = {"spec": dataclasses.asdict(self.spec), "steps": steps, "batch": batch, "lr": self.LR,
                   "w_tcl": self.ALIGN[self.spec.horizon]["w_tcl"], "w_clip": self.ALIGN[self.spec.horizon]["w_clip"],
                   "clip_norm": self.ALIGN[self.spec.horizon]["clip_norm"],
                   "seed": self.SEED, "max_len": max(self.spec.horizon, 15), "libero": os.path.join(tmp, "libero.npz"),
                   "bridge": os.path.join(corpus_dir, "ipec_bridge_orig.npz"),
                   "droid": os.path.join(corpus_dir, "droid.npz"), "out": str(out_path)}
            with open(os.path.join(tmp, "cfg.json"), "w") as f:
                json.dump(cfg, f)
            with socket.socket() as sk:
                sk.bind(("127.0.0.1", 0))
                port = sk.getsockname()[1]
            code = ("import json, sys; sys.path[:0] = json.loads(sys.argv[1]); import importlib; "
                    "importlib.import_module(sys.argv[2])._pretrain_worker(sys.argv[3])")
            env = dict(os.environ, MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port), WORLD_SIZE=str(world))
            for r in range(world):
                procs.append(subprocess.Popen(
                    [sys.executable, "-c", code, json.dumps(sys.path), type(self).__module__,
                     os.path.join(tmp, "cfg.json")], env=dict(env, RANK=str(r), LOCAL_RANK=str(r))))
            while any(p.poll() is None for p in procs):
                if any(p.poll() not in (None, 0) for p in procs):
                    break
                time.sleep(5)
            if not (all(p.poll() == 0 for p in procs) and os.path.exists(out_path)):
                raise RuntimeError(f"pre-training failed: return codes {[p.poll() for p in procs]}")
            return out_path
        finally:
            for p in procs:
                if p.poll() is None:
                    p.kill()
                    p.wait()
            shutil.rmtree(tmp, ignore_errors=True)

    # ------------------------------------------------------------ fit = load the baked weights
    def _weights(self):
        name = self.PRETRAINED_NAME.format(H=self.spec.horizon)
        path = os.path.join(PRETRAINED_DIR, name)
        man = json.load(open(os.path.join(PRETRAINED_DIR, "MANIFEST.json")))
        h = hashlib.sha256(open(path, "rb").read()).hexdigest()
        if h != man[name]["sha256"]:
            raise RuntimeError(f"{path}: sha256 {h} != MANIFEST {man[name]['sha256']}")
        return torch.load(path, map_location="cpu")

    def fit(self, chunks: np.ndarray) -> None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        ck = self._weights()
        codec = self._build()
        codec.load_state_dict(ck["state"])
        codec.eval()
        self.codec = codec.to(device)
        self._enc64_cache = {}
        data = torch.from_numpy(self._to_codec(np.ascontiguousarray(chunks, dtype=np.float32))).to(device)
        n = data.shape[0]
        # memo: the codes of every training chunk, computed once on the GPU by the float64
        # encode path (the same path encode() runs on the CPU on a memo miss)
        t1 = time.time()
        codes = torch.empty(n, self.n_codes, dtype=torch.int16)
        for s in range(0, n, 8192):
            codes[s:s + 8192] = self._codes64(data[s:s + 8192]).to(torch.int16).cpu()
        keys = [_digest(c) for c in np.ascontiguousarray(chunks, dtype=np.float32)]
        self.memo_keys = np.frombuffer(b"".join(keys), dtype=np.uint8).reshape(n, 16).copy()
        self.memo_codes = codes.numpy()
        memo_sec = time.time() - t1
        self.codec = codec.to("cpu")
        self._enc64_cache = {}
        self._memo = None
        self.fit_log = {"steps": ck.get("steps"), "train_sec": ck.get("train_sec"), "memo_sec": memo_sec,
                        "codes_used_train": int(np.unique(self.memo_codes).size)}
        del data

    def __getstate__(self):
        state = dict(self.__dict__)
        state["_memo"] = None
        state["_enc64_cache"] = {}
        return state

    def _enc64(self, device):
        cache = self.__dict__.setdefault("_enc64_cache", {})
        key = str(device)
        if key not in cache:
            enc = deepcopy(self.codec.encoder).double().to(device).eval()
            embed = self.codec.vq.codebook.detach().double().to(device)
            cache[key] = (enc, embed)
        return cache[key]

    @torch.no_grad()
    def _codes64(self, x):
        """The official encode (PerceiverEncoder.forward + nearest-code argmax, eval mode) evaluated
        in float64, positional embeddings included (modular_actioncodec.py:171-222, 458-504;
        vector_quantize_pytorch.py cdist). (b, H, A) codec-space chunks -> (b, 16) codes."""
        enc, embed = self._enc64(x.device)
        f64, dev = torch.float64, x.device
        x = x.to(f64)
        b, t, _ = x.shape
        h = enc.input_proj(x)
        ids = torch.zeros(b, dtype=torch.long, device=dev)
        cls = enc.cls_tokens(ids)
        L, dim = cls.shape[1], cls.shape[2]
        position = torch.arange(L, device=dev, dtype=f64).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, dim, 2, device=dev, dtype=f64) * -(math.log(10000.0) / dim))
        pe_q = torch.zeros(L, dim, device=dev, dtype=f64)
        pe_q[:, 0::2] = torch.sin(position * div_term)
        pe_q[:, 1::2] = torch.cos(position * div_term)
        pe_q = pe_q.unsqueeze(0).expand(b, -1, -1) * 0.1
        freq = enc._freq[ids].to(dev, f64)
        timestamps = torch.einsum("t, b -> b t", torch.arange(t, dtype=f64, device=dev), 1 / freq)
        ang = torch.einsum("b t, d -> b t d", timestamps, 2 * np.pi * enc.pos_emb_kv.freqs.to(dev, f64))
        pe_kv = torch.cat([ang.cos(), ang.sin()], dim=-1) * 0.1
        cls = cls + pe_q
        h = h + pe_kv
        for layer in enc.layers:
            cls = layer(x=cls, context=h)
        z = enc.output_proj(cls)
        dist = -cdist(z.reshape(1, b * z.shape[1], z.shape[2]), embed[None])
        return dist.argmax(dim=-1).reshape(b, z.shape[1])

    def _lookup(self, chunk):
        if self.memo_keys is None:
            return None
        if self._memo is None:
            self._memo = {bytes(k): i for i, k in enumerate(self.memo_keys)}
        i = self._memo.get(_digest(chunk))
        return None if i is None else self.memo_codes[i].astype(np.int64)

    def encode_network(self, chunk: np.ndarray) -> np.ndarray:
        x = torch.from_numpy(self._to_codec(np.asarray(chunk, dtype=np.float32).reshape(
            1, self.spec.horizon, self.spec.action_dim)))
        return self._codes64(x)[0].numpy().astype(np.int64)

    def encode(self, chunk: np.ndarray) -> np.ndarray:
        hit = self._lookup(chunk)
        return hit if hit is not None else self.encode_network(chunk)

    def decode(self, codes: np.ndarray) -> np.ndarray:
        c = np.asarray(codes, dtype=np.int64).reshape(-1)
        if c.shape[0] != self.n_codes or c.min() < 0 or c.max() >= self.codebook_size:
            # App. A.2: an invalid token sequence is replaced by a zero-action chunk
            return self._from_codec(np.zeros((self.spec.horizon, self.spec.action_dim)))
        with torch.inference_mode():
            out = self.codec.decode_tensor(torch.from_numpy(c)[None])
        return self._from_codec(out[0].numpy())

    def allowed_codes(self, position: int, prefix: np.ndarray) -> np.ndarray:
        mask = np.zeros(self.spec.vocab_size + 1, dtype=bool)
        if position < self.n_codes:
            mask[: self.codebook_size] = True
        else:
            mask[-1] = True
        return mask
'''

OPS = [{"op": "replace", "file": _FILE, "start_line": 22, "end_line": 71, "content": _CONTENT}]
