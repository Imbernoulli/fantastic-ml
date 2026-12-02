"""VQ-VLA: a causal-convolution residual-VQ action tokenizer pre-trained on a large action corpus (ICCV 2025).

PROVENANCE
  method : Wang et al., "VQ-VLA: Improving Vision-Language-Action Models via Scaling Vector-Quantized
           Action Tokenizers", ICCV 2025, arXiv:2507.01016. The action chunk is treated as a
           single-channel T x 7 image with sinusoidal time and learned action-type (xyz / euler /
           gripper) embeddings as input channels; a causal 2-D convolutional encoder compresses it to a
           128-d latent, quantised by a 4-level residual VQ (256 codes per level); a causal convolutional
           decoder reconstructs the chunk. The VLA predicts the 4 codes, level g's code c as token
           c + 256 g (prismatic/vla/action_tokenizer.py VQVAEActionTokenizer, offset 256).
  code   : xiaoxiao0406/VQ-VLA @7fb78e63f5c0f7baf6d340166ffea527c6514610, ported on the code path of the
           released configuration (train_vae/scripts/action_vqvae_config/config_action_type_pe_time_pe.json,
           ActionVQVAEPE with use_action_type_pe and use_time_pe):
             prismatic/action_vqvae/modeling_causal_conv.py (CausalGroupNorm, CausalConv2d),
             modeling_resnet.py:15-147 (CausalResnetBlock2D, default time-embedding norm, silu),
             modeling_block.py:373-414, 574-623 (DownEncoderBlockCausal2D, UpDecoderBlockCausal2D),
             modeling_enc_dec.py (ActionVQVaeEncoder, ActionVQVaeDecoder),
             modeling_causal_vae.py:188-399 (ActionVQVAEPE: embeddings, encode, decode, forward loss =
               MSE + 5 x commitment),
             residual_vq.py:108-451 (ResidualVQ, 4 quantizers, no dropout) and vector_quantize_pytorch.py
               (VectorQuantize / EuclideanCodebook on the configured path: k-means init (10 iters), EMA
               decay 0.8, no dead-code expiry, commitment weight 1, rotation-trick gradients).
           Unchanged except: diffusers' ConfigMixin / ModelMixin / BaseOutput wrappers dropped (plain
           nn.Module, keyword arguments), einx.get_at replaced by the equivalent gather, unused branches
           (attention, ada_group / spatial norms, affine / cosine / multi-head codebooks) dropped.
  config : the released config: encoder/decoder block_out_channels (128, 256, 256, 512), 4 layers per
           block, 4 extra residual blocks, GroupNorm 32 groups, silu, latent 128 channels,
           num_frequencies 10 (min 0, max 8), 4 residual levels x 256 codes, kmeans_init.
  training recipe (scripts/train_action_vqvae.sh + train_vae/scripts/train_action_vqvae.py +
           prismatic/trainer_misc/vae_ddp_trainer.py): AdamW lr 5e-5, betas (0.9, 0.95), weight decay
           2e-4, cosine schedule to min_lr 1e-5, no warm-up, grad-norm clip 1.0, bf16 autocast, batch
           1024, 400k steps, seed 42; loss = MSE + 5 x commitment.
  data   : the released tokenizer all_data_vq.pth is trained on OXE + RH20T + LIBERO + ManiSkill + RLBench
           (README); the repo's mixture of that composition, ``action_tokenizer_1real_1sim``
           (prismatic/vla/datasets/rlds/oxe/mixtures.py), is used with its weights, sampling weight =
           weight x frames (VqVAERLDSDataset: balance_weights=True) and OpenVLA's BOUNDS_Q99 action
           normalisation per dataset (six deltas to [-1, 1], gripper absolute). Sources:

             * 24 Open X-Embodiment subsets: IPEC-COMMUNITY's LeRobot conversions (OpenVLA-standardised
               actions); DROID: lerobot/droid_1.0.1 through OpenVLA's droid_baseact_transform.
             * LIBERO: libero_90 = the task's LIBERO-90 training chunks; spatial / object / goal / 10:
               IPEC-COMMUNITY's no_noops LeRobot conversions.
             * ManiSkill: RECONSTRUCTION -- Open X-Embodiment's public ManiSkill2 RLDS (the mixture's
               ``maniskill_dataset_converted_externally_to_rlds``), read through OpenVLA's own loader;
               the ~120k self-generated ManiSkill trajectories the paper describes are not released.
             * RH20T: RECONSTRUCTION -- VQ-VLA's RH20T RLDS is not released; rebuilt from the official
               RH20T lowdim release following their transform (transforms.py:796: TCP pose in the base
               frame + gripper), at the first camera's timestamps.
             * RLBench: RECONSTRUCTION -- VQ-VLA's ``rl_bench`` RLDS (tasks unknown) is not released;
               PerAct's 18-task RLBench demonstrations (train split) stand in, as EEF pose deltas +
               gripper_open.
  horizon: the released tokenizer encodes 5-step windows (temporal_compression_ratio 5, decoder keeps the
           last 5 of its 8 output steps): one latent (4 RVQ codes) per window; its decoder takes a single
           latent. Retrained here with 8-step windows (temporal_compression_ratio 8: three stride-2 causal
           convolutions map the 8 x 7 window to one latent exactly; the decoder's native 8 output steps).
           H = 8: one window, 4 codes. H = 32: an 8-STEP-WINDOW CONCATENATION ADAPTATION (OURS) -- the
           same trained H = 8 tokenizer encodes four consecutive, non-overlapping 8-step windows and their
           codes are concatenated: 16 codes = 4 windows x 4 RVQ codes, window by window, levels inside
           (the order of VQ-VLA's get_code). This is NOT a joint encoding of the 32-step chunk into four
           latent positions; that variant (the same architecture leaving 4 latent steps) collapses under
           the VQ-VLA recipe and mixture. The policy protocol is
           unchanged (H = 32 predicted, K = 16 executed, one query per 16 steps): the windows only split
           the tokenizer, never the policy's observations or replanning.
  pre-training and the image: pre-trained once, at H = 8 (``CustomActionTokenizer.pretrain``, one GPU, run
           by scripts/pretrain_tokenizer.py) and baked into the image, sha256-pinned (MANIFEST.json);
           fit() loads the weights for the setting's H and memoises the training chunks' codes (float64
           encode: GPU memo == CPU path); at H = 32 also each 8-step window's codes, so a chunk missing
           the chunk memo re-encodes only its windows that miss the window memo.
"""

_FILE = "minivla/taskkit/custom_action_tokenizer.py"

_CONTENT = '''\
import hashlib
import json
import math
import os
import time
from typing import Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import pack, rearrange, reduce, repeat, unpack

from taskkit.atok_runtime import ActionChunkTokenizer, TokenizerSpec

PRETRAINED_DIR = os.environ.get("ATOK_PRETRAINED_DIR", "/data/atok/pretrained")


def _trunc_normal_(t, std=0.02):
    nn.init.trunc_normal_(t, std=std)


# =============================================================================
# modeling_causal_conv.py
# =============================================================================

def cast_tuple(t, length=1):
    return t if isinstance(t, tuple) else ((t,) * length)


class CausalGroupNorm(nn.GroupNorm):
    def forward(self, x):
        if x.dim() == 4:
            t = x.shape[2]
            x = rearrange(x, "b c t d -> (b t) c d")
            x = super().forward(x)
            x = rearrange(x, "(b t) c d -> b c t d", t=t)
        else:
            raise ValueError(f"The dim of input:{x.dim()} is wrong.")
        return x


class CausalConv2d(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, pad_mode="constant", **kwargs):
        super().__init__()
        if isinstance(kernel_size, int):
            kernel_size = cast_tuple(kernel_size, 2)
        time_kernel_size, action_kernel_size = kernel_size
        self.time_kernel_size = time_kernel_size
        dilation = kwargs.pop("dilation", 1)
        self.pad_mode = pad_mode
        if isinstance(stride, int):
            stride = (stride, stride)
        time_pad = dilation * (time_kernel_size - 1)
        action_pad = action_kernel_size // 2
        self.temporal_stride = stride[0]
        self.time_pad = time_pad
        self.time_causal_padding = (time_pad, 0, action_pad, action_pad)
        self.time_uncausal_padding = (action_pad, action_pad, 0, 0)
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, stride=stride, padding=0, dilation=dilation,
                              **kwargs)

    def forward(self, x):
        pad_mode = self.pad_mode if self.time_pad < x.shape[2] else "constant"
        x = F.pad(x, self.time_causal_padding, mode=pad_mode)
        if x.dim() == 3:
            x = x.unsqueeze(1)
        x = self.conv(x)
        return x


# =============================================================================
# modeling_resnet.py (CausalResnetBlock2D, time_embedding_norm "default", silu)
# =============================================================================

class CausalResnetBlock2D(nn.Module):
    def __init__(self, *, in_channels, out_channels=None, dropout=0.0, groups=32, eps=1e-6,
                 output_scale_factor=1.0, conv_shortcut_bias=True):
        super().__init__()
        out_channels = in_channels if out_channels is None else out_channels
        self.in_channels, self.out_channels = in_channels, out_channels
        self.output_scale_factor = output_scale_factor
        self.norm1 = CausalGroupNorm(num_groups=groups, num_channels=in_channels, eps=eps, affine=True)
        self.conv1 = CausalConv2d(in_channels, out_channels, kernel_size=3, stride=1)
        self.norm2 = CausalGroupNorm(num_groups=groups, num_channels=out_channels, eps=eps, affine=True)
        self.dropout = torch.nn.Dropout(dropout)
        self.conv2 = CausalConv2d(out_channels, out_channels, kernel_size=3, stride=1)
        self.nonlinearity = nn.SiLU()
        self.conv_shortcut = None
        if self.in_channels != out_channels:
            self.conv_shortcut = CausalConv2d(in_channels, out_channels, kernel_size=1, stride=1,
                                              bias=conv_shortcut_bias)

    def forward(self, input_tensor):
        hidden_states = self.norm1(input_tensor)
        hidden_states = self.nonlinearity(hidden_states)
        hidden_states = self.conv1(hidden_states)
        hidden_states = self.norm2(hidden_states)
        hidden_states = self.nonlinearity(hidden_states)
        hidden_states = self.dropout(hidden_states)
        hidden_states = self.conv2(hidden_states)
        if self.conv_shortcut is not None:
            input_tensor = self.conv_shortcut(input_tensor)
        return (input_tensor + hidden_states) / self.output_scale_factor


# =============================================================================
# modeling_block.py (DownEncoderBlockCausal2D / UpDecoderBlockCausal2D)
# =============================================================================

class CausalResnetStack(nn.Module):
    def __init__(self, in_channels, out_channels, num_layers=1, dropout=0.0, resnet_eps=1e-6, resnet_groups=32):
        super().__init__()
        self.resnets = nn.ModuleList([
            CausalResnetBlock2D(in_channels=in_channels if i == 0 else out_channels, out_channels=out_channels,
                                eps=resnet_eps, groups=resnet_groups, dropout=dropout)
            for i in range(num_layers)])

    def forward(self, hidden_states):
        for resnet in self.resnets:
            hidden_states = resnet(hidden_states)
        return hidden_states


# =============================================================================
# modeling_enc_dec.py
# =============================================================================

class ActionVQVaeEncoder(nn.Module):
    def __init__(self, in_channels=1, out_channels=128, block_out_channels=(64,), layers_per_block=(2,),
                 norm_num_groups=32, block_dropout=(0.0,), num_res_blocks=4):
        super().__init__()
        self.conv_in = CausalConv2d(in_channels, block_out_channels[0], kernel_size=3, stride=1)
        self.down_blocks = nn.ModuleList([])
        self.conv_blocks = nn.ModuleList([])
        output_channel = block_out_channels[0]
        for i in range(len(block_out_channels)):
            input_channel = output_channel
            output_channel = block_out_channels[i]
            self.down_blocks.append(CausalResnetStack(input_channel, output_channel, layers_per_block[i],
                                                      block_dropout[i], 1e-6, norm_num_groups))
            if i < len(block_out_channels) - 1:
                self.conv_blocks.append(CausalConv2d(output_channel, output_channel, kernel_size=3, stride=2))
            else:
                self.conv_blocks.append(nn.Identity(output_channel))
        self.res_blocks = CausalResnetStack(block_out_channels[-1], block_out_channels[-1], num_res_blocks, 0.0,
                                            1e-6, norm_num_groups)
        self.conv_norm_out = CausalGroupNorm(num_channels=block_out_channels[-1], num_groups=norm_num_groups, eps=1e-6)
        self.conv_act = nn.SiLU()
        self.conv_out = CausalConv2d(block_out_channels[-1], out_channels, kernel_size=3, stride=1)

    def forward(self, sample):
        sample = self.conv_in(sample)
        for i, down_block in enumerate(self.down_blocks):
            sample = down_block(sample)
            if i < len(self.down_blocks) - 1:
                sample = self.conv_blocks[i](sample)
        sample = self.res_blocks(sample)
        sample = self.conv_norm_out(sample)
        sample = self.conv_act(sample)
        sample = self.conv_out(sample)
        return sample


class ActionVQVaeDecoder(nn.Module):
    def __init__(self, in_channels=1, out_channels=1, block_out_channels=(64,), layers_per_block=(2,),
                 norm_num_groups=32, block_dropout=(0.0,), temporal_downsample=(True, True, True),
                 num_res_blocks=4, action_window_size=5):
        super().__init__()
        self.temporal_downsample = temporal_downsample
        self.conv_in = CausalConv2d(in_channels, block_out_channels[-1], kernel_size=3, stride=1)
        self.action_window_size = action_window_size
        self.res_blocks = CausalResnetStack(block_out_channels[-1], block_out_channels[-1], num_res_blocks, 0.0,
                                            1e-6, norm_num_groups)
        self.up_blocks = nn.ModuleList([])
        self.conv_blocks = nn.ModuleList([])
        reversed_block_out_channels = list(reversed(block_out_channels))
        output_channel = reversed_block_out_channels[0]
        n = len(block_out_channels)
        for i in range(n):
            j = n - 1 - i
            prev_output_channel = output_channel
            output_channel = reversed_block_out_channels[i]
            self.up_blocks.insert(0, CausalResnetStack(prev_output_channel, output_channel, layers_per_block[i],
                                                       block_dropout[i], 1e-6, norm_num_groups))
            if j > 0:
                if self.temporal_downsample[j - 1]:
                    self.conv_blocks.insert(0, CausalConv2d(output_channel, output_channel * 2 * 2, kernel_size=3))
                else:
                    self.conv_blocks.insert(0, nn.Identity(output_channel))
        self.projection = nn.Linear(8, 7)
        self.conv_norm_out = CausalGroupNorm(num_channels=block_out_channels[0], num_groups=norm_num_groups, eps=1e-6)
        self.conv_act = nn.SiLU()
        self.conv_out = CausalConv2d(block_out_channels[0], out_channels, kernel_size=3, stride=1)

    def forward(self, sample):
        # the released code unsqueezes a (B, C) latent to (B, C, 1, 1); a (B, C, t, 1) latent (H = 32 here)
        # is decoded through the same stages
        if sample.dim() == 2:
            sample = sample.unsqueeze(-1).unsqueeze(-1)
        sample = self.conv_in(sample)
        sample = self.res_blocks(sample)
        upscale_dtype = next(iter(self.up_blocks.parameters())).dtype
        sample = sample.to(upscale_dtype)
        for i, up_block in enumerate(reversed(self.up_blocks)):
            i = len(self.up_blocks) - 1 - i
            sample = up_block(sample)
            if i > 0:
                t_stride = 2 if self.temporal_downsample[i - 1] else 1
                s_stride = 2 if self.temporal_downsample[i - 1] else 1
                sample = self.conv_blocks[i - 1](sample)
                sample = rearrange(sample, "B  (C ts asize) T A-> B C (T ts) (A asize)", ts=t_stride, asize=s_stride)
        sample = self.projection(sample)
        sample = self.conv_norm_out(sample)
        sample = self.conv_act(sample)
        sample = self.conv_out(sample)
        sample = sample[:, 0, -self.action_window_size:, :]
        return sample


# =============================================================================
# vector_quantize_pytorch.py (VQ-VLA's copy), on the configured path
# =============================================================================

def l2norm(t, dim=-1, eps=1e-6):
    return F.normalize(t, p=2, dim=dim, eps=eps)


def safe_div(num, den, eps=1e-6):
    return num / den.clamp(min=eps)


def cdist(x, y):
    x2 = reduce(x ** 2, "b n d -> b n", "sum")
    y2 = reduce(y ** 2, "b n d -> b n", "sum")
    xy = torch.einsum("b i d, b j d -> b i j", x, y) * -2
    return (rearrange(x2, "b i -> b i 1") + rearrange(y2, "b j -> b 1 j") + xy).clamp(min=0).sqrt()


def ema_inplace(old, new, decay):
    old.lerp_(new, 1 - decay)


def pack_one(t, pattern):
    packed, ps = pack([t], pattern)

    def unpack_one(to_unpack, unpack_pattern=None):
        (unpacked,) = unpack(to_unpack, ps, unpack_pattern if unpack_pattern is not None else pattern)
        return unpacked

    return packed, unpack_one


def laplace_smoothing(x, n_categories, eps=1e-5, dim=-1):
    denom = x.sum(dim=dim, keepdim=True)
    return (x + eps) / (denom + n_categories * eps)


def sample_vectors(samples, num):
    num_samples, device = samples.shape[0], samples.device
    if num_samples >= num:
        indices = torch.randperm(num_samples, device=device)[:num]
    else:
        indices = torch.randint(0, num_samples, (num,), device=device)
    return samples[indices]


def batched_sample_vectors(samples, num):
    return torch.stack([sample_vectors(sample, num) for sample in samples.unbind(dim=0)], dim=0)


def batched_bincount(x, *, minlength):
    batch, dtype, device = x.shape[0], x.dtype, x.device
    target = torch.zeros(batch, minlength, dtype=dtype, device=device)
    values = torch.ones_like(x)
    target.scatter_add_(-1, x, values)
    return target


def kmeans(samples, num_clusters, num_iters=10):
    num_codebooks, dim, dtype = samples.shape[0], samples.shape[-1], samples.dtype
    means = batched_sample_vectors(samples, num_clusters)
    for _ in range(num_iters):
        dists = -cdist(samples, means)
        buckets = torch.argmax(dists, dim=-1)
        bins = batched_bincount(buckets, minlength=num_clusters)
        zero_mask = bins == 0
        bins_min_clamped = bins.masked_fill(zero_mask, 1)
        new_means = buckets.new_zeros(num_codebooks, num_clusters, dim, dtype=dtype)
        new_means.scatter_add_(1, repeat(buckets, "h n -> h n d", d=dim), samples)
        new_means = new_means / rearrange(bins_min_clamped, "... -> ... 1")
        means = torch.where(rearrange(zero_mask, "... -> ... 1"), means, new_means)
    return means, bins


def efficient_rotation_trick_transform(u, q, e):
    e = rearrange(e, "b d -> b 1 d")
    w = l2norm(u + q, dim=1).detach()
    return (e - 2 * (e @ rearrange(w, "b d -> b d 1") @ rearrange(w, "b d -> b 1 d"))
            + 2 * (e @ rearrange(u, "b d -> b d 1").detach() @ rearrange(q, "b d -> b 1 d").detach()))


def rotate_to(src, tgt):
    src, inverse = pack_one(src, "* d")
    tgt, _ = pack_one(tgt, "* d")
    norm_src = src.norm(dim=-1, keepdim=True)
    norm_tgt = tgt.norm(dim=-1, keepdim=True)
    rotated_tgt = efficient_rotation_trick_transform(safe_div(src, norm_src), safe_div(tgt, norm_tgt), src).squeeze()
    rotated = rotated_tgt * safe_div(norm_tgt, norm_src).detach()
    return inverse(rotated)


class EuclideanCodebook(nn.Module):
    """kmeans_init=True, EMA updates, threshold_ema_dead_code 0 (VectorQuantize's default), one codebook."""

    def __init__(self, dim, codebook_size, kmeans_iters=10, decay=0.8, eps=1e-5):
        super().__init__()
        self.decay, self.eps = decay, eps
        embed = torch.zeros(1, codebook_size, dim)
        self.codebook_size = codebook_size
        self.kmeans_iters = kmeans_iters
        self.register_buffer("initted", torch.Tensor([False]))
        self.register_buffer("cluster_size", torch.ones(1, codebook_size))
        self.register_buffer("embed_avg", embed.clone())
        self.register_buffer("embed", embed)

    @torch.jit.ignore
    def init_embed_(self, data):
        if self.initted:
            return
        embed, cluster_size = kmeans(data, self.codebook_size, self.kmeans_iters)
        embed_sum = embed * rearrange(cluster_size, "... -> ... 1")
        self.embed.data.copy_(embed)
        self.embed_avg.data.copy_(embed_sum)
        self.cluster_size.data.copy_(cluster_size)
        self.initted.data.copy_(torch.Tensor([True]))

    def update_ema(self):
        cluster_size = laplace_smoothing(self.cluster_size, self.codebook_size, self.eps) * self.cluster_size.sum(
            dim=-1, keepdim=True)
        embed_normalized = self.embed_avg / rearrange(cluster_size, "... -> ... 1")
        self.embed.data.copy_(embed_normalized)

    @torch.autocast("cuda", enabled=False)
    def forward(self, x):
        x = x.float()
        x = rearrange(x, "... -> 1 ...")
        flatten, unpack_one = pack_one(x, "h * d")
        self.init_embed_(flatten)
        embed = self.embed.detach()
        dist = -cdist(flatten, embed)
        embed_ind = dist.argmax(dim=-1)
        embed_onehot = F.one_hot(embed_ind, self.codebook_size).type(dist.dtype)
        embed_ind = unpack_one(embed_ind, "h *")
        if self.training:
            unpacked_onehot = unpack_one(embed_onehot, "h * c")
            quantize = torch.einsum("h b n c, h c d -> h b n d", unpacked_onehot, embed)
        else:
            quantize = embed[0][embed_ind[0]][None]
        if self.training:
            cluster_size = embed_onehot.sum(dim=1)
            ema_inplace(self.cluster_size.data, cluster_size, self.decay)
            embed_sum = torch.einsum("h n d, h n c -> h c d", flatten, embed_onehot).contiguous()
            ema_inplace(self.embed_avg.data, embed_sum, self.decay)
            self.update_ema()
        quantize, embed_ind = map(lambda t: rearrange(t, "1 ... -> ..."), (quantize, embed_ind))
        return quantize, embed_ind


class VectorQuantize(nn.Module):
    """commitment_weight 1, rotation_trick True (VectorQuantize defaults on VQ-VLA's path)."""

    def __init__(self, dim, codebook_size, kmeans_iters=10, decay=0.8):
        super().__init__()
        self._codebook = EuclideanCodebook(dim, codebook_size, kmeans_iters, decay)
        self.commitment_weight = 1.0
        self.codebook_size = codebook_size

    def forward(self, x):
        quantize, embed_ind = self._codebook(x)
        commit_loss = x.new_zeros(())
        if self.training:
            commit_quantize = quantize.detach()
            quantize = rotate_to(x, quantize)
            commit_loss = F.mse_loss(commit_quantize, x)
        loss = x.new_zeros((1,)) + commit_loss * self.commitment_weight
        return quantize, embed_ind, loss


class ResidualVQ(nn.Module):
    def __init__(self, dim, num_quantizers, codebook_size):
        super().__init__()
        self.layers = nn.ModuleList([VectorQuantize(dim, codebook_size) for _ in range(num_quantizers)])

    def forward(self, x):
        quantized_out, residual = 0.0, x
        all_losses, all_indices = [], []
        for vq in self.layers:
            quantized, embed_indices, loss = vq(residual)
            residual = residual - quantized.detach()
            quantized_out = quantized_out + quantized
            all_indices.append(embed_indices)
            all_losses.append(loss)
        return quantized_out, torch.stack(all_indices, dim=-1), torch.stack(all_losses, dim=-1)

    def get_output_from_indices(self, indices):
        """indices (b, n, q) -> summed codes (b, n, d) (get_codes_from_indices + sum; project_out = id)."""
        return sum(self.layers[q]._codebook.embed[0][indices[..., q]] for q in range(len(self.layers)))


# =============================================================================
# modeling_causal_vae.py: ActionVQVAEPE
# =============================================================================

class ActionVQVAEPE(nn.Module):
    def __init__(self, encoder_out_channels=128, encoder_layers_per_block=(4, 4, 4, 4),
                 encoder_block_out_channels=(128, 256, 256, 512), decoder_layers_per_block=(4, 4, 4, 4),
                 decoder_block_out_channels=(128, 256, 256, 512), norm_num_groups=32, vq_embed_dim=128,
                 num_frequencies=10, min_freq=0.0, max_freq=8.0, temporal_compression_ratio=5,
                 use_action_type_pe=True, use_time_pe=True):
        super().__init__()
        self.num_frequencies, self.min_freq, self.max_freq = num_frequencies, min_freq, max_freq
        self.temporal_compression_ratio = temporal_compression_ratio
        encoder_in_channels = num_frequencies * 2 + 1
        freqs = 2 ** torch.linspace(self.min_freq, self.max_freq, self.num_frequencies)
        time_emb_ = torch.arange(self.temporal_compression_ratio).float() / self.temporal_compression_ratio * 2 * torch.pi
        time_emb = time_emb_[..., None] * freqs
        time_emb = torch.sin(torch.cat([time_emb, time_emb + torch.pi / 2.0], dim=-1))
        time_emb = torch.cat([time_emb, time_emb_[..., None]], dim=-1)
        self.register_buffer("time_emb", time_emb[None, ..., None])
        self.xyz_emb = nn.Parameter(torch.randn(1, encoder_in_channels, 1, 3), requires_grad=True)
        self.euler_emb = nn.Parameter(torch.randn(1, encoder_in_channels, 1, 3), requires_grad=True)
        self.gripper_emb = nn.Parameter(torch.randn(1, encoder_in_channels, 1, 1), requires_grad=True)
        self.use_action_type_pe, self.use_time_pe = use_action_type_pe, use_time_pe
        dropout = (0.0,) * len(encoder_block_out_channels)
        self.encoder = ActionVQVaeEncoder(in_channels=encoder_in_channels, out_channels=encoder_out_channels,
                                          block_out_channels=encoder_block_out_channels,
                                          layers_per_block=encoder_layers_per_block, norm_num_groups=norm_num_groups,
                                          block_dropout=dropout)
        self.decoder = ActionVQVaeDecoder(in_channels=vq_embed_dim, out_channels=1,
                                          block_out_channels=decoder_block_out_channels,
                                          layers_per_block=decoder_layers_per_block, norm_num_groups=norm_num_groups,
                                          block_dropout=dropout, action_window_size=temporal_compression_ratio)
        self.vq_embed_dim = vq_embed_dim
        self.vqvae_groups, self.vqvae_n_embed = 4, 256
        self.vq_layer = ResidualVQ(dim=self.vq_embed_dim, num_quantizers=self.vqvae_groups,
                                   codebook_size=self.vqvae_n_embed)
        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, (nn.Linear, nn.Conv2d, nn.Conv3d)):
            _trunc_normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, (nn.LayerNorm, nn.GroupNorm)):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)

    def apply_action_type_emb(self, action):
        if action.ndim == 3:
            action = rearrange(action, "b t n -> b 1 t n")
        assert action.shape[-1] == 7
        return action + torch.cat([self.xyz_emb, self.euler_emb, self.gripper_emb], dim=-1)

    def apply_time_emb(self, action):
        if action.ndim == 3:
            action = rearrange(action, "b t n -> b 1 t n")
        b, c, t, n = action.shape
        action = rearrange(action, "b c t n -> b t c n")
        action = self.time_emb.to(dtype=action.dtype, device=action.device) + action
        return rearrange(action, "b t c n -> b c t n", b=b, t=t, n=n)

    def preprocess(self, action):
        if self.use_action_type_pe:
            action = self.apply_action_type_emb(action)
        if self.use_time_pe:
            action = self.apply_time_emb(action)
        return action

    def encode_latents(self, x):
        """(b, T, 7) -> (b, t', 128): the encoder's 128-channel map, one vector per latent time step
        (t' = 1 at T = 8, the released case; 4 at T = 32)."""
        h = self.encoder(self.preprocess(x))                     # (b, 128, t', 1)
        return rearrange(h, "b c t a -> b (t a) c")

    def decode_latents(self, z):
        """(b, t', 128) -> (b, T, 7)."""
        return self.decoder(rearrange(z, "b t c -> b c t 1"))

    def forward(self, sample):
        latents = self.encode_latents(sample)
        state_vq, vq_code, vq_loss_state = self.vq_layer(latents)
        dec = self.decode_latents(state_vq)
        recon_loss = F.mse_loss(sample, dec)
        vq_loss_state = torch.sum(vq_loss_state)
        loss = recon_loss + vq_loss_state * 5
        return vq_loss_state, recon_loss, loss


# =============================================================================
# corpus sampling (pre-training only)
# =============================================================================

# prismatic/vla/datasets/rlds/oxe/mixtures.py "action_tokenizer_1real_1sim" (VQ-VLA @7fb78e6), with the
# corpus file of each entry
MIXTURE = [
    ("ipec_fractal20220817_data", 0.54087122203), ("ipec_kuka", 0.05), ("ipec_bridge_orig", 1.0),
    ("ipec_jaco_play", 1.0), ("ipec_berkeley_cable_routing", 1.0), ("ipec_roboturk", 2.0), ("ipec_viola", 2.0),
    ("ipec_berkeley_autolab_ur5", 2.0), ("ipec_toto", 1.0), ("ipec_stanford_hydra_dataset", 2.0),
    ("ipec_austin_buds_dataset", 1.0), ("ipec_nyu_franka_play_dataset", 3.0), ("ipec_furniture_bench_dataset", 0.1),
    ("ipec_ucsd_kitchen_dataset", 2.0), ("ipec_austin_sailor_dataset", 1.0), ("ipec_austin_sirius_dataset", 1.0),
    ("ipec_dlr_edan_shared_control", 1.0), ("ipec_iamlab_cmu_pickup_insert", 1.0), ("ipec_utaustin_mutex", 1.0),
    ("ipec_berkeley_fanuc_manipulation", 2.0), ("ipec_cmu_stretch", 1.0), ("ipec_bc_z", 0.05),
    ("ipec_fmb_dataset", 1.0), ("droid", 0.5), ("rh20t", 1.0),
    ("ipec_libero_spatial_no_noops_1.0.0", 1.0), ("ipec_libero_object_no_noops_1.0.0", 1.0),
    ("ipec_libero_goal_no_noops_1.0.0", 1.0), ("ipec_libero_10_no_noops_1.0.0", 1.0), ("libero_90", 1.0),
    ("maniskill", 1.0), ("rlbench", 1.0),
]


def _bounds_q99(x, q01, q99):
    y = x.copy()
    y[..., :6] = np.clip(2 * (x[..., :6] - q01[:6]) / np.maximum(q99[:6] - q01[:6], 1e-8) - 1, -1, 1)
    return y


class _EpisodeWindows:
    def __init__(self, npz, H):
        d = np.load(npz, allow_pickle=False)
        self.acts = _bounds_q99(d["actions"].astype(np.float32), d["q01"], d["q99"])
        self.starts = d["ep_starts"].astype(np.int64)
        self.H = H
        lens = np.diff(self.starts)
        self.frame_ep = np.repeat(np.arange(len(lens)), lens)
        self.n = len(self.acts)

    def sample(self, rng, b):
        f = rng.integers(0, self.n, b)
        end = self.starts[self.frame_ep[f] + 1]
        idx = f[:, None] + np.arange(self.H)[None]
        over = idx >= end[:, None]
        w = self.acts[np.minimum(idx, (end - 1)[:, None])]
        w[..., :6] = np.where(over[..., None], 0.0, w[..., :6])
        return w


class _ChunkPool:
    def __init__(self, chunks):
        self.c = np.ascontiguousarray(chunks, dtype=np.float32)
        self.n = len(self.c)

    def sample(self, rng, b):
        return self.c[rng.integers(0, self.n, b)]


# =============================================================================
# the task's tokenizer
# =============================================================================

class CustomActionTokenizer(ActionChunkTokenizer):
    """VQ-VLA codes: 4 residual levels x (H / 8) latent steps, level g's code c -> c + 256 g."""

    PRETRAINED_NAME = "vq_vla_h{H}.pt"     # baked weights: PRETRAINED_DIR/<name>, sha256 in MANIFEST.json
    LEVELS, CODES = 4, 256
    WIN = 8                                # the tokenizer's window: one latent (4 codes) per 8 steps
    STEPS, BATCH, LR, MIN_LR, WD, BETAS, CLIP, SEED = 400_000, 1024, 5e-5, 1e-5, 2e-4, (0.9, 0.95), 1.0, 42

    def __init__(self, spec: TokenizerSpec) -> None:
        super().__init__(spec)
        assert spec.horizon % 8 == 0
        self.t_lat = spec.horizon // 8
        self.L = self.LEVELS * self.t_lat
        assert self.L <= spec.token_budget and self.LEVELS * self.CODES <= spec.vocab_size
        self.model = None
        self.memo = None
        self.wmemo = None
        self.fit_log = {}

    def _build(self):
        return ActionVQVAEPE(temporal_compression_ratio=self.WIN)

    # ------------------------------------------------------------ pre-training (off the verifier)
    def pretrain(self, libero_chunks, corpus_dir, out_path, log=print, **_):
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        torch.manual_seed(self.SEED)
        rng = np.random.default_rng(self.SEED)
        H = self.spec.horizon
        if H != self.WIN:
            raise RuntimeError(f"H = {H} uses the H = {self.WIN} tokenizer window by window; pre-train H = {self.WIN}")
        pools, weights, names = [], [], []
        for name, w in MIXTURE:
            src = _ChunkPool(libero_chunks) if name == "libero_90" else _EpisodeWindows(
                os.path.join(corpus_dir, name + ".npz"), H)
            pools.append(src)
            weights.append(w * src.n)          # balance_weights=True: weight x frames
            names.append(name)
        p = np.asarray(weights, dtype=np.float64)
        p /= p.sum()
        model = self._build().to(dev).train()
        decay = [q for q in model.parameters() if q.dim() >= 2]
        other = [q for q in model.parameters() if q.dim() < 2]
        opt = torch.optim.AdamW([{"params": decay, "weight_decay": self.WD}, {"params": other, "weight_decay": 0.0}],
                                lr=self.LR, betas=self.BETAS)
        t0, hist = time.time(), []
        for step in range(self.STEPS):
            lr = self.MIN_LR + 0.5 * (self.LR - self.MIN_LR) * (1 + math.cos(math.pi * step / self.STEPS))
            for g in opt.param_groups:
                g["lr"] = lr
            counts = rng.multinomial(self.BATCH, p)
            a = np.concatenate([pools[i].sample(rng, int(k)) for i, k in enumerate(counts) if k])
            x = torch.from_numpy(a).to(dev)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(dev == "cuda")):
                commit, rec, loss = model(x)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), self.CLIP)
            opt.step()
            if step % 1000 == 0 or step == self.STEPS - 1:
                hist.append((step, float(loss), float(rec), float(commit)))
                log(f"[vq_vla pretrain H={H}] step {step} loss {float(loss):.5f} rec {float(rec):.5f} "
                    f"commit {float(commit):.5f} lr {lr:.2e} ({time.time() - t0:.0f}s)")
        torch.save({"state": {k: v.detach().cpu() for k, v in model.state_dict().items()}, "horizon": H,
                    "steps": self.STEPS, "history": hist, "mixture": dict(zip(names, p.tolist())),
                    "train_sec": time.time() - t0}, out_path)
        return out_path

    # ------------------------------------------------------------ fit = load the baked weights
    def _weights(self):
        name = self.PRETRAINED_NAME.format(H=self.WIN)
        path = os.path.join(PRETRAINED_DIR, name)
        man = json.load(open(os.path.join(PRETRAINED_DIR, "MANIFEST.json")))
        h = hashlib.sha256(open(path, "rb").read()).hexdigest()
        if h != man[name]["sha256"]:
            raise RuntimeError(f"{path}: sha256 {h} != MANIFEST {man[name]['sha256']}")
        return torch.load(path, map_location="cpu")

    def fit(self, chunks: np.ndarray) -> None:
        ck = self._weights()
        model = self._build()
        model.load_state_dict(ck["state"])
        self.model = model.eval()
        self.fit_log = {k: ck[k] for k in ("steps", "train_sec", "mixture") if k in ck}
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        x = np.ascontiguousarray(chunks, dtype=np.float32)
        codes = np.concatenate([self._codes64(x[s:s + 8192], dev) for s in range(0, len(x), 8192)])
        self.memo = {hashlib.blake2b(c.tobytes(), digest_size=16).digest(): k.astype(np.int16)
                     for c, k in zip(x, codes)}
        if self.t_lat > 1:   # windows are encoded independently (window-major codes): memoise each one too
            wins = x.reshape(len(x) * self.t_lat, self.WIN, x.shape[-1])
            self.wmemo = {}
            for w, k in zip(wins, codes.reshape(len(wins), self.LEVELS)):
                self.wmemo.setdefault(hashlib.blake2b(w.tobytes(), digest_size=16).digest(), k.astype(np.int16))
        self.model = model.to("cpu").float().eval()

    @torch.no_grad()
    def _codes64(self, x, dev="cpu", t_lat=None):
        """float64 encode + nearest code per residual level -> (b, L) codes c + 256 g, window major.
        On the CPU (a training chunk that misses the memo) the module stays in float64 between calls
        and decode() casts it back: float32 -> float64 -> float32 is exact, so the weights every
        encode / decode sees are the same as converting per call, without converting the whole
        module twice per chunk."""
        on_cpu = dev == "cpu" and next(self.model.parameters()).device.type == "cpu"
        if on_cpu and next(self.model.parameters()).dtype == torch.float64:
            m = self.model
        else:
            m = self.model.double().to(dev)
        w = np.ascontiguousarray(x).reshape(x.shape[0] * (t_lat or self.t_lat), self.WIN, x.shape[-1])
        z = m.encode_latents(torch.from_numpy(w).double().to(dev))          # (b * windows, 1, 128)
        r = z
        idx = []
        for vq in m.vq_layer.layers:
            e = vq._codebook.embed[0].double()
            d = (r.pow(2).sum(-1, keepdim=True) - 2 * r @ e.t() + e.pow(2).sum(-1))
            i = d.argmin(-1)                                                  # (b, t')
            idx.append(i)
            r = r - e[i]
        out = torch.stack(idx, dim=-1)                                        # (b * windows, 1, levels)
        out = out + torch.arange(self.LEVELS, device=out.device) * self.CODES
        if not on_cpu:
            self.model.float()
        return out.reshape(x.shape[0], -1).cpu().numpy()

    def __getstate__(self):
        return dict(self.__dict__)

    def encode(self, chunk: np.ndarray) -> np.ndarray:
        c = np.ascontiguousarray(chunk, dtype=np.float32).reshape(self.spec.horizon, self.spec.action_dim)
        hit = None if self.memo is None else self.memo.get(hashlib.blake2b(c.tobytes(), digest_size=16).digest())
        if hit is not None:
            return hit.astype(np.int64)
        wmemo = getattr(self, "wmemo", None)
        if wmemo:
            ws = np.ascontiguousarray(c.reshape(self.t_lat, self.WIN, c.shape[-1]))
            got = [wmemo.get(hashlib.blake2b(w.tobytes(), digest_size=16).digest()) for w in ws]
            miss = [k for k, g in enumerate(got) if g is None]
            if miss:
                for k, row in zip(miss, self._codes64(ws[miss], t_lat=1)):
                    got[k] = row
            return np.concatenate(got).astype(np.int64)
        return self._codes64(c[None])[0].astype(np.int64)

    def decode(self, codes: np.ndarray) -> np.ndarray:
        c = np.asarray(codes, dtype=np.int64).reshape(-1)
        H, A = self.spec.horizon, self.spec.action_dim
        lvl = np.tile(np.arange(self.LEVELS), self.t_lat)
        if c.shape[0] != self.L or np.any(c // self.CODES != lvl) or c.min() < 0:
            # an ill-formed string (never emitted under allowed_codes): the zero action, gripper unchanged at 0
            return np.zeros((H, A))
        idx = torch.from_numpy((c % self.CODES).reshape(self.t_lat, 1, self.LEVELS))
        if next(self.model.parameters()).dtype != torch.float32:
            self.model.float()                                                # left in float64 by an encode
        with torch.inference_mode():
            z = self.model.vq_layer.get_output_from_indices(idx).float()      # (windows, 1, 128)
            rec = self.model.decode_latents(z).numpy()                        # (windows, 8, A)
        return rec.reshape(H, A).astype(np.float64)

    def allowed_codes(self, position: int, prefix: np.ndarray) -> np.ndarray:
        mask = np.zeros(self.spec.vocab_size + 1, dtype=bool)
        if position < self.L:
            g = position % self.LEVELS
            mask[g * self.CODES:(g + 1) * self.CODES] = True
        else:
            mask[-1] = True
        return mask
'''

OPS = [{"op": "replace", "file": _FILE, "start_line": 22, "end_line": 71, "content": _CONTENT}]
