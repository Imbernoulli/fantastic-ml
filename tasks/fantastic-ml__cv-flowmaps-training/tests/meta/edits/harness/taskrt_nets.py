"""Two-time flow-map networks for the benchmark (fixed harness code).

A flow map X_{s,t}(x) carries a sample at time s to time t (t = 0 is the
Gaussian base, t = 1 is data). Every network here is written as

    X_{s,t}(x) = x + (t - s) * phi_{s,t}(x),
    phi_{s,t}(x) = c_skip(s) * x + c_out(s) * F(c_in(s) * x, s, t - s),

where F is a backbone (the EDM2 magnitude-preserving U-Net of the flow-maps
codebase, or a DiT) and the preconditioning (c_skip, c_out, c_in) is one of a
small menu selected by ``PARAMETERIZATION`` in the editable objective file:

Backbones: the EDM2 magnitude-preserving U-Net of the flow-maps codebase,
the DDPM++ SongUNet of EDM in its two-time form (SoFlow / MeanFlow CIFAR-10
network), and a two-time DiT.

* ``"euler"`` -- c_skip = 0, c_out = sigma_d, c_in = 1/sigma_d: the flow-maps
  codebase's parameterization, which is also MeanFlow's u = -phi and SoFlow's
  Euler solution operator f(x,t,s) = x + (s-t) NN.
* ``"efm"`` -- IMM's "Euler-FM" (f_type euler_fm): c_skip = 0, c_out = sigma_d,
  c_in = 1 / (sigma_d sqrt(a^2 + b^2)) with a = s, b = 1 - s.
* ``"sedm"`` -- IMM's "simple EDM" preconditioning (Zhou et al. 2025,
  lumalabs/imm training/preconds.py ``simple_edm_sample_function`` with the
  ``fm`` schedule alpha = 1 - tau, sigma = tau in IMM's time tau = 1 - s).
  With a = alpha_tau = s, b = sigma_tau = 1 - s and d = t - s, IMM's
  c_skip(tau, tau') x + c_out(tau, tau') F is EXACTLY
  x + d * [ (a - b)/(a^2 + b^2) x - sigma_d / sqrt(a^2 + b^2) F(x / (sigma_d sqrt(a^2+b^2))) ]
  (both IMM coefficients are linear in d under the fm schedule), so it fits the
  form above with no approximation.

The learned log-variance head ``calc_weight`` (Boffi et al.) is shared by both.
"""

import math
from dataclasses import field
from typing import Optional

import flax.linen as nn
import jax
import jax.numpy as jnp
import numpy as np
from ml_collections import config_dict

from . import edm2_net

PARAM_TYPES = ("euler", "sedm", "efm")


# ---------------------------------------------------------------------------
# DiT backbone: a Flax port of the two-time DiT of SoFlow (zlab-princeton/
# SoFlow@cc47661a, dit.py), itself facebookresearch/DiT models.py with a
# second timestep embedder for the interval length. Unconditional: the class
# embedder is dropped (c = t_emb + s_emb).
# ---------------------------------------------------------------------------


def _timestep_embedding(t, dim, max_period=10000.0):
    half = dim // 2
    freqs = jnp.exp(-math.log(max_period) * jnp.arange(half, dtype=jnp.float32) / half)
    args = t[:, None].astype(jnp.float32) * freqs[None]
    emb = jnp.concatenate([jnp.cos(args), jnp.sin(args)], axis=-1)
    if dim % 2:
        emb = jnp.concatenate([emb, jnp.zeros_like(emb[:, :1])], axis=-1)
    return emb


_xavier = nn.initializers.xavier_uniform()


class TimestepEmbedder(nn.Module):
    hidden_size: int
    frequency_embedding_size: int = 256

    @nn.compact
    def __call__(self, t):
        x = _timestep_embedding(t, self.frequency_embedding_size)
        x = nn.Dense(self.hidden_size, kernel_init=nn.initializers.normal(0.02), name="mlp_0")(x)
        x = nn.silu(x)
        x = nn.Dense(self.hidden_size, kernel_init=nn.initializers.normal(0.02), name="mlp_2")(x)
        return x


class Attention(nn.Module):
    dim: int
    num_heads: int

    @nn.compact
    def __call__(self, x):
        B, N, C = x.shape
        hd = C // self.num_heads
        qkv = nn.Dense(3 * C, kernel_init=_xavier, name="qkv")(x)
        qkv = qkv.reshape(B, N, 3, self.num_heads, hd).transpose(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        attn = (q * (hd ** -0.5)) @ jnp.swapaxes(k, -2, -1)
        attn = jax.nn.softmax(attn, axis=-1)
        x = (attn @ v).transpose(0, 2, 1, 3).reshape(B, N, C)
        return nn.Dense(C, kernel_init=_xavier, name="proj")(x)


class Mlp(nn.Module):
    hidden: int
    out: int

    @nn.compact
    def __call__(self, x):
        x = nn.Dense(self.hidden, kernel_init=_xavier, name="fc1")(x)
        x = nn.gelu(x, approximate=True)
        return nn.Dense(self.out, kernel_init=_xavier, name="fc2")(x)


def _modulate(x, shift, scale):
    return x * (1 + scale[:, None]) + shift[:, None]


def _layernorm(x, eps=1e-6):
    mu = jnp.mean(x, axis=-1, keepdims=True)
    var = jnp.mean((x - mu) ** 2, axis=-1, keepdims=True)
    return (x - mu) / jnp.sqrt(var + eps)


class DiTBlock(nn.Module):
    hidden_size: int
    num_heads: int
    mlp_ratio: float = 4.0

    @nn.compact
    def __call__(self, x, c):
        mod = nn.Dense(6 * self.hidden_size, kernel_init=nn.initializers.zeros,
                       name="adaLN_modulation_1")(nn.silu(c))
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = jnp.split(mod, 6, axis=1)
        x = x + gate_msa[:, None] * Attention(self.hidden_size, self.num_heads, name="attn")(
            _modulate(_layernorm(x), shift_msa, scale_msa))
        x = x + gate_mlp[:, None] * Mlp(int(self.hidden_size * self.mlp_ratio), self.hidden_size,
                                        name="mlp")(_modulate(_layernorm(x), shift_mlp, scale_mlp))
        return x


def _get_2d_sincos_pos_embed(embed_dim, grid_size):
    def _1d(dim, pos):
        omega = np.arange(dim // 2, dtype=np.float64)
        omega /= dim / 2.0
        omega = 1.0 / 10000 ** omega
        out = np.einsum("m,d->md", pos.reshape(-1), omega)
        return np.concatenate([np.sin(out), np.cos(out)], axis=1)

    gh = np.arange(grid_size, dtype=np.float32)
    gw = np.arange(grid_size, dtype=np.float32)
    grid = np.stack(np.meshgrid(gw, gh), axis=0).reshape([2, 1, grid_size, grid_size])
    return np.concatenate([_1d(embed_dim // 2, grid[0]), _1d(embed_dim // 2, grid[1])], axis=1)


class DiTTwoTime(nn.Module):
    """forward(x, t, s) == SoFlow DiT.forward(x, t, s, y=None) without the class embedding.

    x: (N, C, H, W); t: (N,) start time in SoFlow/IMM units (1 = noise);
    s: (N,) end time. The interval t - s is embedded by the second embedder.
    """

    input_size: int = 32
    patch_size: int = 2
    in_channels: int = 3
    hidden_size: int = 768
    depth: int = 12
    num_heads: int = 12
    mlp_ratio: float = 4.0
    aux_depth: int = 0  # >0: auxiliary head = own copy of the last aux_depth blocks + final layer
    augment_dim: int = 0  # >0: bias-free linear embedding of EDM augmentation labels added to c

    @nn.compact
    def __call__(self, x, t, s, return_aux=False, aug=None):
        p = self.patch_size
        N, C, H, W = x.shape
        s = t - s
        # PatchEmbed: Conv2d(C, D, k=p, stride=p) == linear on flattened patches.
        h = jax.lax.conv_general_dilated(
            x,
            self.param("x_embedder_proj_kernel",
                       lambda k, sh: _xavier(k, (sh[0], sh[1] * sh[2] * sh[3])).reshape(sh),
                       (self.hidden_size, C, p, p)),
            window_strides=(p, p), padding="VALID",
            dimension_numbers=("NCHW", "OIHW", "NCHW"))
        h = h + self.param("x_embedder_proj_bias", nn.initializers.zeros, (self.hidden_size,))[None, :, None, None]
        h = h.reshape(N, self.hidden_size, -1).transpose(0, 2, 1)  # (N, T, D)
        gs = self.input_size // p
        pos = jnp.asarray(_get_2d_sincos_pos_embed(self.hidden_size, gs), dtype=jnp.float32)
        h = h + pos[None]
        c = TimestepEmbedder(self.hidden_size, name="t_embedder")(t.reshape(-1)) + \
            TimestepEmbedder(self.hidden_size, name="s_embedder")(s.reshape(-1))
        if self.augment_dim > 0:
            if aug is None:
                aug = jnp.zeros((N, self.augment_dim), jnp.float32)
            c = c + nn.Dense(self.hidden_size, use_bias=False, kernel_init=nn.initializers.normal(0.02),
                             name="augment_embedder")(aug.reshape(N, self.augment_dim))
        shared = self.depth - self.aux_depth
        h_branch = None
        for i in range(self.depth):
            if i == shared and self.aux_depth > 0:
                h_branch = h
            h = DiTBlock(self.hidden_size, self.num_heads, self.mlp_ratio, name=f"blocks_{i}")(h, c)

        def head(hh, prefix):
            mod = nn.Dense(2 * self.hidden_size, kernel_init=nn.initializers.zeros,
                           name=f"{prefix}final_layer_adaLN_modulation_1")(nn.silu(c))
            shift, scale = jnp.split(mod, 2, axis=1)
            hh = _modulate(_layernorm(hh), shift, scale)
            hh = nn.Dense(p * p * self.in_channels, kernel_init=nn.initializers.zeros,
                          name=f"{prefix}final_layer_linear")(hh)
            # unpatchify: (N, T, p*p*C) -> (N, C, H, W)
            hh = hh.reshape(N, gs, gs, p, p, self.in_channels)
            hh = jnp.einsum("nhwpqc->nchpwq", hh)
            return hh.reshape(N, self.in_channels, gs * p, gs * p)

        out = head(h, "")
        if not return_aux:
            return out
        if self.aux_depth <= 0:
            raise ValueError("auxiliary head requested but not declared")
        ha = h_branch
        for i in range(self.aux_depth):
            ha = DiTBlock(self.hidden_size, self.num_heads, self.mlp_ratio, name=f"aux_blocks_{i}")(ha, c)
        return out, head(ha, "aux_")


DIT_PRESETS = {
    "S/2": dict(patch_size=2, hidden_size=384, depth=12, num_heads=6),
    "B/2": dict(patch_size=2, hidden_size=768, depth=12, num_heads=12),
    "B/4": dict(patch_size=4, hidden_size=768, depth=12, num_heads=12),
}


# ---------------------------------------------------------------------------
# EDM2 U-Net with an auxiliary head: the codebase's EDM2FlowMapUNet plus an own
# copy of its decoder (shared encoder and skips). Used only when an objective
# declares AUX_HEAD; otherwise the unmodified edm2_net.EDM2FlowMapUNet is built.
# ---------------------------------------------------------------------------


class EDM2FlowMapUNetAux(edm2_net.EDM2FlowMapUNet):
    def setup(self):
        super().setup()
        cblock, cemb = self.cblock, self.cemb
        Block, MPConv = edm2_net.Block, edm2_net.MPConv
        dec = {}
        skips = [block.out_channels for block in self.enc.values()]
        cout = cblock[-1]
        for level, channels in reversed(list(enumerate(cblock))):
            res = self.img_resolution >> level
            if level == len(cblock) - 1:
                dec[f"{res}x{res}_in0"] = Block(cout, cout, cemb, flavor="dec", attention=True, **self.block_kwargs)
                dec[f"{res}x{res}_in1"] = Block(cout, cout, cemb, flavor="dec", **self.block_kwargs)
            else:
                dec[f"{res}x{res}_up"] = Block(cout, cout, cemb, flavor="dec", resample_mode="up", **self.block_kwargs)
            for idx in range(self.num_blocks + 1):
                cin = cout + skips.pop()
                cout = channels
                dec[f"{res}x{res}_block{idx}"] = Block(
                    cin, cout, cemb, flavor="dec", attention=(res in self.attn_resolutions), **self.block_kwargs)
        self.aux_dec = dec
        self.aux_out_conv = MPConv(cout, self.img_channels, kernel=(3, 3))
        self.aux_out_gain = self.param("aux_out_gain", nn.initializers.zeros, ())

    def __call__(self, x, ss, ts, class_labels, train=False, return_aux=False):
        mp_sum, mp_silu, mp_cat = edm2_net.mp_sum, edm2_net.mp_silu, edm2_net.mp_cat
        emb_s = self.emb_s_linear(self.emb_s_fourier(ss))
        emb_t = self.emb_t_linear(self.emb_t_fourier(ts))
        emb = mp_sum(emb_s, emb_t, t=0.5)
        if self.emb_label is not None:
            class_emb = self.emb_label(class_labels * jnp.sqrt(class_labels.shape[1]))
            emb = mp_sum(emb, class_emb, t=self.label_balance)
        emb = mp_silu(emb)
        x = jnp.concatenate([x, jnp.ones_like(x[:, :1])], axis=1)
        skips = []
        for name, block in self.enc.items():
            x = block(x) if "conv" in name else block(x, emb, train=train)
            skips.append(x)

        def run(decoder, out_conv, gain, x, skips):
            for name, block in decoder.items():
                if "block" in name:
                    x = mp_cat(x, skips.pop(), t=self.concat_balance)
                x = block(x, emb, train=train)
            return out_conv(x, gain=gain)

        skips_aux = list(skips)
        out = run(self.dec, self.out_conv, self.out_gain, x, skips)
        if not return_aux:
            return out
        return out, run(self.aux_dec, self.aux_out_conv, self.aux_out_gain, x, skips_aux)


# ---------------------------------------------------------------------------
# Preconditioned two-time flow map (parameterization menu).
# ---------------------------------------------------------------------------


class TwoTimePrecond(nn.Module):
    img_resolution: int
    img_channels: int
    label_dim: int
    backbone: str = "edm2"  # "edm2" | "dit"
    param_type: str = "euler"  # see PARAM_TYPES
    sigma_data: float = 0.5
    logvar_channels: int = 128
    use_bfloat16: bool = False
    use_weight: bool = True
    unet_kwargs: dict = field(default_factory=dict)
    dit_kwargs: dict = field(default_factory=dict)
    songunet_kwargs: dict = field(default_factory=dict)
    aux_dit_depth: int = 0  # 0: no auxiliary head (the default network, bit-identical)
    augment_dim: int = 0  # 0: no augmentation conditioning (the default network, bit-identical)

    def setup(self):
        if self.param_type not in PARAM_TYPES:
            raise ValueError(f"unknown parameterization {self.param_type!r}")
        aux = self.aux_dit_depth > 0
        if self.backbone == "edm2":
            # EDM2: augmentation labels enter through the network's own label embedding
            self.unet = (EDM2FlowMapUNetAux if aux else edm2_net.EDM2FlowMapUNet)(
                img_resolution=self.img_resolution,
                img_channels=self.img_channels,
                label_dim=self.augment_dim if self.augment_dim > 0 else self.label_dim,
                **self.unet_kwargs,
            )
        elif self.backbone == "dit":
            dkw = dict(self.dit_kwargs)
            if aux:
                dkw["aux_depth"] = int(self.aux_dit_depth)
            if self.augment_dim > 0:
                dkw["augment_dim"] = int(self.augment_dim)
            self.dit = DiTTwoTime(
                input_size=self.img_resolution,
                in_channels=self.img_channels,
                **dkw,
            )
        elif self.backbone == "songunet":
            kw = dict(self.songunet_kwargs)
            for key in ("channel_mult", "attn_resolutions", "resample_filter"):
                if key in kw:
                    kw[key] = tuple(kw[key])
            if aux:
                kw["aux_decoder"] = True
            if self.augment_dim > 0:
                kw["augment_dim"] = int(self.augment_dim)
            self.songunet = SongUNetTwoTime(
                img_resolution=self.img_resolution,
                in_channels=self.img_channels,
                out_channels=self.img_channels,
                **kw,
            )
        else:
            raise ValueError(f"unknown backbone {self.backbone!r}")
        self.logvar_fourier_s = edm2_net.MPPositionalEmbedding(self.logvar_channels)
        self.logvar_fourier_t = edm2_net.MPPositionalEmbedding(self.logvar_channels)
        self.logvar_linear = edm2_net.MPConv(self.logvar_channels, 1)

    def calc_weight(self, ss, ts):
        if not self.use_weight:
            return jnp.ones_like(ss, dtype=jnp.float32)
        embed_s = self.logvar_fourier_s(ss).reshape(-1, self.logvar_channels)
        embed_t = self.logvar_fourier_t(ts).reshape(-1, self.logvar_channels)
        embed = edm2_net.mp_sum(embed_s, embed_t, t=0.5)
        return self.logvar_linear(embed).reshape(-1, 1, 1, 1)

    def _coeffs(self, ss):
        sd = self.sigma_data
        if self.param_type == "euler":
            return jnp.zeros_like(ss), jnp.full_like(ss, sd), jnp.full_like(ss, 1.0 / sd)
        a = ss
        b = 1.0 - ss
        n2 = a * a + b * b
        rn = jnp.sqrt(n2)
        if self.param_type == "efm":
            # IMM "Euler-FM": f = x_t - (t - s) sigma_d F(c_in x_t), c_in = 1 / (sigma_d sqrt(a^2 + b^2))
            return jnp.zeros_like(ss), jnp.full_like(ss, sd), 1.0 / (sd * rn)
        return (a - b) / n2, -sd / rn, 1.0 / (sd * rn)

    def _backbone(self, x, ss, dts, class_labels, train, return_aux=False):
        dtype = jnp.bfloat16 if self.use_bfloat16 else jnp.float32
        x = x.astype(dtype)
        akw = {"return_aux": True} if return_aux else {}
        if self.augment_dim > 0:
            # class_labels carries the augmentation labels (zeros when absent, e.g. at sampling)
            aug = class_labels
            if aug is None:
                aug = jnp.zeros((x.shape[0], self.augment_dim), jnp.float32)
            aug = aug.astype(jnp.float32).reshape(x.shape[0], self.augment_dim)
        if self.backbone == "edm2":
            out = self.unet(x, ss, dts, aug if self.augment_dim > 0 else class_labels, train=train, **akw)
        elif self.backbone == "songunet":
            s_flat = ss.reshape(-1)
            d_flat = dts.reshape(-1)
            if self.augment_dim > 0:
                akw["aug"] = aug
            out = self.songunet(x, 1.0 - s_flat, 1.0 - s_flat - d_flat, train=train, **akw)
        else:
            s_flat = ss.reshape(-1)
            d_flat = dts.reshape(-1)
            if self.augment_dim > 0:
                akw["aug"] = aug
            out = self.dit(x, 1.0 - s_flat, 1.0 - s_flat - d_flat, **akw)
        if return_aux:
            return out[0].astype(jnp.float32), out[1].astype(jnp.float32)
        return out.astype(jnp.float32)

    def calc_phi(self, ss, ts, xs, class_labels=None, train=False,
                 calc_weight=False, init_weights=False):
        ss = ss.astype(jnp.float32).reshape(-1, 1, 1, 1)
        ts = ts.astype(jnp.float32).reshape(-1, 1, 1, 1)
        xs = xs.astype(jnp.float32)
        dts = ts - ss
        if self.augment_dim > 0:
            pass  # augmentation labels, handled in _backbone
        elif self.label_dim == 0 or class_labels is None:
            class_labels = None
        else:
            class_labels = class_labels.astype(jnp.float32).reshape(-1, self.label_dim)
        c_skip, c_out, c_in = self._coeffs(ss)
        if init_weights and self.aux_dit_depth > 0:
            # create the declared auxiliary head's parameters at initialisation
            F, _ = self._backbone(c_in * xs, ss, dts, class_labels, train, return_aux=True)
        else:
            F = self._backbone(c_in * xs, ss, dts, class_labels, train)
        phi = c_skip * xs + c_out * F
        if init_weights:
            _ = self.calc_weight(ss, ts)
        if calc_weight:
            return phi, self.calc_weight(ss, ts)[0]
        return phi

    def calc_b(self, ts, xs, class_labels=None, train=False, calc_weight=False):
        return self.calc_phi(ts, ts, xs, class_labels=class_labels, train=train,
                             calc_weight=calc_weight)

    def calc_phi_aux(self, ss, ts, xs, class_labels=None, train=False):
        """(phi, aux): the main output and the declared auxiliary head, both with
        the same preconditioning; aux is never used by the evaluator."""
        if self.aux_dit_depth <= 0:
            raise ValueError("calc_phi_aux needs AUX_HEAD in the objective")
        ss = ss.astype(jnp.float32).reshape(-1, 1, 1, 1)
        ts = ts.astype(jnp.float32).reshape(-1, 1, 1, 1)
        xs = xs.astype(jnp.float32)
        dts = ts - ss
        if self.augment_dim > 0:
            pass  # augmentation labels, handled in _backbone
        elif self.label_dim == 0 or class_labels is None:
            class_labels = None
        else:
            class_labels = class_labels.astype(jnp.float32).reshape(-1, self.label_dim)
        c_skip, c_out, c_in = self._coeffs(ss)
        F, Fa = self._backbone(c_in * xs, ss, dts, class_labels, train, return_aux=True)
        return c_skip * xs + c_out * F, c_skip * xs + c_out * Fa

    def __call__(self, ss, ts, xs, class_labels=None, train=False, calc_weight=False,
                 return_X_and_phi=False, init_weights=False):
        phi = self.calc_phi(ss, ts, xs, class_labels, train=train,
                            calc_weight=calc_weight, init_weights=init_weights)
        if calc_weight:
            phi, logvar = phi
        X = xs + (ts.astype(jnp.float32).reshape(-1, 1, 1, 1)
                  - ss.astype(jnp.float32).reshape(-1, 1, 1, 1)) * phi
        if calc_weight:
            return X, logvar
        if return_X_and_phi:
            return X, phi
        return X


class TwoTimeFlowMap(nn.Module):
    """Drop-in replacement of network_utils.EDM2FlowMap (unbatched interface)."""

    config: config_dict.ConfigDict

    def setup(self):
        cfg = self.config
        self.one_hot_dim = cfg.label_dim + 1 if cfg.use_cfg else cfg.label_dim
        self.net = TwoTimePrecond(
            img_resolution=cfg.img_resolution,
            img_channels=cfg.img_channels,
            label_dim=self.one_hot_dim,
            backbone=getattr(cfg, "backbone", "edm2"),
            param_type=getattr(cfg, "param_type", "euler"),
            sigma_data=cfg.rescale,
            logvar_channels=cfg.logvar_channels,
            use_bfloat16=cfg.use_bfloat16,
            use_weight=cfg.use_weight,
            unet_kwargs=dict(getattr(cfg, "unet_kwargs", {}) or {}),
            dit_kwargs=dict(getattr(cfg, "dit_kwargs", {}) or {}),
            songunet_kwargs=dict(getattr(cfg, "songunet_kwargs", {}) or {}),
            aux_dit_depth=int(getattr(cfg, "aux_dit_depth", 0) or 0),
            augment_dim=int(getattr(cfg, "augment_dim", 0) or 0),
        )

    def process_inputs(self, s, t, x, label=None):
        s = jnp.asarray(s, dtype=jnp.float32)
        t = jnp.asarray(t, dtype=jnp.float32)
        x = x.reshape((1, *x.shape))
        if int(getattr(self.config, "augment_dim", 0) or 0) > 0:
            # augmentation labels (a float vector per sample), not class indices; a
            # scalar (the initialiser's example label) means "no augmentation"
            if label is not None and jnp.ndim(label) == 0:
                label = None
            if label is not None:
                label = jnp.asarray(label, jnp.float32).reshape((1, -1))
        elif label is not None:
            label = jax.nn.one_hot(label, num_classes=self.one_hot_dim).reshape((1, -1))
        return s, t, x, label

    def calc_weight(self, s, t):
        s = jnp.asarray(s, dtype=jnp.float32)
        t = jnp.asarray(t, dtype=jnp.float32)
        return self.net.calc_weight(s, t)

    def calc_phi(self, s, t, x, label=None, train=True, calc_weight=False, init_weights=False):
        s, t, x, label = self.process_inputs(s, t, x, label)
        r = self.net.calc_phi(s, t, x, label, train, calc_weight, init_weights)
        if calc_weight:
            return r[0][0], r[1][0]
        return r[0]

    def calc_phi_aux(self, s, t, x, label=None, train=True):
        s, t, x, label = self.process_inputs(s, t, x, label)
        phi, aux = self.net.calc_phi_aux(s, t, x, label, train)
        return phi[0], aux[0]

    def calc_b(self, t, x, label=None, train=True, calc_weight=False):
        _, t, x, label = self.process_inputs(t, t, x, label)
        r = self.net.calc_b(t, x, label, train, calc_weight)
        if calc_weight:
            return r[0][0], r[1][0]
        return r[0]

    def __call__(self, s, t, x, label=None, train=True, calc_weight=False,
                 return_X_and_phi=False, init_weights=False):
        s, t, x, label = self.process_inputs(s, t, x, label)
        r = self.net(s, t, x, label, train, calc_weight, return_X_and_phi, init_weights)
        if calc_weight or return_X_and_phi:
            return r[0][0], r[1][0]
        return r[0]


# ---------------------------------------------------------------------------
# DDPM++ U-Net backbone ("SongUNet" of EDM, 55.7M at the CIFAR-10 config): a
# Flax port of the two-time SongUNet of SoFlow (zlab-princeton/SoFlow@cc47661a,
# unet.py), which is also MeanFlow's CIFAR-10 network (Gsunshine/py-meanflow,
# models/unet.py): positional embeddings (endpoint=True, sin/cos swapped) of the
# start time t and of the interval t - s, concatenated. Unconditional, no
# augmentation labels, standard encoder/decoder.
# ---------------------------------------------------------------------------


def _xavier_uniform_scaled(fan_in, fan_out, scale=1.0):
    def init(key, shape, dtype=jnp.float32):
        lim = math.sqrt(6.0 / (fan_in + fan_out))
        return scale * jax.random.uniform(key, shape, dtype, -lim, lim)
    return init


class SUConv(nn.Module):
    """EDM Conv2d (NCHW, OIHW weights) with optional FIR up/down resampling."""

    in_ch: int
    out_ch: int
    kernel: int
    up: bool = False
    down: bool = False
    resample_filter: tuple = (1, 1)
    init_weight: float = 1.0
    bias: bool = True

    @nn.compact
    def __call__(self, x):
        k = self.kernel
        if self.up or self.down:
            f = np.asarray(self.resample_filter, dtype=np.float32)
            f = np.outer(f, f)[None, None] / f.sum() ** 2
            f_pad = (f.shape[-1] - 1) // 2
            c = x.shape[1]
            if self.up:
                ff = jnp.asarray(np.tile(f * 4, (c, 1, 1, 1)), x.dtype)
                kk = ff.shape[-1]
                x = jax.lax.conv_general_dilated(
                    x, ff[:, :, ::-1, ::-1], window_strides=(1, 1),
                    padding=((kk - 1 - f_pad,) * 2, (kk - 1 - f_pad,) * 2),
                    lhs_dilation=(2, 2), dimension_numbers=("NCHW", "OIHW", "NCHW"),
                    feature_group_count=c)
            if self.down:
                ff = jnp.asarray(np.tile(f, (c, 1, 1, 1)), x.dtype)
                x = jax.lax.conv_general_dilated(
                    x, ff, window_strides=(2, 2), padding=((f_pad, f_pad), (f_pad, f_pad)),
                    dimension_numbers=("NCHW", "OIHW", "NCHW"), feature_group_count=c)
        if k:
            fan_in, fan_out = self.in_ch * k * k, self.out_ch * k * k
            w = self.param("weight", _xavier_uniform_scaled(fan_in, fan_out, self.init_weight),
                           (self.out_ch, self.in_ch, k, k))
            x = jax.lax.conv_general_dilated(
                x, w.astype(x.dtype), window_strides=(1, 1), padding=((k // 2, k // 2), (k // 2, k // 2)),
                dimension_numbers=("NCHW", "OIHW", "NCHW"))
            if self.bias:
                b = self.param("bias", nn.initializers.zeros, (self.out_ch,))
                x = x + b.astype(x.dtype)[None, :, None, None]
        return x


class SULinear(nn.Module):
    in_f: int
    out_f: int
    init_weight: float = 1.0

    @nn.compact
    def __call__(self, x):
        w = self.param("weight", _xavier_uniform_scaled(self.in_f, self.out_f, self.init_weight),
                       (self.out_f, self.in_f))
        b = self.param("bias", nn.initializers.zeros, (self.out_f,))
        return x @ w.T + b


class SUGroupNorm(nn.Module):
    channels: int
    eps: float = 1e-6

    @nn.compact
    def __call__(self, x):
        g = min(32, self.channels // 4)
        N, C, H, W = x.shape
        xr = x.reshape(N, g, C // g, H, W)
        mu = jnp.mean(xr, axis=(2, 3, 4), keepdims=True)
        var = jnp.mean((xr - mu) ** 2, axis=(2, 3, 4), keepdims=True)
        xr = (xr - mu) / jnp.sqrt(var + self.eps)
        x = xr.reshape(N, C, H, W)
        w = self.param("weight", nn.initializers.ones, (C,))
        b = self.param("bias", nn.initializers.zeros, (C,))
        return x * w[None, :, None, None] + b[None, :, None, None]


class SUBlock(nn.Module):
    in_ch: int
    out_ch: int
    emb_ch: int
    up: bool = False
    down: bool = False
    attention: bool = False
    dropout: float = 0.0
    resample_filter: tuple = (1, 1)

    @nn.compact
    def __call__(self, x, emb, train=False):
        skip_scale = math.sqrt(0.5)
        orig = x
        x = SUConv(self.in_ch, self.out_ch, 3, up=self.up, down=self.down,
                   resample_filter=self.resample_filter, name="conv0")(
            jax.nn.silu(SUGroupNorm(self.in_ch, name="norm0")(x)))
        params = SULinear(self.emb_ch, self.out_ch, name="affine")(emb)[:, :, None, None]
        x = jax.nn.silu(SUGroupNorm(self.out_ch, name="norm1")(x + params))
        x = nn.Dropout(rate=self.dropout)(x, deterministic=not train)
        x = SUConv(self.out_ch, self.out_ch, 3, init_weight=1e-5, name="conv1")(x)
        if self.out_ch != self.in_ch or self.up or self.down:
            kernel = 1  # resample_proj=True
            orig = SUConv(self.in_ch, self.out_ch, kernel, up=self.up, down=self.down,
                          resample_filter=self.resample_filter, name="skip")(orig)
        x = (x + orig) * skip_scale
        if self.attention:
            N, C, H, W = x.shape
            qkv = SUConv(self.out_ch, self.out_ch * 3, 1, init_weight=math.sqrt(0.2), name="qkv")(
                SUGroupNorm(self.out_ch, name="norm2")(x))
            qkv = qkv.reshape(N, C, 3, H * W)
            q, k, v = qkv[:, :, 0], qkv[:, :, 1], qkv[:, :, 2]
            w = jax.nn.softmax(jnp.einsum("ncq,nck->nqk", q.astype(jnp.float32),
                                          (k / math.sqrt(C)).astype(jnp.float32)), axis=2).astype(q.dtype)
            a = jnp.einsum("nqk,nck->ncq", w, v)
            x = SUConv(self.out_ch, self.out_ch, 1, init_weight=1e-5, name="proj")(a.reshape(N, C, H, W)) + x
            x = x * skip_scale
        return x


def _su_positional(x, num_channels, max_positions=10000):
    half = num_channels // 2
    freqs = jnp.arange(half, dtype=jnp.float32) / (half - 1)  # endpoint=True
    freqs = (1.0 / max_positions) ** freqs
    x = jnp.outer(x.astype(jnp.float32), freqs)
    emb = jnp.concatenate([jnp.cos(x), jnp.sin(x)], axis=1)
    # swap sin/cos as in the SoFlow / MeanFlow forward
    return emb.reshape(emb.shape[0], 2, -1)[:, ::-1].reshape(emb.shape)


class SongUNetTwoTime(nn.Module):
    """forward(x, t, s) == SoFlow SongUNet.forward(x, t, s) (unconditional, no augment)."""

    img_resolution: int = 32
    in_channels: int = 3
    out_channels: int = 3
    model_channels: int = 128
    channel_mult: tuple = (2, 2, 2)
    channel_mult_emb: int = 4
    num_blocks: int = 4
    attn_resolutions: tuple = (16,)
    dropout: float = 0.2
    channel_mult_noise: int = 2
    resample_filter: tuple = (1, 3, 3, 1)
    aux_decoder: bool = False  # auxiliary head = own copy of the decoder (shared encoder)
    augment_dim: int = 0  # >0: EDM's map_augment (bias-free Linear of the augmentation labels)

    @nn.compact
    def __call__(self, x, t, s, train=False, return_aux=False, aug=None):
        emb_ch = self.model_channels * self.channel_mult_emb
        noise_ch = self.model_channels * self.channel_mult_noise
        emb = jnp.concatenate([_su_positional(t.reshape(-1), noise_ch),
                               _su_positional((t - s).reshape(-1), noise_ch)], axis=1)
        if self.augment_dim > 0:
            if aug is None:
                aug = jnp.zeros((emb.shape[0], self.augment_dim), jnp.float32)
            wa = self.param("map_augment_weight", _xavier_uniform_scaled(self.augment_dim, noise_ch * 2),
                            (noise_ch * 2, self.augment_dim))
            emb = emb + aug.reshape(emb.shape[0], self.augment_dim) @ wa.T
        emb = jax.nn.silu(SULinear(noise_ch * 2, emb_ch, name="map_layer0")(emb))
        emb = jax.nn.silu(SULinear(emb_ch, emb_ch, name="map_layer1")(emb))
        kw = dict(emb_ch=emb_ch, dropout=self.dropout, resample_filter=tuple(self.resample_filter))

        skips = []
        cout = self.in_channels
        enc_out = []
        for level, mult in enumerate(self.channel_mult):
            res = self.img_resolution >> level
            if level == 0:
                cin, cout = cout, self.model_channels
                x = SUConv(cin, cout, 3, name=f"enc_{res}x{res}_conv")(x)
            else:
                x = SUBlock(cout, cout, down=True, name=f"enc_{res}x{res}_down", **kw)(x, emb, train)
            skips.append(x)
            enc_out.append(cout)
            for idx in range(self.num_blocks):
                cin, cout = cout, self.model_channels * mult
                x = SUBlock(cin, cout, attention=(res in self.attn_resolutions),
                            name=f"enc_{res}x{res}_block{idx}", **kw)(x, emb, train)
                skips.append(x)
                enc_out.append(cout)

        def decoder(x, skips, cout, prefix):
            aux = None
            for level, mult in reversed(list(enumerate(self.channel_mult))):
                res = self.img_resolution >> level
                if level == len(self.channel_mult) - 1:
                    x = SUBlock(cout, cout, attention=True, name=f"{prefix}dec_{res}x{res}_in0", **kw)(x, emb, train)
                    x = SUBlock(cout, cout, name=f"{prefix}dec_{res}x{res}_in1", **kw)(x, emb, train)
                else:
                    x = SUBlock(cout, cout, up=True, name=f"{prefix}dec_{res}x{res}_up", **kw)(x, emb, train)
                for idx in range(self.num_blocks + 1):
                    skip = skips.pop()
                    cin = cout + skip.shape[1]
                    cout = self.model_channels * mult
                    x = jnp.concatenate([x, skip], axis=1)
                    x = SUBlock(cin, cout, attention=(idx == self.num_blocks and res in self.attn_resolutions),
                                name=f"{prefix}dec_{res}x{res}_block{idx}", **kw)(x, emb, train)
                if level == 0:
                    tmp = SUGroupNorm(cout, name=f"{prefix}dec_{res}x{res}_aux_norm")(x)
                    tmp = SUConv(cout, self.out_channels, 3, init_weight=1e-5,
                                 name=f"{prefix}dec_{res}x{res}_aux_conv")(jax.nn.silu(tmp))
                    aux = tmp if aux is None else tmp + aux
            return aux

        skips_aux = list(skips)
        out = decoder(x, skips, cout, "")
        if not return_aux:
            return out
        if not self.aux_decoder:
            raise ValueError("auxiliary head requested but not declared")
        return out, decoder(x, skips_aux, cout, "auxhead_")


SONGUNET_CIFAR = dict(model_channels=128, channel_mult=(2, 2, 2), channel_mult_emb=4, num_blocks=4,
                      attn_resolutions=(16,), dropout=0.2, channel_mult_noise=2,
                      resample_filter=(1, 3, 3, 1))
