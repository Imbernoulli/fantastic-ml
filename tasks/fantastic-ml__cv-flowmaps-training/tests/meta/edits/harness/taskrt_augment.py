"""EDM's AugmentPipe in JAX (fixed harness code).

A port of the augmentation pipeline of Karras et al., "Elucidating the Design
Space of Diffusion-Based Generative Models" (NVlabs/edm training/augment.py; the
copies in Gsunshine/py-meanflow, lumalabs/imm and zlab-princeton/SoFlow are the
same file), used by MeanFlow, IMM and SoFlow on CIFAR-10. Same probability
multipliers, same transforms, same order of random draws, same augmentation
labels. Images are NCHW in [-1, 1].

The only implementation difference: the reflect padding of the geometric branch
always uses the largest margin EDM allows (W - 1, H - 1) instead of the
batch-dependent one (JAX needs static shapes). EDM's margin already covers every
sampled location, and reflect padding is the same function on the overlap, so
the output is unchanged.
"""

import numpy as np
import jax
import jax.numpy as jnp
from jax.scipy.ndimage import map_coordinates

SYM6 = np.asarray([0.015404109327027373, 0.0034907120842174702, -0.11799011114819057, -0.048311742585633,
                   0.4910559419267466, 0.787641141030194, 0.3379294217276218, -0.07263752278646252,
                   -0.021060292512300564, 0.04472490177066578, 0.0017677118642428036, -0.007800708325034148],
                  dtype=np.float32)

DEFAULTS = dict(p=1.0, xflip=0.0, yflip=0.0, rotate_int=0.0, translate_int=0.0, translate_int_max=0.125,
                scale=0.0, rotate_frac=0.0, aniso=0.0, translate_frac=0.0, scale_std=0.2, rotate_frac_max=1.0,
                aniso_std=0.2, aniso_rotate_prob=0.5, translate_frac_std=0.125,
                brightness=0.0, contrast=0.0, lumaflip=0.0, hue=0.0, saturation=0.0, brightness_std=0.2,
                contrast_std=0.5, hue_max=1.0, saturation_std=1.0)


def label_dim(cfg):
    c = dict(DEFAULTS, **cfg)
    n = 0
    n += 1 if c["xflip"] > 0 else 0
    n += 1 if c["yflip"] > 0 else 0
    n += 2 if c["rotate_int"] > 0 else 0
    n += 2 if c["translate_int"] > 0 else 0
    n += 1 if c["scale"] > 0 else 0
    n += 2 if c["rotate_frac"] > 0 else 0
    n += 2 if c["aniso"] > 0 else 0
    n += 2 if c["translate_frac"] > 0 else 0
    n += 1 if c["brightness"] > 0 else 0
    n += 1 if c["contrast"] > 0 else 0
    n += 1 if c["lumaflip"] > 0 else 0
    n += 2 if c["hue"] > 0 else 0
    n += 1 if c["saturation"] > 0 else 0
    return n


def draw_spec(cfg, N):
    """The sequence of random draws EDM makes, as (kind, shape, extra)."""
    c = dict(DEFAULTS, **cfg)
    spec = []
    if c["xflip"] > 0:
        spec += [("randint", (N, 1, 1, 1), 2), ("rand", (N, 1, 1, 1), None)]
    if c["yflip"] > 0:
        spec += [("randint", (N, 1, 1, 1), 2), ("rand", (N, 1, 1, 1), None)]
    if c["rotate_int"] > 0:
        spec += [("randint", (N, 1, 1, 1), 4), ("rand", (N, 1, 1, 1), None)]
    if c["translate_int"] > 0:
        spec += [("rand", (2, N, 1, 1, 1), None), ("rand", (1, N, 1, 1, 1), None)]
    if c["scale"] > 0:
        spec += [("randn", (N,), None), ("rand", (N,), None)]
    if c["rotate_frac"] > 0:
        spec += [("rand", (N,), None), ("rand", (N,), None)]
    if c["aniso"] > 0:
        spec += [("randn", (N,), None), ("rand", (N,), None), ("rand", (N,), None), ("rand", (N,), None)]
    if c["translate_frac"] > 0:
        spec += [("randn", (2, N), None), ("rand", (1, N), None)]
    if c["brightness"] > 0:
        spec += [("randn", (N,), None), ("rand", (N,), None)]
    if c["contrast"] > 0:
        spec += [("randn", (N,), None), ("rand", (N,), None)]
    if c["lumaflip"] > 0:
        spec += [("randint", (N, 1, 1), 2), ("rand", (N, 1, 1), None)]
    if c["hue"] > 0:
        spec += [("rand", (N,), None), ("rand", (N,), None)]
    if c["saturation"] > 0:
        spec += [("randn", (N, 1, 1), None), ("rand", (N, 1, 1), None)]
    return spec


def sample_draws(key, cfg, N):
    out = []
    for kind, shape, extra in draw_spec(cfg, N):
        key, sub = jax.random.split(key)
        if kind == "rand":
            out.append(jax.random.uniform(sub, shape))
        elif kind == "randn":
            out.append(jax.random.normal(sub, shape))
        else:
            out.append(jax.random.randint(sub, shape, 0, extra).astype(jnp.float32))
    return out


def _mat(rows):
    """rows: list of lists of (N,) arrays or scalars -> (N, R, C)."""
    ref = [x for r in rows for x in r if not np.isscalar(x)]
    N = ref[0].shape[0]
    return jnp.stack([jnp.stack([jnp.broadcast_to(jnp.asarray(x, jnp.float32), (N,)) for x in r], -1) for r in rows], -2)


def _scale2d(sx, sy):
    return _mat([[sx, 0., 0.], [0., sy, 0.], [0., 0., 1.]])


def _rotate2d(t):
    return _mat([[jnp.cos(t), jnp.sin(-t), 0.], [jnp.sin(t), jnp.cos(t), 0.], [0., 0., 1.]])


def _translate2d(tx, ty):
    return _mat([[1., 0., tx], [0., 1., ty], [0., 0., 1.]])


def _const_mat(rows, N):
    return jnp.broadcast_to(jnp.asarray(rows, jnp.float32), (N, len(rows), len(rows[0])))


def _translate3d(tx, ty, tz):
    return _mat([[1., 0., 0., tx], [0., 1., 0., ty], [0., 0., 1., tz], [0., 0., 0., 1.]])


def _scale3d(sx, sy, sz):
    return _mat([[sx, 0., 0., 0.], [0., sy, 0., 0.], [0., 0., sz, 0.], [0., 0., 0., 1.]])


def _rotate3d(v, theta):
    vx, vy, vz = v[0], v[1], v[2]
    s, c = jnp.sin(theta), jnp.cos(theta)
    cc = 1 - c
    return _mat([[vx * vx * cc + c, vx * vy * cc - vz * s, vx * vz * cc + vy * s, 0.],
                 [vy * vx * cc + vz * s, vy * vy * cc + c, vy * vz * cc - vx * s, 0.],
                 [vz * vx * cc - vy * s, vz * vy * cc + vx * s, vz * vz * cc + c, 0.],
                 [0., 0., 0., 1.]])


def _depthwise(x, w, stride, padding):
    C = x.shape[1]
    k = jnp.tile(w, (C, 1, 1, 1))
    return jax.lax.conv_general_dilated(x, k, window_strides=stride, padding=padding,
                                        dimension_numbers=("NCHW", "OIHW", "NCHW"), feature_group_count=C)


def apply(images, draws, cfg):
    """images (N, C, H, W) -> (augmented images, labels (N, label_dim))."""
    c = dict(DEFAULTS, **cfg)
    N, C, H, W = images.shape
    d = list(draws)
    pop = lambda: d.pop(0)
    labels = []
    p = c["p"]
    if c["xflip"] > 0:
        w = pop(); m = pop()
        w = jnp.where(m < c["xflip"] * p, w, 0.)
        images = jnp.where(w == 1, images[:, :, :, ::-1], images)
        labels.append(w)
    if c["yflip"] > 0:
        w = pop(); m = pop()
        w = jnp.where(m < c["yflip"] * p, w, 0.)
        images = jnp.where(w == 1, images[:, :, ::-1, :], images)
        labels.append(w)
    if c["rotate_int"] > 0:
        w = pop(); m = pop()
        w = jnp.where(m < c["rotate_int"] * p, w, 0.)
        images = jnp.where((w == 1) | (w == 2), images[:, :, :, ::-1], images)
        images = jnp.where((w == 2) | (w == 3), images[:, :, ::-1, :], images)
        images = jnp.where((w == 1) | (w == 3), jnp.swapaxes(images, 2, 3), images)
        labels += [((w == 1) | (w == 2)).astype(jnp.float32), ((w == 2) | (w == 3)).astype(jnp.float32)]
    if c["translate_int"] > 0:
        w = pop() * 2 - 1; m = pop()
        w = jnp.where(m < c["translate_int"] * p, w, 0.)
        tx = jnp.round(w[0] * (W * c["translate_int_max"])).astype(jnp.int32)
        ty = jnp.round(w[1] * (H * c["translate_int_max"])).astype(jnp.int32)
        yy = jnp.arange(H)[None, None, :, None]
        xx = jnp.arange(W)[None, None, None, :]
        x = W - 1 - jnp.abs(W - 1 - jnp.mod(xx - tx, W * 2 - 2))
        y = H - 1 - jnp.abs(H - 1 - jnp.mod(yy + ty, H * 2 - 2))
        bi = jnp.arange(N)[:, None, None, None]
        ci = jnp.arange(C)[None, :, None, None]
        images = images[bi, ci, jnp.broadcast_to(y, (N, C, H, W)), jnp.broadcast_to(x, (N, C, H, W))]
        labels += [tx.astype(jnp.float32) / (W * c["translate_int_max"]),
                   ty.astype(jnp.float32) / (H * c["translate_int_max"])]

    G_inv = None
    eye3 = _const_mat(np.eye(3).tolist(), N)
    if c["scale"] > 0:
        w = pop(); m = pop()
        w = jnp.where(m < c["scale"] * p, w, 0.)
        s = jnp.exp2(w * c["scale_std"])
        G_inv = (eye3 if G_inv is None else G_inv) @ _scale2d(1 / s, 1 / s)
        labels.append(w)
    if c["rotate_frac"] > 0:
        w = (pop() * 2 - 1) * (np.pi * c["rotate_frac_max"]); m = pop()
        w = jnp.where(m < c["rotate_frac"] * p, w, 0.)
        G_inv = (eye3 if G_inv is None else G_inv) @ _rotate2d(w)  # rotate2d_inv(-w)
        labels += [jnp.cos(w) - 1, jnp.sin(w)]
    if c["aniso"] > 0:
        w = pop(); r = (pop() * 2 - 1) * np.pi; m = pop(); mr = pop()
        w = jnp.where(m < c["aniso"] * p, w, 0.)
        r = jnp.where(mr < c["aniso_rotate_prob"], r, 0.)
        s = jnp.exp2(w * c["aniso_std"])
        G_inv = (eye3 if G_inv is None else G_inv) @ _rotate2d(-r) @ _scale2d(1 / s, s) @ _rotate2d(r)
        labels += [w * jnp.cos(r), w * jnp.sin(r)]
    if c["translate_frac"] > 0:
        w = pop(); m = pop()
        w = jnp.where(m < c["translate_frac"] * p, w, 0.)
        G_inv = (eye3 if G_inv is None else G_inv) @ _translate2d(-w[0] * (W * c["translate_frac_std"]),
                                                                   -w[1] * (H * c["translate_frac_std"]))
        labels += [w[0], w[1]]

    if G_inv is not None:
        Hz = SYM6
        Hz_pad = len(Hz) // 4
        mx0 = mx1 = W - 1
        my0 = my1 = H - 1
        images = jnp.pad(images, ((0, 0), (0, 0), (my0, my1), (mx0, mx1)), mode="reflect")
        G_inv = _translate2d(jnp.full((N,), (mx0 - mx1) / 2), jnp.full((N,), (my0 - my1) / 2)) @ G_inv
        # 2x upsample (zero insertion + separable FIR)
        w_up = jnp.asarray(Hz[::-1].copy())[None, None, None, :]
        conv_pad = (len(Hz) + 1) // 2
        Nn, Cc, Hh, Ww = images.shape
        images = jnp.stack([images, jnp.zeros_like(images)], axis=4).reshape(Nn, Cc, Hh, -1)[:, :, :, :-1]
        images = _depthwise(images, w_up, (1, 1), ((0, 0), (conv_pad, conv_pad)))
        images = jnp.stack([images, jnp.zeros_like(images)], axis=3).reshape(Nn, Cc, -1, images.shape[3])[:, :, :-1, :]
        images = _depthwise(images, jnp.swapaxes(w_up, 2, 3), (1, 1), ((conv_pad, conv_pad), (0, 0)))
        G_inv = _scale2d(jnp.full((N,), 2.), jnp.full((N,), 2.)) @ G_inv @ _scale2d(jnp.full((N,), .5), jnp.full((N,), .5))
        G_inv = _translate2d(jnp.full((N,), -.5), jnp.full((N,), -.5)) @ G_inv @ _translate2d(jnp.full((N,), .5), jnp.full((N,), .5))
        out_h, out_w = (H + Hz_pad * 2) * 2, (W + Hz_pad * 2) * 2
        in_h, in_w = images.shape[2], images.shape[3]
        G_inv = _scale2d(jnp.full((N,), 2 / in_w), jnp.full((N,), 2 / in_h)) @ G_inv @ \
            _scale2d(jnp.full((N,), out_w / 2), jnp.full((N,), out_h / 2))
        # affine_grid (align_corners=False) + bilinear grid_sample with zero padding
        xs = (2 * jnp.arange(out_w) + 1) / out_w - 1
        ys = (2 * jnp.arange(out_h) + 1) / out_h - 1
        gx, gy = jnp.meshgrid(xs, ys)
        base = jnp.stack([gx, gy, jnp.ones_like(gx)], -1)  # (oh, ow, 3)
        theta = G_inv[:, :2, :]
        grid = jnp.einsum("nij,hwj->nhwi", theta, base)  # (N, oh, ow, 2) normalized x, y
        px = ((grid[..., 0] + 1) * in_w - 1) / 2
        py = ((grid[..., 1] + 1) * in_h - 1) / 2

        def sample_one(img, py_, px_):
            return jax.vmap(lambda ch: map_coordinates(ch, [py_, px_], order=1, mode="constant", cval=0.0))(img)

        images = jax.vmap(sample_one)(images, py, px)
        # 2x downsample
        w_dn = jnp.asarray(Hz)[None, None, None, :]
        conv_pad = (len(Hz) - 1) // 2
        images = _depthwise(images, w_dn, (1, 2), ((0, 0), (conv_pad, conv_pad)))[:, :, :, Hz_pad:-Hz_pad]
        images = _depthwise(images, jnp.swapaxes(w_dn, 2, 3), (2, 1), ((conv_pad, conv_pad), (0, 0)))[:, :, Hz_pad:-Hz_pad, :]

    eye4 = _const_mat(np.eye(4).tolist(), N)
    M = None
    luma = np.asarray([1, 1, 1, 0], np.float32) / np.sqrt(3)
    if c["brightness"] > 0:
        w = pop(); m = pop()
        w = jnp.where(m < c["brightness"] * p, w, 0.)
        b = w * c["brightness_std"]
        M = _translate3d(b, b, b) @ (eye4 if M is None else M)
        labels.append(w)
    if c["contrast"] > 0:
        w = pop(); m = pop()
        w = jnp.where(m < c["contrast"] * p, w, 0.)
        cc = jnp.exp2(w * c["contrast_std"])
        M = _scale3d(cc, cc, cc) @ (eye4 if M is None else M)
        labels.append(w)
    if c["lumaflip"] > 0:
        w = pop(); m = pop()
        w = jnp.where(m < c["lumaflip"] * p, w, 0.)
        M = (eye4 - 2 * jnp.asarray(np.outer(luma, luma))[None] * w) @ (eye4 if M is None else M)
        labels.append(w)
    if c["hue"] > 0:
        w = (pop() * 2 - 1) * (np.pi * c["hue_max"]); m = pop()
        w = jnp.where(m < c["hue"] * p, w, 0.)
        M = _rotate3d(luma, w) @ (eye4 if M is None else M)
        labels += [jnp.cos(w) - 1, jnp.sin(w)]
    if c["saturation"] > 0:
        w = pop(); m = pop()
        w = jnp.where(m < c["saturation"] * p, w, 0.)
        L = jnp.asarray(np.outer(luma, luma))[None]
        M = (L + (eye4 - L) * jnp.exp2(w * c["saturation_std"])) @ (eye4 if M is None else M)
        labels.append(w)
    if M is not None:
        x = images.reshape(N, C, H * W)
        if C == 3:
            x = M[:, :3, :3] @ x + M[:, :3, 3:]
        else:
            Mm = M[:, :3, :].mean(axis=1, keepdims=True)
            x = x * Mm[:, :, :3].sum(axis=2, keepdims=True) + Mm[:, :, 3:]
        images = x.reshape(N, C, H, W)
    lab = jnp.concatenate([jnp.asarray(l, jnp.float32).reshape(N, -1) for l in labels], axis=1) \
        if labels else jnp.zeros((N, 0), jnp.float32)
    return images, lab
