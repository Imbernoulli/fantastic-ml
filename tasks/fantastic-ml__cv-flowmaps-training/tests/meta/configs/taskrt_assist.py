"""Assist (reported, unscored) sample-quality metrics for cv-flowmaps-training.

Reads the uint8 samples and Inception features saved by taskrt_eval.py and
reports, per sampling step count N:

* fd_dinov2_<N>   Frechet distance in DINOv2 ViT-L/14 CLS space (224 px),
                  50k samples vs the 50k CIFAR-10 training images
                  (Stein et al. 2023, "Exposing flaws of generative model
                  evaluation metrics"; dgm-eval protocol).
* fdr6_<N>        FDr^6 of Yang et al. 2026 ("Representation Frechet Loss for
                  Visual Generation", arXiv:2604.28190; Jiawei-Yang/FD-loss@5c03b81
                  eval_all_fds.py): the mean over six representation spaces of
                  FD(10k samples, train) / FD(10k CIFAR-10 test images, train).
                  Spaces as in FD-loss: Inception (the FID network), ConvNeXt-V2-B,
                  DINOv2-L, MAE-L, SigLIP2-So400m, CLIP-L (CLS / pooled tokens).
* precision_<N>, recall_<N>, density_<N>, coverage_<N>
                  Naeem et al. 2020 PRDC on Inception features, k = 5,
                  10k samples vs 10k training images (FID-Lottery App. F).

Usage: python taskrt_assist.py --out_dir O --cache_dir C [--nfes 1,2,4,8]
Prints "TASKRT_ASSIST key=value ..." for every step count.
"""

import argparse
import json
import os
import sys
import time

import numpy as np

TIMM_SPACES = {
    "convnext": "convnextv2_base.fcmae_ft_in22k_in1k",
    "dinov2": "vit_large_patch14_dinov2.lvd142m",
    "mae": "vit_large_patch16_224.mae",
    "siglip": "vit_so400m_patch16_siglip_256.v2_webli",
    "clip": "vit_large_patch14_clip_224.openai",
}
TARGET_SIZE = 224
N_MATCH = 10000
PRDC_K = 5


def frechet(mu1, s1, mu2, s2):
    import scipy.linalg

    diff = mu1 - mu2
    covmean, _ = scipy.linalg.sqrtm(s1 @ s2, disp=False)
    if not np.isfinite(covmean).all():
        off = np.eye(s1.shape[0]) * 1e-6
        covmean = scipy.linalg.sqrtm((s1 + off) @ (s2 + off))
    covmean = np.real(covmean)
    return float(diff @ diff + np.trace(s1) + np.trace(s2) - 2 * np.trace(covmean))


def stats(f):
    f = np.asarray(f, dtype=np.float64)
    return f.mean(0), np.cov(f, rowvar=False)


def prdc(real, fake, k=PRDC_K):
    """Naeem et al. 2020 (clovaai/generative-evaluation-prdc compute_prdc)."""
    import torch

    def pdist(a, b):
        a = torch.as_tensor(a, dtype=torch.float64, device="cuda" if torch.cuda.is_available() else "cpu")
        b = torch.as_tensor(b, dtype=torch.float64, device=a.device)
        return torch.cdist(a, b)

    rr = pdist(real, real)
    real_nn = torch.kthvalue(rr, k + 1, dim=1).values  # (N,), excludes self
    ff = pdist(fake, fake)
    fake_nn = torch.kthvalue(ff, k + 1, dim=1).values
    rf = pdist(real, fake)  # (N_real, N_fake)
    precision = (rf < real_nn[:, None]).any(dim=0).double().mean().item()
    recall = (rf < fake_nn[None, :]).any(dim=1).double().mean().item()
    density = (1.0 / k) * (rf < real_nn[:, None]).double().sum(dim=0).mean().item()
    coverage = (rf.min(dim=1).values < real_nn).double().mean().item()
    return precision, recall, density, coverage


class Encoder:
    def __init__(self, name, device):
        import timm
        import torch
        from timm.data import resolve_data_config

        try:
            m = timm.create_model(name, pretrained=True, num_classes=0,
                                  dynamic_img_size=True, dynamic_img_pad=True)
        except TypeError:
            m = timm.create_model(name, pretrained=True, num_classes=0)
        self.m = m.to(device).eval().requires_grad_(False)
        self.npt = getattr(m, "num_prefix_tokens", 0)
        self.attn_pool = getattr(m, "attn_pool", None) is not None
        dc = resolve_data_config(m.pretrained_cfg)
        self.mean = torch.tensor(dc["mean"], device=device).view(1, 3, 1, 1)
        self.std = torch.tensor(dc["std"], device=device).view(1, 3, 1, 1)
        self.device = device

    def __call__(self, u8):
        import torch
        import torch.nn.functional as F

        x = torch.as_tensor(u8, device=self.device).float() / 255.0  # NCHW
        x = F.interpolate(x, size=(TARGET_SIZE, TARGET_SIZE), mode="bicubic",
                          align_corners=False, antialias=True)
        x = (x - self.mean) / self.std
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=x.is_cuda):
            f = self.m.forward_features(x)
        if f.ndim == 4:
            out = f.mean(dim=[2, 3])
        elif self.npt > 0:
            out = f[:, 0]
        elif self.attn_pool:
            out = self.m.attn_pool(f)
        else:
            out = f.mean(1)
        return out.float().cpu().numpy()


def encode(enc, u8, bs=500):
    return np.concatenate([enc(u8[i:i + bs]) for i in range(0, len(u8), bs)], 0)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out_dir", required=True)
    p.add_argument("--cache_dir", required=True)
    p.add_argument("--nfes", default=os.environ.get("TASKRT_EVAL_NFES", "1,2,4,8"))
    p.add_argument("--target", default="cifar10")
    a = p.parse_args()
    import torch

    device = "cuda" if torch.cuda.is_available() else "cpu"
    nfes = [int(x) for x in a.nfes.split(",")]
    ref = np.load(os.path.join(a.cache_dir, f"{a.target}_ref.npz"))
    train_u8, test_u8 = ref["train_u8"], ref["test_u8"]
    inc_train_sub, inc_test = ref["inception_train_sub"], ref["inception_test"]
    inc_mu, inc_sigma = ref["inception_train_mu"], ref["inception_train_sigma"]
    gens = {n: np.load(os.path.join(a.out_dir, f"samples_nfe{n}.npz")) for n in nfes}

    out = {n: {} for n in nfes}
    # Inception space: FDr component and PRDC
    inc_val = frechet(*stats(inc_test[:N_MATCH]), inc_mu, inc_sigma)
    fdr_parts = {n: [] for n in nfes}
    for n in nfes:
        g = gens[n]["inception"][:N_MATCH]
        fdr_parts[n].append(frechet(*stats(g), inc_mu, inc_sigma) / inc_val)
        pr, rc, de, co = prdc(inc_train_sub[:N_MATCH], g)
        out[n].update(precision=pr, recall=rc, density=de, coverage=co)

    for short, name in TIMM_SPACES.items():
        t0 = time.time()
        cache = os.path.join(a.cache_dir, f"ref_{a.target}_{short}.npz")
        enc = Encoder(name, device)
        if os.path.isfile(cache):
            c = np.load(cache)
            mu, sigma, val = c["mu"], c["sigma"], float(c["val"])
        else:
            ftr = encode(enc, train_u8)
            mu, sigma = stats(ftr)
            val = frechet(*stats(encode(enc, test_u8[:N_MATCH])), mu, sigma)
            try:
                tmp = f"{cache}.tmp{os.getpid()}.npz"   # per process: settings run concurrently
                np.savez(tmp, mu=mu, sigma=sigma, val=val)
                os.replace(tmp, cache)
            except OSError:
                pass
        for n in nfes:
            imgs = gens[n]["images"]
            if short == "dinov2":
                f_all = encode(enc, imgs)
                out[n]["fd_dinov2"] = frechet(*stats(f_all), mu, sigma)
                f = f_all[:N_MATCH]
            else:
                f = encode(enc, imgs[:N_MATCH])
            fdr_parts[n].append(frechet(*stats(f), mu, sigma) / val)
        del enc
        torch.cuda.empty_cache() if device == "cuda" else None
        print(f"TaskKit assist: {short} done in {time.time() - t0:.0f}s", flush=True)

    for n in nfes:
        out[n]["fdr6"] = float(np.mean(fdr_parts[n]))
        kv = " ".join(f"{k}_{n}={v:.4f}" for k, v in sorted(out[n].items()))
        print(f"TASKRT_ASSIST nfe={n} {kv}", flush=True)
    with open(os.path.join(a.out_dir, "assist.json"), "w") as f:
        json.dump({str(n): out[n] for n in nfes}, f)


if __name__ == "__main__":
    sys.exit(main())
