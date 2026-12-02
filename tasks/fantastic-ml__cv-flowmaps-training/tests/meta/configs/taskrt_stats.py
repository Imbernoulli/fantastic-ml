"""FID reference statistics of ImageNet 32x32 (verifier-side, fixed).

Inception (the FID network of the flow-maps code) pool features of all
1,281,167 training images, mean and covariance, written to --out. Run once per
trial (cached), like the CIFAR-10 statistics.
"""

import argparse
import os

import numpy as np


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True)
    p.add_argument("--batch", type=int, default=500)
    a = p.parse_args()
    try:
        import tensorflow as tf

        tf.config.set_visible_devices([], "GPU")
    except Exception:
        pass
    import jax.numpy as jnp
    from common import fid_utils, taskrt_data

    arr = np.load(taskrt_data.IMAGENET32_PATH, mmap_mode="r")
    inception = fid_utils.get_fid_network()
    n = 0
    s1 = np.zeros(2048, np.float64)
    s2 = np.zeros((2048, 2048), np.float64)
    for i in range(0, arr.shape[0], a.batch):
        x = jnp.asarray(np.asarray(arr[i:i + a.batch]), dtype=jnp.float32) / 127.5 - 1.0
        f = np.asarray(np.squeeze(fid_utils.resize_and_incept(x, inception)), dtype=np.float64).reshape(x.shape[0], -1)
        s1 += f.sum(0)
        s2 += f.T @ f
        n += f.shape[0]
        if (i // a.batch) % 200 == 0:
            print(f"processed {n}", flush=True)
    mu = s1 / n
    sigma = (s2 - n * np.outer(mu, mu)) / (n - 1)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    tmp = a.out + ".tmp.npz"
    np.savez(tmp, mu=mu, sigma=sigma)
    os.replace(tmp, a.out)
    print(f"Saved ImageNet-32 stats ({n} images) to {a.out}", flush=True)


if __name__ == "__main__":
    main()
