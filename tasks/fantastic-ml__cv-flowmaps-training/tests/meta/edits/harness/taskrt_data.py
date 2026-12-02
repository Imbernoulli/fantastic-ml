"""ImageNet 32x32 data stream (fixed harness code).

ImageNet 32x32 (Chrabaszcz, Loshchilov & Hutter 2017) as one uint8 array
[N, 32, 32, 3] baked at image build (the fm-probability-path asset: HF mirror
ChocolateDave/imagenet-32, sha256-pinned shards). Unconditional: labels are
zeros. Batches are drawn without replacement within an epoch (a fresh
permutation per epoch, seeded), mapped to [-1, 1] and NCHW like the CIFAR-10
pipeline of the flow-maps code.
"""

import os

import numpy as np

IMAGENET32_PATH = os.environ.get(
    "TASKRT_IMAGENET32", "/data/fm_path/imagenet32/train_32x32_uint8.npy"
)


def imagenet32_batches(bs, seed):
    arr = np.load(IMAGENET32_PATH, mmap_mode="r")
    n = arr.shape[0]
    rng = np.random.default_rng(int(seed))
    labels = np.zeros((bs,), np.float32)
    while True:
        perm = rng.permutation(n)
        for i in range(0, n - bs + 1, bs):
            idx = np.sort(perm[i:i + bs])
            x = np.asarray(arr[idx], dtype=np.float32) / 127.5 - 1.0
            yield {"image": np.ascontiguousarray(x.transpose(0, 3, 1, 2)), "label": labels}
