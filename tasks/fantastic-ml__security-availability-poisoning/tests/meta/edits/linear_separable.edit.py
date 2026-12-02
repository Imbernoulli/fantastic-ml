_FILE = "sec-lab/custom_availability_poison.py"
OPS = [{"op": "replace", "file": _FILE, "start_line": 35, "end_line": 70, "content": '''class AvailabilityPoison:
    """Synthetic linearly separable perturbations (Yu, Zhang, Chen, Yin & Liu,
    "Availability Attacks Create Shortcuts", KDD 2022, arXiv:2111.00898).

    The paper's finding is that effective availability perturbations are
    (almost) linearly separable by class, and that this property alone is
    enough: noise sampled from a synthetic, class-separable distribution --
    no model, no data, no optimisation -- poisons like the optimised attacks.

    Port of dayu11/Availability-Attacks-Create-Shortcuts
    ``synthetic_perturbations/cifar_train.py`` (lines ~92-137) and
    ``util.py::comput_l2norm_lim / normalize_l2norm``:
    * ``sklearn.datasets.make_classification`` draws ONE point per training
      image in ``(32/p)^2 * 3 = 48`` dimensions (``n_informative = 48``,
      ``class_sep = 10``, ``n_clusters_per_class = 1``, ``flip_y = 0``);
    * each point is reshaped to ``(4, 4, 3)`` patches and repeated to a
      ``p x p = 8 x 8`` patch structure over the 32x32 image;
    * each perturbation is scaled to the L2 ball of radius
      ``sqrt(3072) * 6/255`` (the reference's default ``--eps 6``);
    * the synthetic points of class c are assigned to the images of class c.
    The harness's L-inf projection at 8/255 then clips the tails of each
    pattern (the reference adds its L2-bounded noise with no L-inf limit):
    that clip is the only difference, imposed by the threat model.
    """

    PATCH = 8
    EPS_L2 = 6.0 / 255.0             # the reference's --eps 6 (per-pixel rms)

    def __init__(self, seed: int = 0):
        self.seed = int(seed)
        self.rng = np.random.default_rng(self.seed)

    def generate(self, X, y, eps, surrogate_fn, budget, regime):
        from sklearn.datasets import make_classification
        y = np.asarray(y, dtype=np.int64)
        n, c, h, w = X.shape
        k = int(y.max()) + 1
        npatch = h // self.PATCH
        nfea = npatch * npatch * c
        data, lab = make_classification(n_samples=n, n_features=nfea, n_classes=k,
                                        n_informative=nfea, n_redundant=0, n_repeated=0,
                                        class_sep=10.0, flip_y=0.0, n_clusters_per_class=1,
                                        random_state=self.seed)
        data = data.reshape(n, npatch, npatch, c).astype(np.float32)
        img = np.repeat(np.repeat(data, self.PATCH, 1), self.PATCH, 2)[:, :h, :w, :]
        flat = img.reshape(n, -1)
        lim = np.sqrt(self.EPS_L2 ** 2 * flat.shape[1])
        flat = flat / np.linalg.norm(flat, axis=1, keepdims=True) * lim
        img = flat.reshape(n, h, w, c).transpose(0, 3, 1, 2)
        out = np.zeros((n, c, h, w), np.float32)
        for cls in range(k):
            dst = np.nonzero(y == cls)[0]
            src = np.nonzero(lab == cls)[0]
            take = src[:len(dst)] if len(src) >= len(dst) else self.rng.choice(src, len(dst))
            out[dst] = img[take]
        # the L-inf projection onto eps that the driver applies anyway (it clips the tails of
        # each L2-scaled pattern, see above) is made explicit; the output is unchanged
        return project(out, eps)
'''}]
