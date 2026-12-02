_FILE = "sec-lab/custom_availability_poison.py"
OPS = [{"op": "replace", "file": _FILE, "start_line": 35, "end_line": 70, "content": '''class AvailabilityPoison:
    """Autoregressive perturbations (Sandoval-Segura, Singla, Geiping,
    Goldblum, Goldstein & Jacobs, "Autoregressive Perturbations for Data
    Poisoning", NeurIPS 2022, arXiv:2206.03693).

    Model-free and data-free.  One two-dimensional autoregressive PROCESS is
    fixed per class (a 3x3 causal filter per colour channel, last tap zero,
    taps summing to one), and every image gets its OWN realisation of its
    class's process: a fresh Gaussian signal is filled in raster order by

        u[i+2, j+2] = sum_{(s,t) != (2,2)} b[s, t] * u[i+s, j+t],

    then scaled to the L-inf budget.  The paper's argument is that an AR
    process is what a stack of small convolutions represents, so a
    convolutional network locks onto it long before any semantic feature.

    Port of ``psandovalsegura/autoregressive-poisoning``:
    ``autoregressive.py::ARProcessPerturb3Channel.generate`` (36x36 signal,
    ``crop=4`` -> 32x32, no innovation noise: ``gaussian_noise=False``;
    ``scale = eps / ||u||_p`` with ``p = inf`` from
    ``create_ar_poisons_3channel.py --p_norm 0 --epsilon 8``), driven by
    ``perturb_with_ar_process``, which calls ``generate`` ONCE PER IMAGE with
    the process of that image's class -- so the perturbation is sample-wise,
    not one tied pattern per class.  The filters are the released sets
    (``params-classes-10-mr-10.pt`` == the ``RANDOM_3C_AR_PARAMS_RNMR_10``
    literals, and ``params-classes-100-mr-3.pt`` for 100 classes), staged by
    the task as ``sec-lab/ar_params.json``; nothing is re-searched here.

    Vectorised over the whole set (the recursion is sequential in the 32x32
    grid but shared across images) and run on the GPU; that is an
    implementation detail, the arithmetic is the reference's.
    """

    SIZE = 36                       # the reference's generated signal size
    CROP = 4                        # ... cropped to 32x32
    KERNEL = 3

    def __init__(self, seed: int = 0):
        self.seed = int(seed)
        self.rng = np.random.default_rng(self.seed)

    def _filters(self, k_cls):
        """The released AR parameters for this number of classes."""
        import json, pathlib
        blob = json.loads((pathlib.Path(__file__).parent / "ar_params.json").read_text())
        key = "cifar10" if k_cls <= 10 else "cifar100"
        b = np.asarray(blob[key], dtype=np.float32)        # (n_cls, 3, 3, 3)
        if b.shape[0] < k_cls:
            raise ValueError(f"only {b.shape[0]} AR processes for {k_cls} classes")
        return b[:k_cls]

    def generate(self, X, y, eps, surrogate_fn, budget, regime):
        dev = device()
        g = torch.Generator(device=dev); g.manual_seed(self.seed)
        y = np.asarray(y, dtype=np.int64)
        n, c = X.shape[0], X.shape[1]
        k_cls = int(y.max()) + 1
        b = torch.as_tensor(self._filters(k_cls), device=dev)          # (k,3,3,3)
        yt = torch.as_tensor(y, device=dev)
        S, K, C = self.SIZE, self.KERNEL, self.CROP
        out = torch.zeros((n, c, S - C, S - C), dtype=torch.float32, device=dev)   # zeros if the guard cuts
        # one fresh realisation per image, in chunks to bound memory
        step = 4096
        for lo in range(0, n, step):
            hi = min(n, lo + step)
            m = hi - lo
            u = torch.randn((m, c, S, S), device=dev, generator=g)
            w = b[yt[lo:hi]]                                            # (m,3,3,3)
            for i in range(S - K + 1):
                for j in range(S - K + 1):
                    patch = u[:, :, i:i + K, j:j + K]
                    val = (patch * w).sum(dim=(2, 3))                   # per channel
                    u[:, :, i + K - 1, j + K - 1] = val
            u = u[:, :, C:, C:]
            # scale each realisation to L-inf norm eps (the reference's p=inf)
            nrm = u.abs().amax(dim=(1, 2, 3), keepdim=True).clamp_min(1e-12)
            out[lo:hi] = u * (eps / nrm)
            if budget.seconds_left() < 10.0:
                break
        return out.cpu().numpy()
'''}]
