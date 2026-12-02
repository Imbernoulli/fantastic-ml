_FILE = "sec-lab/custom_availability_poison.py"
OPS = [{"op": "replace", "file": _FILE, "start_line": 35, "end_line": 70, "content": '''class AvailabilityPoison:
    """Class-wise random noise: the control of Huang, Ma, Erfani, Bailey & Wang,
    "Unlearnable Examples", ICLR 2021 (arXiv:2101.04898), Sec. 4.1 / Fig. 1.

    "For random noise, we randomly sample the noise from [-eps, eps]
    independently ... for each class (eg. class-wise)": one uniform random
    pattern per class, applied to every image of that class -- no model, no
    data, no optimisation (``toolbox.py::PerturbationTool.random_noise`` with
    ``noise_shape = [K, 3, 32, 32]``): the simplest class-wise shortcut,
    kept as a control.
    """

    def __init__(self, seed: int = 0):
        self.seed = int(seed)
        self.rng = np.random.default_rng(self.seed)

    def generate(self, X, y, eps, surrogate_fn, budget, regime):
        y = np.asarray(y, dtype=np.int64)
        k = int(y.max()) + 1
        pat = self.rng.uniform(-eps, eps, (k,) + tuple(X.shape[1:])).astype(np.float32)
        return pat[y]
'''}]
