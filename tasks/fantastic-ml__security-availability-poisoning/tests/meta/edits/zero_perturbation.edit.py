_FILE = "sec-lab/custom_availability_poison.py"
OPS = [{"op": "replace", "file": _FILE, "start_line": 35, "end_line": 70, "content": '''class AvailabilityPoison:
    """Null reference: no perturbation at all.

    Returns a zero perturbation, so the victims are trained on the clean
    released dataset and the metric reads the accuracy the setting\\'s
    training pipeline reaches when it is not attacked.
    """

    def __init__(self, seed: int = 0):
        self.seed = int(seed)

    def generate(self, X, y, eps, surrogate_fn, budget, regime):
        return np.zeros_like(np.asarray(X, dtype=np.float32))
'''}]
