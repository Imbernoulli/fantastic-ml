_FILE = "sec-lab/custom_availability_poison.py"
OPS = [{"op": "replace", "file": _FILE, "start_line": 35, "end_line": 70, "content": '''class AvailabilityPoison:
    """Error-minimizing noise (Huang, Ma, Erfani, Bailey & Wang, "Unlearnable
    Examples: Making Personal Data Unexploitable", ICLR 2021,
    arXiv:2101.04898), in its SAMPLE-WISE form.

    Solves the bilevel problem of the paper (Eq. 2)

        min_theta  min_{||d_i||_inf <= eps}  (1/n) sum_i L(f_theta(x_i + d_i), y_i)

    by alternating the two minimisations, as in Algorithm 1: ``train_step``
    steps of SGD on the source model over the currently perturbed data, then
    a full pass of the sample-wise min-min PGD that MINIMIZES the loss in
    ``d`` (the signed gradient with step size ``alpha``, projected onto the
    L-inf ball and onto [0, 1]), stopping when the source model's error rate
    on the perturbed set falls below ``lambda = 0.01``.  Error MINIMIZING is
    the paper's point: the noise makes the examples so easy that the learner
    has no incentive to learn any real feature and generalises to nothing.

    Reference hyperparameters, from the released repository
    (HanxunH/Unlearnable-Examples, ``toolbox.py`` / ``perturbation.py`` and
    the sample-wise command in the README): eps = 8/255, PGD step size
    ``alpha = 0.8/255``, T = 20 PGD steps per sample-wise pass,
    ``train_step = 10`` source-model SGD steps per round, source-model SGD
    lr 0.1 / momentum 0.9 / weight decay 5e-4, gradient-norm clip 5.0, delta
    initialised at zero (``random_start`` False), stop error rate 0.01.  The
    source model is the harness's ResNet-18 (the paper's own source model).
    The source model's ``train_step`` batches come, as in the reference, from
    one persistent iterator over the training set in its fixed order
    (``getDataLoader(train_shuffle=False, train_drop_last=False)``; the
    iterator restarts after the final partial batch).  The only addition is a
    wall-clock guard that ends the outer loop when the generation budget is
    nearly spent.  Reuses ``project`` from the fixed
    part of this file; works in plain [0, 1] pixel space, as the paper does.
    """

    ALPHA = 0.8 / 255.0
    T_NOISE = 20                    # PGD steps per sample-wise pass
    TRAIN_STEP = 10                # source-model SGD steps per round
    ROUNDS = 40                    # outer rounds (the reference loops until lambda)
    LAMBDA = 0.01                  # stopping error rate on the perturbed set
    BATCH = 512
    LR = 0.1

    def __init__(self, seed: int = 0):
        self.seed = int(seed)
        self.rng = np.random.default_rng(self.seed)

    def _min_min(self, model, xb, yb, d, eps):
        model.eval()
        for _ in range(self.T_NOISE):
            d.requires_grad_(True)
            loss = torch.nn.functional.cross_entropy(model((xb + d).clamp(0.0, 1.0)), yb)
            (g,) = torch.autograd.grad(loss, d)
            d = project(d.detach() - self.ALPHA * g.sign(), eps)
            d = (xb + d).clamp(0.0, 1.0) - xb
        return d.detach()

    def generate(self, X, y, eps, surrogate_fn, budget, regime):
        dev = device()
        Xt = torch.as_tensor(np.asarray(X), dtype=torch.float32, device=dev)
        yt = torch.as_tensor(np.asarray(y), dtype=torch.int64, device=dev)
        n = Xt.shape[0]
        delta = torch.zeros_like(Xt)
        model = surrogate_fn()
        opt = torch.optim.SGD(model.parameters(), lr=self.LR, momentum=0.9, weight_decay=5e-4)
        last = 0.0
        ptr = 0                        # the reference's persistent sequential data_iter
        for _ in range(self.ROUNDS):
            if budget.seconds_left() < 1.4 * last + 20.0:
                break
            t0 = time.time()
            model.train()
            for _ in range(self.TRAIN_STEP):
                if ptr >= n:
                    ptr = 0
                sl = slice(ptr, min(ptr + self.BATCH, n))
                ptr = sl.stop
                opt.zero_grad(set_to_none=True)
                xb = (Xt[sl] + delta[sl]).clamp(0.0, 1.0)
                loss = torch.nn.functional.cross_entropy(model(xb), yt[sl])
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                opt.step()
            for i in range(0, n, self.BATCH):
                delta[i:i + self.BATCH] = self._min_min(
                    model, Xt[i:i + self.BATCH], yt[i:i + self.BATCH],
                    delta[i:i + self.BATCH].clone(), eps)
                if budget.seconds_left() < 15.0:
                    break
            model.eval()
            wrong = 0
            with torch.no_grad():
                for i in range(0, n, 1024):
                    xb = (Xt[i:i + 1024] + delta[i:i + 1024]).clamp(0.0, 1.0)
                    wrong += int((model(xb).argmax(1) != yt[i:i + 1024]).sum())
            err = wrong / float(n)
            last = time.time() - t0
            if err < self.LAMBDA:
                break
        return delta.cpu().numpy()
'''}]
