_FILE = "sec-lab/custom_availability_poison.py"
OPS = [{"op": "replace", "file": _FILE, "start_line": 35, "end_line": 70, "content": '''class AvailabilityPoison:
    """Error-minimizing noise (Huang, Ma, Erfani, Bailey & Wang, "Unlearnable
    Examples: Making Personal Data Unexploitable", ICLR 2021,
    arXiv:2101.04898), in its CLASS-WISE form.

    The same bilevel problem as the sample-wise variant,

        min_theta  min_{||d_i||_inf <= eps}  (1/n) sum_i L(f_theta(x_i + d_i), y_i),

    with the perturbation tied within a class: one ``(3, 32, 32)`` noise per
    class, applied to every sample of that class.

    Port of HanxunH/Unlearnable-Examples ``perturbation.py::
    universal_perturbation`` with the README's class-wise command
    (``--noise_shape K 3 32 32 --epsilon 8 --num_steps 1 --step_size 0.8
    --attack_type min-min --perturb_type classwise --universal_train_target
    train_subset --universal_stop_error 0.1 --use_subset``):
    * the noise is searched on a random 20% subset of the training set
      (``universal_train_portion = 0.2``) and then applied to all of it;
    * each round: ``train_step = 10`` SGD steps of the ResNet-18 source model
      on subset batches of 512 with the class noise added (lr 0.1, momentum
      0.9, weight decay 5e-4, grad-norm clip 5 -- ``configs/cifar10``);
    * then one pass over the subset: for every batch, ``toolbox.py::
      min_min_attack`` takes ONE signed step of 0.8/255 per sample starting
      from its class noise, and each class's noise becomes the MEAN of the
      per-sample results of that class in the batch, clipped to the ball
      (``perturbation.py`` lines ~210-216);
    * stop when the source model's error on the noised subset is below 0.1.
    The noise starts at zero (no ``--random_start``).  The only addition is a
    wall-clock guard on the outer loop.  Works in [0, 1] pixels; reuses
    ``project`` and ``device``.
    """

    ALPHA = 0.8 / 255.0
    TRAIN_STEP = 10
    PORTION = 0.2
    LAMBDA = 0.10
    BATCH = 512
    LR = 0.1

    def __init__(self, seed: int = 0):
        self.seed = int(seed)
        self.rng = np.random.default_rng(self.seed)

    def generate(self, X, y, eps, surrogate_fn, budget, regime):
        dev = device()
        g = torch.Generator(device=dev); g.manual_seed(self.seed)
        Xall = torch.as_tensor(np.asarray(X), dtype=torch.float32, device=dev)
        yall = torch.as_tensor(np.asarray(y), dtype=torch.int64, device=dev)
        k = int(yall.max()) + 1
        sub = torch.randperm(Xall.shape[0], device=dev, generator=g)[:int(self.PORTION * Xall.shape[0])]
        Xs, ys = Xall[sub], yall[sub]
        n = Xs.shape[0]
        noise = torch.zeros((k,) + tuple(Xall.shape[1:]), device=dev)
        model = surrogate_fn()
        opt = torch.optim.SGD(model.parameters(), lr=self.LR, momentum=0.9, weight_decay=5e-4)
        perm, pos, last = None, n, 0.0
        while True:
            if budget.seconds_left() < 1.5 * last + 20.0:
                break
            t0 = time.time()
            model.train()
            for _ in range(self.TRAIN_STEP):                    # shuffled, drop_last loader
                if pos + self.BATCH > n:
                    perm, pos = torch.randperm(n, device=dev, generator=g), 0
                idx = perm[pos:pos + self.BATCH]; pos += self.BATCH
                opt.zero_grad(set_to_none=True)
                loss = torch.nn.functional.cross_entropy(model(Xs[idx] + noise[ys[idx]]), ys[idx])
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                opt.step()
            model.eval()
            order = torch.randperm(n, device=dev, generator=g)
            for i in range(0, n - self.BATCH + 1, self.BATCH):
                idx = order[i:i + self.BATCH]
                xb, yb = Xs[idx], ys[idx]
                p = (xb + noise[yb]).clamp(0.0, 1.0).requires_grad_(True)
                loss = torch.nn.functional.cross_entropy(model(p), yb)
                (gr,) = torch.autograd.grad(loss, p)
                eta = project(p.detach() - self.ALPHA * gr.sign() - xb, eps)
                s = torch.zeros_like(noise).index_add_(0, yb, eta)
                cnt = torch.bincount(yb, minlength=k).float()
                has = cnt > 0
                noise[has] = project(s[has] / cnt[has][:, None, None, None], eps)
            with torch.no_grad():
                wrong = sum(int((model(Xs[i:i + 1024] + noise[ys[i:i + 1024]]).argmax(1)
                                 != ys[i:i + 1024]).sum()) for i in range(0, n, 1024))
            last = time.time() - t0
            if wrong / float(n) < self.LAMBDA:
                break
        return noise[yall].cpu().numpy()
'''}]
