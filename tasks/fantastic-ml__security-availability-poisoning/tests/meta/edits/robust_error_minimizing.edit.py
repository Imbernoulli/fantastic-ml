_FILE = "sec-lab/custom_availability_poison.py"
OPS = [{"op": "replace", "file": _FILE, "start_line": 35, "end_line": 70, "content": '''class AvailabilityPoison:
    """Robust error-minimizing noise, REM (Fu, He, Liu, Shen & Tao, "Robust
    Unlearnable Examples: Protecting Data Against Adversarial Learning
    Attacks", ICLR 2022, arXiv:2203.14533).

    REM targets a learner that trains adversarially, whose small
    adversarial perturbation during training acts on the shortcut.  REM
    replaces the inner minimisation of
    Huang et al. by a min-max-min problem (Eq. 5): the noise must minimise
    the ADVERSARIAL loss inside a radius ``rho_a``, in expectation over the
    data augmentation t,

        min_theta min_{||d_i||_inf <= rho_u} E_t max_{||xi_i||_inf <= rho_a}
            (1/n) sum_i L(f_theta(t(x_i + d_i) + xi_i), y_i),

    and the source model is itself trained ADVERSARIALLY on the protected
    data, so that it is an expert on robust features, not on the shortcut.
    At every training step one mini-batch is drawn, its noise is
    re-optimised from a random start by ``RobustMinimaxPGDDefender`` (K_u
    signed descent steps; each takes the sum over J augmentation samples of
    the gradient of the loss at the adversarial point found by an inner
    K_a-step PGD, passed back through t), and the source model then takes
    one SGD step on the PGD adversarial version of that protected batch.
    After the last step the noise of the training set is regenerated with
    the final model (``regenerate_def_noise``).

    PROVENANCE.  Source: fshp971/robust-unlearnable-examples, commit
    adf20609f0fa85c1461948f674d931f7f31c5433 -- ``generate_robust_em.py``
    (main loop, ``regenerate_def_noise``), ``attacks/robust_workers.py``
    (``RobustMinimaxPGDDefender``), ``attacks/pgd_attacker.py``
    (``PGDAttacker``), ``utils/generic.py`` (``get_transforms``: per-sample
    RandomHorizontalFlip, RandomCrop(32, 4), Normalize(127.5, 255), i.e.
    model inputs x - 0.5 in [-0.5, 0.5]; ``get_indexed_tensor_loader``:
    shuffle, drop_last), with the released settings of
    ``scripts/cifar10/gen_rem.sh``: 5000 steps, batch 128, SGD lr 0.1 x0.1
    every 2000 steps, momentum 0.9, weight decay 5e-4; rho_u = 8/255,
    K_u = 10, alpha_u = 1.6/255, random start; J = 5 (``--samp-num 5``,
    the EOT samples); inner attack K_a = 10, alpha_a = rho_a / 5 (0.8 / 4
    in the script), random start.  rho_a is the learner's
    adversarial-training radius, read from ``regime`` ("advtrain:<N>" ->
    N/255): the paper generates REM with rho_a matched to the learner (its
    Tables 1 and 3; the script is the rho_a = 4/255 instance).  The noise
    is stored as 8-bit levels round(255 d) every step, as the reference
    does; full fp32 (TF32 convolutions, the
    PyTorch default); the final regeneration covers EVERY sample
    with the final model -- the one deviation: the reference iterates its
    shuffled drop_last loader there, so N mod 128 samples (80 of 50,000)
    would keep their last training-time noise.  rho_u is the threat model's
    ``eps`` (8/255, the released ``--pgd-radius 8``); the step sizes are the
    released constants.  A wall-clock guard stops source-model training early
    if the regeneration pass would no longer fit the generation budget, and
    ends that pass at the cap (it does not fire at the measured speed).
    Otherwise faithful.  (Implementation only, not
    semantics: the J samples of one defender step are evaluated as one
    stacked batch -- the source model is in eval mode there, so each
    sample's inner attack, loss and gradient are exactly the per-sample
    ones, and the per-chunk mean losses are summed as the reference
    accumulates them in ``delta.grad``.)  The same code base with the
    defender swapped is the released SEM (``stable_error_minimizing``); the
    two repositories' ``generate_robust_em.py`` and ``robust_workers.py``
    are byte-identical.  Reuses ``project`` and ``device`` from the fixed
    part.
    """

    RHO_U = 8.0 / 255.0             # --pgd-radius 8
    K_U = 10                        # --pgd-steps 10
    ALPHA_U = 1.6 / 255.0           # --pgd-step-size 1.6
    J = 5                           # --samp-num 5
    RHO_A = 4.0 / 255.0             # --atk-pgd-radius 4 (set to the learner's radius from `regime`)
    K_A = 10                        # --atk-pgd-steps 10
    TRAIN_STEPS = 5000              # --train-steps 5000
    BATCH = 128                     # --batch-size 128
    LR = 0.1                        # --lr 0.1
    LR_DECAY_RATE = 0.1             # --lr-decay-rate 0.1
    LR_DECAY_FREQ = 2000            # --lr-decay-freq 2000
    WEIGHT_DECAY = 5e-4             # --weight-decay 5e-4
    MOMENTUM = 0.9                  # --momentum 0.9

    def __init__(self, seed: int = 0):
        self.seed = int(seed)
        self.rng = np.random.default_rng(self.seed)

    @staticmethod
    def _f(model, x):
        """The reference feeds Normalize((127.5,)*3, (255,)*3) of 0..255
        pixels, i.e. x - 0.5 for x in [0, 1]."""
        return model((x - 0.5).contiguous(memory_format=torch.channels_last))

    def _trans(self, x, g):
        """utils.get_transforms(train=True, is_tensor=True), element-wise:
        RandomHorizontalFlip then RandomCrop(32, padding=4) (zero padding),
        independently per sample; differentiable."""
        b, c, h, w = x.shape
        dev = x.device
        flip = torch.rand(b, device=dev, generator=g) < 0.5
        x = torch.where(flip[:, None, None, None], x.flip(3), x)
        xp = torch.nn.functional.pad(x, (4, 4, 4, 4))
        oy = torch.randint(0, 9, (b,), device=dev, generator=g)
        ox = torch.randint(0, 9, (b,), device=dev, generator=g)
        ar = torch.arange(h, device=dev)
        rows = (oy[:, None] + ar[None, :])[:, None, :, None].expand(b, c, h, w + 8)
        cols = (ox[:, None] + ar[None, :])[:, None, None, :].expand(b, c, h, w)
        return xp.gather(2, rows).gather(3, cols)

    def _pgd(self, model, x, y, g, scale=None):
        """PGD ascent in the rho_a ball around x (uniform random start,
        K_a signed steps of rho_a / 5, clipped to the ball and to the valid
        pixel range), model in eval mode with frozen parameters: both
        attacks.PGDAttacker.perturb and RobustMinimaxPGDDefender._get_adv_.
        ``scale`` divides a summed loss (stacked EOT samples) -- the sign of
        the gradient does not depend on it."""
        r, a = self.RHO_A, self.RHO_A / 5.0
        adv = x + 2 * (torch.rand(x.shape, device=x.device, generator=g) - 0.5) * r
        adv = (x + (adv - x).clamp(-r, r)).clamp(0.0, 1.0)
        for _ in range(self.K_A):
            adv.requires_grad_(True)
            if scale is None:
                loss = torch.nn.functional.cross_entropy(self._f(model, adv), y)
            else:
                loss = torch.nn.functional.cross_entropy(self._f(model, adv), y, reduction="sum") / scale
            (gr,) = torch.autograd.grad(loss, [adv])
            with torch.no_grad():
                adv = adv.detach() + a * gr.sign()
                adv = (x + (adv - x).clamp(-r, r)).clamp(0.0, 1.0)
        return adv.detach()

    def _freeze(self, model, frozen):
        model.eval()
        for p in model.parameters():
            p.requires_grad_(not frozen)

    def _pgd_attack(self, model, x, y, g):
        """attacks.PGDAttacker(radius=rho_a, steps=K_a, step_size=rho_a/5,
        random_start, l-infty, ascending)."""
        self._freeze(model, True)
        adv = self._pgd(model, x, y, g)
        self._freeze(model, False)
        return adv

    def _defend(self, model, x, y, g):
        """attacks.RobustMinimaxPGDDefender.perturb: K_u signed descent steps
        on the sum over J samples of the loss at the PGD adversarial point
        of t_j(x + d), the gradient taken at that point and passed back to d
        through t_j (``upd_lo = (def_x * gd).sum()``)."""
        b = x.shape[0]
        self._freeze(model, True)
        d = (torch.rand(x.shape, device=x.device, generator=g) * 2 - 1) * self.RHO_U
        xj, yj = x.repeat(self.J, 1, 1, 1), y.repeat(self.J)
        for _ in range(self.K_U):
            d.requires_grad_(True)
            def_x = self._trans((xj + d.repeat(self.J, 1, 1, 1)).clamp(0.0, 1.0), g)
            adv = self._pgd(model, def_x.detach(), yj, g, scale=b)
            adv.requires_grad_(True)
            lo = torch.nn.functional.cross_entropy(self._f(model, adv), yj, reduction="sum") / b
            (gd,) = torch.autograd.grad(lo, [adv])
            (gdel,) = torch.autograd.grad((def_x * gd).sum(), [d])
            with torch.no_grad():
                d = (d.detach() - self.ALPHA_U * gdel.sign()).clamp(-self.RHO_U, self.RHO_U)
        self._freeze(model, False)
        return d.detach()

    def generate(self, X, y, eps, surrogate_fn, budget, regime):
        if isinstance(regime, str) and ":" in regime:
            try:
                self.RHO_A = int(regime.split(":", 1)[1]) / 255.0
            except ValueError:
                pass
        self.RHO_U = float(eps)                  # rho_u = the threat model's budget (--pgd-radius 8)
        dev = device()
        g = torch.Generator(device=dev); g.manual_seed(self.seed)
        Xt = torch.as_tensor(np.asarray(X), dtype=torch.float32, device=dev)
        yt = torch.as_tensor(np.asarray(y), dtype=torch.int64, device=dev)
        n = Xt.shape[0]
        lev = torch.zeros(Xt.shape, dtype=torch.int8, device=dev)   # def_noise, int8 levels
        model = surrogate_fn().to(memory_format=torch.channels_last)
        opt = torch.optim.SGD(model.parameters(), lr=self.LR, momentum=self.MOMENTUM,
                              weight_decay=self.WEIGHT_DECAY)
        perm, pos = None, n
        n_regen = -(-n // self.BATCH)            # defender calls of the regeneration pass
        t0 = time.time()
        for step in range(self.TRAIN_STEPS):
            # budget guard (does not fire at the measured speed): stop source-model training
            # while the regeneration pass (n_regen defender calls, each cheaper than one
            # training step) still fits, with one step and 60 s to spare
            if step > 0 and budget.seconds_left() < (n_regen + 1) * (time.time() - t0) / step + 60.0:
                print(f"REM: budget guard -- source-model training stopped at step {step}", flush=True)
                break
            lr = self.LR * (self.LR_DECAY_RATE ** (step // self.LR_DECAY_FREQ))
            for gr in opt.param_groups:
                gr["lr"] = lr
            if pos + self.BATCH > n:                 # shuffled, drop_last loader
                perm, pos = torch.randperm(n, device=dev, generator=g), 0
            idx = perm[pos:pos + self.BATCH]; pos += self.BATCH
            xb, yb = Xt[idx], yt[idx]
            delta = self._defend(model, xb, yb, g)
            lev[idx] = (delta * 255).round().to(torch.int8)
            def_x = self._trans(xb + lev[idx].float() / 255.0, g).clamp(0.0, 1.0)
            adv = self._pgd_attack(model, def_x, yb, g)
            model.train()
            loss = torch.nn.functional.cross_entropy(self._f(model, adv), yb)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            if (step + 1) % 250 == 0:
                print(f"REM: step {step + 1}/{self.TRAIN_STEPS} loss {loss.item():.3f} "
                      f"{time.time() - t0:.0f} s", flush=True)
        # regenerate_def_noise with the final model over EVERY sample (the reference's pass
        # iterates its shuffled drop_last loader and leaves N mod BATCH samples with their
        # training-time noise; here the last partial batch is regenerated too)
        perm = torch.randperm(n, device=dev, generator=g)
        t1 = time.time()
        for i in range(0, n, self.BATCH):
            if i > 0 and budget.seconds_left() < 1.5 * (time.time() - t1) / (i // self.BATCH) + 30.0:
                print(f"REM: budget guard -- regeneration stopped after {i} of {n} samples "
                      "(the rest keep their training-time noise)", flush=True)
                break
            idx = perm[i:i + self.BATCH]
            lev[idx] = (self._defend(model, Xt[idx], yt[idx], g) * 255).round().to(torch.int8)
        print(f"REM: {self.TRAIN_STEPS} source-model steps + regeneration, "
              f"{time.time() - t0:.0f} s", flush=True)
        return (lev.float() / 255.0).cpu().numpy()
'''}]
