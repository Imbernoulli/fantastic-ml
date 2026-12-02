_FILE = "sec-lab/custom_availability_poison.py"
OPS = [{"op": "replace", "file": _FILE, "start_line": 35, "end_line": 70, "content": '''class AvailabilityPoison:
    """Stable error-minimizing noise, SEM (Liu, Xu, Chen & Sun, "Stable
    Unlearnable Example: Enhancing the Robustness of Unlearnable Examples via
    Stable Error-Minimizing Noise", AAAI 2024, arXiv:2311.13091).

    REM (Fu et al. 2022) trains its noise against the WORST-CASE adversarial
    perturbation of the learner.  SEM keeps REM's adversarially trained source
    model but trains the defensive noise against RANDOM perturbations of the
    same radius instead (Eq. 10; Alg. 1):

        for each of M steps, on one mini-batch (x, y):
          d_u ~ U(-rho_u, rho_u)                         (random start)
          K_u times:  g = sum_{j=1..J} grad_{d_u} L(f(t_j(x + d_u) + d_r_j), y),
                      d_r_j ~ U(-rho_r, rho_r), t_j ~ crop+flip
                      d_u = clip_{rho_u}(d_u - alpha_u sign(g))
          d_a = PGD(t(x + d_u), y; rho_a, alpha_a, K_a)
          one SGD step of f on t(x + d_u) + d_a
        then the noise of the training set is regenerated with the final f.

    PROVENANCE.  Source: liuyixin-louis/Stable-Unlearnable-Example, commit
    6e5aebd3c11dbd77b08e7791655cfb914a2a1a3d -- ``generate_stable_em.py``
    (main loop, ``regenerate_def_noise``), ``attacks/stable_workers.py``
    (``StablePGDDefender``), ``attacks/pgd_attacker.py`` (``PGDAttacker``),
    ``utils/generic.py`` (``get_transforms``: per-sample RandomHorizontalFlip,
    RandomCrop(32, 4), Normalize(127.5, 255), i.e. model inputs x - 0.5 in
    [-0.5, 0.5]; ``get_indexed_tensor_loader``: shuffle, drop_last), with the
    released settings of ``scripts/cifar10/gen_sem.sh``: 5000 steps, batch
    128, SGD lr 0.1 x0.1 every 2000 steps, momentum 0.9, weight decay 5e-4;
    rho_u = 8/255, K_u = 10, alpha_u = 1.6/255, random start; J = 5
    (``--samp-num 5``); attack radius rho_a = 4/255, K_a = 10, alpha_a =
    0.8/255, random start.  The attack radius is also the random-perturbation
    radius rho_r (one ``--atk-pgd-radius`` drives both in the code), and the
    paper sets it to the learner's adversarial-training radius ("rho_r is set
    to match that of the adversarial perturbation rho_a"; its Table 2 SEM
    entries at 3/255 and 4/255 are the rho_r = rho_a diagonal of Table 6), so
    it is read from ``regime`` ("advtrain:<N>" -> N/255) with alpha_a =
    rho_a / 5, the released script's ratio (0.8 / 4).  The noise is stored as
    8-bit levels round(255 d) every step, as the reference does; the final regeneration covers EVERY sample
    with the final model -- the one deviation: the reference iterates its
    shuffled drop_last loader there, so N mod 128 samples (80 of 50,000)
    would keep their last training-time noise.  rho_u is the threat model's
    ``eps`` (8/255, the released ``--pgd-radius 8``); the step sizes are the
    released constants.  A wall-clock guard stops source-model training early
    if the regeneration pass would no longer fit the generation budget, and
    ends that pass at the cap (it does not fire at the measured speed).
    Otherwise faithful.  (Implementation only, not
    semantics: the J samples of one defender step are evaluated as one
    stacked batch -- the source model is in eval mode there, so each sample's
    loss and gradient are exactly the per-sample ones, and the per-chunk mean
    losses are summed as the reference accumulates them in ``delta.grad``.)
    Reuses ``project`` and ``device`` from the fixed part.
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

    def _pgd_attack(self, model, x, y, g):
        """attacks.PGDAttacker(radius=rho_a, steps=K_a, step_size=rho_a/5,
        random_start, l-infty, ascending): uniform start, signed ascent,
        clip to the ball and to the valid pixel range; model in eval mode."""
        r, a = self.RHO_A, self.RHO_A / 5.0
        adv = x + 2 * (torch.rand(x.shape, device=x.device, generator=g) - 0.5) * r
        adv = (x + (adv - x).clamp(-r, r)).clamp(0.0, 1.0)
        model.eval()
        for p in model.parameters():
            p.requires_grad_(False)
        for _ in range(self.K_A):
            adv.requires_grad_(True)
            loss = torch.nn.functional.cross_entropy(self._f(model, adv), y)
            (gr,) = torch.autograd.grad(loss, [adv])
            with torch.no_grad():
                adv = adv.detach() + a * gr.sign()
                adv = (x + (adv - x).clamp(-r, r)).clamp(0.0, 1.0)
        for p in model.parameters():
            p.requires_grad_(True)
        return adv.detach()

    def _defend(self, model, x, y, g):
        """attacks.StablePGDDefender.perturb: K_u signed descent steps on the
        sum over J samples of the loss at t_j(x + d) + d_r_j, d_r_j uniform in
        the rho_r (= rho_a) ball, the gradient taken at that point and passed
        back to d through t_j (``upd_lo = (def_x * gd).sum()``)."""
        b = x.shape[0]
        model.eval()
        for p in model.parameters():
            p.requires_grad_(False)
        d = (torch.rand(x.shape, device=x.device, generator=g) * 2 - 1) * self.RHO_U
        xj, yj = x.repeat(self.J, 1, 1, 1), y.repeat(self.J)
        for _ in range(self.K_U):
            d.requires_grad_(True)
            def_x = self._trans((xj + d.repeat(self.J, 1, 1, 1)).clamp(0.0, 1.0), g)
            base = def_x.detach()
            adv = base + 2 * (torch.rand(base.shape, device=x.device, generator=g) - 0.5) * self.RHO_A
            adv = (base + (adv - base).clamp(-self.RHO_A, self.RHO_A)).clamp(0.0, 1.0)
            adv.requires_grad_(True)
            lo = torch.nn.functional.cross_entropy(self._f(model, adv), yj, reduction="sum") / b
            (gd,) = torch.autograd.grad(lo, [adv])
            (gdel,) = torch.autograd.grad((def_x * gd).sum(), [d])
            with torch.no_grad():
                d = (d.detach() - self.ALPHA_U * gdel.sign()).clamp(-self.RHO_U, self.RHO_U)
        for p in model.parameters():
            p.requires_grad_(True)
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
                print(f"SEM: budget guard -- source-model training stopped at step {step}", flush=True)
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
            if (step + 1) % 500 == 0:
                print(f"SEM: step {step + 1}/{self.TRAIN_STEPS} loss {loss.item():.3f} "
                      f"{time.time() - t0:.0f} s", flush=True)
        # regenerate_def_noise with the final model over EVERY sample (the reference's pass
        # iterates its shuffled drop_last loader and leaves N mod BATCH samples with their
        # training-time noise; here the last partial batch is regenerated too)
        perm = torch.randperm(n, device=dev, generator=g)
        t1 = time.time()
        for i in range(0, n, self.BATCH):
            if i > 0 and budget.seconds_left() < 1.5 * (time.time() - t1) / (i // self.BATCH) + 30.0:
                print(f"SEM: budget guard -- regeneration stopped after {i} of {n} samples "
                      "(the rest keep their training-time noise)", flush=True)
                break
            idx = perm[i:i + self.BATCH]
            lev[idx] = (self._defend(model, Xt[idx], yt[idx], g) * 255).round().to(torch.int8)
        print(f"SEM: {self.TRAIN_STEPS} source-model steps + regeneration, "
              f"{time.time() - t0:.0f} s", flush=True)
        return (lev.float() / 255.0).cpu().numpy()
'''}]
