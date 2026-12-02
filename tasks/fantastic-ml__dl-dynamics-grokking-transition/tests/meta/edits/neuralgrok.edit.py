"""`neuralgrok` baseline: NeuralGrok, a meta-learned gradient transformation.

Zhou, Fan, Jaggi, Fu, *NeuralGrok: Accelerate Grokking by Neural Gradient
Transformation* (arXiv:2504.17243). Ported from `Blackzxy/NeuralOptGrok@a7490be`
(branch `neuralgrad`): `src/model.py::NeuralAmplifier`, `src/train.py::train`,
`transform_grads`, `trans_module_weights`, `amp_update`, and the paper's 2-layer-decoder
command (`script/neuralgrok/task1.sh`: `--lr 1e-3 --weight_decay 1e-3
--neural_hidden_dims 128,128 --inner_loop_steps 4`).
* An amplifier MLP (1 -> 128 -> 128 -> 1, ReLU, softmax over the entries of each
  parameter tensor) maps each gradient g to c * p(g) * g / ||p(g) * g|| with c = 0.2
  (`NeuralAmplifier` default); the base step then clips the total norm to 1.0 and takes
  Adam(lr 1e-3, weight decay 1e-3, betas (0.9, 0.98)) with the 10-update warm-up.
* The base model trains on D_inner only; D_outer is 1 % of the full dataset at a 50 %
  training split (`get_dataloader(p_train=0.5, p_outer=0.01)`), i.e. 2 % of the training
  set, drawn once with a fixed generator.
* Every 4 steps (`inner_loop_steps`): at the updated parameters, recompute the gradient on
  the step's inner batch, form the simulated update theta' = theta - 1e-3 * amp(g), and
  update the amplifier with Adam(lr 1e-4, weight decay 1e-3, betas (0.9, 0.98)) on the
  D_outer loss at theta' (functional evaluation; `trans_module_weights` swaps the same
  tensors into a model copy). Both extra passes go through the metered trainer.
Deviations: the paper runs only the decoder benchmark; the same constants are used on
the other families, with each family's own loss. On mini-batch families the step's batch
is drawn from the whole training set and the D_outer members are masked out of it (the
paper draws its batches from D_inner); on the MNIST family, whose MSE loss is fixed by
the protocol, the base step trains on the whole batch (D_outer included) and only the
amplifier's simulated step uses D_inner.
Physics-of-LM-4.1 families (mano / depo / brevo; 8L512D Llama decoder, mini-batches):
the amplifier and meta constants unchanged; the base model's optimiser per benchmark
(BASE). Algorithm 1 takes the base model's own optimiser: where BASE is ("adamw", 1.0)
the base step is the benchmark's optimiser (AdamW, betas (0.9, 0.98), decoupled weight
decay 1.0), elsewhere the decoder command's Adam (weight decay 1e-3); Brevo's is chosen
between the two on a validation split. D_outer and its mask act on whole training
sequences. The amplifier
runs on every one of the decoder's 27.3M gradient entries, so the meta step's graph would
hold ~30 GB of amplifier activations; there the amplifier is activation-checkpointed per
tensor (torch.utils.checkpoint: the same function, recomputed in the backward pass), which
leaves the arithmetic unchanged and the other families on the original code path.
"""

_FILE = "Omnigrok/custom_rule.py"

_CONTENT = '''class UpdateRule:
    """NeuralGrok: amplifier-transformed gradients, amplifier meta-trained on D_outer."""

    C_NORM, HIDDEN, T, LR, META_LR, WD = 0.2, (128, 128), 4, 1e-3, 1e-4, 1e-3
    # base optimiser per benchmark: (optimiser, weight decay)
    BASE = {
        "mnist": ("adam", 0.001),
        "modadd-transformer": ("adam", 0.001),
        "modadd-mlp": ("adam", 0.001),
        "modarith-decoder": ("adam", 0.001),
        "mano": ("adamw", 1.0),
        "depo": ("adam", 0.001),
        "brevo": ("adamw", 1.0),
    }

    def __init__(self, model, setting, budget, benchmark, trainer):
        self.benchmark = benchmark
        self.trainer = trainer
        ref = next(model.parameters())
        n = trainer.n_train
        gen = torch.Generator().manual_seed(0)
        perm = torch.randperm(n, generator=gen)
        n_outer = max(1, int(0.02 * n))
        self.outer_idx = perm[:n_outer].to(ref.device)
        self.is_outer = torch.zeros(n, dtype=torch.bool, device=ref.device)
        self.is_outer[self.outer_idx] = True
        layers, prev = [], 1
        for h in self.HIDDEN:
            layers += [torch.nn.Linear(prev, h), torch.nn.ReLU()]
            prev = h
        layers += [torch.nn.Linear(prev, 1), torch.nn.Softmax(dim=0)]
        self.amp_net = torch.nn.Sequential(*layers).to(device=ref.device, dtype=ref.dtype)
        optimiser, wd = self.BASE[benchmark]
        cls = torch.optim.AdamW if optimiser == "adamw" else torch.optim.Adam
        self.opt = cls(model.parameters(), lr=self.LR, weight_decay=wd, betas=(0.9, 0.98))
        self.sched = torch.optim.lr_scheduler.LambdaLR(
            self.opt, lambda update: 1 if update > 10 else update / 10)
        self.meta = torch.optim.Adam(self.amp_net.parameters(), lr=self.META_LR,
                                     weight_decay=self.WD, betas=(0.9, 0.98))
        self.it = 0

    def amp(self, g):
        p = self.amp_net(g)
        return self.C_NORM * p * g / torch.norm(p * g)

    def base_loss(self, outputs, targets, indices):
        return default_loss(self.benchmark, outputs, targets)

    def loss(self, outputs, targets, indices):
        keep = ~self.is_outer[indices]
        return default_loss(self.benchmark, outputs[keep], targets[keep])

    def step(self, model, step_index):
        self.it += 1
        with torch.no_grad():
            for p in model.parameters():
                p.grad = self.amp(p.grad.view(-1, 1)).view(p.shape)
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        self.opt.step()
        self.sched.step()
        if self.it % self.T == 0:
            names = [n for n, _ in model.named_parameters()]
            params = [p for _, p in model.named_parameters()]
            inner = self.trainer.batch_indices
            inner = inner[~self.is_outer[inner]]
            loss_cp = self.trainer.loss_at(inner, loss_fn=self.base_loss)
            grads = torch.autograd.grad(loss_cp, params)
            amp = self.amp
            if self.benchmark in ("mano", "depo", "brevo"):
                amp = lambda g: torch.utils.checkpoint.checkpoint(self.amp, g, use_reentrant=False)
            new = {n: p.detach() - self.LR * amp(g.detach().reshape(-1, 1)).view(p.shape)
                   for n, p, g in zip(names, params, grads)}
            outer = self.trainer.loss_at(self.outer_idx, params=new, loss_fn=self.base_loss)
            self.meta.zero_grad(set_to_none=True)
            outer.backward()
            self.meta.step()
'''

OPS = [{"op": "replace", "file": _FILE, "start_line": 91, "end_line": 106, "content": _CONTENT}]
