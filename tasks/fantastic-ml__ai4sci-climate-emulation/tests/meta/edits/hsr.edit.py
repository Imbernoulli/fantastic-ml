"""Heteroskedastic Regression (HSR) baseline for ai4sci-climate-emulation.

Faithful to the ClimSim reference HSR, Yu et al. NeurIPS 2023 D&B,
`baseline_models/HSR/training/hsr.py` + `hpo.py` (final config):
  - TWO SEPARATE MLPs: a mean network and a log-precision network, each
    hidden_dims=1024, layers=4, dropout=0, block = Linear -> LayerNorm ->
    Dropout -> ReLU, with a linear output layer.
  - Gaussian NLL with precision tau = exp(logprec):
        loss = mean[ tau * (y - mu)^2 - logprec ]
    (i.e. -2x Gaussian log-likelihood up to a constant), clipped to +-1e5.
  - MSE warm-up for the first 1/3 of training epochs (reference: epochs/3),
    then switch to the NLL. Here epochs come from the task budget (NUM_EPOCHS).
  - Inference returns only the mean (ClimSim reports metrics on the mean).

Training recipe of the reference final configuration (hpo.py train_params,
hsr.py trainer), through the trainer's hooks: Adam lr 7e-5 with per-network L2
weight decay from gamma 0.022 (rho = 1 - gamma; alpha = (1-rho)/rho*gamma on the mean
network, beta = (1-rho)/rho*(1-gamma) on the log-precision network), batch 16384, no
learning-rate schedule, no gradient clipping (the loss itself is clipped to +-1e5 before
backward, as in the reference); 12 reference epochs truncated to the task's 5 (MSE
warm-up for the first 1/3, i.e. 2 of 5). The loss is the model's loss() (also the
validation loss used for model selection).
I/O adapted to this task's 556-dim input / 368-dim output.

Reference: Yu et al., "ClimSim..." (NeurIPS 2023 D&B), HSR baseline;
Nix & Weigend (1994), heteroskedastic NN.
"""

_FILE = "ClimSim/custom_emulator.py"

_CONTENT = """\
class _HSRNet(nn.Module):
    \"\"\"One MLP head: `layers` x (Linear -> LayerNorm -> Dropout -> ReLU) + Linear.\"\"\"
    def __init__(self, in_dim, out_dim, hidden=1024, layers=4, dropout=0.0):
        super().__init__()
        blocks = []
        prev = in_dim
        for _ in range(layers):
            blocks += [nn.Linear(prev, hidden), nn.LayerNorm(hidden), nn.Dropout(dropout), nn.ReLU()]
            prev = hidden
        blocks.append(nn.Linear(prev, out_dim))
        self.net = nn.Sequential(*blocks)

    def forward(self, x):
        return self.net(x)


class Custom(nn.Module):
    \"\"\"Heteroskedastic regression: separate mean and log-precision networks.\"\"\"

    def __init__(self, input_dim, output_dim):
        super().__init__()
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.mean = _HSRNet(input_dim, output_dim, hidden=1024, layers=4, dropout=0.0)
        self.logprec = _HSRNet(input_dim, output_dim, hidden=1024, layers=4, dropout=0.0)
        # Epoch tracking for the MSE -> NLL warm-up (reference: first epochs/3).
        self._epoch = 0
        try:
            # reference switches at epoch < epochs/3 (0-indexed) -> ceil MSE epochs
            self._warmup = max(1, math.ceil(int(os.environ.get('NUM_EPOCHS', 30)) / 3))
        except Exception:
            self._warmup = 1
        self._last_mean = None
        self._last_logprec = None

    def train(self, mode=True):
        # The trainer calls model.train() exactly once at the start of each epoch
        # (model.eval() only runs every EVAL_INTERVAL epochs, so a False->True edge
        # is unreliable). Count every train(True) call as one epoch.
        if mode:
            self._epoch += 1
        return super().train(mode)

    def forward(self, x):
        mu = self.mean(x)
        logprec = torch.clamp(self.logprec(x), min=-10.0, max=10.0)
        self._last_mean = mu
        self._last_logprec = logprec
        return mu  # inference / metrics use the mean

    def hsr_loss(self, mu, logprec, target):
        if self._epoch <= self._warmup:           # MSE warm-up (first 1/3)
            return ((target - mu) ** 2).mean()
        prec = torch.exp(logprec)                 # tau
        nll = (prec * (target - mu) ** 2 - logprec).mean()
        return torch.clamp(nll, min=-1e5, max=1e5)


# ---- reference training recipe (hsr.py trainer, hpo.py final config) ----
def _hsr_loss_hook(self, pred, target):
    if self._last_logprec is not None and self._last_mean is pred:
        return self.hsr_loss(self._last_mean, self._last_logprec, target)
    return ((target - pred) ** 2).mean()


def _hsr_configure_optimizers(self, steps_per_epoch, num_epochs):
    gamma = 0.022
    rho = 1 - gamma
    alpha = (1 - rho) / rho * gamma          # L2 on the mean network
    beta = (1 - rho) / rho * (1 - gamma)     # L2 on the log-precision network
    return torch.optim.Adam([{'params': self.mean.parameters(), 'lr': 7e-5, 'weight_decay': alpha},
                             {'params': self.logprec.parameters(), 'lr': 7e-5, 'weight_decay': beta}])


def _hsr_training_step(self, x, y, optimizer, step):
    optimizer.zero_grad(set_to_none=True)
    loss = self.loss(self(x), y)
    loss.backward()
    optimizer.step()
    return loss.detach()


Custom.loss = _hsr_loss_hook
Custom.configure_optimizers = _hsr_configure_optimizers
Custom.training_step = _hsr_training_step
"""

OPS = [
    # the CONFIG_OVERRIDES op first: ops apply in order and the class op changes the line count
    {
        "op": "replace",
        "file": _FILE,
        "start_line": 183,
        "end_line": 185,
        "content": ("    # CONFIG_OVERRIDES: override training settings for your method. Keys:\n"
                    "    # learning_rate, weight_decay, patience, batch_size, input_set.\n"
                    "    CONFIG_OVERRIDES = {'batch_size': 16384}\n"),
    },
    {
        "op": "replace",
        "file": _FILE,
        "start_line": 86,
        "end_line": 118,
        "content": _CONTENT,
    },
]
