"""CNN baseline for ai4sci-climate-emulation.

Faithful to the ClimSim reference CNN (1D ResNet), Yu et al. NeurIPS 2023 D&B,
`baseline_models/CNN/training/hpo_train.py` (`CNNHyperModel.build`):
  - vertical levels (60) are the spatial axis; variables are channels
    (profile vars are channels; single-level scalars are broadcast over levels)
  - 12 residual blocks, 406 channels, kernel 3, padding "same", NO normalization
    (hp_norm=False), dropout 0.175
  - block = Conv1D -> ReLU -> Dropout -> Conv1D -> ReLU -> Dropout, with a 1x1
    Conv on the residual path, then add
  - pre-output ELU; output split into a linear head (vertically-resolved
    tendencies) and a ReLU head (non-negative scalar outputs)

Training recipe of the reference (hpo_train.py:144-232, 294-296), through the
trainer's hooks: Adam (Keras defaults, epsilon 1e-7), the reference's cyclical
learning rate (tfa CyclicalLearningRate, 1e-4 -> 1e-3, scale_fn 1/2^(x-1), scale_mode
cycle, step_size = 2 * (10091520 // hp_depth) steps, the reference's literal value, so
the rate rises linearly from 1e-4 over the run), loss mean_absolute_error
(`mae_adjusted` = 120/128 x profile MAE + 8/128 x scalar MAE, i.e. the plain mean
absolute error over all outputs; here over the task's 368), batch 512, no gradient
clipping (Keras default); 15 reference epochs truncated to the task's 5.

I/O is adapted to this task's 556-dim input (9 profile x 60 + 16 scalar) and
368-dim output (6 profile x 60 + 8 scalar). Remaining deviations: the scalar head is
linear (the task's targets are z-normalised and straddle zero); PyTorch default
initialisation instead of Keras glorot-uniform; Keras applies epsilon to the
bias-corrected denominator slightly differently from torch.optim.Adam.

Reference: Yu et al., "ClimSim: A large multi-scale dataset for hybrid
physics-ML climate emulation" (NeurIPS 2023 Datasets & Benchmarks).
"""

_FILE = "ClimSim/custom_emulator.py"

_CONTENT = """\
class _CNNResBlock(nn.Module):
    \"\"\"ClimSim CNN residual block: Conv-ReLU-Drop-Conv-ReLU-Drop + 1x1 skip.

    No normalization (reference hp_norm=False).\"\"\"
    def __init__(self, channels, kernel=3, dropout=0.175):
        super().__init__()
        pad = kernel // 2
        self.conv1 = nn.Conv1d(channels, channels, kernel, padding=pad)
        self.conv2 = nn.Conv1d(channels, channels, kernel, padding=pad)
        self.skip = nn.Conv1d(channels, channels, 1)
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        h = self.drop(F.relu(self.conv1(x)))
        h = self.drop(F.relu(self.conv2(h)))
        return h + self.skip(x)


class Custom(nn.Module):
    \"\"\"1D ResNet CNN over vertical profiles (ClimSim reference: 12 blocks, 406 ch).\"\"\"

    N_LEVELS = 60
    N_PROFILE_IN = 9
    N_PROFILE_OUT = 6
    N_SCALAR_OUT = 8
    CHANNELS = 406
    N_BLOCKS = 12
    KERNEL = 3
    DROPOUT = 0.175

    def __init__(self, input_dim, output_dim):
        super().__init__()
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.n_scalar_in = input_dim - self.N_PROFILE_IN * self.N_LEVELS  # 16
        in_ch = self.N_PROFILE_IN + self.n_scalar_in                      # 25 channels

        self.input_conv = nn.Conv1d(in_ch, self.CHANNELS, self.KERNEL, padding=self.KERNEL // 2)
        self.blocks = nn.ModuleList(
            [_CNNResBlock(self.CHANNELS, self.KERNEL, self.DROPOUT) for _ in range(self.N_BLOCKS)]
        )
        # Pre-output ELU projection, then split heads.
        self.out_conv = nn.Conv1d(self.CHANNELS, self.CHANNELS, 1)
        self.ml_head = nn.Conv1d(self.CHANNELS, self.N_PROFILE_OUT, 1)       # linear
        self.sl_head = nn.Sequential(                                        # non-negative scalars
            nn.AdaptiveAvgPool1d(1), nn.Flatten(),
            nn.Linear(self.CHANNELS, self.N_SCALAR_OUT),
        )

    def forward(self, x):
        B = x.shape[0]
        ml = x[:, :self.N_PROFILE_IN * self.N_LEVELS].reshape(B, self.N_PROFILE_IN, self.N_LEVELS)
        sl = x[:, self.N_PROFILE_IN * self.N_LEVELS:].unsqueeze(2).expand(-1, -1, self.N_LEVELS)
        h = torch.cat([ml, sl], dim=1)                  # [B, 25, 60]
        h = F.relu(self.input_conv(h))
        for blk in self.blocks:
            h = blk(h)
        h = F.elu(self.out_conv(h))                     # pre-output ELU
        ml_out = self.ml_head(h).reshape(B, -1)         # [B, 360], linear
        # NOTE: outputs are z-normalized (straddle zero) -> scalar head stays linear.
        sl_out = self.sl_head(h)                         # [B, 8]
        return torch.cat([ml_out, sl_out], dim=-1)

    # ---- reference training recipe (hpo_train.py) ----
    def loss(self, pred, target):
        return F.l1_loss(pred, target)                   # mae_adjusted = mean |error|

    def configure_optimizers(self, steps_per_epoch, num_epochs):
        opt = torch.optim.Adam(self.parameters(), lr=1.0, eps=1e-7)
        init_lr, max_lr, step_size = 1e-4, 1e-3, 2 * (10091520 // 12)

        def clr(step):                                   # tfa CyclicalLearningRate
            cycle = math.floor(1 + step / (2 * step_size))
            x = abs(step / step_size - 2 * cycle + 1)
            return init_lr + (max_lr - init_lr) * max(0.0, 1 - x) / (2.0 ** (cycle - 1))
        return {'optimizer': opt, 'interval': 'step',
                'scheduler': torch.optim.lr_scheduler.LambdaLR(opt, clr)}

    def training_step(self, x, y, optimizer, step):      # no gradient clipping
        optimizer.zero_grad(set_to_none=True)
        loss = self.loss(self(x), y)
        loss.backward()
        optimizer.step()
        return loss.detach()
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
                    "    CONFIG_OVERRIDES = {'batch_size': 512}\n"),
    },
    {
        "op": "replace",
        "file": _FILE,
        "start_line": 86,
        "end_line": 118,
        "content": _CONTENT,
    },
]
