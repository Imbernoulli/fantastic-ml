"""CNA + OT -- Contrastive Noise Alignment initialised from minibatch OT (Beyond Random Couplings:
Contrastive Noise Alignment in Generative Flows, arXiv:2609.18488, 2026).

Paper port (no code released), Alg. 1 and App. B.4 / Tab. 8:
* initial coupling pi_init = minibatch exact OT (the "CNA + OT" variant, the paper's strongest at
  few steps; the same coupling as ``ot-cfm``: exact assignment under squared Euclidean cost, pairs
  resampled from the plan);
* the paired noise batch Z is then optimised for N_opt = 4 steps of Adam (lr 0.02, default betas
  (0.9, 0.999), eps 1e-8, fresh state per batch) on
  L_CNA = InfoNCE(Z_hat, X_hat, tau) + beta * L_entropy + lambda * L_norm, with
  Z_hat, X_hat the L2-normalised flattened noise / data, InfoNCE = cross-entropy of the [B, B]
  logits Z_hat X_hat^T / tau against the diagonal, L_entropy = mean_i log sum_{j != i}
  exp(z_hat_i . z_hat_j / gamma), L_norm = mean_i ||z_i||^2; tau = gamma = 0.01, beta = 2 (the
  value of the paper's reported few-step results, Sec. 5.1), lambda = 0.001 (Tab. 8);
* the flow-matching step trains on the optimised pairs (z*, x) with the linear path and target
  x - z* (Alg. 1 line 14); sampling starts from N(0, I) (the optimised prior stays approximately
  Gaussian, App. C.2).
Written with the general path API (``batch`` builds the optimised pairs and their linear-path
batch); the inner optimisation uses torch.autograd.grad on the noise tensor only. Same hyperparameters on both datasets (Tab. 8 lists
beta ranges, lambda 0.001 on CIFAR-10).
"""
_FILE = "flow-matching-gen100/gen100_fm_probability_path.py"
_CONTENT = '''class ProbabilityPath:
    """CNA + OT (2026): minibatch-OT pairs, then 4 Adam steps on the noise under InfoNCE alignment
    with angular-entropy and norm regularisers (tau = gamma = 0.01, beta = 2, lambda = 1e-3)."""

    STEPS = 4
    LR = 0.02
    TAU = 0.01
    GAMMA = 0.01
    BETA = 2.0
    LAMBDA = 0.001

    def align(self, z, target):
        batch = z.shape[0]
        first = torch.zeros_like(z)
        second = torch.zeros_like(z)
        labels = torch.arange(batch, device=z.device)
        diagonal = torch.eye(batch, device=z.device)
        for step in range(self.STEPS):
            with torch.enable_grad():
                leaf = z.detach().requires_grad_(True)
                flat = leaf.reshape(batch, -1)
                unit = F.normalize(flat, dim=1)
                align = F.cross_entropy(unit @ target.T / self.TAU, labels)
                similarity = unit @ unit.T / self.GAMMA - 1e9 * diagonal
                entropy = torch.logsumexp(similarity, dim=1).mean()
                norm = (flat ** 2).sum(dim=1).mean()
                loss = align + self.BETA * entropy + self.LAMBDA * norm
                grad = torch.autograd.grad(loss, leaf)[0]
            first = 0.9 * first + 0.1 * grad
            second = 0.999 * second + 0.001 * grad * grad
            first_hat = first / (1.0 - 0.9 ** (step + 1))
            second_hat = second / (1.0 - 0.999 ** (step + 1))
            z = z - self.LR * first_hat / (torch.sqrt(second_hat) + 1e-8)
        return z.detach()

    def batch(self, x0, x1, u, generator, info, state):
        batch = x0.shape[0]
        cost = torch.cdist(x0.reshape(batch, -1), x1.reshape(batch, -1)) ** 2
        match = solve_assignment(cost)
        rows = torch.randint(0, batch, (batch,), generator=generator).to(x0.device)
        data = x1[match[rows]]
        z = self.align(x0[rows], F.normalize(data.reshape(batch, -1), dim=1))
        view = (batch,) + (1,) * (x0.ndim - 1)
        x_t = (1.0 - u.view(view)) * z + u.view(view) * data
        return {"x_t": x_t, "t": u, "target": data - z}
'''
OPS = [{"op": "replace", "file": _FILE, "start_line": 86, "end_line": 98, "content": _CONTENT}]
