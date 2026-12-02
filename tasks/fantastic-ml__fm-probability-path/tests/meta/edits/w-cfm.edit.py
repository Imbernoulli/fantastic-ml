"""W-CFM -- Weighted Conditional Flow Matching (Calvo-Ordonez, Meunier, Cartea, Reisinger, Gal &
Hernandez-Lobato, NeurIPS 2025, arXiv:2507.22270).

Paper port (no official code is released): eq. (7) with the paper's high-dimensional choices
(Sec. 3.2.1 and Sec. 5.3) -- independent pairs (x0, x1), the linear path x_t = (1 - t) x0 + t x1
with target x1 - x0, and every pair's loss weighted by the entropic-OT Gibbs kernel
w = exp(-c(x0, x1) / eps) with the Euclidean cost c(x, y) = ||x - y|| and the naive
f_eps = g_eps = 1; eps = 5, the value the paper uses for CIFAR-10 (Sec. 5.3).  The paper
reports no ImageNet-32 eps; its selection rule (relative variance of the empirical tilts,
App. D) gives curves for ImageNet-32 within 7 % of CIFAR-10's at every eps (both d = 3072;
RV_mu = 0.0178 vs 0.0168 at eps = 5), so the same eps = 5 is used.  The per-pair weights go
through the coupling's optional third output (the fixed loss is mean_b w_b * mse_b).

Deviation (numerical, constant factor only): eq. (7) leaves the weights unnormalised ("up to
constant factors", Prop. 1). At these scales ||x0 - x1|| ~ 62, so exp(-c / 5) ~ 4e-6 and the
weighted gradients fall to the order of Adam's epsilon (1e-8): a pilot with raw weights did not
train (U-ViT, CIFAR-10, 40k steps: Euler-8 FID 268 vs 54 for the independent coupling). The
weights are therefore multiplied by ONE fixed constant, exp(C0 / eps) with C0 = 61.6, the median
||x0 - x1|| over 20,000 CIFAR-10 training images paired with independent N(0, I) noise (ImageNet
32x32: 62.2) -- the paper's weighting up to a constant, as Prop. 1 allows.
"""
_FILE = "flow-matching-gen100/gen100_fm_probability_path.py"
_CONTENT = '''class ProbabilityPath:
    """W-CFM (Calvo-Ordonez et al., NeurIPS 2025): independent pairs weighted by the Gibbs
    kernel exp(-||x0 - x1|| / eps), eps = 5, linear path."""

    EPS = 5.0
    C0 = 61.6

    def couple(self, x0, x1, generator):
        index = torch.arange(x0.shape[0], device=x0.device)
        cost = torch.linalg.vector_norm((x0 - x1).reshape(x0.shape[0], -1), dim=1)
        # Gibbs weights exp(-c / eps) times the fixed constant exp(C0 / eps)
        weights = torch.exp(-(cost - self.C0) / self.EPS)
        return index, index, weights.float()

    def sample(self, x0, x1, t, generator):
        view = (t.shape[0],) + (1,) * (x0.ndim - 1)
        weight = t.view(view)
        x_t = (1.0 - weight) * x0 + weight * x1
        dx_t = x1 - x0
        return x_t, dx_t
'''
OPS = [{"op": "replace", "file": _FILE, "start_line": 86, "end_line": 98, "content": _CONTENT}]
