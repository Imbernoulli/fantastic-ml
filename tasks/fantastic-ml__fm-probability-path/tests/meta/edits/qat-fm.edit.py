"""QAT-FM -- Quantile AlignTree coupling (Lin, Li, Hu, He & Meng, "Beyond Straightness: Non-Crossing
Flow Matching via Quantile AlignTree Coupling", arXiv:2609.03443, 2026).

Paper port (no code released), Sec. 3 and App. B.1 / B.3 / C.2:
* tree samples: every training image and its horizontal flip (App. C.2: 100,000 on CIFAR-10);
* representation (App. B.3, Alg. 4): patch-wise Hadamard pooling with patch size p = 4 (the
  constant-direction coefficient of each p x p patch per channel, i.e. patch sum / p), then the PCA
  rotation of that d' = 192-dim pooled representation estimated WITHOUT mean shift (eigenvectors of
  the second-moment matrix), keeping the leading k = 32 coordinates;
* tree (Alg. 1): split on the coordinate of maximum empirical variance at the empirical mean,
  recursing until a node holds one sample; the source-side bounds follow the quantile-aligned
  thresholds Phi^-1(Phi(a) + q (Phi(b) - Phi(a))) (eq. 5) -- stored as Phi-space bounds per sample;
* training pairs (Alg. 2 / 5): the fixed loader draws an image uniformly (a uniform leaf, flip
  included); its noise draws each of the k leading pooled-PCA coordinates from the truncated
  standard normal of its leaf (inverse CDF), the remaining pooled coordinates and all
  high-frequency Hadamard coefficients stay independent N(0, 1) (taken from the loop's Gaussian
  draw, rotated: the marginal stays exactly N(0, I)); linear path, target x1 - x0 (eq. 7).
Written with the general path API: ``setup`` builds the tree once from the training images (state:
the Phi-space bounds of every image's two flips, [N, 2, 2, k], and the k x d' rotation), ``batch``
draws each image's aligned noise from its leaf (by the batch's image indices and flip flags).

Notes: (1) the paper's ImageNet-32 experiment is class-conditional (Conditional QAT); the task is
unconditional, so its unconditional QAT with the CIFAR-10 configuration (p = 4, k = 32) is used on
both datasets. (2) A node whose samples cannot be separated at the mean (duplicates) is kept as a
leaf with several samples (Alg. 1 would not terminate); the tree depth is capped at 64 levels.
(3) Inverse-CDF draws are clamped to [1e-7, 1 - 1e-7].
"""
_FILE = "flow-matching-gen100/gen100_fm_probability_path.py"
_CONTENT = '''class ProbabilityPath:
    """QAT-FM (Lin et al., 2026): quantile-aligned tree over pooled-PCA image coordinates
    (p = 4, k = 32, max-variance / mean splits), noise drawn from each image's aligned region."""

    PATCH = 4
    KEEP = 32
    CHUNK = 8192
    MAX_LEVELS = 64

    def pool(self, x):
        b, c, h, w = x.shape
        p = self.PATCH
        return x.reshape(b, c, h // p, p, w // p, p).sum(dim=(3, 5)).reshape(b, -1) / p

    def setup(self, images, generator, device):
        count = images.shape[0]
        p = self.PATCH
        width = images.shape[3] * (images.shape[1] // p) * (images.shape[2] // p)
        pooled = torch.zeros((2 * count, width), device=device)
        for start in range(0, count, self.CHUNK):
            x = images[start:start + self.CHUNK].to(device).permute(0, 3, 1, 2).float() / 127.5 - 1.0
            stop = start + x.shape[0]
            pooled[2 * start:2 * stop:2] = self.pool(x)
            pooled[2 * start + 1:2 * stop:2] = self.pool(torch.flip(x, dims=(3,)))
        moment = (pooled.double().T @ pooled.double()) / pooled.shape[0]
        values, vectors = torch.linalg.eigh(moment)
        rotation = torch.flip(vectors, dims=(1,))[:, :self.KEEP].T.float()
        z = (pooled @ rotation.T).double()
        total = z.shape[0]
        low = torch.zeros((total, self.KEEP), dtype=torch.float64, device=device)
        high = torch.ones((total, self.KEEP), dtype=torch.float64, device=device)
        node = torch.zeros(total, dtype=torch.long, device=device)
        done = torch.zeros(total, dtype=torch.bool, device=device)
        level = 0
        while level < self.MAX_LEVELS and not bool(done.all()):
            active = torch.where(~done)[0]
            ids, inverse = torch.unique(node[active], return_inverse=True)
            nodes = ids.shape[0]
            values_a = z[active]
            counts = torch.bincount(inverse, minlength=nodes).double()
            first = torch.zeros((nodes, self.KEEP), dtype=torch.float64, device=device).index_add_(0, inverse, values_a)
            second = torch.zeros((nodes, self.KEEP), dtype=torch.float64, device=device).index_add_(0, inverse, values_a ** 2)
            mean = first / counts.view(-1, 1)
            var = second / counts.view(-1, 1) - mean ** 2
            axis = var.argmax(dim=1)
            threshold = mean.gather(1, axis.view(-1, 1)).view(-1)
            axis_s = axis[inverse]
            left = values_a.gather(1, axis_s.view(-1, 1)).view(-1) <= threshold[inverse]
            lefts = torch.bincount(inverse[left], minlength=nodes).double()
            split = (counts > 1) & (lefts > 0) & (lefts < counts)
            split_s = split[inverse]
            q = (lefts / counts)[inverse]
            low_a = low[active].gather(1, axis_s.view(-1, 1)).view(-1)
            high_a = high[active].gather(1, axis_s.view(-1, 1)).view(-1)
            cut = low_a + q * (high_a - low_a)
            rows = active[split_s]
            cols = axis_s[split_s]
            low[rows, cols] = torch.where(left[split_s], low_a[split_s], cut[split_s])
            high[rows, cols] = torch.where(left[split_s], cut[split_s], high_a[split_s])
            node[active] = inverse * 2 + (~left).long()
            done[active[~split_s]] = True
            level += 1
        bounds = torch.stack([low.float(), high.float()], dim=1).reshape(count, 2, 2, self.KEEP)
        return {"bounds": bounds, "rotation": rotation}

    def batch(self, x0, x1, u, generator, info, state):
        b, c, h, w = x0.shape
        p = self.PATCH
        picked = state["bounds"][info["indices"], info["flips"].long()]
        draw = torch.rand((b, self.KEEP), generator=generator).to(x0.device)
        level = torch.clamp(picked[:, 0] + (picked[:, 1] - picked[:, 0]) * draw, 1e-7, 1.0 - 1e-7)
        target = torch.special.ndtri(level)
        rotation = state["rotation"]
        current = self.pool(x0) @ rotation.T
        delta = ((target - current) @ rotation).reshape(b, c, h // p, 1, w // p, 1)
        z = x0 + (delta * torch.ones((1, 1, 1, p, 1, p), device=x0.device) / p).reshape(b, c, h, w)
        view = (b,) + (1,) * (x0.ndim - 1)
        x_t = (1.0 - u.view(view)) * z + u.view(view) * x1
        return {"x_t": x_t, "t": u, "target": x1 - z}
'''
OPS = [{"op": "replace", "file": _FILE, "start_line": 86, "end_line": 98, "content": _CONTENT}]
