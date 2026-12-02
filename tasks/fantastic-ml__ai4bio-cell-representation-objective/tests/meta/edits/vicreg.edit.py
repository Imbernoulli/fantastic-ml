"""vicreg -- VICReg self-supervised objective, scSSL-Bench protocol.

Objective: Bardes, Ponce & LeCun, *VICReg: Variance-Invariance-Covariance
Regularization for Self-Supervised Learning*, ICLR 2022.  Single-cell protocol
and settings: Ovcharenko, Barkmann, Toma, Daunhawer, Vogt, Schelter & Boeva,
*scSSL-Bench: Benchmarking Self-Supervised Learning for Single-Cell Data*,
ICML 2025 (arXiv 2506.10031), whose uni-modal batch-correction benchmark runs
seven generic SSL objectives on one shared encoder; VICReg is its strongest
generic objective on uni-modal batch correction.

PROVENANCE -- faithful, no deviations in the method.
  reference BoevaLab/scSSL-Bench@0694c705aaa26c8c6c5278f0aa1c7406e2f24f1d:
              * `conf/experiment/unimodal_projection_no.yaml` (the uni-modal
                benchmark run): `model.hidden_dim=64`, `max_epochs=100`,
                `data.n_hvgs=4000`, `augmentation=clear_pipeline`,
                `predict_projection=False`, `multimodal=False`
              * `conf/model/vicreg.yaml`: `factor=4`, `reg_lambda=5.0`
                (`models/vicreg_refactor.py` passes it as both the invariance
                and the variance weight; covariance weight 1.0), batch 256
              * `models/model_utils.py::get_backbone_deep` (in -> 128 -> BN ->
                ReLU -> 64 -> BN, dropout 0), `VICRegProjectionHead(64, 64, 256,
                num_layers=2)`
              * `utils/train_utils.py::optimizer_builder`: Adam lr 1e-4, weight
                decay 1e-6, `StepLR(step_size=10, gamma=0.1)` per epoch
              * `trainer.py::train_model`: Lightning `Trainer(max_epochs)`,
                shuffled loader with `drop_last=True`
              * `data/augmentations.py` + `conf/augmentation/clear_pipeline.yaml`:
                mask 20% -> Gaussian noise (sigma 0.2) on 80% -> inner swap 10%
                -> crossover 25% with a random cell, each applied per view with
                probability 0.5
              * `moco/preprocessing_own.py::preprocess_dataset`:
                `normalize_total(1e4)`, `log1p`, `highly_variable_genes(
                n_top_genes=4000, batch_key=<batch>, subset=True)`, no scaling
              * readout `evaluator.py::infer_embedding`: `model.predict` (the
                backbone output) over the dataset in order, batch 256, called on
                the model as `trainer.fit` leaves it (train mode, so batch-norm
                uses minibatch statistics, on the CPU).
            `VICRegLoss` and `VICRegProjectionHead` are lightly 1.5.10 (the
            benchmark's pinned version), copied verbatim below so the image does
            not need lightly's API client; the non-distributed path only.
  loader    `num_workers=0` instead of 14: the augmentations draw from the same
            distributions, in the main process; worker processes only need
            shared memory the trial may not have.  `InnerSwap` edits a view in
            place, and in the reference each epoch's workers start from a fresh
            copy of the dataset, so the in-place edits never accumulate; the
            sample is cloned before augmentation to keep exactly that.
  cells     on the transductive settings the whole dataset is embedded, as the
            benchmark does, and the scored cells are read from it; where the
            scored donors were never seen (`ctx.inductive`) the encoder embeds
            them directly with the training cells' HVG panel.
  seed      the task seed (the driver seeds torch / numpy / random).
"""

_FILE = 'Geneformer/taskrt_cell_representation.py'

_CONTENT = '''import numpy as np
import scipy.sparse as sp
import torch
import torch.nn.functional as F
from sklearn.decomposition import PCA
from torch import nn, rand


# ---- lightly 1.5.10: lightly/loss/vicreg_loss.py (non-distributed path) ----
class VICRegLoss(nn.Module):
    def __init__(self, lambda_param=25.0, mu_param=25.0, nu_param=1.0, eps=0.0001):
        super().__init__()
        self.lambda_param = lambda_param
        self.mu_param = mu_param
        self.nu_param = nu_param
        self.eps = eps

    def forward(self, z_a, z_b):
        assert z_a.shape[0] > 1 and z_b.shape[0] > 1
        assert z_a.shape == z_b.shape
        inv_loss = F.mse_loss(z_a, z_b)
        var_loss = 0.5 * (_variance_loss(z_a, self.eps) + _variance_loss(z_b, self.eps))
        cov_loss = _covariance_loss(z_a) + _covariance_loss(z_b)
        return self.lambda_param * inv_loss + self.mu_param * var_loss + self.nu_param * cov_loss


def _variance_loss(x, eps=0.0001):
    std = torch.sqrt(x.var(dim=0) + eps)
    return torch.mean(F.relu(1.0 - std))


def _covariance_loss(x):
    x = x - x.mean(dim=0)
    batch_size = x.size(0)
    dim = x.size(-1)
    nondiag_mask = ~torch.eye(dim, device=x.device, dtype=torch.bool)
    cov = torch.einsum("b...c,b...d->...cd", x, x) / (batch_size - 1)
    loss = cov[..., nondiag_mask].pow(2).sum(-1) / dim
    return loss.mean()


# ---- lightly 1.5.10: lightly/models/modules/heads.py ----
class ProjectionHead(nn.Module):
    def __init__(self, blocks):
        super().__init__()
        layers = []
        for block in blocks:
            input_dim, output_dim, batch_norm, non_linearity, *bias = block
            use_bias = bias[0] if bias else not bool(batch_norm)
            layers.append(nn.Linear(input_dim, output_dim, bias=use_bias))
            if batch_norm:
                layers.append(batch_norm)
            if non_linearity:
                layers.append(non_linearity)
        self.layers = nn.Sequential(*layers)

    def forward(self, x):
        return self.layers(x)


class VICRegProjectionHead(ProjectionHead):
    def __init__(self, input_dim=2048, hidden_dim=8192, output_dim=8192, num_layers=3):
        hidden_layers = [(hidden_dim, hidden_dim, nn.BatchNorm1d(hidden_dim), nn.ReLU())
                         for _ in range(num_layers - 2)]
        super().__init__([
            (input_dim, hidden_dim, nn.BatchNorm1d(hidden_dim), nn.ReLU()),
            *hidden_layers,
            (hidden_dim, output_dim, None, None),
        ])


# ---- scSSL-Bench: models/model_utils.py ----
def get_backbone_deep(in_dim, encoder_out_dim, dropout=0, **kwargs):
    return nn.Sequential(
        nn.Linear(in_dim, 128), nn.BatchNorm1d(128), nn.ReLU(),
        nn.Linear(128, encoder_out_dim), nn.BatchNorm1d(encoder_out_dim),
        nn.Dropout(p=dropout))


# ---- scSSL-Bench: data/augmentations.py (the clear_pipeline set) ----
class Mask_Augment(nn.Module):
    def __init__(self, mask_percentage=0.15, apply_prob=0.5, input_shape=(1, 2000)):
        super().__init__()
        self.apply_thresh = apply_prob
        self.mask_percentage = mask_percentage
        self.input_shape = input_shape

    def augment(self, x):
        num_masked = int(self.mask_percentage * self.input_shape[1])
        mask = torch.cat([torch.ones(num_masked, dtype=torch.bool),
                          torch.zeros(self.input_shape[1] - num_masked, dtype=torch.bool)])
        mask = mask[torch.randperm(mask.size(0))]
        return x * mask

    def forward(self, *input):
        view_1, view_2, cell_ids = input[0]["x1"], input[0]["x2"], input[0]["cell_ids"]
        if rand(1) < self.apply_thresh:
            view_1 = self.augment(view_1)
        if rand(1) < self.apply_thresh:
            view_2 = self.augment(view_2)
        return {"x1": view_1, "x2": view_2, "cell_ids": cell_ids}


class Gauss_Augment(nn.Module):
    def __init__(self, noise_percentage=0.2, sigma=0.5, apply_prob=0.3, input_shape=(1, 4000)):
        super().__init__()
        self.apply_thresh = apply_prob
        self.noise_percentage = noise_percentage
        self.sigma = sigma
        self.input_shape = input_shape

    def augment(self, x):
        num_masked = int(self.noise_percentage * self.input_shape[1])
        mask = torch.cat([torch.ones(num_masked, dtype=torch.bool),
                          torch.zeros(self.input_shape[1] - num_masked, dtype=torch.bool)])
        mask = mask[torch.randperm(mask.size(0))]
        return x + mask * torch.normal(mean=torch.zeros(self.input_shape[1]),
                                       std=self.sigma * torch.ones(self.input_shape[1]))

    def forward(self, *input):
        view_1, view_2, cell_ids = input[0]["x1"], input[0]["x2"], input[0]["cell_ids"]
        if rand(1) < self.apply_thresh:
            view_1 = self.augment(view_1)
        if rand(1) < self.apply_thresh:
            view_2 = self.augment(view_2)
        return {"x1": view_1, "x2": view_2, "cell_ids": cell_ids}


class InnerSwap_Augment(nn.Module):
    def __init__(self, swap_percentage=0.1, apply_prob=0.5, input_shape=(1, 2000)):
        super().__init__()
        self.apply_thresh = apply_prob
        self.swap_percentage = swap_percentage
        self.input_shape = input_shape

    def augment(self, x):
        n_swaps = int(self.input_shape[1] * self.swap_percentage // 2)
        swap_pair = torch.randint(self.input_shape[1], size=(n_swaps, 2))
        x[:, swap_pair[:, 0]], x[:, swap_pair[:, 1]] = x[:, swap_pair[:, 1]], x[:, swap_pair[:, 0]]
        return x

    def forward(self, *input):
        view_1, view_2, cell_ids = input[0]["x1"], input[0]["x2"], input[0]["cell_ids"]
        if rand(1) < self.apply_thresh:
            view_1 = self.augment(view_1)
        if rand(1) < self.apply_thresh:
            view_2 = self.augment(view_2)
        return {"x1": view_1, "x2": view_2, "cell_ids": cell_ids}


class CrossOver_Augment(nn.Module):
    def __init__(self, X, cross_percentage=0.25, apply_prob=0.4, input_shape=(1, 2000)):
        super().__init__()
        self.apply_thresh = apply_prob
        self.cross_percentage = cross_percentage
        self.X = torch.tensor(X.toarray())
        self.input_shape = input_shape

    def augment(self, x):
        cross_idx = torch.randint(0, len(self.X), (1,))
        cross_instance = self.X[cross_idx]
        num_masked = int(self.cross_percentage * self.input_shape[1])
        mask = torch.cat([torch.ones(num_masked, dtype=torch.bool),
                          torch.zeros(self.input_shape[1] - num_masked, dtype=torch.bool)])
        mask = mask[torch.randperm(mask.size(0))]
        antimask = mask == 0
        return x * antimask + cross_instance * mask

    def forward(self, *input):
        view_1, view_2, cell_ids = input[0]["x1"], input[0]["x2"], input[0]["cell_ids"]
        if rand(1) < self.apply_thresh:
            view_1 = self.augment(view_1)
        if rand(1) < self.apply_thresh:
            view_2 = self.augment(view_2)
        return {"x1": view_1, "x2": view_2, "cell_ids": cell_ids}


def clear_pipeline(X):
    """`get_augmentation_list` without neighbour augmentations, with the
    clear_pipeline config (each apply_prob 0.5)."""
    shape = (1, X.shape[1])
    return [Mask_Augment(input_shape=shape, mask_percentage=0.2, apply_prob=0.5),
            Gauss_Augment(input_shape=shape, sigma=0.2, noise_percentage=0.8, apply_prob=0.5),
            InnerSwap_Augment(input_shape=shape, swap_percentage=0.1, apply_prob=0.5),
            CrossOver_Augment(X=X, input_shape=shape, cross_percentage=0.25, apply_prob=0.5)]


# ---- scSSL-Bench: data/dataset.py ----
class OurDataset(torch.utils.data.Dataset):
    def __init__(self, X, transforms=None):
        super().__init__()
        self.transforms = transforms
        self.X = torch.tensor(X.toarray())
        self.n_samples = self.X.shape[0]
        self.n_genes = self.X.shape[1]

    def __len__(self):
        return self.n_samples

    def __getitem__(self, index):
        x = self.X[index].unsqueeze(0)
        if self.transforms is not None:
            # InnerSwap edits its input in place; the reference's loader workers
            # start every epoch from a fresh copy of the dataset, which a
            # per-sample clone reproduces in a single process.
            x = x.clone()
            out = self.transforms({"x1": x, "x2": x, "cell_ids": index})
            return [out["x1"].squeeze().float(), out["x2"].squeeze().float()], [index, index]
        return x.squeeze().float(), index


def _make_vicreg_module():
    import lightning as pl

    class VICReg(pl.LightningModule):
        """scSSL-Bench models/vicreg_refactor.py, uni-modal path."""

        def __init__(self, in_dim, hidden_dim, factor, reg_lambda=1.0, dropout=0.0):
            super().__init__()
            reg_alpha = reg_lambda
            reg_beta = 1.0
            out_dim = factor * hidden_dim
            self.backbone = get_backbone_deep(in_dim, hidden_dim, dropout=dropout)
            self.projection_head = VICRegProjectionHead(
                input_dim=hidden_dim, hidden_dim=hidden_dim, output_dim=out_dim, num_layers=2)
            self.criterion = VICRegLoss(reg_lambda, reg_alpha, reg_beta)

        def forward(self, x):
            x = self.backbone(x).flatten(start_dim=1)
            return self.projection_head(x)

        def predict(self, x):
            with torch.no_grad():
                return self.backbone(x)

        def training_step(self, batch, batch_index):
            x0, x1 = batch[0]
            return self.criterion(self.forward(x0), self.forward(x1))

        def configure_optimizers(self):
            optim = torch.optim.Adam(self.parameters(), 1e-4, weight_decay=1e-6)
            scheduler = torch.optim.lr_scheduler.StepLR(optim, step_size=10, gamma=0.1)
            return [optim], [scheduler]

    return VICReg


class CellRepresentation:
    """VICReg on the scSSL-Bench encoder, at the benchmark's uni-modal settings."""

    def __init__(self, spec):
        self.spec = spec
        self.max_dim = int(spec["max_embed_dim"])

    def build(self, spec):
        return None

    @staticmethod
    def _lognorm(ctx):
        import anndata as ad
        import pandas as pd
        import scanpy as sc
        X = sp.csr_matrix(ctx.counts, dtype=np.float32)
        obs = pd.DataFrame(
            {"batch": pd.Categorical(
                [str(ctx.batch_names[i]) for i in np.asarray(ctx.batch)],
                categories=[str(x) for x in np.asarray(ctx.batch_names)])},
            index=[f"cell{int(g)}" for g in np.asarray(ctx.global_index)])
        obs["batch"] = obs["batch"].cat.remove_unused_categories()
        var = pd.DataFrame(index=pd.Index(np.asarray(ctx.gene_symbols, dtype=str)))
        a = ad.AnnData(X=X, obs=obs, var=var)
        a.var_names_make_unique()
        sc.pp.filter_genes(a, min_cells=0)
        sc.pp.normalize_total(a, target_sum=1e4)
        sc.pp.log1p(a)
        return a

    def _infer(self, X):
        loader = torch.utils.data.DataLoader(OurDataset(X), batch_size=256, num_workers=0,
                                             shuffle=False, drop_last=False)
        outs = []
        for x in loader:
            with torch.no_grad():
                outs.append(self.model.predict(x[0].to(self.model.device)).cpu())
        return np.asarray(torch.concat(outs), dtype=np.float32)

    def fit(self, ctx):
        import tempfile
        import lightning as pl
        import scanpy as sc
        from torchvision.transforms import Compose
        a = self._lognorm(ctx)
        sc.pp.highly_variable_genes(a, n_top_genes=min(a.shape[1], 4000),
                                    batch_key="batch", subset=True)
        self.features = list(a.var_names)
        X = sp.csr_matrix(a.X)
        train = OurDataset(X, transforms=Compose(clear_pipeline(X)))
        loader = torch.utils.data.DataLoader(train, batch_size=256, num_workers=0,
                                             shuffle=True, drop_last=True)
        self.model = _make_vicreg_module()(in_dim=train.n_genes, hidden_dim=64, factor=4,
                                           reg_lambda=5.0, dropout=0.0)
        accel = "cuda" if torch.cuda.is_available() else "cpu"
        trainer = pl.Trainer(max_epochs=100, accelerator=accel,
                             default_root_dir=tempfile.mkdtemp(prefix="vicreg_"),
                             logger=False, enable_checkpointing=False,
                             enable_progress_bar=False, enable_model_summary=False)
        trainer.fit(self.model, loader)
        ctx.log(f"VICReg trained on {X.shape[0]} cells x {X.shape[1]} HVGs; "
                f"after fit: training={self.model.training} device={self.model.device}")
        if not ctx.inductive:
            self.full = dict(zip(a.obs_names, self._infer(X)))

    def embed(self, ctx):
        names = [f"cell{int(g)}" for g in np.asarray(ctx.global_index)]
        if not ctx.inductive:
            emb = np.stack([self.full[n] for n in names])
        else:
            q = self._lognorm(ctx)[:, self.features]
            emb = self._infer(sp.csr_matrix(q.X))
        return reduce_dim(emb, self.max_dim, ctx.seed)


def reduce_dim(emb, max_dim, seed):
    emb = np.asarray(emb, dtype=np.float32)
    if emb.shape[1] <= max_dim:
        return emb
    k = min(max_dim, emb.shape[0] - 1, emb.shape[1])
    return PCA(n_components=k, random_state=seed).fit_transform(emb).astype(np.float32)'''

OPS = [
    {"op": "replace", "file": _FILE, "start_line": 71, "end_line": 110, "content": _CONTENT},
]
