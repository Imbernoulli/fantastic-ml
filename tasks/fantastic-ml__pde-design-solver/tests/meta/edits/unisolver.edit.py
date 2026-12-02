"""Unisolver conditioning baseline (Zhou, Ma, Wu, Wang, Long, "Unisolver: PDE-Conditional
Transformers Towards Universal Neural PDE Solvers", ICML 2025, arXiv 2405.17527) -- rigorous
codebase edit ops.

What is ported: Unisolver's decoupled conditioning mechanism (paper Sec. 3.2, Eq. 2), verbatim
from thuml/Unisolver@60693ee8f41c5cd7965279ea1f924e3e7c7e7768 HeterNS/models/Unisolver_HeterNS.py:
  * `modulate` (l.10-11), `Vis_Embedder` (l.13-25; the domain-wise coefficient embedder,
    Linear -> Sigmoid -> Linear),
  * the per-block adaLN modulation of `Transformer` (l.82-115): the hidden channels are split
    1/4 : 3/4; the domain-wise condition `mu` produces shift / scale / gate for the first quarter,
    the point-wise condition `f` for the other three quarters (Linear(dim//4 -> 6*dim//4) and
    Linear(dim//4 -> 6*dim*3//4) after SiLU), applied to LayerNorm(x) before the attention and
    the feed-forward and as gates on both residual branches, zero-initialised (adaLN-Zero),
  * `FinalLayer` (l.117-142): affine-free LayerNorm, the same decoupled shift / scale, then a
    zero-initialised linear head.
Mapping of PDE components on an airfoil (Unisolver Tab. 1 categorisation): the freestream
(u_inf cos a, u_inf sin a; Reynolds number and angle of attack) is DOMAIN-WISE (constant over the
domain; taken from fx[:, 0, 2:4], the normalised inlet features); the geometry (wall distance and
wall normals, fx[..., 4:7]) is POINT-WISE (a field on the mesh, embedded per node by a linear
layer -- the unstructured-mesh counterpart of Unisolver's patchify embedding of point-wise
fields, `to_patch_embedding_force`).
Deviation (documented, unavoidable): Unisolver's backbone is a patchified ViT over a regular grid
with full self-attention; AirfRANS meshes are unstructured (~180k nodes), so the conditioned
blocks are Transolver blocks (Physics-Attention, the same group's unstructured-mesh backbone,
verbatim from NSL models/Transolver.py as in edits/transolver.edit.py), and the backbone input
stays Transolver's (coordinates + all features). Width / depth / slices / training recipe are
the Transolver arm's (n_hidden 256, 8 layers, 32 slices, the driver's AdamW OneCycle lr 1e-3);
Unisolver's own HeterNS recipe is for a different data scale and PDE family.

3-D (NASA-CRM-Env): the columns come from the driver's args.fx_cols (AirfRANS: (2, 4) / (4, 7),
unchanged): domain-wise = the flight condition [Mach, AoA], point-wise = the surface normals.
"""

_FILE = "Neural-Solver-Library/models/Custom.py"

_CONTENT = """\
import torch
import torch.nn as nn
import numpy as np
from timm.models.layers import trunc_normal_
from layers.Basic import MLP
from layers.Embedding import timestep_embedding, unified_pos_embedding
from layers.Physics_Attention import Physics_Attention_Irregular_Mesh
from layers.Physics_Attention import Physics_Attention_Structured_Mesh_1D
from layers.Physics_Attention import Physics_Attention_Structured_Mesh_2D
from layers.Physics_Attention import Physics_Attention_Structured_Mesh_3D

PHYSICS_ATTENTION = {
    'unstructured': Physics_Attention_Irregular_Mesh,
    'structured_1D': Physics_Attention_Structured_Mesh_1D,
    'structured_2D': Physics_Attention_Structured_Mesh_2D,
    'structured_3D': Physics_Attention_Structured_Mesh_3D
}


def modulate(x, shift, scale):
    return x * (1 + scale) + shift


class Vis_Embedder(nn.Module):
    def __init__(self, in_dim, hidden_size):
        super().__init__()
        self.emb = nn.Linear(in_dim, hidden_size)
        self.mlp = nn.Sequential(
            nn.Sigmoid(),
            nn.Linear(hidden_size, hidden_size, bias=True),
        )

    def forward(self, t):
        t_freq = self.emb(t)
        t_emb = self.mlp(t_freq)
        return t_emb


class Transolver_block(nn.Module):
    def __init__(self, num_heads, hidden_dim, dropout, act='gelu', mlp_ratio=4, slice_num=32,
                 geotype='unstructured', shapelist=None):
        super().__init__()
        self.ln_1 = nn.LayerNorm(hidden_dim)
        self.Attn = PHYSICS_ATTENTION[geotype](hidden_dim, heads=num_heads, dim_head=hidden_dim // num_heads,
                                               dropout=dropout, slice_num=slice_num, shapelist=shapelist)
        self.ln_2 = nn.LayerNorm(hidden_dim)
        self.mlp = MLP(hidden_dim, hidden_dim * mlp_ratio, hidden_dim, n_layers=0, res=False, act=act)
        dim = hidden_dim
        self.adaLN_modulation_mu = nn.Sequential(nn.SiLU(), nn.Linear(dim // 4, 6 * dim // 4, bias=True))
        self.adaLN_modulation_f = nn.Sequential(nn.SiLU(), nn.Linear(dim // 4, 6 * dim * 3 // 4, bias=True))

    def zero_modulation(self):
        nn.init.zeros_(self.adaLN_modulation_mu[1].weight)
        nn.init.zeros_(self.adaLN_modulation_mu[1].bias)
        nn.init.zeros_(self.adaLN_modulation_f[1].weight)
        nn.init.zeros_(self.adaLN_modulation_f[1].bias)

    def forward(self, x, mu, f):
        shift_msa_mu, scale_msa_mu, gate_msa_mu, shift_mlp_mu, scale_mlp_mu, gate_mlp_mu = \
            self.adaLN_modulation_mu(mu).chunk(6, dim=-1)
        shift_msa_f, scale_msa_f, gate_msa_f, shift_mlp_f, scale_mlp_f, gate_mlp_f = \
            self.adaLN_modulation_f(f).chunk(6, dim=-1)
        x_attn = self.Attn(modulate(self.ln_1(x), torch.cat([shift_msa_mu, shift_msa_f], dim=-1),
                                    torch.cat([scale_msa_mu, scale_msa_f], dim=-1)))
        x = x + torch.cat([gate_msa_mu, gate_msa_f], dim=-1) * x_attn
        x = x + torch.cat([gate_mlp_mu, gate_mlp_f], dim=-1) * self.mlp(
            modulate(self.ln_2(x), torch.cat([shift_mlp_mu, shift_mlp_f], dim=-1),
                     torch.cat([scale_mlp_mu, scale_mlp_f], dim=-1)))
        return x


class FinalLayer(nn.Module):
    def __init__(self, hidden_size, out_channels):
        super().__init__()
        self.norm_final = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        self.linear = nn.Linear(hidden_size, out_channels, bias=True)
        self.adaLN_modulation_mu = nn.Sequential(nn.SiLU(), nn.Linear(hidden_size // 4, 2 * hidden_size // 4, bias=True))
        self.adaLN_modulation_f = nn.Sequential(nn.SiLU(), nn.Linear(hidden_size // 4, 2 * hidden_size * 3 // 4, bias=True))

    def zero_modulation(self):
        nn.init.constant_(self.adaLN_modulation_mu[-1].weight, 0)
        nn.init.constant_(self.adaLN_modulation_mu[-1].bias, 0)
        nn.init.constant_(self.adaLN_modulation_f[-1].weight, 0)
        nn.init.constant_(self.adaLN_modulation_f[-1].bias, 0)
        nn.init.constant_(self.linear.weight, 0)
        nn.init.constant_(self.linear.bias, 0)

    def forward(self, x, mu, f):
        shift_mu, scale_mu = self.adaLN_modulation_mu(mu).chunk(2, dim=-1)
        shift_f, scale_f = self.adaLN_modulation_f(f).chunk(2, dim=-1)
        x = modulate(self.norm_final(x), torch.cat([shift_mu, shift_f], dim=-1), torch.cat([scale_mu, scale_f], dim=-1))
        return self.linear(x)


class Model(nn.Module):
    # domain-wise component: the freestream (normalised u_inf cos a, u_inf sin a); point-wise:
    # the geometry fields (wall distance, wall normals)
    MU_COLS = (2, 4)
    F_COLS = (4, 7)

    def __init__(self, args):
        super(Model, self).__init__()
        self.__name__ = 'Custom'
        self.args = args
        dim = args.n_hidden
        self.preprocess = MLP(args.fun_dim + args.space_dim, dim * 2, dim, n_layers=0, res=False, act=args.act)
        cols = getattr(args, 'fx_cols', None)
        if cols is not None:   # the driver's feature layout (AirfRANS: (2, 4) / (4, 7), unchanged)
            self.MU_COLS, self.F_COLS = tuple(cols['freestream']), tuple(cols['wall'])
        self.mu_embedder = Vis_Embedder(self.MU_COLS[1] - self.MU_COLS[0], dim // 4)
        self.f_embedder = nn.Linear(self.F_COLS[1] - self.F_COLS[0], dim // 4)
        self.blocks = nn.ModuleList([Transolver_block(num_heads=args.n_heads, hidden_dim=dim, dropout=args.dropout,
                                                      act=args.act, mlp_ratio=args.mlp_ratio,
                                                      slice_num=args.slice_num, geotype=args.geotype,
                                                      shapelist=args.shapelist)
                                     for _ in range(args.n_layers)])
        self.final = FinalLayer(dim, args.out_dim)
        self.placeholder = nn.Parameter((1 / dim) * torch.rand(dim, dtype=torch.float))
        self.initialize_weights()
        for b in self.blocks:
            b.zero_modulation()
        self.final.zero_modulation()

    def initialize_weights(self):
        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=0.02)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, (nn.LayerNorm, nn.BatchNorm1d)):
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
            if m.weight is not None:
                nn.init.constant_(m.weight, 1.0)

    def forward(self, x, fx, T=None, geo=None):
        mu = self.mu_embedder(fx[:, :1, self.MU_COLS[0]:self.MU_COLS[1]])      # (1, 1, dim/4)
        mu = mu.repeat(1, fx.shape[1], 1)                                    # repeated over the domain
        f = self.f_embedder(fx[..., self.F_COLS[0]:self.F_COLS[1]])          # (1, N, dim/4)
        h = self.preprocess(torch.cat((x, fx), -1)) + self.placeholder[None, None, :]
        for block in self.blocks:
            h = block(h, mu, f)
        return self.final(h, mu, f)
"""

_CONFIG_OVERRIDES = "CONFIG_OVERRIDES = {'n_hidden': 256, 'slice_num': 32}\n"

OPS = [
    {
        "op": "replace",
        "file": _FILE,
        "start_line": 79,
        "end_line": 79,
        "content": _CONFIG_OVERRIDES,
    },
    {
        "op": "replace",
        "file": _FILE,
        "start_line": 1,
        "end_line": 64,
        "content": _CONTENT,
    },
]
