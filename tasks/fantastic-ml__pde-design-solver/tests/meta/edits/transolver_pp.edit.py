"""Transolver++ baseline -- rigorous codebase edit ops.

Provenance
  Paper : Luo, Wu, Zhou, Xing, Di, Wang, Long, "Transolver++: An Accurate Neural Solver
          for PDEs on Million-Scale Geometries", ICML 2025 (arXiv:2502.02414).
  Code  : https://github.com/thuml/Transolver_plus @ d5a23bc734a0ebac56384cf72049a26af9673452
          models/Transolver_plus.py, copied verbatim below (Physics_Attention_1D_Eidetic:
          Ada-Temp = per-point temperature from proj_temperature + bias, Rep-Slice =
          Gumbel-softmax slice weights; Transolver_plus_block with gradient
          checkpointing in training; Model). Single-process adaptations only: the
          torch.distributed.nn.all_reduce calls on slice_norm / slice_token are the
          identity for one GPU and are dropped (they need an initialised process
          group); the AirCraft-only flight-condition embedding (nn.Linear(3, n_hidden),
          unused without a condition) is dropped.
  Settings: the official release only covers AirCraft (4 layers, width 256, 8 heads,
          32 slices, mlp_ratio 2, Adam lr 1e-3, OneCycleLR, grad-norm clip 1.0, 200
          epochs); the paper reports no ShapeNet-Car / AirfRANS configuration. On these
          benchmarks this arm uses Transolver's own configuration for them (8 layers,
          width 256, 8 heads, 32 slices, mlp_ratio 2; preprocess on cat(x, fx) as the
          Transolver arm) -- as LinearNO (AAAI 2026, Table 2) did when reproducing
          Transolver++ here (car 0.0226 / 0.0800 / C_D 0.0132 / rho_D 0.9914; AirfRANS
          0.0068 / 0.0159 / C_L 0.1880 / rho_L 0.9910) -- with Transolver++'s optimizer
          (Adam lr 1e-3, no weight decay, clip 1.0). Loss weights and the epoch budget (Car 200,
          AirfRANS 400) = the driver's.

3-D (NASA-CRM-Env): the same model and optimizer (Adam lr 1e-3, no weight decay, clip 1.0;
these overrides are top-level, so they hold for every geometry). The official release's own 3-D
benchmark (AirCraft) runs 4 layers with a flight-condition embedding; here the flight condition is
part of fx and the depth stays Transolver's 8 (as on AirfRANS).
"""

_FILE = "Neural-Solver-Library/models/Custom.py"

_CONTENT = """\
import torch
import numpy as np
import torch.nn as nn
from timm.models.layers import trunc_normal_
from einops import rearrange
from torch.utils.checkpoint import checkpoint
import torch.nn.functional as F

ACTIVATION = {'gelu': nn.GELU, 'tanh': nn.Tanh, 'sigmoid': nn.Sigmoid, 'relu': nn.ReLU, 'leaky_relu': nn.LeakyReLU(0.1),
              'softplus': nn.Softplus, 'ELU': nn.ELU, 'silu': nn.SiLU}


def gumbel_softmax(logits, tau=1, hard=False):
    u = torch.rand_like(logits)
    gumbel_noise = -torch.log(-torch.log(u + 1e-8) + 1e-8)
    y = logits + gumbel_noise
    y = y / tau
    y = F.softmax(y, dim=-1)
    if hard:
        _, y_hard = y.max(dim=-1)
        y_one_hot = torch.zeros_like(y).scatter_(-1, y_hard.unsqueeze(-1), 1.0)
        y = (y_one_hot - y).detach() + y
    return y


class Physics_Attention_1D_Eidetic(nn.Module):
    def __init__(self, dim, heads=8, dim_head=64, dropout=0., slice_num=64):
        super().__init__()
        inner_dim = dim_head * heads
        self.dim_head = dim_head
        self.heads = heads
        self.scale = dim_head ** -0.5
        self.softmax = nn.Softmax(dim=-1)
        self.dropout = nn.Dropout(dropout)
        self.bias = nn.Parameter(torch.ones([1, heads, 1, 1]) * 0.5)
        self.proj_temperature = nn.Sequential(
            nn.Linear(dim_head, slice_num),
            nn.GELU(),
            nn.Linear(slice_num, 1),
            nn.GELU()
        )
        self.in_project_x = nn.Linear(dim, inner_dim)
        self.in_project_slice = nn.Linear(dim_head, slice_num)
        for l in [self.in_project_slice]:
            torch.nn.init.orthogonal_(l.weight)  # use a principled initialization
        self.to_q = nn.Linear(dim_head, dim_head, bias=False)
        self.to_k = nn.Linear(dim_head, dim_head, bias=False)
        self.to_v = nn.Linear(dim_head, dim_head, bias=False)
        self.to_out = nn.Sequential(
            nn.Linear(inner_dim, dim),
            nn.Dropout(dropout)
        )

    def forward(self, x):
        B, N, C = x.shape
        x_mid = self.in_project_x(x).reshape(B, N, self.heads, self.dim_head) \\
            .permute(0, 2, 1, 3).contiguous()  # B H N C
        temperature = self.proj_temperature(x_mid) + self.bias
        temperature = torch.clamp(temperature, min=0.01)
        slice_weights = gumbel_softmax(self.in_project_slice(x_mid), temperature)
        slice_norm = slice_weights.sum(2)  # B H G
        slice_token = torch.einsum("bhnc,bhng->bhgc", x_mid, slice_weights).contiguous()
        slice_token = slice_token / ((slice_norm + 1e-5)[:, :, :, None].repeat(1, 1, 1, self.dim_head))
        q_slice_token = self.to_q(slice_token)
        k_slice_token = self.to_k(slice_token)
        v_slice_token = self.to_v(slice_token)
        out_slice_token = F.scaled_dot_product_attention(q_slice_token, k_slice_token, v_slice_token)
        out_x = torch.einsum("bhgc,bhng->bhnc", out_slice_token, slice_weights)
        out_x = rearrange(out_x, 'b h n d -> b n (h d)')
        return self.to_out(out_x)


class MLP(nn.Module):
    def __init__(self, n_input, n_hidden, n_output, n_layers=1, act='gelu', res=True):
        super(MLP, self).__init__()
        if act in ACTIVATION.keys():
            act = ACTIVATION[act]
        else:
            raise NotImplementedError
        self.n_input = n_input
        self.n_hidden = n_hidden
        self.n_output = n_output
        self.n_layers = n_layers
        self.res = res
        self.linear_pre = nn.Sequential(nn.Linear(n_input, n_hidden), act())
        self.linear_post = nn.Linear(n_hidden, n_output)
        self.linears = nn.ModuleList([nn.Sequential(nn.Linear(n_hidden, n_hidden), act()) for _ in range(n_layers)])

    def forward(self, x):
        x = self.linear_pre(x)
        for i in range(self.n_layers):
            if self.res:
                x = self.linears[i](x) + x
            else:
                x = self.linears[i](x)
        x = self.linear_post(x)
        return x


class Transolver_plus_block(nn.Module):
    def __init__(self, num_heads, hidden_dim, dropout, act='gelu', mlp_ratio=4, last_layer=False,
                 out_dim=1, slice_num=32):
        super().__init__()
        self.last_layer = last_layer
        self.ln_1 = nn.LayerNorm(hidden_dim)
        self.Attn = Physics_Attention_1D_Eidetic(hidden_dim, heads=num_heads, dim_head=hidden_dim // num_heads,
                                                 dropout=dropout, slice_num=slice_num)
        self.ln_2 = nn.LayerNorm(hidden_dim)
        self.mlp = MLP(hidden_dim, hidden_dim * mlp_ratio, hidden_dim, n_layers=0, res=False, act=act)
        if self.last_layer:
            self.ln_3 = nn.LayerNorm(hidden_dim)
            self.mlp2 = nn.Linear(hidden_dim, out_dim)

    def forward(self, fx):
        if self.training:
            fx = checkpoint(self.Attn, self.ln_1(fx), use_reentrant=True) + fx
        else:
            fx += self.Attn(self.ln_1(fx))
        if self.training:
            fx = checkpoint(self.mlp, self.ln_2(fx), use_reentrant=True) + fx
        else:
            fx = self.mlp(self.ln_2(fx)) + fx
        if self.last_layer:
            return self.mlp2(self.ln_3(fx))
        else:
            return fx


class Model(nn.Module):
    def __init__(self, args):
        super(Model, self).__init__()
        self.__name__ = 'Custom'
        self.args = args
        n_hidden = args.n_hidden
        self.preprocess = MLP(args.fun_dim + args.space_dim, n_hidden * 2, n_hidden, n_layers=0, res=False,
                              act=args.act)
        self.n_hidden = n_hidden
        self.space_dim = args.space_dim
        self.blocks = nn.ModuleList([Transolver_plus_block(num_heads=args.n_heads, hidden_dim=n_hidden,
                                                           dropout=args.dropout, act=args.act,
                                                           mlp_ratio=args.mlp_ratio, out_dim=args.out_dim,
                                                           slice_num=args.slice_num,
                                                           last_layer=(_ == args.n_layers - 1))
                                     for _ in range(args.n_layers)])
        self.initialize_weights()
        self.placeholder = nn.Parameter((1 / (n_hidden)) * torch.rand(n_hidden, dtype=torch.float))

    def initialize_weights(self):
        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=0.02)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, (nn.LayerNorm, nn.BatchNorm1d)):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)

    def forward(self, x, fx, T=None, geo=None):
        fx = torch.cat((x, fx), -1)
        fx = self.preprocess(fx)
        fx = fx + self.placeholder[None, None, :]
        for block in self.blocks:
            fx = block(fx)
        return fx
"""

_CONFIG_OVERRIDES = """\
CONFIG_OVERRIDES = {'n_hidden': 256, 'slice_num': 32, 'optimizer': 'Adam', 'lr': 1e-3, 'weight_decay': 0.0, 'max_grad_norm': 1.0}
"""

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
