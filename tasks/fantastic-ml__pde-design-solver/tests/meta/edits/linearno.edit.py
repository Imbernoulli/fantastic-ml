"""LinearNO baseline -- rigorous codebase edit ops.

Provenance
  Paper : Hu et al., "Transolver is a Linear Transformer: Revisiting Physics-Attention
          through the Lens of Linear Attention", AAAI 2026 (arXiv:2511.06294).
  Code  : https://github.com/HiPRL/LinearNO @ 3f2b80df13c17a09e250f2ebe4d4ecdfd4acf269
          ShapeNetCar/models/LinearAttnNeuralOperator.py (car) and
          AirfRANS/models/LinearAttnNeuralOperator.py (airfoil), copied verbatim below
          (two attention variants, selected by the geometry: space_dim 3 = car,
          2 = airfoil). Only the I/O glue differs: the fixed pipeline hands the model
          (x = raw coordinates, fx = the normalised 7 input features); LinearNO's own
          forward reads the same 7 normalised features as data.x (car: preprocess(x);
          airfoil: preprocess(cat(x, unified distance grid of data.pos))).
  Paper settings for these benchmarks (Table 8 + released scripts):
    car     : 8 layers, 8 heads, width 256, mlp_ratio 2, key_ratio 1, fun_dim 4 +
              space_dim 3 (= the 7 features), Adam lr 1e-3 (no weight decay, no grad
              clipping), OneCycleLR (torch defaults), batch 1, loss = velocity MSE +
              0.5 x surface-pressure MSE (main.py --weight 0.5), 200 epochs.
    airfoil : 8 layers, 8 heads, width 256, mlp_ratio 2, 32 slices, unified_pos (ref 8
              grid on [-2,4] x [-1.5,1.5]) appended to the 7 features, Adam lr 1e-3,
              OneCycleLR, batch 1, loss = volume MSE + 1 x surface MSE (main.py -w
              default 1; the paper's Table 8 says 0.5, the released script runs 1),
              400 epochs (params.yaml).
  Here: CONFIG_OVERRIDES carries width / slices and the car optimizer settings (Adam, lr 1e-3,
  weight decay 0, no clipping); the loss weights equal the driver's defaults; the task's common
  epoch budget for every arm (car 200, airfoil 400 = the published counts). Airfoil optimisation
  (AirfRANS, AirfRANS-AoA, AirfRANS-Re) = the driver's default recipe (AdamW lr 1e-3, weight
  decay 1e-5, grad-norm clip 1.0, OneCycle pct 0.3 / final_div 1e4, surface weight 1.0), adopted
  by the preregistered recipe rule (better of the published and the driver recipe on a held-out
  validation split of the training simulations, adoption margin 0.11): validation AirfRANS
  setting score 0.384 against 0.194 for the published Adam lr 1e-3, no-clip recipe. Model-side
  settings unchanged.
  Paper numbers (Table 2): car vol 0.0194 / surf 0.0754 / C_D 0.0106 / rho_D 0.9925;
  AirfRANS vol 0.0011 / surf 0.0077 / C_L 0.0491 / rho_L 0.9992.

3-D (NASA-CRM-Env): space_dim 3 selects LinearNO's own 3-D variant (ShapeNetCar/: LinearNO_Car
attention, preprocess on the normalised fx, which there holds the coordinates, the flight condition
and the normals) with its car recipe (Adam lr 1e-3, no weight decay, no clipping).
"""

_FILE = "Neural-Solver-Library/models/Custom.py"

_CONTENT = """\
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange
from timm.models.layers import trunc_normal_

ACTIVATION = {'gelu': nn.GELU, 'tanh': nn.Tanh, 'sigmoid': nn.Sigmoid, 'relu': nn.ReLU, 'leaky_relu': nn.LeakyReLU(0.1),
              'softplus': nn.Softplus, 'ELU': nn.ELU, 'silu': nn.SiLU}


class LinearNO_Car(nn.Module):
    # ShapeNetCar/models/LinearAttnNeuralOperator.py: LinearNO
    def __init__(self, dim, heads=8, dim_head=64, dropout=0., key_ratio=4):
        super().__init__()
        inner_dim = dim_head * heads
        self.dim_head = dim_head
        self.heads = heads
        self.dropout = nn.Dropout(dropout)
        self.tempreature_q = nn.Parameter(torch.ones([1, heads, 1, 1]) * 0.5)
        self.tempreature_k = nn.Parameter(torch.ones([1, heads, 1, 1]) * 0.5)
        self.in_project_x = nn.Linear(dim, inner_dim)
        self.to_q = nn.Linear(dim_head, key_ratio * dim_head, bias=False)
        self.to_k = nn.Linear(dim_head, key_ratio * dim_head, bias=False)
        self.to_v = nn.Linear(dim_head, dim_head, bias=False)
        self.to_out = nn.Sequential(nn.Linear(inner_dim, dim), nn.GELU(),
                                    nn.Linear(dim, dim), nn.Dropout(dropout))

    def forward(self, x):
        B, N, C = x.shape
        x_mid = self.in_project_x(x)
        x_mid = rearrange(x_mid, 'b n (h d) -> b h n d', h=self.heads, d=self.dim_head)
        q = self.to_q(x_mid)
        k = self.to_k(x_mid)
        v = self.to_v(x_mid)
        q = F.softmax(q / torch.clamp(self.tempreature_q, max=2, min=0.1), dim=-1)
        k = F.softmax(k / torch.clamp(self.tempreature_k, max=2, min=0.1), dim=-2)
        kv = torch.einsum("bhnd,bhnc->bhdc", k, v)
        qkv = torch.einsum("bhnd,bhdc->bhnc", q, kv)
        qkv = rearrange(qkv, 'b h n d -> b n (h d)')
        return self.to_out(qkv)


class LinearNO_Airfoil(nn.Module):
    # AirfRANS/models/LinearAttnNeuralOperator.py: LinearNO
    def __init__(self, dim, heads=8, dim_head=64, dropout=0., slice_num=32):
        super().__init__()
        inner_dim = dim_head * heads
        self.dim_head = dim_head
        self.heads = heads
        self.scale = dim_head ** -0.5
        self.softmax = nn.Softmax(dim=-1)
        self.dropout = nn.Dropout(dropout)
        self.temperature = nn.Parameter(torch.ones([1, heads, 1, 1]) * 0.5)
        self.in_project_x = nn.Linear(dim, inner_dim)
        self.to_q = nn.Linear(dim_head, slice_num, bias=False)
        self.to_k = nn.Linear(dim_head, slice_num, bias=False)
        self.to_v = nn.Linear(dim_head, dim_head, bias=False)
        self.to_out = nn.Sequential(
            nn.Linear(inner_dim, dim),
            nn.Dropout(dropout)
        )

    def forward(self, x):
        B, N, C = x.shape
        x_mid = self.in_project_x(x).reshape(B, N, self.heads, self.dim_head) \\
            .permute(0, 2, 1, 3).contiguous()
        q = self.to_q(x_mid)
        k = self.to_k(x_mid)
        v = self.to_v(x_mid)
        q = F.softmax(q, dim=-1)
        k = F.softmax(k, dim=-2)
        kv = torch.einsum("bhnd,bhnc->bhdc", k, v)
        qkv = torch.einsum("bhnd,bhdc->bhnc", q, kv)
        qkv = rearrange(qkv, 'b h n d -> b n (h d)')
        out = self.to_out(qkv)
        return out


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


class LinearNO_block(nn.Module):
    def __init__(self, num_heads, hidden_dim, dropout, act='gelu', mlp_ratio=4, last_layer=False,
                 out_dim=1, attn=None):
        super().__init__()
        self.last_layer = last_layer
        self.ln_1 = nn.LayerNorm(hidden_dim)
        self.Attn = attn
        self.ln_2 = nn.LayerNorm(hidden_dim)
        self.mlp = MLP(hidden_dim, hidden_dim * mlp_ratio, hidden_dim, n_layers=0, res=False, act=act)
        if self.last_layer:
            self.ln_3 = nn.LayerNorm(hidden_dim)
            self.mlp2 = nn.Linear(hidden_dim, out_dim)

    def forward(self, fx):
        fx = self.Attn(self.ln_1(fx)) + fx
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
        self.car = args.space_dim == 3
        self.ref = 8
        n_hidden, n_head = args.n_hidden, args.n_heads
        if self.car:
            # space_dim 3 + fun_dim 4: the 7 input features
            self.preprocess = MLP(args.fun_dim, n_hidden * 2, n_hidden, n_layers=0, res=False, act=args.act)
            make_attn = lambda: LinearNO_Car(n_hidden, heads=n_head, dim_head=n_hidden // n_head,
                                             dropout=args.dropout, key_ratio=1)
        else:
            # space_dim 7 (the features) + fun_dim 0 + ref*ref unified-position distances
            self.preprocess = MLP(args.fun_dim + self.ref * self.ref, n_hidden * 2, n_hidden,
                                  n_layers=0, res=False, act=args.act)
            make_attn = lambda: LinearNO_Airfoil(n_hidden, heads=n_head, dim_head=n_hidden // n_head,
                                                 dropout=args.dropout, slice_num=args.slice_num)
        self.blocks = nn.ModuleList([LinearNO_block(num_heads=n_head, hidden_dim=n_hidden, dropout=args.dropout,
                                                    act=args.act, mlp_ratio=args.mlp_ratio, out_dim=args.out_dim,
                                                    last_layer=(_ == args.n_layers - 1), attn=make_attn())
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

    def get_grid(self, my_pos):
        # AirfRANS/models/LinearAttnNeuralOperator.py: distances to a fixed ref x ref grid
        batchsize = my_pos.shape[0]
        gridx = torch.tensor(np.linspace(-2, 4, self.ref), dtype=torch.float)
        gridx = gridx.reshape(1, self.ref, 1, 1).repeat([batchsize, 1, self.ref, 1])
        gridy = torch.tensor(np.linspace(-1.5, 1.5, self.ref), dtype=torch.float)
        gridy = gridy.reshape(1, 1, self.ref, 1).repeat([batchsize, self.ref, 1, 1])
        grid_ref = torch.cat((gridx, gridy), dim=-1).to(my_pos.device).reshape(batchsize, self.ref ** 2, 2)
        pos = torch.sqrt(torch.sum((my_pos[:, :, None, :] - grid_ref[:, None, :, :]) ** 2, dim=-1)). \\
            reshape(batchsize, my_pos.shape[1], self.ref * self.ref).contiguous()
        return pos

    def forward(self, x, fx, T=None, geo=None):
        if self.car:
            h = fx
        else:
            h = torch.cat((fx, self.get_grid(x[..., :2])), dim=-1)
        h = self.preprocess(h)
        h = h + self.placeholder[None, None, :]
        for block in self.blocks:
            h = block(h)
        return h
"""

_CONFIG_OVERRIDES = "CONFIG_OVERRIDES = {'n_hidden': 256, 'slice_num': 32, 'optimizer': 'Adam', 'lr': 0.001, 'weight_decay': 0.0, 'max_grad_norm': None, 'airfoil': {'optimizer': 'AdamW', 'lr': 0.001, 'weight_decay': 1e-05, 'max_grad_norm': 1.0, 'pct_start': 0.3, 'final_div_factor': 10000.0, 'surf_weight': 1.0}}\n"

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
