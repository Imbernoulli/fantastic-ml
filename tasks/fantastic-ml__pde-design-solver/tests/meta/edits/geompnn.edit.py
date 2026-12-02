"""GeoMPNN baseline -- rigorous codebase edit ops (AirfRANS settings).

Provenance
  Paper : Helwig, Zhang, Yu, Ji, "A Geometry-Aware Message Passing Neural Network for
          Modeling Aerodynamics over Airfoils", arXiv:2412.09399 (best student solution,
          4th overall, NeurIPS 2024 ML4CFD competition).
  Code  : https://github.com/divelab/AIRS @ 594e8bad8cd0b24a207c818e09b39ccc0aebcd4d,
          OpenPDE/GeoMPNN/GeoMPNN/my_augmented_simulator.py and parameters.json.
  Ported verbatim except the implementation-only speedups below (my_augmented_simulator.py lines):
    26-111  constants, change_basis (inlet-velocity change of basis), RadGr (manual radius
            graph with random neighbour subsampling), get_radius_fn
    113-199 SphericalHarmonicsEmbedding -- the 65 x 65 coefficient table is cut to rows 0-8,
            columns 0-8, the only entries num_spherical = 8 reads (the buffer is identical)
    201-332 azimuth / azimuth4, SinusoidalEmbedding, EmbAngle, EmbDist, EmbCoords
    333-471 MLP, EdgeModel, NodeModel, Processor
    473-809 GNN (surface latent graph, Surf2Vol message passing, canonical + inlet frames,
            nose / tail / closest-surface-point features, decoder)
    811-836 LogScale (sign(p) log(|p| + 1) pressure target)
    and lips-benchmark 0.2.7 lips/dataset/scaler/standard_scaler_iterative.py:9-27
    (iterative_fit, the log-pressure scaler statistics).
  Re-expressed through the driver hooks (same computations, cited in the code):
    process_dataset 1004-1049 + prep_loader 1257-1286 -> Model._graphs (per-simulation nose /
      tail / closest-surface features, VOLUME = sampled nodes, SURFACE = every airfoil node);
    epoch 1157-1213 -> Model._geompnn (one GNN per field; the u / v models share one
      preprocessed input, the p / nut models another) and training_loss (per-field MSE on the
      sampled nodes, pressure as the normalised log-scaled pressure, lines 959-978, 1190);
    global_train 1288-1300 -> configure_optimizers (Adam lr 1e-3 + OneCycleLR with
      total_steps = (n_train // batch_size + 1) * epochs, stepped per simulation; four
      per-field optimizers become one Adam with one param group per field model -- Adam
      and OneCycleLR act per parameter, so the updates are the same);
    prep_loader line 1263 (random.sample of 32,000 nodes of the whole mesh) ->
      select_training_nodes (that uniform sample, plus every airfoil node for the SURFACE
      graph; the loss is taken on the 32,000 sampled nodes only);
    predict 1346-1355 -> predict_mesh (the whole test mesh is the VOLUME graph in one pass;
      log2normalized_pressure 1118-1132 inverts the pressure scaling).
  Official hyperparameters used (parameters.json): hidden 64, 4 layers, target_dim 1 (one
  model per field: u, v, p, nut), surface radius graph r 0.05 with at most 8 neighbours
  (manual RadGr), no volume edges (vol_radius 0), Surf2Vol edges to the 8 nearest airfoil
  nodes, sph4 angles with 8 spherical bases, sine distance / coordinate embeddings (8 bases,
  spacing 1e-3, max 8), canonical + inlet frames (inlet frame for the p / nut models only),
  tail coordinates, no closest coordinates, mlp_post instance norm, no edge norm, MSE,
  log-scaled pressure (no clamp), no surface-loss weights, Adam lr 1e-3 + OneCycleLR
  (PyTorch defaults: pct 0.3, div 25, final_div 1e4, cos, momentum cycling), batch 1,
  32,000 sampled nodes per step, ensemble 1, no gradient clipping
  (CONFIG_OVERRIDES max_grad_norm None), fp32.
  Input mapping (LIPS AirfRANSDataSet -> the driver's fx [x, y, u_inf cos a, u_inf sin a,
  -implicit_distance, n_x, n_y]): LIPS feeds the model the scaler-normalised inlet velocity
  (= fx[:, 2:4]), the physical inlet velocity as the change-of-basis vector (fx[:, 2:4]
  de-normalised), and the un-normalised airfoil normals (fx[:, 5:7] de-normalised). LIPS's
  normals are airfrans Simulation.normals = +aerofoil 'Normals'; the driver's are -Normals
  (the AirfRANS / Transolver dataset.py convention), so the sign is flipped back. The
  distance feature (LIPS distance_function = -implicit_distance, the same sign as the
  driver's fx[:, 4]) is not an input of GeoMPNN: it computes the distance to the closest
  airfoil node itself. Targets u, v, nut are the driver's (y - mean) / (std + 1e-8) with the
  training-set statistics, the quantity LIPS's StandardScalerIterative produces (population
  std over every training node; only the 1e-8 differs).
  Deviations (documented, not fixed):
    - 400 epochs (the task's fixed budget) instead of the official 600; the OneCycle
      schedule spans the 400 epochs (with the official total_steps = (n_train + 1) * epochs
      while n_train steps are taken per epoch, so, as officially, the cycle stops just short
      of its end).
    - Data: AirfRANS's own published splits (full 800/200, aoa 804/196, reynolds 504/496) and
      features, read by the driver, instead of the LIPS / ML4CFD 2024 split of AirfRANS.
    - No ensemble (ensemble_size 1 is the official setting).
    - The official periodic validation on subsampled meshes (eval_every 20) is dropped; it
      only logged losses and did not select weights (the last epoch is kept, as here).
  Implementation-only speedups (each marked "TaskKit speedup" in the code; what is computed
  is unchanged):
    - uses_radius_graph = False: the driver builds no radius graph (GeoMPNN has no volume edges).
    - RadGr: the official Python loop over distinct neighbourhood sizes (a rand / argsort /
      masked write and several host syncs per size) is one vectorised draw. Nodes with <= 8
      neighbours get identical edges; nodes with more keep 8 neighbours drawn uniformly
      without replacement, as officially (same distribution, a different random stream). Its
      two correctness asserts (host syncs) are checked in verification instead.
    - SphericalHarmonicsEmbedding: the cumprod of [1, cos, ..., cos] is written as explicit
      products in the order of PyTorch's CUDA scan (Sklansky): bitwise identical on CUDA.
    - EdgeModel gathers use index_select and InstanceNorm (one graph) broadcasts its statistics
      with expand instead of index_select: identical forward; the backward is the same sum
      in a different order.
    - InstanceNorm gets batch_size=1 (PyG otherwise syncs on batch.max()); graph clones are
      shallow copies (no tensor is modified in place).
  Verification: against the official module with identical weights, outputs and gradients are
  equal (bitwise for the forward with the official surface graph and deterministic kernels;
  the backward to float summation order); the full training step and whole-mesh inference
  through the driver hooks agree with the official AugmentedSimulator to float32 input
  rounding; the vectorised RadGr reproduces every edge of nodes with <= 8 neighbours and the
  official 8/degree selection frequencies otherwise. 5,196,804 parameters (= the official
  model). Every airfoil node of the 1000 AirfRANS meshes has >= 7 airfoil neighbours within
  r = 0.05, so RadGr's degree assert holds.

3-D (NASA-CRM-Env): NOT APPLICABLE. GeoMPNN's construction is specific to a 2-D airfoil in a
volume mesh (leading / trailing-edge frame with sinusoidal / spherical-harmonic embeddings,
surface-to-volume message passing); it has no 3-D surface-only form, so no NASA-CRM-Env row is
measured and no 3-D variant is invented. Model() raises on the aircraft geometry.
"""

_FILE = "Neural-Solver-Library/models/Custom.py"

_CONTENT = r"""import math
import copy
from typing import Dict

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from torch_geometric.data import Data, Batch
from torch_geometric.utils import scatter, degree
from torch_geometric.transforms import RadiusGraph
from torch_geometric.nn.norm.instance_norm import InstanceNorm as _PygInstanceNorm


class InstanceNorm(_PygInstanceNorm):
    # TaskKit speedup (implementation only): PyG's InstanceNorm for one graph (batch_size 1, no
    # running stats) with the per-graph mean / std broadcast by expand instead of index_select:
    # the same operations and an identical forward; the backward sums over nodes instead of an
    # atomic index_add of every node into one row.
    def forward(self, x, batch=None, batch_size=None):
        if batch is None or batch_size != 1 or self.running_mean is not None or self.running_var is not None:
            return super().forward(x, batch, batch_size)
        norm = degree(batch, batch_size, dtype=x.dtype).clamp_(min=1)
        norm = norm.view(-1, 1)
        mean = scatter(x, batch, dim=0, dim_size=batch_size, reduce='sum') / norm
        x = x - mean.expand(x.size(0), -1)
        var = scatter(x * x, batch, dim=0, dim_size=batch_size, reduce='sum')
        var = var / norm
        out = x / (var + self.eps).sqrt().expand(x.size(0), -1)
        if self.weight is not None and self.bias is not None:
            out = out * self.weight.view(1, -1) + self.bias.view(1, -1)
        return out

# ---------------------------------------------------------------------------
# GeoMPNN (Helwig, Zhang, Yu, Ji, arXiv:2412.09399), official code: divelab/AIRS @
# 594e8bad8cd0b24a207c818e09b39ccc0aebcd4d, OpenPDE/GeoMPNN/GeoMPNN/my_augmented_simulator.py.
# Lines 26-836 below are verbatim except the marked implementation-only speedups (the SH table is cut to the
# rows / columns that num_spherical = 8 reads); the Model wrapper at the end maps the
# AugmentedSimulator training / inference recipe onto this task's driver hooks.
# ---------------------------------------------------------------------------

VOLUME = 'volume'
SURFACE = 'surface'
SURFACE2VOLUME = 'surf2vol'

NOSE = "nose"
TAIL = "tail"
CLOSEST = "closest"

INLET = "inlet"
NORMAL = "normal"

CANONICAL_COORDS = "canonical_coords"
INLET_COORDS = "inlet_coords"

DIST = "dist"
ANGLE = "angle"
COORD = "coord"

def change_basis(coords, basis, eps=1e-12):
    numpy = False
    if isinstance(coords, np.ndarray):
        numpy = True
        coords = torch.from_numpy(coords)
    if isinstance(basis, np.ndarray):
        basis = torch.from_numpy(basis)
    assert basis.ndim == 1 and len(basis) == 2, basis.shape
    coords = coords / (basis.norm(dim=-1) + eps)
    y_proj = torch.stack([-basis[1], basis[0]])
    proj = torch.stack([basis, y_proj], dim=1)
    coords = coords.mm(proj)
    if numpy:
        coords = coords.numpy()
    return coords

class RadGr(torch.nn.Module):
    def __init__(self, r, max_num_neighbors):
        super(RadGr, self).__init__()
        self.r = r
        self.max_num_neighbors = max_num_neighbors
    
    def forward(self, data: Data):
        with torch.no_grad():
            data = copy.copy(data)  # TaskKit speedup (implementation only): shallow copy
            if self.r == 0:
                data.edge_index = torch.tensor([[], []], device=data.pos.device, dtype=torch.long)
                return data
            N = len(data.pos)
            dists = (data.pos.unsqueeze(0) - data.pos.unsqueeze(1)).norm(dim=-1)
            dists = dists + torch.diag(torch.ones(len(dists), device=dists.device) * self.r)
            max_neighb = (dists < self.r).sum(dim=1).max().item()
            source_dists, source_inds = dists.neg().topk(k=max_neighb, dim=1)
            source_dists = source_dists.neg()
            neighb_sizes = (source_dists < self.r).sum(dim=1)
            # TaskKit speedup (implementation only): vectorised neighbour subsample (same distribution)
            K = self.max_num_neighbors
            cols = torch.arange(max_neighb, device=dists.device)
            keys = torch.rand(N, max_neighb, device=dists.device)
            keys = keys.masked_fill(cols.unsqueeze(0) >= neighb_sizes.unsqueeze(1), 2.0)
            perm = keys.argsort(dim=-1)[:, :K]
            sample_inds = torch.where((neighb_sizes <= K).unsqueeze(1),
                                      torch.arange(K, device=dists.device).unsqueeze(0), perm)
            sample_inds = sample_inds.repeat(2, 1, 1)
            source_dists, source_inds = torch.stack([source_dists, source_inds]).gather(dim=-1, index=sample_inds)
            target_inds = torch.arange(N, device=dists.device).repeat_interleave(self.max_num_neighbors)
            edge_inds = torch.stack([source_inds.flatten(), target_inds]).long()
            mask = source_dists.flatten() < self.r
            edge_inds = edge_inds[:, mask]

            # correctness asserts of the official code: checked in the equivalence script

            data.edge_index = edge_inds
            return data
        
def get_radius_fn(manual: bool):
    if manual:
        radius_fn = RadGr
    else:
        try:
            radius_fn = RadiusGraph
            radius_fn(r=0)(data=Data(pos=torch.zeros(1)))
        except ImportError as e:
            radius_fn = RadGr
    return radius_fn
    
class SphericalHarmonicsEmbedding(torch.nn.Module):
    def __init__(self, num_spherical):
        super().__init__()
        coefs = [
            [0.282094791773878, 0, 0, 0, 0, 0, 0, 0, 0],
            [0, 0.48860251190292, 0, 0, 0, 0, 0, 0, 0],
            [-0.31539156525252, 0, 0.94617469575756, 0, 0, 0, 0, 0, 0],
            [0, -1.11952899777035, 0, 1.86588166295058, 0, 0, 0, 0, 0],
            [0.317356640745613, 0, -3.17356640745613, 0, 3.70249414203215, 0, 0, 0, 0],
            [0, 1.75425483680135, 0, -8.18652257173965, 0, 7.36787031456569, 0, 0, 0],
            [-0.317846011338142, 0, 6.67476623810098, 0, -20.024298714303, 0, 14.6844857238222, 0, 0],
            [0, -2.38994969192017, 0, 21.5095472272816, 0, -47.3210039000194, 0, 29.2939547952501, 0],
            [0.318036967204775, 0, -11.4493308193719, 0, 62.9713195065454, 0, -109.150287144679, 0, 58.4733681132208],
        ]
        assert num_spherical < len(coefs)  # official: < 65 (full 65 x 65 table); rows 0-8 kept
        self.num_spherical = num_spherical
        num_spherical += 1
        coefs = torch.tensor(coefs[1:num_spherical])[:, :num_spherical].T
        self.register_buffer("coefs", coefs)

    def forward(self, angle):
        n = len(angle)
        angle = torch.cat([angle, angle + torch.pi / 2])
        angle = angle.view(-1, 1)
        zero_order = torch.ones_like(angle)
        if self.num_spherical == 8 and angle.is_cuda:
            # TaskKit speedup (implementation only): cumprod of [1, c, ..., c] as explicit products in the
            # order of PyTorch's CUDA scan kernel (Sklansky): bitwise identical, much faster
            c = angle.cos()
            q = c * c
            qc = q * c
            qq = q * q
            qqqc = qq * qc
            cos = torch.cat([zero_order, c, q, qc, c * qc, q * qc, qc * qc, qqqc, c * qqqc], dim=-1)
        else:
            higher_order = angle.cos().repeat(1, self.num_spherical)
            cos = torch.cat([zero_order, higher_order], dim=-1).cumprod(dim=-1)
        sph = cos.mm(self.coefs)
        sph = sph.view(2 * n, -1)
        sph = torch.cat([sph[:n], sph[n:]], dim=1)
        return sph

def azimuth(x, y):
    return torch.arctan2(y, x)

def azimuth4(x, y):
    x_ = torch.stack([x, y, -x, -y], dim=-1)
    y_ = torch.stack([y, -x, -y, x], dim=-1)
    return torch.atan2(y_, x_)

class SinusoidalEmbedding(nn.Module):
    def __init__(self, n_channels: int, spacing: float, max_coord: float):
        super().__init__()
        self.spacing = spacing
        max_seq_len = max_coord / spacing
        div = math.ceil(max_seq_len * 4 / torch.pi)
        div = math.log(div) / (n_channels - 1)
        div = torch.exp(torch.arange(n_channels) * -div)
        self.register_buffer('div', div.unsqueeze(0))

    def forward(self, coords: torch.Tensor):
        # Create sinusoidal position embeddings
        # [same as those from the transformer](../../transformers/positional_encoding.html)
        #
        # \begin{align}
        # PE^{(1)}_{t,i} &= sin\Bigg(\frac{t}{10000^{\frac{i}{d - 1}}}\Bigg) \\
        # PE^{(2)}_{t,i} &= cos\Bigg(\frac{t}{10000^{\frac{i}{d - 1}}}\Bigg)
        # \end{align}
        #
        # where $d$ is `half_dim`
        n = len(coords)
        coords = coords.flatten() / self.spacing
        emb = coords.unsqueeze(1) * self.div
        emb = torch.cat((emb.sin(), emb.cos()), dim=1)
        emb = emb.unflatten(dim=0, sizes=(n, -1)).flatten(1)
        return emb

class EmbAngle(torch.nn.Module):
    def __init__(self, angle_type, angle_args, change_basis, get_dim=False):
        super(EmbAngle, self).__init__()
        self.angle_type = angle_type
        self.change_basis = change_basis
        match angle_type:
            case "azi":
                self.dim = 1
            case "azi4":
                self.dim = 4
            case "sph" | "sph4":
                if not get_dim:
                    self.angle_emb = SphericalHarmonicsEmbedding(angle_args["num_spherical"])
                self.dim = 2 * angle_args["num_spherical"]
                if angle_type == "sph4":
                    self.dim *= 4
            case "null":
                self.dim = 0
            case _:
                raise ValueError(f"Invalid angle_type: {angle_type}")
    
    def forward(self, coords, basis=None):
        if self.change_basis:
            assert basis is not None
            coords = change_basis(coords, basis)
        else:
            assert basis is None
        x, y = coords[:, 0], coords[:, 1]
        match self.angle_type:
            case "azi" | "sph": 
                angle = azimuth(x, y).unsqueeze(1)
                if self.angle_type == "azi":
                    return angle
                return self.angle_emb(angle)
            case "azi4" | "sph4":
                angle = azimuth4(x, y)
                if self.angle_type == "azi4":
                    return angle
                return self.angle_emb(angle)
            case "null":
                return coords[:, :0]
            case _:
                raise ValueError(f"Invalid angle_type: {self.angle_type}")            

class EmbDist(torch.nn.Module):
    def __init__(self, dist_type, dist_args, get_dim=False):
        super(EmbDist, self).__init__()
        self.dist_type = dist_type
        match dist_type:
            case "identity":
                self.dim = 1
            case "sine":
                self.dim = 2 * dist_args["dim"] + 1 
                self.dist_fn = SinusoidalEmbedding(n_channels=dist_args["dim"],
                                                   spacing=dist_args["spacing"],
                                                   max_coord=dist_args["max_coord"])
            case _:
                raise ValueError(f"Invalid dist_type: {dist_type}")

    def forward(self, dist):
        match self.dist_type:
            case "identity":
                return dist
            case "sine":
                return torch.cat([dist, self.dist_fn(dist)], dim=1)
            case _:
                raise ValueError(f"Invalid dist_type: {self.dist_type}")

class EmbCoords(torch.nn.Module):
    def __init__(self, coords_type, coords_args, change_basis, get_dim=False):
        super(EmbCoords, self).__init__()
        self.coords_type = coords_type
        self.change_basis = change_basis
        match coords_type:
            case "identity":
                self.dim = 2
            case "sine":
                self.dim = 2 + 4 * coords_args["dim"]
                if not get_dim:
                    self.coord_fn = SinusoidalEmbedding(n_channels=coords_args["dim"],
                                                        spacing=coords_args["spacing"],
                                                        max_coord=coords_args["max_coord"])
            case _:
                raise ValueError(f"Invalid dist_type: {coords_type}")

    def forward(self, coords, basis=None):
        if self.change_basis:
            assert basis is not None
            coords = change_basis(coords=coords, basis=basis)
        else:
            assert basis is None
        match self.coords_type:
            case "identity":
                return coords
            case "sine":
                return torch.cat([coords, self.coord_fn(coords)], dim=-1)

class MLP(torch.nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim, activation, norm):
        '''
        3 layer MLP

        Args:
            input_dim: # input layer nodes
            hidden_dim: # hidden layer nodes
            output_dim: # output layer nodes
            activation: activation function
            layer_norm: bool; if True, apply LayerNorm to output
        '''
        super(MLP, self).__init__()
        self.lin1 = torch.nn.Linear(input_dim, hidden_dim)
        self.lin2 = torch.nn.Linear(hidden_dim, output_dim)

        self.activation = activation
        self.prenorm = self.preActnorm = self.postActnorm = self.postnorm = None
        self.norm = True
        match norm:
            case None | False:
                self.norm = False
            case "pre":
                self.prenorm = InstanceNorm(input_dim, affine=True)
            case "post":
                self.postnorm = InstanceNorm(output_dim, affine=True)
            case "preAct":
                self.preActnorm = InstanceNorm(hidden_dim, affine=True)
            case "postAct":
                self.postActnorm = InstanceNorm(hidden_dim, affine=True)
            case _:
                raise ValueError(f"Unknown norm {norm}")

    def forward(self, x, batch=None):
        if self.norm:
            assert batch is not None
            assert len(batch) == len(x)
        if self.prenorm:
            x = self.prenorm(x, batch=batch, batch_size=1)        
        x = self.lin1(x)
        if self.preActnorm:
            x = self.preActnorm(x, batch=batch, batch_size=1)
        x = self.activation(x)
        if self.postActnorm:
            x = self.postActnorm(x, batch=batch, batch_size=1)
        x = self.lin2(x)
        if self.postnorm:
            x = self.postnorm(x, batch=batch, batch_size=1)
        return x
    
    
class EdgeModel(torch.nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim, norm):
        '''
        Update function for edges: 3-layer MLP with ReLU activation

        Args:
            input_dim: # input layer nodes
            hidden_dim: # hidden layer nodes
            output_dim: # output layer nodes
        '''

        super(EdgeModel, self).__init__()
        self.norm = norm
        self.edge_mlp = MLP(input_dim=input_dim, hidden_dim=hidden_dim, output_dim=output_dim, activation=F.relu, norm=norm)

    def forward(self, x_source, x_target, edge_index, edge_attr, batch):
        source_ind, target_ind = edge_index
        # TaskKit speedup (implementation only): index_select (identical forward, faster backward)
        out = torch.cat([x_source.index_select(0, source_ind), x_target.index_select(0, target_ind), edge_attr], 1)
        if self.norm:
            assert len(batch.unique() == 1), "Batch not supported"
            batch = torch.zeros(len(out), device=out.device, dtype=torch.long)
        else:
            batch = None
        return self.edge_mlp(out, batch=batch)

class NodeModel(torch.nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim, norm):
        '''
        Update node embeddings: 3 layer MLP with ReLU activation

        Args:
            input_dim: # input layer nodes
            hidden_dim: # hidden layer nodes
            output_dim: # output layer nodes
        '''

        # init the super class and the node update function
        super(NodeModel, self).__init__()
        self.node_mlp = MLP(input_dim=input_dim, hidden_dim=hidden_dim, output_dim=output_dim, activation=F.relu, norm=norm)

    def forward(self, x_target, edge_index, edge_attr, batch):
        # TODO: cat out versus add; sum versus mean aggregation
        if edge_attr is not None:
            _source_ind, target_ind = edge_index 
            out = scatter(src=edge_attr, index=target_ind, dim=0, dim_size=len(x_target), reduce="mean")
            out = torch.cat([x_target, out], dim=1)
        else:
            out = x_target
        return self.node_mlp(out, batch=batch)

class Processor(torch.nn.Module):
    def __init__(self, edge_input_dim, edge_hidden_dim, edge_output_dim, node_input_dim, node_hidden_dim, node_output_dim, independent, norm, mlp_norm, edge_norm):
        '''
        Graph Network layer; one step of message passing to update node and edge embeddings

        Args:
            edge_input_dim: # input layer nodes for edge update function
            edge_hidden_dim: # hidden layer nodes for edge update function
            edge_output_dim: # output layer nodes for edge update function
            node_input_dim: # input layer nodes for node update function
            node_hidden_dim: # hidden layer nodes for node update function
            node_output_dim: # output layer nodes for node update function
        '''
        super(Processor, self).__init__()
        self.independent = independent
        if independent:
            node_update_dim = node_input_dim
        else:
            edge_mlp_norm = mlp_norm if edge_norm else None
            node_update_dim = node_input_dim + edge_output_dim
            self.edge_model = EdgeModel(node_input_dim * 2 + edge_input_dim, edge_hidden_dim, edge_output_dim, norm=edge_mlp_norm)
        self.node_model = NodeModel(node_update_dim, node_hidden_dim, node_output_dim, norm=mlp_norm)
        if norm:
            self.norm = InstanceNorm(node_output_dim, affine=True)
        else:
            self.norm = None

    def forward(self, x_source, x_target, edge_index, edge_attr, batch):
        if not self.independent:
            edge_out = self.edge_model(x_source=x_source, x_target=x_target, edge_index=edge_index, edge_attr=edge_attr, batch=batch)
            edge_attr = edge_attr + edge_out
        x_out = self.node_model(x_target=x_target, edge_index=edge_index, edge_attr=edge_attr, batch=batch)
        x_target = x_target + x_out
        if self.norm:
            assert batch is not None
            assert len(batch) == len(x_target)
            x_target = self.norm(x_target, batch=batch, batch_size=1)
        return x_target, edge_attr

class GNN(torch.nn.Module):
    def __init__(self, hparams: Dict, field: str):
        super().__init__()
        self.hparams = hparams

        # determine whether to use inlet coordinate system
        use_inlet_coords = field in ["turbulent_viscosity", "pressure"]
        self.pre_emb = True

        # angle, coordinate, and distance embeddings
        self.canonical_coords = self.hparams["canonical_coords"] or (self.hparams["inlet_coords"] and not use_inlet_coords)
        self.inlet_coords = self.hparams["inlet_coords"] and use_inlet_coords
        num_systems = self.canonical_coords + self.inlet_coords
        assert num_systems > 0
        ang_args = dict(num_spherical=hparams["ang_basis"])
        dist_args = dict(dim=hparams["dist_basis"],
                         spacing=hparams["coord_spacing"],
                         max_coord=hparams["coord_max"])
        coord_args = dict(dim=hparams["coord_basis"],
                          spacing=hparams["coord_spacing"],
                          max_coord=hparams["coord_max"])
        self.angle_fn = nn.ModuleDict()
        self.coord_fn = nn.ModuleDict()
        self.dist_fn = EmbDist(dist_type=self.hparams["dist"],
                               dist_args=dist_args)
        dist_dim = self.dist_fn.dim
        if self.canonical_coords:
            self.angle_fn[CANONICAL_COORDS] = EmbAngle(angle_type=self.hparams["angles"],
                                                       angle_args=ang_args,
                                                       change_basis=False)
            self.coord_fn[CANONICAL_COORDS] = EmbCoords(coords_type=self.hparams["coords"],
                                                        coords_args=coord_args,
                                                        change_basis=False)
            coords_dim = self.coord_fn[CANONICAL_COORDS].dim
            angle_dim = self.angle_fn[CANONICAL_COORDS].dim

        if self.inlet_coords:
            self.angle_fn[INLET_COORDS] = EmbAngle(angle_type=self.hparams["angles"],
                                                   angle_args=ang_args,
                                                   change_basis=True)
            self.coord_fn[INLET_COORDS] = EmbCoords(coords_type=self.hparams["coords"],
                                                    coords_args=coord_args,
                                                    change_basis=True)
            coords_dim = self.coord_fn[INLET_COORDS].dim
            angle_dim = self.angle_fn[INLET_COORDS].dim
        
        # change of basis for inlets and normals
        if self.inlet_coords:
            self.cob_fn = EmbCoords(coords_type="identity", 
                                    change_basis=True, 
                                    coords_args=dict())

        # compute number of dimensions in input angle, distance, and coordinate embeddings
        self.edge_dim = dist_dim + num_systems * (angle_dim + coords_dim)

        # radius graphs
        self.surf_spacing = hparams["surf_spacing"]
        self.surf_radius = hparams["surf_radius"]
        self.vol_radius = hparams["vol_radius"]
        self.surf_max_num_neighbors = hparams["surf_max_num_neighbors"]
        self.vol_max_num_neighbors = hparams["vol_max_num_neighbors"]
        self.s2v_max_num_neighbors = hparams["s2v_max_num_neighbors"]
        surface_radius_fn = get_radius_fn(manual=hparams["manual_radius"])
        self.radius_graph_surface = surface_radius_fn(r=self.surf_radius, max_num_neighbors=self.surf_max_num_neighbors)
        volume_manual = hparams["manual_radius"] and (self.vol_radius == 0)
        volume_radius_fn = get_radius_fn(manual=volume_manual)
        self.radius_graph_volume = volume_radius_fn(r=self.vol_radius, max_num_neighbors=self.vol_max_num_neighbors)

        # model size
        self.num_layers = hparams["num_layers"]
        hidden_dim = hparams["hidden_dim"]

        self.node_embedding = nn.ModuleDict()
        self.edge_embedding = nn.ModuleDict()
        self.processor = nn.ModuleDict()

        proc_norm = False
        mlp_norm = None
        match hparams["norm_type"]:
            case "proc":
                proc_norm = True
            case "mlp_pre":
                mlp_norm = "pre"
            case "mlp_post":
                mlp_norm = "post"
            case "mlp_preAct":
                mlp_norm = "preAct"
            case "mlp_postAct":
                mlp_norm = "postAct"
            case _:
                raise ValueError(f"Unknown norm type: {hparams['norm_type']}")

        # define coordinate systems for which polar and cartesian coordinates will be included as node features
        self.distance_systems = [NOSE, CLOSEST]
        self.coordinate_systems = [NOSE]
        self.angle_systems = [NOSE]
        if hparams["tail_coords"]:
            self.coordinate_systems.append(TAIL)
            self.angle_systems.append(TAIL)
            self.distance_systems.append(TAIL)
        if hparams["closest_coords"]:
            self.coordinate_systems.append(CLOSEST)
            self.angle_systems.append(CLOSEST)

        # compute number of dimensions in angle, distance, and coordinate embeddings
        self.node_dim = sum([len(self.angle_systems) * angle_dim * num_systems, 
                             len(self.coordinate_systems) * coords_dim * num_systems,
                             len(self.distance_systems) * dist_dim, 
                             2, 2 * num_systems])  # for inlet and normal vectors

        self.independence_map = {
            VOLUME: self.radius_graph_volume.r == 0,
            SURFACE: self.radius_graph_surface.r == 0,
            SURFACE2VOLUME: self.s2v_max_num_neighbors == 0
        }

        # init encoders and processors for each graph
        for graph_name in VOLUME, SURFACE, SURFACE2VOLUME:
            surf2vol = graph_name == SURFACE2VOLUME
            surf = graph_name == SURFACE
            independent = self.independence_map[graph_name]
            
            # node embedding
            if not surf2vol and not (surf and self.independence_map[SURFACE2VOLUME]):
                self.node_embedding[graph_name] = MLP(input_dim=self.node_dim,
                                                      hidden_dim=hidden_dim,
                                                      output_dim=hidden_dim,
                                                      activation=F.relu,
                                                      norm=None)                    

            # edge embedding
            if not independent:
                self.edge_embedding[graph_name] = MLP(input_dim=self.edge_dim,
                                                      hidden_dim=hidden_dim,
                                                      output_dim=hidden_dim,
                                                      activation=F.relu,
                                                      norm=None)

            # processor
            if not (surf and self.independence_map[SURFACE2VOLUME]):
                self.processor[graph_name] = torch.nn.ModuleList([
                    Processor(
                        edge_input_dim=hidden_dim,
                        edge_hidden_dim=hidden_dim,
                        edge_output_dim=hidden_dim,
                        node_input_dim=hidden_dim,
                        node_hidden_dim=hidden_dim,
                        node_output_dim=hidden_dim,
                        independent=independent,
                        norm=proc_norm if i < self.num_layers - 1 else False,
                        mlp_norm=mlp_norm,
                        edge_norm=hparams["edge_norm"],
                        ) for i in range(self.num_layers)
                        ])
            
        # decoder
        self.mlp_out = nn.Sequential(nn.Linear(hidden_dim + self.node_dim, 1024),
                                     nn.ReLU(),
                                     nn.Linear(1024, 512),
                                     nn.ReLU(),
                                     nn.Linear(512, hparams["target_dim"]))

    def forward(self, batch_: Dict[str, Data]):
        
        # get edges for each graph
        batch = {graph_name: copy.copy(graph) for graph_name, graph in batch_.items()}  # TaskKit speedup (implementation only): shallow copy
        if not self.pre_emb:
            batch = self.preprocess(batch)
        x = dict()

        # encode nodes and edges
        edge_index = dict()
        edge_attr = dict()
        batch_idx = dict()
        for graph_name in VOLUME, SURFACE, SURFACE2VOLUME:
            surf2vol = graph_name == SURFACE2VOLUME
            surf = graph_name == SURFACE
            independent = self.independence_map[graph_name]
            if not surf2vol and not (surf and self.independence_map[SURFACE2VOLUME]):
                node_embedding = self.node_embedding[graph_name]
                x[graph_name] = node_embedding(batch[graph_name].x)
            else:
                x[graph_name] = None
            if not independent:
                edge_embedding = self.edge_embedding[graph_name]
                edge_attr[graph_name] = edge_embedding(batch[graph_name].edge_attr)
                edge_index[graph_name] = batch[graph_name].edge_index
            else:
                edge_attr[graph_name] = edge_index[graph_name] = None
            batch_idx[graph_name] = batch[graph_name].batch

        # surface graph message passing to encode geometry of airfoil
        if not self.independence_map[SURFACE2VOLUME]:
            for processor in self.processor[SURFACE]:
                x[SURFACE], edge_attr[SURFACE] = processor(x_source=x[SURFACE],
                                                           x_target=x[SURFACE], 
                                                           edge_index=edge_index[SURFACE], 
                                                           edge_attr=edge_attr[SURFACE], 
                                                           batch=batch_idx[SURFACE])

        # surface to volume message passing
        for i in range(len(self.processor[VOLUME])):
            vol_processor = self.processor[VOLUME][i]
            s2v_processor = self.processor[SURFACE2VOLUME][i]

            x[VOLUME], edge_attr[VOLUME] = vol_processor(x_source=x[VOLUME],
                                                         x_target=x[VOLUME],
                                                         edge_index=edge_index[VOLUME],
                                                         edge_attr=edge_attr[VOLUME],
                                                         batch=batch_idx[VOLUME])
            x[VOLUME], edge_attr[SURFACE2VOLUME] = s2v_processor(x_source=x[SURFACE],
                                                                 x_target=x[VOLUME],
                                                                 edge_index=edge_index[SURFACE2VOLUME],
                                                                 edge_attr=edge_attr[SURFACE2VOLUME],
                                                                 batch=batch_idx[VOLUME])

        return self.mlp_out(torch.cat([x[VOLUME], batch[VOLUME].x], dim=-1))
    
    def preprocess(self, batch: Dict):
        for graph_name, graph in batch.items():
            assert len(graph) == 1, "Batch not supported"
            if graph_name == SURFACE2VOLUME:
                continue

            # add inlet vel and surface normal as node feature
            # surface normal can be computed with respect to canonical and inlet velocity coordinate systems
            features = [graph.x]
            if self.canonical_coords:
                features.append(graph.surface_normal)
            if self.inlet_coords:
                cob_surf_normals = self.cob_fn(coords=graph.surface_normal, basis=graph.inlet_vel[0])
                features.append(cob_surf_normals)
            graph.x = torch.cat(features, dim=-1)

        # compute edges and embed coordinates
        batch = self.get_edges(batch)
        batch[VOLUME] = self.coords_emb(batch=batch, graph_name=VOLUME)
        if not self.independence_map[SURFACE2VOLUME]:
            batch[SURFACE] = self.coords_emb(batch=batch, graph_name=SURFACE)

        return batch

    def coords_emb(self, batch: Data, graph_name: str):
        graph = batch[graph_name]
        assert len(graph) == 1, "Batch not supported"
        
        # embed distances
        distances = graph.dist
        emb_dists = []
        for distance_system in self.distance_systems:
            dist = distances[distance_system]
            emb_dist = self.dist_fn(dist)
            emb_dists.append(emb_dist) 
        emb_dists = torch.cat(emb_dists, dim=-1)
        
        # embed angles
        coords = graph.coords
        emb_angles = []
        basis = graph.inlet_vel[0]
        for angle_system in self.angle_systems:
            coord = coords[angle_system]
            if self.canonical_coords:
                emb_angle_canonical = self.angle_fn[CANONICAL_COORDS](coord)
                emb_angles.append(emb_angle_canonical)
            if self.inlet_coords:
                emb_angle_inlet = self.angle_fn[INLET_COORDS](coord, basis)
                emb_angles.append(emb_angle_inlet)
        emb_angles = torch.cat(emb_angles, dim=-1)

        # embed coords
        emb_coords = []
        for coord_system in self.coordinate_systems:
            coord = coords[coord_system]
            if self.canonical_coords:
                emb_coord_canonical = self.coord_fn[CANONICAL_COORDS](coord)
                emb_coords.append(emb_coord_canonical)
            if self.inlet_coords:
                emb_coord_inlet = self.coord_fn[INLET_COORDS](coord, basis)
                emb_coords.append(emb_coord_inlet)
        emb_coords = torch.cat(emb_coords, dim=-1)

        graph.x = torch.cat([graph.x, emb_dists, emb_angles, emb_coords], dim=-1)

        return graph

    def get_edges(self, batch: Dict[str, Data]):
        volume_graph, surface_graph = batch[VOLUME], batch[SURFACE]
        basis = volume_graph.inlet_vel[0]
        surf2vol = Data()
        if not self.independence_map[SURFACE2VOLUME]:
            with torch.no_grad():
                # for each volume node, find closest surface nodes
                assert len(volume_graph) == 1, f"Not implemented for batched graphs: {len(volume_graph)}"
                dists = (surface_graph.pos.unsqueeze(0) - volume_graph.pos.unsqueeze(1)).norm(dim=-1)
                surface_source = dists.neg().topk(k=self.s2v_max_num_neighbors * self.surf_spacing, dim=1).indices[:, ::self.surf_spacing].flatten()
                volume_target = torch.arange(len(dists), device=dists.device).repeat_interleave(self.s2v_max_num_neighbors)

            # features for s2v edges
            surf2vol_displacement = surface_graph.pos[surface_source] - volume_graph.pos[volume_target]
            surf2vol_attr = self.get_edge_attr(displacement=surf2vol_displacement, basis=basis)

            # construct s2v graph
            surf2vol_indices = torch.stack([surface_source, volume_target])
            surf2vol = Data(edge_index=surf2vol_indices,
                            edge_attr=surf2vol_attr,
                            batch=surface_graph.batch)

        # construct surface graph
        surface_graph = self.radius_graph_surface(surface_graph)
        if not self.independence_map[SURFACE]:
            source_ind, target_ind = surface_graph.edge_index
            surf_displacement = (surface_graph.pos[source_ind] - surface_graph.pos[target_ind]) / self.surf_radius
            surface_graph.edge_attr = self.get_edge_attr(displacement=surf_displacement, basis=basis)
        
        # construct volume graph
        volume_graph = self.radius_graph_volume(volume_graph)
        if not self.independence_map[VOLUME]:
            source_ind, target_ind = volume_graph.edge_index
            vol_displacement = (volume_graph.pos[source_ind] - volume_graph.pos[target_ind]) / self.vol_radius
            volume_graph.edge_attr = self.get_edge_attr(displacement=vol_displacement, basis=basis)
            
        return {SURFACE2VOLUME: surf2vol, SURFACE: surface_graph, VOLUME: volume_graph}

    def get_edge_attr(self, displacement: torch.Tensor, basis: torch.Tensor):
        dist = displacement.norm(dim=1).unsqueeze(1)
        dist = self.dist_fn(dist)
        edge_attr = [dist]
        if self.canonical_coords:
            canonical_displacement = self.coord_fn[CANONICAL_COORDS](coords=displacement)
            canonical_angles = self.angle_fn[CANONICAL_COORDS](coords=displacement)
            edge_attr.extend([canonical_displacement, canonical_angles])
        if self.inlet_coords:
            inlet_displacement = self.coord_fn[INLET_COORDS](coords=displacement, basis=basis)
            inlet_angles = self.angle_fn[INLET_COORDS](coords=displacement, basis=basis)
            edge_attr.extend([inlet_displacement, inlet_angles])
        edge_attr = torch.cat(edge_attr, dim=1)
        return edge_attr

class LogScale(nn.Module):
    def __init__(self):
        super().__init__()

    def scale(self, x):
        numpy = False
        if isinstance(x, np.ndarray):
            numpy = True
            x = torch.from_numpy(x)
        x = torch.sign(x) * torch.log(torch.abs(x) + 1)
        if numpy:
            x = x.numpy()
        return x
    
    def unscale(self, x):
        numpy = False
        if isinstance(x, np.ndarray):
            numpy = True
            x = torch.from_numpy(x)
        neg_mask = x < 0
        x = torch.exp(torch.sign(x) * x)
        x[neg_mask] = 1 - x[neg_mask]
        x[~neg_mask] = x[~neg_mask] - 1
        if numpy:
            x = x.numpy()
        return x


# lips/dataset/scaler/standard_scaler_iterative.py:9-27 (lips-benchmark 0.2.7), verbatim: the
# statistics the official code fits its (log-)pressure scaler with.
def iterative_fit(data,chunk_sizes):
    start_index = 0
    mean = 0
    for chunk_size in chunk_sizes:
        data_chunk_indices = range(start_index,start_index+chunk_size)
        data_chunk_x = data[data_chunk_indices,:]
        start_index += chunk_size
        lenght = start_index
        mean += (np.sum(data_chunk_x,axis = 0) - mean*chunk_size)/lenght
    start_index = 0
    standard_dev = 0
    for chunk_size in chunk_sizes:
        data_chunk_indices = range(start_index,start_index+chunk_size)
        data_chunk_x = data[data_chunk_indices,:]
        start_index+= chunk_size
        lenght = start_index
        standard_dev +=(np.sum((data_chunk_x - mean)**2,axis = 0) - standard_dev*chunk_size)/lenght
    standard_dev = np.sqrt(standard_dev)
    return mean,standard_dev


# =====================================================================
# TaskKit wrapper: the official AugmentedSimulator recipe through the driver hooks.
# =====================================================================
# GeoMPNN/parameters.json "simulator_extra_parameters" (the official configuration), verbatim.
# nb_epochs is the official 600; the task's fixed budget (cfg.epochs) is used instead.
GEOMPNN_HPARAMS = {
    "hidden_dim": 64,
    "target_dim": 1,
    "num_layers": 4,
    "batch_size": 1,
    "vol_radius": 0.0,
    "vol_max_num_neighbors": 8,
    "surf_radius": 0.05,
    "surf_max_num_neighbors": 8,
    "surf_spacing": 1,
    "s2v_max_num_neighbors": 8,
    "nb_epochs": 600,
    "lr": 0.001,
    "subsampling": 32000,
    "log_every": 50,
    "eval_every": 20,
    "criterion": "MSE",
    "manual_radius": True,
    "ang_basis": 8,
    "dist_basis": 8,
    "coord_basis": 8,
    "coord_spacing": 0.001,
    "coord_max": 8,
    "angles": "sph4",
    "dist": "sine",
    "coords": "sine",
    "canonical_coords": True,
    "inlet_coords": True,
    "tail_coords": True,
    "closest_coords": False,
    "norm_type": "mlp_post",
    "edge_norm": False,
    "ensemble_size": 1,
    "vel_surf_weight": 0,
    "pres_surf_weight": 0,
    "visc_surf_weight": 0,
    "logscale_pressure": True,
    "clamp_pressure": False,
}

# benchmark.train_dataset._attr_y of the LIPS AirfRANS dataset = the driver's [u, v, p, nut]
TARGET_NAMES = ('x-velocity', 'y-velocity', 'pressure', 'turbulent_viscosity')
PRESSURE_IDX = 2


class Model(nn.Module):
    # GeoMPNN has no volume edges (vol_radius 0): the driver builds no radius graph (geo=None)
    uses_radius_graph = False

    def __init__(self, args):
        super(Model, self).__init__()
        self.__name__ = 'Custom'
        self.args = args
        if getattr(args, "geometry", "airfoil") == "aircraft":
            # GeoMPNN's construction is specific to a 2-D airfoil in a volume mesh (leading /
            # trailing-edge frame, surface-to-volume message passing); it has no 3-D surface-only
            # form, so this baseline has no 3-D row (not applicable, not ported).
            raise NotImplementedError("GeoMPNN has no 3-D surface-only form (not applicable to the 3-D surface setting)")
        self.hparams = dict(GEOMPNN_HPARAMS)
        self.target_names = TARGET_NAMES
        self.ensemble_size = self.hparams["ensemble_size"]
        assert self.ensemble_size == 1, "the official configuration trains one member"
        assert self.hparams["criterion"] == "MSE" and self.hparams["logscale_pressure"]
        assert not self.hparams["clamp_pressure"]
        assert max(self.hparams["vel_surf_weight"], self.hparams["pres_surf_weight"],
                   self.hparams["visc_surf_weight"]) == 0
        # my_augmented_simulator.py:885-888: one GNN per target field
        self.model = torch.nn.ModuleList([
            torch.nn.ModuleDict({
                target: GNN(self.hparams, field=target) for target in self.target_names
                }) for _ in range(self.ensemble_size)])
        self.log_scale = LogScale()
        self._stats = None      # driver normalisation: x_mean, x_std, y_mean, y_std
        self._log_p = None      # (mean, std) of the log-scaled training pressure
        self._dev_stats = {}
        self._pending = None    # (selected nodes, positions of the volume sample among them)
        self._vol_pos = None

    # ------------------------------------------------------------- statistics
    def set_normalization(self, stats):
        self._stats = {k: np.asarray(stats[k], dtype=np.float32) for k in ("x_mean", "x_std", "y_mean", "y_std")}
        self._dev_stats = {}

    def set_training_set(self, sims):
        # my_augmented_simulator.py:959,970-971: log_pressure_scaler fitted on the log-scaled
        # pressure of every node of every training simulation (lips StandardScalerIterative.fit,
        # incl. its std clamp)
        chunk_sizes = [len(s[0]) for s in sims]
        pressure = np.concatenate([np.asarray(s[2][:, PRESSURE_IDX:PRESSURE_IDX + 1], dtype=np.float32)
                                   for s in sims])
        log_pressure = self.log_scale.scale(pressure)
        mean, std = iterative_fit(data=log_pressure, chunk_sizes=chunk_sizes)
        std[np.abs(std) <= 1e-6] = 1
        self._log_p = (float(mean.item()), float(std.item()))
        self._dev_stats = {}
        print(f"GeoMPNN log-pressure scaler: mean {self._log_p[0]:.6e} std {self._log_p[1]:.6e} "
              f"({len(sims)} simulations)", flush=True)

    def _dstats(self, device):
        key = str(device)
        if key not in self._dev_stats:
            assert self._stats is not None and self._log_p is not None, \
                "set_normalization and set_training_set must be called first"
            d = {k: torch.as_tensor(v, device=device) for k, v in self._stats.items()}
            d["log_mean"], d["log_std"] = self._log_p
            self._dev_stats[key] = d
        return self._dev_stats[key]

    # ------------------------------------------------------------- graphs
    def _graphs(self, pos, fx, surf, vol_idx):
        '''my_augmented_simulator.py:1004-1049 (process_dataset, one simulation) and 1267-1281
        (prep_loader) on the driver's inputs. pos: physical coordinates; fx: driver-normalised
        [x, y, u_inf cos a, u_inf sin a, -implicit_distance, -n_x, -n_y].'''
        st = self._dstats(fx.device)
        xm, xs = st["x_mean"], st["x_std"]
        simulation_positions = pos.float()
        simulation_surface = surf.bool()
        # LIPS normalises the inlet velocity with the training-set mean / std (scaler.fit_transform,
        # lines 963, 1016): the driver's fx[:, 2:4] are that quantity.
        simulation_features = fx[:, 2:4].float()
        # line 953 / 1006: inlet_vel = the physical inlet velocity (the change-of-basis vector)
        inlet_vel = fx[:, 2:4] * (xs[2:4] + 1e-8) + xm[2:4]
        # line 956 / 1007: LIPS normals are un-normalised (no_norm_x) and are airfrans
        # Simulation.normals = +aerofoil 'Normals' on airfoil nodes; the driver feeds
        # -Normals (the AirfRANS / Transolver dataset.py convention), so the sign flips back.
        surface_normal = -(fx[:, 5:7] * (xs[5:7] + 1e-8) + xm[5:7])
        surface_normal = torch.where(simulation_surface.unsqueeze(1), surface_normal,
                                     torch.zeros_like(surface_normal))

        # cartesian coordinates and distances stored for later embedding
        coords = dict()
        distances = dict()

        # nose coordinate system
        surf_coords = simulation_positions[simulation_surface]
        leftmost = surf_coords[surf_coords[:, 0].argmin()]
        leftmost_displacement = simulation_positions - leftmost
        leftmost_dist = leftmost_displacement.norm(dim=-1).unsqueeze(-1)
        distances[NOSE] = leftmost_dist
        coords[NOSE] = leftmost_displacement

        # tail coordinate system
        if self.hparams["tail_coords"]:
            rightmost = surf_coords[surf_coords[:,0].argmax()]
            rightmost_displacement = simulation_positions - rightmost
            rightmost_dist = rightmost_displacement.norm(dim=-1).unsqueeze(-1)
            distances[TAIL] = rightmost_dist
            coords[TAIL] = rightmost_displacement

        with torch.no_grad():
            closest_surf_ind = (simulation_positions.unsqueeze(0) - surf_coords.unsqueeze(1)).norm(dim=-1).argmin(dim=0)
        closest_displacement = simulation_positions - surf_coords[closest_surf_ind]
        closest_dist = closest_displacement.norm(dim=-1).unsqueeze(-1)
        distances[CLOSEST] = closest_dist
        if self.hparams["closest_coords"]:
            coords[CLOSEST] = closest_displacement

        data = Data(pos=simulation_positions,
                    x=simulation_features,
                    dist=distances,
                    coords=coords,
                    surf=simulation_surface,
                    inlet_vel=inlet_vel,
                    surface_normal=surface_normal)

        # prep_loader: VOLUME = the sampled nodes (all nodes at inference), SURFACE = every
        # airfoil node
        surface_idx = torch.where(data.surf)[0]
        indices = {VOLUME: vol_idx, SURFACE: surface_idx}
        graphs = dict()
        for loader_name, loader_idx in indices.items():
            data_sampled = copy.copy(data)   # TaskKit speedup (implementation only): shallow copy
            if loader_idx is not None:
                data_sampled.pos = data_sampled.pos[loader_idx]
                data_sampled.x = data_sampled.x[loader_idx]
                data_sampled.surf = data_sampled.surf[loader_idx]
                data_sampled.inlet_vel = data_sampled.inlet_vel[loader_idx]
                data_sampled.surface_normal = data_sampled.surface_normal[loader_idx]
                data_sampled.dist = {coord_system: dist[loader_idx] for coord_system, dist in data_sampled.dist.items()}
                data_sampled.coords = {coord_system: coords[loader_idx] for coord_system, coords in data_sampled.coords.items()}
            graphs[loader_name] = Batch.from_data_list([data_sampled])   # DataLoader(batch_size=1)
        return graphs

    def _geompnn(self, pos, fx, surf, vol_idx):
        '''my_augmented_simulator.py:1157-1213 (epoch): the x/y-velocity models share one
        preprocessed input, the pressure/viscosity models another. Returns (N_vol, 4) in the
        official target space [u, v, log-pressure, nut], each normalised.'''
        data_clone = self._graphs(pos, fx, surf, vol_idx)
        input_type = inputs = None
        member_idx = 0
        out = []
        for target_idx, target in enumerate(self.target_names):
            model = self.model[member_idx][target]
            preprocess = False
            match target:
                case "x-velocity" | "y-velocity":
                    if input_type != "vel":
                        input_type = "vel"
                        preprocess = True
                case "turbulent_viscosity" | "pressure":
                    if input_type != "presVisc":
                        input_type = "presVisc"
                        preprocess = True
                case _:
                    raise ValueError(target)
            if preprocess:
                # TaskKit speedup (implementation only): shallow copies (preprocess only re-assigns attributes)
                inputs = {name: copy.copy(graph) for name, graph in data_clone.items()}
                inputs = model.preprocess(inputs)
            pred = model(inputs)
            out.append(pred)
        return torch.cat(out, dim=1)

    def _to_driver_space(self, out):
        # log2normalized_pressure (lines 1118-1132, clamp off), then the driver's (p - mean) / (std + 1e-8)
        st = self._dstats(out.device)
        o = out.clone()
        log_pressure = out[:, PRESSURE_IDX:PRESSURE_IDX + 1] * st["log_std"] + st["log_mean"]
        pressure = self.log_scale.unscale(log_pressure)
        o[:, PRESSURE_IDX:PRESSURE_IDX + 1] = (pressure - st["y_mean"][PRESSURE_IDX]) / (st["y_std"][PRESSURE_IDX] + 1e-8)
        return o

    # ------------------------------------------------------------- driver hooks
    def select_training_nodes(self, pos, surf, rng):
        # prep_loader (line 1263): random.sample(range(len(data.y)), subsampling), uniform over the
        # whole mesh, is the VOLUME graph (where the loss is taken); the SURFACE graph is every
        # airfoil node, so the selection is their union.
        n = len(pos)
        sample = np.sort(rng.choice(n, min(self.hparams["subsampling"], n), replace=False))
        # union1d is sorted and unique, so the driver's np.unique(...) keeps this exact order and
        # the loss-node positions below index the nodes forward() receives
        nodes = np.union1d(sample, np.flatnonzero(np.asarray(surf)))
        self._pending = (nodes, np.searchsorted(nodes, sample))
        return nodes

    def forward(self, x, fx, T=None, geo=None, surf=None):
        # x: (1, N, 2) coordinates; fx: (1, N, 7) normalised features; surf: (N,) wall mask.
        # geo is None (uses_radius_graph = False): GeoMPNN has no volume edges (vol_radius 0).
        pos, f = x[0], fx[0]
        if surf is None:
            surf = (fx[0, :, 5:7] * (self._dstats(fx.device)["x_std"][5:7] + 1e-8)
                    + self._dstats(fx.device)["x_mean"][5:7]).abs().sum(-1) > 1e-6
        surf = surf.reshape(-1).bool()
        vol_pos = None
        if self.training and self._pending is not None and len(self._pending[0]) == pos.shape[0]:
            vol_pos = torch.as_tensor(self._pending[1], device=pos.device)
        self._pending = None
        self._vol_pos = vol_pos
        out = self._geompnn(pos, f, surf, vol_pos)
        if not self.training:
            out = self._to_driver_space(out)
        return out.unsqueeze(0)

    def training_loss(self, out, y, surf, geometry):
        # line 1190: per-field MSE on the sampled nodes against the scaler-normalised targets,
        # pressure as the normalised log-scaled pressure (lines 970-978). Each field model has its
        # own optimizer officially; the parameters are disjoint, so the sum has the same gradients.
        if self._vol_pos is not None:
            y = y[self._vol_pos]
        st = self._dstats(y.device)
        pressure = y[:, PRESSURE_IDX:PRESSURE_IDX + 1] * (st["y_std"][PRESSURE_IDX] + 1e-8) + st["y_mean"][PRESSURE_IDX]
        log_pressure = self.log_scale.scale(pressure)
        targets = torch.cat([y[:, :PRESSURE_IDX],
                             (log_pressure - st["log_mean"]) / st["log_std"],
                             y[:, PRESSURE_IDX + 1:]], dim=1)
        loss = 0
        for target_idx in range(len(self.target_names)):
            loss = loss + F.mse_loss(out[:, target_idx:target_idx + 1],
                                     targets[:, target_idx].unsqueeze(1), reduction='none').mean()
        return loss

    def configure_optimizers(self, cfg):
        # global_train (lines 1290-1300): Adam(lr) + OneCycleLR(max_lr=lr, total_steps=
        # (len(train_loader) // batch_size + 1) * nb_epochs), stepped once per simulation, one
        # pair per field model. Adam and OneCycleLR act per parameter group, so one optimizer
        # with one group per field model gives the same updates.
        lr = self.hparams["lr"]
        optimizer = torch.optim.Adam([{"params": self.model[m][t].parameters()}
                                      for m in range(self.ensemble_size) for t in self.target_names], lr=lr)
        steps_per_epoch = cfg.steps_per_epoch // self.hparams["batch_size"] + 1
        num_steps = steps_per_epoch * cfg.epochs
        scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=lr, total_steps=num_steps)
        return optimizer, scheduler

    @torch.no_grad()
    def predict_mesh(self, x, fx, surf, radius_graph):
        # predict (lines 1346-1355): the whole mesh is the VOLUME graph (prep_loader subsample=False)
        self.eval()
        out = self._geompnn(x, fx, surf.reshape(-1).bool(), None)
        return self._to_driver_space(out)
"""

_CONFIG_OVERRIDES = "CONFIG_OVERRIDES = {'max_grad_norm': None}"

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
