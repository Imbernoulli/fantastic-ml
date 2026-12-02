"""Erwin baseline (Zhdanov, Welling, van de Meent, "Erwin: A Tree-based Hierarchical Transformer
for Large-scale Physical Systems", ICML 2025, arXiv 2502.17019) -- rigorous codebase edit ops.

Source: maxxxzdn/erwin@cc2d206648387cd524e347ee94bfec92d43b3ca4.
What is ported (Custom.py is generated from these files):
  * models/erwin.py l.1-404, verbatim except three annotation-only lines (deviation 9):
    scatter_mean, SwiGLU, MPNN, ErwinEmbedding, Node, BallPooling, BallUnpooling, BallMSA (ball attention with the distance bias and the
    relative-position embedding), ErwinTransformerBlock, BasicLayer (rotated-tree alternation),
    ErwinTransformer (the ball tree with rotations is built inside forward() by the official
    builder, balltree-erwin==0.1.0 `build_balltree_with_rotations`, preinstalled in the image).
    The non-flash file: flash-attn is not in the image, and models/erwin_flash.py is the same model
    with flash-attn varlen kernels and torch_scatter.
  * experiments/wrappers/airfoil.py l.5-21 (Positional_Encoder) VERBATIM, and l.24-40
    (AirfoilModel: positional encoding of the node positions -> ErwinTransformer -> pred_head
    Linear-GELU-Linear) adapted below.
  * experiments/training.py l.10-44 (create_scheduler_with_warmup) VERBATIM.
  * experiments/train_airfoil.py: erwin_configs['small'] (l.43-57), --knn 8 (l.36), lr 1e-3
    (l.27), wd 1e-5 (l.28), max_grad_norm 1.0 (l.35), warm-up ratio 0.05 (l.37), AdamW + linear
    warm-up + cosine to eta_min 1e-7 over all optimizer steps (l.136-147), TF32 matmuls (l.15).
    The kNN graph is datasets/airfoil.py l.64-65 (knn_graph(pos, k, batch, loop=True)).
Config: 'small' is the only Erwin size train_airfoil.py defines, and it is the paper's single
configuration for all four PDE benchmarks (Tab. 12: MPNN dim 64, channels 64, ball size 256,
encoder heads (8, 8) / depths (6, 6), decoder heads (8,) / depths (6,), pooling (1, 1), sized to
~1e6 parameters); mlp_ratio 4 (default), rotate 45, mp_steps 3, dimensionality 2. 1,269,076
parameters here (c_in 71, a 4-field head, and the encoder's unused stride-1 BallPooling, as in the
official model). The paper's Airfoil result (Tab. 4) is a reported failure mode of Erwin
(strongly non-uniform mesh density); it is ported as published, not tuned.

How the model is applied to an AirfRANS sample (forward(x, fx, geo=None), batch 1):
  node_positions = fx[:, :2], the z-scored node coordinates (the official dataset z-scores its
  positions, datasets/airfoil.py l.26-27, 43-46); batch_idx = zeros; kNN graph k = 8 with self
  loops on node_positions (the MPNN embedding's connectivity; the driver's radius graph is not
  used, `uses_radius_graph = False`); node_features = [Positional_Encoder(node_positions) (64),
  fx (7)]; output = pred_head(ErwinTransformer(node_features, node_positions, batch_idx,
  edge_index)) -> normalised [u, v, p, nut]. The ball tree is padded to a power of two
  (32,000 -> 32,768 nodes), as in the official builder.

Deviations (each forced by the task or a documented defect):
  1. Data / inputs / outputs: AirfRANS (7 normalised per-node features: coordinates, freestream
     u_inf cos a / u_inf sin a, wall distance, wall normals) instead of the Geo-FNO airfoil grid,
     whose only input is the node position. The wrapper's positional encoding (64 channels) is
     kept and the 7 features are appended to it (c_in 64 -> 71); the head predicts 4 fields
     instead of 1. The encoding is kept verbatim, including its behaviour of encoding only the
     first coordinate, cos(2^k pi x) for k = 0..63 (view-then-truncate order of the official
     code); y enters through fx and through Erwin's relative positions.
  2. The official AirfoilModel.__init__ never assigns self.main_model (forward() would raise
     AttributeError; the otherwise identical wrappers/pipe.py l.29 does assign it): assigned.
  3. Loss: the task's default AirfRANS criterion (per-field MSE over volume nodes + per-field MSE
     over wall nodes), not the official relative L2 of the single denormalised Geo-FNO field. The
     paper proposes no loss, and every reference baseline trains on the task criterion.
  4. 400 epochs (fixed by the task) instead of 8000 x 1000 / 8 = 1e6 optimizer steps; the warm-up
     (5%) and cosine span the 400 x steps_per_epoch optimizer steps actually taken.
  5. Batch: one simulation per optimizer step (the task's AirfRANS protocol, as for every
     reference baseline) instead of 8 Geo-FNO meshes. Under the fixed epoch budget this keeps
     201.6k-321.6k optimizer steps (official 1e6); grad_accum 8 would leave 25-40k steps. A step
     sees 32,000 nodes (official 8 x 11,271).
  6. Training nodes: the driver's uniform 32,000-node sample of each ~180k-node mesh, re-drawn
     every step (task default) instead of the whole mesh.
  7. Inference: the driver's default (random disjoint 32,000-node chunks, the AirfRANS / Transolver
     `Infer_test`), NOT a whole-mesh predict_mesh. Erwin's balls hold a fixed number of points
     (256) and its kNN embedding a fixed number of neighbours, so the spatial extent of every ball,
     neighbourhood and distance bias scales with the point density; chunks of 32,000 uniform
     nodes reproduce the training density exactly, while the whole mesh would be ~5.6x denser
     than any cloud seen in training. Memory is not the reason: a whole 184k-node mesh fits.
  8. Eager mode: the official script wraps the model in torch.compile (a speed optimisation with
     the same math); not used here (variable chunk sizes recompile, and the sealed evaluation
     image should not depend on a compile toolchain).
  9. Annotations only: l.1 `from __future__ import annotations` is dropped, l.10 imports Optional
     and l.110 reads `children: Optional["Node"] = None` (upstream: `Node | None`), so the module
     also loads through importlib without being registered in sys.modules (@dataclass under
     postponed annotations resolves string annotations through sys.modules).
     Every computation is unchanged (checked against the official module with identical weights).
  10. BatchNorm statistics (BallPooling / BallUnpooling): track_running_stats=False, i.e. the
     batch statistics are used at inference as in training. The official run trains with batch 8,
     so its training statistics are those of 8 point clouds and its running averages approximate
     them at test time. Under this task's batch 1 the training statistics are those of ONE point
     cloud (one simulation's 32k nodes), which the model learns to rely on; running averages over
     simulations then differ from what it was trained with. Per-cloud statistics
     on each 32k-node test chunk reproduce the training normalisation exactly and use test inputs
     only. In train mode the layer is unchanged (identical outputs and gradients).
3-D (NASA-CRM-Env): Erwin's own 3-D surface benchmark configuration (experiments/train_shapenet.py
+ wrappers/shapenet.py, ShapeNet-Car surface pressure): 'small' with dimensionality 3, random-Fourier
Positional_Encoder(64, 3, sigma 1) of the GeoPT-normalised node positions, kNN 8, AdamW lr 1e-3
(torch default weight decay 0.01), cosine to 5e-5 over all optimizer steps without warm-up, no
clipping; the flight condition and normals (fx[..., 3:]) are appended to the encoding (ShapeNet-Car
has one flow condition); inference in random 50,000-node chunks (the training density).
"""

_FILE = "Neural-Solver-Library/models/Custom.py"

_CONTENT = r'''# (l.1 'from __future__ import annotations' dropped: annotation-only, see the docstring)

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch_cluster
from einops import rearrange, reduce

from typing import Literal, List, Optional
from dataclasses import dataclass

from balltree import build_balltree_with_rotations


def scatter_mean(src: torch.Tensor, idx: torch.Tensor, num_receivers: int):
    """ 
    Averages all values from src into the receivers at the indices specified by idx.

    Args:
        src (torch.Tensor): Source tensor of shape (N, D).
        idx (torch.Tensor): Indices tensor of shape (N,).
        num_receivers (int): Number of receivers (usually the maximum index in idx + 1).
    
    Returns:
        torch.Tensor: Result tensor of shape (num_receivers, D).
    """
    result = torch.zeros(num_receivers, src.size(1), dtype=src.dtype, device=src.device)
    count = torch.zeros(num_receivers, dtype=torch.long, device=src.device)
    result.index_add_(0, idx, src)
    count.index_add_(0, idx, torch.ones_like(idx, dtype=torch.long))
    return result / count.unsqueeze(1).clamp(min=1)


class SwiGLU(nn.Module):
    """ W_3 SiLU(W_1 x) ⊗ W_2 x """
    def __init__(self, in_dim: int, dim: int):
        super().__init__()
        self.w1 = nn.Linear(in_dim, dim)
        self.w2 = nn.Linear(in_dim, dim)
        self.w3 = nn.Linear(dim, in_dim)
    
    def forward(self, x: torch.Tensor):
        return self.w3(self.w2(x) * F.silu(self.w1(x)))


class MPNN(nn.Module):
    """ 
    Message Passing Neural Network (see Gilmer et al., 2017).
        m_ij = MLP([h_i, h_j, pos_i - pos_j])       message
        m_i = mean(m_ij)                            aggregate
        h_i' = MLP([h_i, m_i])                      update

    """
    def __init__(self, dim: int, mp_steps: int, dimensionality: int = 3):
        super().__init__()
        self.message_fns = nn.ModuleList([
            nn.Sequential(
                nn.Linear(2 * dim + dimensionality, dim), 
                nn.GELU(), 
                nn.LayerNorm(dim)
            ) for _ in range(mp_steps)
        ])

        self.update_fns = nn.ModuleList([
            nn.Sequential(
                nn.Linear(2 * dim, dim), 
                nn.LayerNorm(dim)
            ) for _ in range(mp_steps)
        ])       

    def layer(self, message_fn: nn.Module, update_fn: nn.Module, h: torch.Tensor, edge_attr: torch.Tensor, edge_index: torch.Tensor):
        row, col = edge_index
        messages = message_fn(torch.cat([h[row], h[col], edge_attr], dim=-1))
        message = scatter_mean(messages, col, h.size(0))
        update = update_fn(torch.cat([h, message], dim=-1))
        return h + update
    
    @torch.no_grad()
    def compute_edge_attr(self, pos, edge_index):
        return pos[edge_index[0]] - pos[edge_index[1]]

    def forward(self, x: torch.Tensor, pos: torch.Tensor, edge_index: torch.Tensor):
        edge_attr = self.compute_edge_attr(pos, edge_index)
        for message_fn, update_fn in zip(self.message_fns, self.update_fns):
            x = self.layer(message_fn, update_fn, x, edge_attr, edge_index)
        return x


class ErwinEmbedding(nn.Module):
    """ Linear projection -> MPNN."""
    def __init__(self, in_dim: int, dim: int, mp_steps: int, dimensionality: int = 3):
        super().__init__()
        self.mp_steps = mp_steps
        self.embed_fn = nn.Linear(in_dim, dim)
        self.mpnn = MPNN(dim, mp_steps, dimensionality)

    def forward(self, x: torch.Tensor, pos: torch.Tensor, edge_index: torch.Tensor):
        x = self.embed_fn(x)
        return self.mpnn(x, pos, edge_index) if self.mp_steps > 0 else x


@dataclass
class Node:
    """ Dataclass to store the hierarchical node information."""
    x: torch.Tensor
    pos: torch.Tensor 
    batch_idx: torch.Tensor
    tree_idx_rot: torch.Tensor | None = None
    children: Optional["Node"] = None


class BallPooling(nn.Module):
    """ 
    Pooling of leaf nodes in a ball (eq. 12):
        1. select balls of size 'stride'.
        2. concatenate leaf nodes inside each ball along with their relative positions to the ball center.
        3. apply linear projection and batch normalization.
        4. the output is the center of each ball endowed with the pooled features.
    """
    def __init__(self, in_dim: int, out_dim: int, stride: int, dimensionality: int = 3):
        super().__init__()
        self.stride = stride
        self.proj = nn.Linear(stride * in_dim + stride * dimensionality, out_dim)
        self.norm = nn.BatchNorm1d(out_dim, track_running_stats=False)  # deviation 10

    def forward(self, node: Node) -> Node:
        if self.stride == 1: # no pooling
            return Node(x=node.x, pos=node.pos, batch_idx=node.batch_idx, children=node)

        with torch.no_grad():
            batch_idx = node.batch_idx[::self.stride]
            centers = reduce(node.pos, "(n s) d -> n d", 'mean', s=self.stride)
            pos = rearrange(node.pos, "(n s) d -> n s d", s=self.stride)
            rel_pos = rearrange(pos - centers[:, None], "n s d -> n (s d)")

        x = torch.cat([rearrange(node.x, "(n s) c -> n (s c)", s=self.stride), rel_pos], dim=1)
        x = self.norm(self.proj(x))

        return Node(x=x, pos=centers, batch_idx=batch_idx, children=node)


class BallUnpooling(nn.Module):
    """
    Ball unpooling (refinement; eq. 13):
        1. compute relative positions of children (from before pooling) to the center of the ball.
        2. concatenate the pooled features with the relative positions.
        3. apply linear projection and self-connection followed by batch normalization.
        4. the output is a refined tree with the same number of nodes as before pooling.
    """
    def __init__(self, in_dim: int, out_dim: int, stride: int, dimensionality: int = 3):
        super().__init__()
        self.stride = stride
        self.proj = nn.Linear(in_dim + stride * dimensionality, stride * out_dim)         
        self.norm = nn.BatchNorm1d(out_dim, track_running_stats=False)  # deviation 10

    def forward(self, node: Node) -> Node:
        with torch.no_grad():
            rel_pos = rearrange(node.children.pos, "(n m) d -> n m d", m=self.stride) - node.pos[:, None]
            rel_pos = rearrange(rel_pos, "n m d -> n (m d)")

        x = torch.cat([node.x, rel_pos], dim=-1)
        node.children.x = self.norm(node.children.x + rearrange(self.proj(x), "n (m d) -> (n m) d", m=self.stride))
        
        return node.children


class BallMSA(nn.Module):
    """ Ball Multi-Head Self-Attention (BMSA) module (eq. 8). """
    def __init__(self, dim: int, num_heads: int, ball_size: int, dimensionality: int = 3):
        super().__init__()
        self.num_heads = num_heads
        self.ball_size = ball_size

        self.qkv = nn.Linear(dim, 3 * dim)
        self.proj = nn.Linear(dim, dim)
        self.pe_proj = nn.Linear(dimensionality, dim)
        self.sigma_att = nn.Parameter(-1 + 0.01 * torch.randn((1, num_heads, 1, 1)))

    @torch.no_grad()
    def create_attention_mask(self, pos: torch.Tensor):
        """ Distance-based attention bias (eq. 10). """
        pos = rearrange(pos, '(n m) d -> n m d', m=self.ball_size)
        return torch.cdist(pos, pos, p=2).unsqueeze(1)

    @torch.no_grad()
    def compute_rel_pos(self, pos: torch.Tensor):
        """ Relative position of leafs wrt the center of the ball (eq. 9). """
        num_balls, dim = pos.shape[0] // self.ball_size, pos.shape[1]
        pos = pos.view(num_balls, self.ball_size, dim)
        return (pos - pos.mean(dim=1, keepdim=True)).view(-1, dim)

    def forward(self, x: torch.Tensor, pos: torch.Tensor):
        x = x + self.pe_proj(self.compute_rel_pos(pos))
        q, k, v = rearrange(self.qkv(x), "(n m) (H E K) -> K n H m E", H=self.num_heads, m=self.ball_size, K=3)
        x = F.scaled_dot_product_attention(q, k, v, attn_mask=self.sigma_att * self.create_attention_mask(pos))
        x = rearrange(x, "n H m E -> (n m) (H E)", H=self.num_heads, m=self.ball_size)
        return self.proj(x)


class ErwinTransformerBlock(nn.Module):
    def __init__(self, dim: int, num_heads: int, ball_size: int, mlp_ratio: int, dimensionality: int = 3):
        super().__init__()
        self.ball_size = ball_size
        self.norm1 = nn.RMSNorm(dim)
        self.norm2 = nn.RMSNorm(dim)
        self.BMSA = BallMSA(dim, num_heads, ball_size, dimensionality)
        self.swiglu = SwiGLU(dim, dim * mlp_ratio)

    def forward(self, x: torch.Tensor, pos: torch.Tensor):
        x = x + self.BMSA(self.norm1(x), pos)
        return x + self.swiglu(self.norm2(x))


class BasicLayer(nn.Module):
    def __init__(
        self,
        direction: Literal['down', 'up', None], # down: encoder, up: decoder, None: bottleneck
        depth: int,
        stride: int,
        in_dim: int,
        out_dim: int,
        num_heads: int,
        ball_size: int,
        mlp_ratio: int,
        rotate: bool,
        dimensionality: int = 3,

    ):
        super().__init__()
        hidden_dim = in_dim if direction == 'down' else out_dim

        self.blocks = nn.ModuleList([ErwinTransformerBlock(hidden_dim, num_heads, ball_size, mlp_ratio, dimensionality) for _ in range(depth)])
        self.rotate = [i % 2 for i in range(depth)] if rotate else [False] * depth

        self.pool = lambda node: node
        self.unpool = lambda node: node

        if direction == 'down' and stride is not None:
            self.pool = BallPooling(hidden_dim, out_dim, stride, dimensionality)
        elif direction == 'up' and stride is not None:
            self.unpool = BallUnpooling(in_dim, hidden_dim, stride, dimensionality)

    def forward(self, node: Node) -> Node:
        node = self.unpool(node)

        if len(self.rotate) > 1 and self.rotate[1]: # if rotation is enabled, it will be used in the second block
            assert node.tree_idx_rot is not None, "tree_idx_rot must be provided for rotation"
            tree_idx_rot_inv = torch.argsort(node.tree_idx_rot) # map from rotated to original

        for rotate, blk in zip(self.rotate, self.blocks):
            if rotate:
                node.x = blk(node.x[node.tree_idx_rot], node.pos[node.tree_idx_rot])[tree_idx_rot_inv]
            else:
                node.x = blk(node.x, node.pos)
        return self.pool(node)


class ErwinTransformer(nn.Module):
    """ 
    Erwin Transformer.

    Args:
        c_in (int): number of input channels.
        c_hidden (List): number of hidden channels for each encoder + bottleneck layer (reverse for decoder).
        ball_size (List): list of ball sizes for each encoder layer (reverse for decoder).
        enc_num_heads (List): list of number of heads for each encoder layer.
        enc_depths (List): list of number of ErwinTransformerBlock layers for each encoder layer.
        dec_num_heads (List): list of number of heads for each decoder layer.
        dec_depths (List): list of number of ErwinTransformerBlock layers for each decoder layer.
        strides (List): list of strides for each encoder layer (reverse for decoder).
        rotate (int): angle of rotation for cross-ball interactions; if 0, no rotation.
        decode (bool): whether to decode or not. If not, returns latent representation at the coarsest level.
        mlp_ratio (int): ratio of SWIGLU's hidden dim to a layer's hidden dim.
        dimensionality (int): dimensionality of the input data.
        mp_steps (int): number of message passing steps in the MPNN Embedding.

    Notes:
        - lengths of ball_size, enc_num_heads, enc_depths must be the same N (as it includes encoder and bottleneck).
        - lengths of strides, dec_num_heads, dec_depths must be N - 1.
    """
    def __init__(
        self,
        c_in: int,
        c_hidden: List,
        ball_sizes: List,
        enc_num_heads: List,
        enc_depths: List,
        dec_num_heads: List,
        dec_depths: List,
        strides: List,
        rotate: int,
        decode: bool = True,
        mlp_ratio: int = 4,
        dimensionality: int = 3,
        mp_steps: int = 3,
    ):
        super().__init__()
        assert len(enc_num_heads) == len(enc_depths) == len(ball_sizes)
        assert len(dec_num_heads) == len(dec_depths) == len(strides)
        assert len(strides) == len(ball_sizes) - 1
        
        self.rotate = rotate
        self.decode = decode
        self.ball_sizes = ball_sizes
        self.strides = strides
        self.dimensionality = dimensionality

        self.embed = ErwinEmbedding(c_in, c_hidden[0], mp_steps, dimensionality)

        num_layers = len(enc_depths) - 1 # last one is a bottleneck
        
        self.encoder = nn.ModuleList()
        for i in range(num_layers):
            self.encoder.append(
                BasicLayer(
                    direction='down',
                    depth=enc_depths[i],
                    stride=strides[i],
                    in_dim=c_hidden[i],
                    out_dim=c_hidden[i + 1],
                    num_heads=enc_num_heads[i],
                    ball_size=ball_sizes[i],
                    rotate=rotate > 0,
                    mlp_ratio=mlp_ratio,
                    dimensionality=dimensionality,
                )
            )

        self.bottleneck = BasicLayer(
            direction=None,
            depth=enc_depths[-1],
            stride=None,
            in_dim=c_hidden[-1],
            out_dim=c_hidden[-1],
            num_heads=enc_num_heads[-1],
            ball_size=ball_sizes[-1],
            rotate=rotate > 0,
            mlp_ratio=mlp_ratio,
            dimensionality=dimensionality,
        )

        if decode:
            self.decoder = nn.ModuleList()
            for i in range(num_layers - 1, -1, -1):
                self.decoder.append(
                    BasicLayer(
                        direction='up',
                        depth=dec_depths[i],
                        stride=strides[i],
                        in_dim=c_hidden[i + 1],
                        out_dim=c_hidden[i],
                        num_heads=dec_num_heads[i],
                        ball_size=ball_sizes[i],
                        rotate=rotate > 0,
                        mlp_ratio=mlp_ratio,
                        dimensionality=dimensionality,
                    )
                )

        self.in_dim = c_in
        self.out_dim = c_hidden[0]
        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            nn.init.trunc_normal_(m.weight, mean=0., std=0.02, a=-2., b=2.)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)
    
    def forward(self, node_features: torch.Tensor, node_positions: torch.Tensor, batch_idx: torch.Tensor, edge_index: torch.Tensor = None, tree_idx: torch.Tensor = None, tree_idx_rot: torch.Tensor = None, tree_mask: torch.Tensor = None, radius: float = None, **kwargs):
        with torch.no_grad():
            # if not given, build the ball tree and radius graph
            if tree_idx is None and tree_mask is None and tree_idx_rot is None:
                tree_idx, tree_mask, tree_idx_rot = build_balltree_with_rotations(node_positions, batch_idx, self.strides, self.ball_sizes, self.rotate)
            if edge_index is None and self.embed.mp_steps:
                assert radius is not None, "radius (float) must be provided if edge_index is not given to build radius graph"
                edge_index = torch_cluster.radius_graph(node_positions, radius, batch=batch_idx, loop=True)

        x = self.embed(node_features, node_positions, edge_index)

        node = Node(
            x=x[tree_idx],
            pos=node_positions[tree_idx],
            batch_idx=batch_idx[tree_idx],
            tree_idx_rot=None, # will be populated in the encoder
        )

        for layer in self.encoder:
            node.tree_idx_rot = tree_idx_rot.pop(0)
            node = layer(node)

        node.tree_idx_rot = tree_idx_rot.pop(0)
        node = self.bottleneck(node)

        if self.decode:
            for layer in self.decoder:
                node = layer(node)
            return node.x[tree_mask][torch.argsort(tree_idx[tree_mask])]

        return node.x, node.batch_idx


# ===================================================================================
# Above: models/erwin.py of maxxxzdn/erwin@cc2d206 lines 1-404, verbatim except the three
# annotation-only lines 1, 10, 110 (see the docstring of the edit file).
# Below: experiments/wrappers/airfoil.py l.5-21 (Positional_Encoder) and
# experiments/training.py l.7, l.10-44 (create_scheduler_with_warmup), verbatim;
# then the AirfRANS adaptation of AirfoilModel (wrappers/airfoil.py l.24-40) and of the
# train_airfoil.py recipe (l.15, l.36-37, l.43-57, l.136-147).
# ===================================================================================
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR


class Positional_Encoder(nn.Module):
    def __init__(self, num_features, pos_length=64):
        super().__init__()
        self.pos_start = 0
        self.pos_length = pos_length
        self.num_features = num_features

    def forward(self, pos):
        original_shape = pos.shape
        pos = pos.reshape(-1, original_shape[-1])
        index = torch.arange(self.pos_start, self.pos_start + self.pos_length, device=pos.device).float()
        freq = 2**index * torch.pi
        cos_feat = torch.cos(freq.view(1, 1, -1) * pos.unsqueeze(-1))
        sin_feat = torch.sin(freq.view(1, 1, -1) * pos.unsqueeze(-1))
        embedding = torch.cat([cos_feat, sin_feat], dim=-1)
        embedding = embedding.view(*original_shape[:-1], -1)
        return embedding[..., : self.num_features]


def create_scheduler_with_warmup(optimizer, warmup_steps, total_steps, eta_min=1e-7):
    """
    A scheduler with linear warmup followed by cosine annealing.
    
    Args:
        optimizer: The optimizer to schedule
        warmup_steps: Number of steps for linear warmup
        total_steps: Total number of training steps
        eta_min: Minimum learning rate for cosine annealing
    
    Returns:
        SequentialLR scheduler combining warmup and cosine annealing
    """
    # Linear warmup from 0 to base lr
    warmup_scheduler = LinearLR(
        optimizer,
        start_factor=1e-8,
        end_factor=1.0,
        total_iters=warmup_steps
    )
    
    # Cosine annealing for the remaining steps
    cosine_scheduler = CosineAnnealingLR(
        optimizer,
        T_max=total_steps - warmup_steps,
        eta_min=eta_min
    )
    
    scheduler = SequentialLR(
        optimizer,
        schedulers=[warmup_scheduler, cosine_scheduler],
        milestones=[warmup_steps]
    )
    
    return scheduler


# experiments/train_airfoil.py l.43-57: erwin_configs['small'] (the only Erwin size the airfoil
# script defines; = paper Tab. 12, the configuration shared by all four PDE benchmarks). c_in is
# the width of the wrapper's positional encoding; the AirfRANS node inputs are appended to it.
ERWIN_CONFIG = {
    "c_in": 64,
    "c_hidden": [64, 64],
    "ball_sizes": [256, 256],
    "enc_num_heads": [8, 8],
    "enc_depths": [6, 6],
    "dec_num_heads": [8],
    "dec_depths": [6],
    "strides": [1],
    "rotate": 45,
    "mp_steps": 3,
    "dimensionality": 2,
}
KNN = 8                # train_airfoil.py l.36 (--knn 8): knn_graph(k, loop=True), datasets/airfoil.py l.64-65
LR = 1e-3              # train_airfoil.py l.27
WEIGHT_DECAY = 1e-5    # train_airfoil.py l.28
WARMUP_RATIO = 0.05    # train_airfoil.py l.37
ETA_MIN = 1e-7         # train_airfoil.py l.146



# ---- 3-D (aircraft) mapping, pilot: Erwin's own 3-D surface benchmark configuration ----
# experiments/train_shapenet.py + wrappers/shapenet.py (ShapeNet-Car surface pressure): 'small'
# config with dimensionality 3, random-Fourier Positional_Encoder(64, dimensionality 3, sigma 1) of
# the node positions, kNN 8, AdamW lr 1e-3 (torch default weight decay 0.01), cosine to 5e-5 over
# all optimizer steps, no warm-up, no clipping. Node positions = the GeoPT-normalised coordinates
# (metre-like scale as ShapeNet-Car's); the flight condition and normals (fx[..., 3:]) are appended
# to the encoding (ShapeNet-Car has a single condition).
class Positional_Encoder3D(nn.Module):
    def __init__(self, num_features, dimensionality=3, sigma=1.):
        super().__init__()
        self.linear = nn.Linear(dimensionality, num_features // 2, bias=False)
        nn.init.normal_(self.linear.weight, 0.0, 1.0 / sigma)

    def forward(self, x):
        proj = self.linear(x)
        return torch.cat([torch.cos(proj), torch.sin(proj)], dim=-1)


class Model(nn.Module):
    """AirfoilModel (wrappers/airfoil.py l.24-40) around ErwinTransformer, on AirfRANS nodes."""
    # Erwin builds its own kNN graph (the official airfoil connectivity), so the driver's
    # radius graph is not needed (geo is None)
    uses_radius_graph = False

    def __init__(self, args):
        super(Model, self).__init__()
        self.__name__ = 'Custom'
        self.args = args
        self.aircraft = getattr(args, 'geometry', 'airfoil') == 'aircraft'
        cfg = dict(ERWIN_CONFIG)
        if self.aircraft:
            cfg["dimensionality"] = 3
            cfg["c_in"] = ERWIN_CONFIG["c_in"] + args.fun_dim - 3
        else:
            cfg["c_in"] = ERWIN_CONFIG["c_in"] + args.fun_dim      # positional encoding (64) + fx (7)
        main_model = ErwinTransformer(**cfg)
        self.pos_enc = (Positional_Encoder3D(ERWIN_CONFIG["c_in"]) if self.aircraft
                        else Positional_Encoder(ERWIN_CONFIG["c_in"]))
        self.main_model = main_model     # (the official wrapper omits this assignment; see docstring)
        self.pred_head = nn.Sequential(
            nn.Linear(main_model.out_dim, main_model.out_dim),
            nn.GELU(),
            nn.Linear(main_model.out_dim, args.out_dim),
        )

    def configure_optimizers(self, cfg):
        if self.aircraft:
            torch.set_float32_matmul_precision("high")
            optimizer = torch.optim.AdamW(self.parameters(), lr=1e-3)
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg.epochs * cfg.steps_per_epoch,
                                                                   eta_min=5e-5)
            return optimizer, scheduler
        # train_airfoil.py l.15, l.136-147: TF32 matmuls; AdamW; linear warm-up over 5% of the
        # optimizer steps, then cosine to 1e-7, stepped once per optimizer step
        torch.set_float32_matmul_precision("high")
        optimizer = torch.optim.AdamW(self.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
        total_steps = cfg.epochs * cfg.steps_per_epoch
        warmup_steps = int(total_steps * WARMUP_RATIO) if WARMUP_RATIO else 0
        scheduler = create_scheduler_with_warmup(optimizer=optimizer, warmup_steps=warmup_steps,
                                                 total_steps=total_steps, eta_min=ETA_MIN)
        return optimizer, scheduler

    def forward(self, x, fx, T=None, geo=None):
        # one point cloud (batch 1); node positions = the z-scored coordinates fx[..., :2] (the
        # official dataset z-scores its positions, datasets/airfoil.py l.26-27, l.43-46)
        if self.aircraft:
            node_positions = x[0].float().contiguous()
            feats = fx[0, :, 3:]
            batch_idx = torch.zeros(node_positions.shape[0], dtype=torch.long, device=fx.device)
            with torch.no_grad():
                edge_index = torch_cluster.knn_graph(node_positions, k=KNN, batch=batch_idx, loop=True)
            node_features = torch.cat([self.pos_enc(node_positions), feats], dim=-1)
            out = self.pred_head(self.main_model(node_features, node_positions, batch_idx, edge_index=edge_index))
            return out.unsqueeze(0)
        fx = fx[0]
        node_positions = fx[:, :2].contiguous()
        batch_idx = torch.zeros(fx.shape[0], dtype=torch.long, device=fx.device)
        with torch.no_grad():
            edge_index = torch_cluster.knn_graph(node_positions, k=KNN, batch=batch_idx, loop=True)
        node_features = torch.cat([self.pos_enc(node_positions), fx], dim=-1)
        # the ball tree (with rotations) is built inside ErwinTransformer.forward, per call
        out = self.pred_head(self.main_model(node_features, node_positions, batch_idx, edge_index=edge_index))
        return out.unsqueeze(0)
'''

# train_airfoil.py l.35 (max_grad_norm 1.0); fp32 compute with TF32 matmuls (l.15, set in
# configure_optimizers); one simulation per optimizer step (see the batch-size deviation above).
_CONFIG_OVERRIDES = "CONFIG_OVERRIDES = {'aircraft': {'max_grad_norm': None}, 'max_grad_norm': 1.0, 'precision': 'fp32', 'grad_accum': 1}\n"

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
