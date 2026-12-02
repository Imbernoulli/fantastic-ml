"""GAOT baseline (Wen, Kumbhat, Lingsch, Mousavi, Zhao, Chandrashekar, Mishra, "Geometry Aware Operator
Transformer as an Efficient and Accurate Neural Surrogate for PDEs on Arbitrary Domains", NeurIPS 2025,
arXiv 2505.18781) -- rigorous codebase edit ops.

Source: camlab-ethz/GAOT@549c5a5f7113e23ba5e91469f2f8bbb1567fae46 (the authors' release). Custom.py is
generated from verbatim line ranges of these files (each block is headed by its file and lines):
  * src/model/gaot.py l.11-306: GAOT = MAGNO encoder -> patchified (vision) transformer on the
    latent token grid -> MAGNO decoder (the time-dependent autoregressive_predict, l.308-478, unused).
  * src/model/layers/magno.py l.26-751 (MAGNOConfig, MAGNOEncoder, MAGNODecoder: per scale an AGNO
    integral + the geometric embedding, concatenated and fused by the recovery MLP; scales combined
    with learned softmax weights), agno.py l.21-273 (attentional GNO, cosine attention, segment
    softmax), gemb.py l.12-237 (statistical geometric embedding: neighbour count, mean / variance of
    distances, centroid offset, PCA eigenvalues, standardised, MLP), attn.py l.19-317 (UViT-style
    transformer: RMSNorm pre-norm, grouped-query SDPA attention with RoPE and attention dropout,
    SwiGLU FFN, long-range skips), mlp.py l.27-124 + l.227-337, utils/segment_csr.py l.14-99,
    utils/edge_drop.py l.8-106, utils/neighbor_search.py l.16-337 (torch_cluster backend),
    utils/dataclass.py l.5-12 (shallow_asdict; the omegaconf DictConfig branch dropped, configs are
    dataclasses).
  * src/utils/scaling.py l.37-163 (CoordinateScaler), src/utils/optimizers.py l.34-61
    (CustomLRScheduler) and l.196 + l.212-232 (AdamW and the "mix" schedule, in configure_optimizers).
  * rotary-embedding-torch 0.8.9 (lucidrains, tag 0.8.9 = 0e44baf, the release current at the GAOT
    commit; requirements.txt does not pin it) rotary_embedding_torch.py l.15-19, 27-31, 35-75, 89-191,
    319-350: RotaryEmbedding(dim=head_dim).rotate_queries_or_keys and its helpers, the only part GAOT
    calls (the package is not in the image).
  * Shizheng-Wen/GAOT-3D@67886040401687eed9e63fb2a2bda2c1d0784c96 (the authors' 3-D implementation, used
    for the NASA-CRM results): src/model/layers/magno.py l.165-295 (bidirectional radius + kNN graph),
    src/utils/scale.py l.13-26 (rescale), src/data/metadata.py l.60-76 (the NASA-CRM domain), stat.py
    l.238-252 (latent grid), the encoder inputs ["pos", "c"] of config/examples/drivaernet/pressure.yaml.
Config (paper App. B.6.4 Tab. B.2, the default architecture, in the release's config fields):
  latent tokens 64 x 64 (Strategy I, a regular grid), patch size 2; MAGNO kernel MLP [64, 64, 64]
  (hidden_size 64, mlp_layers 3), lifting channels 32, cosine attention, statistical geometric embedding,
  linear transform, no edge masking; transformer 5 blocks, hidden 256, 8 heads (8 KV heads), FFN 1024,
  attention dropout 0.2, RMSNorm (eps 1e-6), RoPE, long-range skips; multiscale radii {0.022, 0.033,
  0.044} (App. F.5 / Tab. B.2 "if multiscale"; radius 0.011 x scales [2, 3, 4]) with learned scale
  weights (Eq. 6 / App. B.2.2); coordinates rescaled to [-1, 1]^d. 5,621,914 parameters (the paper's
  "GAOT (5.62M parameters)", Tab. E.2-E.3).
  Training (App. B.6.1 / B.6.3 Tab. B.1 and the release's config/examples/time_indep/*.json): AdamW,
  lr 8e-4, weight decay 1e-5; "mix" schedule stepped once per epoch: 2 % of the epochs linear warm-up
  8e-4 -> 1e-3, 90 % cosine 1e-3 -> 1e-4, the rest exponential 1e-4 -> 5e-5 (the release's split; the
  paper's table says 10 / 85 / 5 %); loss = MSE of the normalised fields over all nodes (nn.MSELoss,
  base_trainer.py l.71); float32; no gradient clipping.

How an AirfRANS sample is mapped (batch 1, the release's variable-coordinate (vx) mode):
  domain_x = the bounding box of every node of the training meshes (the release reads it from the
    dataset metadata); latent tokens = a 64 x 64 meshgrid over it, CoordinateScaler(per_dim_scaling)
    fitted on that grid (data_processor.generate_latent_queries); node coordinates = the same scaler
    (the CustomDataset transform), so tokens and nodes share one [-1, 1]^2 frame;
  input functions c = the driver-normalised [u_inf cos a, u_inf sin a, wall distance, n_x, n_y] (the
    release feeds the non-coordinate inputs, coordinates enter through the kernel);
  graphs per step, with torch_cluster exactly as the release's GraphBuilder calls NeighborSearch
    (precompute_edges = True): encoder = for every token the nodes within r, decoder = for every node the
    tokens within r, for r in {0.022, 0.033, 0.044} (torch_cluster.radius with its default cap of 32
    neighbours, as the release calls it);
  queries = the same nodes; output = normalised [u, v, p, nut].
  Training: the driver's uniform 32,000-node sample per step (the paper trains its airfoil sets on
  8,000-point samples). Inference: the driver's default, the whole mesh in random disjoint chunks of
  32,000 nodes, so the node density seen at test time equals the training density.

3-D (NASA-CRM-Env), the authors' published NASA-CRM form (App. B.6.4: latent tokens [64, 64, 32], single
radius 0.033 with the bidirectional graph and k = 1, patch 2, 10 transformer layers, the rest Tab. B.2;
200 epochs at batch 1, which is this setting's budget; 11,245,092 parameters): node coordinates are mapped
back to the raw CRM axes (x, span, up) and scale -- the inverse of GeoPT's similarity transform (y / z
swapped, x extent 5, shifts), anchored on the training bounding box -- and rescaled to [-1, 1] by the
global min / max of GAOT-3D's NASA-CRM domain_x (GAOT-3D rescale of the full mesh); latent tokens = GAOT-3D's
64 x 64 x 32 grid over that domain, rescaled the same way; encoder inputs = [rescaled position, Mach, AoA]
(GAOT-3D's ["pos", "c"] with the NASA-CRM metadata's c = [Mach, AoA]); graphs = GAOT-3D's bidirectional
build (radius graph around the tokens merged with each node's nearest token, coalesced), converted to the
release's CSR neighbour lists; 50,000 nodes per step and per inference chunk (the driver's sample size).

Deviations:
  1. Graphs are built inside forward() on the nodes of the step (the driver hands the model node
     subsets); the release precomputes them once per full mesh. Same function, same radii. The
     release's shape-keyed neighbour cache (only valid for fixed coordinates) is not used
     (precompute_edges = True, as for variable coordinates).
  2. Budget and batch: 400 epochs on AirfRANS (the paper trains its 2-D steady sets 1,000 epochs),
     with the "mix" schedule laid over the 400; batch 1 simulation per optimizer step (the task's)
     instead of 64 samples per step; the paper's NASA-CRM run is already 200 epochs at batch 1.
  3. The last epoch's weights (the task's rule) instead of the best-validation checkpoint.
  4. 32,000 (AirfRANS) / 50,000 (NASA-CRM) nodes per step, the task's sample sizes, instead of the
     paper's 8,000-point airfoil samples and its full-resolution NASA-CRM meshes.
  5. The release's MAGNO uses one kernel-MLP depth for encoder and decoder ([64, 64, 64]); Tab. B.2
     lists [64, 64] for the decoder and a 256-wide projection, which this release's MAGNODecoder does
     not have (its projection is one linear layer). The release's modules are kept as they are.
  6. On NASA-CRM the geometric embedding is used in both encoder and decoder (the release's single
     use_geoembed flag; GAOT-3D's DrivAerNet++ example turns it off in the decoder); no edge masking
     (Tab. B.2 lists it for DrivAerNet++ only); normals are not an input (GAOT-3D's NASA-CRM inputs
     are position + [Mach, AoA]).
  7. AirfRANS domain_x = the training-set bounding box (the release reads a metadata constant); the
     NASA-CRM frame uses GAOT-3D's published domain constants after inverting GeoPT's transform.
Verification: the official modules (the GAOT clone at the commit above with omegaconf stubbed,
rotary-embedding-torch 0.8.9 and GAOT-3D imported from their clones) and the port, built from the same seed
(identical initial weights) and then given identical perturbed weights, on real meshes (AirfRANS: 32,000
sampled nodes; NASA-CRM: 50,000), inputs, latent grid and graphs built independently from the official code
paths: identical latent grids, coordinates and neighbour sets; forward (train mode with dropout under the
same seed, and eval mode = the inference path), the MSE loss and all parameter gradients bitwise identical in
float64 on CPU (AirfRANS 32,000 nodes; NASA-CRM at the published 64 x 64 x 32 grid with 50,000 nodes), and in
float32 outputs identical, gradients within 3e-8 (AirfRANS; NASA-CRM on a 16 x 16 x 8 grid / 4,000 nodes).
The LR sequence equals the official AdamWOptimizer "mix" schedule (400 and 200 epochs).
Cost (estimate, per step): AirfRANS ~80 GFLOP forward + backward (~0.43 M graph edges, 1,024 patches), so
latency-bound on an H100; NASA-CRM ~9 TFLOP (attention over 16,384 patches dominates), float32.
"""

_FILE = "Neural-Solver-Library/models/Custom.py"

_CONTENT = r'''import importlib
import math
import types
import warnings
from dataclasses import dataclass, field, fields, is_dataclass
from math import pi, log
from typing import Any, Callable, Dict, List, Literal, Optional, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange, repeat
from torch import Tensor, broadcast_tensors, einsum
from torch.amp import autocast
from torch.nn import Module
from torch.optim.lr_scheduler import _LRScheduler
from torch_geometric.nn import knn as pyg_knn
from torch_geometric.nn import radius as pyg_radius
from torch_geometric.utils import coalesce
from torch_scatter import scatter_max, scatter_mean, scatter_sum

try:
    import torch_cluster
    HAS_TORCH_CLUSTER = True
except ImportError:
    HAS_TORCH_CLUSTER = False


# ---------------------------------------------------------------------------------------------
# rotary-embedding-torch 0.8.9 rotary_embedding_torch.py l.15-19, 27-31, 35-75, 89-191, 319-350 (the functions GAOT's RoPE calls; package not in the image)
# ---------------------------------------------------------------------------------------------
def exists(val):
    return val is not None

def default(val, d):
    return val if exists(val) else d

def slice_at_dim(t, dim_slice: slice, *, dim):
    dim += (t.ndim if dim < 0 else 0)
    colons = [slice(None)] * t.ndim
    colons[dim] = dim_slice
    return t[tuple(colons)]

def rotate_half(x):
    x = rearrange(x, '... (d r) -> ... d r', r = 2)
    x1, x2 = x.unbind(dim = -1)
    x = torch.stack((-x2, x1), dim = -1)
    return rearrange(x, '... d r -> ... (d r)')

@autocast('cuda', enabled = False)
def apply_rotary_emb(
    freqs,
    t,
    start_index = 0,
    scale = 1.,
    seq_dim = -2,
    freqs_seq_dim = None
):
    dtype = t.dtype

    if not exists(freqs_seq_dim):
        if freqs.ndim == 2 or t.ndim == 3:
            freqs_seq_dim = 0

    if t.ndim == 3 or exists(freqs_seq_dim):
        seq_len = t.shape[seq_dim]
        freqs = slice_at_dim(freqs, slice(-seq_len, None), dim = freqs_seq_dim)

    rot_dim = freqs.shape[-1]
    end_index = start_index + rot_dim

    assert rot_dim <= t.shape[-1], f'feature dimension {t.shape[-1]} is not of sufficient size to rotate in all the positions {rot_dim}'

    # Split t into three parts: left, middle (to be transformed), and right
    t_left = t[..., :start_index]
    t_middle = t[..., start_index:end_index]
    t_right = t[..., end_index:]

    # Apply rotary embeddings without modifying t in place    
    t_transformed = (t_middle * freqs.cos() * scale) + (rotate_half(t_middle) * freqs.sin() * scale)
        
    out = torch.cat((t_left, t_transformed, t_right), dim=-1)

    return out.type(dtype)

class RotaryEmbedding(Module):
    def __init__(
        self,
        dim,
        custom_freqs: Tensor | None = None,
        freqs_for:  Literal['lang', 'pixel', 'constant'] = 'lang',
        theta = 10000,
        max_freq = 10,
        num_freqs = 1,
        learned_freq = False,
        use_xpos = False,
        xpos_scale_base = 512,
        interpolate_factor = 1.,
        theta_rescale_factor = 1.,
        seq_before_head_dim = False,
        cache_if_possible = True,
        cache_max_seq_len = 8192
    ):
        super().__init__()
        # proposed by reddit user bloc97, to rescale rotary embeddings to longer sequence length without fine-tuning
        # has some connection to NTK literature
        # https://www.reddit.com/r/LocalLLaMA/comments/14lz7j5/ntkaware_scaled_rope_allows_llama_models_to_have/

        theta *= theta_rescale_factor ** (dim / (dim - 2))

        self.freqs_for = freqs_for

        if exists(custom_freqs):
            freqs = custom_freqs
        elif freqs_for == 'lang':
            freqs = 1. / (theta ** (torch.arange(0, dim, 2)[:(dim // 2)].float() / dim))
        elif freqs_for == 'pixel':
            freqs = torch.linspace(1., max_freq / 2, dim // 2) * pi
        elif freqs_for == 'constant':
            freqs = torch.ones(num_freqs).float()

        self.cache_if_possible = cache_if_possible
        self.cache_max_seq_len = cache_max_seq_len

        self.register_buffer('cached_freqs', torch.zeros(cache_max_seq_len, dim), persistent = False)
        self.cached_freqs_seq_len = 0

        self.freqs = nn.Parameter(freqs, requires_grad = learned_freq)

        self.learned_freq = learned_freq

        # dummy for device

        self.register_buffer('dummy', torch.tensor(0), persistent = False)

        # default sequence dimension

        self.seq_before_head_dim = seq_before_head_dim
        self.default_seq_dim = -3 if seq_before_head_dim else -2

        # interpolation factors

        assert interpolate_factor >= 1.
        self.interpolate_factor = interpolate_factor

        # xpos

        self.use_xpos = use_xpos

        if not use_xpos:
            return

        scale = (torch.arange(0, dim, 2) + 0.4 * dim) / (1.4 * dim)
        self.scale_base = xpos_scale_base

        self.register_buffer('scale', scale, persistent = False)
        self.register_buffer('cached_scales', torch.zeros(cache_max_seq_len, dim), persistent = False)
        self.cached_scales_seq_len = 0

        # add apply_rotary_emb as static method

        self.apply_rotary_emb = staticmethod(apply_rotary_emb)

    @property
    def device(self):
        return self.dummy.device

    def get_seq_pos(self, seq_len, device = None, dtype = None, offset = 0):
        device = default(device, self.device)
        dtype = default(dtype, self.cached_freqs.dtype)

        return (torch.arange(seq_len, device = device, dtype = dtype) + offset) / self.interpolate_factor

    def rotate_queries_or_keys(self, t, seq_dim = None, offset = 0, scale = None):
        seq_dim = default(seq_dim, self.default_seq_dim)

        assert not self.use_xpos or exists(scale), 'you must use `.rotate_queries_and_keys` method instead and pass in both queries and keys, for length extrapolatable rotary embeddings'

        device, dtype, seq_len = t.device, t.dtype, t.shape[seq_dim]

        seq = self.get_seq_pos(seq_len, device = device, dtype = dtype, offset = offset)

        freqs = self.forward(seq, seq_len = seq_len, offset = offset)

        if seq_dim == -3:
            freqs = rearrange(freqs, 'n d -> n 1 d')

        return apply_rotary_emb(freqs, t, scale = default(scale, 1.), seq_dim = seq_dim)

    @autocast('cuda', enabled = False)
    def forward(
        self,
        t: Tensor,
        seq_len: int | None = None,
        offset = 0
    ):
        should_cache = (
            self.cache_if_possible and
            not self.learned_freq and
            exists(seq_len) and
            self.freqs_for != 'pixel' and
            (offset + seq_len) <= self.cache_max_seq_len
        )

        if (
            should_cache and \
            exists(self.cached_freqs) and \
            (offset + seq_len) <= self.cached_freqs_seq_len
        ):
            return self.cached_freqs[offset:(offset + seq_len)].detach()

        freqs = self.freqs

        freqs = einsum('..., f -> ... f', t.type(freqs.dtype), freqs)
        freqs = repeat(freqs, '... n -> ... (n r)', r = 2)

        if should_cache and offset == 0:
            self.cached_freqs[:seq_len] = freqs.detach()
            self.cached_freqs_seq_len = seq_len

        return freqs


# ---------------------------------------------------------------------------------------------
# GAOT src/model/layers/utils/segment_csr.py l.14-99
# ---------------------------------------------------------------------------------------------
def segment_csr(
    src: torch.Tensor,
    indptr: torch.Tensor,
    reduce: Literal["mean", "sum"],
    use_scatter=True,
):
    """segment_csr reduces all entries of a CSR-formatted
    matrix by summing or averaging over neighbors.

    Used to reduce features over neighborhoods
    in neuralop.layers.IntegralTransform

    If use_scatter is set to False or torch_scatter is not
    properly built, segment_csr falls back to a naive PyTorch implementation

    Note: the native version is mainly intended for running tests on 
    CPU-only GitHub CI runners to get around a versioning issue. 
    torch_scatter should be installed and built if possible. 

    Parameters
    ----------
    src : torch.Tensor
        tensor of features for each point
    indptr : torch.Tensor
        splits representing start and end indices
        of each neighborhood in src
    reduce : Literal['mean', 'sum']
        how to reduce a neighborhood. if mean,
        reduce by taking the average of all neighbors.
        Otherwise take the sum.
    """
    if not use_scatter and reduce not in ["mean", "sum"]:
        raise ValueError("reduce must be one of 'mean', 'sum'")

    if (
        importlib.util.find_spec("torch_scatter") is not None
        and use_scatter
    ):
        """only import torch_scatter when cuda is available"""
        import torch_scatter.segment_csr as scatter_segment_csr

        return scatter_segment_csr(src, indptr, reduce=reduce)

    else:
        if use_scatter:
            print("Warning: use_scatter is True but torch_scatter is not properly built. \
                  Defaulting to naive PyTorch implementation")
        # if batched, shape [b, n_reps, channels]
        # otherwise shape [n_reps, channels]
        if src.ndim == 3:
            batched = True
            point_dim = 1
        else:
            batched = False
            point_dim = 0

        # if batched, shape [b, n_out, channels]
        # otherwise shape [n_out, channels]
        output_shape = list(src.shape)
        n_out = indptr.shape[point_dim] - 1
        output_shape[point_dim] = n_out

        out = torch.zeros(output_shape, device=src.device)

        for i in range(n_out):
            # reduce all indices pointed to in indptr from src into out
            if batched:
                from_idx = (slice(None), slice(indptr[0,i], indptr[0,i+1]))
                ein_str = 'bio->bo'
                start = indptr[0,i]
                n_nbrs = indptr[0,i+1] - start
                to_idx = (slice(None), i)
            else:
                from_idx = slice(indptr[i], indptr[i+1])
                ein_str = 'io->o'
                start = indptr[i]
                n_nbrs = indptr[i+1] - start
                to_idx = i
            src_from = src[from_idx]
            if n_nbrs > 0:
                to_reduce = einsum(ein_str, src_from)
                if reduce == "mean":
                    to_reduce /= n_nbrs
                out[to_idx] += to_reduce
        return out


# ---------------------------------------------------------------------------------------------
# GAOT src/model/layers/utils/edge_drop.py l.8-106
# ---------------------------------------------------------------------------------------------
def apply_edge_drop_csr(
    neighbors: Dict[str, torch.Tensor],
    sampling_strategy: Optional[str],
    max_neighbors: Optional[int] = None,
    sample_ratio: Optional[float] = None,
    training: bool = True
) -> Dict[str, torch.Tensor]:
    """
    Apply edge drop (neighbor sampling) for training regularization.
    
    This implements two sampling strategies:
    1. Ratio sampling: Randomly keeps a fraction of edges across the entire graph
    2. Max neighbors: Limits the maximum number of neighbors per node
    
    Parameters
    ----------
    neighbors : Dict[str, torch.Tensor]
        Neighbors in CSR format with keys 'neighbors_index' and 'neighbors_row_splits'
    sampling_strategy : Optional[str]
        Sampling strategy to use ('ratio', 'max_neighbors', or None)
    max_neighbors : Optional[int]
        Maximum number of neighbors per node (for 'max_neighbors' strategy)
    sample_ratio : Optional[float]
        Fraction of edges to keep (for 'ratio' strategy)
    training : bool
        Whether model is in training mode
        
    Returns  
    -------
    Dict[str, torch.Tensor]
        Sampled neighbors in CSR format
    """
    if not training or sampling_strategy is None:
        return neighbors
        
    neighbors_index = neighbors["neighbors_index"]
    neighbors_row_splits = neighbors["neighbors_row_splits"]
    device = neighbors_index.device

    if neighbors_index.numel() == 0: 
        return neighbors  # No edges
        
    num_target_nodes = neighbors_row_splits.shape[0] - 1
    num_total_original_edges = neighbors_index.shape[0]

    # --- Strategy 1: Global Ratio Sampling ---
    if sampling_strategy == 'ratio':
        if sample_ratio is None or sample_ratio >= 1.0: 
            return neighbors
            
        num_reps = neighbors_row_splits[1:] - neighbors_row_splits[:-1]
        if (num_reps < 0).any() or torch.sum(num_reps) != num_total_original_edges:
            raise ValueError("Invalid CSR structure before ratio sampling.")
            
        target_node_indices = torch.arange(num_target_nodes, device=device).repeat_interleave(num_reps)
        keep_mask = torch.rand(num_total_original_edges, device=device) < sample_ratio
        sampled_neighbors_index = neighbors_index[keep_mask]
        sampled_target_node_indices = target_node_indices[keep_mask]
        new_num_reps = torch.bincount(sampled_target_node_indices, minlength=num_target_nodes)
        sampled_neighbors_row_splits = torch.zeros(num_target_nodes + 1, dtype=neighbors_row_splits.dtype, device=device)
        torch.cumsum(new_num_reps, dim=0, out=sampled_neighbors_row_splits[1:])
    
    elif sampling_strategy == 'max_neighbors':
        if max_neighbors is None: 
            return neighbors

        num_reps = neighbors_row_splits[1:] - neighbors_row_splits[:-1]
        if (num_reps < 0).any() or torch.sum(num_reps) != num_total_original_edges:
            raise ValueError("Invalid CSR structure before max_neighbors sampling.")

        needs_sampling_mask = num_reps > max_neighbors
        if not torch.any(needs_sampling_mask):
            return neighbors  # No node exceeds the limit
        
        keep_mask = torch.ones(num_total_original_edges, dtype=torch.bool, device=device)
        # Iterate over nodes that need sampling
        nodes_to_sample_idx = torch.where(needs_sampling_mask)[0]
        for i in nodes_to_sample_idx:
            start = neighbors_row_splits[i]
            end = neighbors_row_splits[i+1]
            num_node_neighbors = int(num_reps[i])
            perm = torch.randperm(num_node_neighbors, device=device)
            keep_local_indices = perm[:max_neighbors]
            local_keep_mask = torch.zeros(num_node_neighbors, dtype=torch.bool, device=device)
            local_keep_mask[keep_local_indices] = True
            keep_mask[start:end] = local_keep_mask
            
        sampled_neighbors_index = neighbors_index[keep_mask]
        max_n_tensor = torch.full_like(num_reps, max_neighbors)
        new_num_reps = torch.minimum(num_reps, max_n_tensor)
        sampled_neighbors_row_splits = torch.zeros(num_target_nodes + 1, dtype=neighbors_row_splits.dtype, device=device)
        torch.cumsum(new_num_reps, dim=0, out=sampled_neighbors_row_splits[1:])
    else:
        return neighbors  # No sampling needed
    
    return {
        "neighbors_index": sampled_neighbors_index,
        "neighbors_row_splits": sampled_neighbors_row_splits
    }


# ---------------------------------------------------------------------------------------------
# GAOT src/model/layers/utils/neighbor_search.py l.16-337 (the torch_cluster backend is the one used)
# ---------------------------------------------------------------------------------------------
class NeighborSearch(nn.Module):
    """
    Neighborhood search between two arbitrary coordinate meshes.
    For each point `x` in `queries`, returns a set of the indices of all points `y` in `data` 
    within the ball of radius r `B_r(x)`

    Parameters
    ----------
    method: str
        Search method to use:
        - 'open3d': Use open3d (3D only, requires open3d)
        - 'torch_cluster': Use torch_cluster (2D/3D, requires torch_cluster)
        - 'grid': Grid-based spatial partitioning (2D optimized)
        - 'chunked': Chunked processing to reduce memory usage
        - 'native': Native PyTorch implementation (2D/3D)
    grid_size : float, optional
        Grid cell size for grid-based method (default: radius)
    chunk_size : int, optional
        Chunk size for chunked method (default: 1000)
    """
    def __init__(self, method='auto', grid_size=None, chunk_size=1000):
        super().__init__()
        self.method = method
        self.grid_size = grid_size
        self.chunk_size = chunk_size

        if method == 'auto':
            if HAS_TORCH_CLUSTER:
                self.method = 'torch_cluster'
                print("Using torch_cluster for efficient neighbor search")
            else:
                self.method = 'grid'
                print("Using grid-based method for efficient neighbor search")
        
        if self.method == 'open3d':
            try:
                from open3d.ml.torch.layers import FixedRadiusSearch
                self.search_fn = FixedRadiusSearch()
                self.use_open3d = True
            except ImportError:
                warnings.warn("Open3D not available, falling back to native implementation")
                self.method = 'native'
                self.search_fn = _native_neighbor_search
                self.use_open3d = False
        elif self.method == 'torch_cluster':
            if not HAS_TORCH_CLUSTER:
                warnings.warn("torch_cluster not available, falling back to grid method")
                self.method = 'grid'

    def forward(self, data, queries, radius):
        """Find the neighbors, in data, of each point in queries
        within a ball of radius. Returns in CRS format.

        Parameters
        ----------
        data : torch.Tensor of shape [n, d]
            Search space of possible neighbors
        queries : torch.Tensor of shape [m, d]
            Points for which to find neighbors
        radius : float
            Radius of each ball: B(queries[j], radius)
        
        Output
        ----------
        return_dict : dict
            Dictionary with keys: neighbors_index, neighbors_row_splits
                neighbors_index: torch.Tensor with dtype=torch.int64
                    Index of each neighbor in data for every point
                    in queries. Neighbors are ordered in the same orderings
                    as the points in queries. Different implementations
                    can differ by a permutation of the neighbors for every point.
                neighbors_row_splits: torch.Tensor of shape [m+1] with dtype=torch.int64
                    The value at index j is the sum of the number of
                    neighbors up to query point j-1. First element is 0
                    and last element is the total number of neighbors.
        """
        if self.method == 'open3d':
            search_return = self.search_fn(data, queries, radius)
            return {
                'neighbors_index': search_return.neighbors_index.long(),
                'neighbors_row_splits': search_return.neighbors_row_splits.long()
            }
        elif self.method == 'torch_cluster':
            return _torch_cluster_neighbor_search(data, queries, radius)
        elif self.method == 'grid':
            grid_size = self.grid_size if self.grid_size is not None else radius
            return _grid_neighbor_search(data, queries, radius, grid_size)
        elif self.method == 'chunked':
            return _chunked_neighbor_search(data, queries, radius, self.chunk_size)
        else:  # native
            return _native_neighbor_search(data, queries, radius)

def _native_neighbor_search(data: torch.Tensor, queries: torch.Tensor, radius: torch.Tensor):
    """
    Native PyTorch implementation of a neighborhood search
    between two arbitrary coordinate meshes.
     
    Parameters
    -----------

    data : torch.Tensor
        Vector of data points from which to find neighbors. Shape: (num_data, D)
    queries : torch.Tensor
        Centers of neighborhoods. Shape: (num_queries, D)
    radius : torch.Tensor or float
        Size of each neighborhood. If tensor, should be of shape (num_queries,)
    """

    # compute pairwise distances
    if isinstance(radius, torch.Tensor):
        if radius.dim() != 1 or radius.size(0) != queries.size(0):
            raise ValueError("If radius is a tensor, it must be one-dimensional and match the number of queries.")
        radius = radius.view(-1, 1) 
    else:
        radius = torch.tensor(radius, device=queries.device).view(1, 1)
    
    with torch.no_grad():
        dists = torch.cdist(queries, data).to(queries.device) # shaped num query points x num data points
        in_nbr = torch.where(dists <= radius, 1., 0.) # i,j is one if j is i's neighbor
        nbr_indices = in_nbr.nonzero()[:,1:].reshape(-1,) # only keep the column indices
        nbrhd_sizes = torch.cumsum(torch.sum(in_nbr, dim=1), dim=0) # num points in each neighborhood, summed cumulatively
        splits = torch.cat((torch.tensor([0.]).to(queries.device), nbrhd_sizes))
        nbr_dict = {}
        nbr_dict['neighbors_index'] = nbr_indices.long().to(queries.device)
        nbr_dict['neighbors_row_splits'] = splits.long()

        del dists, in_nbr, nbr_indices, nbrhd_sizes, splits
        torch.cuda.empty_cache()
    return nbr_dict


def _torch_cluster_neighbor_search(data: torch.Tensor, queries: torch.Tensor, radius: float):
    """
    Efficient neighbor search using torch_cluster library
    
    Parameters
    ----------
    data : torch.Tensor of shape [n, d]
        Data points in search space
    queries : torch.Tensor of shape [m, d]
        Query points
    radius : float
        Search radius
    """
    if not HAS_TORCH_CLUSTER:
        raise ImportError("torch_cluster library is required for this method")
    
    from torch_cluster import radius as radius_neighbors
    
    row, col = radius_neighbors(data, queries, r=radius)
    
    # convert to CSR format
    num_queries = queries.size(0)
    neighbors_index = col.long()
    row_counts = torch.bincount(row, minlength=num_queries)

    neighbors_row_splits = torch.cat([
        torch.tensor([0], device=data.device, dtype=torch.long),
        torch.cumsum(row_counts, dim=0)
    ])
    
    return {
        'neighbors_index': neighbors_index,
        'neighbors_row_splits': neighbors_row_splits
    }


def _grid_neighbor_search(data: torch.Tensor, queries: torch.Tensor, radius: float, grid_size: float):
    """
    Grid-based spatial partitioning neighbor search (2D optimized)
    Divides space into grids and only searches between adjacent grids to greatly reduce computation
    
    Parameters
    ----------
    data : torch.Tensor of shape [n, d]
        Data points in search space
    queries : torch.Tensor of shape [m, d]
        Query points
    radius : float
        Search radius
    grid_size : float
        Size of each grid cell
    """
    device = data.device
    dim = data.size(1)
    
    if dim != 2:
        warnings.warn("Grid method is optimized for 2D data, falling back to chunked method")
        return _chunked_neighbor_search(data, queries, radius, 1000)
    
    # Determine boundaries
    all_points = torch.cat([data, queries], dim=0)
    min_coords = all_points.min(dim=0)[0] - radius
    max_coords = all_points.max(dim=0)[0] + radius
    
    # Calculate grid dimensions
    grid_dims = ((max_coords - min_coords) / grid_size).ceil().long()
    
    # Assign points to grid cells
    data_grid_coords = ((data - min_coords) / grid_size).floor().long()
    query_grid_coords = ((queries - min_coords) / grid_size).floor().long()
    
    # Create grid indices for data points
    data_grid_indices = data_grid_coords[:, 0] * grid_dims[1] + data_grid_coords[:, 1]
    
    # Create point lists for each grid cell
    max_grid_index = grid_dims[0] * grid_dims[1]
    grid_to_points = {}
    
    for i, grid_idx in enumerate(data_grid_indices):
        grid_idx = grid_idx.item()
        if grid_idx not in grid_to_points:
            grid_to_points[grid_idx] = []
        grid_to_points[grid_idx].append(i)
    
    # Search neighbors for each query point
    all_neighbors = []
    row_splits = [0]
    
    # Define neighbor grid offsets (including self)
    neighbor_offsets = [
        (-1, -1), (-1, 0), (-1, 1),
        (0, -1),  (0, 0),  (0, 1),
        (1, -1),  (1, 0),  (1, 1)
    ]
    
    for q_idx, query in enumerate(queries):
        query_grid = query_grid_coords[q_idx]
        query_neighbors = []
        
        # Search adjacent grids
        for dx, dy in neighbor_offsets:
            neighbor_grid = query_grid + torch.tensor([dx, dy], device=device)
            
            # Check if grid is within bounds
            if (neighbor_grid >= 0).all() and (neighbor_grid < grid_dims).all():
                grid_idx = (neighbor_grid[0] * grid_dims[1] + neighbor_grid[1]).item()
                
                if grid_idx in grid_to_points:
                    candidate_points = grid_to_points[grid_idx]
                    
                    # Exact distance check for candidate points
                    for point_idx in candidate_points:
                        dist = torch.norm(query - data[point_idx])
                        if dist <= radius:
                            query_neighbors.append(point_idx)
        
        all_neighbors.extend(query_neighbors)
        row_splits.append(len(all_neighbors))
    
    neighbors_index = torch.tensor(all_neighbors, device=device, dtype=torch.long)
    neighbors_row_splits = torch.tensor(row_splits, device=device, dtype=torch.long)
    
    return {
        'neighbors_index': neighbors_index,
        'neighbors_row_splits': neighbors_row_splits
    }


def _chunked_neighbor_search(data: torch.Tensor, queries: torch.Tensor, radius: float, chunk_size: int = 1000):
    """
    Chunked neighbor search to avoid creating large distance matrices and reduce memory usage
    
    Parameters
    ----------
    data : torch.Tensor of shape [n, d]
        Data points in search space
    queries : torch.Tensor of shape [m, d]
        Query points
    radius : float
        Search radius
    chunk_size : int
        Size of each chunk
    """
    device = data.device
    num_queries = queries.size(0)
    
    all_neighbors = []
    row_splits = [0]
    
    # Handle radius parameter
    if isinstance(radius, torch.Tensor):
        if radius.dim() != 1 or radius.size(0) != num_queries:
            raise ValueError("If radius is a tensor, it must be one-dimensional and match the number of queries.")
    else:
        radius = torch.tensor(radius, device=device)
    
    # Process query points in chunks
    for start_idx in range(0, num_queries, chunk_size):
        end_idx = min(start_idx + chunk_size, num_queries)
        chunk_queries = queries[start_idx:end_idx]
        
        if isinstance(radius, torch.Tensor) and radius.dim() == 1:
            chunk_radius = radius[start_idx:end_idx].view(-1, 1)
        else:
            chunk_radius = radius
        
        # Calculate distances between current chunk and all data points
        with torch.no_grad():
            dists = torch.cdist(chunk_queries, data)
            in_nbr = (dists <= chunk_radius).float()
            
            # Get neighbor indices
            chunk_neighbors = in_nbr.nonzero()
            if chunk_neighbors.size(0) > 0:
                neighbor_indices = chunk_neighbors[:, 1].tolist()
                all_neighbors.extend(neighbor_indices)
            
            # Calculate neighbor counts per query point and update row_splits
            neighbor_counts = in_nbr.sum(dim=1).long()
            for count in neighbor_counts:
                row_splits.append(row_splits[-1] + count.item())
    
    neighbors_index = torch.tensor(all_neighbors, device=device, dtype=torch.long)
    neighbors_row_splits = torch.tensor(row_splits, device=device, dtype=torch.long)
    
    return {
        'neighbors_index': neighbors_index,
        'neighbors_row_splits': neighbors_row_splits
    }


# ---------------------------------------------------------------------------------------------
# GAOT src/model/layers/utils/dataclass.py l.5-12 (DictConfig branch dropped: omegaconf configs unused)
# ---------------------------------------------------------------------------------------------
def shallow_asdict(obj:Any)->dict:
    if is_dataclass(obj):
        return {f.name: getattr(obj, f.name) for f in fields(obj)}
    else:
        raise TypeError(f"Unsupported type for shallow_asdict: {type(obj)}")


# ---------------------------------------------------------------------------------------------
# GAOT src/model/layers/mlp.py l.27-124 (activation_fn, MLP, ConditionedNorm), l.227-337 (ChannelMLP, LinearChannelMLP)
# ---------------------------------------------------------------------------------------------
def activation_fn(name:str, activation_kwargs:dict = dict())->Callable:
    if name == "none":
        return lambda x:x
    elif name == "swish":
        return nn.SiLU(**activation_kwargs)
    elif hasattr(F, name):
        return getattr(F, name)
    else:
        raise ValueError(f"Activation function {name} not found")

##############
# MLPs
##############

class MLP(nn.Module):
    def __init__(self, 
                 input_size:int,
                 output_size:int,
                 hidden_size:int,
                 num_layers:int = 3,
                 activation:str="swish"):
        super().__init__()
        if num_layers <= 2:
            self.layers = nn.ModuleList([
                nn.Linear(input_size, output_size)
            ])
        else:
            self.layers = nn.ModuleList([
                nn.Linear(input_size, hidden_size)
            ])
            for _ in range(num_layers - 2):
                self.layers.append(nn.Linear(hidden_size, hidden_size))
            self.layers.append(nn.Linear(hidden_size, output_size))
        self.act = activation_fn(activation)
        self.reset_parameters()

    def reset_parameters(self):
        for layer in self.layers:
            layer.reset_parameters()

    def forward(self, x):
        for layer in self.layers[:-1]:
            x = layer(x)
            x = self.act(x)
        x = self.layers[-1](x)
        return x

class ConditionedNorm(nn.Module):
    """
    Used for time-conditioned Layer Normalization.

    Parameters
    ----------
    input_size:int
        The size of the input tensor
    output_size:int 
        The size of the output tensor
    hidden_size:int
        The size of the hidden layer
    """
    def __init__(self,
                 input_size:int,
                 output_size:int,
                 hidden_size:int):
        super().__init__()
        self.mlp_scale = MLP(input_size, 
                             output_size,
                             hidden_size,
                             num_layers=2,
                             activation="none")
        self.mlp_bias = MLP(input_size,
                            output_size,
                            hidden_size,
                            num_layers=2,
                            activation="none")
        self.reset_parameters()
    def reset_parameters(self):
        for layer in self.mlp_scale.layers:
            nn.init.normal_(layer.weight, std=0.01)
        for layer in self.mlp_bias.layers:
            nn.init.normal_(layer.weight, std=0.01)
    def forward(self, c, x):
        """
        For time-conditioned Layer Normalization, the c is often scalar time difference $\tau$,
        x is a tensor. The output of the mlp_scale and mlp_bias are a vector which have the same size as x.

        Parameters
        ----------
        c:torch.Tensor
            The conditional input, often time. 
            [batch_size, 1]
        x:torch.Tensor
            The input tensor
        """
        scale = 1 + c * self.mlp_scale(c)
        bias = c * self.mlp_bias(c)
        x    = x * scale[:,None,:] + bias[:,None,:]
        return x

class ChannelMLP(nn.Module):
    """ChannelMLP applies an arbitrary number of layers of 
    1d convolution and nonlinearity to the channels of input
    and is invariant to spatial resolution.

    Parameters
    ----------
    in_channels : int
    out_channels : int, default is None
        if None, same is in_channels
    hidden_channels : int, default is None
        if None, same is in_channels
    n_layers : int, default is 2
        number of linear layers in the MLP
    non_linearity : default is F.gelu
    dropout : float, default is 0
        if > 0, dropout probability
    """

    def __init__(
        self,
        in_channels,
        out_channels=None,
        hidden_channels=None,
        n_layers=2,
        n_dim=2,
        non_linearity=F.gelu,
        dropout=0.0,
        **kwargs,
    ):
        super().__init__()
        self.n_layers = n_layers
        self.in_channels = in_channels
        self.out_channels = in_channels if out_channels is None else out_channels
        self.hidden_channels = (
            in_channels if hidden_channels is None else hidden_channels
        )
        self.non_linearity = non_linearity
        self.dropout = (
            nn.ModuleList([nn.Dropout(dropout) for _ in range(n_layers)])
            if dropout > 0.0
            else None
        )
        
        # we use nn.Conv1d for everything and roll data along the 1st data dim
        self.fcs = nn.ModuleList()
        for i in range(n_layers):
            if i == 0 and i == (n_layers - 1):
                self.fcs.append(nn.Conv1d(self.in_channels, self.out_channels, 1))
            elif i == 0:
                self.fcs.append(nn.Conv1d(self.in_channels, self.hidden_channels, 1))
            elif i == (n_layers - 1):
                self.fcs.append(nn.Conv1d(self.hidden_channels, self.out_channels, 1))
            else:
                self.fcs.append(nn.Conv1d(self.hidden_channels, self.hidden_channels, 1))

    def forward(self, x):
        reshaped = False
        size = list(x.shape)
        if x.ndim > 3:  
            # batch, channels, x1, x2... extra dims
            # .reshape() is preferable but .view()
            # cannot be called on non-contiguous tensors
            x = x.reshape((*size[:2], -1)) 
            reshaped = True

        for i, fc in enumerate(self.fcs):
            x = fc(x)
            if i < self.n_layers - 1:
                x = self.non_linearity(x)
            if self.dropout is not None:
                x = self.dropout[i](x)

        # if x was an N-d tensor reshaped into 1d, undo the reshaping
        # same logic as above: .reshape() handles contiguous tensors as well
        if reshaped:
            x = x.reshape((size[0], self.out_channels, *size[2:]))

        return x

class LinearChannelMLP(torch.nn.Module):
    """
    Reimplementation of the ChannelMLP class using Linear instead of Conv
    """
    def __init__(self, layers, non_linearity=F.gelu, dropout=0.0):
        super().__init__()

        self.n_layers = len(layers) - 1

        assert self.n_layers >= 1

        self.fcs = nn.ModuleList()
        self.non_linearity = non_linearity
        self.dropout = (
            nn.ModuleList([nn.Dropout(dropout) for _ in range(self.n_layers)])
            if dropout > 0.0
            else None
        )

        for j in range(self.n_layers):
            self.fcs.append(nn.Linear(layers[j], layers[j + 1]))

    def forward(self, x):
        for i, fc in enumerate(self.fcs):
            x = fc(x)
            if i < self.n_layers - 1:
                x = self.non_linearity(x)
            if self.dropout is not None:
                x = self.dropout[i](x)

        return x


# ---------------------------------------------------------------------------------------------
# GAOT src/model/layers/gemb.py l.12-237
# ---------------------------------------------------------------------------------------------
def node_pos_encode(x:torch.Tensor,
                    freq: int = 4
                    )-> torch.Tensor:
    """
    Parameters
    ----------
    x: torch.Tensor
        2D tensor of shape [n_points, n_dimension]
    Returns
    -------
    x_encoded: torch.Tensor
        2D tensor of shape [n_points, 2*freq]
    """
    assert x.ndim == 2, f"The x is expected to be 2D tensor, but got shape {x.shape}"

    device = x.device
    freqs = torch.arange(1, freq+1).to(device=device) # [freq]
    phi   = np.pi * (x + 1)
    x = freqs[None, :, None] * phi[:, None, :]        # [n_points, 1, dim] * [1, freq, 1] -> [n_points, freq, dim]
    x = torch.cat([x.sin(), x.cos()], dim=2)          # [n_points, freq, dim * 2]
    x = x.view(x.shape[0], -1)                        # [n_points, freq * 2 * dim]
    
    return x
    
######################
# Geometric Embedding
######################
class GeometricEmbedding(nn.Module):
    def __init__(self, input_dim, output_dim, method='statistical', pooling='max', **kwargs):
        super(GeometricEmbedding, self).__init__()
        # --- Initialize parameters ---
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.method = method.lower()
        self.pooling = pooling.lower()
        self.kwargs = kwargs 

        if self.pooling not in ['max', 'mean']:
            raise ValueError(f"Unsupported pooling method: {self.pooling}. Supported methods: 'max', 'mean'.")


        if self.method == 'statistical':
            self.mlp = nn.Sequential(
                nn.Linear(self._get_stat_feature_dim(), 64),
                nn.ReLU(),
                nn.Linear(64, output_dim),
                nn.ReLU()
            )
           
        elif self.method == 'pointnet':
            self.pointnet_mlp = nn.Sequential(
                nn.Linear(input_dim, 64),
                nn.ReLU(),
                nn.Linear(64, 64),
                nn.ReLU(),
            )
            self.fc = nn.Sequential(
                nn.Linear(64, output_dim),
                nn.ReLU()
            )
        else:
            raise ValueError(f"Unknown method: {self.method}")
        
    def _get_stat_feature_dim(self):
        """
        Returns:
            int: The number of features used in the statistical method.
        """
        num_features = 3 + 2 * self.input_dim
        return num_features
    
    def _compute_statistical_features(self, input_geom, latent_queries, spatial_nbrs):
            """
            Parameters:
                input_geom (torch.FloatTensor): The input geometry, shape: [num_nodes, num_dims]
                latent_queries (torch.FloatTensor): The latent queries, shape: [num_nodes, num_dims]
                spatial_nbrs (dict): {"neighbors_index": torch.LongTensor, "neighbors_row_splits": torch.LongTensor}             
                        neighbors_index: torch.Tensor with dtype=torch.int64
                            Index of each neighbor in data for every point
                            in queries. Neighbors are ordered in the same orderings
                            as the points in queries. Open3d and torch_cluster
                            implementations can differ by a permutation of the 
                            neighbors for every point.
                        neighbors_row_splits: torch.Tensor of shape [m+1] with dtype=torch.int64
                            The value at index j is the sum of the number of
                            neighbors up to query point j-1. First element is 0
                            and last element is the total number of neighbors.
            
            Returns:
                geo_features_normalized (torch.FloatTensor): The normalized geometric features, shape: [num_query_nodes, num_dims]
            """
            num_queries = latent_queries.shape[0]
            num_dims = latent_queries.shape[1]
            device = latent_queries.device

            neighbors_index = spatial_nbrs["neighbors_index"]               # Shape: [num_total_neighbors]
            neighbors_row_splits = spatial_nbrs['neighbors_row_splits']     # Shape: [num_queries + 1]

            num_neighbors_per_query = neighbors_row_splits[1:] - neighbors_row_splits[:-1]  # Shape: [num_queries]
            query_indices_per_neighbor = torch.repeat_interleave(torch.arange(num_queries, device=device), num_neighbors_per_query)
            # Shape: [num_total_neighbors]

            nbr_coords = input_geom[neighbors_index]                                # Shape: [num_total_neighbors, num_dims]
            query_coords_per_neighbor = latent_queries[query_indices_per_neighbor]  # Shape: [num_total_neighbors, num_dims]

            ## --- 1. compute distances ---
            distances = torch.norm(nbr_coords - query_coords_per_neighbor, dim=1)   # Shape: [num_total_neighbors]
            N_i = num_neighbors_per_query.float()
            has_neighbors = N_i > 0                                                 # Shape: [num_queries,]

            # --- 2. compute average distance of neighbors ---
            D_avg = scatter_mean(distances, query_indices_per_neighbor, dim=0, dim_size=num_queries)        # Shape: [num_queries,]

            # --- 3. compute variance of distances ---
            distances_squared = distances ** 2
            E_X2 = scatter_mean(distances_squared, query_indices_per_neighbor, dim=0, dim_size=num_queries)  # Shape: [num_queries,]
            E_X = D_avg
            E_X_squared = E_X ** 2                                                                           # Shape: [num_queries,]
            D_var = E_X2 - E_X_squared                                                                       # Shape: [num_queries,]
            D_var = torch.clamp(D_var, min=0.0)                                                              # Shape: [num_queries,]

            # --- 4. compute the difference between centroid of neighbors and latent query point ---
            nbr_centroid = scatter_mean(nbr_coords, query_indices_per_neighbor, dim=0, dim_size=num_queries) # Shape: [num_queries, num_dims]
            Delta = nbr_centroid - latent_queries 

            # --- 5. compute covariance matrix of neighbors ---
            nbr_coords_centered = nbr_coords - nbr_centroid[query_indices_per_neighbor]                      # Shape: [num_total_neighbors, num_dims]
            cov_components = nbr_coords_centered.unsqueeze(2) * nbr_coords_centered.unsqueeze(1)             # Shape: [num_total_neighbors, num_dims, num_dims]
            cov_sum = scatter_sum(cov_components, query_indices_per_neighbor, dim=0, dim_size=num_queries)   # Shape: [num_queries, num_dims, num_dims]
            N_i_clamped = N_i.clone()
            N_i_clamped[N_i_clamped == 0] = 1.0 
            cov_matrix = cov_sum / N_i_clamped.view(-1, 1, 1)                                                # Shape: [num_queries, num_dims, num_dims]

            # --- 6. compute PCA features ---
            PCA_features = torch.zeros(num_queries, num_dims, device=device)
            # For queries with neighbors, compute eigenvalues
            if has_neighbors.any():
                # covariance matrices
                cov_matrix_valid = cov_matrix[has_neighbors]                                                 # Shape: [num_valid_queries, num_dims, num_dims]
                eigenvalues = torch.linalg.eigvalsh(cov_matrix_valid)                                        # Shape: [num_valid_queries, num_dims]
                eigenvalues = eigenvalues.flip(dims=[1])
                PCA_features[has_neighbors] = eigenvalues

            # Stack all features
            N_i_tensor = N_i.unsqueeze(1)       # Shape: [num_queries, 1]
            D_avg_tensor = D_avg.unsqueeze(1)   # Shape: [num_queries, 1]
            D_var_tensor = D_var.unsqueeze(1)   # Shape: [num_queries, 1]
            geo_features = torch.cat([N_i_tensor, D_avg_tensor, D_var_tensor, Delta, PCA_features], dim=1) # Shape: [num_queries, num_features]

            geo_features[~has_neighbors] = 0.0

            # Feature normalization (Standardization)
            feature_mean = geo_features.mean(dim=0, keepdim=True)
            feature_std = geo_features.std(dim=0, keepdim=True)
            feature_std[feature_std < 1e-6] = 1.0  # Prevent division by near-zero std

            # Normalize features
            geo_features_normalized = (geo_features - feature_mean) / feature_std

            return geo_features_normalized

    def _compute_pointnet_features(self, input_geom, latent_queries, spatial_nbrs):
        """
        Use pointnet to compute geometric features for each query point.

        Parameters:
            input_geom (torch.FloatTensor): The input geometry, shape: [num_nodes, num_dims]
            latent_queries (torch.FloatTensor): The latent queries, shape: [num_nodes, num_dims]
            spatial_nbrs (dict): {"neighbors_index": torch.LongTensor, "neighbors_row_splits": torch.LongTensor}
                    neighbors_index: torch.Tensor with dtype=torch.int64
                        Index of each neighbor in data for every point
                        in queries. Neighbors are ordered in the same orderings
                        as the points in queries. Open3d and torch_cluster
                        implementations can differ by a permutation of the
                        neighbors for every point.
                    neighbors_row_splits: torch.Tensor of shape [m+1] with dtype=torch.int64
                        The value at index j is the sum of the number of
                        neighbors up to query point j-1. First element is 0
                        and last element is the total number of neighbors.
        Returns:
            geo_features (torch.FloatTensor): The geometric features, shape: [num_query_nodes, num_dims]
        """

        num_queries = latent_queries.shape[0]
        device = latent_queries.device

        neighbors_index = spatial_nbrs["neighbors_index"]  # [num_total_neighbors]
        neighbors_row_splits = spatial_nbrs['neighbors_row_splits']  # [num_queries + 1]

        num_neighbors_per_query = neighbors_row_splits[1:] - neighbors_row_splits[:-1]  # [num_queries]
        has_neighbors = num_neighbors_per_query > 0  # [num_queries]
        
        geo_features = torch.zeros(num_queries, self.output_dim, device=device)
    
        if has_neighbors.any():
            valid_query_indices = torch.nonzero(has_neighbors).squeeze(1)
            
            query_indices_per_neighbor = torch.repeat_interleave(valid_query_indices, num_neighbors_per_query[has_neighbors])
            nbr_coords = input_geom[neighbors_index]  # [num_total_neighbors, num_dims]
            query_coords_per_neighbor = latent_queries[query_indices_per_neighbor]  # [num_total_valid_neighbors, num_dims]

            nbr_coords_centered = nbr_coords - query_coords_per_neighbor  # [num_total_valid_neighbors, num_dims]
            nbr_features = self.pointnet_mlp(nbr_coords_centered)  # [num_total_valid_neighbors, feature_dim]
            
            if self.pooling == 'max':
                pooled_features, _ = scatter_max(nbr_features, query_indices_per_neighbor, dim=0, dim_size=num_queries)
            elif self.pooling == 'mean':
                pooled_features = scatter_mean(nbr_features, query_indices_per_neighbor, dim=0, dim_size=num_queries)
            else:
                raise ValueError(f"Unsupported pooling method: {self.pooling}")

            pointnet_features = pooled_features[valid_query_indices]  # [num_valid_queries, feature_dim]
            pointnet_features = self.fc(pointnet_features)  # [num_valid_queries, output_dim]

            geo_features[valid_query_indices] = pointnet_features

        return geo_features

    def forward(self, input_geom, latent_queries, spatial_nbrs):
        if self.method == 'statistical':
            geo_features_normalized = self._compute_statistical_features(input_geom, latent_queries, spatial_nbrs)
            return self.mlp(geo_features_normalized)
        elif self.method == 'pointnet':
            return self._compute_pointnet_features(input_geom, latent_queries, spatial_nbrs)
        else:
            raise ValueError(f"Unknown method: {self.method}")


# ---------------------------------------------------------------------------------------------
# GAOT src/model/layers/agno.py l.21-273
# ---------------------------------------------------------------------------------------------
class AGNO(nn.Module):
    """Attentional Graph Neural Operator (AGNO)
    
    An enhanced Graph Neural Operator that combines traditional kernel integral transforms
    with attention mechanisms for improved performance and regularization.
    
    Computes attentionally-weighted integral transforms:
        (a) ∫_{A(x)} α(x,y) * k(x, y) dy
        (b) ∫_{A(x)} α(x,y) * k(x, y) * f(y) dy  
        (c) ∫_{A(x)} α(x,y) * k(x, y, f(y)) dy
        (d) ∫_{A(x)} α(x,y) * k(x, y, f(y)) * f(y) dy
    
    Where:
    - α(x,y) is the attention weight between query point x and neighbor y
    - A(x) is the (possibly sampled) neighborhood of x
    - k is a learnable kernel parametrized as an MLP
    - f is the input function defined on points y

    Key Enhancements over traditional GNO:
    Attention Weighting (α): 
       - Cosine similarity: α(x,y) = cos_sim(pos(x), pos(y))
       - Dot-product: α(x,y) = softmax(Q(x)·K(y) / √d)
       

    Parameters
    ----------
    channel_mlp : torch.nn.Module, optional
        Pre-initialized MLP for the kernel k.
    channel_mlp_layers : list, optional
        Layer sizes for the kernel MLP if channel_mlp is not provided.
    channel_mlp_non_linearity : callable, default F.gelu
        Non-linearity for the kernel MLP.
    transform_type : str, default 'linear'
        Type of integral transform ('linear', 'nonlinear', 'linear_kernelonly', 'nonlinear_kernelonly').
    use_attn : bool, default False
        Whether to use the attention mechanism for neighbor weighting.
    coord_dim : int, optional
        Coordinate dimension, required if use_attn is True.
    attention_type : Literal['cosine', 'dot_product'], default 'cosine'
        Type of attention mechanism:
        - 'cosine': Cosine similarity between coordinate embeddings
        - 'dot_product': Scaled dot-product attention with learnable projections
    use_torch_scatter : bool, default True
        Whether to use torch_scatter backend for segment_csr if available.
    """

    def __init__(
        self,
        channel_mlp=None,
        channel_mlp_layers=None,
        channel_mlp_non_linearity=F.gelu,
        transform_type="linear",
        use_attn=None,
        attention_type='cosine',
        coord_dim=None,
        use_torch_scatter=True
    ):
        super().__init__()

        # --- Store configuration ---
        self.transform_type = transform_type
        self.use_torch_scatter = use_torch_scatter
        self.use_attn = use_attn
        self.attention_type = attention_type

        # --- Validate parameters ---
        if channel_mlp is None and channel_mlp_layers is None:
             raise ValueError("Either channel_mlp or channel_mlp_layers must be provided.")
        if self.transform_type not in ["linear_kernelonly", "linear", "nonlinear_kernelonly", "nonlinear"]:
            raise ValueError(f"Invalid transform_type: {transform_type}")
        if self.use_attn:
            if coord_dim is None:
                raise ValueError("coord_dim must be specified when use_attn is True")
            self.coord_dim = coord_dim # Store coord_dim only if use_attn is True
            if self.attention_type not in ['cosine', 'dot_product']:
                 raise ValueError(f"Invalid attention_type: {self.attention_type}")
        # Note: Edge drop validation removed - handled at encoder/decoder level

        # --- Initialize Modules ---
        if channel_mlp is None:
            self.channel_mlp = LinearChannelMLP(layers=channel_mlp_layers, non_linearity=channel_mlp_non_linearity)
        else:
            self.channel_mlp = channel_mlp

        ## Initialize attention projection if needed
        if self.use_attn and self.attention_type == 'dot_product':
            attention_dim = 64 
            self.query_proj = nn.Linear(self.coord_dim, attention_dim)
            self.key_proj = nn.Linear(self.coord_dim, attention_dim)
            self.scaling_factor = 1.0 / (attention_dim ** 0.5)

    def _segment_softmax(self, attention_scores, splits):
        """
        Apply segment-wise softmax for attention weight normalization.
        
        Computes softmax over neighbors for each query node separately,
        ensuring attention weights sum to 1 within each neighborhood.

        Parameters
        ----------
        attention_scores : torch.Tensor, shape [num_neighbors]
            Raw attention scores between query nodes and their neighbors
        splits : torch.Tensor
            CSR row splits defining neighborhood boundaries

        Returns
        -------
        attention_weights : torch.Tensor, shape [num_neighbors]
            Normalized attention weights (sum to 1 within each neighborhood)
        """
        max_values = segment_csr(
            attention_scores, splits, reduce='max', use_scatter=self.use_torch_scatter
        )
        max_values_expanded = max_values.repeat_interleave(
            splits[1:] - splits[:-1], dim=0
        )
        attention_scores = attention_scores - max_values_expanded
        exp_scores = torch.exp(attention_scores)
        sum_exp = segment_csr(
            exp_scores, splits, reduce='sum', use_scatter=self.use_torch_scatter
        )
        sum_exp_expanded = sum_exp.repeat_interleave(
            splits[1:] - splits[:-1], dim=0
        )
        attention_weights = exp_scores / sum_exp_expanded
        return attention_weights

    def forward(self, 
                y: torch.Tensor, 
                neighbors: Dict[str, torch.Tensor], 
                x: Optional[torch.Tensor] = None, 
                f_y: Optional[torch.Tensor] = None, 
                weights: Optional[torch.Tensor] = None):
        """Compute attentional kernel integral transform with optional edge drop

        Parameters
        ----------
        y : torch.Tensor of shape [n, d1]
            n points of dimension d1 specifying the space to integrate over.
            If batched, these must remain constant over the whole batch.
        neighbors : dict
            Graph connectivity in CSR format. Must contain keys "neighbors_index"
            and "neighbors_row_splits." If batch > 1, neighbors must be constant
            across the entire batch.
        x : torch.Tensor of shape [m, d2], default None
            m query points of dimension d2. If None, x = y.
        f_y : torch.Tensor of shape [batch, n, d3] or [n, d3], default None
            Input function defined on points y. If None, computes transform type (a).
        weights : torch.Tensor of shape [n,], default None
            Integration weights proportional to volume around each point.
            If None, uses 1/|A(x)| or attention-based weighting.

        Returns
        -------
        out_features : torch.Tensor of shape [batch, m, d4] or [m, d4]
            Output function on query points x, with attention-weighted aggregation.
        """

        if x is None:
            x = y

        # Edge drop is now handled at encoder/decoder level
        neighbors_index = neighbors["neighbors_index"]
        neighbors_row_splits = neighbors["neighbors_row_splits"]
        num_query_nodes = neighbors_row_splits.shape[0] - 1

        # --- Gather features ---
        rep_features = y[neighbors_index]

        # --- Batching ---
        ## batching only matters if f_y (latent embedding) values are provided
        batched = False
        in_features = None
        if f_y is not None:
            if f_y.ndim == 3:
                batched = True
                batch_size = f_y.shape[0]
                in_features = f_y[:, neighbors_index, :]
            elif f_y.ndim == 2:
                batched = False
                in_features = f_y[neighbors_index]
            else:
                raise ValueError(f"f_y has unexpected ndim: {f_y.ndim}")
        
        # --- Prepare 'self' features ---
        num_reps = neighbors_row_splits[1:] - neighbors_row_splits[:-1]
        self_features = torch.repeat_interleave(x, num_reps, dim=0)

        # --- Attention Logic ---
        attention_weights = None
        if self.use_attn:
            query_coords = self_features[:, :self.coord_dim]
            key_coords = rep_features[:, :self.coord_dim]
            if self.attention_type == 'dot_product':
                query = self.query_proj(query_coords)  # [num_neighbors, attention_dim]
                key = self.key_proj(key_coords)        # [num_neighbors, attention_dim]
                attention_scores = torch.sum(query * key, dim=-1) * self.scaling_factor  # [num_neighbors] 
            elif self.attention_type == 'cosine':
                query_norm = F.normalize(query_coords, p=2, dim=-1)
                key_norm = F.normalize(key_coords, p=2, dim=-1)
                attention_scores = torch.sum(query_norm * key_norm, dim=-1)  # [num_neighbors]
            else:
                raise ValueError(f"Invalid attention_type: {self.attention_type}. Must be 'cosine' or 'dot_product'.")
            attention_weights = self._segment_softmax(attention_scores, neighbors_row_splits)
        else:
            attention_weights = None
        
        # --- Prepare input for the kernel MLP ---
        agg_features = torch.cat([rep_features, self_features], dim=-1)
        if f_y is not None and (
            self.transform_type == "nonlinear_kernelonly"
            or self.transform_type == "nonlinear"
        ):
            if batched:
                # repeat agg features for every example in the batch
                agg_features = agg_features.repeat(
                    [batch_size] + [1] * agg_features.ndim
                )
            agg_features = torch.cat([agg_features, in_features], dim=-1)

        # --- Apply Kernel MLP ---
        rep_features = self.channel_mlp(agg_features) # Compute kernel values k(x,y) or k(x,y,f)

        # --- Apply f_y multiplication ---
        if f_y is not None and self.transform_type != "nonlinear_kernelonly":
            rep_features = rep_features * in_features
        
        # --- Apply attention weights ---
        if self.use_attn:
            rep_features = rep_features * attention_weights.unsqueeze(-1)
        
        # --- Apply Integration Weights ---
        if weights is not None:
            assert weights.ndim == 1, "Weights must be of dimension 1 in all cases"
            nbr_weights = weights[neighbors_index]
            # repeat weights along batch dim if batched
            if batched:
                nbr_weights = nbr_weights.repeat(
                    [batch_size] + [1] * nbr_weights.ndim
                )
            rep_features = nbr_weights * rep_features
            reduction = "sum"
        else:
            reduction = "mean" if not self.use_attn else "sum"

        # --- Aggregate using segment_csr ---
        splits = neighbors_row_splits
        if batched:
            splits = splits.repeat([batch_size] + [1] * splits.ndim)

        out_features = segment_csr(rep_features, splits, reduce=reduction, use_scatter=self.use_torch_scatter)

        return out_features


# ---------------------------------------------------------------------------------------------
# GAOT src/model/layers/magno.py l.26-751
# ---------------------------------------------------------------------------------------------
@dataclass
class MAGNOConfig:
    """Simplified MAGNO Configuration with reduced parameters"""
    
    # --- Core Parameters ---
    coord_dim: int = 2                                      # Coordinate dimension (2 for 2D, 3 for 3D)
    radius: float = 0.033                                   # Radius for neighbor search
    hidden_size: int = 64                                   # Base hidden size for all MLPs
    mlp_layers: int = 3                                     # Number of MLP layers (consistent across all MLPs)
    lifting_channels: int = 32                              # Number of channels after Encoder

    
    # --- Multi-scale ---
    scales: List[float] = field(default_factory=lambda: [1.0])  # Multi-scale factors
    use_scale_weights: bool = False                         # Whether to use learnable scale weights
    
    # --- Attention and Embedding ---
    use_attention: bool = True                              # Enable attention mechanism  
    attention_type: str= 'cosine'                           # Attention type, support ['cosine', 'dot_product']
    use_geoembed: bool = True                              # Enable geometric embedding
    embedding_method: str = 'statistical'                   # Geometric embedding method, support ['statistical', 'pointnet']
    pooling: str = 'max'                                    # Pooling for pointnet embedding, support ['max', 'mean', 'sum']
    
    # --- Transform and Sampling ---
    transform_type: str = 'linear'                          # Transform type for both encoder and decoder, support ['linear', 'nonlinear']
    sampling_strategy: Optional[str] = None                 # Edge sampling strategy, support ['max_neighbors', 'ratio']
    max_neighbors: Optional[int] = None                     # Max neighbors for sampling
    sample_ratio: Optional[float] = None                    # Sample ratio for edge drop
    
    # --- Advanced ---
    node_embedding: bool = False                            # Use positional node embedding
    neighbor_search_method: str = 'auto'                   # Neighbor search method, support ['open3d', 'torch_cluster', 'grid', 'chunked', 'native']
    use_torch_scatter: bool = True                          # Use torch_scatter backend
    neighbor_strategy: str = 'radius'                      # Neighbor search strategy, support ['radius', 'knn']
    precompute_edges: bool = False                          # Whether edges are precomputed
    
    def __post_init__(self):
        """Validate configuration parameters"""
        if self.coord_dim not in [2, 3]:
            raise ValueError(f"coord_dim must be 2 or 3, got {self.coord_dim}")
        if self.sampling_strategy == 'ratio' and (self.sample_ratio is None or not 0 < self.sample_ratio <= 1):
            raise ValueError("sample_ratio must be in (0, 1] when using 'ratio' sampling")
        if self.sampling_strategy == 'max_neighbors' and (self.max_neighbors is None or self.max_neighbors <= 0):
            raise ValueError("max_neighbors must be > 0 when using 'max_neighbors' sampling")

############
# Unified MAGNO Encoder
############
class MAGNOEncoder(nn.Module):
    """
    Unified MAGNO Encoder supporting both 2D/3D and fixed/variable coordinate modes.
    
    Coordinate Modes:
    - Fixed (fx): All batches share the same coordinate layout - more memory/compute efficient
    - Variable (vx): Each batch can have different coordinates - more flexible
    
    Dimension Support:  
    - 2D: Traditional x,y coordinates for 2D problems
    - 3D: Full x,y,z coordinates for 3D problems
    """
    
    def __init__(self, in_channels: int, out_channels: int, config: MAGNOConfig):
        super().__init__()
        
        # --- Store configuration ---
        self.config = config
        self.coord_dim = config.coord_dim
        self.scales = config.scales
        self.use_scale_weights = config.use_scale_weights
        self.precompute_edges = config.precompute_edges
        self.use_geoembed = config.use_geoembed
        self.node_embedding = config.node_embedding
        
        # --- Initialize neighbor search ---
        self.nb_search = NeighborSearch(method = config.neighbor_search_method)
        self.neighbor_cache = {}  # Unified caching for both fx and vx modes
        
        # --- Store edge drop parameters ---
        self.sampling_strategy = config.sampling_strategy
        self.max_neighbors = config.max_neighbors
        self.sample_ratio = config.sample_ratio
        
        # --- Determine kernel input dimension ---
        kernel_coord_dim = self._compute_kernel_coord_dim()
        kernel_input_dim = kernel_coord_dim * 2  # query + key coordinates
        
        if config.transform_type in ["nonlinear", "nonlinear_kernelonly"]:
            kernel_input_dim += in_channels
        
        # --- Build MLP layer sizes ---
        mlp_sizes = [kernel_input_dim] + [config.hidden_size] * config.mlp_layers + [out_channels]
        
        # --- Initialize core modules ---
        self.agno = AGNO(
            channel_mlp_layers=mlp_sizes,
            transform_type=config.transform_type,
            use_attn=config.use_attention,
            attention_type=config.attention_type,
            coord_dim=kernel_coord_dim,
            use_torch_scatter=config.use_torch_scatter
        )
        
        self.lifting = ChannelMLP(
            in_channels=in_channels,
            hidden_channels=config.hidden_size,
            out_channels=out_channels,
            n_layers=1
        )
        
        # --- Optional geometric embedding ---
        if self.use_geoembed:
            self.geoembed = GeometricEmbedding(
                input_dim=self.coord_dim,
                output_dim=out_channels,
                method=config.embedding_method,
                pooling=config.pooling
            )
            self.recovery = ChannelMLP(
                in_channels=2 * out_channels,
                out_channels=out_channels,
                n_layers=1
            )
        
        # --- Optional scale weighting ---
        if self.use_scale_weights:
            self.scale_weighting = nn.Sequential(
                nn.Linear(kernel_coord_dim, config.hidden_size // 4),
                nn.ReLU(),
                nn.Linear(config.hidden_size // 4, len(self.scales))
            )
            self.scale_weight_activation = nn.Softmax(dim=-1)
    
    def _compute_kernel_coord_dim(self) -> int:
        """Compute the effective coordinate dimension for kernel computation"""
        coord_dim = self.coord_dim
        if self.node_embedding:
            coord_dim = self.coord_dim * 4 * 2  # From node_pos_encode function
        return coord_dim
    
    def _detect_coordinate_mode(self, x_coord: torch.Tensor) -> Literal['fx', 'vx']:
        """Automatically detect coordinate mode based on input shape"""
        if x_coord.ndim == 2:
            return 'fx'  # Fixed coordinates: [num_nodes, coord_dim]
        elif x_coord.ndim == 3:
            return 'vx'  # Variable coordinates: [batch_size, num_nodes, coord_dim]
        else:
            raise ValueError(f"x_coord must be 2D or 3D tensor, got shape {x_coord.shape}")
    
    def _compute_neighbors(self, x_coord: torch.Tensor, latent_coord: torch.Tensor, 
                          mode: Literal['fx', 'vx']) -> List:
        """Compute neighbor lists with caching support"""
        cache_key = f"{mode}_{x_coord.shape}_{latent_coord.shape}_{tuple(self.scales)}"
        
        if cache_key in self.neighbor_cache:
            return self.neighbor_cache[cache_key]
        
        neighbors_per_scale = []
        
        if mode == 'fx':
            # Fixed coordinates - compute once for all batches
            for scale in self.scales:
                scaled_radius = self.config.radius * scale
                neighbors = self.nb_search(
                    data=x_coord,
                    queries=latent_coord,
                    radius=scaled_radius
                )
                neighbors_per_scale.append(neighbors)
        
        else:  # mode == 'vx'
            # Variable coordinates - compute per batch
            batch_size = x_coord.shape[0]
            neighbors_per_batch = []
            
            for b in range(batch_size):
                neighbors_per_scale_batch = []
                for scale in self.scales:
                    scaled_radius = self.config.radius * scale
                    neighbors = self.nb_search(
                        data=x_coord[b],  # Current batch coordinates
                        queries=latent_coord,
                        radius=scaled_radius
                    )
                    neighbors_per_scale_batch.append(neighbors)
                neighbors_per_batch.append(neighbors_per_scale_batch)
            neighbors_per_scale = neighbors_per_batch
        
        # Cache the result
        self.neighbor_cache[cache_key] = neighbors_per_scale
        return neighbors_per_scale
    
    def forward(self, 
                x_coord: torch.Tensor, 
                pndata: torch.Tensor,
                latent_tokens_coord: torch.Tensor, 
                encoder_nbrs: Optional[Union[List, List[List]]] = None) -> torch.Tensor:
        """
        Unified forward pass supporting both coordinate modes and dimensions.
        
        Parameters
        ----------
        x_coord : torch.Tensor
            Physical node coordinates
            - fx mode: [num_nodes, coord_dim] - shared across batch
            - vx mode: [batch_size, num_nodes, coord_dim] - per batch
        pndata : torch.Tensor, shape [batch_size, num_nodes, in_channels]
            Physical node features
        latent_tokens_coord : torch.Tensor, shape [num_latent_nodes, coord_dim]
            Target latent grid coordinates
        encoder_nbrs : Optional neighbor lists
            Precomputed neighbors if precompute_edges=True
            
        Returns
        -------
        torch.Tensor, shape [batch_size, num_latent_nodes, out_channels]
            Encoded features on latent grid
        """
        
        # --- Auto-detect coordinate mode ---
        coord_mode = self._detect_coordinate_mode(x_coord)
        batch_size = pndata.shape[0]
        
        # --- Validate inputs based on detected mode ---
        if coord_mode == 'fx':
            if x_coord.shape[1] != self.coord_dim:
                raise ValueError(f"Expected x_coord shape [num_nodes, {self.coord_dim}], got {x_coord.shape}")
            num_nodes = x_coord.shape[0]
        else:  # vx mode
            if x_coord.shape[0] != batch_size or x_coord.shape[2] != self.coord_dim:
                raise ValueError(f"Expected x_coord shape [{batch_size}, num_nodes, {self.coord_dim}], got {x_coord.shape}")
            num_nodes = x_coord.shape[1]
        
        if pndata.shape[:2] != (batch_size, num_nodes):
            raise ValueError(f"pndata shape mismatch: expected [{batch_size}, {num_nodes}, in_channels], got {pndata.shape}")
        
        if latent_tokens_coord.shape[1] != self.coord_dim:
            raise ValueError(f"Expected latent_tokens_coord shape [num_latent, {self.coord_dim}], got {latent_tokens_coord.shape}")
        
        # --- Compute or use precomputed neighbors ---
        if self.precompute_edges:
            if encoder_nbrs is None:
                raise ValueError("encoder_nbrs required when precompute_edges=True")
            neighbors_per_scale = encoder_nbrs
        else:
            neighbors_per_scale = self._compute_neighbors(x_coord, latent_tokens_coord, coord_mode)
        
        # --- Lift input features ---
        pndata = pndata.permute(0, 2, 1)  # [batch, channels, nodes] for ChannelMLP
        pndata = self.lifting(pndata).permute(0, 2, 1)  # Back to [batch, nodes, channels]
        
        # --- Prepare scale weights if enabled ---
        if self.use_scale_weights:
            scale_weights = self.scale_weighting(latent_tokens_coord)  # [num_latent, num_scales]
            scale_weights = self.scale_weight_activation(scale_weights)
        
        # --- Process each scale ---
        if coord_mode == 'fx':
            encoded_scales = self._forward_fx_mode(
                x_coord, pndata, latent_tokens_coord, neighbors_per_scale
            )
        else:
            encoded_scales = self._forward_vx_mode(
                x_coord, pndata, latent_tokens_coord, neighbors_per_scale
            )
        
        # --- Combine scales ---
        if len(encoded_scales) == 1:
            encoded = encoded_scales[0]
        else:
            if self.use_scale_weights:
                # Weighted combination
                encoded = torch.zeros_like(encoded_scales[0])
                for i, enc in enumerate(encoded_scales):
                    weights = scale_weights[:, i:i+1].unsqueeze(0)  # [1, num_latent, 1]
                    encoded += weights * enc
            else:
                # Simple average
                encoded = torch.stack(encoded_scales, dim=0).mean(dim=0)
        
        return encoded
    
    def _forward_fx_mode(self, x_coord, pndata, latent_coord, neighbors_per_scale):
        """Forward pass for fixed coordinate mode"""
        batch_size = pndata.shape[0]
        encoded_scales = []
        
        for _, neighbors in enumerate(neighbors_per_scale):
            # Apply edge drop before passing to AGNO and geoembed
            neighbors_dropped = apply_edge_drop_csr(
                neighbors, 
                self.sampling_strategy, 
                self.max_neighbors, 
                self.sample_ratio, 
                self.training
            )
            
            # Prepare coordinates for kernel
            if self.node_embedding:
                phys_coord = node_pos_encode(x_coord)
                latent_coord_processed = node_pos_encode(latent_coord)
            else:
                phys_coord = x_coord
                latent_coord_processed = latent_coord
            
            # Apply AGNO for current scale
            encoded = self.agno(
                y=phys_coord,
                x=latent_coord_processed,
                f_y=pndata,
                neighbors=neighbors_dropped
            )
            
            # Apply geometric embedding if enabled
            if self.use_geoembed:
                geoembedding = self.geoembed(
                    input_geom=x_coord,
                    latent_queries=latent_coord,
                    spatial_nbrs=neighbors_dropped
                )
                # Expand to batch size and concatenate
                geoembedding = geoembedding.unsqueeze(0).expand(batch_size, -1, -1)
                encoded = torch.cat([encoded, geoembedding], dim=-1)
                # Apply recovery MLP
                encoded = encoded.permute(0, 2, 1)
                encoded = self.recovery(encoded).permute(0, 2, 1)
            
            encoded_scales.append(encoded)
        
        return encoded_scales
    
    def _forward_vx_mode(self, x_coord, pndata, latent_coord, neighbors_per_batch):
        """Forward pass for variable coordinate mode"""
        batch_size = x_coord.shape[0]
        encoded_scales = []
        
        for scale_idx in range(len(self.scales)):
            encoded_batch = []
            
            for b in range(batch_size):
                x_b = x_coord[b]  # [num_nodes, coord_dim]
                pndata_b = pndata[b:b+1]  # [1, num_nodes, in_channels]
                neighbors_b = neighbors_per_batch[b][scale_idx]
                
                # Apply edge drop before passing to AGNO and geoembed
                neighbors_b_dropped = apply_edge_drop_csr(
                    neighbors_b, 
                    self.sampling_strategy, 
                    self.max_neighbors, 
                    self.sample_ratio, 
                    self.training
                )
                
                # Prepare coordinates for kernel
                if self.node_embedding:
                    phys_coord = node_pos_encode(x_b)
                    latent_coord_processed = node_pos_encode(latent_coord)
                else:
                    phys_coord = x_b
                    latent_coord_processed = latent_coord
                
                # Apply AGNO for current batch and scale
                encoded_b = self.agno(
                    y=phys_coord,
                    x=latent_coord_processed,
                    f_y=pndata_b,
                    neighbors=neighbors_b_dropped
                )
                
                # Apply geometric embedding if enabled
                if self.use_geoembed:
                    geoembedding = self.geoembed(
                        input_geom=x_b,
                        latent_queries=latent_coord,
                        spatial_nbrs=neighbors_b_dropped
                    )
                    geoembedding = geoembedding.unsqueeze(0)  # Add batch dim
                    encoded_b = torch.cat([encoded_b, geoembedding], dim=-1)
                    # Apply recovery MLP
                    encoded_b = encoded_b.permute(0, 2, 1)
                    encoded_b = self.recovery(encoded_b).permute(0, 2, 1)
                
                encoded_batch.append(encoded_b)
            
            # Stack batch results
            encoded_scale = torch.cat(encoded_batch, dim=0)
            encoded_scales.append(encoded_scale)
        
        return encoded_scales

############
# Unified MAGNO Decoder
############
class MAGNODecoder(nn.Module):
    """
    Unified MAGNO Decoder supporting both 2D/3D and fixed/variable coordinate modes.
    """
    
    def __init__(self, in_channels: int, out_channels: int, config: MAGNOConfig):
        super().__init__()
        
        # --- Store configuration ---
        self.config = config
        self.coord_dim = config.coord_dim
        self.scales = config.scales
        self.use_scale_weights = config.use_scale_weights
        self.precompute_edges = config.precompute_edges
        self.use_geoembed = config.use_geoembed
        self.node_embedding = config.node_embedding
        
        # --- Initialize neighbor search ---
        self.nb_search = NeighborSearch(method = config.neighbor_search_method)
        self.neighbor_cache = {}
        
        # --- Store edge drop parameters ---
        self.sampling_strategy = config.sampling_strategy
        self.max_neighbors = config.max_neighbors
        self.sample_ratio = config.sample_ratio
        
        # --- Determine kernel input dimension ---
        kernel_coord_dim = self._compute_kernel_coord_dim()
        kernel_input_dim = kernel_coord_dim * 2  # query + key coordinates
        
        if config.transform_type in ["nonlinear", "nonlinear_kernelonly"]:
            kernel_input_dim += in_channels
        
        # --- Build MLP layer sizes ---
        mlp_sizes = [kernel_input_dim] + [config.hidden_size] * config.mlp_layers + [in_channels]
        
        # --- Initialize core modules ---
        self.agno = AGNO(
            channel_mlp_layers=mlp_sizes,
            transform_type=config.transform_type,
            use_attn=config.use_attention,
            attention_type=config.attention_type,
            coord_dim=kernel_coord_dim,
            use_torch_scatter=config.use_torch_scatter
        )
        
        self.projection = ChannelMLP(
            in_channels=in_channels,
            hidden_channels=config.hidden_size,
            out_channels=out_channels,
            n_layers=1
        )
        
        # --- Optional geometric embedding ---
        if self.use_geoembed:
            self.geoembed = GeometricEmbedding(
                input_dim=self.coord_dim,
                output_dim=in_channels,
                method=config.embedding_method,
                pooling=config.pooling
            )
            self.recovery = ChannelMLP(
                in_channels=2 * in_channels,
                out_channels=in_channels,
                n_layers=1
            )
        
        # --- Optional scale weighting ---
        if self.use_scale_weights:
            self.scale_weighting = nn.Sequential(
                nn.Linear(kernel_coord_dim, config.hidden_size // 4),
                nn.ReLU(),
                nn.Linear(config.hidden_size // 4, len(self.scales))
            )
            self.scale_weight_activation = nn.Softmax(dim=-1)
    
    def _compute_kernel_coord_dim(self) -> int:
        """Compute the effective coordinate dimension for kernel computation"""
        coord_dim = self.coord_dim
        if self.node_embedding:
            coord_dim = self.coord_dim * 4 * 2
        return coord_dim
    
    def _detect_coordinate_mode(self, query_coord: torch.Tensor) -> Literal['fx', 'vx']:
        """Automatically detect coordinate mode based on input shape"""
        if query_coord.ndim == 2:
            return 'fx'
        elif query_coord.ndim == 3:
            return 'vx'
        else:
            raise ValueError(f"query_coord must be 2D or 3D tensor, got shape {query_coord.shape}")
    
    def _compute_neighbors(self, latent_coord: torch.Tensor, query_coord: torch.Tensor,
                          mode: Literal['fx', 'vx']) -> List:
        """Compute neighbor lists with caching support"""
        cache_key = f"dec_{mode}_{latent_coord.shape}_{query_coord.shape}_{tuple(self.scales)}"
        
        if cache_key in self.neighbor_cache:
            return self.neighbor_cache[cache_key]
        
        neighbors_per_scale = []
        
        if mode == 'fx':
            # Fixed coordinates
            for scale in self.scales:
                scaled_radius = self.config.radius * scale
                neighbors = self.nb_search(
                    data=latent_coord,
                    queries=query_coord,
                    radius=scaled_radius
                )
                neighbors_per_scale.append(neighbors)
        
        else:  # mode == 'vx'
            # Variable coordinates
            batch_size = query_coord.shape[0]
            neighbors_per_batch = []
            
            for b in range(batch_size):
                neighbors_per_scale_batch = []
                for scale in self.scales:
                    scaled_radius = self.config.radius * scale
                    neighbors = self.nb_search(
                        data=latent_coord,  # Same latent grid for all batches
                        queries=query_coord[b],  # Different query coords per batch
                        radius=scaled_radius
                    )
                    neighbors_per_scale_batch.append(neighbors)
                neighbors_per_batch.append(neighbors_per_scale_batch)
            neighbors_per_scale = neighbors_per_batch
        
        self.neighbor_cache[cache_key] = neighbors_per_scale
        return neighbors_per_scale
    
    def forward(self,
                latent_tokens_coord: torch.Tensor,
                rndata: torch.Tensor,
                query_coord: torch.Tensor,
                decoder_nbrs: Optional[Union[List, List[List]]] = None) -> torch.Tensor:
        """
        Unified forward pass supporting both coordinate modes and dimensions.
        
        Parameters
        ----------
        latent_tokens_coord : torch.Tensor, shape [num_latent_nodes, coord_dim]
            Latent grid coordinates (source)
        rndata : torch.Tensor, shape [batch_size, num_latent_nodes, in_channels]
            Regional/latent node features
        query_coord : torch.Tensor  
            Query coordinates (target)
            - fx mode: [num_query, coord_dim] - shared across batch
            - vx mode: [batch_size, num_query, coord_dim] - per batch
        decoder_nbrs : Optional neighbor lists
            Precomputed neighbors if precompute_edges=True
            
        Returns
        -------
        torch.Tensor
            Decoded features at query coordinates
            - fx mode: [batch_size, num_query, out_channels]
            - vx mode: [batch_size, num_query, out_channels]
        """
        
        # --- Auto-detect coordinate mode ---
        coord_mode = self._detect_coordinate_mode(query_coord)
        batch_size = rndata.shape[0]
        
        # --- Validate inputs ---
        if coord_mode == 'fx':
            if query_coord.shape[1] != self.coord_dim:
                raise ValueError(f"Expected query_coord shape [num_query, {self.coord_dim}], got {query_coord.shape}")
            num_query = query_coord.shape[0]
        else:  # vx mode
            if query_coord.shape[0] != batch_size or query_coord.shape[2] != self.coord_dim:
                raise ValueError(f"Expected query_coord shape [{batch_size}, num_query, {self.coord_dim}], got {query_coord.shape}")
            num_query = query_coord.shape[1]
        
        if latent_tokens_coord.shape[1] != self.coord_dim:
            raise ValueError(f"Expected latent_tokens_coord shape [num_latent, {self.coord_dim}], got {latent_tokens_coord.shape}")
        
        # --- Compute or use precomputed neighbors ---
        if self.precompute_edges:
            if decoder_nbrs is None:
                raise ValueError("decoder_nbrs required when precompute_edges=True")
            neighbors_per_scale = decoder_nbrs
        else:
            neighbors_per_scale = self._compute_neighbors(latent_tokens_coord, query_coord, coord_mode)
        
        # --- Prepare scale weights if enabled ---
        if self.use_scale_weights:
            if coord_mode == 'fx':
                scale_weights = self.scale_weighting(query_coord)  # [num_query, num_scales]
            else:
                # For vx mode, use the first batch's coordinates for scale weights
                scale_weights = self.scale_weighting(query_coord[0])  # [num_query, num_scales]
            scale_weights = self.scale_weight_activation(scale_weights)
        
        # --- Process each scale ---
        if coord_mode == 'fx':
            decoded_scales = self._forward_fx_mode(
                latent_tokens_coord, rndata, query_coord, neighbors_per_scale
            )
        else:
            decoded_scales = self._forward_vx_mode(
                latent_tokens_coord, rndata, query_coord, neighbors_per_scale
            )
        
        # --- Combine scales ---
        if len(decoded_scales) == 1:
            decoded = decoded_scales[0]
        else:
            if self.use_scale_weights:
                # Weighted combination
                decoded = torch.zeros_like(decoded_scales[0])
                for i, dec in enumerate(decoded_scales):
                    weights = scale_weights[:, i:i+1].unsqueeze(0)  # [1, num_query, 1]
                    decoded += weights * dec
            else:
                # Simple average
                decoded = torch.stack(decoded_scales, dim=0).mean(dim=0)
        
        # --- Apply final projection ---
        decoded = decoded.permute(0, 2, 1)  # [batch, channels, query] for ChannelMLP
        decoded = self.projection(decoded).permute(0, 2, 1)  # Back to [batch, query, channels]
        
        return decoded
    
    def _forward_fx_mode(self, latent_coord, rndata, query_coord, neighbors_per_scale):
        """Forward pass for fixed coordinate mode"""
        batch_size = rndata.shape[0]
        decoded_scales = []
        
        for _, neighbors in enumerate(neighbors_per_scale):
            # Apply edge drop before passing to AGNO and geoembed
            neighbors_dropped = apply_edge_drop_csr(
                neighbors, 
                self.sampling_strategy, 
                self.max_neighbors, 
                self.sample_ratio, 
                self.training
            )
            
            # Prepare coordinates for kernel
            if self.node_embedding:
                latent_coord_processed = node_pos_encode(latent_coord)
                query_coord_processed = node_pos_encode(query_coord)
            else:
                latent_coord_processed = latent_coord
                query_coord_processed = query_coord
            
            # Apply AGNO for current scale
            decoded = self.agno(
                y=latent_coord_processed,
                x=query_coord_processed,
                f_y=rndata,
                neighbors=neighbors_dropped
            )
            
            # Apply geometric embedding if enabled
            if self.use_geoembed:
                geoembedding = self.geoembed(
                    input_geom=latent_coord,
                    latent_queries=query_coord,
                    spatial_nbrs=neighbors_dropped
                )
                # Expand to batch size and concatenate
                geoembedding = geoembedding.unsqueeze(0).expand(batch_size, -1, -1)
                decoded = torch.cat([decoded, geoembedding], dim=-1)
                # Apply recovery MLP
                decoded = decoded.permute(0, 2, 1)
                decoded = self.recovery(decoded).permute(0, 2, 1)
            
            decoded_scales.append(decoded)
        
        return decoded_scales
    
    def _forward_vx_mode(self, latent_coord, rndata, query_coord, neighbors_per_batch):
        """Forward pass for variable coordinate mode"""
        batch_size = query_coord.shape[0]
        decoded_scales = []
        
        for scale_idx in range(len(self.scales)):
            decoded_batch = []
            
            for b in range(batch_size):
                query_b = query_coord[b]  # [num_query, coord_dim]
                rndata_b = rndata[b:b+1]  # [1, num_latent, in_channels]
                neighbors_b = neighbors_per_batch[b][scale_idx]
                
                # Apply edge drop before passing to AGNO and geoembed
                neighbors_b_dropped = apply_edge_drop_csr(
                    neighbors_b, 
                    self.sampling_strategy, 
                    self.max_neighbors, 
                    self.sample_ratio, 
                    self.training
                )
                
                # Prepare coordinates for kernel
                if self.node_embedding:
                    latent_coord_processed = node_pos_encode(latent_coord)
                    query_coord_processed = node_pos_encode(query_b)
                else:
                    latent_coord_processed = latent_coord
                    query_coord_processed = query_b
                
                # Apply AGNO for current batch and scale
                decoded_b = self.agno(
                    y=latent_coord_processed,
                    x=query_coord_processed,
                    f_y=rndata_b,
                    neighbors=neighbors_b_dropped
                )
                
                # Apply geometric embedding if enabled
                if self.use_geoembed:
                    geoembedding = self.geoembed(
                        input_geom=latent_coord,
                        latent_queries=query_b,
                        spatial_nbrs=neighbors_b_dropped
                    )
                    geoembedding = geoembedding.unsqueeze(0)  # Add batch dim
                    decoded_b = torch.cat([decoded_b, geoembedding], dim=-1)
                    # Apply recovery MLP
                    decoded_b = decoded_b.permute(0, 2, 1)
                    decoded_b = self.recovery(decoded_b).permute(0, 2, 1)
                
                decoded_batch.append(decoded_b)
            
            # Stack batch results
            decoded_scale = torch.cat(decoded_batch, dim=0)
            decoded_scales.append(decoded_scale)
        
        return decoded_scales


# ---------------------------------------------------------------------------------------------
# GAOT src/model/layers/attn.py l.19-317
# ---------------------------------------------------------------------------------------------
@dataclass
class AttentionConfig:
    num_heads: int = 8                      # Number of attention heads (for multi-head attention)
    num_kv_heads: int = 8                   # Number of attention heads for Key and Value (Grouped Query Attention)
    use_conditional_norm: bool = False      # Whether to use time conditional normalization
    cond_norm_hidden_size: int = 4          # Hidden size for the time conditional normalization
    atten_dropout: float = 0.0              # Dropout probability in the attention module

@dataclass
class TransformerConfig:
    patch_size: int = 8                              # Size of the patches for the structured latent tokens
    hidden_size: int = 256                           # Hidden size of the transformer
    use_attn_norm: bool = True                       # Whether to use normalization in the attention module
    use_ffn_norm: bool = True                        # Whether to use normalization in the feedforward network
    norm_eps: float = 1e-6                           # Epsilon value for layer normalization
    num_layers: int = 3                              # Number of transformer blocks
    positional_embedding: str = 'absolute'           # Positional embedding type, supports ['absolute', 'rope']
    use_long_range_skip: bool = True                 # Set it to True for UViT processor
    ffn_multiplier: int = 4                          # FFN hidden size multiplier (ffn_hidden = hidden_size * ffn_multiplier)
    attn_config: AttentionConfig = field(default_factory=AttentionConfig)   # Configuration for the attention sub-module

############
# Attention
############
class GroupQueryFlashAttention(nn.Module):
    def __init__(self, 
                 input_size: int,
                 hidden_size: int,  
                 num_heads: int = 8,
                 num_kv_heads: int = 8,
                 use_conditional_norm: bool = False,
                 cond_norm_hidden_size: int = 4,
                 atten_dropout: float = 0.0,
                 positional_embedding: str = "absolute"
                 ):
        super().__init__()
        assert hidden_size % num_heads == 0, f"hidden_size {hidden_size} must be divisible by num_heads {num_heads}"
        assert num_heads % num_kv_heads == 0, f"num_heads {num_heads} must be divisible by num_kv_heads {num_kv_heads}"
        self.num_heads = num_heads 
        self.num_kv_heads = num_kv_heads
        self.num_repeat = num_heads // num_kv_heads
        self.head_dim = hidden_size // num_heads 
        self.atten_dropout = atten_dropout

        kv_hidden_size = self.head_dim * self.num_kv_heads

        self.q_proj = nn.Linear(input_size, hidden_size, bias=False)
        self.k_proj = nn.Linear(input_size, kv_hidden_size, bias=False)
        self.v_proj = nn.Linear(input_size, kv_hidden_size, bias=False)
        self.o_proj = nn.Linear(hidden_size, input_size, bias=False)  # output back to input_size

        if use_conditional_norm:
            self.correction = ConditionedNorm(1, input_size, cond_norm_hidden_size)
        else:
            self.correction = None
            
        if positional_embedding == "rope":
            self.rotary_emb = RotaryEmbedding(dim=self.head_dim)

    def forward(self, x, condition: Optional[float] = None, relative_positions: Optional[torch.Tensor] = None):
        """
        Parameters
        ----------
        x: torch.Tensor, shape (..., seq_len, input_size)

        Returns
        -------
        torch.Tensor, shape (..., seq_len, input_size)
        """
        
        if self.correction is not None:
            x = self.correction(c=condition, x=x)
        
        q = self.q_proj(x)
        k = self.k_proj(x)
        v = self.v_proj(x)

        batch_size, seq_len, _ = q.size()

        q = q.view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)  # (batch_size, num_heads, seq_len, head_dim)
        k = k.view(batch_size, seq_len, self.num_kv_heads, self.head_dim).transpose(1, 2)
        v = v.view(batch_size, seq_len, self.num_kv_heads, self.head_dim).transpose(1, 2)

        if self.num_kv_heads != self.num_heads:
            k = k.repeat_interleave(self.num_repeat, dim=1)
            v = v.repeat_interleave(self.num_repeat, dim=1)

        if relative_positions is not None:
            q = self.rotary_emb.rotate_queries_or_keys(q)
            k = self.rotary_emb.rotate_queries_or_keys(k)

        if self.training:
            dp = self.atten_dropout
        else:
            dp = 0.0
        x = F.scaled_dot_product_attention(q, k, v, attn_mask=None, dropout_p=dp)

        x = x.transpose(1, 2).contiguous().view(batch_size, seq_len, -1)
        x = self.o_proj(x)
        
        return x

    @classmethod
    def from_config(cls, input_size: int, hidden_size: int, config: AttentionConfig, positional_embedding: str = "absolute"):
        return cls(
            input_size=input_size,
            hidden_size=hidden_size,
            positional_embedding=positional_embedding,
            **shallow_asdict(config)
        )

############
# Feedforward Network
############
class FFN(nn.Module):
    def __init__(self,
                input_size: int, 
                ffn_hidden_size: int,  # Directly specify FFN hidden size
                use_conditional_norm: bool = False, 
                cond_norm_hidden_size: int = 4
                ):
        super().__init__()
        self.w1 = nn.Linear(input_size, ffn_hidden_size, bias=False)
        self.w2 = nn.Linear(ffn_hidden_size, input_size, bias=False)
        self.w3 = nn.Linear(input_size, ffn_hidden_size, bias=False)

        if use_conditional_norm:
            self.correction = ConditionedNorm(1, input_size, cond_norm_hidden_size)
        else:
            self.correction = None

    def forward(self, x, condition: Optional[float] = None):
        x = self.w2(F.silu(self.w1(x)) * self.w3(x))

        if self.correction is not None:
            x = self.correction(c=condition, x=x)

        return x

############
# Normalization
############
class RMSNorm(torch.nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def _norm(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)

    def forward(self, x):
        output = self._norm(x.float()).type_as(x)
        return output * self.weight

############
# Transformer Block
############
class TransformerBlock(nn.Module):
    def __init__(self, 
                input_size: int, 
                config: TransformerConfig,
                skip_connection: bool = False
                ):
        super().__init__()
        hidden_size = config.hidden_size
        ffn_hidden_size = hidden_size * config.ffn_multiplier
        
        self.attn = GroupQueryFlashAttention.from_config(
            input_size=input_size, 
            hidden_size=hidden_size,
            config=config.attn_config,
            positional_embedding=config.positional_embedding
        )
        
        self.ffn = FFN(
            input_size=input_size, 
            ffn_hidden_size=ffn_hidden_size,
            use_conditional_norm=config.attn_config.use_conditional_norm,
            cond_norm_hidden_size=config.attn_config.cond_norm_hidden_size
        )

        self.attn_norm = RMSNorm(input_size, eps=config.norm_eps) if config.use_attn_norm else None 
        self.ffn_norm = RMSNorm(input_size, eps=config.norm_eps) if config.use_ffn_norm else None 

        self.skip_connection = skip_connection
        if self.skip_connection:
            self.skip_proj = nn.Linear(input_size * 2, input_size)
            
    def forward(
        self,
        x: torch.Tensor,
        condition: Optional[float] = None,
        relative_positions: Optional[torch.Tensor] = None,
        skip: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Parameters
        ----------
        x: torch.Tensor, shape (..., seq_len, input_size)
        condition: Optional[float]

        Returns
        -------
        torch.Tensor, shape (..., seq_len, input_size)
        """
        if self.skip_connection and skip is not None:
            x = torch.cat([x, skip], dim=-1)
            x = self.skip_proj(x)
        
        h = x if self.attn_norm is None else self.attn_norm(x)
        h = x + self.attn(h, condition=condition, relative_positions=relative_positions)
        h = h if self.ffn_norm is None else self.ffn_norm(h)
        out = h + self.ffn(h, condition=condition)
        return out

############
# Transformer
############
class Transformer(nn.Module):
    def __init__(self, 
                input_size: int, 
                output_size: int, 
                config: TransformerConfig = TransformerConfig()
                ):
        super().__init__()
        hidden_size = config.hidden_size
        num_layers = config.num_layers
        self.use_long_range_skip = config.use_long_range_skip


        if input_size != hidden_size:
            self.input_proj = nn.Linear(input_size, hidden_size)
            working_size = hidden_size
        else:
            self.input_proj = nn.Identity()
            working_size = input_size

        if working_size != output_size:
            self.output_proj = nn.Linear(working_size, output_size)
        else:
            self.output_proj = nn.Identity()

        num_encoder_layers = num_layers // 2
        num_decoder_layers = num_layers // 2
        middle_layer_exists = (num_layers % 2 == 1)

        self.encoder_layers = nn.ModuleList([
            TransformerBlock(
                input_size=working_size,
                config=config,
                skip_connection=False
            ) for _ in range(num_encoder_layers)
        ])

        self.middle_layer = None
        if middle_layer_exists:
            self.middle_layer = TransformerBlock(
                input_size=working_size,
                config=config,
                skip_connection=False
            )

        self.decoder_layers = nn.ModuleList([
            TransformerBlock(
                input_size=working_size,
                config=config,
                skip_connection=True
            ) for _ in range(num_decoder_layers)
        ])

    def forward(self, x: torch.Tensor, condition: Optional[float] = None, relative_positions: Optional[torch.Tensor] = None) -> torch.Tensor:
        """ 
        Parameters
        ----------
        x: torch.Tensor 
            [..., seq_len, input_size]
        
        Returns
        -------
        torch.Tensor
            [..., seq_len, output_size]
        """
        x = self.input_proj(x)
        skips = []
        
        for layer in self.encoder_layers:
            x = layer(x, condition=condition, relative_positions=relative_positions)
            skips.append(x)

        if self.middle_layer is not None:
            x = self.middle_layer(x, condition=condition, relative_positions=relative_positions)
    
        for layer in self.decoder_layers:
            skip = skips.pop() if self.use_long_range_skip else None
            x = layer(x, condition=condition, relative_positions=relative_positions, skip=skip)
        
        x = self.output_proj(x)
        return x


# ---------------------------------------------------------------------------------------------
# GAOT src/model/gaot.py l.11-306 (the time-dependent autoregressive_predict, l.308-478, is not used)
# ---------------------------------------------------------------------------------------------
class GAOT(nn.Module):
    """
    Geometry-Aware Operator Transformer (GAOT) for 2D/3D meshes with fixed or variable coordinates.
    Architecture: MAGNO Encoder + Vision Transformer + MAGNO Decoder
    
    Supports:
    - 2D and 3D coordinate spaces
    - Fixed coordinates (fx) and variable coordinates (vx) modes
    """

    def __init__(self,
                 input_size: int,
                 output_size: int,
                 config: Optional[dataclass] = None):
        nn.Module.__init__(self)
        
        # Validate parameters
        coord_dim = config.args.magno.coord_dim
        if coord_dim not in [2, 3]:
            raise ValueError(f"coord_dim must be 2 or 3, got {coord_dim}")
            
        # --- Define model parameters ---
        self.input_size = input_size
        self.output_size = output_size
        self.coord_dim = coord_dim
        self.node_latent_size = config.args.magno.lifting_channels 
        self.patch_size = config.args.transformer.patch_size
        
        # Get latent token dimensions
        latent_tokens_size = config.latent_tokens_size
        if coord_dim == 2:
            if len(latent_tokens_size) != 2:
                raise ValueError(f"For 2D, latent_tokens_size must have 2 dimensions, got {len(latent_tokens_size)}")
            self.H = latent_tokens_size[0]
            self.W = latent_tokens_size[1]
            self.D = None
        else:  # 3D
            if len(latent_tokens_size) != 3:
                raise ValueError(f"For 3D, latent_tokens_size must have 3 dimensions, got {len(latent_tokens_size)}")
            self.H = latent_tokens_size[0]
            self.W = latent_tokens_size[1] 
            self.D = latent_tokens_size[2]

        # Initialize encoder, processor, and decoder
        self.encoder = self.init_encoder(input_size, self.node_latent_size, config.args.magno)
        self.processor = self.init_processor(self.node_latent_size, config.args.transformer)
        self.decoder = self.init_decoder(output_size, self.node_latent_size, config.args.magno)
    
    def init_encoder(self, input_size, latent_size, config):
        return MAGNOEncoder(
            in_channels=input_size,
            out_channels=latent_size,
            config=config
        )
    
    def init_processor(self, node_latent_size, config):
        # Initialize the Vision Transformer processor
        if self.coord_dim == 2:
            patch_volume = self.patch_size * self.patch_size
        else:  # 3D
            patch_volume = self.patch_size * self.patch_size * self.patch_size
            
        self.patch_linear = nn.Linear(patch_volume * node_latent_size,
                                      patch_volume * node_latent_size)
    
        self.positional_embedding_name = config.positional_embedding
        self.positions = self._get_patch_positions()

        return Transformer(
            input_size=node_latent_size * patch_volume,
            output_size=node_latent_size * patch_volume,
            config=config
        )

    def init_decoder(self, output_size, latent_size, config):
        return MAGNODecoder(
            in_channels=latent_size,
            out_channels=output_size,
            config=config
        )

    def _get_patch_positions(self):
        """
        Generate positional embeddings for the patches.
        """
        P = self.patch_size
        
        if self.coord_dim == 2:
            num_patches_H = self.H // P
            num_patches_W = self.W // P
            positions = torch.stack(torch.meshgrid(
                torch.arange(num_patches_H, dtype=torch.float32),
                torch.arange(num_patches_W, dtype=torch.float32),
                indexing='ij'
            ), dim=-1).reshape(-1, 2)
        else:  # 3D
            num_patches_H = self.H // P
            num_patches_W = self.W // P
            num_patches_D = self.D // P
            positions = torch.stack(torch.meshgrid(
                torch.arange(num_patches_H, dtype=torch.float32),
                torch.arange(num_patches_W, dtype=torch.float32),
                torch.arange(num_patches_D, dtype=torch.float32),
                indexing='ij'
            ), dim=-1).reshape(-1, 3)

        return positions

    def _compute_absolute_embeddings(self, positions, embed_dim):
        """
        Compute absolute embeddings for the given positions.
        """
        num_pos_dims = positions.size(1)
        dim_touse = embed_dim // (2 * num_pos_dims)
        freq_seq = torch.arange(dim_touse, dtype=torch.float32, device=positions.device)
        inv_freq = 1.0 / (10000 ** (freq_seq / dim_touse))
        sinusoid_inp = positions[:, :, None] * inv_freq[None, None, :]
        pos_emb = torch.cat([torch.sin(sinusoid_inp), torch.cos(sinusoid_inp)], dim=-1)
        pos_emb = pos_emb.view(positions.size(0), -1)
        return pos_emb

    def encode(self, x_coord: torch.Tensor, 
               pndata: torch.Tensor, 
               latent_tokens_coord: torch.Tensor, 
               encoder_nbrs: list) -> torch.Tensor:
        
        encoded = self.encoder(
            x_coord=x_coord, 
            pndata=pndata,
            latent_tokens_coord=latent_tokens_coord,
            encoder_nbrs=encoder_nbrs)
        
        return encoded

    def process(self, rndata: Optional[torch.Tensor] = None,
                condition: Optional[float] = None
                ) -> torch.Tensor:
        """
        Process regional node data through Vision Transformer.
        
        Parameters
        ----------
        rndata : torch.Tensor
            Regional node data of shape [..., n_regional_nodes, node_latent_size]
        condition : Optional[float]
            The condition of the model
        
        Returns
        -------
        torch.Tensor
            Processed regional node data of same shape
        """
        batch_size = rndata.shape[0]
        n_regional_nodes = rndata.shape[1]
        C = rndata.shape[2]
        P = self.patch_size
        
        if self.coord_dim == 2:
            H, W = self.H, self.W
            
            # Check input shape
            assert n_regional_nodes == H * W, \
                f"n_regional_nodes ({n_regional_nodes}) != H*W ({H}*{W})"
            assert H % P == 0 and W % P == 0, \
                f"H({H}) and W({W}) must be divisible by P({P})"

            # Reshape to 2D patches
            num_patches_H = H // P
            num_patches_W = W // P
            
            # Reshape to patches: [batch, H, W, C] -> [batch, num_patches, P*P*C]
            rndata = rndata.view(batch_size, H, W, C)
            rndata = rndata.view(batch_size, num_patches_H, P, num_patches_W, P, C)
            rndata = rndata.permute(0, 1, 3, 2, 4, 5).contiguous()
            rndata = rndata.view(batch_size, num_patches_H * num_patches_W, P * P * C)
            
        else:  # 3D
            H, W, D = self.H, self.W, self.D
            
            # Check input shape
            assert n_regional_nodes == H * W * D, \
                f"n_regional_nodes ({n_regional_nodes}) != H*W*D ({H}*{W}*{D})"
            assert H % P == 0 and W % P == 0 and D % P == 0, \
                f"H({H}), W({W}), D({D}) must be divisible by P({P})"

            # Reshape to 3D patches
            num_patches_H = H // P
            num_patches_W = W // P
            num_patches_D = D // P
            
            # Reshape to patches: [batch, H*W*D, C] -> [batch, num_patches, P*P*P*C]
            rndata = rndata.view(batch_size, H, W, D, C)
            rndata = rndata.view(batch_size, num_patches_H, P, num_patches_W, P, num_patches_D, P, C)
            rndata = rndata.permute(0, 1, 3, 5, 2, 4, 6, 7).contiguous()
            rndata = rndata.view(batch_size, num_patches_H * num_patches_W * num_patches_D, P * P * P * C)
        
        # Apply patch linear transformation
        rndata = self.patch_linear(rndata)
        pos = self.positions.to(rndata.device)
        
        # Apply positional encoding
        if self.positional_embedding_name == 'absolute':
            patch_volume = P ** self.coord_dim
            pos_emb = self._compute_absolute_embeddings(pos, patch_volume * self.node_latent_size)
            rndata = rndata + pos_emb
            relative_positions = None
        elif self.positional_embedding_name == 'rope':
            relative_positions = pos
        
        # Apply transformer processor
        rndata = self.processor(rndata, condition=condition, relative_positions=relative_positions)
        
        # Reshape back to original regional nodes format
        if self.coord_dim == 2:
            rndata = rndata.view(batch_size, num_patches_H, num_patches_W, P, P, C)
            rndata = rndata.permute(0, 1, 3, 2, 4, 5).contiguous()
            rndata = rndata.view(batch_size, H * W, C)
        else:  # 3D
            rndata = rndata.view(batch_size, num_patches_H, num_patches_W, num_patches_D, P, P, P, C)
            rndata = rndata.permute(0, 1, 4, 2, 5, 3, 6, 7).contiguous()
            rndata = rndata.view(batch_size, H * W * D, C)

        return rndata

    def decode(self, latent_tokens_coord: torch.Tensor, 
               rndata: torch.Tensor, 
               query_coord: torch.Tensor, 
               decoder_nbrs: list) -> torch.Tensor:
        
        decoded = self.decoder(
            latent_tokens_coord=latent_tokens_coord,
            rndata=rndata, 
            query_coord=query_coord,
            decoder_nbrs=decoder_nbrs)
        
        return decoded

    def forward(self,
                latent_tokens_coord: torch.Tensor,
                xcoord: torch.Tensor,
                pndata: torch.Tensor,
                query_coord: Optional[torch.Tensor] = None,
                encoder_nbrs: Optional[list] = None,
                decoder_nbrs: Optional[list] = None,
                condition: Optional[float] = None,
                ) -> torch.Tensor:
        """
        Forward pass for GAOT model.

        Parameters
        ----------
        latent_tokens_coord : torch.Tensor
            Regional node coordinates of shape [n_regional_nodes, coord_dim] (fx mode)
            or [batch_size, n_regional_nodes, coord_dim] (vx mode)
        xcoord : torch.Tensor
            Physical node coordinates of shape [n_physical_nodes, coord_dim] (fx mode) 
            or [batch_size, n_physical_nodes, coord_dim] (vx mode)
        pndata : torch.Tensor
            Physical node data of shape [batch_size, n_physical_nodes, input_size]
        query_coord : Optional[torch.Tensor]
            Query coordinates for output, defaults to xcoord
        encoder_nbrs : Optional[list]
            Precomputed neighbors for encoder
        decoder_nbrs : Optional[list] 
            Precomputed neighbors for decoder
        condition : Optional[float]
            Conditioning value for the model. Please don't use this variable for any condition now. The interface is not stable and will be updated in the future.
            Just concatenate the condition to the pndata.

        Returns
        -------
        torch.Tensor
            Output tensor of shape [batch_size, n_query_nodes, output_size]
        """
        # Encode: Map physical nodes to regional nodes
        rndata = self.encode(
            x_coord=xcoord, 
            pndata=pndata,
            latent_tokens_coord=latent_tokens_coord,
            encoder_nbrs=encoder_nbrs)
        
        # Process: Apply Vision Transformer on regional nodes
        rndata = self.process(
            rndata=rndata, 
            condition=condition)

        # Decode: Map regional nodes back to query nodes
        if query_coord is None:
            query_coord = xcoord
        output = self.decode(
            latent_tokens_coord=latent_tokens_coord,
            rndata=rndata, 
            query_coord=query_coord,
            decoder_nbrs=decoder_nbrs)

        return output


# ---------------------------------------------------------------------------------------------
# GAOT src/utils/scaling.py l.37-163 (CoordinateScaler); src/utils/optimizers.py l.34-61 (CustomLRScheduler)
# ---------------------------------------------------------------------------------------------

class CoordinateScaler:
    """
    Coordinate scaling utility with different scaling strategies.
    """
    
    def __init__(self, target_range: Tuple[float, float] = (-1, 1), 
                 mode: str = "per_dim_scaling"):
        """
        Initialize coordinate scaler.
        
        Args:
            target_range: Target (min, max) range for scaling
            mode: Scaling mode ['global_scaling', 'per_dim_scaling']
        """
        self.target_range = target_range
        self.mode = mode
        self.scale_params = None
        
    def fit(self, coords: torch.Tensor):
        """
        Fit scaling parameters to coordinate data.
        
        Args:
            coords: Coordinate tensor of shape [..., coord_dim]
        """
        if self.mode == "global_scaling":
            # Use global min/max across all dimensions
            global_min = torch.min(coords).item()
            global_max = torch.max(coords).item()
            self.scale_params = {
                'min': torch.tensor([global_min] * coords.shape[-1]),
                'max': torch.tensor([global_max] * coords.shape[-1])
            }
        
        elif self.mode == "per_dim_scaling":
            # Use per-dimension min/max
            coords_flat = coords.view(-1, coords.shape[-1])
            coord_min = torch.min(coords_flat, dim=0)[0]
            coord_max = torch.max(coords_flat, dim=0)[0]
            
            # Avoid division by zero
            coord_range = coord_max - coord_min
            coord_range = torch.where(coord_range == 0, torch.ones_like(coord_range), coord_range)
            
            self.scale_params = {
                'min': coord_min,
                'max': coord_max,
                'range': coord_range
            }
        
        else:
            raise ValueError(f"Unsupported scaling mode: {self.mode}")
    
    def transform(self, coords: torch.Tensor) -> torch.Tensor:
        """
        Transform coordinates using fitted scaling parameters.
        
        Args:
            coords: Input coordinates
            
        Returns:
            torch.Tensor: Scaled coordinates
        """
        if self.scale_params is None:
            # Auto-fit if not already fitted
            self.fit(coords)
        original_shape = coords.shape
        coords_flat = coords.view(-1, original_shape[-1])
        
        if self.mode == "global_scaling":
            coord_min = self.scale_params['min'].to(coords.device)
            coord_max = self.scale_params['max'].to(coords.device)
            coord_range = coord_max - coord_min
            coord_range = torch.where(coord_range == 0, torch.ones_like(coord_range), coord_range)
            
        elif self.mode == "per_dim_scaling":
            coord_min = self.scale_params['min'].to(coords.device)
            coord_range = self.scale_params['range'].to(coords.device)
        
        # Normalize to [0, 1]
        normalized = (coords_flat - coord_min) / coord_range
        
        # Scale to target range
        target_min, target_max = self.target_range
        scaled = normalized * (target_max - target_min) + target_min
        
        return scaled.view(original_shape)
    
    def inverse_transform(self, coords: torch.Tensor) -> torch.Tensor:
        """
        Inverse transform coordinates back to original scale.
        
        Args:
            coords: Scaled coordinates
            
        Returns:
            torch.Tensor: Original scale coordinates
        """
        if self.scale_params is None:
            raise ValueError("Scaler must be fitted before inverse transform")
        
        original_shape = coords.shape
        coords_flat = coords.view(-1, coords.shape[-1])
        
        # Scale back from target range to [0, 1]
        target_min, target_max = self.target_range
        normalized = (coords_flat - target_min) / (target_max - target_min)
        
        if self.mode == "global_scaling":
            coord_min = self.scale_params['min'].to(coords.device)
            coord_max = self.scale_params['max'].to(coords.device)
            coord_range = coord_max - coord_min
            coord_range = torch.where(coord_range == 0, torch.ones_like(coord_range), coord_range)
            
        elif self.mode == "per_dim_scaling":
            coord_min = self.scale_params['min'].to(coords.device)
            coord_range = self.scale_params['range'].to(coords.device)
        
        # Scale back to original range
        original = normalized * coord_range + coord_min
        
        return original.view(original_shape)
    
    def __call__(self, coords: torch.Tensor) -> torch.Tensor:
        """Transform coordinates (callable interface)."""
        return self.transform(coords)

class CustomLRScheduler(_LRScheduler):
    def __init__(self, optimizer, total_epochs, warmup_epochs, cosine_epochs, exp_decay_epochs,
                 initial_lr, max_lr, min_lr, final_lr, last_epoch=-1):
        self.total_epochs = total_epochs
        self.warmup_epochs = warmup_epochs
        self.cosine_epochs = cosine_epochs
        self.exp_decay_epochs = exp_decay_epochs
        self.initial_lr = initial_lr
        self.max_lr = max_lr
        self.min_lr = min_lr
        self.final_lr = final_lr
        super(CustomLRScheduler, self).__init__(optimizer, last_epoch)

    def get_lr(self):
        if self.last_epoch < self.warmup_epochs:
            # first phase (warm up): initial_lr to max_lr
            lr = self.initial_lr + (self.max_lr - self.initial_lr) * (self.last_epoch / max(1, self.warmup_epochs - 1))
        elif self.last_epoch < self.warmup_epochs + self.cosine_epochs:
            # second stage (cosine): max_lr to min_lr
            epoch = self.last_epoch - self.warmup_epochs
            cosine_ratio = (1 + np.cos(np.pi * epoch / self.cosine_epochs)) / 2
            lr = self.min_lr + (self.max_lr - self.min_lr) * cosine_ratio
        else:
            # third stage (expontential)： min_lr to final_lr
            epoch = self.last_epoch - self.warmup_epochs - self.cosine_epochs
            decay_steps = max(1, self.exp_decay_epochs - 1)
            lr = self.min_lr * ((self.final_lr / self.min_lr) ** (epoch / decay_steps))
        return [lr for _ in self.optimizer.param_groups]


# ---------------------------------------------------------------------------------------------
# GAOT-3D src/utils/scale.py l.13-26 (rescale); src/model/layers/magno.py l.165-295 (bidirectional radius + kNN graph of the industrial 3-D configuration)
# ---------------------------------------------------------------------------------------------
def rescale(x:torch.Tensor, lims=(-1,1))->torch.Tensor:
    """
    Parameters
    ----------
    x: torch.Tensor
        ND tensor
    
    Returns
    -------
    x_normalized: torch.Tensor
        ND tensor
    """
    return (x-x.min()) / (x.max()-x.min()) * (lims[1] - lims[0]) + lims[0]

def _get_encoder_strategy(
    neighbor_strategy: str,
    phys_pos: torch.Tensor,
    batch_idx_phys: torch.Tensor,
    latent_tokens_pos: torch.Tensor,
    batch_idx_latent: torch.Tensor,
    radius: float,
    k_neighbors: int):
    """
    Encoder strategies: latent tokens as query points, fetching from physical points
    Edge direction: physical -> latent (info flows from physical to latent)
    """ 
    device = phys_pos.device
    edge_index_knn = None
    edge_index_radius = None
    
    if neighbor_strategy in ['knn', 'bidirectional']:
        # Each physical point connects to k nearest latent tokens
        edge_index_knn = pyg_knn(
            x=latent_tokens_pos,      
            y=phys_pos,               
            k=k_neighbors,            
            batch_x=batch_idx_latent, 
            batch_y=batch_idx_phys    
        ) # Returns [phys_idx, latent_idx] 
    
    if neighbor_strategy in ['radius', 'bidirectional']:
        # Latent tokens as centers, find physical points within radius
        edge_index_radius_raw = pyg_radius(
            x=phys_pos,               
            y=latent_tokens_pos,      
            r=radius,
            batch_x=batch_idx_phys,
            batch_y=batch_idx_latent,
            #max_num_neighbors=50000
        ) # Returns [latent_idx, phys_idx]
        edge_index_radius = edge_index_radius_raw.flip(0)
    # Combine strategies
    if neighbor_strategy == 'knn':
        return edge_index_knn if edge_index_knn is not None else torch.empty((2,0), dtype=torch.long, device=device)
    elif neighbor_strategy == 'radius':
        return edge_index_radius if edge_index_radius is not None else torch.empty((2,0), dtype=torch.long, device=device)
    elif neighbor_strategy == 'bidirectional':
        edges = []
        if edge_index_knn is not None:
            edges.append(edge_index_knn)
        if edge_index_radius is not None:
            edges.append(edge_index_radius)
        
        if len(edges) == 0:
            return torch.empty((2,0), dtype=torch.long, device=device)
        elif len(edges) == 1:
            return edges[0]
        else:
            combined = torch.cat(edges, dim=1)
            return coalesce(combined)  # Remove duplicates and sort
    else:
        raise ValueError(f"Unknown encoder strategy: {neighbor_strategy}")

def _get_decoder_strategy(
    neighbor_strategy: str,
    phys_pos: torch.Tensor,
    batch_idx_phys: torch.Tensor,
    latent_tokens_pos: torch.Tensor,
    batch_idx_latent: torch.Tensor,
    radius: float,
    k_neighbors: int):
    """
    Decoder strategies: physical points as query points, fetching from latent tokens
    Edge direction: latent -> physical (info flows from latent to physical)
    """
    device = phys_pos.device
    edge_index_knn = None
    edge_index_radius = None
    
    if neighbor_strategy in ['knn', 'bidirectional']:
        # Each physical point connects to k nearest latent tokens
        edge_index_knn_raw = pyg_knn(
            x=latent_tokens_pos,      
            y=phys_pos,               
            k=k_neighbors,            
            batch_x=batch_idx_latent, 
            batch_y=batch_idx_phys    
        ) # Returns [phys_idx, latent_idx]
        edge_index_knn = edge_index_knn_raw.flip(0) # [latent_idx, phys_idx]
    
    if neighbor_strategy in ['radius', 'bidirectional']:
        # Physical points as centers, find latent tokens within radius
        edge_index_radius_raw = pyg_radius(
            x=latent_tokens_pos,      
            y=phys_pos,               
            r=radius,
            batch_x=batch_idx_latent,
            batch_y=batch_idx_phys,
            #max_num_neighbors=50000
        ) # Returns [phys_idx, latent_idx]
        edge_index_radius = edge_index_radius_raw.flip(0)
    
    if neighbor_strategy == 'reverse':
        # Use the reverse of encoder graph
        # Get encoder graph and flip edge direction
        encoder_edges = _get_encoder_strategy(
            'bidirectional',  # Use bidirectional as default for reverse
            phys_pos, batch_idx_phys,
            latent_tokens_pos, batch_idx_latent,
            radius, k_neighbors
        )
        # Encoder gives [phys_idx, latent_idx], we want [latent_idx, phys_idx]
        return encoder_edges.flip(0)
    
    # Combine strategies
    if neighbor_strategy == 'knn':
        return edge_index_knn if edge_index_knn is not None else torch.empty((2,0), dtype=torch.long, device=device)
    elif neighbor_strategy == 'radius':
        return edge_index_radius if edge_index_radius is not None else torch.empty((2,0), dtype=torch.long, device=device)
    elif neighbor_strategy == 'bidirectional':
        edges = []
        if edge_index_knn is not None:
            edges.append(edge_index_knn)
        if edge_index_radius is not None:
            edges.append(edge_index_radius)
        
        if len(edges) == 0:
            return torch.empty((2,0), dtype=torch.long, device=device)
        elif len(edges) == 1:
            return edges[0]
        else:
            combined = torch.cat(edges, dim=1)
            return coalesce(combined)  # Remove duplicates and sort
    else:
        raise ValueError(f"Unknown decoder strategy: {neighbor_strategy}")


# ============================================================================================= #
# TaskKit wrapper: the published GAOT configuration, the per-step graphs, the authors'
# optimiser / schedule / loss, mapped onto this task's driver (see the edit-file docstring).
# ============================================================================================= #
# Paper Tab. B.2 defaults (arXiv 2505.18781 App. B.6.4) in the fields of the release's
# MAGNOConfig / TransformerConfig; the multiscale radii of App. F.5 / B.6.4 on the 2-D airfoils.
GAOT_2D = dict(
    latent_tokens_size=(64, 64),
    magno=dict(coord_dim=2, radius=0.011, scales=[2.0, 3.0, 4.0], use_scale_weights=True,
               hidden_size=64, mlp_layers=3, lifting_channels=32,
               use_attention=True, attention_type='cosine',
               use_geoembed=True, embedding_method='statistical', pooling='max',
               transform_type='linear', sampling_strategy=None, max_neighbors=None, sample_ratio=None,
               node_embedding=False, neighbor_search_method='torch_cluster', use_torch_scatter=True,
               neighbor_strategy='radius', precompute_edges=True),
    transformer=dict(patch_size=2, hidden_size=256, use_attn_norm=True, use_ffn_norm=True, norm_eps=1e-6,
                     num_layers=5, positional_embedding='rope', use_long_range_skip=True, ffn_multiplier=4,
                     attn=dict(num_heads=8, num_kv_heads=8, use_conditional_norm=False,
                               cond_norm_hidden_size=4, atten_dropout=0.2)),
)
# Industrial 3-D configuration (App. B.6.4, NASA-CRM): latent tokens [64, 64, 32], single-scale radius
# 0.033 with the bidirectional (radius + kNN, k = 1) graph of App. B.5, patch 2, 10 transformer layers,
# everything else as Tab. B.2.
GAOT_3D = dict(
    latent_tokens_size=(64, 64, 32),
    magno=dict(GAOT_2D['magno'], coord_dim=3, radius=0.033, scales=[1.0], use_scale_weights=False,
               neighbor_strategy='bidirectional'),
    transformer=dict(GAOT_2D['transformer'], num_layers=10),
)
K_NEIGHBORS = 1
# GAOT-3D src/data/metadata.py l.60-76 ('incompressible_fluids/nasa_crm'): the CRM surface domain in
# the raw CFD frame (metres; axes x, y = span, z = up) and the raw x extent it implies.
NASA_CRM_DOMAIN = ([2.3495, -29.460142, 2.3101413], [66.744965, 29.460142, 8.833843])
# AirfRANS: the bounding box of the training meshes replaces the metadata domain_x (set from the training
# set in set_training_set; these values = the box of the full_train meshes, used until then)
AIRFRANS_DOMAIN = ([-2.162, -1.621], [4.227, 1.617])
# Optimiser (Tab. B.1 + the release's example configs, config/examples/time_indep/*.json):
# AdamW lr 8e-4, weight decay 1e-5, "mix" schedule max 1e-3 / min 1e-4 / final 5e-5, no clipping.
LR, WEIGHT_DECAY, MAX_LR, MIN_LR, FINAL_LR = 8e-4, 1e-5, 1e-3, 1e-4, 5e-5


class _EpochScheduler:
    """The release steps CustomLRScheduler once per EPOCH (utils/optimizers.py l.262-263); the driver
    calls step() after every optimizer step, so the epoch scheduler advances every steps_per_epoch."""

    def __init__(self, scheduler, steps_per_epoch):
        self.scheduler, self.steps_per_epoch, self.n = scheduler, max(int(steps_per_epoch), 1), 0

    def step(self):
        self.n += 1
        if self.n % self.steps_per_epoch == 0:
            self.scheduler.step()

    def get_last_lr(self):
        return self.scheduler.get_last_lr()

    def state_dict(self):
        return {"n": self.n, "scheduler": self.scheduler.state_dict()}


def _csr_from_edges(src, dst, num_queries):
    """GAOT-3D edge_index (source, query) -> the release's CSR neighbour dict (grouped by query)."""
    order = torch.argsort(dst, stable=True)
    counts = torch.bincount(dst, minlength=num_queries)
    return {'neighbors_index': src[order].long(),
            'neighbors_row_splits': torch.cat([torch.zeros(1, dtype=torch.long, device=dst.device),
                                               torch.cumsum(counts, dim=0)])}


class Model(nn.Module):
    """GAOT (src/model/gaot.py) on one mesh per step (batch 1, variable coordinates)."""
    # GAOT builds its own multiscale graphs between the nodes and its latent tokens
    uses_radius_graph = False

    def __init__(self, args):
        super(Model, self).__init__()
        self.__name__ = 'Custom'
        self.args = args
        self.aircraft = getattr(args, 'geometry', 'airfoil') == 'aircraft'
        spec = GAOT_3D if self.aircraft else GAOT_2D
        mc = dict(spec['magno'])
        tc = dict(spec['transformer'])
        attn = AttentionConfig(**tc.pop('attn'))
        magno_cfg = MAGNOConfig(**mc)
        trans_cfg = TransformerConfig(attn_config=attn, **tc)
        config = types.SimpleNamespace(latent_tokens_size=spec['latent_tokens_size'],
                                       args=types.SimpleNamespace(magno=magno_cfg, transformer=trans_cfg))
        # inputs (c): airfoil = the fx columns after the coordinates [u_inf cos a, u_inf sin a, sdf, n_x, n_y]
        # (the release feeds only the non-coordinate input functions, static_trainer.py l.172-176);
        # aircraft = GAOT-3D's encoder_feature_attr ["pos", "c"]: rescaled position + [Mach, AoA]
        self.space_dim = args.space_dim
        if self.aircraft:
            fs = getattr(args, 'fx_cols', None) or {'freestream': (3, 5)}
            self.c_cols = tuple(fs['freestream'])
            input_size = 3 + (self.c_cols[1] - self.c_cols[0])
        else:
            self.c_cols = (args.space_dim, args.fun_dim)
            input_size = args.fun_dim - args.space_dim
        self.gaot = GAOT(input_size=input_size, output_size=args.out_dim, config=config)
        self.radius, self.scales = magno_cfg.radius, list(magno_cfg.scales)
        self.nb_search = NeighborSearch(method=magno_cfg.neighbor_search_method)
        dom = AIRFRANS_DOMAIN if not self.aircraft else ([-3.417, 0.0, -2.290], [1.583, 0.498, 2.290])
        self.register_buffer('dom_lo', torch.tensor(dom[0], dtype=torch.float32))
        self.register_buffer('dom_hi', torch.tensor(dom[1], dtype=torch.float32))
        self.register_buffer('latent_tokens', self._latent_tokens())

    # ------------------------------------------------------------------ coordinates
    def _latent_tokens(self):
        if self.aircraft:
            # GAOT-3D stat.py l.238-252: grid over metadata domain_x, rescaled to [-1, 1] (global min / max)
            lo, hi = NASA_CRM_DOMAIN
            H, W, D = self.gaot.H, self.gaot.W, self.gaot.D
            meshgrid = torch.meshgrid(torch.linspace(lo[0], hi[0], H), torch.linspace(lo[1], hi[1], W),
                                      torch.linspace(lo[2], hi[2], D), indexing="ij")
            latent_queries = torch.stack(meshgrid, dim=-1).reshape(-1, 3)
            return rescale(latent_queries, (-1, 1))
        # release data_processor.py l.280-321: grid over domain_x, CoordinateScaler (per_dim_scaling)
        lo, hi = self.dom_lo.tolist(), self.dom_hi.tolist()
        meshgrid = torch.meshgrid(torch.linspace(lo[0], hi[0], self.gaot.H, dtype=torch.float32),
                                  torch.linspace(lo[1], hi[1], self.gaot.W, dtype=torch.float32), indexing='ij')
        latent_queries = torch.stack(meshgrid, dim=-1).reshape(-1, 2)
        self.coord_scaler = CoordinateScaler(target_range=(-1, 1), mode="per_dim_scaling")
        return self.coord_scaler(latent_queries)

    def _coords(self, pos):
        if self.aircraft:
            # our frame = GeoPT's similarity transform of the raw CRM frame (y <-> z swapped, y-min 0,
            # x-extent 5, x centred); map back to the raw axes and scale, then GAOT-3D's rescale over the
            # NASA-CRM domain (global min / max of domain_x, the full mesh's own min / max)
            lo_raw, hi_raw = NASA_CRM_DOMAIN
            k = (hi_raw[0] - lo_raw[0]) / (self.dom_hi[0] - self.dom_lo[0])
            raw = torch.stack([(pos[:, 0] - self.dom_lo[0]) * k + lo_raw[0],
                               pos[:, 2] * k,
                               (pos[:, 1] - self.dom_lo[1]) * k + lo_raw[2]], dim=-1)
            m, M = min(lo_raw), max(hi_raw)
            return (raw - m) / (M - m) * 2.0 - 1.0
        # the release's CoordinateScaler fitted on the latent grid (CustomDataset transform)
        if not hasattr(self, 'coord_scaler'):
            self.latent_tokens = self._latent_tokens().to(self.latent_tokens)
        return self.coord_scaler.transform(pos)

    def set_training_set(self, sims):
        # domain_x = the bounding box of every node of every training mesh (the release takes it from
        # the dataset metadata; here from the training set only)
        lo = np.min([s[0].min(0) for s in sims], axis=0)
        hi = np.max([s[0].max(0) for s in sims], axis=0)
        self.dom_lo.copy_(torch.as_tensor(lo, dtype=torch.float32))
        self.dom_hi.copy_(torch.as_tensor(hi, dtype=torch.float32))
        self.latent_tokens.copy_(self._latent_tokens().to(self.latent_tokens))
        print(f"GAOT domain box {lo.tolist()} .. {hi.tolist()}", flush=True)

    # ------------------------------------------------------------------ graphs
    def build_graphs(self, coords, latent):
        """Encoder (nodes -> tokens) and decoder (tokens -> nodes) neighbour lists per scale."""
        enc, dec = [], []
        with torch.no_grad():
            if not self.aircraft:
                # release graph_builder.py l.63-78 (torch_cluster backend)
                for scale in self.scales:
                    scaled_radius = self.radius * scale
                    enc.append(self.nb_search(coords, latent, scaled_radius))
                    dec.append(self.nb_search(latent, coords, scaled_radius))
            else:
                # GAOT-3D bidirectional build (magno.py l.165-295), converted to the release's CSR
                zp = torch.zeros(coords.shape[0], dtype=torch.long, device=coords.device)
                zl = torch.zeros(latent.shape[0], dtype=torch.long, device=coords.device)
                for scale in self.scales:
                    scaled_radius = self.radius * scale
                    e = _get_encoder_strategy('bidirectional', coords, zp, latent, zl, scaled_radius, K_NEIGHBORS)
                    enc.append(_csr_from_edges(e[0], e[1], latent.shape[0]))
                    d = _get_decoder_strategy('bidirectional', coords, zp, latent, zl, scaled_radius, K_NEIGHBORS)
                    dec.append(_csr_from_edges(d[0], d[1], coords.shape[0]))
        return [enc], [dec]

    def inputs(self, x, fx):
        coords = self._coords(x[0].to(fx.dtype))
        if self.aircraft:
            pndata = torch.cat([coords, fx[0, :, self.c_cols[0]:self.c_cols[1]]], dim=-1)
        else:
            pndata = fx[0, :, self.c_cols[0]:self.c_cols[1]]
        return coords, pndata.unsqueeze(0)

    def forward(self, x, fx, T=None, geo=None):
        coords, pndata = self.inputs(x, fx)
        latent = self.latent_tokens
        encoder_nbrs, decoder_nbrs = self.build_graphs(coords, latent)
        # static_trainer.py l.194-200 (variable coordinates): query = the input nodes
        return self.gaot(latent_tokens_coord=latent, xcoord=coords.unsqueeze(0), pndata=pndata,
                         encoder_nbrs=encoder_nbrs, decoder_nbrs=decoder_nbrs)

    # ------------------------------------------------------------------ recipe
    def training_loss(self, out, y, surf, geometry):
        # base_trainer.py l.71: nn.MSELoss() between normalised prediction and target (paper App. B.6.1)
        return nn.MSELoss()(out, y)

    def configure_optimizers(self, cfg):
        # utils/optimizers.py AdamWOptimizer l.196 and the "mix" schedule l.212-232, over the task's epochs
        optimizer = torch.optim.AdamW(self.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
        epoch = int(cfg.epochs)
        warmup_epochs = int(0.02 * epoch)
        cosine_epochs = int(0.90 * epoch)
        exp_decay_epochs = epoch - warmup_epochs - cosine_epochs
        if warmup_epochs == 0:
            warmup_epochs = 1
            cosine_epochs -= 1
        if exp_decay_epochs == 0:
            exp_decay_epochs = 1
            cosine_epochs -= 1
        scheduler = CustomLRScheduler(
            optimizer=optimizer,
            total_epochs=epoch,
            warmup_epochs=warmup_epochs,
            cosine_epochs=cosine_epochs,
            exp_decay_epochs=exp_decay_epochs,
            initial_lr=LR,
            max_lr=MAX_LR,
            min_lr=MIN_LR,
            final_lr=FINAL_LR
        )
        return optimizer, _EpochScheduler(scheduler, cfg.steps_per_epoch)
'''

_CONFIG_OVERRIDES = "CONFIG_OVERRIDES = {'max_grad_norm': None, 'precision': 'fp32', 'grad_accum': 1}\n"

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
