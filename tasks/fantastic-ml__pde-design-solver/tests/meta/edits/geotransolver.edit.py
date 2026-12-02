"""GeoTransolver baseline (Adams, Ranade, Nidhan, Nabian, Akhare, Cherukuri, Choudhry, "GeoTransolver:
Learning Physics on Irregular Domains Using Multi-scale Geometry Aware Physics Attention Transformer",
arXiv 2512.20399) -- rigorous codebase edit ops.

Source: NVIDIA/physicsnemo@d6535a6dd02e6dda70e325a4739e0fc2a190f981 (the authors' release).
What is ported (Custom.py is generated from these files; every computation on the path the published
configuration uses is verbatim, see "Removed" below):
  * physicsnemo/models/geotransolver/geotransolver.py l.198-932: GeoTransolver (context builder ->
    per-stream preprocess MLP -> concatenation of the local ball-query features -> GALE blocks ->
    LayerNorm + Linear head).
  * physicsnemo/models/geotransolver/context_projector.py l.108-379 (_SliceToContextMixin,
    ContextProjector: the slice-encoding half of Physics-Attention), l.491-604
    (GeometricFeatureProcessor: ball query -> flattened neighbour coordinates -> MLP -> tanh),
    l.607-763 (MultiScaleFeatureExtractor: per radius, input-to-geometry context tokens and
    geometry-to-input local features), l.766-1069 (GlobalContextBuilder: context = [multi-scale
    tokens, geometry tokens, global tokens], built once per forward and reused by every block).
  * physicsnemo/nn/module/gale.py l.51-241 (_mix_self_and_cross, the cross-attention of the slice
    tokens to the context, the GALE forward), l.244-427 (GALE, _gale_cross_init: sigmoid-gated
    blend of slice self-attention and context cross-attention), l.766-1032 (GALEBlock).
  * physicsnemo/nn/module/physics_attention.py l.58-206 (_project_input,
    _compute_slices_from_projections), l.209-660 (PhysicsAttentionBase, PhysicsAttentionIrregularMesh:
    Transolver's Physics-Attention).
  * physicsnemo/nn/module/mlp_layers.py l.32-173 (Mlp); physicsnemo/models/transolver/transolver.py
    l.81 (_TransolverMlp, an Mlp with a key remap for older checkpoints only).
  * physicsnemo/nn/module/ball_query.py l.32-114 (BQWarp) and
    physicsnemo/nn/functional/neighbors/radius_search/_torch_impl.py l.59-178 + utils.py l.20-78
    (the radius search: the library's own registered torch backend; see deviation 3).
  * examples/cfd/external_aerodynamics/transformer_models/src/train.py l.96-157 (CombinedOptimizer),
    l.350-358 (how the model is called: local_embedding = embeddings, local_positions =
    embeddings[..., :3], geometry, global_embedding = fx), l.815-838 (Muon on every 2-D parameter
    + AdamW on the rest, StepLR); inference_utils.py l.35-145 (batched_inference_loop: a random
    permutation of the mesh in blocks of the training resolution, the full geometry with every block).
  * physicsnemo/datapipes/cae/transolver_datapipe.py l.266-403 (preprocess_volume_data,
    process_geometry: translation by the centre of mass of the surface, division by
    reference_scale; embeddings = [positions, sdf, normals]; geometry = surface coordinates;
    fx = the global operating parameters as ONE token, broadcast_global_features false).
  * torch/optim/_muon.py of PyTorch v2.9.0 l.25-71, 74-86, 89-204, 287-362 (torch.optim.Muon, which
    the recipe calls; the image's PyTorch 2.5.1 predates it).
Config (the authors' volume recipe): conf/model/geotransolver.yaml + conf/geotransolver_volume.yaml:
n_hidden 256, n_head 8, mlp_ratio 2, slice_num 128, act gelu, dropout 0, plus false, GALE attention,
weighted state mixing, include_local_features true, radii [0.01, 0.05, 0.25, 1.0, 2.5, 5.0],
neighbors_in_radius [4, 8, 16, 64, 128, 256], n_hidden_local 32, global_dim 2, geometry_dim 3;
conf/training/base.yaml: AdamW lr 1e-3, weight decay 1e-4, betas (0.9, 0.999), eps 1e-8 (Muon with the
same lr / weight decay and adjust_lr_fn "match_rms_adamw" on 2-D weights), StepLR step 100 epochs,
gamma 0.5; precision float32 (no TF32 is enabled anywhere in the recipe), no gradient clipping;
conf/data/core.yaml: translational_invariance + scale_invariance with reference_scale
[12.0, 4.5, 3.25] (the DrivAerML volume box, DoMINO config bounding_box [-3.5, 8.5] x [-2.25, 2.25] x
[-0.32, 3.0]), 200,000 query points per step and per inference block; geometry_sampling 300,000.
Depth: 6 GALE blocks (see deviation 1). 9,076,810 parameters.

How an AirfRANS sample is mapped onto the recipe's inputs (batch 1):
  centre c = mean of the airfoil (wall) nodes (the recipe: mean of the STL cell centres);
  scaled coordinates p = (pos - c) / (6, 3), z = 0 appended (deviation 2);
  local_embedding = [p_x, p_y, fx_sdf, fx_nx, fx_ny] (the recipe's [positions, sdf, normals]; the
    driver's normalised wall distance and wall normals), functional_dim 5;
  local_positions = (p_x, p_y, 0) of the query nodes (= embeddings[..., :3] in the recipe);
  geometry = (p_x, p_y, 0) of EVERY airfoil node of the simulation (~1,000 points; the recipe samples
    300,000 points of the car's STL surface);
  global_embedding = the freestream token [u_inf cos a, u_inf sin a] (driver-normalised fx[..., 2:4],
    one token of width 2; the recipe's global_dim-2 token [air density, stream velocity], and the
    paper's SHIFT-Wing global parameters (angle of attack, Mach) -- for AirfRANS the freestream vector
    carries the Reynolds number and the angle of attack);
  output = the normalised [u, v, p, nut] of the query nodes.
  Training: select_training_nodes draws the driver's own uniform 32,000-node sample (same rng call)
  and adds every airfoil node, which forward() uses ONLY as the geometry point cloud; the queries and
  the loss are the 32,000 sampled nodes. Inference (predict_mesh): the recipe's batched_inference_loop,
  a random permutation of the whole mesh split into blocks of 32,000 (the training resolution) plus a
  remainder block, each block with the full airfoil geometry.

Deviations:
  1. Depth 6 instead of 20 GALE blocks: the paper's own depth-ablation configuration (Tab. 2, "6 layers,
     9M"), chosen over the main 20-block recipe (29.5M here) for evaluation cost (a 20-block run trains
     about 3.6x longer). The 20-block configuration is edits/geotransolver_d20.edit.py. Everything else in the recipe is kept (width 256 +
     6 x 32 local features = 448 channels per block, 6 ball-query scales, slice_num 128).
  2. 2-D data: BQWarp requires 3-D points, so the coordinates get z = 0 (distances, neighbour sets and
     the module are unchanged; the z columns of the processors' first linear layers see zeros). The
     radii are kept as published, in the recipe's normalised frame: the recipe divides coordinates by
     the extent of its CFD domain (reference_scale = the DrivAerML volume box, 12 x 4.5 x 3.25), so its
     radii are fractions of the domain extent; here the divisor is the AirfRANS domain crop
     [-2, 4] x [-1.5, 1.5] (6 x 3, chord 1 m), so r = 0.01 / 0.05 / 0.25 is 0.06 / 0.3 / 1.5 m along
     x and 0.03 / 0.15 / 0.75 m along y, and r >= 1 covers the whole domain (the k nearest points). This anisotropic
     per-axis scaling is the recipe's (12 vs 4.5 vs 3.25).
  3. Ball query backend: radius_search dispatches to its Warp backend when warp is installed and to
     its registered torch backend otherwise. warp is not in the image, so the torch backend (ported
     verbatim) is used: the k nearest points within the radius, nearest first, empty slots zero. The
     Warp kernel returns the same set when at most k points are in the ball, but otherwise the first k
     in hash-grid order; physicsnemo's own backend comparison treats the two as interchangeable
     (order-invariant compare_forward). No pip dependency is needed.
  4. torch.optim.Muon is ported from PyTorch v2.9.0 (absent in 2.5.1) verbatim except the
     torch.compile guard decorator and the tensor-lr helper (lr is a float here).
  5. Loss: the task's AirfRANS criterion (per-field MSE over the sampled volume nodes + per-field MSE
     over the sampled wall nodes), not the recipe's plain MSE over all query points; the paper proposes
     no loss, and every reference baseline trains on the task criterion.
  6. Budget and batch: 400 epochs (task) instead of 501, batch 1 simulation per optimizer step (task)
     instead of one sample per GPU of a multi-GPU node (the paper's throughput runs: 8 x H100, batch 8); the StepLR schedule is kept in epochs (x0.5 every 100 epochs,
     stepped per optimizer step with step_size = 100 epochs of steps), so the run ends at lr 1.25e-4
     where the recipe's 501-epoch run spends its last epoch at 6.25e-5.
  7. 32,000 query points per training step and inference block (the task's sample size) instead of
     200,000, drawn uniformly (the recipe: a poisson-gap weighted draw, also uniform over the points).
  8. Eager mode: the recipe wraps the model in torch.compile (same math); not used here, as in the
     other ports (variable inference block sizes and geometry sizes recompile).
  Implementation-only speedup (marked "TaskKit speedup" in the code; what is computed is unchanged):
  the 12 ball queries of a forward pass (6 radii x 2 directions) share one distance matrix, computed
  by broadcasting instead of torch.cdist's compute_mode="donot_use_mm_for_euclid_dist" kernel (bitwise
  equal, ~40x faster); the reverse direction uses its transpose (bitwise the cdist of the swapped pair).
  This took the training step from ~620 ms to ~155 ms.
  Removed (switched off in the published config, no effect on the computation): Transformer Engine,
  Transolver++ (plus), structured-grid, FLARE / FLARE++ attention, concrete-dropout, activation
  checkpointing and ShardTensor branches; input-shape validation; return_embedding_states /
  return_point_features. Module and parameter names are kept, so the official state_dict loads
  strictly into self.model.
Verification: the official modules (the clone, with only physicsnemo.core / jaxtyping /
transformer_engine stubbed; torch radius-search backend) and the port, built with the same seed (identical
initial weights, the state_dict loads strictly) and then given identical perturbed weights, on a real
AirfRANS mesh (32,000 sampled query nodes + all 994 airfoil nodes, inputs built independently from the
recipe's transforms): forward outputs, all 250 parameter gradients and the whole-mesh predict_mesh
output (6 blocks) are bitwise identical in float32 and float64. The ported Muon matches a written-out
PyTorch 2.9 update bitwise (5 steps, 4 matrices). The shared-distance speedup leaves the training
losses bitwise unchanged.

3-D (NASA-CRM-Env), the recipe's surface variant on a surface-only mesh: positions minus the
centre of mass of the surface divided by an isotropic reference scale 13 (= 2.6 x the
GeoPT-normalised body length 5, the ratio of the DrivAerML box length 12 to the car length ~4.6);
local embedding = [positions, normals] (functional_dim 6); geometry = a uniform 8,192-node sample
of the query nodes (the recipe samples the STL surface; a dense 50,000 x 50,000 ball-query distance
matrix would not fit); global = the [Mach, AoA] token; 50,000 query nodes per step and inference
block; the loss is the driver's aircraft default (GeoPT relative L2).
"""

_FILE = "Neural-Solver-Library/models/Custom.py"

_CONTENT = r'''import itertools
import math
from collections.abc import MutableMapping, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange
from torch import Tensor
from torch.optim import Optimizer


# --------------------------------------------------------------------------------------------- #
# physicsnemo/nn/module/mlp_layers.py l.32-173 (Mlp); transolver.py l.81 (_TransolverMlp)
# --------------------------------------------------------------------------------------------- #
class Mlp(nn.Module):
    def __init__(
        self,
        in_features,
        hidden_features=None,
        out_features=None,
        act_layer=nn.GELU,
        drop=0.0,
        final_dropout=True,
        bias=True,
        use_batchnorm=False,
        spectral_norm=False,
        use_te=False,
    ):
        super().__init__()

        self.use_te = use_te

        out_features = out_features or in_features

        if hidden_features is None:
            hidden_features = [in_features]
        elif isinstance(hidden_features, int):
            hidden_features = [hidden_features]

        ### Resolve activation (activations.py ACT2FN: "gelu" -> nn.GELU)
        if isinstance(act_layer, str):
            act_layer = {"gelu": nn.GELU}[act_layer.lower()]()
        elif isinstance(act_layer, nn.Module):
            pass
        else:
            act_layer = act_layer()
            if not isinstance(act_layer, nn.Module):
                raise ValueError(
                    f"Activation layer must be a string or a module, got {type(act_layer)}"
                )

        linear_layer = nn.Linear

        ### Build layers
        layers = []
        dims = [in_features, *hidden_features, out_features]
        n_layers = len(dims) - 1

        for i, (in_dim, out_dim) in enumerate(itertools.pairwise(dims)):
            is_last = i == n_layers - 1
            linear = linear_layer(in_dim, out_dim, bias=bias)
            if spectral_norm:
                linear = nn.utils.parametrizations.spectral_norm(linear, name="weight")
            layers.append(linear)
            if use_batchnorm:
                layers.append(nn.BatchNorm1d(out_dim))
            if not is_last:
                layers.append(act_layer)
            if drop != 0 and (not is_last or final_dropout):
                layers.append(nn.Dropout(drop))

        self.layers = nn.Sequential(*layers)

    def forward(self, x):
        return self.layers(x)


class _TransolverMlp(Mlp):
    """transolver.py l.81: Mlp (its only addition is a key remap for older checkpoints)."""


# --------------------------------------------------------------------------------------------- #
# physicsnemo/nn/functional/neighbors/radius_search: utils.py l.20-78, _torch_impl.py l.59-178
# (the torch backend; deviation 3) and physicsnemo/nn/module/ball_query.py l.32-114 (BQWarp)
# --------------------------------------------------------------------------------------------- #
def validate_inputs(points, queries):
    if points.ndim == 2 and queries.ndim == 2:
        was_unbatched = True
    elif points.ndim == 3 and queries.ndim == 3:
        if points.shape[0] != queries.shape[0]:
            raise ValueError(
                f"Batch dimensions must match: points has {points.shape[0]}, "
                f"queries has {queries.shape[0]}"
            )
        was_unbatched = False
    else:
        raise ValueError(
            f"points and queries must have rank 2 (N, D) or 3 (B, N, D), "
            f"got ranks {points.ndim} and {queries.ndim}"
        )

    if points.shape[-1] != queries.shape[-1]:
        raise ValueError(
            f"points and queries must have the same number of coordinates, "
            f"got {points.shape[-1]} and {queries.shape[-1]}"
        )
    if points.shape[-1] == 0:
        raise ValueError("points and queries must have at least 1 coordinate, got 0")

    if was_unbatched:
        return points.unsqueeze(0), queries.unsqueeze(0), True
    return points, queries, False


def format_returns(indices, points, distances, return_dists, return_points):
    if return_points:
        if return_dists:
            return indices, points, distances
        return indices, points

    if return_dists:
        return indices, distances

    return indices


def _pairwise_distances(points, queries):
    """TaskKit speedup (implementation only): the (B, N, Q) Euclidean distance matrix of
    torch.cdist(points, queries, p=2.0, compute_mode="donot_use_mm_for_euclid_dist"), by broadcasting:
    the same per-pair sum of squared coordinate differences and square root (bitwise equal to the cdist
    kernel, checked in verification), ~40x faster than that kernel on 32,000 x 1,000 points."""
    return (points[:, :, None, :] - queries[:, None, :, :]).pow(2).sum(-1).sqrt()


def radius_search_impl(points, queries, radius, max_points=None, return_dists=False, return_points=False,
                       dists=None):
    """Pure PyTorch implementation of the radius search (the fixed-size max_points path; the
    dynamic max_points=None path is not used by BQWarp with neighbors_in_radius set).
    `dists` (TaskKit speedup, implementation only): the precomputed (B, N, Q) distance matrix of
    these points and queries, shared by all ball queries of one forward pass."""

    points, queries, was_unbatched = validate_inputs(points, queries)
    B = points.shape[0]

    if max_points is None:
        raise NotImplementedError("dynamic radius search is not used by GeoTransolver")

    # Deterministic output: fully batched via cdist + topk
    # dists: (B, N, Q)
    if dists is None:
        dists = torch.cdist(
            points, queries, p=2.0, compute_mode="donot_use_mm_for_euclid_dist"
        )

    # topk along dim=1 (points dim): (B, k, Q)
    k = min(max_points, dists.shape[1])
    values, indices = torch.topk(dists, k=k, dim=1, largest=False)

    # Filter to within radius: (B, k, Q)
    selection = values <= radius

    # Pad to (B, max_points, Q) if there are fewer points than max_points.
    # Padded slots are never selected, whatever the radius.
    if k < max_points:
        pad = (0, 0, 0, max_points - k)
        values = torch.nn.functional.pad(values, pad, value=0.0)
        indices = torch.nn.functional.pad(indices, pad, value=0)
        selection = torch.nn.functional.pad(selection, pad, value=False)

    selected_indices = torch.where(selection, indices, 0)
    # Transpose to (B, Q, max_points)
    selected_indices = selected_indices.permute(0, 2, 1)

    if return_dists:
        dists_out = torch.where(selection, values, 0).permute(0, 2, 1)
    else:
        dists_out = torch.empty(0, dtype=dists.dtype, device=dists.device)

    if return_points:
        # Gather points for each (batch, query, neighbor) triple
        # selection: (B, max_points, Q), indices: (B, max_points, Q)
        safe_locs = torch.where(selection)
        batch_loc, mp_loc, query_loc = safe_locs
        input_point_locs = indices[batch_loc, mp_loc, query_loc]
        selected_points = points[batch_loc, input_point_locs]
        output_points = torch.zeros(
            B,
            queries.shape[1],
            max_points,
            points.shape[-1],
            device=queries.device,
            dtype=points.dtype,
        )
        output_points[batch_loc, query_loc, mp_loc] = selected_points
        pts_out = output_points
    else:
        pts_out = torch.empty(
            0, max_points, points.shape[-1], device=points.device, dtype=points.dtype
        )

    if was_unbatched:
        selected_indices = selected_indices.squeeze(0)
        if return_dists:
            dists_out = dists_out.squeeze(0)
        if return_points:
            pts_out = pts_out.squeeze(0)

    return selected_indices, pts_out, dists_out


def radius_search(points, queries, radius, max_points=None, return_dists=False, return_points=False,
                  dists=None):
    """Torch-backend entry point for radius search with formatted returns."""
    indices, points_out, distances = radius_search_impl(
        points, queries, radius, max_points, return_dists, return_points, dists=dists
    )
    return format_returns(indices, points_out, distances, return_dists, return_points)


class BQWarp(nn.Module):
    """Ball-query layer (physicsnemo.nn.BQWarp)."""

    def __init__(self, radius=0.25, neighbors_in_radius=10):
        super().__init__()

        self.radius = radius
        self.neighbors_in_radius = neighbors_in_radius

    def forward(self, x, p_grid, reverse_mapping=True, dists=None):
        # dists: precomputed distances of the (points, queries) pair below (TaskKit speedup)
        if p_grid.shape[-1] != x.shape[-1] or x.shape[-1] != 3:
            raise ValueError("The last dimension of p_grid and x must be 3")

        if p_grid.ndim != 3:
            raise ValueError("p_grid must be 3D here (point clouds)")

        if reverse_mapping:
            mapping, outputs = radius_search(
                x,
                p_grid,
                self.radius,
                self.neighbors_in_radius,
                return_points=True,
                dists=dists,
            )
        else:
            mapping, outputs = radius_search(
                p_grid,
                x,
                self.radius,
                self.neighbors_in_radius,
                return_points=True,
            )

        return mapping, outputs


# --------------------------------------------------------------------------------------------- #
# physicsnemo/nn/module/physics_attention.py l.58-206, l.209-660 (Physics-Attention)
# --------------------------------------------------------------------------------------------- #
def _project_input(x, project_x, heads, dim_head, pattern, project_fx=None):
    px = rearrange(project_x(x), pattern, H=heads, D=dim_head)
    if project_fx is None:
        return px
    return px, rearrange(project_fx(x), pattern, H=heads, D=dim_head)


def _compute_slices_from_projections(slice_projections, fx, temperature, plus, proj_temperature=None):
    # Compute temperature-scaled softmax over slices (plus=False: global temperature)
    # Standard Transolver uses global temperature
    clamped_temp = torch.clamp(temperature, min=0.5, max=5).to(
        slice_projections.dtype
    )
    slice_weights = nn.functional.softmax(
        slice_projections / clamped_temp, dim=-1
    )  # (B, N, H, S)

    # Cast to the computation type (since the parameter is probably fp32)
    slice_weights = slice_weights.to(slice_projections.dtype)

    # Computing the slice tokens is a matmul followed by a normalization.
    # It can, unfortunately, overflow in reduced precision, so normalize first:
    slice_norm = slice_weights.sum(1) + 1e-2  # (B, H, S)
    normed_weights = slice_weights / (slice_norm[:, None, :, :])
    # Normed weights has shape (B, N, H, S)

    # Aggregate features: (B, N, H, S)^T @ (B, N, H, D) -> (B, H, S, D)
    slice_token = torch.matmul(
        normed_weights.permute(0, 2, 3, 1), fx.permute(0, 2, 1, 3)
    )

    # Return the original weights, not the normed weights:
    return slice_weights, slice_token


class PhysicsAttentionBase(nn.Module):
    def __init__(self, dim, heads, dim_head, dropout, slice_num, use_te, plus):
        super().__init__()
        inner_dim = dim_head * heads
        self.dim = dim
        self.dim_head = dim_head
        self.heads = heads
        self.plus = plus
        self.scale = dim_head**-0.5
        self.use_te = use_te

        self.softmax = nn.Softmax(dim=-1)
        self.dropout = nn.Dropout(dropout)

        # Learnable temperature parameter for slice weighting
        self.temperature = nn.Parameter(torch.ones([1, 1, heads, 1]) * 0.5)

        # Projection from head dimension to slice space
        self.in_project_slice = nn.Linear(dim_head, slice_num)

        # Initialize with orthogonal weights for better slice diversity
        for l_i in [self.in_project_slice]:
            torch.nn.init.orthogonal_(l_i.weight)

        # QKV projection for slice attention
        self.qkv_project = nn.Linear(dim_head, 3 * dim_head, bias=False)

        # Output projection
        self.out_linear = nn.Linear(inner_dim, dim)

        self.out_dropout = nn.Dropout(dropout)

    def _compute_slices_from_projections(self, slice_projections, fx):
        proj_temp = getattr(self, "proj_temperature", None) if self.plus else None
        return _compute_slices_from_projections(
            slice_projections, fx, self.temperature, self.plus, proj_temp
        )

    def _compute_slice_attention_sdpa(self, slice_tokens):
        qkv = self.qkv_project(slice_tokens)

        qkv = rearrange(qkv, " b h s (t d) -> b h s t d", t=3, d=self.dim_head)

        q_slice_token, k_slice_token, v_slice_token = qkv.unbind(3)

        # Apply scaled dot-product attention
        out_slice_token = torch.nn.functional.scaled_dot_product_attention(
            q_slice_token, k_slice_token, v_slice_token, is_causal=False
        )

        return out_slice_token

    def _project_attention_outputs(self, out_slice_token, slice_weights):
        # Weighted combination: (B, N, H, S) @ (B, H, S, D) -> (B, N, H, D)
        out_x = torch.einsum("bths,bhsd->bthd", slice_weights, out_slice_token)

        # Concatenate heads: (B, N, H, D) -> (B, N, C) where C = H*D
        out_x = rearrange(out_x, "b t h d -> b t (h d)")

        # Output projection with dropout
        out_x = self.out_linear(out_x)
        return self.out_dropout(out_x)


class PhysicsAttentionIrregularMesh(PhysicsAttentionBase):
    def __init__(self, dim, heads=8, dim_head=64, dropout=0.0, slice_num=64, use_te=True, plus=False):
        super().__init__(dim, heads, dim_head, dropout, slice_num, use_te, plus)
        inner_dim = dim_head * heads

        # Linear projections for irregular mesh data
        self.in_project_x = nn.Linear(dim, inner_dim)
        if not plus:
            self.in_project_fx = nn.Linear(dim, inner_dim)

    def project_input_onto_slices(self, x):
        fx = None if self.plus else self.in_project_fx
        return _project_input(
            x,
            self.in_project_x,
            self.heads,
            self.dim_head,
            "B N (H D) -> B N H D",
            project_fx=fx,
        )


# --------------------------------------------------------------------------------------------- #
# physicsnemo/nn/module/gale.py l.51-241, l.244-427, l.766-1032 (GALE attention and block)
# --------------------------------------------------------------------------------------------- #
def _mix_self_and_cross(self_attn, cross_attn, mode, state_mixing=None, concat_project=None):
    match mode:
        case "weighted":
            w = torch.sigmoid(state_mixing)
            return w * self_attn + (1 - w) * cross_attn
        case "concat_project":
            return concat_project(torch.cat([self_attn, cross_attn], dim=-1))
        case _:
            raise ValueError(f"Invalid state_mixing_mode: {mode!r}")


def _gale_compute_slice_attention_cross(module, slice_tokens, context):
    q_input = torch.cat(slice_tokens, dim=-2)

    q = module.cross_q(q_input)
    k = module.cross_k(context)
    v = module.cross_v(context)
    cross_attention = torch.nn.functional.scaled_dot_product_attention(
        q, k, v, is_causal=False
    )
    cross_attention = torch.split(cross_attention, slice_tokens[0].shape[-2], dim=-2)
    return list(cross_attention)


def _gale_forward_impl(module, x, context):
    x_mid, fx_mid = zip(*[module.project_input_onto_slices(_x) for _x in x])
    slice_projections = [module.in_project_slice(_x_mid) for _x_mid in x_mid]
    slice_weights, slice_tokens = zip(
        *[
            module._compute_slices_from_projections(proj, _fx_mid)
            for proj, _fx_mid in zip(slice_projections, fx_mid)
        ]
    )
    self_slice_token = [
        module._compute_slice_attention_sdpa(_slice_token)
        for _slice_token in slice_tokens
    ]
    if context is not None:
        cross_slice_token = [
            module.compute_slice_attention_cross([_slice_token], context)[0]
            for _slice_token in slice_tokens
        ]
        out_slice_token = [
            _mix_self_and_cross(
                sst,
                cst,
                module.state_mixing_mode,
                state_mixing=getattr(module, "state_mixing", None),
                concat_project=getattr(module, "concat_project", None),
            )
            for sst, cst in zip(self_slice_token, cross_slice_token)
        ]
    else:
        # Use only self-attention when no context is provided
        out_slice_token = self_slice_token
    outputs = [
        module._project_attention_outputs(ost, sw)
        for ost, sw in zip(out_slice_token, slice_weights)
    ]
    return outputs


def _gale_cross_init(self, dim_head, context_dim, use_te, state_mixing_mode="weighted"):
    linear_layer = nn.Linear
    self.cross_q = linear_layer(dim_head, dim_head)
    self.cross_k = linear_layer(context_dim, dim_head)
    self.cross_v = linear_layer(context_dim, dim_head)

    self.state_mixing_mode = state_mixing_mode

    match state_mixing_mode:
        case "weighted":
            # Learnable mixing weight between self and cross attention
            # Initialize near 0.0 since sigmoid(0) = 0.5, giving balanced initial mixing
            self.state_mixing = nn.Parameter(torch.tensor(0.0))
        case "concat_project":
            # Concatenate self and cross attention and project back to dim_head
            self.concat_project = nn.Sequential(
                linear_layer(2 * dim_head, dim_head),
                nn.GELU(),
            )
        case _:
            raise ValueError(
                f"Invalid state_mixing_mode: {state_mixing_mode!r}. "
                f"Expected 'weighted' or 'concat_project'."
            )


class GALE(PhysicsAttentionIrregularMesh):
    """Geometry-Aware Latent Embeddings attention: Physics-Attention slice self-attention blended
    (learnable sigmoid gate) with cross-attention from the slice tokens to the shared context."""

    def __init__(self, dim, heads=8, dim_head=64, dropout=0.0, slice_num=64, use_te=False, plus=False,
                 context_dim=0, concrete_dropout=False, state_mixing_mode="weighted"):
        super().__init__(dim, heads, dim_head, dropout, slice_num, use_te, plus)
        _gale_cross_init(self, dim_head, context_dim, use_te, state_mixing_mode)

    def compute_slice_attention_cross(self, slice_tokens, context):
        return _gale_compute_slice_attention_cross(self, slice_tokens, context)

    def forward(self, x, context=None):
        return _gale_forward_impl(self, x, context)


class GALEBlock(nn.Module):
    def __init__(self, num_heads, hidden_dim, dropout, act="gelu", mlp_ratio=4, last_layer=False, out_dim=1,
                 slice_num=32, use_te=False, plus=False, context_dim=0, spatial_shape=None,
                 attention_type="GALE", concrete_dropout=False, state_mixing_mode="weighted"):
        super().__init__()

        self.last_layer = last_layer

        # Layer normalization before attention
        self.ln_1 = nn.LayerNorm(hidden_dim)

        dim_head = hidden_dim // num_heads
        self.Attn = GALE(
            hidden_dim,
            heads=num_heads,
            dim_head=dim_head,
            dropout=dropout,
            slice_num=slice_num,
            use_te=use_te,
            plus=plus,
            context_dim=context_dim,
            concrete_dropout=concrete_dropout,
            state_mixing_mode=state_mixing_mode,
        )

        # Feed-forward network with layer normalization
        self.ln_mlp1 = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            Mlp(
                in_features=hidden_dim,
                hidden_features=hidden_dim * mlp_ratio,
                out_features=hidden_dim,
                act_layer=act,
                use_te=False,
            ),
        )

        self.attn_dropout = None
        self.ffn_dropout = None

    def forward(self, fx, global_context):
        # Apply pre-normalization to all inputs
        normed_inputs = [self.ln_1(_fx) for _fx in fx]

        # Apply GALE attention with cross-attention to global context
        attn = self.Attn(tuple(normed_inputs), global_context)

        # Residual connection after attention
        fx_out = [attn[i] + fx[i] for i in range(len(fx))]

        # Feed-forward network with residual connection
        fx_out = [self.ln_mlp1(_fx) + _fx for _fx in fx_out]

        return fx_out


# --------------------------------------------------------------------------------------------- #
# physicsnemo/models/geotransolver/context_projector.py l.108-379, l.491-1069 (context)
# --------------------------------------------------------------------------------------------- #
class _SliceToContextMixin:
    def _init_slice_components(self, dim_head, slice_num, heads, use_te, plus):
        linear_layer = nn.Linear
        self.in_project_slice = linear_layer(dim_head, slice_num)
        self.temperature = nn.Parameter(torch.ones([1, 1, heads, 1]) * 0.5)

    def _compute_slices(self, slice_projections, fx):
        proj_temp = getattr(self, "proj_temperature", None) if self.plus else None
        return _compute_slices_from_projections(
            slice_projections,
            fx,
            self.temperature,
            self.plus,
            proj_temperature=proj_temp,
        )


class ContextProjector(_SliceToContextMixin, nn.Module):
    """Projects context features onto physical state slices (half of a Physics-Attention layer)."""

    def __init__(self, dim, heads=8, dim_head=64, dropout=0.0, slice_num=64, use_te=False, plus=False,
                 concrete_dropout=False):
        super().__init__()
        inner_dim = dim_head * heads
        self.dim_head = dim_head
        self.heads = heads
        self.plus = plus
        self.scale = dim_head**-0.5
        self.use_te = use_te

        # Choose linear layer implementation based on backend
        linear_layer = nn.Linear

        # Input projection layers for query and key
        self.in_project_x = linear_layer(dim, inner_dim)
        if not plus:
            self.in_project_fx = linear_layer(dim, inner_dim)

        # Attention components
        self.softmax = nn.Softmax(dim=-1)

        self._init_slice_components(dim_head, slice_num, heads, use_te, plus)

        self.output_dropout = None

    def project_input_onto_slices(self, x):
        fx = None if self.plus else self.in_project_fx
        return _project_input(
            x,
            self.in_project_x,
            self.heads,
            self.dim_head,
            "B N (H D) -> B N H D",
            project_fx=fx,
        )

    def forward(self, x):
        # Project inputs onto learned latent spaces
        projected_x, feature_projection = self.project_input_onto_slices(x)

        # Project latent representations onto physical state slices: (B, N, H, D) -> (B, N, H, S)
        slice_projections = self.in_project_slice(projected_x)

        # Compute weighted aggregation of features into slice tokens
        _, slice_tokens = self._compute_slices(slice_projections, feature_projection)

        return slice_tokens


class GeometricFeatureProcessor(nn.Module):
    """Processes geometric features at a single spatial scale using BQWarp."""

    def __init__(self, radius, neighbors_in_radius, feature_dim, hidden_dim):
        super().__init__()

        # Ball query for neighbor search within radius
        self.bq_warp = BQWarp(radius=radius, neighbors_in_radius=neighbors_in_radius)

        # MLP to process flattened neighbor features
        self.mlp = Mlp(
            in_features=feature_dim * neighbors_in_radius,
            hidden_features=[hidden_dim, hidden_dim // 2],
            out_features=hidden_dim,
            act_layer=nn.GELU,
            drop=0.0,
        )

    def forward(self, query_points, key_features, dists=None):
        # Query neighbors within radius: (B, N, K, C)
        _, neighbors = self.bq_warp(query_points, key_features, dists=dists)

        # Flatten neighbor features for MLP: (B, N, K, C) -> (B, N, K*C)
        neighbors_flat = rearrange(neighbors, "b n k c -> b n (k c)")

        # Process through MLP with tanh activation for bounded output
        return torch.nn.functional.tanh(self.mlp(neighbors_flat))


class MultiScaleFeatureExtractor(nn.Module):
    def __init__(self, geometry_dim, radii, neighbors_in_radius, hidden_dim, n_head, dim_head, dropout=0.0,
                 slice_num=64, use_te=False, plus=False, concrete_dropout=False):
        super().__init__()
        self.num_scales = len(radii)

        # One processor per scale for geometric feature extraction
        self.processors = nn.ModuleList(
            [
                GeometricFeatureProcessor(
                    radii[i], neighbors_in_radius[i], geometry_dim, hidden_dim
                )
                for i in range(self.num_scales)
            ]
        )

        # One tokenizer per scale for projecting to context space
        self.tokenizers = nn.ModuleList(
            [
                ContextProjector(
                    hidden_dim,
                    n_head,
                    dim_head,
                    dropout,
                    slice_num,
                    use_te,
                    plus,
                    concrete_dropout=concrete_dropout,
                )
                for _ in range(self.num_scales)
            ]
        )

    def extract_context_features(self, spatial_coords, geometry, dists=None):
        # dists: (B, N, M) distances of spatial_coords (points) to geometry (queries), TaskKit speedup
        return [
            tokenizer(processor(spatial_coords, geometry, dists=dists))
            for processor, tokenizer in zip(self.processors, self.tokenizers)
        ]

    def extract_local_features(self, spatial_coords, geometry, dists=None):
        # dists: (B, M, N) distances of geometry (points) to spatial_coords (queries), TaskKit speedup
        return torch.cat(
            [processor(geometry, spatial_coords, dists=dists) for processor in self.processors],
            dim=-1,
        )


class GlobalContextBuilder(nn.Module):
    def __init__(self, functional_dims, geometry_dim=None, global_dim=None, radii=None, neighbors_in_radius=None,
                 n_hidden_local=32, n_hidden=256, n_head=8, dropout=0.0, slice_num=32, use_te=False, plus=False,
                 include_local_features=False, structured_shape=None, concrete_dropout=False):
        super().__init__()

        # Set defaults for mutable arguments
        if radii is None:
            radii = [0.05, 0.25]
        if neighbors_in_radius is None:
            neighbors_in_radius = [8, 32]

        dim_head = n_hidden // n_head
        context_dim = 0
        self.structured_shape = structured_shape

        # Ball-query local features are not used on structured grids
        use_local_bq = (
            geometry_dim is not None
            and include_local_features
            and structured_shape is None
        )

        # Multi-scale extractors for local features (one per functional dim)
        if use_local_bq:
            self.local_extractors = nn.ModuleList(
                [
                    MultiScaleFeatureExtractor(
                        geometry_dim,
                        radii,
                        neighbors_in_radius,
                        n_hidden_local,
                        n_head,
                        dim_head,
                        dropout,
                        slice_num,
                        use_te,
                        plus,
                        concrete_dropout=concrete_dropout,
                    )
                    for _ in functional_dims
                ]
            )
            context_dim += dim_head * len(radii) * len(functional_dims)
        else:
            self.local_extractors = None

        # Geometry tokenizer for global geometry context
        if geometry_dim is not None:
            self.geometry_tokenizer = ContextProjector(
                geometry_dim,
                n_head,
                dim_head,
                dropout,
                slice_num,
                use_te,
                plus=plus,
                concrete_dropout=concrete_dropout,
            )
            context_dim += dim_head
        else:
            self.geometry_tokenizer = None

        # Global embedding tokenizer
        if global_dim is not None:
            self.global_tokenizer = ContextProjector(
                global_dim,
                n_head,
                dim_head,
                dropout,
                slice_num,
                use_te,
                plus,
                concrete_dropout=concrete_dropout,
            )
            context_dim += dim_head
        else:
            self.global_tokenizer = None

        self._context_dim = context_dim

    def get_context_dim(self):
        return self._context_dim

    def build_context(self, local_embeddings, local_positions, geometry=None, global_embedding=None):
        context_parts = []
        local_features = None

        if local_positions is None and self.local_extractors is not None:
            raise ValueError(
                "Local positions are required if local features are enabled."
            )

        # Extract multi-scale features if enabled
        if self.local_extractors is not None and geometry is not None:
            local_features = []
            for i, embedding in enumerate(local_embeddings):
                spatial_coords = local_positions[i]  # Extract coordinates

                # TaskKit speedup (implementation only): the 2 x len(radii) ball queries of this
                # stream share one distance matrix (points = inputs, queries = geometry); the other
                # direction is its transpose (bitwise the cdist of the swapped pair)
                with torch.no_grad():
                    dists_ig = _pairwise_distances(spatial_coords, geometry)
                    dists_gi = dists_ig.transpose(1, 2).contiguous()

                # Get tokenized context features from multi-scale extractor
                context_feats = self.local_extractors[i].extract_context_features(
                    spatial_coords, geometry, dists=dists_ig
                )
                context_parts.extend(context_feats)

                # Get concatenated local features for skip connection
                local_feats = self.local_extractors[i].extract_local_features(
                    spatial_coords, geometry, dists=dists_gi
                )
                local_features.append(local_feats)

        # Tokenize geometry features
        if self.geometry_tokenizer is not None and geometry is not None:
            geometry_context = self.geometry_tokenizer(geometry)
            context_parts.append(geometry_context)

        # Tokenize global embedding
        if self.global_tokenizer is not None and global_embedding is not None:
            context_parts.append(self.global_tokenizer(global_embedding))

        # Concatenate all context features along the last dimension
        context = torch.cat(context_parts, dim=-1) if context_parts else None

        return context, local_features


# --------------------------------------------------------------------------------------------- #
# physicsnemo/models/geotransolver/geotransolver.py l.198-932 (GeoTransolver)
# --------------------------------------------------------------------------------------------- #
def _normalize_dim(x):
    if isinstance(x, int):
        return (x,)
    if isinstance(x, Sequence) and not isinstance(x, (str, bytes)):
        return tuple(int(v) for v in x)
    raise TypeError(f"Invalid dim specifier {x!r}")


def _normalize_tensor(x):
    if isinstance(x, torch.Tensor):
        return (x,)
    if isinstance(x, Sequence):
        return tuple(x)
    raise TypeError("Invalid tensor structure")


class GeoTransolver(nn.Module):
    def __init__(self, functional_dim, out_dim, geometry_dim=None, global_dim=None, n_layers=4, n_hidden=256,
                 dropout=0.0, n_head=8, act="gelu", mlp_ratio=4, slice_num=32, use_te=False, time_input=False,
                 plus=False, include_local_features=False, radii=None, neighbors_in_radius=None,
                 n_hidden_local=32, structured_shape=None, attention_type="GALE", concrete_dropout=False,
                 state_mixing_mode="weighted"):
        super().__init__()
        self.__name__ = "GeoTransolver"

        # Set defaults for mutable arguments
        if radii is None:
            radii = [0.05, 0.25]
        if neighbors_in_radius is None:
            neighbors_in_radius = [8, 32]

        self.include_local_features = include_local_features
        self.use_te = use_te
        self.structured_shape = structured_shape

        # Validate head dimension compatibility
        if n_hidden % n_head != 0:
            raise ValueError(
                f"GeoTransolver requires n_hidden % n_head == 0, "
                f"got n_hidden={n_hidden}, n_head={n_head}"
            )

        # Normalize dimension specifications to tuples
        functional_dims = _normalize_dim(functional_dim)
        out_dims = _normalize_dim(out_dim)

        # Store radii for hidden dimension calculation
        self.radii = radii if self.include_local_features else []

        # Initialize the context builder - handles all context construction
        self.context_builder = GlobalContextBuilder(
            functional_dims=functional_dims,
            geometry_dim=geometry_dim,
            global_dim=global_dim,
            radii=radii,
            neighbors_in_radius=neighbors_in_radius,
            n_hidden_local=n_hidden_local,
            n_hidden=n_hidden,
            n_head=n_head,
            dropout=dropout,
            slice_num=slice_num,
            use_te=use_te,
            plus=plus,
            include_local_features=self.include_local_features,
            structured_shape=structured_shape,
            concrete_dropout=concrete_dropout,
        )
        context_dim = self.context_builder.get_context_dim()

        # Input projection MLPs - one per input type
        self.preprocess = nn.ModuleList(
            [
                _TransolverMlp(
                    in_features=f,
                    hidden_features=n_hidden * 2,
                    out_features=n_hidden,
                    act_layer=act,
                    use_te=use_te,
                )
                for f in functional_dims
            ]
        )

        self.n_hidden = n_hidden

        # Compute effective hidden dimension including local features
        effective_hidden = (
            n_hidden + n_hidden_local * len(self.radii)
            if self.include_local_features
            else n_hidden
        )

        self.blocks = nn.ModuleList(
            [
                GALEBlock(
                    num_heads=n_head,
                    hidden_dim=effective_hidden,
                    dropout=dropout,
                    act=act,
                    mlp_ratio=mlp_ratio,
                    slice_num=slice_num,
                    last_layer=(layer_idx == n_layers - 1),
                    use_te=use_te,
                    plus=plus,
                    context_dim=context_dim,
                    spatial_shape=structured_shape,
                    attention_type=attention_type,
                    concrete_dropout=concrete_dropout,
                    state_mixing_mode=state_mixing_mode,
                )
                for layer_idx in range(n_layers)
            ]
        )

        # Output projection layers - one per output type
        self.ln_mlp_out = nn.ModuleList(
            [
                nn.Sequential(
                    nn.LayerNorm(effective_hidden),
                    nn.Linear(effective_hidden, o),
                )
                for o in out_dims
            ]
        )

        self.time_input = time_input

    def forward(self, local_embedding, local_positions=None, global_embedding=None, geometry=None, time=None):
        # Track whether input was a single tensor for output format
        single_input = isinstance(local_embedding, torch.Tensor)

        # Normalize inputs to tuple format
        local_embedding = _normalize_tensor(local_embedding)
        if local_positions is not None:
            local_positions = _normalize_tensor(local_positions)

        # Build context embeddings and extract local features
        embedding_states, local_embedding_bq = self.context_builder.build_context(
            local_embedding, local_positions, geometry, global_embedding
        )

        # Project inputs to hidden dimension: (B, N, C) -> (B, N, n_hidden)
        x = [self.preprocess[i](le) for i, le in enumerate(local_embedding)]

        # Concatenate local features if enabled
        if self.include_local_features and local_embedding_bq is not None:
            x = [
                torch.cat([x[i], local_embedding_bq[i]], dim=-1) for i in range(len(x))
            ]

        # Pass through GALE transformer blocks with context cross-attention
        for block_idx, block in enumerate(self.blocks):
            x = block(tuple(x), embedding_states)

        # Project to output dimensions: (B, N, n_hidden) -> (B, N, out_dim)
        x = [self.ln_mlp_out[i](x[i]) for i in range(len(x))]

        # Return same format as input (single tensor or tuple)
        if single_input:
            x = x[0]
        else:
            x = tuple(x)
        return x


# --------------------------------------------------------------------------------------------- #
# PyTorch v2.9.0 torch/optim/_muon.py l.25-71, 74-86, 89-204, 287-362 (torch.optim.Muon)
# --------------------------------------------------------------------------------------------- #
EPS = 1e-7
DEFAULT_A = 3.4445
DEFAULT_B = -4.7750
DEFAULT_C = 2.0315
DEFAULT_NS_STEPS = 5


def _zeropower_via_newtonschulz(grad, ns_coefficients, ns_steps, eps):
    if ns_steps >= 100:
        raise ValueError(
            "Number of steps must be less than 100 for computational efficiency"
        )
    if len(grad.shape) != 2:
        raise ValueError("Input tensor gradient must be a 2D matrix")
    if len(ns_coefficients) != 3:
        raise ValueError("Coefficients must be a tuple of exactly 3 values")
    a, b, c = ns_coefficients
    ortho_grad = grad.bfloat16()
    if grad.size(0) > grad.size(1):
        ortho_grad = ortho_grad.T
    # Ensure spectral norm is at most 1
    ortho_grad.div_(ortho_grad.norm().clamp(min=eps))
    # Perform the NS iterations
    for _ in range(ns_steps):
        gram_matrix = ortho_grad @ ortho_grad.T
        gram_update = torch.addmm(
            gram_matrix, gram_matrix, gram_matrix, beta=b, alpha=c
        )
        ortho_grad = torch.addmm(ortho_grad, gram_update, ortho_grad, beta=a)

    if grad.size(0) > grad.size(1):
        ortho_grad = ortho_grad.T
    return ortho_grad


def _adjust_lr(lr, adjust_lr_fn, param_shape):
    """Default learning rate adjustment used by Muon."""
    A, B = param_shape[:2]

    if adjust_lr_fn is None or adjust_lr_fn == "original":
        adjusted_ratio = math.sqrt(max(1, A / B))
    elif adjust_lr_fn == "match_rms_adamw":
        adjusted_ratio = 0.2 * math.sqrt(max(A, B))
    else:
        adjusted_ratio = 1.0
    return lr * adjusted_ratio


class Muon(Optimizer):
    def __init__(self, params, lr=1e-3, weight_decay=0.1, momentum=0.95, nesterov=True,
                 ns_coefficients=(DEFAULT_A, DEFAULT_B, DEFAULT_C), eps=EPS, ns_steps=DEFAULT_NS_STEPS,
                 adjust_lr_fn=None):
        if isinstance(lr, Tensor) and lr.numel() != 1:
            raise ValueError("Tensor lr must be 1-element")
        if not 0.0 <= lr:
            raise ValueError(f"Learning rate should be >= 0 but is: {lr}")
        if not 0.0 <= momentum:
            raise ValueError(f"momentum should be >= 0 but is: {momentum}")
        if not 0.0 <= weight_decay:
            raise ValueError(f"weight decay should be >= 0 but is: {weight_decay}")
        if adjust_lr_fn is not None and adjust_lr_fn not in [
            "original",
            "match_rms_adamw",
        ]:
            raise ValueError(
                f"Adjust learning rate function {adjust_lr_fn} is not supported"
            )

        defaults = {
            "lr": lr,
            "weight_decay": weight_decay,
            "momentum": momentum,
            "nesterov": nesterov,
            "ns_coefficients": ns_coefficients,
            "eps": eps,
            "ns_steps": ns_steps,
            "adjust_lr_fn": adjust_lr_fn,
        }
        super().__init__(params, defaults)

        for group in self.param_groups:
            for p in group["params"]:
                if p.ndim != 2:
                    raise ValueError(
                        f"Muon only supports 2D parameters whereas we found a parameter with size: {p.size()}"
                    )

    def _init_group(self, group, params_with_grad, grads, muon_momentum_bufs):
        for p in group["params"]:
            if p.grad is None:
                continue

            if torch.is_complex(p):
                raise RuntimeError("Muon does not support complex parameters")
            if p.grad.is_sparse:
                raise RuntimeError("Muon does not support sparse gradients")

            params_with_grad.append(p)
            grads.append(p.grad)

            state = self.state[p]

            if "momentum_buffer" not in state:
                state["momentum_buffer"] = torch.zeros_like(
                    p.grad, memory_format=torch.preserve_format
                )
            muon_momentum_bufs.append(state["momentum_buffer"])

        return False  # has_complex

    @torch.no_grad()
    def step(self, closure=None):
        """Performs a single optimization step."""
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr = group["lr"]
            weight_decay = group["weight_decay"]
            momentum = group["momentum"]

            params_with_grad = []
            grads = []
            muon_momentum_bufs = []

            has_complex = self._init_group(
                group,
                params_with_grad,
                grads,
                muon_momentum_bufs,
            )

            muon(
                params_with_grad,
                grads,
                muon_momentum_bufs,
                lr=lr,
                weight_decay=weight_decay,
                momentum=momentum,
                nesterov=group["nesterov"],
                ns_coefficients=group["ns_coefficients"],
                eps=group["eps"],
                ns_steps=group["ns_steps"],
                adjust_lr_fn=group["adjust_lr_fn"],
                has_complex=has_complex,
            )
        return loss


def _single_tensor_muon(params, grads, muon_momentum_bufs, *, lr, weight_decay, momentum, nesterov,
                        ns_coefficients, ns_steps, eps, adjust_lr_fn, has_complex):
    lr = lr.item() if isinstance(lr, Tensor) else lr     # (torch 2.9: lr = _to_scalar(lr))
    if has_complex:
        raise ValueError("Complex parameters are not supported")

    for i, param in enumerate(params):
        grad = grads[i]
        if grad.ndim != 2:
            raise ValueError("Param gradient must be a 2D matrix")

        buf = muon_momentum_bufs[i]
        buf.lerp_(grad, 1 - momentum)
        update = grad.lerp(buf, momentum) if nesterov else buf

        update = _zeropower_via_newtonschulz(update, ns_coefficients, ns_steps, eps)

        adjusted_lr = _adjust_lr(lr, adjust_lr_fn, param.shape)

        param.mul_(1 - lr * weight_decay)
        param.add_(update, alpha=-adjusted_lr)


def muon(params, grads, muon_momentum_bufs, *, foreach=None, lr, weight_decay, momentum, nesterov,
         ns_coefficients, ns_steps, eps, adjust_lr_fn, has_complex):
    if foreach is not None and foreach:
        raise RuntimeError("Foreach is not supported for Muon yet")

    func = _single_tensor_muon

    func(
        params,
        grads,
        muon_momentum_bufs,
        lr=lr,
        weight_decay=weight_decay,
        momentum=momentum,
        nesterov=nesterov,
        ns_coefficients=ns_coefficients,
        ns_steps=ns_steps,
        eps=eps,
        adjust_lr_fn=adjust_lr_fn,
        has_complex=has_complex,
    )


# --------------------------------------------------------------------------------------------- #
# examples/cfd/external_aerodynamics/transformer_models/src/train.py l.96-157 (CombinedOptimizer)
# --------------------------------------------------------------------------------------------- #
class CombinedOptimizer(Optimizer):
    def __init__(self, optimizers, torch_compile_kwargs=None):
        if not optimizers:
            raise ValueError("`optimizers` must contain at least one optimizer.")

        self.optimizers = optimizers

        # Collect parameter groups from all optimizers. We pass an empty
        # *defaults* dict because hyper-parameters are managed by the inner
        # optimizers, not this wrapper.
        param_groups = [g for opt in optimizers for g in opt.param_groups]
        super().__init__(param_groups, defaults={})

        if torch_compile_kwargs is None:
            self.step_fns = [opt.step for opt in optimizers]
        else:
            self.step_fns = [
                torch.compile(opt.step, **torch_compile_kwargs) for opt in optimizers
            ]

    def zero_grad(self, *args, **kwargs):
        """Nullify gradients"""
        for opt in self.optimizers:
            opt.zero_grad(*args, **kwargs)

    def step(self, closure=None):
        """Execute a single optimization step across all wrapped optimizers."""
        for step_fn in self.step_fns:
            if closure is None:
                step_fn()
            else:
                step_fn(closure)

    def state_dict(self):
        """Return combined state dict from all wrapped optimizers."""
        return {"optimizers": [opt.state_dict() for opt in self.optimizers]}

    def load_state_dict(self, state_dict):
        """Restore state dicts to all wrapped optimizers."""
        for opt, sd in zip(self.optimizers, state_dict["optimizers"]):
            opt.load_state_dict(sd)

        self.param_groups = [g for opt in self.optimizers for g in opt.param_groups]


# --------------------------------------------------------------------------------------------- #
# Published configuration (conf/model/geotransolver.yaml + conf/geotransolver_volume.yaml), depth 6
# (deviation 1); functional_dim 5 = [x, y, sdf, n_x, n_y]; out_dim 4 = [u, v, p, nut].
# --------------------------------------------------------------------------------------------- #
GEOT_CONFIG = dict(
    functional_dim=5,
    global_dim=2,
    geometry_dim=3,
    out_dim=4,
    n_layers=6,
    n_hidden=256,
    dropout=0.0,
    n_head=8,
    act="gelu",
    mlp_ratio=2,
    slice_num=128,
    use_te=False,
    plus=False,
    include_local_features=True,
    radii=[0.01, 0.05, 0.25, 1.0, 2.5, 5.0],
    neighbors_in_radius=[4, 8, 16, 64, 128, 256],
    n_hidden_local=32,
)
# conf/data/core.yaml translational_invariance + scale_invariance: coordinates minus the centre of
# mass of the surface, divided by the extent of the CFD domain (DrivAerML [12.0, 4.5, 3.25]; here
# the AirfRANS crop [-2, 4] x [-1.5, 1.5], deviation 2)
REFERENCE_SCALE = (6.0, 3.0)
RESOLUTION = 32000        # query points per training step and per inference block (deviation 7)
LR = 1.0e-3               # conf/training/base.yaml
WEIGHT_DECAY = 1.0e-4
BETAS = (0.9, 0.999)
ADAM_EPS = 1.0e-8
STEP_EPOCHS = 100         # StepLR step_size (epochs)
GAMMA = 0.5
SURF_WEIGHT = 1.0         # the task's default AirfRANS criterion (deviation 5)



# ---- 3-D surface (aircraft) mapping, pilot: the recipe's surface variant on a surface-only mesh ----
# coordinates minus the centre of mass of the surface, divided by an isotropic reference scale of
# 13 (= 2.6 x the GeoPT-normalised body length 5, the ratio of the DrivAerML box length 12 to the
# car length ~4.6); local embedding = [positions, normals]; geometry = a uniform 8,192-node sample
# of the query nodes (the recipe samples the STL surface); global = the [Mach, AoA] token.
AIRCRAFT_SCALE = 13.0
AIRCRAFT_GEOMETRY = 8192
AIRCRAFT_RESOLUTION = 50000


class Model(nn.Module):
    """GeoTransolver on AirfRANS: queries = mesh nodes, geometry = every airfoil node, global =
    the freestream token (see the docstring of the edit file for the mapping)."""
    # no radius graph: GeoTransolver builds its own ball queries
    uses_radius_graph = False

    def __init__(self, args):
        super(Model, self).__init__()
        self.__name__ = 'Custom'
        self.args = args
        self.aircraft = getattr(args, 'geometry', 'airfoil') == 'aircraft'
        cfg = dict(GEOT_CONFIG)
        if self.aircraft:
            cfg['functional_dim'] = 6     # [x, y, z, n_x, n_y, n_z]
        self.model = GeoTransolver(**cfg)
        self._pending = None
        self._q = None
        self._stats = None

    # --------------------------------------------------------------------- inputs
    def set_normalization(self, stats):
        self._stats = {k: np.asarray(v, dtype=np.float32) for k, v in stats.items()}

    def _wall_mask(self, fx):
        # wall normals are zero off the wall (used only when forward() is called without surf)
        st = self._stats
        if st is None:
            raise RuntimeError("forward() needs surf= (or set_normalization) to find the airfoil")
        mean = torch.as_tensor(st["x_mean"][5:7], device=fx.device)
        std = torch.as_tensor(st["x_std"][5:7], device=fx.device)
        return (fx[:, 5:7] * (std + 1e-8) + mean).abs().sum(-1) > 1e-6

    def _scaled(self, pos, center):
        # transolver_datapipe.py l.291-295 / l.397-401: (positions - centre of mass) / reference_scale;
        # z = 0 for the 3-D ball query (deviation 2)
        scale = torch.as_tensor(REFERENCE_SCALE, dtype=pos.dtype, device=pos.device)
        p = (pos - center) / scale
        return torch.cat([p, torch.zeros_like(p[:, :1])], dim=-1)

    def _geotransolver3d(self, pos_q, fx_q, geo_pos):
        center = geo_pos.mean(0, keepdim=True)
        q3 = (pos_q - center) / AIRCRAFT_SCALE
        g3 = (geo_pos - center) / AIRCRAFT_SCALE
        embeddings = torch.cat([q3, fx_q[:, 5:8]], dim=-1)            # [positions, normals]
        out = self.model(global_embedding=fx_q[:1, 3:5].unsqueeze(0), local_embedding=embeddings.unsqueeze(0),
                         geometry=g3.unsqueeze(0), local_positions=q3.unsqueeze(0))
        return out[0]

    def _geo_sample(self, pos):
        g = torch.randperm(pos.shape[0], device=pos.device)[:AIRCRAFT_GEOMETRY]
        return pos[g]

    def _geotransolver(self, pos_q, fx_q, geo_pos):
        """train.py l.350-358 on one sample: (Nq, 4) normalised [u, v, p, nut] at the queries."""
        center = geo_pos.mean(0, keepdim=True)          # centre of mass of the surface
        q3 = self._scaled(pos_q, center)
        g3 = self._scaled(geo_pos, center)
        embeddings = torch.cat([q3[:, :2], fx_q[:, 4:7]], dim=-1)    # [positions, sdf, normals]
        global_embedding = fx_q[:1, 2:4]                              # one freestream token
        out = self.model(
            global_embedding=global_embedding.unsqueeze(0),
            local_embedding=embeddings.unsqueeze(0),
            geometry=g3.unsqueeze(0),
            local_positions=q3.unsqueeze(0),
        )
        return out[0]

    # --------------------------------------------------------------------- driver hooks
    def select_training_nodes(self, pos, surf, rng):
        if self.aircraft:
            self._pending = None
            n = len(pos)
            return np.sort(rng.choice(n, min(AIRCRAFT_RESOLUTION, n), replace=False))
        # the driver's own uniform sample (same rng call) = the query points; every airfoil node is
        # added as the geometry point cloud. union1d is sorted and unique, so the driver's np.unique
        # keeps this order and the query positions below index the nodes forward() receives.
        n = len(pos)
        sample = np.sort(rng.choice(n, min(RESOLUTION, n), replace=False))
        nodes = np.union1d(sample, np.flatnonzero(np.asarray(surf)))
        self._pending = (len(nodes), np.searchsorted(nodes, sample))
        return nodes

    def forward(self, x, fx, T=None, geo=None, surf=None):
        # x: (1, N, 2) physical coordinates; fx: (1, N, 7) normalised features; surf: (N,) wall mask
        pos, f = x[0], fx[0]
        if self.aircraft:
            self._q = None
            return self._geotransolver3d(pos, f, self._geo_sample(pos)).unsqueeze(0)
        surf = self._wall_mask(f) if surf is None else surf.reshape(-1).bool()
        q = None
        if self.training and self._pending is not None and self._pending[0] == pos.shape[0]:
            q = torch.as_tensor(self._pending[1], device=pos.device)
        self._pending = None
        self._q = q
        geo_pos = pos[surf]
        if q is None:
            out = self._geotransolver(pos, f, geo_pos)
        else:
            out = self._geotransolver(pos[q], f[q], geo_pos)
        return out.unsqueeze(0)

    def training_loss(self, out, y, surf, geometry):
        if geometry == "aircraft":   # the driver's default for this geometry (GeoPT relative L2)
            ym = torch.as_tensor(self._stats["y_mean"], device=out.device)
            ys = torch.as_tensor(self._stats["y_std"], device=out.device) + 1e-8
            o, t = out * ys + ym, y * ys + ym
            return (torch.linalg.vector_norm(o - t, dim=0) / torch.linalg.vector_norm(t, dim=0)).mean()
        # the task's AirfRANS criterion on the query nodes: per-field MSE over the volume nodes +
        # per-field MSE over the wall nodes
        if self._q is not None:
            y, surf = y[self._q], surf[self._q]
        s = surf.bool()
        loss_vol = F.mse_loss(out[~s], y[~s], reduction="none").mean(dim=0).mean()
        loss_surf = F.mse_loss(out[s], y[s], reduction="none").mean(dim=0).mean()
        return loss_vol + SURF_WEIGHT * loss_surf

    def configure_optimizers(self, cfg):
        # train.py l.815-838: Muon (match_rms_adamw) on every 2-D parameter, AdamW on the rest, both
        # wrapped in CombinedOptimizer; StepLR(step_size=100 epochs, gamma=0.5), stepped here once per
        # optimizer step (the driver's convention) with the step size expressed in steps
        muon_params = [p for p in self.parameters() if p.ndim == 2]
        other_params = [p for p in self.parameters() if p.ndim != 2]
        optimizer = torch.optim.AdamW(other_params, lr=LR, weight_decay=WEIGHT_DECAY, betas=BETAS, eps=ADAM_EPS)
        optimizer = CombinedOptimizer(
            optimizers=[
                Muon(
                    muon_params,
                    lr=LR,
                    weight_decay=WEIGHT_DECAY,
                    adjust_lr_fn="match_rms_adamw",
                ),
                optimizer,
            ],
        )
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=STEP_EPOCHS * cfg.steps_per_epoch,
                                                    gamma=GAMMA)
        return optimizer, scheduler

    @torch.no_grad()
    def predict_mesh(self, x, fx, surf, radius_graph):
        # inference_utils.py l.35-145 (batched_inference_loop): a random permutation of the whole mesh
        # split into blocks of the training resolution, each block with the full geometry; the
        # predictions are put back in mesh order
        self.eval()
        if self.aircraft:
            indices = torch.randperm(x.shape[0], device=x.device)
            out = torch.empty(x.shape[0], 4, device=x.device)
            for b in torch.split(indices, AIRCRAFT_RESOLUTION):
                out[b] = self._geotransolver3d(x[b], fx[b], self._geo_sample(x[b]))
            return out
        surf = surf.reshape(-1).bool()
        geo_pos = x[surf]
        N = x.shape[0]
        indices = torch.randperm(N, device=x.device)
        index_blocks = torch.split(indices, RESOLUTION)
        preds = [self._geotransolver(x[b], fx[b], geo_pos) for b in index_blocks]
        global_predictions = torch.cat(preds, dim=0)
        inverse_indices = torch.empty_like(indices)
        inverse_indices[indices] = torch.arange(indices.size(0), device=indices.device)
        return global_predictions[inverse_indices]
'''

# n_hidden / slice_num as published (the model reads its own configuration; these keep the driver's
# log truthful); fp32 (the recipe's precision), no gradient clipping (the recipe has none), one
# simulation per optimizer step (deviation 6).
_CONFIG_OVERRIDES = ("CONFIG_OVERRIDES = {'n_hidden': 256, 'slice_num': 128, 'max_grad_norm': None, "
                     "'precision': 'fp32', 'grad_accum': 1}\n")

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
