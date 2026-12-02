"""MARIO baseline (Catalani, Agarwal, Bertrand, Tost, Bauerheim, Morlier, "Towards scalable surrogate
models based on Neural Fields for large scale aerodynamic simulations", arXiv 2505.14704; an entry of
the ML4CFD NeurIPS 2024 competition on AirfRANS) -- rigorous codebase edit ops.

Source: giovannicatalani/MARIO@eec4cb1afa91a7ce6f3630deae93f841712edf4a.
Which AirfRANS version is ported, and why: the repository has two AirfRANS pipelines.
airfrans_task/ is the paper's method: an SDF auto-decoder (a modulated Fourier-feature neural field
fitted to each geometry's signed distance field, with a CAVIA-style 3-step inner loop giving an
8-dimensional geometry code) followed by the flow model (multi-scale Fourier features + hypernetwork
modulations conditioned on [code, freestream]). airfrans_task_challenge/ is the competition
submission, whose readme calls its geometry encoding "simplified" (20 hand-made camber / thickness
numbers measured on the airfoil wall) and states that SDF encoding is not implemented there. The
port follows airfrans_task/: (1) it is the method the paper defines and evaluates (its App. A
reports the camber / thickness encoding only as a comparison, performing similarly); (2) the authors'
README presents it as the current AirfRANS pipeline, and the same two-stage code runs every other
MARIO benchmark (PLAID 2D-profile, VKI-LS59, Rotor37); (3) the camber / thickness features are
defined for a 2-D airfoil only and have no form on a 3-D aircraft, while the SDF auto-decoder has
the authors' own 3-D surface-only pipeline (Rotor37_task/), used here for NASA-CRM. The competition
version differs beyond the encoding (128 frequencies, scales [0.5, 1, 1.5], additive-only shift
modulation, gradient-norm clipping, an L1 term); none of it is used.

What is ported (Custom.py is generated from these files; the verbatim blocks are copied by line range):
  * src/conditioning.py l.56-81 (shift_modulation) and src/models.py l.10-243 (LatentToModulation,
    GaussianEncoding, ModulatedFourierFeatures = the SDF auto-decoder, MultiScaleModulatedFourierFeatures
    = the flow model) VERBATIM; src/models.py l.1-8 (imports of the package layout) dropped.
  * src/utils_training.py l.1-168 VERBATIM: training_step (the flow loss), graph_inner_loop(_step) and
    graph_outer_step (the second-order meta-learning step of the auto-decoder and the code fitting).
  * airfrans_task/dataset.py: make_bl_layer l.152-184 VERBATIM; SDFDataset.compute_norm_params /
    process_data (l.41-95) and AirfransFlowDataset.compute_norm_params / process_dataset
    (l.272-410), subsample_dataset (l.446-490) re-expressed on the driver's arrays with the same
    numpy expressions (min-max to [-1, 1] for positions / SDF / normals / boundary-layer mask,
    mean-std for outputs and conditions, the outlier simulation dropped).
  * airfrans_task/train_sdf.py (stage 1: AdamW lr 5e-5 (default weight decay 0.01) + the learnt
    inner-loop rate alpha (init 0.01, lr 5e-5, no decay), clip_grad_value 1.0, ReduceLROnPlateau
    0.99 / 200 every 5th epoch, batch 4 geometries x 5,000 points, 3 inner steps; the codes of all
    geometries extracted on the full point set with the learnt alpha) and airfrans_task/train.py
    (stage 2: AdamW lr 1e-3, no decay, clip_grad_value 1.0, ReduceLROnPlateau 0.8 / 10 / min 1e-5
    every epoch, batch 4 simulations x 16,000 points re-drawn every epoch, MSE over the 4
    standardised fields, whole-mesh inference) with config_sdf.yaml / config_out.yaml: SDF network
    5 layers x 256, 32 Gaussian frequencies at scale 0.5 (+ input), latent 8, 1-layer hypernetwork;
    flow network 6 layers x 256, 64 frequencies at scales [0.5, 1] (+ input), inputs [x, y, sdf, n_x,
    n_y, boundary-layer mask (thickness 0.03, squared)], condition [code (8), mean inlet velocity (2)],
    4-layer x 256 hypernetwork, no scalar head.
  * Rotor37_task/ for the aircraft (below): preprocess_sdf.py l.44-159 (adapted), dataset.py
    RotorSDFDataset / RotorFlowDataset normalisation, config_sdf.yaml / config_out.yaml, train.py.
Parameters (all nn.Parameters, incl. the fixed random Fourier matrices): 1,053,926 on the airfoil
settings (SDF network 224,097, alpha 1, flow model 829,828), 1,017,670 on the aircraft (248,961 + 1 +
768,708); far below the task's parameter cap (the recipe's own sizes).

Two stages inside the epoch budget: one optimizer handle drives both official optimizers; epochs
[0, E1) train the SDF auto-decoder (train_sdf.py), at E1 the codes of all training geometries are
extracted and frozen, epochs [E1, E) train the flow model (train.py). The official recipe runs
1,000 + 1,000 epochs (Rotor37: 1,000 + 4,000); it is truncated to the task's budget in its own
proportion: AirfRANS 400 = 200 + 200, NASA-CRM 200 = 40 + 160. Both stages draw batches of 4
geometries, so an epoch is ceil(N / 4) optimizer steps in either stage (training_batches /
training_step / train_steps_per_epoch). A test geometry's code is fitted inside predict_mesh by
the same 3-step inner loop on its own inputs (positions + SDF on AirfRANS; SDF samples built from
its node positions and normals on NASA-CRM), never its fields.

How a sample is mapped on the 2-D airfoils (AirfRANS, AirfRANS-AoA, AirfRANS-Re): the driver's
simulation arrays are the airfrans.dataset.load columns the official code reads (positions,
inlet velocity, distance function = -implicit_distance, normals = minus the wall normals on wall
nodes and 0 elsewhere), so features are computed from them exactly as in dataset.py, in
physical units, with the official statistics; predictions are returned in the driver's
normalisation (official de-normalisation, then (v - mean) / (std + 1e-8)). At test time the
features are recovered from the normalised fx with the driver's statistics.

How a sample is mapped on the 3-D aircraft (NASA-CRM-Env, surface only): MARIO's own 3-D surface
pipeline, Rotor37_task/ (a 3-D blade surface of fixed topology whose geometry varies, with scalar
operating conditions): SDF samples per geometry as preprocess_sdf.py (geometry rescaled to
[-0.6, 0.6] in a 20%-padded global box; as many uniform volume samples in [-0.8, 0.8]^3 as nodes
plus 3x as many noisy near-surface samples balanced inside / outside, |sdf| <= 1), an auto-decoder
with 3-D input and latent 32 (lr 1e-4), and a flow model with inputs [node position, normal]
(min-max), condition [code (32), Mach, AoA] (Rotor37: [code, Omega, P]), 6 x 256, 64 frequencies at
scale 1, 3-layer hypernetwork, AdamW 1e-4, ReduceLROnPlateau 0.99 / 200 every 5th epoch, batch 4 x
5,000 nodes, MSE over the 4 standardised fields [Cp, cf_x, cf_y, cf_z]. The control-surface
deflections live in the node positions and reach the model through the geometry code and the
node inputs.

Deviations (each forced by the task, the data, or the absence of test targets):
  1. Epochs: 200 + 200 (AirfRANS) / 40 + 160 (NASA-CRM) instead of 1,000 + 1,000 / 1,000 + 4,000 (the
     task's fixed budget, split in the recipe's proportion; see above).
  2. Scheduler signal and weight selection: the official AirfRANS scripts step ReduceLROnPlateau on the
     TEST-set loss and keep the best-test checkpoint of both stages; here the plateau is stepped on
     the epoch's mean training loss (what the authors' competition code does) and the last weights
     are used (no test field is available to training).
  3. Data: the task's AirfRANS splits (full / aoa / reynolds) instead of 'scarce'; the official
     outlier airFoil2D_SST_50.077_-4.416_2.834_4.029_1.0_5.156 is dropped from training wherever it
     is a training simulation (identified by its freestream, the driver passes no names); it cannot
     be dropped from a test set (AirfRANS-AoA), where it is predicted like every other simulation.
  4. NASA-CRM SDF: the driver gives node positions and unit normals but no surface faces, so
     point_cloud_utils' signed distance to the triangulated mesh is replaced by the distance to the
     nearest surface node signed by that node's (rescaled) normal, and surface samples are nodes
     drawn uniformly instead of area-uniform points on faces (the nodal area is not an input at test
     time). The global box is computed on the training geometries only (official: train + test).
     SDF samples are stored in float32.
  5. NASA-CRM outputs: 4 fields instead of Rotor37's 3; no scalar head (Rotor37 predicts the
     benchmark's own global scalars; the aircraft scores fields, forces are integrated by the
     scorer); the MARIO MSE loss replaces the driver's default relative-L2 loss (each arm trains
     with its own method's objective).
  6. Inference in blocks of 262,144 points: MARIO is pointwise given the code, so the blocks are exact;
     for a geometry with more SDF points than one block (NASA-CRM test geometries, ~1.8M samples) the
     code's inner-loop gradient of the same mean loss is accumulated over blocks.
  7. One optimizer handle (the driver's), wrapping the two official AdamW instances; gradient-value
     clipping is applied inside its step(), the driver's norm clipping is off. fp32, batch 4 as the
     recipe (no gradient accumulation).
  8. Release configuration over the paper's prose: the paper describes the SDF encoder with 64 Fourier
     features at sigma 1 and the decoder with a 3-layer hypernetwork trained with Adam; the released
     config_sdf.yaml / config_out.yaml / train.py (ported) use 32 frequencies at scale 0.5, a 4-layer
     hypernetwork and AdamW (no decay). The release is the authors' runnable recipe.
Verification (CPU, float64, identical weights, the official modules imported from the release):
  * airfoil, given the same float32 arrays: stage-1 meta-learning loss, every gradient incl. alpha,
    and one AdamW + value-clip step bit-identical (0.0); all dataset normalisation statistics 0.0;
    extracted codes 1.2e-10; block-accumulated code fit vs the verbatim one 1e-17; stage-2 loss
    3.8e-10 and gradients <= 5.9e-7 (scale 1.4e-2), from the official float32 mean of the inlet
    velocity, which the port takes in float64 as the official code effectively does on
    airfrans.dataset.load's float64 arrays.
  * airfoil, official classes on float64 arrays: whole-mesh test predictions within 1.5e-4 relative
    on p and 1.5e-5 on u, v, nut (float32 input rounding, amplified by the nearly identical codes of
    an untrained auto-decoder: code-dimension std 7e-6 across geometries); blocked inference equal to
    one pass (0.0).
  * aircraft (Rotor37 pipeline, thinned meshes): SDF sampler identical (0.0) to the official
    get_sdf_quad run with the two point-cloud functions substituted (same RNG stream); stage-1 loss
    8.9e-9, gradients <= 2.8e-7, codes 2.9e-9 (float32 sample storage); flow normalisation 0.0;
    stage-2 loss 3.6e-12, gradients <= 4e-11; test predictions within 4.7e-6 (scale 3.9e-2).
"""

_FILE = "Neural-Solver-Library/models/Custom.py"

_CONTENT = r'''import copy
import math
import time
from typing import Literal

import numpy as np
import torch
import torch.nn as nn
from scipy.spatial import cKDTree

# ---- src/conditioning.py l.56-81 (verbatim) ----
def shift_modulation(position, features, layers, activation, with_batch=True):
    """Applies film conditioning (add only) on the network.
    Args:
        position   : [N, ..., d] tensor of coordinates
        features   : [N, ..., f] tensor of features
        layers     : nn.ModuleList of layers
        activation : activation function
    """
    feature_shape = features.shape[0]  # features.shape[:-1]
    feature_dim = features.shape[-1]
    num_hidden = len(layers)
    # Maybe add assertion here... but if it errors, your feature_dim size is wrong

    if with_batch:
        features = features.reshape(feature_shape, 1, num_hidden, feature_dim // num_hidden)
    else:
        features = features.reshape(feature_shape, num_hidden, feature_dim // num_hidden)

    h = position

    for i, l in enumerate(layers):
        res = l(h)
        # Maybe also add another assertion here
        h = res * features[..., i, :] + features[..., i, :] + res
        h = activation(h)
    return h


# ---- src/models.py l.10-243 (verbatim) ----
class LatentToModulation(nn.Module):
    """Maps a latent vector to a set of modulations.
    Args:
        latent_dim (int):
        num_modulations (int):
        dim_hidden (int):
        num_layers (int):
    """

    def __init__(
        self, latent_dim, num_modulations, dim_hidden, num_layers, activation=nn.SiLU
    ):
        super().__init__()
        self.latent_dim = latent_dim
        self.num_modulations = num_modulations
        self.dim_hidden = dim_hidden
        self.num_layers = num_layers
        self.activation = activation

        if num_layers == 1:
            self.net = nn.Linear(latent_dim, num_modulations)
        else:
            layers = [nn.Linear(latent_dim, dim_hidden), self.activation()]
            if num_layers > 2:
                for i in range(num_layers - 2):
                    layers += [nn.Linear(dim_hidden, dim_hidden),
                               self.activation()]
            layers += [nn.Linear(dim_hidden, num_modulations)]
            self.net = nn.Sequential(*layers)

    def forward(self, latent):
        return self.net(latent)
    

class GaussianEncoding(nn.Module):
    def __init__(self, embedding_size, scale, dims=2, gaussian=True):
        super().__init__()
        self.embedding_size = embedding_size
        self.scale = scale

        if gaussian:
            bvals = torch.randn(embedding_size // 2, dims) * scale
        else:
            bvals = 2.0 ** torch.linspace(0, scale, embedding_size // 2) - 1

            if dims == 1:
                bvals = bvals[:, None]

            elif dims == 2:
                bvals = torch.stack([bvals, torch.zeros_like(bvals)], dim=-1)
                bvals = torch.cat([bvals, torch.roll(bvals, 1, -1)], dim=0)

            else:
                tmp = (dims - 1) * (torch.zeros_like(bvals),)
                bvals = torch.stack([bvals, *tmp], dim=-1)

                tmp = [torch.roll(bvals, i, -1) for i in range(1, dims)]
                bvals = torch.cat([bvals, *tmp], dim=0)

        avals = torch.ones((bvals.shape[0]))
        self.avals = nn.Parameter(avals, requires_grad=False)
        self.bvals = nn.Parameter(bvals, requires_grad=False)

    def forward(self, tensor) -> torch.Tensor:
        """
        Apply positional encoding to the input.
        """

        return torch.cat(
            [
                self.avals * torch.sin((2.0 * np.pi * tensor) @ self.bvals.T),
                self.avals * torch.cos((2.0 * np.pi * tensor) @ self.bvals.T),
            ],
            dim=-1,
        )

class ModulatedFourierFeatures(nn.Module):
    """WARNING: the code does not support non-graph inputs.
        It needs to be adapted for (batch, num_points, coordinates) format
        The FiLM Modulated Network with Fourier Embedding used for the experiments on Airfrans.
        The code relies on conditoning functions: film, film_linear and film_translate.
    Args:
        nn (_type_): _description_
    """

    def __init__(
        self,
        input_dim=2,
        output_dim=1,
        num_frequencies=8,
        latent_dim=128,
        width=256,
        depth=3,
        depth_hnn = 1,
        modulate_scale=False,
        modulate_shift=True,
        frequency_embedding="nerf",
        include_input=True,
        scale=5,
        max_frequencies=32,
        base_frequency=1.25,
    ):
        super().__init__()
        self.frequency_embedding = frequency_embedding
        self.include_input = include_input
        
        self.scale = scale
        self.embedding = GaussianEncoding(
            embedding_size=num_frequencies * 2, scale=scale, dims=input_dim
        )
        embed_dim = (
            num_frequencies * 2 + input_dim
            if include_input
            else num_frequencies * 2
        )
        self.in_channels = [embed_dim] + [width] * (depth - 1)

        self.out_channels = [width] * (depth - 1) + [output_dim]
        self.latent_dim = latent_dim
        self.layers = nn.ModuleList(
            [nn.Linear(self.in_channels[k], self.out_channels[k]) for k in range(depth)]
        )
        self.depth = depth
        self.hidden_dim = width
        self.depth_hnn = depth_hnn
        self.num_modulations = self.hidden_dim * (self.depth - 1)
        if modulate_scale and modulate_shift:
            # If we modulate both scale and shift, we have twice the number of
            # modulations at every layer and feature
            self.num_modulations *= 2
        self.latent_to_modulation = LatentToModulation(
            self.latent_dim, self.num_modulations, dim_hidden=128, num_layers=self.depth_hnn
        )
        
        self.conditioning = shift_modulation

    def modulated_forward(self, x, z):
        x_shape = x.shape[:-1]
        x = x.view(x.shape[0], -1, x.shape[-1])
        #print('x', x.shape, z.shape)
        features = self.latent_to_modulation(z)
        position = self.embedding(x)
        if self.frequency_embedding == "gaussian" and self.include_input:
            position = torch.cat([position, x], axis=-1)
        pre_out = self.conditioning(position, features, self.layers[:-1], torch.relu)
        out = self.layers[-1](pre_out)
        return out.view(*x_shape, out.shape[-1])


    
class MultiScaleModulatedFourierFeatures(nn.Module):
    def __init__(
        self,
        input_dim=5,
        output_dim=1,
        num_frequencies=8,
        latent_dim= 4,
        width=256,
        depth=3,
        depth_hnn = 3,
        include_input=True,
        scales=[1,5],
        conditioning_type='shift_modulation',
        num_heads=4,
        scalar_hidden_dim=128,
        scalar_out_dim=6,
    ):
        
        super().__init__()
       
        self.include_input = include_input
        self.scales = scales
        self.conditioning_type = conditioning_type

        self.embeddings = nn.ModuleList([GaussianEncoding(embedding_size=num_frequencies * 2, scale=scale, dims=input_dim) for scale in scales])
        embed_dim = num_frequencies * 2 
        embed_dim += input_dim if include_input else 0
        self.in_channels = [embed_dim] + [width] * (depth - 1)

        self.out_channels = [width] * (depth - 1) + [width]
        self.latent_dim = latent_dim
        self.layers = nn.ModuleList(
            [nn.Linear(self.in_channels[k], self.out_channels[k]) for k in range(depth)]
        )
        self.final_linear = nn.Linear(len(self.scales) * width, output_dim)
        self.depth = depth
        self.hidden_dim = width
        self.depth_hnn = depth_hnn
        self.num_modulations = self.hidden_dim * (self.depth - 1)
        
        self.cond_to_modulation = LatentToModulation(self.latent_dim, self.num_modulations, dim_hidden=256, num_layers=self.depth_hnn)
        # Choose conditioning type
        if self.conditioning_type == 'shift_modulation':
            self.conditioning = shift_modulation
        else:
            raise ValueError("Invalid conditioning_type. Choose 'shift_modulation' or 'cross_attention'.")
        
        if scalar_out_dim is not None and scalar_out_dim > 0:
            self.scalar_head = nn.Sequential(
                nn.Linear(width * (depth - 1), scalar_hidden_dim),
                nn.ReLU(inplace=True),
                nn.Linear(scalar_hidden_dim, scalar_out_dim),
            )

    def modulated_forward(self, x, z):
        x_shape = x.shape[:-1]
        x = x.view(x.shape[0], -1, x.shape[-1])
       
        features = self.cond_to_modulation(z) 
        positions = [embedding(x) for embedding in self.embeddings]

        if self.include_input:
            positions = [torch.cat([pos, x], axis=-1) for pos in positions]
        
        if self.conditioning_type == 'shift_modulation':   
            pre_outs = [self.conditioning(pos, features, self.layers[:-1], torch.relu) for pos in positions]
        outs = [self.layers[-1](pre_out) for pre_out in pre_outs]

        # Concatenate the outputs from each scale
        concatenated_out = torch.cat(outs, axis=-1)

        # A final linear layer to combine multi-scale outputs
        final_out = self.final_linear(concatenated_out)

        return final_out.view(*x_shape, final_out.shape[-1])
    
    def predict_scalars(self, z):
        """
        cond: (batch_size, latent_dim) graph‐level condition vectors
        returns: (batch_size, scalar_out_dim)
        """
        # run hyper‐network on each cond vector
        mod_feats = self.cond_to_modulation(z)      # (batch_size, M)
        return self.scalar_head(mod_feats)


# ---- src/utils_training.py l.1-168 (verbatim) ----
import torch
from torch.nn.parallel import DistributedDataParallel as DDP

def training_step(
    func_rep,
    graph,
    latent_cond = True,
    predict_scalars=True,
    return_reconstructions=False,
):
    """

    Args:
        coordinates (torch.Tensor): Shape (batch_size, *, coordinate_dim). Note this
            _must_ have a batch dimension.
        features (torch.Tensor): Shape (batch_size, *, feature_dim). Note this _must_
            have a batch dimension.
    """

    func_rep.zero_grad()
    conditions = graph.cond
    coords = graph.input
    features = graph.output
    if predict_scalars:
        features_scalars = graph.output_scalars

    loss = 0
    scalar_loss = torch.tensor(0.0, device=features.device)
    with torch.set_grad_enabled(True):
        if latent_cond:
            features_recon = func_rep.modulated_forward(coords, conditions[graph.batch])
            if predict_scalars:
                scalar_pred = func_rep.predict_scalars(conditions)
                scalar_loss += ((scalar_pred - features_scalars) ** 2).mean()
        else:
            features_recon = func_rep(coords)
        
        # Compute MSE loss
        mse_components = ((features_recon - features) ** 2).mean(dim=0)  # tensor of length = n_outputs
        field_loss = mse_components.mean()             
        loss = field_loss + 0.5*scalar_loss

    outputs = {"loss": loss, "field_loss": field_loss, "scalar_loss": scalar_loss, "field_loss_components": mse_components.detach()}

    if return_reconstructions:
        outputs["reconstructions"] = features_recon
        
    return outputs


def graph_inner_loop(
    func_rep,
    modulations,
    coords,
    features,
    batch_index,
    inner_steps,
    inner_lr,
    is_train=False,
):
    """Performs inner loop, i.e. fits modulations such that the function
    representation can match the target features.


    """
    fitted_modulations = modulations
    for step in range(inner_steps):
        fitted_modulations = graph_inner_loop_step(
            func_rep,
            fitted_modulations,
            coords,
            features,
            batch_index,
            inner_lr,
            is_train,
        )

    return fitted_modulations


def graph_inner_loop_step(
    func_rep,
    modulations,
    coords,
    features,
    batch_index,
    inner_lr,
    is_train=False,
):
    """Performs a single inner loop step."""
    detach = False
    batch_size = modulations.shape[0]
    loss = 0
    with torch.enable_grad():
        # Note we multiply by batch size here to undo the averaging across batch
        # elements from the MSE function. Indeed, each set of modulations is fit
        # independently and the size of the gradient should not depend on how
        # many elements are in the batch

        features_recon = func_rep.modulated_forward(coords, modulations[batch_index])
        loss = ((features_recon - features) ** 2).mean() * batch_size
        
        # If we are training, we should create graph since we will need this to
        # compute second order gradients in the MAML outer loop
        grad = torch.autograd.grad(
            loss,
            modulations,
            create_graph=is_train and not detach,
        )[0]

    # Perform single gradient descent step
    return modulations - inner_lr * grad


def graph_outer_step(
    func_rep,
    graph,
    inner_steps,
    inner_lr,
    is_train=False,
    detach_modulations=False,
):
    """

    Args:
        coordinates (torch.Tensor): Shape (batch_size, *, coordinate_dim). Note this
            _must_ have a batch dimension.
        features (torch.Tensor): Shape (batch_size, *, feature_dim). Note this _must_
            have a batch dimension.
    """

    func_rep.zero_grad()
    batch_size = len(graph)
    if isinstance(func_rep, DDP):
        func_rep = func_rep.module

    modulations = torch.zeros_like(graph.modulations).requires_grad_()
    coords = graph.input
    features = graph.output

    # Run inner loop
    modulations = graph_inner_loop(
        func_rep,
        modulations,
        coords,
        features,
        graph.batch,
        inner_steps,
        inner_lr,
        is_train,
    )

    if detach_modulations:
        modulations = modulations.detach()  # 1er ordre

    loss = 0
    batch_size = modulations.shape[0]

    with torch.set_grad_enabled(is_train):
        features_recon = func_rep.modulated_forward(coords, modulations[graph.batch])
        loss = ((features_recon - features) ** 2).mean()

    outputs = {
        "loss": loss,
        "modulations": modulations,
    }

    return outputs


# ---- airfrans_task/dataset.py l.152-184 (verbatim) ----
def make_bl_layer(sample, thickness: float = 0.03, decay: Literal['linear', 'exponential', 'squared'] = 'squared'):
    """
    Compute a boundary-layer mask based on the normalized inverse of the SDF field.

    Args:
        sample: dict with key 'point_cloud_field/distance_function' (1D np.ndarray)
        thickness: relative thickness (0 < thickness <= 1)
        decay: 'linear', 'exponential', or 'squared'
    Returns:
        np.ndarray of shape (N,), boundary-layer mask in [0, 1]
    """
    if not (0 < thickness <= 1):
        raise ValueError('Thickness should be in (0, 1].')

    def threshold(var, value):
        mask = var > value
        var = var.copy()
        var[~mask] = 0
        if mask.any():
            var[mask] = (var[mask] - value) / (var[mask].max() - value)
        return var

    df = sample['point_cloud_field/distance_function'].max() - sample['point_cloud_field/distance_function']
    df = df / df.max()

    if decay == 'squared':
        return threshold(df, 1 - thickness) ** 2
    elif decay == 'linear':
        return threshold(df, 1 - thickness)
    elif decay == 'exponential':
        return (np.exp(threshold(df, 1 - thickness)) - 1) / (np.exp(1) - 1)
    else:
        raise ValueError(f"Unknown decay type: {decay}")



# ===========================================================================
# Rotor37_task/preprocess_sdf.py l.44-66 (get_global_bounding_box) and l.68-159 (get_sdf_quad):
# MARIO's own SDF sampling around a 3-D surface-only geometry, used on the aircraft. ADAPTED: the
# driver gives node positions + unit normals but no faces, so point_cloud_utils'
# signed_distance_to_mesh / sample_mesh_random are replaced by the oriented-point-cloud
# counterparts below (distance to the nearest surface node, signed by that node's normal; surface
# samples = surface nodes drawn uniformly). Everything else (box, counts, noise, the balancing of
# negative / positive samples, the <= 1 filter, the truncation) is the official code; the official
# loop over `variances` only ever runs its first entry (the total is reached inside it), kept.
# ===========================================================================
def _oriented_point_cloud_sdf(points, tree, nodes, normals):
    """Signed distance of `points` to an oriented point cloud: distance to the nearest node,
    negative where (p - node) . normal < 0 (inside, as signed_distance_to_mesh)."""
    d, i = tree.query(points, workers=-1)
    s = np.einsum('ij,ij->i', points - nodes[i], normals[i])
    return np.where(s < 0, -d, d)


def get_global_bounding_box_nodes(node_list):
    """get_global_bounding_box (l.44-66) over the TRAINING geometries only (the official code
    takes train + test ids; test geometries are not visible before predict_mesh)."""
    global_min = np.array([float('inf')] * 3)
    global_max = np.array([float('-inf')] * 3)
    for nodes in node_list:
        current_min = nodes.min(axis=0)
        current_max = nodes.max(axis=0)
        global_min = np.minimum(global_min, current_min)
        global_max = np.maximum(global_max, current_max)
    # Add padding (20% of range on each side)
    range_size = global_max - global_min
    padding = 0.2 * range_size
    global_min -= padding
    global_max += padding
    return global_min, global_max


def get_sdf_point_cloud(nodes, normals, global_min, global_max):
    """get_sdf_quad (l.68-159) on an oriented point cloud (see the block comment)."""
    vm = np.asarray(nodes).astype(np.float64)
    num_vol_pts = int(vm.shape[0])
    num_surf_pts = int(vm.shape[0] * 3)
    # Normalize to global bounding box
    normalized_vm = copy.deepcopy(vm)
    for i in range(3):
        normalized_vm[:, i] = (vm[:, i] - global_min[i]) / (global_max[i] - global_min[i])
        normalized_vm[:, i] = normalized_vm[:, i] * 1.2 - 0.6  # Scale to [-0.6, 0.6]
    # normals of the per-axis rescaled surface (inverse-transpose of the diagonal map)
    nrm = np.asarray(normals).astype(np.float64) * ((global_max - global_min) / 1.2)
    nrm = nrm / np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-12)
    tree = cKDTree(normalized_vm)
    compute_sdf = lambda p: _oriented_point_cloud_sdf(p, tree, normalized_vm, nrm)
    sample_surface = lambda n: normalized_vm[np.random.randint(0, normalized_vm.shape[0], size=n)]

    # Sample volume points uniformly
    batch = min(num_vol_pts, int(2**17))
    points = np.random.uniform(-0.8, 0.8, size=(batch, 3))
    sdf = compute_sdf(points)
    while sdf.shape[0] < num_vol_pts:
        p1 = np.random.uniform(-0.8, 0.8, size=(batch, 3))
        sdf1 = compute_sdf(p1)
        sdf = np.concatenate((sdf, sdf1), axis=0)
        points = np.concatenate((points, p1), axis=0)
    points = points[:num_vol_pts]
    sdf = sdf[:num_vol_pts]

    # Sample surface points with different variances
    batch = min(num_surf_pts, int(2**17))
    variances = [0.005, 0.0005]
    for var in variances:
        while sdf.shape[0] < (num_vol_pts + num_surf_pts):
            # Sample points on surface
            p2 = sample_surface(batch)
            # Add noise
            p2 += np.random.normal(scale=np.sqrt(var), size=(p2.shape[0], 3))
            # Compute SDF
            sdf2 = compute_sdf(p2)
            # Balance positive and negative samples
            p2_neg = p2[sdf2 < 0][:batch//2, :]
            p2_pos = p2[sdf2 > 0][:batch//2, :]
            sdf2_neg = sdf2[sdf2 < 0][:batch//2]
            sdf2_pos = sdf2[sdf2 > 0][:batch//2]
            sdf = np.concatenate((sdf, sdf2_neg, sdf2_pos), axis=0)
            points = np.concatenate((points, p2_neg, p2_pos), axis=0)

    # Filter points with reasonable SDF values
    valid_mask = sdf <= 1
    points = points[valid_mask]
    sdf = sdf[valid_mask]
    # Truncate to desired number of points
    total_points = num_vol_pts + num_surf_pts
    points = points[:total_points]
    sdf = sdf[:total_points]
    return points, sdf


# ===========================================================================
# Configurations (the official Hydra files; create_inr_instance in src/load_models.py l.8-45 fixes
# depth_hnn = 1 and a 128-wide hypernetwork for the SDF network, a 256-wide one for the flow model)
# ===========================================================================
# airfrans_task/config_sdf.yaml + config_out.yaml (the paper's AirfRANS pipeline)
AIRFOIL_CFG = {
    "sdf": dict(input_dim=2, latent_dim=8, depth=5, hidden_dim=256, num_frequencies=32, scale=0.5,
                frequency_embedding="gaussian", include_input=True, modulate_scale=False,
                modulate_shift=True, max_frequencies=8, base_frequency=1.25,
                batch_size=4, epochs=1000, inner_steps=3, lr_inr=5e-5, lr_code=0.01,
                meta_lr_code=5e-5, num_points=5000),
    "flow": dict(in_dim=6, out_dim=4, latent_dim=10, depth=6, hidden_dim=256, hypernet_depth=4,
                 num_frequencies=64, scale=[0.5, 1], include_input=True, out_scalar_dim=0,
                 batch_size=4, epochs=1000, lr_inr=1e-3, weight_decay=0, num_points=16000,
                 # train.py l.97-104: ReduceLROnPlateau(factor 0.8, patience 10, min_lr 1e-5),
                 # stepped every epoch
                 plateau_factor=0.8, plateau_patience=10, plateau_every=1),
}
# Rotor37_task/config_sdf.yaml + config_out.yaml (MARIO's 3-D surface-only pipeline)
AIRCRAFT_CFG = {
    "sdf": dict(AIRFOIL_CFG["sdf"], input_dim=3, latent_dim=32, lr_inr=1e-4),
    "flow": dict(in_dim=6, out_dim=4, latent_dim=34, depth=6, hidden_dim=256, hypernet_depth=3,
                 num_frequencies=64, scale=[1], include_input=True, out_scalar_dim=0,
                 batch_size=4, epochs=4000, lr_inr=1e-4, weight_decay=0, num_points=5000,
                 # Rotor37_task/train.py: ReduceLROnPlateau(factor 0.99, patience 200,
                 # min_lr 1e-5), stepped every 5th epoch
                 plateau_factor=0.99, plateau_patience=200, plateau_every=5),
}
# train_sdf.py l.67-73: ReduceLROnPlateau(factor 0.99, patience 200, min_lr 1e-5) stepped every 5th epoch
SDF_PLATEAU = dict(factor=0.99, patience=200, every=5)
MIN_LR = 1e-5
CLIP_VALUE = 1.0                      # nn.utils.clip_grad_value_(..., clip_value=1.0) in both scripts
BL_THICKNESS, BL_DECAY = 0.03, 'squared'   # AirfransFlowDataset l.254-256
# AirfransFlowDataset l.232: the one simulation the official pipeline drops (identified here by its
# freestream, u_inf 50.077 m/s at -4.416 deg, since the driver passes no names)
OUTLIER_U_ALPHA = (50.077, -4.416)
INFER_CHUNK = 262144                  # points per inference block (pointwise field: exact)


class _Graph:
    """The attributes of a torch_geometric batch that src/utils_training.py reads."""

    def __init__(self, **kw):
        self.__dict__.update(kw)

    def __len__(self):
        return int(self.num_graphs)


def _code_inner_loop_chunked(func_rep, modulations, coords, features, inner_steps, inner_lr, chunk):
    """graph_outer_step(is_train=False) for ONE geometry whose points do not fit one autograd
    pass: the gradient of the same mean-squared loss, accumulated over point blocks."""
    batch_size = modulations.shape[0]
    n_el = features.numel()
    for _ in range(inner_steps):
        grad = torch.zeros_like(modulations)
        with torch.enable_grad():
            for s in range(0, coords.shape[0], chunk):
                m = modulations.detach().requires_grad_()
                c = coords[s:s + chunk]
                rec = func_rep.modulated_forward(c, m[torch.zeros(c.shape[0], dtype=torch.long, device=c.device)])
                loss = ((rec - features[s:s + chunk]) ** 2).sum() / n_el * batch_size
                grad = grad + torch.autograd.grad(loss, m)[0]
        modulations = modulations.detach() - inner_lr * grad
    return modulations


class _StagedOptimizer:
    """The two official optimizers behind the driver's single optimizer handle: the SDF
    auto-decoder's AdamW (stage 1) and the flow model's AdamW (stage 2). step() clips gradient
    VALUES at 1.0 as both official scripts do, then steps the active stage."""

    def __init__(self, model):
        self.model = model

    @property
    def param_groups(self):
        return self.model._sdf_opt.param_groups + self.model._flow_opt.param_groups

    def zero_grad(self, set_to_none=True):
        self.model._sdf_opt.zero_grad(set_to_none=set_to_none)
        self.model._flow_opt.zero_grad(set_to_none=set_to_none)

    def step(self):
        m = self.model
        if m._stage == 1:
            nn.utils.clip_grad_value_(m.sdf_inr.parameters(), clip_value=CLIP_VALUE)
            m._sdf_opt.step()
        else:
            nn.utils.clip_grad_value_(m.flow_inr.parameters(), clip_value=CLIP_VALUE)
            m._flow_opt.step()


class Model(nn.Module):
    """MARIO: an SDF auto-decoder (stage 1) whose CAVIA-fitted latent code conditions a
    multi-scale Fourier-feature neural field with hypernetwork shift modulations (stage 2)."""
    uses_radius_graph = False

    def __init__(self, args):
        super(Model, self).__init__()
        self.__name__ = 'Custom'
        self.args = args
        self.aircraft = getattr(args, 'geometry', 'airfoil') == 'aircraft'
        self.cfg = AIRCRAFT_CFG if self.aircraft else AIRFOIL_CFG
        s, f = self.cfg["sdf"], self.cfg["flow"]
        # create_inr_instance(model_type 'fourier_features') -- the SDF auto-decoder
        self.sdf_inr = ModulatedFourierFeatures(
            input_dim=s["input_dim"], output_dim=1, num_frequencies=s["num_frequencies"],
            latent_dim=s["latent_dim"], width=s["hidden_dim"], depth=s["depth"], depth_hnn=1,
            modulate_scale=s["modulate_scale"], modulate_shift=s["modulate_shift"],
            frequency_embedding=s["frequency_embedding"], include_input=s["include_input"],
            scale=s["scale"], max_frequencies=s["max_frequencies"], base_frequency=s["base_frequency"])
        # train_sdf.py l.66: the learnt inner-loop learning rate (meta-SGD scalar)
        self.alpha_in = nn.Parameter(torch.Tensor([s["lr_code"]]))
        # create_inr_instance(model_type 'ms_fourier_features') -- the flow model
        self.flow_inr = MultiScaleModulatedFourierFeatures(
            input_dim=f["in_dim"], output_dim=f["out_dim"], num_frequencies=f["num_frequencies"],
            latent_dim=f["latent_dim"], width=f["hidden_dim"], depth=f["depth"],
            depth_hnn=f["hypernet_depth"], include_input=f["include_input"], scales=f["scale"],
            conditioning_type='shift_modulation', scalar_out_dim=f["out_scalar_dim"])
        self._stage = 1
        self._codes = None
        self._norm = None
        self._sims = None
        self._ep = None

    # ------------------------------------------------------------------ data
    def set_normalization(self, stats):
        self._norm = {k: np.asarray(v, dtype=np.float64) for k, v in stats.items()}

    def _is_outlier(self, x):
        u, a = OUTLIER_U_ALPHA
        a = np.radians(a)
        return abs(float(x[0, 2]) - u * np.cos(a)) < 1e-3 and abs(float(x[0, 3]) - u * np.sin(a)) < 1e-3

    def set_training_set(self, sims):
        self._sims = sims
        n = len(sims)
        self._sdf_ids = list(range(n))
        if not self.aircraft:
            # SDFDataset.compute_norm_params (dataset.py l.41-61): every training simulation
            all_targets = np.concatenate([sims[k][1][:, 4:5] for k in self._sdf_ids])
            all_positions = np.concatenate([sims[k][1][:, :2] for k in self._sdf_ids])
            self._sdf_norm = {'mean': all_targets.mean(axis=0), 'std': all_targets.std(axis=0),
                              'min': all_positions.min(axis=0), 'max': all_positions.max(axis=0)}
            del all_targets, all_positions
            # AirfransFlowDataset (dataset.py l.232-238): the outlier simulation is dropped
            self._flow_ids = [k for k in range(n) if not self._is_outlier(sims[k][1])]
            if len(self._flow_ids) != n:
                print(f"MARIO: dropped {n - len(self._flow_ids)} outlier simulation(s) (dataset.py l.232)", flush=True)
            self._bl = {k: make_bl_layer({'point_cloud_field/distance_function': sims[k][1][:, 4]},
                                         thickness=BL_THICKNESS, decay=BL_DECAY) for k in self._flow_ids}
            self._flow_norm = self._airfoil_flow_norm()
        else:
            # Rotor37 preprocess_sdf.py: SDF samples around every training geometry
            self._gbox = get_global_bounding_box_nodes([sims[k][0] for k in self._sdf_ids])
            self._sdf_samples = {}
            t0 = time.time()
            for k in self._sdf_ids:
                pts, sdf = get_sdf_point_cloud(sims[k][0], sims[k][1][:, 5:8], *self._gbox)
                self._sdf_samples[k] = (pts.astype(np.float32), sdf.astype(np.float32)[:, None])
            print(f"MARIO: SDF samples for {n} training geometries ({time.time() - t0:.0f}s)", flush=True)
            # RotorSDFDataset.compute_norm_params (Rotor37 dataset.py l.172-208): min / max of the sample
            # positions, mean / std of the SDF over all samples (accumulated per geometry in float64
            # instead of one ~160M-row vstack)
            pos_min = np.min([self._sdf_samples[k][0].min(axis=0) for k in self._sdf_ids], axis=0).astype(np.float64)
            pos_max = np.max([self._sdf_samples[k][0].max(axis=0) for k in self._sdf_ids], axis=0).astype(np.float64)
            cnt = sum(self._sdf_samples[k][1].shape[0] for k in self._sdf_ids)
            sdf_mean = sum(self._sdf_samples[k][1].sum(axis=0, dtype=np.float64) for k in self._sdf_ids) / cnt
            sdf_std = np.sqrt(sum(((self._sdf_samples[k][1].astype(np.float64) - sdf_mean) ** 2).sum(axis=0)
                                  for k in self._sdf_ids) / cnt)
            pos_range = pos_max - pos_min
            pos_range[pos_range == 0] = 1.0
            if sdf_std == 0:
                sdf_std = 1.0
            self._sdf_norm = {'min': pos_min, 'range': pos_range, 'mean': sdf_mean, 'std': sdf_std}
            self._flow_ids = list(range(n))
            self._flow_norm = self._aircraft_flow_norm()
        self.train_steps_per_epoch = max(math.ceil(len(self._sdf_ids) / self.cfg["sdf"]["batch_size"]),
                                         math.ceil(len(self._flow_ids) / self.cfg["flow"]["batch_size"]))

    def _airfoil_flow_norm(self):
        """AirfransFlowDataset.compute_norm_params (dataset.py l.272-352) without the conditional
        part, which needs the stage-1 codes (added in _fit_train_codes)."""
        pos_all, sdf_all, normal_all, bl_all = [], [], [], []
        output_fields_all = {i: [] for i in range(4)}
        for k in self._flow_ids:
            data = self._sims[k][1]
            pos_all.append(data[:, 0:2])
            sdf_all.append(data[:, 4])
            normal_all.append(data[:, 5:7])
            bl_all.append(self._bl[k])
            outputs = self._sims[k][2]
            for i in range(4):
                output_fields_all[i].append(outputs[:, i])
        pos_all = np.vstack(pos_all)
        pos_min = pos_all.min(axis=0)
        pos_max = pos_all.max(axis=0)
        pos_range = pos_max - pos_min
        pos_range[pos_range == 0] = 1.0
        sdf_all = np.hstack(sdf_all)
        sdf_min, sdf_max = sdf_all.min(), sdf_all.max()
        sdf_range = sdf_max - sdf_min
        sdf_range = 1.0 if sdf_range == 0 else sdf_range
        normal_all = np.vstack(normal_all)
        normal_min = normal_all.min(axis=0)
        normal_max = normal_all.max(axis=0)
        normal_range = normal_max - normal_min
        normal_range[normal_range == 0] = 1.0
        bl_all = np.hstack(bl_all)
        bl_min, bl_max = bl_all.min(), bl_all.max()
        bl_range = bl_max - bl_min
        bl_range = 1.0 if bl_range == 0 else bl_range
        out_mean, out_std = [], []
        for i in range(4):
            field_data = np.hstack(output_fields_all[i])
            out_mean.append(float(field_data.mean()))
            out_std.append(float(field_data.std()) or 1.0)
        return {'pos': {'min': pos_min, 'max': pos_max, 'range': pos_range},
                'sdf': {'min': sdf_min, 'max': sdf_max, 'range': sdf_range},
                'normal': {'min': normal_min, 'max': normal_max, 'range': normal_range},
                'bl': {'min': bl_min, 'max': bl_max, 'range': bl_range},
                'output': {'mean': out_mean, 'std': out_std}}

    def _aircraft_flow_norm(self):
        """RotorFlowDataset.compute_norm_params (Rotor37 dataset.py l.36-88) without the
        conditional part; nodes = positions, normals = the driver's unit normals, outputs
        [Cp, cf_x, cf_y, cf_z]."""
        pos_all = np.vstack([self._sims[k][0] for k in self._flow_ids])
        normals_all = np.vstack([self._sims[k][1][:, 5:8] for k in self._flow_ids])
        pos_min = pos_all.min(axis=0)
        pos_range = pos_all.max(axis=0) - pos_min
        pos_range[pos_range == 0] = 1.0
        normals_min = normals_all.min(axis=0)
        normals_max = normals_all.max(axis=0)
        normals_range = normals_max - normals_min
        ys = [np.vstack([self._sims[k][2][:, j] for k in self._flow_ids]).reshape(-1) for j in range(4)]
        out_mean = np.array([y.mean() for y in ys])
        out_std = np.array([y.std() for y in ys])
        out_std[out_std == 0] = 1.0
        return {'pos': {'min': pos_min, 'range': pos_range},
                'normals': {'min': normals_min, 'range': normals_range},
                'output': {'mean': out_mean, 'std': out_std}}

    # ------------------------------------------------- per-geometry tensors
    def _t(self, a):
        p = self.alpha_in
        return torch.tensor(a, dtype=torch.float).to(device=p.device, dtype=p.dtype)

    def _sdf_input(self, pos):
        c = self._sdf_norm
        if self.aircraft:   # RotorSDFDataset.process_dataset l.227-228
            return 2 * (pos - c['min']) / c['range'] - 1
        return 2 * (pos - c['min']) / (c['max'] - c['min']) - 1     # SDFDataset.process_data l.73-74

    def _sdf_target(self, sdf):
        return (sdf - self._sdf_norm['mean']) / self._sdf_norm['std']

    def _sdf_points(self, k):
        """(positions, sdf (M, 1)) the auto-decoder fits for training geometry k."""
        if self.aircraft:
            return self._sdf_samples[k]
        x = self._sims[k][1]
        return x[:, :2], x[:, 4:5]

    def _flow_input(self, pos, sdf, normals, bl):
        c = self._flow_norm
        if self.aircraft:   # RotorFlowDataset.process_dataset l.105-110
            pts_n = 2 * (pos - c['pos']['min']) / c['pos']['range'] - 1
            normals_n = 2 * ((normals - c['normals']['min']) / c['normals']['range']) - 1
            return np.concatenate([pts_n, normals_n], axis=1)
        # AirfransFlowDataset.process_dataset l.377-384: [x, y, sdf, nx, ny, bl_mask]
        pos_n = 2 * (pos - c['pos']['min']) / c['pos']['range'] - 1
        sdf_n = 2 * ((sdf - c['sdf']['min']) / c['sdf']['range']) - 1
        normals_n = 2 * (normals - c['normal']['min']) / c['normal']['range'] - 1
        bl_n = 2 * ((bl - c['bl']['min']) / c['bl']['range']) - 1
        return np.concatenate([pos_n, sdf_n[:, None], normals_n, bl_n[:, None]], axis=1)

    def _flow_output(self, y):
        c = self._flow_norm['output']
        if self.aircraft:   # RotorFlowDataset l.120-121
            return np.stack([(y[:, j] - c['mean'][j]) / c['std'][j] for j in range(4)], 1)
        return np.hstack([((y[:, j] - c['mean'][j]) / c['std'][j])[:, None] for j in range(4)])

    def _flow_cond_raw(self, k_code, x):
        if self.aircraft:   # RotorFlowDataset l.55-56: [latent, scalar conditions] -> [latent, Mach, AoA]
            return np.concatenate([k_code, [float(x[0, 3]), float(x[0, 4])]])
        # AirfransFlowDataset l.300-303 / 402-403: [latent, mean inlet velocity] (the mean is taken in
        # float64, the dtype of airfrans.dataset.load's arrays; the driver's arrays are float32)
        return np.concatenate([k_code, np.mean(x[:, 2:4], axis=0, dtype=np.float64)])

    # ------------------------------------------------------------ stage 1
    def _fit_code(self, pts_n, tgt_n):
        """The test-time / extraction inner loop of train_sdf.py l.181-201: zero code, 3 steps of
        graph_inner_loop with the learnt alpha, batch 1, on all the geometry's SDF points."""
        s = self.cfg["sdf"]
        coords, feats = self._t(pts_n), self._t(tgt_n)
        mods0 = torch.zeros(1, s["latent_dim"], device=coords.device, dtype=coords.dtype)
        with torch.enable_grad():
            if coords.shape[0] <= INFER_CHUNK:
                g = _Graph(input=coords, output=feats, modulations=mods0, num_graphs=1,
                           batch=torch.zeros(coords.shape[0], dtype=torch.long, device=coords.device))
                mods = graph_outer_step(self.sdf_inr, g, s["inner_steps"], self.alpha_in.detach(),
                                        is_train=False)["modulations"]
            else:
                mods = _code_inner_loop_chunked(self.sdf_inr, mods0, coords, feats, s["inner_steps"],
                                                self.alpha_in.detach(), INFER_CHUNK)
        return mods.detach()

    def _fit_train_codes(self):
        """End of train_sdf.py (l.181-191): the codes of every training geometry; then the
        conditional normalisation of the flow dataset (dataset.py l.339-343)."""
        t0 = time.time()
        codes = {}
        for k in self._sdf_ids:
            p, t = self._sdf_points(k)
            codes[k] = self._fit_code(self._sdf_input(p), self._sdf_target(t)).cpu().numpy().astype(np.float32)[0]
        self._set_codes(codes)
        print(f"MARIO: stage-1 codes of {len(codes)} training geometries ({time.time() - t0:.0f}s)", flush=True)

    def _set_codes(self, codes):
        cond_all = np.vstack([self._flow_cond_raw(codes[k], self._sims[k][1]) for k in self._flow_ids])
        cond_mean = cond_all.mean(axis=0)
        cond_std = cond_all.std(axis=0)
        cond_std[cond_std == 0] = 1.0
        self._flow_norm['cond'] = {'mean': cond_mean, 'std': cond_std}
        self._cond_n = {k: (cond_all[i] - cond_mean) / cond_std for i, k in enumerate(self._flow_ids)}
        self._codes = codes

    # --------------------------------------------------------- training
    def configure_optimizers(self, cfg):
        s, f = self.cfg["sdf"], self.cfg["flow"]
        # both stages inside the task's epoch budget, in the recipe's own proportion
        e = int(cfg.epochs)
        self._e1 = int(round(e * s["epochs"] / (s["epochs"] + f["epochs"])))
        self._e1 = min(max(self._e1, 1), max(e - 1, 1))
        print(f"MARIO: epochs 0-{self._e1 - 1} SDF auto-decoder, {self._e1}-{e - 1} flow model", flush=True)
        # train_sdf.py l.66-74
        self._sdf_opt = torch.optim.AdamW([
            {"params": self.sdf_inr.parameters()},
            {"params": self.alpha_in, "lr": s["meta_lr_code"], "weight_decay": 0},
        ], lr=s["lr_inr"])
        self._sdf_sched = torch.optim.lr_scheduler.ReduceLROnPlateau(
            self._sdf_opt, mode='min', factor=SDF_PLATEAU["factor"], patience=SDF_PLATEAU["patience"],
            min_lr=MIN_LR)
        # train.py l.87-104 (Rotor37_task/train.py for the aircraft)
        self._flow_opt = torch.optim.AdamW([{"params": self.flow_inr.parameters()}],
                                           lr=f["lr_inr"], weight_decay=f["weight_decay"])
        self._flow_sched = torch.optim.lr_scheduler.ReduceLROnPlateau(
            self._flow_opt, mode='min', factor=f["plateau_factor"], patience=f["plateau_patience"],
            min_lr=MIN_LR)
        return _StagedOptimizer(self), None

    def _close_epoch(self):
        """The official per-epoch scheduler step, on this epoch's mean training loss."""
        if self._ep is None or self._ep["n"] == 0:
            return
        avg = float(sum(self._ep["loss"])) / self._ep["n"]
        if self._ep["stage"] == 1:
            if self._ep["epoch"] % SDF_PLATEAU["every"] == 0:
                self._sdf_sched.step(avg)
        elif self._ep["epoch"] % self.cfg["flow"]["plateau_every"] == 0:
            self._flow_sched.step(avg)

    def training_batches(self, epoch):
        self._close_epoch()
        if epoch < self._e1:
            stage, ids, npts, bs = 1, self._sdf_ids, self.cfg["sdf"]["num_points"], self.cfg["sdf"]["batch_size"]
            sizes = [self._sdf_points(k)[0].shape[0] for k in ids]
        else:
            if self._codes is None:
                self._fit_train_codes()
            stage, ids, npts, bs = 2, self._flow_ids, self.cfg["flow"]["num_points"], self.cfg["flow"]["batch_size"]
            sizes = [self._sims[k][0].shape[0] for k in ids]
        self._stage = stage
        self._ep = {"stage": stage, "epoch": epoch if stage == 1 else epoch - self._e1, "loss": [],
                    "n": len(ids)}
        # subsample_dataset (dataset.py l.446-490): a fresh random subset of every geometry per
        # epoch, then torch_geometric's DataLoader(batch_size=4, shuffle=True)
        sel = [np.random.choice(n, npts, replace=False) if n > npts else np.arange(n) for n in sizes]
        order = torch.randperm(len(ids)).tolist()
        for b in range(0, len(order), bs):
            chunk = order[b:b + bs]
            yield (stage, [ids[j] for j in chunk], [sel[j] for j in chunk])

    def training_step(self, batch):
        stage, ks, sels = batch
        dev = self.alpha_in.device
        if stage == 1:
            s = self.cfg["sdf"]
            inp, out, bidx = [], [], []
            for j, (k, idx) in enumerate(zip(ks, sels)):
                p, t = self._sdf_points(k)
                inp.append(self._t(self._sdf_input(p[idx])))
                out.append(self._t(self._sdf_target(t[idx])))
                bidx.append(torch.full((len(idx),), j, dtype=torch.long, device=dev))
            # train_sdf.py l.85-97 (modulations: zeros of the configured batch size, as there)
            g = _Graph(input=torch.cat(inp), output=torch.cat(out), batch=torch.cat(bidx), num_graphs=len(ks),
                       modulations=torch.zeros(s["batch_size"], s["latent_dim"], device=dev, dtype=self.alpha_in.dtype))
            loss = graph_outer_step(self.sdf_inr, g, s["inner_steps"], self.alpha_in, is_train=True)["loss"]
        else:
            inp, out, cond, bidx = [], [], [], []
            for j, (k, idx) in enumerate(zip(ks, sels)):
                pos, x, y = self._sims[k][0], self._sims[k][1], self._sims[k][2]
                if self.aircraft:
                    feats = self._flow_input(pos[idx], None, x[idx, 5:8], None)
                else:
                    feats = self._flow_input(x[idx, 0:2], x[idx, 4], x[idx, 5:7], self._bl[k][idx])
                inp.append(self._t(feats))
                out.append(self._t(self._flow_output(y[idx])))
                cond.append(self._t(self._cond_n[k]).unsqueeze(0))
                bidx.append(torch.full((len(idx),), j, dtype=torch.long, device=dev))
            g = _Graph(input=torch.cat(inp), output=torch.cat(out), cond=torch.cat(cond), batch=torch.cat(bidx),
                       num_graphs=len(ks))
            # train.py l.161-170
            loss = training_step(self.flow_inr, g, latent_cond=True, predict_scalars=False,
                                 return_reconstructions=False)["loss"]
        self._ep["loss"].append(loss.detach() * len(ks))
        return loss

    # --------------------------------------------------------- inference
    def predict_mesh(self, x, fx, surf, radius_graph):
        """train.py l.255-275: fit the test geometry's code from its inputs (SDF, positions,
        normals; no target), then evaluate the flow field on every node."""
        if self._codes is None:
            self._fit_train_codes()
        nm = self._norm
        fxd = (fx.double().cpu().numpy() * (nm["x_std"] + 1e-8) + nm["x_mean"]).astype(np.float32)
        pos = x.cpu().numpy().astype(np.float32)
        if self.aircraft:
            normals = fxd[:, 5:8]
            pts, sdf = get_sdf_point_cloud(pos, normals, *self._gbox)
            code = self._fit_code(self._sdf_input(pts.astype(np.float32)),
                                  self._sdf_target(sdf.astype(np.float32)[:, None]))
            feats = self._flow_input(pos, None, normals, None)
            cond_raw = np.concatenate([code.cpu().numpy().astype(np.float32)[0],
                                       [float(fxd[:, 3].mean()), float(fxd[:, 4].mean())]])
        else:
            sdf, normals = fxd[:, 4], fxd[:, 5:7]
            code = self._fit_code(self._sdf_input(pos), self._sdf_target(sdf[:, None]))
            bl = make_bl_layer({'point_cloud_field/distance_function': sdf}, thickness=BL_THICKNESS, decay=BL_DECAY)
            feats = self._flow_input(pos, sdf, normals, bl)
            cond_raw = np.concatenate([code.cpu().numpy().astype(np.float32)[0],
                                       np.mean(fxd[:, 2:4], axis=0, dtype=np.float64)])
        c = self._flow_norm['cond']
        cond = self._t((cond_raw - c['mean']) / c['std']).unsqueeze(0)
        inp = self._t(feats)
        outs = []
        with torch.no_grad():
            for s in range(0, inp.shape[0], INFER_CHUNK):
                xi = inp[s:s + INFER_CHUNK]
                outs.append(self.flow_inr.modulated_forward(xi, cond[torch.zeros(xi.shape[0], dtype=torch.long,
                                                                                    device=xi.device)]))
        out_n = torch.cat(outs).double()
        o = self._flow_norm['output']
        phys = out_n * torch.tensor(o['std'], dtype=torch.float64, device=out_n.device) \
            + torch.tensor(o['mean'], dtype=torch.float64, device=out_n.device)
        ym = torch.tensor(nm["y_mean"], dtype=torch.float64, device=out_n.device)
        ys = torch.tensor(nm["y_std"], dtype=torch.float64, device=out_n.device)
        return ((phys - ym) / (ys + 1e-8)).float()

    def forward(self, x, fx, T=None, geo=None):
        # MARIO is a pointwise neural field conditioned on a per-geometry code: a forward pass
        # over a point set is predict_mesh on that set
        return self.predict_mesh(x[0], fx[0], None, None).unsqueeze(0)
'''

# fp32, batch 4 drawn by the model; value clipping inside the optimizer handle (driver norm clipping off)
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
