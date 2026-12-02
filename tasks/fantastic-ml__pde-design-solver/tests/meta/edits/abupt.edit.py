"""AB-UPT baseline (Alkin, Bleeker, Kurle, Kronlachner, Sonnleitner, Dorfer, Brandstetter, "AB-UPT: Scaling Neural
CFD Surrogates for High-Fidelity Automotive Aerodynamics Simulations via Anchored-Branched Universal Physics
Transformers", TMLR 2025, arXiv 2502.09692) -- rigorous codebase edit ops.

Sources:
  * Emmi-AI/anchored-branched-universal-physics-transformers@2211068fd58600c52ed38de692f020e2d2b7c987 -- the paper's
    model release (src/model.py; no training code, no operating-condition input: DrivAerML has one flow condition).
    Its README points to the authors' framework for "the full AB-UPT training code".
  * Emmi-AI/noether@81efde0a61b0a64e2c7ca1e10342812fa52c3d36 -- that framework. Ported from it (module code verbatim;
    the pydantic config objects become constructor arguments with the same defaults; only the code paths the
    configuration below uses are kept: tied weights, no KV cache, no per-token input features):
      src/noether/modeling/models/ab_upt.py (AnchoredBranchedUPT: geometry branch, physics blocks, per-domain
        decoders, ReadoutLayer; adaLN modulation of every block by a conditioning vector -- see deviation 7),
      modeling/modules/blocks/{transformer,perceiver}.py, modules/attention/{dot_product,perceiver}.py,
      modules/attention/anchor_attention/{mixed,multi_branch,self_anchor,cross}.py,
      modules/encoders/supernode_pooling.py, modules/layers/{rope_frequency,continuous_sincos_embed,
      linear_projection}.py, modules/mlp/{mlp,upactdown_mlp}.py, functional/{rope,modulation,
      init,geometric}.py, core/optimizer/lion.py (Lion), core/schedules (LinearWarmupCosineDecaySchedule).
    The framework, not the model release, is the source because AirfRANS and NASA-CRM vary the inflow: the release has
    no conditioning input, while the framework's AB-UPT takes inflow parameters (its EmmiWing wing preset:
    conditioning_dims {geometry_design_parameters: 5, inflow_design_parameters: 2}).
Recipe (recipes/aero_cfd): configs/model/ab_upt.yaml (hidden 192, 3 heads, MLP x4, geometry_depth 1, physics blocks
[perceiver, self, cross, self, cross, self, cross, self, cross, self], 2 decoder blocks per domain, RoPE),
experiment/emmi_wing/ab_upt.yaml + presets/emmi_wing.py (the inflow-conditioned wing: 65,536 geometry points,
16,384 supernodes, 16,384 surface and 16,384 volume anchors, no training queries, conditioning on the inflow
parameters [inflow velocity, angle of attack], mean/std-normalised; float16 -- see deviation 6), optimizer/lion.yaml (Lion lr 5e-5, weight decay 0.05, clip_grad_norm 0.25, linear warm-up 5 % +
cosine to 1e-6; OptimizerWrapper defaults exclude biases and 1-D parameters from weight decay), trainer/caeml_trainer.yaml
+ trainers/aerodynamics_cfd.py (effective batch 1; loss = sum over the (domain, field) pairs of the MSE of the
mean/std-normalised targets, every weight 1.0), dataset_normalizers (positions min/max-normalised to [0, 1000] with one
global bound; every output field mean/std-normalised per domain; inflow parameters mean/std).
Parameters: 10,554,056 (airfoil), 9,072,196 (aircraft).

Mapping onto this task:
  airfoil (AirfRANS): domains surface = the wall nodes, volume = every other node, each predicting [u, v, p, nut] as
    the fields velocity (2), pressure (1), nut (1); geometry point cloud = every wall node, all of them supernodes
    (the recipe's ShapeNet-Car experiment also uses every geometry point as a supernode); training anchors = every
    wall node (the recipe's 16,384 is more than the ~1,000 an airfoil has) + 16,384 volume nodes drawn uniformly
    (select_training_nodes); inflow conditioning = [U_inf (m/s), AoA (deg)] recovered from the freestream columns of
    fx (EmmiWingDataset's inflow_design_parameters = [inflow_velocity, aoa]), standardised with the training
    simulations' mean / std (the recipe's mean_std normaliser) and mapped linearly to the conditioning vector
    (deviation 7).
  aircraft (NASA-CRM-Env, surface only): one domain, surface = every node, fields pressure (Cp, 1) + friction (cf, 3)
    = the recipe's surface fields; geometry 65,536 surface points with 16,384 supernodes, 16,384 surface anchors
    (emmi_wing); inflow conditioning = [Mach, AoA], standardised the same way.
  Positions: the PositionNormalizer bounds are the global min / max over the training positions (set_training_set);
  target statistics per domain from the training set; the driver's normalised targets are converted to them for the
  loss and the outputs converted back.
  Inference (predict_mesh): the paper's anchor attention -- a fixed anchor set of the training sizes (every wall node +
  16,384 volume nodes; 16,384 surface nodes on the aircraft) is encoded with the geometry and every other node is a
  query attending to the anchors, in chunks of 10,000 (aero_cfd QueryInferenceCallback; each chunk recomputes the anchor
  tokens instead of caching their keys/values, the same arithmetic).

Deviations:
  1. Epochs: the task's budget (AirfRANS 400, NASA-CRM 200) at batch 1, with the schedule's warm-up and cosine laid over
     it; the recipe trains 500 epochs on DrivAerML (caeml_trainer) / 10 on the large EmmiWing set.
  2. Inputs: positions are 2-D on the airfoil (position_dim 2; RoPE and the sin-cos embeddings take any dimension).
     The airfoil shape enters only through the geometry point cloud and the anchor positions, as in the recipe; the
     geometry_design_parameters of EmmiWing have no AirfRANS / NASA-CRM counterpart in the inputs and are omitted.
  3. Supernode pooling neighbourhood: the recipe's radius is set per dataset in its normalised frame (default 1,
     ShapeNet-Car 9, EmmiWing 0.25); for these data the framework's dataset-independent k-nearest-neighbour form is used
     (k = 32 = the recipe's max_degree; the framework's heat-transfer AB-UPT recipe uses k 32).
  4. NASA-CRM has a single (surface) domain, and the framework's cross-domain blocks need two: its physics blocks are
     [perceiver, self x 9] with 2 decoder blocks, the framework's single-domain layout (heat-transfer recipe), same
     depth as the two-domain stack.
  5. Constant fields: the no-slip wall velocity and wall nut are identically zero on the airfoil; their per-domain
     standard deviation (0) is replaced by the field's training std over all nodes, so the normalisation stays finite
     and on the field's own scale.
  6. Precision float32. The emmi_wing experiment trains in float16 and the aero trainer default is bfloat16, but
     both diverged here: float16 (with gradient scaling) overflowed to NaN losses from epoch ~226 of 400 on AirfRANS
     full, and bfloat16 produced loss spikes (up to ~3e3) from epoch ~80-240 on all three AirfRANS settings, after
     which training never recovered. Mixed precision is a throughput choice of the recipe, so the arm trains in full
     precision. Gradient clipping 0.25 via max_grad_norm.
  7. Conditioning: plain linear conditioning. The standardised inflow parameters (2 scalars) are mapped to the
     192-d conditioning vector by one linear layer (LinearConditioner; truncated-normal 0.02 init, zero bias), which
     feeds the same adaLN modulation of every block and of the readout layers. The framework's VectorsConditioner
     (a NeRF sin-cos embedding of each parameter vector with frequencies up to 1024 pi, then a GELU MLP) is not
     used: its high-frequency features do not interpolate, let alone extrapolate, across a few hundred training
     inflow conditions. Everything else in the model is unchanged (all other parameters are initialised
     identically under the same seed).
Verification: the official noether modules
(imported from the clone; only loguru stubbed) and the port, built with the same configuration, perturbed official
state_dict loaded strictly into both (identical key sets), float32 CPU: forward (anchors only, and anchors + queries)
and all 238 (airfoil) / 202 (aircraft) parameter gradients max|diff| 0; Lion update 0 over 6 steps; learning rate
equal to LinearWarmupCosineDecaySchedule at every step for 4 run lengths. This parity was measured with the
framework's VectorsConditioner; deviation 7 replaces only that module (the other 232 / 196 parameter tensors and
their initialisation are unchanged).
"""

_FILE = "Neural-Solver-Library/models/Custom.py"

_CONTENT = r'''import math
from collections import defaultdict
from dataclasses import dataclass

import einops
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# ============================================================================================== #
# AB-UPT, ported from the authors' framework Emmi-AI/noether@81efde0a (src/noether/modeling/...).
# Module code is verbatim; the pydantic config objects are replaced by constructor arguments with
# the same defaults, and only the code paths the published configuration uses are kept (tied
# weights, no KV cache, no per-token input features). See the edit file's docstring.
# ============================================================================================== #

def _amp_off(t):
    # noether.core.utils.torch.amp.disable: run the block in fp32
    return torch.autocast(device_type=str(t.device).split(":")[0], enabled=False)


# ---- noether/modeling/functional/init.py ----
_ALL_LAYERS = (nn.Linear, nn.Conv1d, nn.Conv2d, nn.Conv3d, nn.ConvTranspose1d, nn.ConvTranspose2d, nn.ConvTranspose3d)


def init_trunc_normal_zero_bias(layer_module, std=0.02):
    if isinstance(layer_module, _ALL_LAYERS):
        nn.init.trunc_normal_(layer_module.weight, std=std)
        if layer_module.bias is not None:
            nn.init.constant_(layer_module.bias, 0.0)


# ---- noether/modeling/functional/modulation.py ----
def modulate_scale_shift(x, scale, shift):
    if x.ndim == 3:
        scale = scale.unsqueeze(1)
        shift = shift.unsqueeze(1)
    return x * (1 + scale) + shift


def modulate_gate(x, gate):
    if x.ndim == 3:
        gate = gate.unsqueeze(1)
    return gate * x


# ---- noether/modeling/functional/rope.py (_rope_polar; RopeFrequency(implementation="complex")) ----
def rope(x, freqs):
    assert torch.is_tensor(freqs) and torch.is_complex(freqs)
    assert x.ndim == 4, "x.shape should be (batch_size, num_heads, seqlen, head_dim)"
    assert freqs.ndim == 3, "freqs.shape should be (batch_size, seqlen, head_dim // 2)"
    x_ = torch.view_as_complex(x.float().reshape(*x.shape[:-1], -1, 2))
    freqs = einops.rearrange(freqs, "batch_size seqlen head_dim -> batch_size 1 seqlen head_dim")
    x_out = torch.view_as_real(x_ * freqs).flatten(start_dim=3)
    return x_out.type_as(x)


# ---- noether/modeling/modules/layers/rope_frequency.py ----
class RopeFrequency(nn.Module):
    def __init__(self, hidden_dim, input_dim, max_wavelength=10000, implementation="complex"):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.input_dim = input_dim
        self.implementation = implementation
        self.ndim_padding = hidden_dim % input_dim
        dim_per_ndim = (hidden_dim - self.ndim_padding) // input_dim
        self.sincos_padding = dim_per_ndim % 2
        self.max_wavelength = max_wavelength
        self.padding = self.ndim_padding + self.sincos_padding * input_dim
        effective_dim_per_wave = (self.hidden_dim - self.padding) // input_dim
        if not effective_dim_per_wave > 0:
            raise ValueError(f"Effective hidden dimension per wave must be > 0. Got {effective_dim_per_wave}.")
        arange = torch.arange(0, effective_dim_per_wave, 2, dtype=torch.float)
        self.register_buffer("omega", 1.0 / max_wavelength ** (arange / effective_dim_per_wave))

    def forward(self, coords):
        with _amp_off(coords):
            coordinate_ndim = coords.shape[-1]
            assert self.input_dim == coordinate_ndim
            out = coords.float().unsqueeze(-1) @ self.omega.unsqueeze(0)
        assert self.implementation == "complex"
        out = einops.rearrange(out, "... input_dim hidden_dim -> ... (input_dim hidden_dim)")
        assert self.padding % 2 == 0
        if self.padding > 0:
            out = torch.concat([out, torch.zeros(*out.shape[:-1], self.padding // 2, device=coords.device)], dim=-1)
        return torch.polar(torch.ones_like(out), out)


# ---- noether/modeling/modules/layers/continuous_sincos_embed.py ----
class ContinuousSincosEmbed(nn.Module):
    def __init__(self, hidden_dim, input_dim, max_wavelength=10000, mode="wavelength", max_frequency=None):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.input_dim = input_dim
        self.ndim_padding = hidden_dim % input_dim
        dim_per_ndim = (hidden_dim - self.ndim_padding) // input_dim
        self.sincos_padding = dim_per_ndim % 2
        self.mode = mode
        self.max_wavelength = max_wavelength
        self.max_frequency = max_frequency
        self.padding = self.ndim_padding + self.sincos_padding * input_dim
        effective_dim_per_wave = (self.hidden_dim - self.padding) // input_dim
        assert effective_dim_per_wave > 0
        arange = torch.arange(0, effective_dim_per_wave, 2, dtype=torch.float32)
        if mode == "wavelength":
            omega = 1.0 / max_wavelength ** (arange / effective_dim_per_wave)
        else:  # "nerf"
            assert max_frequency is not None
            num_bands = arange.numel()
            log2_freqs = torch.linspace(0.0, math.log2(max_frequency), num_bands)
            omega = math.pi * torch.pow(2.0, log2_freqs)
        self.register_buffer("omega", omega)
        self.register_buffer("padding_tensor", torch.zeros(self.padding, dtype=torch.float32))

    def forward(self, coords):
        coords = coords.float()
        with _amp_off(coords):
            coordinate_ndim = coords.shape[-1]
            assert self.input_dim == coordinate_ndim
            out = coords.unsqueeze(-1) @ self.omega.unsqueeze(0)
            emb = torch.concat([torch.sin(out), torch.cos(out)], dim=-1)
            if coords.ndim == 3:
                emb = einops.rearrange(emb, "bs num_points input_dim hidden_dim -> bs num_points (input_dim hidden_dim)")
            elif coords.ndim == 2:
                emb = einops.rearrange(emb, "num_points input_dim hidden_dim -> num_points (input_dim hidden_dim)")
            else:
                raise NotImplementedError
        if self.padding > 0:
            padding = self.padding_tensor.expand(*emb.shape[:-1], -1)
            emb = torch.concat([emb, padding], dim=-1)
        return emb


# ---- noether/modeling/modules/layers/linear_projection.py (ndim None) ----
class LinearProjection(nn.Module):
    def __init__(self, input_dim, output_dim, bias=True, init_weights="truncnormal002"):
        super().__init__()
        self.init_weights = init_weights
        self.project = nn.Linear(input_dim, output_dim, bias=bias)
        self.reset_parameters()

    def reset_parameters(self):
        if self.init_weights == "torch":
            pass
        elif self.init_weights in ["truncnormal", "truncnormal002"]:
            init_trunc_normal_zero_bias(self.project)
        elif self.init_weights == "zeros":
            nn.init.zeros_(self.project.weight)
            if self.project.bias is not None:
                nn.init.zeros_(self.project.bias)
        else:
            raise NotImplementedError

    def forward(self, x):
        return self.project(x)


# ---- noether/modeling/modules/mlp/mlp.py (num_layers 0, GELU) ----
class MLP(nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim, bias=True, num_layers=0, init_weights="truncnormal002"):
        super().__init__()
        layers = [nn.Linear(input_dim, hidden_dim, bias=bias), nn.GELU()]
        self.init_weights = init_weights
        for _ in range(num_layers):
            layers.append(nn.Linear(hidden_dim, hidden_dim, bias=bias))
            layers.append(nn.GELU())
        layers.append(nn.Linear(hidden_dim, output_dim, bias=bias))
        self.mlp = nn.Sequential(*layers)
        if self.init_weights == "truncnormal002":
            self.apply(init_trunc_normal_zero_bias)

    def forward(self, x):
        return self.mlp(x)


# ---- noether/modeling/modules/mlp/upactdown_mlp.py ----
class UpActDownMlp(nn.Module):
    def __init__(self, input_dim, hidden_dim, bias=True, init_weights="truncnormal002"):
        super().__init__()
        self.init_weights = init_weights
        self.fc1 = nn.Linear(input_dim, hidden_dim, bias=bias)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden_dim, input_dim, bias=bias)
        if self.init_weights == "truncnormal002":
            self.apply(init_trunc_normal_zero_bias)

    def forward(self, x):
        x = self.fc1(x)
        x = self.act(x)
        x = self.fc2(x)
        return x


# ---- noether/core/schemas/modules/attention.py (TokenSpec, AttentionPattern) ----
@dataclass
class TokenSpec:
    name: str
    size: int


@dataclass
class AttentionPattern:
    query_tokens: list
    key_value_tokens: list


# ---- noether/modeling/modules/attention/dot_product.py (base of MixedAttention) ----
class DotProductAttention(nn.Module):
    def __init__(self, hidden_dim, num_heads, use_rope=False, bias=True, init_weights="truncnormal002", dropout=0.0,
                 qk_norm=False):
        super().__init__()
        if not (hidden_dim % num_heads == 0):
            raise ValueError("The 'dim' must be divisible by 'num_heads'.")
        self.num_heads = num_heads
        self.head_dim = hidden_dim // num_heads
        self.init_weights = init_weights
        self.use_rope = use_rope
        self.dropout = dropout
        self.proj_dropout = nn.Dropout(dropout)
        self.q = nn.Linear(hidden_dim, hidden_dim, bias=bias)
        self.k = nn.Linear(hidden_dim, hidden_dim, bias=bias)
        self.v = nn.Linear(hidden_dim, hidden_dim, bias=bias)
        self.proj = nn.Linear(hidden_dim, hidden_dim, bias=bias)
        if qk_norm:
            self.q_norm = nn.RMSNorm(self.head_dim)
            self.k_norm = nn.RMSNorm(self.head_dim)
        else:
            self.q_norm = nn.Identity()
            self.k_norm = nn.Identity()
        if init_weights in ["truncnormal", "truncnormal002"]:
            self.apply(init_trunc_normal_zero_bias)


# ---- noether/modeling/modules/attention/anchor_attention/mixed.py (non-cached path) ----
class MixedAttention(DotProductAttention):
    def forward(self, x, token_specs, attention_patterns, key_padding_mask=None, freqs=None, kv_cache=None):
        input_specs = [s for s in token_specs if s.size is not None]
        assert kv_cache is None and key_padding_mask is None
        if not self.use_rope == (freqs is not None):
            raise ValueError("RoPE usage mismatch")
        qkv_weight = torch.cat([self.q.weight, self.k.weight, self.v.weight], dim=0)
        qkv_bias = torch.cat([self.q.bias, self.k.bias, self.v.bias], dim=0) if self.q.bias is not None else None
        qkv = F.linear(x, qkv_weight, qkv_bias)
        q, k, v = einops.rearrange(qkv, "bs s (three nh hd) -> three bs nh s hd", three=3, nh=self.num_heads).unbind(0)
        q, k = self.q_norm(q), self.k_norm(k)
        output = self._attend(q, k, v, input_specs=input_specs, attention_patterns=attention_patterns, freqs=freqs)
        return self.proj(output), None

    @staticmethod
    def _split_per_token_spec(x, input_specs, split_dim):
        sizes = [spec.size for spec in input_specs if spec.size is not None]
        return {spec.name: chunk for spec, chunk in zip(input_specs, x.split(sizes, dim=split_dim), strict=True)}

    @staticmethod
    def _assemble_per_token_spec(token_outputs, input_specs):
        parts = [token_outputs[spec.name] for spec in input_specs]
        merged = torch.cat(parts, dim=2)
        return einops.rearrange(merged, "bs nh s hd -> bs s (nh hd)")

    def _attend(self, q, k, v, input_specs, attention_patterns, freqs=None):
        if self.use_rope and freqs is not None:
            q, k = rope(q, freqs=freqs), rope(k, freqs=freqs)
        q_dict = self._split_per_token_spec(q, input_specs, split_dim=2)
        k_dict = self._split_per_token_spec(k, input_specs, split_dim=2)
        v_dict = self._split_per_token_spec(v, input_specs, split_dim=2)
        token_outputs = self._process_pattern_batched(attention_patterns, q_dict, k_dict, v_dict)
        return self._assemble_per_token_spec(token_outputs, input_specs)

    def _process_pattern_batched(self, attention_patterns, q_dict, k_dict, v_dict):
        pattern_groups = defaultdict(list)
        for pattern in attention_patterns:
            query_len = sum(q_dict[name].shape[2] for name in pattern.query_tokens)
            kv_len = sum(k_dict[name].shape[2] for name in pattern.key_value_tokens)
            pattern_groups[(query_len, kv_len)].append(pattern)
        token_outputs = {}
        for group in pattern_groups.values():
            qs = [torch.cat([q_dict[name] for name in patt.query_tokens], dim=2) for patt in group]
            ks = [torch.cat([k_dict[name] for name in patt.key_value_tokens], dim=2) for patt in group]
            vs = [torch.cat([v_dict[name] for name in patt.key_value_tokens], dim=2) for patt in group]
            q_batched = torch.cat(qs, dim=0)
            k_batched = torch.cat(ks, dim=0)
            v_batched = torch.cat(vs, dim=0)
            output_batched = F.scaled_dot_product_attention(
                q_batched, k_batched, v_batched, attn_mask=None,
                dropout_p=self.dropout if self.training else 0.0)
            output_chunks = torch.chunk(output_batched, chunks=len(group), dim=0)
            for pattern, pattern_output in zip(group, output_chunks, strict=True):
                query_sizes = [q_dict[name].shape[2] for name in pattern.query_tokens]
                for name, chunk in zip(pattern.query_tokens, pattern_output.split(query_sizes, dim=2), strict=True):
                    token_outputs[name] = chunk
        return token_outputs


# ---- noether/modeling/modules/attention/anchor_attention/{multi_branch,self_anchor,cross}.py ----
class MultiBranchAnchorAttention(nn.Module):
    def __init__(self, hidden_dim, num_heads, use_rope, bias, init_weights, branches, dropout=0.0,
                 anchor_suffix="_anchors"):
        super().__init__()
        if not branches:
            raise ValueError("The 'branches' list cannot be empty.")
        self.mixed_attention = MixedAttention(hidden_dim=hidden_dim, num_heads=num_heads, use_rope=use_rope,
                                              bias=bias, init_weights=init_weights, dropout=dropout)
        self.branches = list(branches)
        self.anchor_suffix = anchor_suffix

    def forward(self, x, token_specs, key_padding_mask=None, freqs=None, kv_cache=None):
        patterns = self._create_attention_patterns(token_specs)
        return self.mixed_attention(x, token_specs, patterns, key_padding_mask=key_padding_mask, freqs=freqs,
                                    kv_cache=kv_cache)


class SelfAnchorAttention(MultiBranchAnchorAttention):
    def _create_attention_patterns(self, token_specs):
        patterns = []
        for branch in self.branches:
            anchor_name = f"{branch}{self.anchor_suffix}"
            branch_query_tokens = [spec.name for spec in token_specs if spec.name.startswith(branch)]
            patterns.append(AttentionPattern(query_tokens=branch_query_tokens, key_value_tokens=[anchor_name]))
        return patterns


class CrossAnchorAttention(MultiBranchAnchorAttention):
    def __init__(self, **kwargs):
        if len(kwargs["branches"]) < 2:
            raise ValueError("CrossAnchorAttention requires at least two branches.")
        super().__init__(**kwargs)

    def _create_attention_patterns(self, token_specs):
        patterns = []
        for query_branch in self.branches:
            query_tokens = [spec.name for spec in token_specs if spec.name.startswith(query_branch)]
            other_branches = [name for name in self.branches if name != query_branch]
            key_value_anchors = [f"{other_branch}{self.anchor_suffix}" for other_branch in other_branches]
            patterns.append(AttentionPattern(query_tokens=query_tokens, key_value_tokens=key_value_anchors))
        return patterns


# ---- noether/modeling/modules/blocks/transformer.py (layerscale None, drop_path 0 -> identity) ----
class TransformerBlock(nn.Module):
    def __init__(self, hidden_dim, num_heads, mlp_hidden_dim, attention_class, attention_arguments,
                 condition_dim=None, bias=True, eps=1e-6, init_weights="truncnormal002", use_rope=True):
        super().__init__()
        self.condition_dim = condition_dim
        if condition_dim is None:
            self.modulation = None
            elementwise_affine = True
        else:
            self.modulation = LinearProjection(condition_dim, hidden_dim * 6, init_weights="zeros")
            elementwise_affine = False
        self.norm1 = nn.RMSNorm(hidden_dim, eps=eps, elementwise_affine=elementwise_affine)
        self.attention_block = attention_class(hidden_dim=hidden_dim, num_heads=num_heads, use_rope=use_rope,
                                               bias=bias, init_weights=init_weights, **attention_arguments)
        self.ls1 = nn.Identity()
        self.drop_path1 = nn.Identity()
        self.norm2 = nn.RMSNorm(hidden_dim, eps=eps, elementwise_affine=elementwise_affine)
        self.mlp = UpActDownMlp(hidden_dim, mlp_hidden_dim, bias=bias, init_weights=init_weights)
        self.ls2 = nn.Identity()
        self.drop_path2 = nn.Identity()

    def forward(self, x, condition=None, attn_kwargs=None):
        if self.modulation is None:
            if condition is not None:
                raise ValueError("Conditioning vector provided, but the transformer block is not configured for conditioning.")
            attn_out = self.attention_block(self.norm1(x), **(attn_kwargs or {}))
            kv_cache = None
            if isinstance(attn_out, tuple):
                attn_out, kv_cache = attn_out
            x = x + self.drop_path1(self.ls1(attn_out))
            x = x + self.drop_path2(self.ls2(self.mlp(self.norm2(x))))
        else:
            if condition is None:
                raise ValueError("No conditioning vector provided, but the transformer block is configured for conditioning.")
            mod = self.modulation(condition)
            attn_scale, attn_shift, attn_gate, mlp_scale, mlp_shift, mlp_gate = mod.chunk(6, dim=-1)
            attn_out = self.attention_block(modulate_scale_shift(self.norm1(x), scale=attn_scale, shift=attn_shift),
                                            **(attn_kwargs or {}))
            kv_cache = None
            if isinstance(attn_out, tuple):
                attn_out, kv_cache = attn_out
            x = x + self.drop_path1(modulate_gate(self.ls1(attn_out), gate=attn_gate))
            x = x + self.drop_path2(modulate_gate(
                self.ls2(self.mlp(modulate_scale_shift(self.norm2(x), scale=mlp_scale, shift=mlp_shift))),
                gate=mlp_gate))
        return x, kv_cache


class _DotProductSelfAttention(DotProductAttention):
    """noether/modeling/modules/attention/dot_product.py DotProductAttention.forward (geometry blocks)."""

    def forward(self, x, attn_mask=None, freqs=None):
        qkv_weight = torch.cat([self.q.weight, self.k.weight, self.v.weight], dim=0)
        qkv_bias = torch.cat([self.q.bias, self.k.bias, self.v.bias], dim=0) if self.q.bias is not None else None
        qkv = F.linear(x, qkv_weight, qkv_bias)
        q, k, v = einops.rearrange(qkv, "bs seqlen (three num_heads head_dim) -> three bs num_heads seqlen head_dim",
                                   three=3, num_heads=self.num_heads, head_dim=self.head_dim).unbind(0)
        q, k = self.q_norm(q), self.k_norm(k)
        if self.use_rope:
            assert freqs is not None
            q = rope(q, freqs=freqs)
            k = rope(k, freqs=freqs)
        else:
            assert freqs is None
        x = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, dropout_p=self.dropout if self.training else 0.0)
        x = einops.rearrange(x, "bs num_heads seqlen head_dim -> bs seqlen (num_heads head_dim)")
        return self.proj_dropout(self.proj(x))


# ---- noether/modeling/modules/attention/perceiver.py ----
class PerceiverAttention(nn.Module):
    def __init__(self, hidden_dim, num_heads, kv_dim=None, bias=True, init_weights="truncnormal002", use_rope=True,
                 dropout=0.0, qk_norm=False):
        super().__init__()
        kv_dim = kv_dim or hidden_dim
        self.num_heads = num_heads
        self.head_dim = hidden_dim // num_heads
        self.init_weights = init_weights
        self.use_rope = use_rope
        self.k = nn.Linear(kv_dim, hidden_dim, bias=bias)
        self.v = nn.Linear(kv_dim, hidden_dim, bias=bias)
        self.q = nn.Linear(hidden_dim, hidden_dim, bias=bias)
        self.proj = nn.Linear(hidden_dim, hidden_dim, bias=bias)
        self.dropout = dropout
        self.proj_dropout = nn.Dropout(dropout)
        self.q_norm = nn.Identity()
        self.k_norm = nn.Identity()
        if init_weights in ["truncnormal", "truncnormal002"]:
            self.apply(init_trunc_normal_zero_bias)

    def forward(self, q, kv=None, attn_mask=None, q_freqs=None, k_freqs=None, kv_cache=None):
        q = self.q(q)
        q = self.q_norm(einops.rearrange(q, "bs seqlen_q (num_heads head_dim) -> bs num_heads seqlen_q head_dim",
                                         num_heads=self.num_heads, head_dim=self.head_dim))
        assert kv_cache is None
        kv_weight = torch.cat([self.k.weight, self.v.weight], dim=0)
        kv_bias = torch.cat([self.k.bias, self.v.bias], dim=0) if self.k.bias is not None else None
        kv_proj = F.linear(kv, kv_weight, kv_bias)
        k, v = einops.rearrange(kv_proj, "bs seqlen_kv (two num_heads head_dim) -> two bs num_heads seqlen_kv head_dim",
                                two=2, num_heads=self.num_heads, head_dim=self.head_dim).unbind(0)
        k = self.k_norm(k)
        if self.use_rope:
            assert k_freqs is not None
            k = rope(k, freqs=k_freqs)
        new_cache = {"k": k, "v": v}
        if self.use_rope:
            assert q_freqs is not None
            q = rope(q, freqs=q_freqs)
        x = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, dropout_p=self.dropout if self.training else 0.0)
        x = einops.rearrange(x, "bs num_heads seqlen head_dim -> bs seqlen (num_heads head_dim)")
        return self.proj_dropout(self.proj(x)), new_cache


# ---- noether/modeling/modules/blocks/perceiver.py ----
class PerceiverBlock(nn.Module):
    def __init__(self, hidden_dim, num_heads, mlp_hidden_dim, kv_dim=None, condition_dim=None, bias=True, eps=1e-6,
                 init_weights="truncnormal002", use_rope=True):
        super().__init__()
        kv_dim = kv_dim or hidden_dim
        if condition_dim is None:
            self.modulation = None
            elementwise_affine = True
        else:
            self._kv_dim = kv_dim
            self.modulation = LinearProjection(condition_dim, hidden_dim * 6 + kv_dim * 2, init_weights="zeros")
            elementwise_affine = False
        self.norm1q = nn.RMSNorm(hidden_dim, eps=eps, elementwise_affine=elementwise_affine)
        self.norm1kv = nn.RMSNorm(kv_dim, eps=eps, elementwise_affine=elementwise_affine)
        self.attn = PerceiverAttention(hidden_dim, num_heads, kv_dim=kv_dim, bias=bias, init_weights=init_weights,
                                       use_rope=use_rope)
        self.ls1 = nn.Identity()
        self.drop_path1 = nn.Identity()
        self.norm2 = nn.RMSNorm(hidden_dim, eps=eps, elementwise_affine=elementwise_affine)
        self.mlp = UpActDownMlp(hidden_dim, mlp_hidden_dim, bias=bias, init_weights=init_weights)
        self.ls2 = nn.Identity()
        self.drop_path2 = nn.Identity()

    def forward(self, q, kv=None, condition=None, attn_kwargs=None):
        if self.modulation is None:
            if condition is not None:
                raise ValueError("Conditioning vector provided, but modulation is not configured.")
            attn_out, kv_cache_out = self.attn(q=self.norm1q(q), kv=self.norm1kv(kv) if kv is not None else None,
                                               **(attn_kwargs or {}))
            q = q + self.drop_path1(self.ls1(attn_out))
            q = q + self.drop_path2(self.ls2(self.mlp(self.norm2(q))))
        else:
            if condition is None:
                raise ValueError("No conditioning vector provided, but modulation is configured.")
            mod = self.modulation(condition)
            hd = self.norm1q.normalized_shape[0]
            kd = self._kv_dim
            q_scale, q_shift, kv_scale, kv_shift, attn_gate, mlp_scale, mlp_shift, mlp_gate = mod.split(
                [hd, hd, kd, kd, hd, hd, hd, hd], dim=-1)
            normed_kv = modulate_scale_shift(self.norm1kv(kv), scale=kv_scale, shift=kv_shift)
            attn_out, kv_cache_out = self.attn(q=modulate_scale_shift(self.norm1q(q), scale=q_scale, shift=q_shift),
                                               kv=normed_kv, **(attn_kwargs or {}))
            q = q + self.drop_path1(modulate_gate(self.ls1(attn_out), gate=attn_gate))
            q = q + self.drop_path2(modulate_gate(
                self.ls2(self.mlp(modulate_scale_shift(self.norm2(q), scale=mlp_scale, shift=mlp_shift))),
                gate=mlp_gate))
        return q, kv_cache_out


# ---- noether/modeling/functional/geometric.py knn_pytorch (used only where torch_geometric is absent) ----
def knn_pytorch(x, y, k, batch_x=None, batch_y=None, cosine=False):
    if batch_x is None:
        batch_x = x.new_zeros(x.size(0), dtype=torch.long)
    if batch_y is None:
        batch_y = y.new_zeros(y.size(0), dtype=torch.long)
    x_indices = torch.arange(x.size(0), device=x.device)
    y_indices = torch.arange(y.size(0), device=y.device)
    all_row, all_col = [], []
    for b in torch.unique(batch_y):
        mask_x = batch_x == b
        mask_y = batch_y == b
        idx_x = x_indices[mask_x]
        idx_y = y_indices[mask_y]
        if idx_x.numel() == 0 or idx_y.numel() == 0:
            continue
        x_b = x[idx_x]
        y_b = y[idx_y]
        dist = torch.cdist(y_b, x_b, compute_mode="donot_use_mm_for_euclid_dist")
        k_b = min(k, x_b.size(0))
        _, idx = dist.topk(k=k_b, dim=1, largest=False)
        row_b = torch.arange(y_b.size(0), device=x.device).view(-1, 1).expand(-1, k_b).flatten()
        col_b = idx.flatten()
        all_row.append(idx_y[row_b])
        all_col.append(idx_x[col_b])
    if not all_row:
        return torch.empty((2, 0), dtype=torch.long, device=x.device)
    return torch.stack([torch.cat(all_row), torch.cat(all_col)], dim=0)


# ---- noether/modeling/modules/encoders/supernode_pooling.py (spool_pos_mode "abspos", message "mlp") ----
class SupernodePooling(nn.Module):
    def __init__(self, hidden_dim, input_dim, radius=None, k=None, max_degree=32, init_weights="truncnormal002",
                 readd_supernode_pos=True, aggregation="mean", bias=True):
        super().__init__()
        if (radius is None) == (k is None):
            raise ValueError("Exactly one of radius or k has to be set.")
        self.radius = radius
        self.k = k
        self.max_degree = max_degree
        self.spool_pos_mode = "abspos"
        self.readd_supernode_pos = readd_supernode_pos
        self.aggregation = aggregation
        self.input_features_dim = None
        self.pos_embed = ContinuousSincosEmbed(hidden_dim=hidden_dim, input_dim=input_dim)
        self.feature_projection = None
        self.feature_down_projection = None
        message_input_dim = hidden_dim * 2
        self.rel_pos_embed = None
        self.message = nn.Sequential(
            LinearProjection(message_input_dim, hidden_dim, init_weights=init_weights, bias=bias),
            nn.GELU(),
            LinearProjection(hidden_dim, hidden_dim, init_weights=init_weights, bias=bias),
        )
        self.proj = LinearProjection(2 * hidden_dim, hidden_dim, init_weights=init_weights, bias=bias) \
            if readd_supernode_pos else None
        self.output_dim = hidden_dim

    def compute_src_and_dst_indices(self, input_pos, supernode_idx, batch_idx=None):
        batch_y = None if batch_idx is None else batch_idx[supernode_idx]
        try:
            import torch_geometric
        except ImportError:      # noether/modeling/functional/geometric.py: pure-torch fallback without PyG
            assert self.k is not None
            edges = knn_pytorch(input_pos, input_pos[supernode_idx], self.k, batch_idx, batch_y)
            local_dst_idx, src_idx = edges.unbind()
            return src_idx, supernode_idx[local_dst_idx], local_dst_idx
        if self.radius is not None:
            edges = torch_geometric.nn.pool.radius(input_pos, input_pos[supernode_idx], self.radius, batch_idx,
                                                   batch_y, max_num_neighbors=self.max_degree)
        else:
            edges = torch_geometric.nn.pool.knn(x=input_pos, y=input_pos[supernode_idx], k=self.k, batch_x=batch_idx,
                                                batch_y=batch_y)
        local_dst_idx, src_idx = edges.unbind()
        dst_idx = supernode_idx[local_dst_idx]
        return src_idx, dst_idx, local_dst_idx

    def create_messages(self, input_pos, src_idx, dst_idx, supernode_idx, input_features=None):
        x = self.pos_embed(input_pos)
        assert input_features is None
        supernode_pos_embed = x[supernode_idx]
        x = torch.concat([x[src_idx], x[dst_idx]], dim=1)
        x = self.message(x)
        return x, supernode_pos_embed

    def accumulate_messages(self, x, local_dst_idx, supernode_idx):
        num_supernodes = supernode_idx.shape[0]
        out = x.new_zeros(num_supernodes, x.shape[1])
        out.scatter_reduce_(0, local_dst_idx.unsqueeze(1).expand_as(x), x, reduce=self.aggregation, include_self=False)
        return out

    def forward(self, input_pos, supernode_idx, batch_idx=None, input_features=None):
        assert input_pos.ndim == 2 and supernode_idx.ndim == 1
        batch_size = 1 if batch_idx is None else int(batch_idx.max().item()) + 1
        src_idx, dst_idx, local_dst_idx = self.compute_src_and_dst_indices(input_pos=input_pos,
                                                                            supernode_idx=supernode_idx,
                                                                            batch_idx=batch_idx)
        x, supernode_pos_embed = self.create_messages(input_pos=input_pos, src_idx=src_idx, dst_idx=dst_idx,
                                                      supernode_idx=supernode_idx)
        x = self.accumulate_messages(x, local_dst_idx, supernode_idx)
        x = einops.rearrange(x, "(batch_size num_supernodes) dim -> batch_size num_supernodes dim", batch_size=batch_size)
        if self.readd_supernode_pos and callable(self.proj):
            supernode_pos_embed = einops.rearrange(
                supernode_pos_embed, "(batch_size num_supernodes) dim -> batch_size num_supernodes dim",
                batch_size=batch_size)
            x = torch.concat([x, supernode_pos_embed], dim=-1)
            x = self.proj(x)
        return x


# ---- inflow conditioner: plain linear conditioning (in place of noether's VectorsConditioner) ----
class LinearConditioner(nn.Module):
    """Plain linear conditioning: the standardised inflow scalars, concatenated in conditioning_spec order, are
    mapped to the conditioning vector by one linear layer (no Fourier features, no hidden layers)."""

    def __init__(self, conditioning_spec, condition_dim, init_weights="truncnormal002"):
        super().__init__()
        self.condition_dim = condition_dim
        self.conditioning_spec = dict(conditioning_spec)
        self.proj = LinearProjection(sum(self.conditioning_spec.values()), condition_dim, init_weights=init_weights)

    def forward(self, **conditioning_inputs):
        if len(conditioning_inputs) != len(self.conditioning_spec):
            raise ValueError(f"got {len(conditioning_inputs)} vectors but expected {len(self.conditioning_spec)}")
        x = torch.concat([conditioning_inputs[name].float() for name in self.conditioning_spec.keys()], dim=-1)
        return self.proj(x)


# ---- noether/modeling/models/ab_upt.py (ReadoutLayer, AnchoredBranchedUPT) ----
class ReadoutLayer(nn.Module):
    def __init__(self, output_dim, hidden_dim, condition_dim=None, bias=True):
        super().__init__()
        self.norm_final = nn.RMSNorm(hidden_dim, elementwise_affine=condition_dim is None, eps=1e-6)
        self.linear = LinearProjection(hidden_dim, output_dim, init_weights="truncnormal002", bias=bias)
        self.modulation = None
        if condition_dim is not None:
            self.modulation = LinearProjection(condition_dim, hidden_dim * 2, init_weights="zeros", bias=True)

    def forward(self, x, condition):
        x = self.norm_final(x)
        if self.modulation is not None and condition is not None:
            shift, scale = self.modulation(condition).chunk(2, dim=1)
            x = modulate_scale_shift(x, shift, scale)
        x = self.linear(x)
        return x


class AnchoredBranchedUPT(nn.Module):
    """AnchorBranchedUPTConfig fields -> constructor arguments. domains: {name: {field: dim}} (ordered);
    conditioning_dims: {name: dim} or None."""

    def __init__(self, position_dim, domains, physics_blocks, num_domain_decoder_blocks, hidden_dim=192,
                 num_heads=3, mlp_expansion_factor=4, geometry_depth=1, supernode_pooling=None,
                 conditioning_dims=None, condition_dim=None, max_wavelength=10000, bias=True):
        super().__init__()
        self.domains = {n: dict(f) for n, f in domains.items()}
        mlp_hidden_dim = hidden_dim * mlp_expansion_factor
        if conditioning_dims:
            condition_dim = condition_dim or hidden_dim
        else:
            condition_dim = None
        self.rope = RopeFrequency(hidden_dim // num_heads, position_dim, max_wavelength=max_wavelength,
                                  implementation="complex")
        self.pos_embed = ContinuousSincosEmbed(hidden_dim, position_dim, max_wavelength=max_wavelength)
        self.domain_names = list(self.domains.keys())
        self.domain_biases = nn.ModuleDict({name: MLP(hidden_dim, hidden_dim, hidden_dim, bias=bias)
                                            for name in self.domain_names})
        self.hidden_dim = hidden_dim
        self.physics_blocks = nn.ModuleList()
        self.use_geometry_branch = False
        attention_constructors = {"self": SelfAnchorAttention, "cross": CrossAnchorAttention}
        for block in physics_blocks:
            if block == "perceiver":
                self.use_geometry_branch = True
                self.physics_blocks.append(PerceiverBlock(hidden_dim, num_heads, mlp_hidden_dim,
                                                          condition_dim=condition_dim, bias=bias))
            elif block in attention_constructors:
                self.physics_blocks.append(TransformerBlock(
                    hidden_dim, num_heads, mlp_hidden_dim, attention_constructors[block],
                    {"branches": tuple(self.domain_names)}, condition_dim=condition_dim, bias=bias))
            else:
                raise NotImplementedError(block)
        if self.use_geometry_branch and supernode_pooling is not None:
            self.encoder = SupernodePooling(hidden_dim=hidden_dim, input_dim=position_dim, **supernode_pooling)
            self.geometry_blocks = nn.ModuleList([
                TransformerBlock(hidden_dim, num_heads, mlp_hidden_dim, _DotProductSelfAttention, {},
                                 condition_dim=condition_dim, bias=bias)
                for _ in range(geometry_depth)])
        self.domain_decoder_blocks = nn.ModuleDict()
        for name, num_blocks in num_domain_decoder_blocks.items():
            self.domain_decoder_blocks[name] = nn.ModuleList([
                TransformerBlock(hidden_dim, num_heads, mlp_hidden_dim, SelfAnchorAttention, {"branches": (name,)},
                                 condition_dim=condition_dim, bias=bias)
                for _ in range(num_blocks)])
        self.domain_decoder_projections = nn.ModuleDict({
            name: ReadoutLayer(sum(self.domains[name].values()), hidden_dim, condition_dim=condition_dim, bias=bias)
            for name in self.domain_names})
        if conditioning_dims:
            self.conditioner = LinearConditioner(conditioning_spec=conditioning_dims, condition_dim=condition_dim)
        # geometry_conditioning_dims defaults to data_specs.conditioning_dims: the geometry branch reuses it
        self._geometry_inherits_conditioning = bool(conditioning_dims)

    def _create_token_specs(self, domain_name, anchor_position, query_position=None):
        specs = [TokenSpec(name=f"{domain_name}_anchors", size=anchor_position.size(1))]
        if query_position is not None:
            specs.append(TokenSpec(name=f"{domain_name}_queries", size=query_position.size(1)))
        return specs

    def _split_domain_tensors(self, tensor, token_specs):
        input_specs = [spec for spec in token_specs if spec.size is not None]
        splits = tensor.split([spec.size for spec in input_specs], dim=1)
        token_dict = {spec.name: split for spec, split in zip(input_specs, splits, strict=True)}
        result = {}
        for name in self.domain_names:
            parts = [token_dict[spec.name] for spec in input_specs if spec.name.startswith(name)]
            result[name] = torch.cat(parts, dim=1)
        return result

    def forward(self, geometry_position, geometry_supernode_idx, geometry_batch_idx, domain_anchor_positions,
                domain_query_positions=None, conditioning_inputs=None):
        domain_query_positions = domain_query_positions or {}
        condition = self.conditioner(**conditioning_inputs) if conditioning_inputs is not None else None
        geometry_condition = condition if self._geometry_inherits_conditioning else None
        per_domain_specs = {name: self._create_token_specs(name, domain_anchor_positions[name],
                                                           domain_query_positions.get(name))
                            for name in self.domain_names}
        physics_token_specs = [s for specs in per_domain_specs.values() for s in specs]
        # build_physics_input
        segments, physics_positions = [], {}
        for name in self.domain_names:
            seg_parts, pos_parts = [], []
            for pos in (domain_anchor_positions[name], domain_query_positions.get(name)):
                if pos is None:
                    continue
                seg_parts.append(self.domain_biases[name](self.pos_embed(pos)))
                pos_parts.append(pos)
            segments.append(torch.cat(seg_parts, dim=1) if len(seg_parts) > 1 else seg_parts[0])
            physics_positions[name] = torch.cat(pos_parts, dim=1) if len(pos_parts) > 1 else pos_parts[0]
        x_physics = torch.cat(segments, dim=1)
        # create_rope_frequencies
        batch_size = next(iter(physics_positions.values())).size(0)
        geometry_attn_kwargs, physics_perceiver_attn_kwargs, physics_attn_kwargs = {}, {}, {}
        geometry_rope = self.rope(geometry_position[geometry_supernode_idx].unsqueeze(0))
        channels = geometry_rope.shape[-1]
        geometry_rope = geometry_rope.view(batch_size, -1, channels)
        geometry_attn_kwargs["freqs"] = geometry_rope
        physics_perceiver_attn_kwargs["k_freqs"] = geometry_rope
        domain_rope = {name: self.rope(physics_positions[name]) for name in self.domain_names}
        rope_all = torch.cat([domain_rope[name] for name in self.domain_names], dim=1)
        physics_perceiver_attn_kwargs["q_freqs"] = rope_all
        physics_attn_kwargs["freqs"] = rope_all
        decoder_attn_kwargs = {name: {"freqs": domain_rope[name]} for name in self.domain_names}
        # geometry_branch_forward
        geometry_encoding = self.encoder(input_pos=geometry_position, supernode_idx=geometry_supernode_idx,
                                         batch_idx=geometry_batch_idx)
        for block in self.geometry_blocks:
            geometry_encoding, _ = block(geometry_encoding, attn_kwargs=geometry_attn_kwargs,
                                         condition=geometry_condition)
        # physics_blocks_forward
        for block in self.physics_blocks:
            if isinstance(block, TransformerBlock):
                x_physics, _ = block(x_physics, attn_kwargs=dict(token_specs=physics_token_specs, kv_cache=None,
                                                                 **physics_attn_kwargs), condition=condition)
            else:
                x_physics, _ = block(q=x_physics, kv=geometry_encoding, attn_kwargs=dict(**physics_perceiver_attn_kwargs),
                                     condition=condition)
        # decoder_blocks_forward
        domain_tensors = self._split_domain_tensors(x_physics, physics_token_specs)
        predictions = {}
        for name in self.domain_names:
            x = domain_tensors[name]
            blocks = self.domain_decoder_blocks[name] if name in self.domain_decoder_blocks else []
            for block in blocks:
                x, _ = block(x, attn_kwargs=dict(token_specs=per_domain_specs[name], kv_cache=None,
                                                 **decoder_attn_kwargs[name]), condition=condition)
            predictions[name] = self.domain_decoder_projections[name](x, condition=condition)
        return predictions   # {domain: (B, anchors [+ queries], sum of field dims)}


# ---- noether/core/optimizer/lion.py (Lion, foreach path; caution False, maximize False) ----
class Lion(torch.optim.Optimizer):
    def __init__(self, params, lr, betas=(0.9, 0.99), weight_decay=0.0):
        defaults = dict(lr=lr, betas=betas, weight_decay=weight_decay)
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            params, grads, exp_avgs = [], [], []
            beta1, beta2 = group["betas"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                params.append(p)
                grads.append(p.grad)
                state = self.state[p]
                if len(state) == 0:
                    state["exp_avg"] = torch.zeros_like(p, memory_format=torch.preserve_format)
                exp_avgs.append(state["exp_avg"])
            if not params:
                continue
            lr, wd = group["lr"], group["weight_decay"]
            # _multi_tensor_lion
            torch._foreach_mul_(params, 1 - lr * wd)
            updates = torch._foreach_mul(exp_avgs, beta1)
            torch._foreach_add_(updates, grads, alpha=1 - beta1)
            updates = tuple(u.sign_() for u in updates)
            torch._foreach_add_(params, updates, alpha=-lr)
            torch._foreach_mul_(exp_avgs, beta2)
            torch._foreach_add_(exp_avgs, grads, alpha=1 - beta2)
        return loss


# ---- noether/core/schedules (LinearWarmupCosineDecaySchedule, warmup_percent; functional linear / cosine) ----
def warmup_cosine_lr(step, total_steps, max_value, end_value, warmup_percent, start_value=0.0):
    """SequentialPercentSchedule([LinearIncreasing(start 0, exclude_first, exclude_last) until warmup_percent,
    CosineDecreasing(max -> end) from warmup_percent]).get_value(step, total_steps)."""
    total_steps_m1 = total_steps - 1

    def linear_inc(s, t):        # IncreasingProgressSchedule, exclude_last=True, exclude_first=(start_value == 0)
        t += 1
        if start_value == 0:
            s += 1
            t += 1
        return start_value + s / max(1, t - 1) * (max_value - start_value)

    def cosine_dec(s, t):        # DecreasingProgressSchedule, no exclusions
        progress = s / max(1, t - 1)
        return max_value + (1 - (1 + math.cos(math.pi * progress)) / 2) * (end_value - max_value)

    if int(warmup_percent * total_steps_m1) <= step:          # second schedule
        start_step = int(total_steps_m1 * warmup_percent)
        adj_step, adj_total = step - start_step, total_steps - start_step
        if adj_total == 0:
            return cosine_dec(0, 1)
        if adj_step >= adj_total:
            return cosine_dec(adj_total - 1, adj_total)
        return cosine_dec(adj_step, adj_total)
    start_step = 0                                              # first schedule (start_percent 0)
    end_step = int(total_steps_m1 * warmup_percent)
    adj_total = end_step - start_step
    if adj_total == 0:
        return linear_inc(0, 1)
    if step >= adj_total:
        return linear_inc(adj_total - 1, adj_total)
    return linear_inc(step, adj_total)


# ============================================================================================== #
# The recipe (recipes/aero_cfd: configs/model/ab_upt.yaml, experiment/emmi_wing/ab_upt.yaml,
# optimizer/lion.yaml, trainer/caeml_trainer.yaml, presets/emmi_wing.py) mapped onto this task.
# ============================================================================================== #
HIDDEN_DIM = 192
NUM_HEADS = 3
MLP_EXPANSION = 4
GEOMETRY_DEPTH = 1
PHYSICS_BLOCKS_2DOMAIN = ["perceiver", "self", "cross", "self", "cross", "self", "cross", "self", "cross", "self"]
PHYSICS_BLOCKS_1DOMAIN = ["perceiver"] + ["self"] * 9          # 'cross' needs two domains (deviation 4)
NUM_DECODER_BLOCKS = 2
SUPERNODE_K = 32                                               # deviation 3
NUM_GEOMETRY_POINTS = 65536
NUM_GEOMETRY_SUPERNODES = 16384
NUM_SURFACE_ANCHORS = 16384
NUM_VOLUME_ANCHORS = 16384
QUERY_CHUNK = 10000                                            # QueryInferenceCallback query_chunk_size
POSITION_SCALE = 1000.0                                        # FieldNormalizer strategy "position", scale 1000
LR = 5.0e-5
WEIGHT_DECAY = 0.05
BETAS = (0.9, 0.99)
WARMUP_PERCENT = 0.05
END_LR = 1.0e-6


class Model(nn.Module):
    """AB-UPT on this task: surface domain = wall nodes, volume domain = the other nodes (airfoil);
    surface only on the aircraft; inflow conditioning = the freestream columns of fx."""
    uses_radius_graph = False

    def __init__(self, args):
        super(Model, self).__init__()
        self.__name__ = 'Custom'
        self.args = args
        self.aircraft = getattr(args, 'geometry', 'airfoil') == 'aircraft'
        cols = getattr(args, 'fx_cols', None) or ({"freestream": (3, 5)} if self.aircraft else {"freestream": (2, 4)})
        self.fs = tuple(cols["freestream"])
        self.pdim = 3 if self.aircraft else 2
        if self.aircraft:
            # [Cp, cf_x, cf_y, cf_z] = the recipe's surface fields pressure (1) + friction (3)
            self.fields = {"surface": {"pressure": 1, "friction": 3}}
            self.field_cols = {"pressure": [0], "friction": [1, 2, 3]}
            blocks = PHYSICS_BLOCKS_1DOMAIN
        else:
            # [u, v, p, nut] on both domains: velocity (2) + pressure (1) + nut (1)
            self.fields = {"surface": {"velocity": 2, "pressure": 1, "nut": 1},
                           "volume": {"velocity": 2, "pressure": 1, "nut": 1}}
            self.field_cols = {"velocity": [0, 1], "pressure": [2], "nut": [3]}
            blocks = PHYSICS_BLOCKS_2DOMAIN
        self.model = AnchoredBranchedUPT(
            position_dim=self.pdim, domains=self.fields, physics_blocks=blocks,
            num_domain_decoder_blocks={n: NUM_DECODER_BLOCKS for n in self.fields},
            hidden_dim=HIDDEN_DIM, num_heads=NUM_HEADS, mlp_expansion_factor=MLP_EXPANSION,
            geometry_depth=GEOMETRY_DEPTH, supernode_pooling={"k": SUPERNODE_K},
            conditioning_dims={"inflow_design_parameters": 2})
        # training-set statistics (set_normalization / set_training_set); buffers so they travel with the weights
        self.register_buffer("pos_min", torch.zeros(()))
        self.register_buffer("pos_max", torch.ones(()))
        self.register_buffer("y_mean", torch.zeros(4))
        self.register_buffer("y_std", torch.ones(4))
        self.register_buffer("x_mean", torch.zeros(8 if self.aircraft else 7))
        self.register_buffer("x_std", torch.ones(8 if self.aircraft else 7))
        # inflow_design_parameters mean / std over the training simulations (mean_std normaliser)
        self.register_buffer("inflow_mean", torch.zeros(2))
        self.register_buffer("inflow_std", torch.ones(2))
        for n in self.fields:
            self.register_buffer(f"{n}_mean", torch.zeros(4))
            self.register_buffer(f"{n}_std", torch.ones(4))
        self._pending = None
        self._q = None

    # ------------------------------------------------------------------ statistics
    def set_normalization(self, stats):
        self.y_mean.copy_(torch.as_tensor(stats["y_mean"], dtype=torch.float32))
        self.y_std.copy_(torch.as_tensor(stats["y_std"], dtype=torch.float32))
        self.x_mean.copy_(torch.as_tensor(stats["x_mean"], dtype=torch.float32))
        self.x_std.copy_(torch.as_tensor(stats["x_std"], dtype=torch.float32))

    def _inflow(self, x_row):
        # the EmmiWing inflow_design_parameters, [inflow velocity, angle of attack]: airfoil [U_inf (m/s), AoA (deg)]
        # from the freestream vector (U_inf cos a, U_inf sin a); aircraft [Mach, AoA (deg)]; x_row physical, (.., D)
        if self.aircraft:
            return x_row[..., 3:5]
        u, v = x_row[..., 2], x_row[..., 3]
        return torch.stack([torch.sqrt(u * u + v * v), torch.rad2deg(torch.atan2(v, u))], dim=-1)

    def set_training_set(self, sims):
        # PositionNormalizer bounds: one global min / max over every training position (statistics.py
        # raw_pos_min / raw_pos_max); per-domain mean / std of every output field (mean_std normalizers)
        lo = min(float(s[0].min()) for s in sims)
        hi = max(float(s[0].max()) for s in sims)
        self.pos_min.fill_(lo)
        self.pos_max.fill_(hi)
        inflow = self._inflow(torch.as_tensor(np.stack([np.asarray(s[1][0], dtype=np.float64) for s in sims])))
        self.inflow_mean.copy_(inflow.mean(0).float())
        self.inflow_std.copy_(inflow.std(0, unbiased=False).float())
        for n in self.fields:
            ys = np.concatenate([(s[2][s[3]] if n == "surface" else s[2][~s[3]]) for s in sims]).astype(np.float64)
            mean, std = ys.mean(0), ys.std(0)
            # a field that is constant on a domain (the no-slip wall velocity and wall nut on the airfoil are 0) has
            # std 0: it keeps the field's training-set std over all nodes as its unit
            std = np.where(std > 1e-12, std, self.y_std.detach().double().cpu().numpy())
            getattr(self, f"{n}_mean").copy_(torch.as_tensor(mean, dtype=torch.float32))
            getattr(self, f"{n}_std").copy_(torch.as_tensor(std, dtype=torch.float32))

    def _npos(self, pos):
        return (pos - self.pos_min) * (POSITION_SCALE / (self.pos_max - self.pos_min))

    def _to_domain(self, y, n):        # driver-normalised -> physical -> this domain's mean / std
        phys = y * (self.y_std + 1e-8) + self.y_mean
        return (phys - getattr(self, f"{n}_mean")) / getattr(self, f"{n}_std")

    def _from_domain(self, o, n):
        phys = o * getattr(self, f"{n}_std") + getattr(self, f"{n}_mean")
        return (phys - self.y_mean) / (self.y_std + 1e-8)

    def _assemble(self, pred, n):     # model output columns (field order of self.fields[n]) -> [.., 4] task order
        out = pred.new_empty(*pred.shape[:-1], 4)
        c = 0
        for field, d in self.fields[n].items():
            out[..., self.field_cols[field]] = pred[..., c:c + d]
            c += d
        return out

    # ------------------------------------------------------------------ one forward pass
    def _run(self, pos, fx, surf, anchors, queries=None, geometry=None, supernodes=None):
        """anchors / queries: {domain: node indices}; geometry: indices of the geometry point cloud;
        returns {domain: (n_anchor [+ n_query], 4) predictions in that domain's mean / std units}."""
        p = self._npos(pos)
        geo_pos = p[geometry]
        sn = supernodes if supernodes is not None else torch.arange(geo_pos.shape[0], device=pos.device)
        anc = {n: p[i].unsqueeze(0) for n, i in anchors.items()}
        qry = {n: p[i].unsqueeze(0) for n, i in (queries or {}).items()} or None
        x_phys = fx[:1].float() * (self.x_std + 1e-8) + self.x_mean               # the driver's features, physical
        cond = (self._inflow(x_phys) - self.inflow_mean) / self.inflow_std       # (1, 2) inflow parameters
        preds = self.model(geometry_position=geo_pos, geometry_supernode_idx=sn,
                           geometry_batch_idx=torch.zeros(geo_pos.shape[0], dtype=torch.long, device=pos.device),
                           domain_anchor_positions=anc, domain_query_positions=qry,
                           conditioning_inputs={"inflow_design_parameters": cond})
        return {n: self._assemble(v[0].float(), n) for n, v in preds.items()}

    def _sample(self, n_total, k, gen):
        if n_total <= k:
            return torch.arange(n_total)
        return torch.randperm(n_total, generator=gen)[:k]

    # ------------------------------------------------------------------ driver hooks
    def select_training_nodes(self, pos, surf, rng):
        surf = np.asarray(surf)
        if self.aircraft:
            # geometry: 65,536 surface points, of which 16,384 supernodes; 16,384 surface anchors (emmi_wing)
            n = len(pos)
            geo = np.sort(rng.choice(n, min(NUM_GEOMETRY_POINTS, n), replace=False))
            anc = np.sort(rng.choice(n, min(NUM_SURFACE_ANCHORS, n), replace=False))
            nodes = np.union1d(geo, anc)
            sn = np.sort(rng.choice(len(geo), min(NUM_GEOMETRY_SUPERNODES, len(geo)), replace=False))
            self._pending = (len(nodes), {"surface": np.searchsorted(nodes, anc)}, np.searchsorted(nodes, geo), sn)
            return nodes
        # airfoil: every wall node is a surface anchor and the geometry point cloud (all supernodes);
        # 16,384 volume anchors drawn uniformly from the other nodes
        wall = np.flatnonzero(surf)
        vol = np.flatnonzero(~surf)
        if len(wall) > NUM_SURFACE_ANCHORS:
            wall_a = np.sort(rng.choice(wall, NUM_SURFACE_ANCHORS, replace=False))
        else:
            wall_a = wall
        vol_a = np.sort(rng.choice(vol, min(NUM_VOLUME_ANCHORS, len(vol)), replace=False))
        nodes = np.union1d(np.union1d(wall, wall_a), vol_a)
        self._pending = (len(nodes), {"surface": np.searchsorted(nodes, wall_a), "volume": np.searchsorted(nodes, vol_a)},
                         np.searchsorted(nodes, wall), None)
        return nodes

    def forward(self, x, fx, T=None, geo=None, surf=None):
        pos, f = x[0], fx[0]
        pend, self._pending = self._pending, None
        if pend is None or pend[0] != pos.shape[0]:
            raise RuntimeError("AB-UPT trains through select_training_nodes; whole meshes go through predict_mesh")
        dev = pos.device
        anchors = {n: torch.as_tensor(i, device=dev) for n, i in pend[1].items()}
        geometry = torch.as_tensor(pend[2], device=dev)
        sn = torch.as_tensor(pend[3], device=dev) if pend[3] is not None else None
        out = self._run(pos, f, surf, anchors, geometry=geometry, supernodes=sn)
        self._q = anchors
        return torch.cat([out[n] for n in self.fields], dim=0).unsqueeze(0)

    def training_loss(self, out, y, surf, geometry):
        # AerodynamicsCFDTrainer.loss_compute: sum over (domain, field) of MSE in each domain's mean / std units
        loss, c = 0.0, 0
        for n in self.fields:
            idx = self._q[n]
            o = out[c:c + len(idx)]
            c += len(idx)
            od, td = o, self._to_domain(y[idx], n)          # the model predicts in domain units
            for field, cols in self.field_cols.items():
                if field in self.fields[n]:
                    loss = loss + F.mse_loss(td[:, cols], od[:, cols])
        return loss

    def configure_optimizers(self, cfg):
        # optimizer/lion.yaml: Lion lr 5e-5, weight decay 0.05 (biases and 1-D parameters excluded: OptimizerWrapper
        # defaults), clip_grad_norm 0.25 (CONFIG_OVERRIDES max_grad_norm), LinearWarmupCosineDecay 5 % -> 1e-6
        decay, no_decay = [], []
        for name, p in self.named_parameters():
            if not p.requires_grad:
                continue
            (no_decay if (name.endswith(".bias") or p.ndim <= 1) else decay).append(p)
        opt = Lion([{"params": decay, "weight_decay": WEIGHT_DECAY}, {"params": no_decay, "weight_decay": 0.0}],
                   lr=LR, betas=BETAS)
        total = int(cfg.epochs) * int(cfg.steps_per_epoch)
        sched = torch.optim.lr_scheduler.LambdaLR(
            opt, lambda s: warmup_cosine_lr(min(s, total), total, LR, END_LR, WARMUP_PERCENT) / LR)
        return opt, sched

    @torch.no_grad()
    def predict_mesh(self, x, fx, surf, radius_graph):
        # QueryInferenceCallback: the anchors (the training sample sizes) are encoded with the geometry; every other
        # node is a query attending to them, in chunks of 10,000 (recomputing the anchors per chunk = the KV cache)
        self.eval()
        dev = x.device
        gen = torch.Generator().manual_seed(1234)
        N = x.shape[0]
        out = torch.empty(N, 4, device=dev)
        surf = surf.reshape(-1).bool()
        if self.aircraft:
            geo = self._sample(N, NUM_GEOMETRY_POINTS, gen).to(dev)
            sn = self._sample(len(geo), NUM_GEOMETRY_SUPERNODES, gen).to(dev)
            perm = torch.randperm(N, generator=gen).to(dev)
            anc = {"surface": perm[:NUM_SURFACE_ANCHORS]}
            rest = {"surface": perm[NUM_SURFACE_ANCHORS:]}
        else:
            wall = torch.nonzero(surf).reshape(-1)
            vol = torch.nonzero(~surf).reshape(-1)
            geo, sn = wall, None
            wp = wall[torch.randperm(len(wall), generator=gen).to(dev)]
            vp = vol[torch.randperm(len(vol), generator=gen).to(dev)]
            anc = {"surface": wp[:NUM_SURFACE_ANCHORS], "volume": vp[:NUM_VOLUME_ANCHORS]}
            rest = {"surface": wp[NUM_SURFACE_ANCHORS:], "volume": vp[NUM_VOLUME_ANCHORS:]}
        n_chunks = max(1, max(math.ceil(len(r) / QUERY_CHUNK) for r in rest.values()))
        for i in range(n_chunks):
            qry = {n: r[i * QUERY_CHUNK:(i + 1) * QUERY_CHUNK] for n, r in rest.items()
                   if len(r[i * QUERY_CHUNK:(i + 1) * QUERY_CHUNK]) > 0}
            res = self._run(x, fx, surf, anc, queries=qry, geometry=geo, supernodes=sn)
            for n in self.fields:
                na = len(anc[n])
                r = self._from_domain(res[n], n)              # back to the driver's normalisation
                if i == 0:
                    out[anc[n]] = r[:na]
                if n in qry:
                    out[qry[n]] = r[na:]
        return out
'''

# float32 (deviation 6), clip_grad_norm 0.25 (optimizer/lion.yaml), batch 1
_CONFIG_OVERRIDES = "CONFIG_OVERRIDES = {'max_grad_norm': 0.25, 'precision': 'fp32', 'grad_accum': 1}\n"

OPS = [
    {"op": "replace", "file": _FILE, "start_line": 79, "end_line": 79, "content": _CONFIG_OVERRIDES},
    {"op": "replace", "file": _FILE, "start_line": 1, "end_line": 64, "content": _CONTENT},
]
