"""U-Net baseline for ai4sci-climate-emulation: the expanded-input ClimSim U-Net of Hu et al.

Hu, Subramaniam, Kuang et al., "Stable Machine-Learning Parameterization of Subgrid
Processes with Real Geography and Full-physics Emulation" (arXiv:2407.00124), the
expanded U-Net, first Huber model (App. B: "U-Net ... first Huber model: LR 1e-4, halved
every 3 epochs").
Official code: ClimSim online_testing/baseline_models/Unet_v4/training, vendored at @
32ece32db0a85deeafdab188fb27297c819cd70c (Apache-2.0):
  climsim_unet.py ClimsimUnet and layers.py (Linear, Conv1d, GroupNorm,
  ScriptableAttentionOp, UNetBlock_noatten, UNetBlock_atten) copied verbatim (only the
  modulus.Module base / ModelMetaData and the nvtx import dropped); weight_init from
  nvidia-modulus 0.5.0 (the modulus:24.01 image of the sbatch files), verbatim.
Configuration = slurm/v4plus_unet_nonaggressive_cliprh_huber.sbatch + conf/config_single.yaml:
  variable_subsets v4; model_channels 128, channel_mult [1,2,2,2], unet_num_blocks 2,
  unet_attn_resolutions [0] (the bottleneck decoder block keeps its attention, as in the
  code), dropout 0, seq_resolution 64 (4 zero levels padded at the top), loc_embedding
  False, skip_conv False, prev_2d False (t-1 surface scalars zeroed, as in the code),
  output_prune True / strato_lev_out 12, qinput_prune True / strato_lev 15, input_clip
  True / input_clip_rhonly True (rh clipped to [0, 1.2]), aggressive_pruning False;
  inputs (x - input_sub) / input_div from preprocessing/normalizations/inputs/
  input_{mean,max,min}_v4_pervar.nc with the cloud transform 1 - exp(-lambda q)
  (qc/qi_exp_lambda_large.txt); outputs y * out_scale (output_scale_std_lowerthred);
  loss 'huber' = nn.SmoothL1Loss(); optimizer Adam lr 1e-4; scheduler step, step_size 3
  epochs, gamma 0.5; batch_size 1024 per GPU on 4 GPUs (DDP) = 4096 per optimizer step;
  no gradient clipping (clip_grad False); modulus StaticCaptureTraining = fp16 autocast
  + GradScaler (model meta amp_gpu True).
How the task's tensors meet the reference pipeline (exact bijections, adapter below):
  input_set 'v4' carries the v4 variables in the reference order; forward() maps the
  task-normalised inputs back to raw values and applies the reference transform; the
  network predicts in the reference output space, mapped to the task's normalised
  outputs at the end; loss() maps both back to the reference space (targets pruned as
  the reference dataset prunes them).
Deviations:
  - task constraints (RQ): no location inputs (clat / slat channels fed as normalised
    zeros, icol 0 = embedding off), i.e. those two channels are absent; the 16-epoch
    reference schedule is truncated to the task's fixed 5-epoch budget; the task's
    training split / columns and its own fixed normalisation sit in front of the
    reference pipeline (inverted exactly except for raw values beyond +-10 input ranges,
    which the task clips);
  - output_scale_std_lowerthred.nc (the v4 file named in config_single.yaml) is not in
    the release; output_scale_std_lowerthred_v5.nc, the released file computed the same
    way (per-level std with the App. A.3 floors), supplies the 368 V2 output scales;
  - validation / test forward passes run in fp32 (the trainer's), training in fp16
    autocast as in the reference.
"""

_FILE = "ClimSim/custom_emulator.py"

_CONTENT = r'''
# ---- verbatim: modulus 0.5.0 modulus/models/diffusion/utils.py (Apache-2.0) ----

from typing import Any, Dict, List, Optional
from torch.nn.functional import silu

def weight_init(shape: tuple, mode: str, fan_in: int, fan_out: int):
    """
    Unified routine for initializing weights and biases.
    This function provides a unified interface for various weight initialization
    strategies like Xavier (Glorot) and Kaiming (He) initializations.

    Parameters
    ----------
    shape : tuple
        The shape of the tensor to initialize. It could represent weights or biases
        of a layer in a neural network.
    mode : str
        The mode/type of initialization to use. Supported values are:
        - "xavier_uniform": Xavier (Glorot) uniform initialization.
        - "xavier_normal": Xavier (Glorot) normal initialization.
        - "kaiming_uniform": Kaiming (He) uniform initialization.
        - "kaiming_normal": Kaiming (He) normal initialization.
    fan_in : int
        The number of input units in the weight tensor. For convolutional layers,
        this typically represents the number of input channels times the kernel height
        times the kernel width.
    fan_out : int
        The number of output units in the weight tensor. For convolutional layers,
        this typically represents the number of output channels times the kernel height
        times the kernel width.

    Returns
    -------
    torch.Tensor
        The initialized tensor based on the specified mode.

    Raises
    ------
    ValueError
        If the provided `mode` is not one of the supported initialization modes.
    """
    if mode == "xavier_uniform":
        return np.sqrt(6 / (fan_in + fan_out)) * (torch.rand(*shape) * 2 - 1)
    if mode == "xavier_normal":
        return np.sqrt(2 / (fan_in + fan_out)) * torch.randn(*shape)
    if mode == "kaiming_uniform":
        return np.sqrt(3 / fan_in) * (torch.rand(*shape) * 2 - 1)
    if mode == "kaiming_normal":
        return np.sqrt(1 / fan_in) * torch.randn(*shape)
    raise ValueError(f'Invalid init mode "{mode}"')

# ---- verbatim: ClimSim online_testing/baseline_models/Unet_v4/training/layers.py (NVIDIA, Apache-2.0) ----

class Linear(torch.nn.Module):
    """
    A fully connected (dense) layer implementation. The layer's weights and biases can
    be initialized using custom initialization strategies like "kaiming_normal",
    and can be further scaled by factors `init_weight` and `init_bias`.

    Parameters
    ----------
    in_features : int
        Size of each input sample.
    out_features : int
        Size of each output sample.
    bias : bool, optional
        The biases of the layer. If set to `None`, the layer will not learn an additive
        bias. By default True.
    init_mode : str, optional (default="kaiming_normal")
        The mode/type of initialization to use for weights and biases. Supported modes
        are:
        - "xavier_uniform": Xavier (Glorot) uniform initialization.
        - "xavier_normal": Xavier (Glorot) normal initialization.
        - "kaiming_uniform": Kaiming (He) uniform initialization.
        - "kaiming_normal": Kaiming (He) normal initialization.
        By default "kaiming_normal".
    init_weight : float, optional
        A scaling factor to multiply with the initialized weights. By default 1.
    init_bias : float, optional
        A scaling factor to multiply with the initialized biases. By default 0.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = True,
        init_mode: str = "kaiming_normal",
        init_weight: int = 1,
        init_bias: int = 0,
    ):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        init_kwargs = dict(mode=init_mode, fan_in=in_features, fan_out=out_features)
        self.weight = torch.nn.Parameter(
            weight_init([out_features, in_features], **init_kwargs) * init_weight
        )
        self.bias = (
            torch.nn.Parameter(weight_init([out_features], **init_kwargs) * init_bias)
            if bias
            else None
        )

    def forward(self, x):
        x = x @ self.weight.to(dtype=x.dtype, device=x.device).t()
        if self.bias is not None:
            x = x.add_(self.bias.to(dtype=x.dtype, device=x.device))
        return x

class Conv1d(torch.nn.Module):
    """
    A custom 1D convolutional layer implementation with support for up-sampling,
    down-sampling, and custom weight and bias initializations. The layer's weights
    and biases canbe initialized using custom initialization strategies like
    "kaiming_normal", and can be further scaled by factors `init_weight` and
    `init_bias`.

    Parameters
    ----------
    in_channels : int
        Number of channels in the input image.
    out_channels : int
        Number of channels produced by the convolution.
    kernel : int
        Size of the convolving kernel.
    bias : bool, optional
        The biases of the layer. If set to `None`, the layer will not learn an
        additive bias. By default True.
    up : bool, optional
        Whether to perform up-sampling. By default False.
    down : bool, optional
        Whether to perform down-sampling. By default False.
    resample_filter : List[int], optional
        Filter to be used for resampling. By default [1, 1].
    fused_resample : bool, optional
        If True, performs fused up-sampling and convolution or fused down-sampling
        and convolution. By default False.
    init_mode : str, optional (default="kaiming_normal")
        init_mode : str, optional (default="kaiming_normal")
        The mode/type of initialization to use for weights and biases. Supported modes
        are:
        - "xavier_uniform": Xavier (Glorot) uniform initialization.
        - "xavier_normal": Xavier (Glorot) normal initialization.
        - "kaiming_uniform": Kaiming (He) uniform initialization.
        - "kaiming_normal": Kaiming (He) normal initialization.
        By default "kaiming_normal".
    init_weight : float, optional
        A scaling factor to multiply with the initialized weights. By default 1.0.
    init_bias : float, optional
        A scaling factor to multiply with the initialized biases. By default 0.0.
    """
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel: int,
        bias: bool = True,
        up: bool = False,
        down: bool = False,
        resample_filter: Optional[List[int]] = None,
        fused_resample: bool = False,
        init_mode: str = "kaiming_normal",
        init_weight: float = 1.0,
        init_bias: float = 0.0,
    ):
        if up and down:
            raise ValueError("Both 'up' and 'down' cannot be true at the same time.")

        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel = kernel
        resample_filter = resample_filter if resample_filter is not None else [1, 1] 
        self.up = up
        self.down = down
        self.fused_resample = fused_resample
        init_kwargs = dict(
            mode=init_mode,
            fan_in=in_channels * kernel,
            fan_out=out_channels * kernel,
        )
        self.weight = (
            torch.nn.Parameter(
                weight_init([out_channels, in_channels, kernel], **init_kwargs)
                * init_weight
            )
            if kernel
            else None
        )
        self.bias = (
            torch.nn.Parameter(weight_init([out_channels], **init_kwargs) * init_bias)
            if kernel and bias
            else None
        )
        # f = torch.as_tensor(resample_filter, dtype=torch.float32)
        # f = f.unsqueeze(0).unsqueeze(1) / f.sum()
        f = torch.tensor(resample_filter, dtype=torch.float32).unsqueeze(0).unsqueeze(1) / sum(resample_filter)
        self.register_buffer("resample_filter", f if up or down else None)

    def forward(self, x):
        w = self.weight.to(dtype=x.dtype, device=x.device) if self.weight is not None else None
        b = self.bias.to(dtype=x.dtype, device=x.device) if self.bias is not None else None

        # f = self.resample_filter if self.resample_filter is not None else torch.tensor([], dtype=x.dtype, device=x.device)
        # w_pad = w.shape[-1] // 2 if w is not None else 0
        # f_pad = (f.size(-1) - 1) // 2 if f.numel() > 0 else 0  # Check for empty tensor

        # Directly use self.resample_filter without creating an empty tensor
        f = self.resample_filter

        w_pad = w.shape[-1] // 2 if w is not None else 0
        # Adjust f_pad calculation based on whether f is None or not
        f_pad = (f.size(-1) - 1) // 2 if f is not None else 0  # Use f directly
        # Adjust convolution operations based on the existence of f
        if f is not None:

            if self.fused_resample and self.up and w is not None:
                x = torch.nn.functional.conv_transpose1d(
                    x,
                    f.repeat(self.in_channels, 1, 1) * 2,
                    groups=self.in_channels,
                    stride=2,
                    padding=max(f_pad - w_pad, 0),
                )
                x = torch.nn.functional.conv1d(x, w, padding=max(w_pad - f_pad, 0))
            elif self.fused_resample and self.down and w is not None:
                x = torch.nn.functional.conv1d(x, w, padding=w_pad + f_pad)
                x = torch.nn.functional.conv1d(
                    x,
                    f.repeat(self.out_channels, 1, 1),
                    groups=self.out_channels,
                    stride=2,
                )
            else:
                if self.up:
                    x = torch.nn.functional.conv_transpose1d(
                        x,
                        f.repeat(self.in_channels, 1, 1) * 2,
                        groups=self.in_channels,
                        stride=2,
                        padding=f_pad,
                    )
                if self.down:
                    x = torch.nn.functional.conv1d(
                        x,
                        f.repeat(self.in_channels, 1, 1),
                        groups=self.in_channels,
                        stride=2,
                        padding=f_pad,
                    )
                if w is not None:
                    x = torch.nn.functional.conv1d(x, w, padding=w_pad)

        else:            
            if w is not None:
                x = torch.nn.functional.conv1d(x, w, padding=w_pad)
        if b is not None:
            x = x.add_(b.reshape(1, -1, 1))
        return x

class GroupNorm(torch.nn.Module):
    """
    A custom Group Normalization layer implementation.

    Group Normalization (GN) divides the channels of the input tensor into groups and
    normalizes the features within each group independently. It does not require the
    batch size as in Batch Normalization, making itsuitable for batch sizes of any size
    or even for batch-free scenarios.

    Parameters
    ----------
    num_channels : int
        Number of channels in the input tensor.
    num_groups : int, optional
        Desired number of groups to divide the input channels, by default 32.
        This might be adjusted based on the `min_channels_per_group`.
    min_channels_per_group : int, optional
        Minimum channels required per group. This ensures that no group has fewer
        channels than this number. By default 4.
    eps : float, optional
        A small number added to the variance to prevent division by zero, by default
        1e-5.

    Notes
    -----
    If `num_channels` is not divisible by `num_groups`, the actual number of groups
    might be adjusted to satisfy the `min_channels_per_group` condition.
    """

    def __init__(
        self,
        num_channels: int,
        num_groups: int = 32,
        min_channels_per_group: int = 4,
        eps: float = 1e-5,
    ):
        super().__init__()
        self.num_groups = min(num_groups, num_channels // min_channels_per_group)
        self.eps = eps
        self.weight = torch.nn.Parameter(torch.ones(num_channels))
        self.bias = torch.nn.Parameter(torch.zeros(num_channels))

    def forward(self, x):
        x = torch.nn.functional.group_norm(
            x,
            num_groups=self.num_groups,
            weight=self.weight.to(dtype=x.dtype, device=x.device),
            bias=self.bias.to(dtype=x.dtype, device=x.device),
            eps=self.eps,
        )
        return x

class ScriptableAttentionOp(torch.nn.Module):
    def __init__(self):
        super(ScriptableAttentionOp, self).__init__()

    def forward(self, q, k):
        scale_factor = k.shape[1] ** 0.5
        k_scaled = k / scale_factor
        w = torch.einsum("ncq,nck->nqk", q.float(), k_scaled.float()).softmax(dim=2)
        return w.to(dtype=q.dtype)

class UNetBlock_noatten(torch.nn.Module):
    """
    Unified U-Net block with optional up/downsampling and self-attention. Represents
    the union of all features employed by the DDPM++, NCSN++, and ADM architectures.

    Parameters:
    -----------
    in_channels : int
        Number of input channels.
    out_channels : int
        Number of output channels.
    emb_channels : int
        Number of embedding channels.
    up : bool, optional
        If True, applies upsampling in the forward pass. By default False.
    down : bool, optional
        If True, applies downsampling in the forward pass. By default False.
    attention : bool, optional
        If True, enables the self-attention mechanism in the block. By default False.
    num_heads : int, optional
        Number of attention heads. If None, defaults to `out_channels // 64`.
    channels_per_head : int, optional
        Number of channels per attention head. By default 64.
    dropout : float, optional
        Dropout probability. By default 0.0.
    skip_scale : float, optional
        Scale factor applied to skip connections. By default 1.0.
    eps : float, optional
        Epsilon value used for normalization layers. By default 1e-5.
    resample_filter : List[int], optional
        Filter for resampling layers. By default [1, 1].
    resample_proj : bool, optional
        If True, resampling projection is enabled. By default False.
    adaptive_scale : bool, optional
        If True, uses adaptive scaling in the forward pass. By default True.
    init : dict, optional
        Initialization parameters for convolutional and linear layers.
    init_zero : dict, optional
        Initialization parameters with zero weights for certain layers. By default
        {'init_weight': 0}.
    init_attn : dict, optional
        Initialization parameters specific to attention mechanism layers.
        Defaults to 'init' if not provided.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        emb_channels: int = 0,
        up: bool = False,
        down: bool = False,
        attention: bool = False,
        num_heads: int = None,
        channels_per_head: int = 64,
        dropout: float = 0.0,
        skip_scale: float = 1.0,
        eps: float = 1e-5,
        resample_filter: List[int] = [1,1],
        resample_proj: bool = False,
        adaptive_scale: bool = False,
        init: Dict[str, Any] = dict(),
        init_zero: Dict[str, Any] = dict(init_weight=0),
        init_attn: Any = None,
    ):
        super().__init__()

        self.in_channels = in_channels
        self.out_channels = out_channels
        self.emb_channels = emb_channels
        self.num_heads = (
            0
            if not attention
            else num_heads
            if num_heads is not None
            else out_channels // channels_per_head
        )
        self.dropout = dropout
        self.skip_scale = skip_scale
        self.adaptive_scale = adaptive_scale

        self.norm0 = GroupNorm(num_channels=in_channels, eps=eps)
        self.conv0 = Conv1d(
            in_channels=in_channels,
            out_channels=out_channels,
            kernel=3,
            up=up,
            down=down,
            resample_filter=resample_filter,
            **init,
        )
        # self.affine = Linear(
        #     in_features=emb_channels,
        #     out_features=out_channels * (2 if adaptive_scale else 1),
        #     **init,
        # )
        self.norm1 = GroupNorm(num_channels=out_channels, eps=eps)
        self.conv1 = Conv1d(
            in_channels=out_channels, out_channels=out_channels, kernel=3, **init_zero
        )

        self.skip = None
        if out_channels != in_channels or up or down:
            kernel = 1 if resample_proj or out_channels != in_channels else 0
            self.skip = Conv1d(
                in_channels=in_channels,
                out_channels=out_channels,
                kernel=kernel,
                up=up,
                down=down,
                resample_filter=resample_filter,
                **init,
            )


    def forward(self, x):
        orig = x
        x = self.conv0(silu(self.norm0(x)))

        # params = self.affine(emb).unsqueeze(2).to(x.dtype)
        # if self.adaptive_scale:
        #     scale, shift = params.chunk(chunks=2, dim=1)
        #     x = silu(torch.addcmul(shift, self.norm1(x), scale + 1))
        # else:
        #     x = silu(self.norm1(x.add_(params)))

        x = self.norm1(x)
        x = self.conv1(
            torch.nn.functional.dropout(x, p=self.dropout, training=self.training)
        )
        x = x.add_(self.skip(orig) if self.skip is not None else orig)
        x = x * self.skip_scale
        return x

class UNetBlock_atten(torch.nn.Module):
    """
    Unified U-Net block with optional up/downsampling and self-attention. Represents
    the union of all features employed by the DDPM++, NCSN++, and ADM architectures.

    Parameters:
    -----------
    in_channels : int
        Number of input channels.
    out_channels : int
        Number of output channels.
    emb_channels : int
        Number of embedding channels.
    up : bool, optional
        If True, applies upsampling in the forward pass. By default False.
    down : bool, optional
        If True, applies downsampling in the forward pass. By default False.
    attention : bool, optional
        If True, enables the self-attention mechanism in the block. By default False.
    num_heads : int, optional
        Number of attention heads. If None, defaults to `out_channels // 64`.
    channels_per_head : int, optional
        Number of channels per attention head. By default 64.
    dropout : float, optional
        Dropout probability. By default 0.0.
    skip_scale : float, optional
        Scale factor applied to skip connections. By default 1.0.
    eps : float, optional
        Epsilon value used for normalization layers. By default 1e-5.
    resample_filter : List[int], optional
        Filter for resampling layers. By default [1, 1].
    resample_proj : bool, optional
        If True, resampling projection is enabled. By default False.
    adaptive_scale : bool, optional
        If True, uses adaptive scaling in the forward pass. By default True.
    init : dict, optional
        Initialization parameters for convolutional and linear layers.
    init_zero : dict, optional
        Initialization parameters with zero weights for certain layers. By default
        {'init_weight': 0}.
    init_attn : dict, optional
        Initialization parameters specific to attention mechanism layers.
        Defaults to 'init' if not provided.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        emb_channels: int = 0,
        up: bool = False,
        down: bool = False,
        num_heads: int = 1,
        channels_per_head: int = 64,
        dropout: float = 0.0,
        skip_scale: float = 1.0,
        eps: float = 1e-5,
        resample_filter: List[int] = [1,1],
        resample_proj: bool = False,
        adaptive_scale: bool = False,
        init: Dict[str, Any] = dict(),
        init_zero: Dict[str, Any] = dict(init_weight=0),
        init_attn: Any = None,
        attention: bool = True,
    ):
        super().__init__()

        self.in_channels = in_channels
        self.out_channels = out_channels
        self.emb_channels = emb_channels
        self.num_heads = (
            num_heads
            if num_heads is not None
            else out_channels // channels_per_head
        )
        self.dropout = dropout
        self.skip_scale = skip_scale
        self.adaptive_scale = adaptive_scale

        self.norm0 = GroupNorm(num_channels=in_channels, eps=eps)
        self.conv0 = Conv1d(
            in_channels=in_channels,
            out_channels=out_channels,
            kernel=3,
            up=up,
            down=down,
            resample_filter=resample_filter,
            **init,
        )
        # self.affine = Linear(
        #     in_features=emb_channels,
        #     out_features=out_channels * (2 if adaptive_scale else 1),
        #     **init,
        # )
        self.norm1 = GroupNorm(num_channels=out_channels, eps=eps)
        self.conv1 = Conv1d(
            in_channels=out_channels, out_channels=out_channels, kernel=3, **init_zero
        )

        self.skip = None
        if out_channels != in_channels or up or down:
            kernel = 1 if resample_proj or out_channels != in_channels else 0
            self.skip = Conv1d(
                in_channels=in_channels,
                out_channels=out_channels,
                kernel=kernel,
                up=up,
                down=down,
                resample_filter=resample_filter,
                **init,
            )

        if self.num_heads:
            self.norm2 = GroupNorm(num_channels=out_channels, eps=eps)
            self.qkv = Conv1d(
                in_channels=out_channels,
                out_channels=out_channels * 3,
                kernel=1,
                **(init_attn if init_attn is not None else init),
            )
            self.proj = Conv1d(
                in_channels=out_channels,
                out_channels=out_channels,
                kernel=1,
                **init_zero,
            )
        
        self.attentionop = ScriptableAttentionOp()

    def forward(self, x):
        orig = x
        x = self.conv0(silu(self.norm0(x)))

        # params = self.affine(emb).unsqueeze(2).to(x.dtype)
        # if self.adaptive_scale:
        #     scale, shift = params.chunk(chunks=2, dim=1)
        #     x = silu(torch.addcmul(shift, self.norm1(x), scale + 1))
        # else:
        #     x = silu(self.norm1(x.add_(params)))

        x = self.norm1(x)
        x = self.conv1(
            torch.nn.functional.dropout(x, p=self.dropout, training=self.training)
        )
        x = x.add_(self.skip(orig) if self.skip is not None else orig)
        x = x * self.skip_scale

        if self.num_heads:
            q, k, v = (
                self.qkv(self.norm2(x))
                .reshape(
                    x.shape[0] * self.num_heads, x.shape[1] // self.num_heads, 3, -1
                )
                .unbind(2)
            )
            w = self.attentionop(q, k)
            a = torch.einsum("nqk,nck->ncq", w, v)
            # x = self.proj(a.reshape(*x.shape)).add_(x)
            batch_size, channels, length = x.size()
            x = self.proj(a.reshape(batch_size, channels, length)).add_(x)
            x = x * self.skip_scale
        return x

# ---- verbatim: .../Unet_v4/training/climsim_unet.py ClimsimUnet (modulus.Module base -> torch.nn.Module, metadata dropped) ----

class ClimsimUnet(torch.nn.Module):
    def __init__(
            self, 
            num_vars_profile: int,
            num_vars_scalar: int, 
            num_vars_profile_out: int,
            num_vars_scalar_out: int, 
            seq_resolution: int = 64,
            label_dim: int = 0,
            augment_dim: int = 0,
            model_channels: int = 128,
            channel_mult: List[int] = [1, 2, 2, 2],
            channel_mult_emb: int = 4,
            num_blocks: int = 4,
            attn_resolutions: List[int] = [16],
            dropout: float = 0.10,
            label_dropout: float = 0.0,
            embedding_type: str = "positional",
            channel_mult_noise: int = 1,
            encoder_type: str = "standard",
            decoder_type: str = "standard",
            resample_filter: List[int] = [1, 1],
            n_model_levels: int = 60,
            # qinput_prune=False, 
            output_prune=False, 
            strato_lev=12,
            loc_embedding: bool = False,
            skip_conv: bool = False,
            prev_2d: bool = False
            ):
        
        super().__init__()
        # check if hidden_dims is a list of hidden_dims
        self.num_vars_profile = num_vars_profile
        self.num_vars_scalar = num_vars_scalar
        self.num_vars_profile_out = num_vars_profile_out
        self.num_vars_scalar_out = num_vars_scalar_out
        self.model_channels = model_channels

        self.in_channels = num_vars_profile + num_vars_scalar + 7 # +(8-1)=7 for the location embedding
        self.out_channels = num_vars_profile_out + num_vars_scalar_out
        # print('1: out_channels', self.out_channels)

        # valid_encoder_types = ["standard", "skip", "residual"]
        valid_encoder_types = ["standard"]
        if encoder_type not in valid_encoder_types:
            raise ValueError(
                f"Invalid encoder_type: {encoder_type}. Must be one of {valid_encoder_types}."
            )

        # valid_decoder_types = ["standard", "skip"]
        valid_decoder_types = ["standard"]
        if decoder_type not in valid_decoder_types:
            raise ValueError(
                f"Invalid decoder_type: {decoder_type}. Must be one of {valid_decoder_types}."
            )

        self.label_dropout = label_dropout
        self.embedding_type = embedding_type

        self.seq_resolution = seq_resolution
        self.label_dim = label_dim
        self.augment_dim = augment_dim
        self.model_channels = model_channels
        self.channel_mult = channel_mult
        self.channel_mult_emb = channel_mult_emb
        self.num_blocks = num_blocks
        self.attn_resolutions = attn_resolutions
        self.dropout = dropout
        self.channel_mult_noise = channel_mult_noise
        self.encoder_type = encoder_type
        self.decoder_type = decoder_type
        self.resample_filter = resample_filter
        self.n_model_levels = n_model_levels
        self.input_padding = (seq_resolution-n_model_levels,0)
        # self.qinput_prune=qinput_prune
        self.output_prune=output_prune
        self.strato_lev=strato_lev
        self.loc_embedding = loc_embedding
        self.skip_conv = skip_conv
        self.prev_2d = prev_2d

        # emb_channels = model_channels * channel_mult_emb
        # self.emb_channels = emb_channels
        # noise_channels = model_channels * channel_mult_noise
        init = dict(init_mode="xavier_uniform")
        init_zero = dict(init_mode="xavier_uniform", init_weight=1e-5)
        init_attn = dict(init_mode="xavier_uniform", init_weight=0.2**0.5)
        block_kwargs = dict(
            # emb_channels=emb_channels,
            num_heads=1,
            dropout=dropout,
            skip_scale=0.5**0.5,
            eps=1e-6,
            resample_filter=resample_filter,
            resample_proj=True,
            adaptive_scale=False,
            init=init,
            init_zero=init_zero,
            init_attn=init_attn,
        )


        # Encoder.
        self.enc = torch.nn.ModuleDict()
        cout = self.in_channels
        caux = self.in_channels
        for level, mult in enumerate(channel_mult):
            res = seq_resolution >> level
            if level == 0:
                cin = cout
                cout = model_channels
                # comment out the first conv layer that supposed to be the input embedding
                # because we will have the input embedding manusally for profile vars and scalar vars
                self.enc[f"{res}_conv"] = Conv1d(
                    in_channels=cin, out_channels=cout, kernel=3, **init
                )
            else:
                self.enc[f"{res}_down"] = UNetBlock_noatten(
                    in_channels=cout, out_channels=cout, down=True, **block_kwargs
                )
                if encoder_type == "skip":
                    self.enc[f"{res}_aux_down"] = Conv1d(
                        in_channels=caux,
                        out_channels=caux,
                        kernel=0,
                        down=True,
                        resample_filter=resample_filter,
                    )
                    self.enc[f"{res}_aux_skip"] = Conv1d(
                        in_channels=caux, out_channels=cout, kernel=1, **init
                    )
                if encoder_type == "residual":
                    self.enc[f"{res}_aux_residual"] = Conv1d(
                        in_channels=caux,
                        out_channels=cout,
                        kernel=3,
                        down=True,
                        resample_filter=resample_filter,
                        fused_resample=True,
                        **init,
                    )
                    caux = cout
            for idx in range(num_blocks):
                cin = cout
                cout = model_channels * mult
                attn = res in attn_resolutions
                if attn:
                    self.enc[f"{res}_block{idx}"] = UNetBlock_atten(
                        in_channels=cin, 
                        out_channels=cout, 
                        emb_channels=0,
                        up=False,
                        down=False,
                        channels_per_head=64,
                        **block_kwargs
                    )
                else:
                    self.enc[f"{res}_block{idx}"] = UNetBlock_noatten(
                        in_channels=cin, 
                        out_channels=cout, 
                        attention=attn,
                        emb_channels=0,
                        up=False,
                        down=False,
                        channels_per_head=64,
                        **block_kwargs
                    )
        skips = [
            block.out_channels for name, block in self.enc.items() if "aux" not in name
        ]

        self.skip_conv_layer = [] #torch.nn.ModuleList()
        # for each skip connection, add a 1x1 conv layer initialized as identity connection, with an option to train the weight
        for idx, skip in enumerate(skips):
            conv = Conv1d(in_channels=skip, out_channels=skip, kernel=1)
            torch.nn.init.dirac_(conv.weight)
            torch.nn.init.zeros_(conv.bias)
            if not self.skip_conv:
                conv.weight.requires_grad = False
                conv.bias.requires_grad = False
            self.skip_conv_layer.append(conv)
        self.skip_conv_layer = torch.nn.ModuleList(self.skip_conv_layer)
            # XX doulbe check if the above is correct

        # Decoder.
        self.dec = torch.nn.ModuleDict()
        self.dec_aux_norm = torch.nn.ModuleDict()
        self.dec_aux_conv = torch.nn.ModuleDict()
        for level, mult in reversed(list(enumerate(channel_mult))):
            res = seq_resolution >> level
            if level == len(channel_mult) - 1:
                self.dec[f"{res}_in0"] = UNetBlock_atten(
                    in_channels=cout, out_channels=cout, attention=True, **block_kwargs
                )
                self.dec[f"{res}_in1"] = UNetBlock_noatten(
                    in_channels=cout, out_channels=cout, **block_kwargs
                )
            else:
                self.dec[f"{res}_up"] = UNetBlock_noatten(
                    in_channels=cout, out_channels=cout, up=True, **block_kwargs
                )
            for idx in range(num_blocks + 1):
                cin = cout + skips.pop()
                cout = model_channels * mult
                attn = idx == num_blocks and res in attn_resolutions
                if attn:
                    self.dec[f"{res}_block{idx}"] = UNetBlock_atten(
                        in_channels=cin, out_channels=cout, attention=attn, **block_kwargs
                    )
                else:
                    self.dec[f"{res}_block{idx}"] = UNetBlock_noatten(
                        in_channels=cin, out_channels=cout, attention=attn, **block_kwargs
                    )
            if decoder_type == "skip" or level == 0:
                # if decoder_type == "skip" and level < len(channel_mult) - 1:
                #     self.dec[f"{res}_aux_up"] = Conv1d(
                #         in_channels=out_channels,
                #         out_channels=out_channels,
                #         kernel=0,
                #         up=True,
                #         resample_filter=resample_filter,
                #     )
                self.dec_aux_norm[f"{res}_aux_norm"] = GroupNorm(
                    num_channels=cout, eps=1e-6
                )
                ## comment out the last conv layer that supposed to recover the output channels
                ## we will manually recover the output channels
                self.dec_aux_conv[f"{res}_aux_conv"] = Conv1d(
                    in_channels=cout, out_channels=self.out_channels, kernel=3, **init_zero
                )

        # create a 385x8 trainable weight embedding for the input
        self.emb_loc = torch.nn.Parameter(torch.randn(385, 8), requires_grad=True)
                       
    def forward(self, x):
        """
        x: (batch, num_vars_profile*levels+num_vars_scalar)
        # x_profile: (batch, num_vars_profile, levels)
        # x_scalar: (batch, num_vars_scalar)
        """

        # if self.qinput_prune:
        #     x = x.clone()  # Clone the tensor to ensure you're not modifying the original tensor in-place
        #     x[:, 60:60+self.strato_lev] = x[:, 60:60+self.strato_lev].clone().zero_()  # Set stratosphere q1 to 0
        #     x[:, 120:120+self.strato_lev] = x[:, 120:120+self.strato_lev].clone().zero_()  # Set stratosphere q2 to 0
        #     x[:, 180:180+self.strato_lev] = x[:, 180:180+self.strato_lev].clone().zero_()  # Set stratosphere q3 to 0

        if not self.prev_2d:
            x = x.clone()
            x[:,-8:-3] = x[:,-8:-3].clone().zero_()

        # split x into x_profile and x_scalar
        x_profile = x[:,:self.num_vars_profile*self.n_model_levels]
        x_scalar = x[:,self.num_vars_profile*self.n_model_levels:-1]
        x_loc = x[:,-1] # location index

        # right now x_loc is only 1-384, use 0 to represent not using position embedding
        if not self.loc_embedding:
            x_loc[:] = 0.0*x_loc[:]
        #convert x_loc to embedding, first use one-hot encoding to convert x_loc to (batch, 385)
        # convert x_loc to one-hot encoding
        x_loc = torch.nn.functional.one_hot(x_loc.to(torch.int64), num_classes=385)
        # convert x_loc from int to float
        x_loc = x_loc.to(torch.float32)
        # convert x_loc to embedding
        x_loc = torch.matmul(x_loc, self.emb_loc) # (batch, 8)

        # print(x_profile.shape, x_scalar.shape, x_loc.shape)

        # reshape x_profile to (batch, num_vars_profile, levels)
        x_profile = x_profile.reshape(-1, self.num_vars_profile, self.n_model_levels)
        # broadcast x_scalar to (batch, num_vars_scalar, levels)
        x_scalar = x_scalar.unsqueeze(2).expand(-1, -1, self.n_model_levels)

        #concatenate x_profile, x_scalar, x_loc to (batch, num_vars_profile+num_vars_scalar+8, levels)
        x = torch.cat((x_profile, x_scalar, x_loc.unsqueeze(2).expand(-1, -1, self.n_model_levels)), dim=1)
        # print('2:', x.shape)
        # x = torch.cat((x_profile, x_scalar), dim=1)
        
        x = torch.nn.functional.pad(x, self.input_padding, "constant", 0.0)
        # print('3:', x.shape)
        # pass the concatenated tensor through the Unet

        # Encoder.
        skips = []
        aux = x
        for name, block in self.enc.items():
            if "aux_down" in name:
                aux = block(aux)
            elif "aux_skip" in name:
                x = skips[-1] = x + block(aux)
            elif "aux_residual" in name:
                x = skips[-1] = aux = (x + block(aux)) / 2**0.5
            else:
                # x = block(x, emb) if isinstance(block, UNetBlock) else block(x)
                x = block(x)
                skips.append(x)

        new_skips = []
        # for x_tmp, conv_tmp in zip(skips, self.skip_conv_layer):
        #     x_tmp = conv_tmp(x_tmp)
        #     new_skips.append(x_tmp)
        for idx, conv_tmp in enumerate(self.skip_conv_layer):
            x_tmp = conv_tmp(skips[idx])
            new_skips.append(x_tmp)

        aux = None
        tmp = None
        for name, block in self.dec.items():
#             print(name)
            # if "aux" not in name:
            if x.shape[1] != block.in_channels:
                # skip_ind = len(skips) - 1
                # skip_conv = self.skip_conv_layer[skip_ind]
                x = torch.cat([x, new_skips.pop()], dim=1)
            # x = block(x, emb)
            x = block(x)
            # else:
            #     # if "aux_up" in name:
            #     #     aux = block(aux)
            #     if "aux_conv" in name:
            #         tmp = block(silu(tmp))
            #         aux = tmp if aux is None else tmp + aux
            #     elif "aux_norm" in name:
            #         tmp = block(x)
        for name, block in self.dec_aux_norm.items():
            tmp = block(x)
        for name, block in self.dec_aux_conv.items():
            tmp = block(silu(tmp))
            aux = tmp if aux is None else tmp + aux

        # here x should be (batch, output_channels, seq_resolution)
        # remember that self.input_padding = (seq_resolution-n_model_levels,0)
        x = aux
        # print('7:', x.shape)
        if self.input_padding[1]==0:
            y_profile = x[:,:self.num_vars_profile_out,self.input_padding[0]:]
            y_scalar = x[:,self.num_vars_profile_out:,self.input_padding[0]:]
        else:
            y_profile = x[:,:self.num_vars_profile_out,self.input_padding[0]:-self.input_padding[1]]
            y_scalar = x[:,self.num_vars_profile_out:,self.input_padding[0]:-self.input_padding[1]]
        #take relu on y_scalar
        y_scalar = torch.nn.functional.relu(y_scalar)
        #reshape y_profile to (batch, num_vars_profile_out*levels)
        y_profile = y_profile.reshape(-1, self.num_vars_profile_out*self.n_model_levels)

        #average y_scalar for the lev dimension to (batch, num_vars_scalar_out)
        y_scalar = y_scalar.mean(dim=2)
        # print('7.5:', y_profile.shape, y_scalar.shape)

        #concatenate y_profile and y_scalar to (batch, num_vars_profile_out*levels+num_vars_scalar_out)
        y = torch.cat((y_profile, y_scalar), dim=1)

        if self.output_prune:
            y = y.clone()
            y[:, 60:60+self.strato_lev] = y[:, 60:60+self.strato_lev].clone().zero_()
            y[:, 120:120+self.strato_lev] = y[:, 120:120+self.strato_lev].clone().zero_()
            y[:, 180:180+self.strato_lev] = y[:, 180:180+self.strato_lev].clone().zero_()
            y[:, 240:240+self.strato_lev] = y[:, 240:240+self.strato_lev].clone().zero_()
            y[:, 300:300+self.strato_lev] = y[:, 300:300+self.strato_lev].clone().zero_()

        return y

# ---- adapter (this task) ----

class Custom(nn.Module):
    """Hu et al. 2024 expanded-input ClimsimUnet, with the reference data pipeline.

    The task hands normalised V4 inputs x = clip((x_raw - inp_mean) / inp_range, +-10)
    (input_set 'v4' = ClimSim's v4 variables without clat / slat / icol). forward()
    inverts that map and applies the reference dataset transform of
    Unet_v4/training/climsim_datapip_h5.py __getitem__ (cloud 1 - exp(-lambda q),
    (x - input_sub) / input_div from the released v4 per-level files, nan/inf -> 0,
    qinput_prune of the top 15 cloud levels, rh clip to [0, 1.2]); location channels
    (clat, slat) are fed as normalised zeros and icol as 0 (location embedding off),
    i.e. those channels are absent. The network predicts in the reference output space
    y_ref = y_raw * out_scale (output_prune: top 12 levels of dq1/dq2/dq3/du/dv = 0);
    forward() returns the task's normalised outputs (y_raw - out_mean) / out_std.
    loss() is the reference criterion nn.SmoothL1Loss() (= Huber, delta 1) in the
    reference space against the reference (pruned) targets."""

    STRATO_LEV = 15       # qinput_prune levels (cfg.strato_lev)
    STRATO_LEV_OUT = 12   # output_prune levels (cfg.strato_lev_out)
    REF_INPUTS = ['state_t', 'state_rh', 'state_q0002', 'state_q0003', 'state_u', 'state_v',
                  'state_t_dyn', 'state_q0_dyn', 'state_u_dyn',
                  'tm_state_t_dyn', 'tm_state_q0_dyn', 'tm_state_u_dyn',
                  'state_t_prvphy', 'state_q0001_prvphy', 'state_q0002_prvphy',
                  'state_q0003_prvphy', 'state_u_prvphy',
                  'tm_state_t_prvphy', 'tm_state_q0001_prvphy', 'tm_state_q0002_prvphy',
                  'tm_state_q0003_prvphy', 'tm_state_u_prvphy',
                  'pbuf_ozone', 'pbuf_CH4', 'pbuf_N2O',
                  'state_ps', 'pbuf_SOLIN', 'pbuf_LHFLX', 'pbuf_SHFLX', 'pbuf_TAUX', 'pbuf_TAUY',
                  'pbuf_COSZRS', 'cam_in_ALDIF', 'cam_in_ALDIR', 'cam_in_ASDIF', 'cam_in_ASDIR',
                  'cam_in_LWUP', 'cam_in_ICEFRAC', 'cam_in_LANDFRAC', 'cam_in_OCNFRAC',
                  'cam_in_SNOWHICE', 'cam_in_SNOWHLAND',
                  'tm_state_ps', 'tm_pbuf_SOLIN', 'tm_pbuf_LHFLX', 'tm_pbuf_SHFLX',
                  'tm_pbuf_COSZRS', 'clat', 'slat', 'icol']          # data_utils.v4_inputs
    REF_OUTPUTS = ['ptend_t', 'ptend_q0001', 'ptend_q0002', 'ptend_q0003', 'ptend_u', 'ptend_v',
                   'cam_out_NETSW', 'cam_out_FLWDS', 'cam_out_PRECSC', 'cam_out_PRECC',
                   'cam_out_SOLS', 'cam_out_SOLL', 'cam_out_SOLSD', 'cam_out_SOLLD']

    def __init__(self, input_dim, output_dim, info=None):
        super().__init__()
        import xarray as xr
        assert info is not None and info['input_set'] == 'v4', "needs CONFIG_OVERRIDES input_set 'v4'"
        names = [v for v, _, _ in info['input_layout']]
        assert names == self.REF_INPUTS[:-3], names
        assert input_dim == 25 * 60 + 22 and output_dim == 368
        norm = self.normalizations_dir()
        mean = xr.open_dataset(os.path.join(norm, 'inputs', 'input_mean_v4_pervar.nc'))
        mx = xr.open_dataset(os.path.join(norm, 'inputs', 'input_max_v4_pervar.nc'))
        mn = xr.open_dataset(os.path.join(norm, 'inputs', 'input_min_v4_pervar.nc'))
        osc = xr.open_dataset(os.path.join(norm, 'outputs', 'output_scale_std_lowerthred_v5.nc'))
        sub, div = [], []                                   # data_utils.save_norm
        for v in self.REF_INPUTS:
            m, d = np.atleast_1d(mean[v].values), np.atleast_1d(mx[v].values - mn[v].values)
            sub.extend(m.tolist()); div.extend(d.tolist())
        scale = []
        for v in self.REF_OUTPUTS:
            scale.extend(np.atleast_1d(osc[v].values).tolist())
        lbd_qc = np.loadtxt(os.path.join(norm, 'inputs', 'qc_exp_lambda_large.txt'), delimiter=',')
        lbd_qi = np.loadtxt(os.path.join(norm, 'inputs', 'qi_exp_lambda_large.txt'), delimiter=',')
        f64 = lambda a: torch.tensor(np.asarray(a, dtype=np.float64))
        self.register_buffer('task_inp_mean', f64(info['inp_mean']), persistent=False)
        self.register_buffer('task_inp_range', f64(info['inp_range']), persistent=False)
        self.register_buffer('task_out_mean', f64(info['out_mean']), persistent=False)
        self.register_buffer('task_out_std', f64(info['out_std']), persistent=False)
        self.register_buffer('ref_sub', f64(sub), persistent=False)
        self.register_buffer('ref_div', f64(div), persistent=False)
        self.register_buffer('ref_scale', f64(scale), persistent=False)
        self.register_buffer('lbd_qc', f64(lbd_qc), persistent=False)
        self.register_buffer('lbd_qi', f64(lbd_qi), persistent=False)
        prune = torch.zeros(368, dtype=torch.bool)
        for k in (1, 2, 3, 4, 5):                           # dq1, dq2, dq3, du, dv
            prune[60 * k:60 * k + self.STRATO_LEV_OUT] = True
        self.register_buffer('out_prune', prune, persistent=False)
        # Hu et al. 2024 expanded U-Net, first Huber model (slurm/
        # v4plus_unet_nonaggressive_cliprh_huber.sbatch): 128 channels, 2 blocks per
        # level, attention only in the bottleneck block, no dropout, output_prune.
        self.net = ClimsimUnet(
            num_vars_profile=25, num_vars_scalar=25, num_vars_profile_out=6,
            num_vars_scalar_out=8, seq_resolution=64, model_channels=128,
            channel_mult=[1, 2, 2, 2], num_blocks=2, attn_resolutions=[0], dropout=0.0,
            output_prune=True, strato_lev=self.STRATO_LEV_OUT, loc_embedding=False,
            skip_conv=False, prev_2d=False)
        self._scaler = None

    @staticmethod
    def normalizations_dir():
        """The ClimSim package's released normalisation files (next to this file in the
        workspace, or on the path)."""
        import sys
        for d in [os.path.dirname(os.path.abspath(__file__))] + sys.path:
            cand = os.path.join(d or '.', 'preprocessing', 'normalizations')
            if os.path.isfile(os.path.join(cand, 'inputs', 'input_mean_v4_pervar.nc')):
                return cand
        raise FileNotFoundError('ClimSim preprocessing/normalizations not found')

    def reference_inputs(self, x):
        """Task-normalised inputs -> the reference network input (float32)."""
        raw = x.double() * self.task_inp_range + self.task_inp_mean
        loc = raw.new_zeros(raw.shape[0], 3)
        r = torch.cat([raw, loc], dim=1)
        r[:, 120:180] = 1 - torch.exp(-r[:, 120:180] * self.lbd_qc)
        r[:, 180:240] = 1 - torch.exp(-r[:, 180:240] * self.lbd_qi)
        r = (r - self.ref_sub) / self.ref_div
        r = torch.nan_to_num(r, nan=0.0, posinf=0.0, neginf=0.0)
        r[:, -3:] = 0.0                                     # clat, slat, icol: no location
        r[:, 120:120 + self.STRATO_LEV] = 0                 # qinput_prune
        r[:, 180:180 + self.STRATO_LEV] = 0
        r[:, 60:120] = r[:, 60:120].clamp(0, 1.2)           # input_clip, rh only
        return r.float()

    def forward(self, x):
        y_ref = self.net(self.reference_inputs(x)).float()
        return ((y_ref.double() / self.ref_scale - self.task_out_mean) / self.task_out_std).float()

    def reference_targets(self, y):
        t = (y.double() * self.task_out_std + self.task_out_mean) * self.ref_scale
        t[:, self.out_prune] = 0                            # output_prune on the targets
        return t.float()

    def loss(self, pred, target):
        p = ((pred.double() * self.task_out_std + self.task_out_mean) * self.ref_scale).float()
        return F.smooth_l1_loss(p, self.reference_targets(target))

    def configure_optimizers(self, steps_per_epoch, num_epochs):
        # Adam lr 1e-4, StepLR(step_size=3 epochs, gamma=0.5) (paper App. B / sbatch)
        opt = torch.optim.Adam(self.parameters(), lr=1e-4)
        return {'optimizer': opt, 'interval': 'epoch',
                'scheduler': torch.optim.lr_scheduler.StepLR(opt, step_size=3, gamma=0.5)}

    def training_step(self, x, y, optimizer, step):
        # modulus StaticCaptureTraining: zero_grad(set_to_none), fp16 autocast forward +
        # loss, GradScaler backward / step / update; no gradient clipping (clip_grad False).
        optimizer.zero_grad(set_to_none=True)
        if x.is_cuda:
            if self._scaler is None:
                self._scaler = torch.cuda.amp.GradScaler()
            with torch.autocast('cuda', dtype=torch.float16):
                loss = self.loss(self(x), y)
            self._scaler.scale(loss).backward()
            self._scaler.step(optimizer)
            self._scaler.update()
        else:
            loss = self.loss(self(x), y)
            loss.backward()
            optimizer.step()
        return loss.detach()

'''

OPS = [
    # the CONFIG_OVERRIDES op first: ops apply in order and the class op changes the line count
    {"op": "replace", "file": _FILE, "start_line": 183, "end_line": 185,
     "content": "    # CONFIG_OVERRIDES: override training settings for your method. Keys:\n"
                "    # learning_rate, weight_decay, patience, batch_size, input_set.\n"
                "    CONFIG_OVERRIDES = {'input_set': 'v4', 'batch_size': 4096}\n"},
    {"op": "replace", "file": _FILE, "start_line": 86, "end_line": 118,
     "content": _CONTENT},
]
