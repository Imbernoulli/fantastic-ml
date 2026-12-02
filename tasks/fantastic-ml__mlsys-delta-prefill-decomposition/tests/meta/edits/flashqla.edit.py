"""flashqla: FlashQLA TileLang GDN prefill (Hopper path)"""

OPS = [
    {"op": "replace", "file": "fla-prefill/prefill_kernels/__init__.py", "start_line": 1, "end_line": 68, "content": r'''"""Prefill kernels for chunked delta-rule attention: GDN and KDA.

flashqla: Qwen Team, Alibaba, 2026; github.com/QwenLM/FlashQLA,
blog qwen.ai/blog?id=flashqla.







The benchmark calls gdn_prefill(q, k, v, state, A_log, a, dt_bias, b,
cu_seqlens, scale) and kda_prefill(q, k, v, state, A_log, g, dt_bias, b,
cu_seqlens, scale); both return (output, new_state) with the state in k-last
layout.  See the starter for the full operator definitions.
"""
import torch

from fla.ops.kda import chunk_kda

from .flashqla import chunk_gated_delta_rule_fwd
from .flashqla.ops.gated_delta_rule.qla_chunk import CHUNK_SIZE, build_cp_context
from .gdn_gate import gdn_gate

KDA_LOWER_BOUND = -5.0


@torch.no_grad()
def gdn_prefill(q, k, v, state, A_log, a, dt_bias, b, cu_seqlens, scale):
    # Build a CP context from the batch layout once per cu_seqlens tensor.
    # Cache the varlen metadata on that tensor.
    #
    #
    ctx = getattr(cu_seqlens, "_prefill_qla_cp_context", None)
    if ctx is None:
        ctx = build_cp_context(cu_seqlens, enable_intra=True, num_v_heads=v.shape[1],
                               chunk_size=CHUNK_SIZE, is_train=False)
        cu_seqlens._prefill_qla_cp_context = ctx
    g, beta = gdn_gate(a, b, A_log, dt_bias)
    _, _, o, _, s, _ = chunk_gated_delta_rule_fwd(
        q.unsqueeze(0), k.unsqueeze(0), v.unsqueeze(0), g.unsqueeze(0), beta.unsqueeze(0),
        scale=scale, initial_state=state, cu_seqlens=cu_seqlens, output_final_state=True,
        output_h=False, state_v_first=True, cp_context=ctx)
    return o.squeeze(0), s


@torch.no_grad()
def kda_prefill(q, k, v, state, A_log, g, dt_bias, b, cu_seqlens, scale):
    #
    o, s = chunk_kda(
        q.unsqueeze(0), k.unsqueeze(0), v.unsqueeze(0), g.unsqueeze(0), b.unsqueeze(0),
        scale=scale, initial_state=state, output_final_state=True,
        use_qk_l2norm_in_kernel=True, use_gate_in_kernel=True, use_beta_sigmoid_in_kernel=True,
        safe_gate=True, lower_bound=KDA_LOWER_BOUND, A_log=A_log, dt_bias=dt_bias.reshape(-1),
        state_v_first=True, cu_seqlens=cu_seqlens)
    return o.squeeze(0), s
'''},
    {"op": "create", "file": "fla-prefill/prefill_kernels/flashqla/__init__.py", "content": r'''# Ported from flash_qla/__init__.py
#
# Verbatim except for package-relative import paths.  Two modules are renamed
# so that no file is named like a standard-library module: upstream
# ops/gated_delta_rule/chunk/ is ops/gated_delta_rule/qla_chunk/ and
# utils/math.py is utils/qla_math.py.
# Copyright (c) 2026 The Qwen team, Alibaba Group.
# Licensed under The MIT License [see LICENSE for details]

__version__ = "0.1.3"

from prefill_kernels.flashqla.ops.gated_delta_rule.qla_chunk import (
    chunk_gated_delta_rule_fwd,
    chunk_gated_delta_rule_bwd,
    chunk_gated_delta_rule,
)

__all__ = [
    "chunk_gated_delta_rule_fwd",
    "chunk_gated_delta_rule_bwd",
    "chunk_gated_delta_rule",
]
'''},
    {"op": "create", "file": "fla-prefill/prefill_kernels/flashqla/ops/__init__.py", "content": r'''# Ported from flash_qla/ops/__init__.py
#
# Verbatim except for package-relative import paths.
# Copyright (c) 2026 The Qwen team, Alibaba Group.
# Licensed under The MIT License [see LICENSE for details]

from .gated_delta_rule import chunk_gated_delta_rule


__all__ = ["chunk_gated_delta_rule"]
'''},
    {"op": "create", "file": "fla-prefill/prefill_kernels/flashqla/ops/gated_delta_rule/__init__.py", "content": r'''# Ported from flash_qla/ops/gated_delta_rule/__init__.py
#
# Verbatim except for package-relative import paths.
# Copyright (c) 2026 The Qwen team, Alibaba Group.
# Licensed under The MIT License [see LICENSE for details]

from prefill_kernels.flashqla.ops.gated_delta_rule.qla_chunk import (
    chunk_gated_delta_rule_fwd,
    chunk_gated_delta_rule_bwd,
    chunk_gated_delta_rule,
)

__all__ = [
    "chunk_gated_delta_rule_fwd",
    "chunk_gated_delta_rule_bwd",
    "chunk_gated_delta_rule",
]
'''},
    {"op": "create", "file": "fla-prefill/prefill_kernels/flashqla/ops/gated_delta_rule/qla_chunk/__init__.py", "content": r'''# Ported from flash_qla/ops/gated_delta_rule/chunk/__init__.py
#
# Verbatim except for package-relative import paths.
# Copyright (c) 2026 The Qwen team, Alibaba Group.
# Licensed under The MIT License [see LICENSE for details]

import torch
import tilelang

from prefill_kernels.flashqla.utils import l2norm_fwd, l2norm_bwd, prepare_chunk_offsets
from prefill_kernels.flashqla.ops.utils import chunk_local_cumsum, group_reduce_vector

# `aggregate_card_state` is only needed by combined inter+intra CP. It relies on the
# `store_inter_h` / `compute_m` modes of `tilelang_correct_h0`, which exist in the
# SM90/SM100/SM103 kernels; where it is `None` (e.g. SM120), pure inter and pure intra
# still work and `cp_preprocess_fwd/bwd` reject inter+intra with an explicit error.
if tilelang.contrib.nvcc.get_target_compute_version() == "9.0":
    from .hopper import fused_gdr_fwd, fused_gdr_bwd, fused_gdr_h, kkt_solve
    from .hopper import get_warmup_chunks, get_warmup_chunks_bidi, correct_initial_states, correct_terminal_states, aggregate_card_state
    from .hopper.cp_bwd import fused_gdr_dh_ws as fused_gdr_dh
    CHUNK_SIZE = 64
elif tilelang.contrib.nvcc.get_target_compute_version() in ["10.0", "10.3"]:
    from .blackwell import fused_gdr_fwd, fused_gdr_bwd, fused_gdr_h, kkt_solve
    from .blackwell import get_warmup_chunks, get_warmup_chunks_bidi, correct_initial_states, correct_terminal_states, aggregate_card_state
    from .blackwell.cp_bwd import fused_gdr_dh_ws as fused_gdr_dh
    CHUNK_SIZE = 64
elif tilelang.contrib.nvcc.get_target_compute_version() in ["12.0", "12.1"]:
    from .blackwell_sm120 import fused_gdr_fwd, fused_gdr_bwd, fused_gdr_h, kkt_solve
    from .blackwell_sm120 import get_warmup_chunks, get_warmup_chunks_bidi, correct_initial_states, correct_terminal_states, aggregate_card_state
    from .blackwell_sm120.cp_bwd import fused_gdr_dh_ws as fused_gdr_dh
    CHUNK_SIZE = 32
else:
    raise ValueError(f"FlashQLA now support sm90, sm100, sm103, sm120 and sm121 only. Found compute version: {tilelang.contrib.nvcc.get_target_compute_version()}")
from .cp import (
    build_cp_context, cp_preprocess_fwd, cp_preprocess_bwd, FlashQLACPContext,
    _create_cu_seqlens,
)

from prefill_kernels.flashqla.utils import input_guard


def _auto_intra_cp_context(k, v, cu_seqlens, chunk_size, auto_cp, is_train,
                           force_intra_cp=False):
    """Interpret the raw input and build an intra-CP context via build_cp_context.
    Intra needs the flattened varlen (batch-1) layout: a dense [B>1, T] input can't
    use it, and a dense [1, T] input gets a cu_seqlens synthesized.

    Never forwards `g`: the decision has to come out the same in a step's forward and
    backward, and the backward only ever holds the chunk-local cumsum, not the raw
    per-token gate. The gate-aware decision is opt-in through build_cp_context(g=...).
    """
    enable_intra = auto_cp and k.shape[0] == 1
    cu = cu_seqlens
    if enable_intra and cu is None:
        cu = _create_cu_seqlens(k.shape[0], k.shape[1], k.device.index)
    return build_cp_context(
        cu, enable_intra=enable_intra, num_v_heads=v.shape[2],
        chunk_size=chunk_size, is_train=is_train,
        force_intra_cp=force_intra_cp,
    )


def chunk_gated_delta_rule_fwd(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    scale: float | None = None,
    initial_state: torch.Tensor | None = None,
    cu_seqlens: torch.LongTensor | None = None,
    output_final_state: bool = True,
    output_h: bool = False,
    auto_cp: bool = True,
    state_v_first: bool = False,
    enable_fwd_cp_cache: bool = False,
    cp_context: FlashQLACPContext | None = None,
    is_train: bool | None = None,
):
    if is_train is None:
        is_train = bool(enable_fwd_cp_cache)

    if cp_context is None:
        cp_context = _auto_intra_cp_context(
            k, v, cu_seqlens, CHUNK_SIZE, auto_cp, is_train,
        )

    g = chunk_local_cumsum(
        g=g,
        cu_seqlens=cp_context.cu_seqlens,
        chunk_size=CHUNK_SIZE,
    )
    A = kkt_solve(
        k=k,
        b=beta,
        cu_seqlens=cp_context.cu_seqlens,
        chunk_size=CHUNK_SIZE,
    )
    initial_state, cp_cache = cp_preprocess_fwd(
        cp_context, k=k, v=v, a=A, g=g, beta=beta,
        initial_state=initial_state,
        state_v_first=state_v_first,
        enable_fwd_cp_cache=enable_fwd_cp_cache,
    )
    # Both standalone intra and combined inter+intra run the main kernel over the
    # local intra-chunk partition; inter (and degenerate inter+intra) use the raw
    # local cu_seqlens.
    use_intra_layout = cp_context.is_intra
    o, h, final_state = fused_gdr_fwd(
        q=q,
        k=k,
        v=v,
        a=A,
        g=g,
        b=beta,
        scale=scale,
        initial_state=initial_state,
        output_final_state=output_final_state,
        output_h=output_h,
        output_o=True,
        cu_seqlens=cp_context.intra_cp_cu_seqlens if use_intra_layout else cp_context.cu_seqlens,
        cp_seq_map=cp_context.seq_map_c2r,
        raw_cu_seqlens=cp_context.cu_seqlens,
        state_v_first=state_v_first,
    )
    return g, A, o, h, final_state, cp_cache


def chunk_gated_delta_rule_bwd(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    A: torch.Tensor,
    do: torch.Tensor,
    dht: torch.Tensor | None = None,
    scale: float | None = None,
    initial_state: torch.Tensor | None = None,
    cu_seqlens: torch.LongTensor | None = None,
    state_v_first: bool = False,
    auto_cp: bool = True,
    cp_cache=None,
    cp_context=None,
):
    if fused_gdr_bwd is None:
        raise NotImplementedError(
            "Backward pass is not implemented for this architecture."
        )

    chunk_size = A.shape[-1]

    if cp_context is None:
        cp_context = _auto_intra_cp_context(
            k, v, cu_seqlens, chunk_size, auto_cp, is_train=True,
        )

    h0, dht = cp_preprocess_bwd(
        cp_context, q=q, k=k, v=v, a=A, g=g, beta=beta, do=do, dht=dht, scale=scale,
        initial_state=initial_state,
        state_v_first=state_v_first,
        cp_cache=cp_cache,
    )

    use_intra_layout = cp_context.is_intra
    h, _, _ = fused_gdr_h(
        k=k, v=v, a=A, g=g, b=beta,
        initial_state=h0,
        output_final_state=False,
        output_h=True,
        cu_seqlens=cp_context.intra_cp_cu_seqlens if use_intra_layout else cp_context.cu_seqlens,
        state_v_first=state_v_first,
    )
    dq, dk, dv, dg, db, dh0 = fused_gdr_bwd(
        q=q, k=k, v=v, a=A, g=g, b=beta,
        do=do, dht=dht, h=h, scale=scale,
        cu_seqlens=cp_context.intra_cp_cu_seqlens if use_intra_layout else cp_context.cu_seqlens,
        state_v_first=state_v_first,
    )

    # CP dh0 post-process: intra remaps per-chunk dh0 back to per-raw-seq; inter zeroes
    # the first local seq's grad (it belongs to the previous card).
    if dh0 is None or initial_state is None:
        dh0 = None
    else:
        if cp_context.is_intra:
            dh0 = dh0[cp_context.seq_map_r2c[:-1].long()]
        if cp_context.is_inter and not cp_context.is_first_rank:
            dh0[0] = 0

    Hg, H = k.shape[-2], v.shape[-2]
    if Hg < H:
        dq = group_reduce_vector(dq, Hg)
        dk = group_reduce_vector(dk, Hg)
    assert dg.dtype == torch.float32, "dg should be fp32"
    dg = chunk_local_cumsum(
        dg,
        chunk_size=chunk_size,
        reverse=True,
        cu_seqlens=cp_context.cu_seqlens,
        zero_last_chunk=True,
    )
    return dq, dk, dv, db, dg, dh0


class ChunkGatedDeltaRuleFunction(torch.autograd.Function):
    @staticmethod
    @input_guard
    @torch.amp.custom_fwd(device_type="cuda")
    def forward(
        ctx,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        g: torch.Tensor,
        beta: torch.Tensor,
        scale: float | None = None,
        initial_state: torch.Tensor | None = None,
        output_final_state: bool = False,
        cu_seqlens: torch.LongTensor | None = None,
        use_qk_l2norm_in_kernel: bool = False,
        state_v_first: bool = False,
        auto_cp: bool = True,
        enable_fwd_cp_cache: bool = True,
        cp_context=None,
        force_intra_cp: bool = False,
        is_train: bool = False,
    ):
        q_rstd, k_rstd = None, None
        if use_qk_l2norm_in_kernel:
            q, q_rstd = l2norm_fwd(q)
            k, k_rstd = l2norm_fwd(k)

        # No explicit context -> auto intra CP.
        if cp_context is None:
            cp_context = _auto_intra_cp_context(
                k, v, cu_seqlens, CHUNK_SIZE, auto_cp, is_train,
                force_intra_cp=force_intra_cp,
            )

        g, A, o, _, final_state, cp_cache = chunk_gated_delta_rule_fwd(
            q=q,
            k=k,
            v=v,
            g=g,
            beta=beta,
            scale=scale,
            initial_state=initial_state,
            output_final_state=output_final_state,
            output_h=False,
            cu_seqlens=cu_seqlens,
            state_v_first=state_v_first,
            auto_cp=auto_cp,
            enable_fwd_cp_cache=enable_fwd_cp_cache,
            cp_context=cp_context,
            is_train=is_train,
        )

        ctx.save_for_backward(q, k, q_rstd, k_rstd, v, g, beta, A, initial_state, cu_seqlens)
        ctx.scale = scale
        ctx.state_v_first = state_v_first
        ctx.autocp = auto_cp
        ctx.use_qk_l2norm_in_kernel = use_qk_l2norm_in_kernel
        ctx.cp_context = cp_context
        ctx.cp_cache = cp_cache
        return o.to(q.dtype), final_state

    @staticmethod
    @input_guard
    @torch.amp.custom_bwd(device_type="cuda")
    def backward(ctx, do: torch.Tensor, dht: torch.Tensor):
        q, k, q_rstd, k_rstd, v, g, beta, A, initial_state, cu_seqlens = ctx.saved_tensors

        dq, dk, dv, db, dg, dh0 = chunk_gated_delta_rule_bwd(
            q=q,
            k=k,
            v=v,
            g=g,
            beta=beta,
            A=A,
            do=do,
            dht=dht,
            scale=ctx.scale,
            initial_state=initial_state,
            cu_seqlens=cu_seqlens,
            state_v_first=ctx.state_v_first,
            auto_cp=ctx.autocp,
            cp_cache=ctx.cp_cache,
            cp_context=ctx.cp_context,
        )

        if ctx.use_qk_l2norm_in_kernel:
            dq = l2norm_bwd(q, q_rstd, dq)
            dk = l2norm_bwd(k, k_rstd, dk)

        return (
            dq.to(q),
            dk.to(k),
            dv.to(v),
            dg.to(g),
            db.to(beta),
            None,          # scale
            dh0,           # initial_state
            None,          # output_final_state
            None,          # cu_seqlens
            None,          # use_qk_l2norm_in_kernel
            None,          # state_v_first
            None,          # auto_cp
            None,          # enable_fwd_cp_cache
            None,          # cp_context
            None,          # force_intra_cp
            None,          # is_train
        )


@torch.compiler.disable
def chunk_gated_delta_rule(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    scale: float = None,
    initial_state: torch.Tensor = None,
    output_final_state: bool = False,
    use_qk_l2norm_in_kernel: bool = False,
    cu_seqlens: torch.LongTensor | None = None,
    head_first: bool = False,
    state_v_first: bool = False,
    auto_cp: bool = True,
    enable_fwd_cp_cache: bool = True,
    cp_context=None,
    force_intra_cp: bool = False,
):
    r"""
    Args:
        q (torch.Tensor):
            queries of shape `[B, T, H, K]`.
        k (torch.Tensor):
            keys of shape `[B, T, H, K]`.
        v (torch.Tensor):
            values of shape `[B, T, HV, V]`.
            GVA (Grouped Value Attention) is applied if `HV > H`, where `HV` must be divisible by `H`.
        g (torch.Tensor):
            (forget) gating tensor of shape `[B, T, HV]`.
            `g` should be in log space (pre-computed decay).
        beta (torch.Tensor):
            betas of shape `[B, T, HV]`.
        scale (Optional[float]):
            Scale factor for the RetNet attention scores.
            If not provided, it will default to `1 / sqrt(K)`. Default: `None`.
        initial_state (Optional[torch.Tensor]):
            Initial state of shape `[N, HV, K, V]` for `N` input sequences.
            For equal-length input sequences, `N` equals the batch size `B`.
            Default: `None`.
        output_final_state (Optional[bool]):
            Whether to output the final state of shape `[N, HV, K, V]`. Default: `False`.
        use_qk_l2norm_in_kernel (bool):
            Whether to apply L2norm to the q/k tensor internally. Default: `False`.
        cu_seqlens (torch.LongTensor):
            Cumulative sequence lengths of shape `[N+1]` used for variable-length training,
            consistent with the FlashAttention API.
        head_first (Optional[bool]):
            Whether the inputs are in the head-first format. Default: `False`.
            This argument has been deprecated.
        state_v_first (Optional[bool]):
            Store the recurrent state in V-first ``[V, K]`` layout instead of the default ``[K, V]``. Default: ``False``.
        auto_cp (Optional[bool]):
            Whether to enable automatic intra-card CP. Default: `True`.
        enable_fwd_cp_cache (Optional[bool]):
            Whether to cache CP related variables during the forward pass. Default: `True`.
            Ignored when no backward will follow (no input requires grad, or grad is
            disabled), since nothing would ever read the cache.
        force_intra_cp (Optional[bool]):
            Whether to bypass the intra-card CP decision and always split. Ignored when
            `auto_cp=False` (which disables intra CP outright) or when an explicit
            `cp_context` is passed. Intended for tests and profiling. Default: `False`.

    Returns:
        o (torch.Tensor):
            Outputs of shape `[B, T, HV, V]`.
        final_state (torch.Tensor):
            Final state of shape `[N, HV, K, V]` if `output_final_state=True` else `None`.

    Notes:
        The TVM host code does not accept `strides == nullptr` even for compact
        tensors. You must explicitly set `strides` to a valid array when constructing
        the DLTensor. This limitation applies to any manual DLPack construction.

    Examples::
        >>> import torch
        >>> import torch.nn.functional as F
        >>> from einops import rearrange
        >>> from prefill_kernels.flashqla.ops.gated_delta_rule import chunk_gated_delta_rule
        # inputs with equal lengths
        >>> B, T, H, HV, K, V = 4, 2048, 4, 8, 512, 512
        >>> q = torch.randn(B, T, H, K, dtype=torch.bfloat16, device='cuda')
        >>> k = F.normalize(torch.randn(B, T, H, K, dtype=torch.bfloat16, device='cuda'), p=2, dim=-1)
        >>> v = torch.randn(B, T, HV, V, dtype=torch.bfloat16, device='cuda')
        >>> beta = torch.rand(B, T, HV, dtype=torch.bfloat16, device='cuda').sigmoid()
        >>> g = F.logsigmoid(torch.rand(B, T, HV, dtype=torch.bfloat16, device='cuda'))
        >>> h0 = torch.randn(B, HV, K, V, dtype=torch.bfloat16, device='cuda')
        >>> o, ht = chunk_gated_delta_rule(
            q, k, v, g, beta,
            initial_state=h0,
            output_final_state=True
        )
        # for variable-length inputs, the batch size `B` is expected to be 1 and `cu_seqlens` is required
        >>> q, k, v, beta, g = map(lambda x: rearrange(x, 'b t ... -> 1 (b t) ...'), (q, k, v, beta, g))
        # for a batch with 4 sequences, `cu_seqlens` with 5 start/end positions are expected
        >>> cu_seqlens = q.new_tensor([0, 2048, 4096, 6144, 8192], dtype=torch.long)
        >>> o, ht = chunk_gated_delta_rule(
            q, k, v, g, beta,
            initial_state=h0,
            output_final_state=True,
            cu_seqlens=cu_seqlens
        )
    """
    assert q.dtype == k.dtype == v.dtype
    assert q.dtype == torch.bfloat16 or q.dtype == torch.float16, (
        "FlashQLA only supports bfloat16 and float16."
    )
    assert not head_first, "head_first=True is not supported."
    assert v.shape[2] % k.shape[2] == 0, (
        "num_qk_heads must be divisible to num_v_heads."
    )

    is_inter = cp_context is not None and cp_context.is_inter
    if is_inter and q.shape[0] != 1:
        raise ValueError("inter-card CP requires B==1 (varlen).")

    if not is_inter and cu_seqlens is not None:
        if q.shape[0] != 1:
            raise ValueError(
                f"The batch size is expected to be 1 rather than {q.shape[0]} when using `cu_seqlens`."
                f"Please flatten variable-length inputs before processing."
            )
        if initial_state is not None and initial_state.shape[0] != len(cu_seqlens) - 1:
            raise ValueError(
                f"The number of initial states is expected to be equal to the number of input sequences, "
                f"i.e., {len(cu_seqlens) - 1} rather than {initial_state.shape[0]}."
            )

    if scale is None:
        scale = k.shape[-1] ** -0.5

    is_train = torch.is_grad_enabled() and any(
        t is not None and t.requires_grad
        for t in (q, k, v, g, beta, initial_state)
    )
    enable_fwd_cp_cache = bool(enable_fwd_cp_cache) and is_train

    o, final_state = ChunkGatedDeltaRuleFunction.apply(
        q,
        k,
        v,
        g,
        beta,
        scale,
        initial_state,
        output_final_state,
        cu_seqlens,
        use_qk_l2norm_in_kernel,
        state_v_first,
        auto_cp,
        enable_fwd_cp_cache,
        cp_context,
        force_intra_cp,
        is_train,
    )

    return o, final_state
'''},
    {"op": "create", "file": "fla-prefill/prefill_kernels/flashqla/ops/gated_delta_rule/qla_chunk/cp/__init__.py", "content": r'''# Ported from flash_qla/ops/gated_delta_rule/chunk/cp/__init__.py
#
# Verbatim except for package-relative import paths.
# Copyright (c) 2026 The Qwen team, Alibaba Group.
# Licensed under The MIT License [see LICENSE for details]
from .context import (
    FlashQLACPContext,
    build_cp_context,
    _calc_inter_cp_seqs,
    _calc_intra_cp_seqs,
    _create_cu_seqlens,
)
from .comm import all_gather_into_tensor, pack_hm, unpack_hm
from .preprocess import (
    cp_preprocess_fwd,
    cp_preprocess_bwd,
    CPCache,
)

__all__ = [
    
    "FlashQLACPContext",
    "build_cp_context",
    "_calc_inter_cp_seqs",
    "_calc_intra_cp_seqs",
    "_create_cu_seqlens",

    "all_gather_into_tensor",
    "pack_hm",
    "unpack_hm",

    "cp_preprocess_fwd",
    "cp_preprocess_bwd",
    "CPCache",
]
'''},
    {"op": "create", "file": "fla-prefill/prefill_kernels/flashqla/ops/gated_delta_rule/qla_chunk/cp/autocp/README.md", "content": r'''# FlashQLA Auto CP

[English](#english) · [中文](#中文)

---

## English

**Auto CP** decides *whether* to enable intra-card CP and, if so, *what subsequence length* to use. It predicts the latency of a small set of candidate configurations with a lightweight kernel model and compares the best CP candidate against no-CP.

Auto CP has three steps:

1. **Kernel latency model** — predict each kernel's latency from its launch shape.
2. **CP partition search** — evaluate a small set of subsequence lengths near execution-wave boundaries.
3. **CP enablement** — enable CP only if the best CP candidate improves over no-CP by a sufficient margin.

### 1. Kernel latency model

Every GDN kernel repeats a fixed-granularity unit of work, such as a chunk-level recurrence step or a CP-partition operation. We abstract the workload of a CTA by its work-unit count and fit one linear model per kernel row:

$$
t_\kappa = a \cdot d_\kappa + b \cdot u + c,
$$

where:

* $d_\kappa$ — **critical schedule depth**: the number of work units on the busiest SM under a greedy CTA-to-SM assignment. It is computed by `schedule_depth()` in `utils.py`, which greedily packs CTA runs onto the available SMs and returns the resulting makespan.
* $u = H \cdot n_{\mathrm{part}}$ — **CTA population**: the total number of CTAs, capturing the additional launch and scheduling cost introduced by a larger CTA population.
* $a, b, c$ — fitted coefficients for each kernel family and hardware architecture.

With every kernel modeled, FlashQLA Auto CP supports two optimization modes selected by `is_train`. In `infer` mode, Auto CP minimizes the summed latency of all CP-related kernels in the forward pass. In `train` mode, it minimizes the summed latency of all CP-related kernels across both the forward and backward passes.

Fitted coefficients are stored in `coefs/<arch>.csv`; the mapping from each kernel's `block_DV` to its corresponding coefficient row is resolved in `launch.py`.

### 2. CP partition search

For a given workload, Auto CP seeks the subsequence length $L$ that minimizes the predicted CP latency. Exhaustively evaluating every supported length, however, would introduce unnecessary online search overhead. Auto CP therefore focuses on candidates near **execution-wave boundaries**, where GPU utilization can change sharply.

For a batch of $B$ sequences with lengths $S_b$, $H$ independent heads, and $P$ SMs, the recurrent kernel assigns one CTA to each partition-head pair. A subsequence length that approximately fills $w$ execution waves is

$$
L_{\mathrm{wave}}^{(w)} \approx \frac{H \sum_{b=1}^{B} S_b}{wP}.
$$

Intuitively, this chooses a partition length that produces approximately $wP$ CTAs, filling $w$ execution waves.

`wave_candidates()` enumerates wave counts $w$ in ascending order. For each wave boundary, it computes $L_{\mathrm{wave}}^{(w)}$ and maps it to nearby supported subsequence lengths. Candidate generation stops once the predefined candidate budget `MAX_EVALS` is reached.

The latency model then evaluates this bounded candidate set and selects

$$
L_{\mathrm{CP}}^{*} = \underset{L \in \mathcal{L}_{\mathrm{wave}}}{\arg\min}\; \widehat{T}\!\left(x(L)\right),
$$

where $x(L)$ denotes the CP configuration induced by subsequence length $L$.

This wave-aware search concentrates evaluations around configurations that are most likely to change GPU occupancy, while keeping the online decision overhead small.

### 3. CP enablement

Enabling CP introduces additional partitioning and correction overhead, so CP is unnecessary when the original workload already exposes sufficient parallelism.

Auto CP compares the predicted latency of the best CP configuration against the no-CP configuration and enables CP only if

$$
T_{\mathrm{cp}} < T_{\mathrm{nocp}} \cdot (1-\mathrm{margin}),
$$

where `margin` defaults to 0.05.

### Usage

```python
from flash_qla.ops.gated_delta_rule.qla_chunk.cp.autocp import decide

use_cp, lcp = decide(
    num_chunks=[...],      # or cu_seqlens=... / seq_lens=...
    num_v_heads=H,
    P=sm_count,            # SM count used by the wave-aware partition search
    chunk=chunk_size,
    is_train=False,
    g=gate_tensor,         # optional; enables warmup-aware prepare_h depth
)

# use_cp: bool
# lcp: max local chunks (None when CP is disabled)
```

Auto CP is integrated into FlashQLA as the default partitioning strategy for intra-card CP.

### Calibration

Coefficients for supported architectures are shipped in `coefs/<arch>.csv`. To re-fit the latency model or adapt Auto CP to a new architecture, run `scripts/fit_autocp.sh`. The calibration implementation is located in `tools/autocp/`.

---

## 中文

**Auto CP** 用于决定*是否*开启卡内 CP，以及开启时采用*多长的子序列*。它使用轻量的 kernel 时间模型预测少量候选配置的延迟，并将最优 CP 配置与不开启 CP 的配置进行比较。

Auto CP 包含三个步骤：

1. **kernel 时间建模** —— 根据 launch shape 预测各个 kernel 的执行时间。
2. **CP 切分搜索** —— 在 execution-wave 边界附近评估少量候选子序列长度。
3. **CP 开启决策** —— 仅当最优 CP 配置相比不开 CP 有足够收益时才开启 CP。

### 1. kernel 时间建模

GDN kernel 都会重复执行某种固定粒度的工作单元，例如逐 chunk 的递推计算或逐 CP partition 的操作。我们使用 CTA 承担的工作单元数抽象其负载，并为每个 kernel row 拟合一个线性模型：

$$
t_\kappa = a \cdot d_\kappa + b \cdot u + c,
$$

其中：

* $d_\kappa$ —— **关键调度深度（critical schedule depth）**：将 CTA 贪心分配到各个 SM 后，最忙 SM 上累计的工作单元数。该值由 `utils.py` 中的 `schedule_depth()` 计算，其通过将 CTA runs 贪心打包到可用 SM 上，并返回最终的 makespan。
* $u = H \cdot n_{\mathrm{part}}$ —— **CTA 数量（CTA population）**：总 CTA 数，用于刻画 CTA 数量增加带来的额外 launch 和调度开销。
* $a,b,c$ —— 针对不同 kernel family 和硬件架构分别拟合得到的系数。

完成各个 kernel 的建模后，FlashQLA Auto CP 支持由 `is_train` 控制的两种优化模式。`infer` 模式优化前向过程中所有 CP 相关 kernel 的总执行时间；`train` 模式则优化前向和反向过程中所有 CP 相关 kernel 的总执行时间，分别对应推理和训练场景。

拟合得到的系数保存在 `coefs/<arch>.csv` 中。不同 kernel 的 `block_DV` 与具体 coefficient row 之间的映射由 `launch.py` 负责。

### 2. CP 切分搜索

对于给定 workload，Auto CP 希望找到使预测 CP 延迟最小的子序列长度 $L$。如果在线枚举所有支持的长度，会引入不必要的搜索开销。因此 Auto CP 将搜索集中在 **execution-wave 边界**附近，因为 GPU 利用率通常会在这些位置发生明显变化。

对于一个包含 $B$ 条序列的 batch，其序列长度分别为 $S_b$，共有 $H$ 个独立 head 和 $P$ 个 SM。递推 kernel 为每一个 partition-head pair 分配一个 CTA。若希望 workload 大约填满 $w$ 个 execution wave，则对应的子序列长度可以近似写为

$$
L_{\mathrm{wave}}^{(w)} \approx \frac{H \sum_{b=1}^{B} S_b}{wP}.
$$

直观上，这一长度会产生大约 $wP$ 个 CTA，从而恰好填充约 $w$ 个 execution wave。

`wave_candidates()` 按照 wave 数 $w$ 从小到大进行枚举。对于每个 wave 边界，首先计算对应的 $L_{\mathrm{wave}}^{(w)}$，再将其映射到附近实际支持的子序列长度。当候选数量达到预设上限 `MAX_EVALS` 后停止继续生成候选。

随后，latency model 在这一有限候选集合中选择预测时间最短的配置：

$$
L_{\mathrm{CP}}^{*} = \underset{L \in \mathcal{L}_{\mathrm{wave}}}{\arg\min}\; \widehat{T}\!\left(x(L)\right),
$$

其中 $x(L)$ 表示由子序列长度 $L$ 对应的 CP 配置。

这种 wave-aware 的搜索方式将有限的在线评估集中在最可能改变 GPU occupancy 的位置，同时控制 Auto CP 本身的决策开销。

### 3. CP 开启决策

开启 CP 会额外引入 partition 和 correction 等开销，因此当原始 workload 已经具有足够并行度时，并不一定需要开启 CP。

Auto CP 将最优 CP 配置的预测执行时间与不开启 CP 的配置进行比较，仅当

$$
T_{\mathrm{cp}} < T_{\mathrm{nocp}} \cdot (1-\mathrm{margin})
$$

时开启 CP，其中 `margin` 默认值为 0.05。

### 用法

```python
from flash_qla.ops.gated_delta_rule.qla_chunk.cp.autocp import decide

use_cp, lcp = decide(
    num_chunks=[...],      # 或 cu_seqlens=... / seq_lens=...
    num_v_heads=H,
    P=sm_count,            # wave-aware partition search 使用的 SM 数
    chunk=chunk_size,
    is_train=False,
    g=gate_tensor,         # 可选；启用 warmup-aware prepare_h depth
)

# use_cp: bool
# lcp: max local chunks（不开启 CP 时为 None）
```

Auto CP 已集成到 FlashQLA 中，作为 intracard CP 默认的 partitioning strategy。

### 标定系数

支持架构对应的拟合系数保存在 `coefs/<arch>.csv` 中。如果需要重新拟合 latency model，或者适配新的硬件架构，可以运行 `scripts/fit_autocp.sh`。相关标定实现位于 `tools/autocp/`。'''},
    {"op": "create", "file": "fla-prefill/prefill_kernels/flashqla/ops/gated_delta_rule/qla_chunk/cp/autocp/__init__.py", "content": r'''# Ported from flash_qla/ops/gated_delta_rule/chunk/cp/autocp/__init__.py
#
# Verbatim except for package-relative import paths.
# Copyright (c) 2026 The Qwen team, Alibaba Group.
# Licensed under The MIT License [see LICENSE for details]
from .decision import decide
from .launch import current_arch
from .utils import (
    COEFS_DIR,
    MIN_LCP,
    AutocpInfo,
    is_calibrated,
    load_coefs,
)

__all__ = [
    "COEFS_DIR",
    "MIN_LCP",
    "AutocpInfo",
    "current_arch",
    "decide",
    "is_calibrated",
    "load_coefs",
]
'''},
    {"op": "create", "file": "fla-prefill/prefill_kernels/flashqla/ops/gated_delta_rule/qla_chunk/cp/autocp/coefs/sm100.csv", "content": r'''kernel,a,b,c,P,chunk,arch
prepare_h,0.0028619892,4.1744842e-05,0.0083666807,152,64,sm100
correct_h0_dv128,0.0040687129,8.1584477e-07,0.0069295953,152,64,sm100
correct_dht_dv128,0.0041516974,1.1161352e-07,0.0052310544,152,64,sm100
fused_fwd_dv64,0.0018591144,0.00016553511,-0.001551708,152,64,sm100
fused_fwd_dv128,0.0023876359,4.7071463e-05,0.014101706,152,64,sm100
prepare_dh,0.0027742779,3.7673308e-05,0.015111411,152,64,sm100
recompute_h,0.0019329587,5.701932e-05,0.014834306,152,64,sm100
fused_bwd,0.0087757752,0.00011852577,0.018204519,152,64,sm100
'''},
    {"op": "create", "file": "fla-prefill/prefill_kernels/flashqla/ops/gated_delta_rule/qla_chunk/cp/autocp/coefs/sm120.csv", "content": r'''kernel,a,b,c,P,chunk,arch
prepare_h,0.0038563314,2.3316222e-05,0.012513957,170,32,sm120
correct_h0_dv32,0.0012917475,5.022864e-05,0.005393754,170,32,sm120
correct_dht_dv32,0.0011587155,7.2638911e-05,0.0042311712,170,32,sm120
fused_fwd_dv128,0.0019854552,8.6031431e-05,0.17989607,170,32,sm120
prepare_dh,0.0035390537,3.1690052e-05,0.021334961,170,32,sm120
recompute_h,0.0027724315,0.0001798099,0.24652822,170,32,sm120
fused_bwd,0.014813147,5.0789789e-05,0.076128858,170,32,sm120
'''},
    {"op": "create", "file": "fla-prefill/prefill_kernels/flashqla/ops/gated_delta_rule/qla_chunk/cp/autocp/coefs/sm90.csv", "content": r'''kernel,a,b,c,P,chunk,arch
prepare_h,0.0032312847,6.2764755e-05,0.014392798,132,64,sm90
correct_h0_dv128,0.0036895031,9.5333623e-06,0.0066707833,132,64,sm90
correct_dht_dv128,0.0035048139,8.3704415e-06,0.0061090265,132,64,sm90
fused_fwd_dv32,0.0020754914,0.0025555328,-0.10014028,132,64,sm90
fused_fwd_dv64,0.0025965634,4.445178e-05,-0.020086751,132,64,sm90
fused_fwd_dv128,0.0040252318,7.9144786e-05,0.0078674254,132,64,sm90
prepare_dh,0.0034920495,3.9120762e-05,0.00093969395,132,64,sm90
recompute_h,0.0054131238,3.665811e-05,-0.022549756,132,64,sm90
fused_bwd,0.011729622,0.00060855448,0.044519942,132,64,sm90
'''},
    {"op": "create", "file": "fla-prefill/prefill_kernels/flashqla/ops/gated_delta_rule/qla_chunk/cp/autocp/decision.py", "content": r'''# Ported from flash_qla/ops/gated_delta_rule/chunk/cp/autocp/decision.py
#
# Verbatim except for package-relative import paths.
# Copyright (c) 2026 The Qwen team, Alibaba Group.
# Licensed under The MIT License [see LICENSE for details]

from __future__ import annotations

import functools
import math

from .launch import current_arch
from .utils import (
    CP_ONLY_KERNELS,
    INFER_KERNELS,
    MIN_LCP,
    TRAIN_KERNELS,
    StructFeatures,
    load_coefs,
    predict_kernel,
    seq_chunks,
    struct_features,
    warmup_from_gate_avg,
)

MAX_EVALS = 3


@functools.lru_cache(maxsize=4)
def _default_coefs(path: str | None, arch: str) -> dict:
    return load_coefs(path, arch=arch)


# ---------------------------------------------------------------------------
# Prediction
# ---------------------------------------------------------------------------
def predict(coefs: dict, feat: StructFeatures, is_train: bool = True,
            baseline: bool = False) -> float:
    priced = TRAIN_KERNELS if is_train else INFER_KERNELS
    return sum(predict_kernel(coefs, feat, k) for k in priced
               if not (baseline and k in CP_ONLY_KERNELS))


def wave_candidates(chunks, H: int, P: int, min_S: int = MIN_LCP):
    cmax, total = max(chunks), sum(chunks)
    if min_S > cmax:
        return
    last = None  # consecutive waves can share an S once the steps get small
    for w in range(1, max(1, math.ceil(total * H / (min_S * P))) + 1):
        s = min(cmax, max(min_S, math.ceil(total * H / (w * P))))
        if last is None or s < last:
            last = s
            yield s
        if s <= min_S:
            return

def decide(cu_seqlens=None, seq_lens=None, num_chunks=None, num_v_heads=None,
           coefs=None, coefs_path=None, P=None, chunk=None, margin=0.05,
           is_train=True, min_S=MIN_LCP, max_evals=MAX_EVALS, candidates=None,
           prune=True, debug=False, warmup_per_head=None, g=None, arch=None):
    if coefs is None:
        coefs = _default_coefs(coefs_path, arch or current_arch())
    if P is None:
        P = coefs["P"]
    if chunk is None:
        chunk = coefs["chunk"]
    if num_v_heads is None:
        raise ValueError("num_v_heads is required")

    if num_chunks is not None:
        chunks = [int(c) for c in num_chunks]
    elif cu_seqlens is not None:
        chunks = seq_chunks(cu_seqlens, chunk)
    elif seq_lens is not None:
        chunks = [math.ceil(int(x) / chunk) for x in seq_lens]
    else:
        raise ValueError("provide one of cu_seqlens / seq_lens / num_chunks")
    if not chunks or min(chunks) <= 0:
        raise ValueError(f"invalid sequence lengths: {chunks}")

    H, cmax = int(num_v_heads), max(chunks)
    if warmup_per_head is None:
        if g is not None:
            avg_per_head = g.float().mean(dim=1).reshape(-1).tolist()
            warmup_per_head = warmup_from_gate_avg(avg_per_head, chunk)
        else:
            warmup_per_head = [math.inf] * H
    feat_kw = dict(warmup_per_head=warmup_per_head, is_train=is_train,
                   backend=coefs["backend"])
    base_feat = struct_features(chunks, cmax, H, P, **feat_kw)
    base_t = predict(coefs, base_feat, is_train=is_train, baseline=True)

    if candidates is not None:
        cands, budget = sorted(set(candidates)), len(candidates)
    else:
        cands, budget = wave_candidates(chunks, H, P, min_S), max(1, max_evals)

    sweep, best_feat, best_t = [], None, float("inf")
    for S in cands:
        feat = struct_features(chunks, S, H, P, **feat_kw)
        t = predict(coefs, feat, is_train=is_train, baseline=not feat.enable_cp)
        sweep.append((S, t))
        if feat.enable_cp and t < best_t:
            best_feat, best_t = feat, t
        if best_feat is None:
            continue
        if len(sweep) >= budget:
            break
    sweep.sort()

    if best_feat is None:
        use_cp, best_lcp = False, None
    else:
        use_cp, best_lcp = best_t < base_t * (1.0 - margin), int(best_feat.S)
    lcp = best_lcp if use_cp else None

    if not debug:
        return use_cp, lcp
    return {
        "use_cp": use_cp,
        "lcp": lcp,
        "best_cp_lcp": best_lcp,
        "best_cp_ms": best_t,  # inf when no CP point exists
        "nocp_pred_ms": base_t,
        "sweep": sweep,
    }
'''},
    {"op": "create", "file": "fla-prefill/prefill_kernels/flashqla/ops/gated_delta_rule/qla_chunk/cp/autocp/launch.py", "content": r'''# Ported from flash_qla/ops/gated_delta_rule/chunk/cp/autocp/launch.py
#
# Verbatim except for package-relative import paths.
# Copyright (c) 2026 The Qwen team, Alibaba Group.
# Licensed under The MIT License [see LICENSE for details]
from __future__ import annotations

import functools
from collections.abc import Callable
from dataclasses import dataclass

DV = 128
FWD_TARGET_FRAC = 0.7  # blackwell/fused_fwd.py:12

COMPUTE_VERSION_ARCH = {"9.0": "sm90", "10.0": "sm100",
                        "10.3": "sm103", "12.0": "sm120"}

BACKEND_OF = {"sm90": "hopper", "sm100": "blackwell",
              "sm103": "blackwell", "sm120": "blackwell_sm120"}


@dataclass(frozen=True)
class LaunchShape:
    H: int
    n_part: int
    P: int

    @property
    def grid(self) -> int:
        return self.H * self.n_part  # == real_batch_size * H in the kernels


@dataclass(frozen=True)
class LaunchConfig:
    kernel: str
    block_DV: int

    @property
    def ways(self) -> int:
        # the kernel grid is ways * H * batch, e.g. hopper/cp_fwd.py:392
        return -(-DV // self.block_DV)

    @property
    def row(self) -> str:
        return coef_row(self.kernel, self.block_DV)


def coef_row(kernel: str, block_DV: int) -> str:
    return f"{kernel}_dv{int(block_DV)}" if kernel in DV_TILED else kernel


@dataclass(frozen=True)
class Rule:
    widths: tuple[int, ...]  # every block_DV pick can return; coef_rows takes it as given
    pick: Callable[[LaunchShape], int]


_BLACKWELL_FWD = Rule(
    (64, 128),
    # blackwell/fused_fwd.py:861-864
    lambda shape: 128 if shape.grid >= int(FWD_TARGET_FRAC * shape.P) else 64,
)


def _hopper_fwd_pick(shape: LaunchShape) -> int:
    target = int(FWD_TARGET_FRAC * shape.P)
    if shape.grid >= target:
        return 128
    if shape.grid * 2 >= target:
        return 64
    return 32


_HOPPER_FWD = Rule((32, 64, 128), _hopper_fwd_pick)

BLOCK_DV = {
    "hopper": {
        "fused_fwd": _HOPPER_FWD,                    # hopper/fused_fwd.py:730-736
        "correct_h0": 128, "correct_dht": 128,       # hopper/cp_fwd.py:302-304
    },
    "blackwell": {
        "fused_fwd": _BLACKWELL_FWD,
        "correct_h0": 128, "correct_dht": 128,       # blackwell/cp_fwd.py:301-303
    },
    "blackwell_sm120": {
        "fused_fwd": 128,                            # blackwell_sm120/fused_fwd.py:726
        "correct_h0": 32, "correct_dht": 32,         # blackwell_sm120/cp_fwd.py:282
    },
}

BACKENDS = tuple(BLOCK_DV)

DV_TILED = tuple(dict.fromkeys(k for rules in BLOCK_DV.values() for k in rules))


def _rule(backend: str, kernel: str) -> Rule | int:
    if backend not in BLOCK_DV:
        raise ValueError(f"unknown backend {backend!r}, expected one of {BACKENDS}")
    return BLOCK_DV[backend].get(kernel, DV)


def widths(backend: str, kernel: str) -> tuple[int, ...]:
    rule = _rule(backend, kernel)
    return rule.widths if isinstance(rule, Rule) else (rule,)


def launch_config(backend: str, kernel: str, shape: LaunchShape) -> LaunchConfig:
    rule = _rule(backend, kernel)
    if not isinstance(rule, Rule):
        return LaunchConfig(kernel, rule)
    block_DV = rule.pick(shape)
    if block_DV not in rule.widths:
        raise ValueError(
            f"{backend}/{kernel} picked block_DV={block_DV} for {shape}, which is "
            f"outside its declared widths {rule.widths}; no coefficient row was "
            f"fitted for it")
    return LaunchConfig(kernel, block_DV)


def coef_rows(backend: str, kernels) -> tuple[str, ...]:
    out: list[str] = []
    for kernel in kernels:
        for width in widths(backend, kernel):
            row = coef_row(kernel, width)
            if row not in out:
                out.append(row)
    return tuple(out)


@functools.lru_cache(maxsize=1)
def current_arch() -> str:
    import tilelang
    version = tilelang.contrib.nvcc.get_target_compute_version()
    if version not in COMPUTE_VERSION_ARCH:
        raise ValueError(
            f"FlashQLA supports sm90, sm100, sm103 and sm120 only. "
            f"Found compute version: {version}")
    return COMPUTE_VERSION_ARCH[version]
'''},
    {"op": "create", "file": "fla-prefill/prefill_kernels/flashqla/ops/gated_delta_rule/qla_chunk/cp/autocp/utils.py", "content": r'''# Ported from flash_qla/ops/gated_delta_rule/chunk/cp/autocp/utils.py
#
# Verbatim except for package-relative import paths.
# Copyright (c) 2026 The Qwen team, Alibaba Group.
# Licensed under The MIT License [see LICENSE for details]

from __future__ import annotations

import csv
import heapq
import math
import os
import warnings
from collections import Counter
from dataclasses import dataclass

from .launch import BACKEND_OF, LaunchShape, coef_rows, launch_config

#: Kernel -> the modes that price it -> the column measure.py times it in. The
#: membership is what INFER_KERNELS / TRAIN_KERNELS are; the columns are fit-only.
KERNEL_SOURCES = {
    "prepare_h":   {"infer": "prepare_h", "train": "prepare_h_bidi"},
    "correct_h0":  {"infer": "correct_h0", "train": "correct_h0"},
    "correct_dht": {"train": "correct_dht"},
    "fused_fwd":   {"infer": "fused_fwd", "train": "fused_fwd"},
    "prepare_dh":  {"train": "prepare_dh"},
    "recompute_h": {"train": "recompute_h"},
    "fused_bwd":   {"train": "fused_bwd"},
}

KERNELS = tuple(KERNEL_SOURCES)
INFER_KERNELS = tuple(k for k, modes in KERNEL_SOURCES.items() if "infer" in modes)
TRAIN_KERNELS = tuple(k for k, modes in KERNEL_SOURCES.items() if "train" in modes)

CP_ONLY_KERNELS = ("prepare_h", "correct_h0", "correct_dht", "prepare_dh")

#: Kernel -> which run list its schedule depth is a makespan of. prep/bwd launch a
#: plain batch*H grid, fb/co are DV-tiled so their CTA count is ways * H.
KERNEL_FAMILY = {"prepare_h": "prep", "prepare_dh": "bwd",
                 "correct_h0": "co", "correct_dht": "co",
                 "fused_fwd": "fb", "recompute_h": "fb", "fused_bwd": "fb"}

MIN_LCP = 4
WARMUP_TOL = -10.0

COEFS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "coefs")

#: Every fitted row obeys the same law: t = a * depth + b * u + c.
COEF_COLUMNS = ("a", "b", "c")


def predict_kernel(coefs: dict, feat: "StructFeatures", kernel: str) -> float:
    row = launch_config(coefs["backend"], kernel, feat.shape).row
    k = coefs["kernels"][row]
    return k["a"] * feat.depth[kernel] + k["b"] * feat.u + k["c"]


class AutocpInfo(UserWarning):
    """Non-fatal autocp heads-up (e.g. borrowing a same-backend sibling's
    coefficients). Subclasses UserWarning so a plain filter still silences it."""


def coefs_path_for(arch: str) -> str | None:
    if arch not in BACKEND_OF:
        raise ValueError(f"unknown arch {arch!r}, expected one of {sorted(BACKEND_OF)}")
    path = os.path.join(COEFS_DIR, f"{arch}.csv")
    if os.path.exists(path):
        return path
    # A sibling on the same backend launches identically, so its rows apply; only
    # the numbers are off. Across backends they would be meaningless.
    for other, backend in BACKEND_OF.items():
        if other == arch or backend != BACKEND_OF[arch]:
            continue
        alt = os.path.join(COEFS_DIR, f"{other}.csv")
        if os.path.exists(alt):
            warnings.warn(
                f"autocp: no {arch}.csv; using {other}'s coefficients "
                f"({backend} launches the same kernels, so the decision stays "
                f"valid though tuned on different silicon). Fit {arch}.csv for "
                f"exact timings.",
                AutocpInfo, stacklevel=2,
            )
            return alt
    return None


def is_calibrated(arch: str) -> bool:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", AutocpInfo)
        return coefs_path_for(arch) is not None


def load_coefs(path: str | None = None, *, arch: str) -> dict:
    explicit = path is not None
    if path is None:
        path = coefs_path_for(arch)
        if path is None:
            raise ValueError(f"autocp has no coefficients for {arch}")
    backend = BACKEND_OF[arch]
    kernels: dict[str, dict[str, float]] = {}
    P = chunk = None
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            name = row["kernel"].strip()
            if name in kernels:
                raise ValueError(f"coefficient CSV defines row {name!r} twice: {path}")
            tagged = row.get("arch", "").strip()
            if tagged and tagged != arch:
                # A borrowed same-backend sibling (auto-resolved by
                # coefs_path_for) legitimately carries another arch tag; an
                # explicit path or a cross-backend file is a real mixup.
                if explicit or BACKEND_OF.get(tagged) != backend:
                    raise ValueError(
                        f"coefficient CSV is fitted for {tagged!r} but was "
                        f"loaded as {arch!r}: {path}")
            kernels[name] = {c: float(row[c]) if row.get(c) else 0.0
                             for c in COEF_COLUMNS}
            P, chunk = int(row["P"]), int(row["chunk"])
    if P is None:
        raise ValueError(f"coefficient CSV has no rows: {path}")

    missing = [r for r in coef_rows(backend, INFER_KERNELS) if r not in kernels]
    if missing:
        raise ValueError(
            f"coefficient CSV is missing rows {missing} needed on {arch} "
            f"({backend}): {path}")
    absent = [r for r in coef_rows(backend, KERNELS) if r not in kernels]
    if absent:
        warnings.warn(
            f"autocp: {path} has no rows {absent}; training-mode decisions on "
            f"{arch} will fall back to the heuristic path if they are priced.",
            RuntimeWarning, stacklevel=2,
        )
    return {"kernels": kernels, "P": P, "chunk": chunk,
            "arch": arch, "backend": backend}


# ---------------------------------------------------------------------------
# Structural features
# ---------------------------------------------------------------------------
def seq_chunks(cu_seqlens, chunk: int) -> list[int]:
    cu = list(cu_seqlens)
    return [math.ceil((cu[i + 1] - cu[i]) / chunk) for i in range(len(cu) - 1)]


def schedule_depth(runs, copies: int, P: int) -> float:
    P, copies = int(P), int(copies)
    if P < 1:
        raise ValueError(f"P (SM count) must be >= 1, got {P}")

    free = {0.0: P}  # free time -> how many SMs come free at it
    times = [0.0]    # min-heap over the distinct free times
    end = 0.0
    for d, count in runs:
        need = count * copies
        while need:
            t = times[0]
            n = free[t]
            k = n if n <= need else need
            if k == n:
                del free[t]
                heapq.heappop(times)
            else:
                free[t] = n - k
            t1 = t + d
            if t1 in free:
                free[t1] += k
            else:
                free[t1] = k
                heapq.heappush(times, t1)
            if t1 > end:
                end = t1
            need -= k
    return end


@dataclass(frozen=True)
class StructFeatures:

    S: int
    H: int
    P: int
    num_raw: int          # raw sequences
    num_partitions: int   # CP partitions (== cp_batch_size)
    u: float              # G = H * num_partitions, total CTAs
    depth: dict           # kernel -> schedule depth under the launch it takes

    @property
    def enable_cp(self) -> bool:
        return self.num_partitions > self.num_raw

    @property
    def shape(self) -> LaunchShape:
        return LaunchShape(H=self.H, n_part=self.num_partitions, P=self.P)


def warmup_from_gate_avg(avg_per_head, chunk: int,
                         tol: float = WARMUP_TOL) -> list[int]:
    out: list[int] = []
    for a in avg_per_head:
        if a >= -1e-12:
            out.append(math.inf)
        else:
            out.append(max(1, math.ceil(tol / (a * chunk))))
    return out


def struct_features(chunks, S: int, H: int, P: int, warmup_per_head,
                    is_train: bool = False, *, backend: str) -> StructFeatures:
    if len(warmup_per_head) != H:
        raise ValueError(
            f"warmup_per_head has {len(warmup_per_head)} entries, expected H={H}")

    fb, co = [], []
    for c in chunks:
        n = max(1, math.ceil(c / S))
        if n > 1:
            fb.append((S, n - 1))
        fb.append((c - S * (n - 1), 1))
        co.append((n, 1))
    n_part = sum(n for n, _ in co)  # corr depth *is* the sequence's partition count

    prep, bwd = [], []
    for depth, copies in Counter(min(k, S) for k in warmup_per_head).items():
        w = min(S, depth)
        for c in chunks:
            n = max(1, math.ceil(c / S))
            if not is_train:
                if n > 1:
                    prep.append((w, (n - 1) * copies))
                prep.append((0, copies))
                continue
            if n == 1:
                prep.append((0, copies))
                bwd.append((0, copies))
                continue
            rem = min(c - S * (n - 1), w)  # ragged partition can't warm past its len
            prep.append((w, (n - 1) * copies))
            prep.append((rem, copies))
            if n > 2:
                bwd.append((w, (n - 2) * copies))
            bwd.append((rem, copies))
            bwd.append((0, copies))

    runs = {"fb": fb, "co": co, "prep": prep, "bwd": bwd}
    shape = LaunchShape(H=H, n_part=n_part, P=P)
    memo: dict[tuple[str, int], float] = {}
    depths: dict[str, float] = {}
    for kernel, family in KERNEL_FAMILY.items():
        if family == "bwd" and not is_train:
            depths[kernel] = 0.0
            continue
        copies = (1 if family in ("prep", "bwd")
                  else launch_config(backend, kernel, shape).ways * H)
        key = (family, copies)
        if key not in memo:
            memo[key] = schedule_depth(runs[family], copies, P)
        depths[kernel] = memo[key]

    return StructFeatures(
        S=S, H=H, P=P,
        num_raw=len(chunks),
        num_partitions=n_part,
        u=H * n_part,
        depth=depths,
    )
'''},
    {"op": "create", "file": "fla-prefill/prefill_kernels/flashqla/ops/gated_delta_rule/qla_chunk/cp/comm.py", "content": r'''# Ported from flash_qla/ops/gated_delta_rule/chunk/cp/comm.py
#
# Verbatim except for package-relative import paths.
# Copyright (c) 2026 The Qwen team, Alibaba Group.
# Licensed under The MIT License [see LICENSE for details]
from __future__ import annotations

from typing import TYPE_CHECKING

import torch
import torch.distributed as dist

if TYPE_CHECKING:
    from torch.distributed import ProcessGroup


def all_gather_into_tensor(
    inp: torch.Tensor,
    out: torch.Tensor | None = None,
    group: "ProcessGroup | None" = None,
    async_op: bool = False,
):
    world_size = dist.get_world_size(group=group)
    if out is None:
        out = torch.empty(world_size, *inp.shape, device=inp.device, dtype=inp.dtype)
    handle = dist.all_gather_into_tensor(out, inp, group=group, async_op=async_op)
    return out, handle


def pack_hm(S_ext: torch.Tensor, M: torch.Tensor) -> torch.Tensor:
    assert S_ext.shape[:1] == M.shape[:1], (S_ext.shape, M.shape)
    return torch.cat([
        S_ext.reshape(-1).view(torch.uint8),
        M.reshape(-1).view(torch.uint8),
    ])


def unpack_hm(hm: torch.Tensor, S_ext_like: torch.Tensor, M_like: torch.Tensor):
    n_cards = hm.shape[0]
    split = S_ext_like.numel() * S_ext_like.element_size()
    total = split + M_like.numel() * M_like.element_size()
    assert hm.shape[1:] == (total,), (hm.shape, total)
    S_ext = hm[:, :split].contiguous().view(S_ext_like.dtype)
    M = hm[:, split:].contiguous().view(M_like.dtype)
    return (S_ext.reshape(n_cards, *S_ext_like.shape),
            M.reshape(n_cards, *M_like.shape))
'''},
    {"op": "create", "file": "fla-prefill/prefill_kernels/flashqla/ops/gated_delta_rule/qla_chunk/cp/context.py", "content": r'''# Ported from flash_qla/ops/gated_delta_rule/chunk/cp/context.py
#
# Verbatim except for package-relative import paths.
# Copyright (c) 2026 The Qwen team, Alibaba Group.
# Licensed under The MIT License [see LICENSE for details]
from __future__ import annotations

import math
import warnings
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
import torch.distributed as dist
import tilelang

from prefill_kernels.flashqla.utils import tensor_cache

from .autocp import current_arch, is_calibrated
from .autocp import decide as autocp_decide

if TYPE_CHECKING:
    from torch.distributed import ProcessGroup

ARCH = current_arch()

MULTI_PROCESSOR_COUNT = torch.cuda.get_device_properties().multi_processor_count


@dataclass
class FlashQLACPContext:
    # Two orthogonal flags select the CP mode:
    #   (is_inter, is_intra) = (T,F) pure inter | (F,T) pure intra |
    #   (T,T) inter+intra | (F,F) no CP. An inter+intra card whose intra split
    #   did not trigger degenerates to (T,F), i.e. behaves exactly like pure inter.
    is_inter: bool = False
    is_intra: bool = False

    # --- common ---
    cu_seqlens: torch.Tensor | None = None

    # --- inter-card ---
    group: "ProcessGroup | None" = None
    cu_seqlens_cpu: torch.Tensor | None = None 
    is_last_rank: bool | None = None
    pre_num_ranks: int | None = None
    is_first_rank: bool | None = None
    post_num_ranks: int | None = None
    conv1d_kernel_size: int | None = None
    pre_num_conv_tokens: int | None = None

    # --- intra-card ---
    intra_cp_cu_seqlens: torch.Tensor | None = None
    seq_map_r2c: torch.Tensor | None = None
    seq_map_c2r: torch.Tensor | None = None
    ht_mask: torch.Tensor | None = None
    ht_mask_bwd: torch.Tensor | None = None

    def copy_for_backward(self) -> "FlashQLACPContext":
        copied = FlashQLACPContext(
            is_inter=self.is_inter,
            is_intra=self.is_intra,
            group=self.group,
            cu_seqlens=self.cu_seqlens.clone() if self.cu_seqlens is not None else None,
            cu_seqlens_cpu=self.cu_seqlens_cpu.clone() if self.cu_seqlens_cpu is not None else None,
            is_last_rank=self.is_last_rank,
            pre_num_ranks=self.pre_num_ranks,
            is_first_rank=self.is_first_rank,
            post_num_ranks=self.post_num_ranks,
            conv1d_kernel_size=self.conv1d_kernel_size,
            pre_num_conv_tokens=self.pre_num_conv_tokens,
        )
        # carry the intra-level partition tensors whenever the intra split is active.
        if self.is_intra:
            copied.intra_cp_cu_seqlens = (
                self.intra_cp_cu_seqlens.clone() if self.intra_cp_cu_seqlens is not None else None
            )
            copied.seq_map_r2c = self.seq_map_r2c.clone() if self.seq_map_r2c is not None else None
            copied.seq_map_c2r = self.seq_map_c2r.clone() if self.seq_map_c2r is not None else None
            copied.ht_mask = self.ht_mask.clone() if self.ht_mask is not None else None
            copied.ht_mask_bwd = self.ht_mask_bwd.clone() if self.ht_mask_bwd is not None else None
        return copied

    @property
    def num_seqs(self) -> int:
        return 0 if self.cu_seqlens is None else len(self.cu_seqlens) - 1

    def get_fwd_scan_tensors(self, num_v_heads: int) -> tuple[torch.Tensor, torch.Tensor]:
        dev_idx = self.cu_seqlens.device.index
        return (
            _create_scan_seq_map(self.pre_num_ranks, dev_idx),
            _create_scan_fb_mask(self.pre_num_ranks, num_v_heads, dev_idx),
        )

    def get_bwd_scan_tensors(self, num_v_heads: int) -> tuple[torch.Tensor, torch.Tensor]:
        dev_idx = self.cu_seqlens.device.index
        return (
            _create_scan_seq_map(self.post_num_ranks, dev_idx),
            _create_scan_fb_mask(self.post_num_ranks, num_v_heads, dev_idx),
        )

def build_cp_context(
    cu_seqlens: torch.Tensor | None = None,
    *,
    enable_inter: bool = False,
    enable_intra: bool = False,
    group: "ProcessGroup | None" = None,
    num_v_heads: int | None = None,
    chunk_size: int | None = None,
    conv1d_kernel_size: int | None = None,
    cu_seqlens_cpu: torch.Tensor | None = None,
    g: torch.Tensor | None = None,
    is_train: bool = False,
    force_intra_cp: bool = False,
) -> FlashQLACPContext:
    """Unified CP-context builder over the canonical ``(cu_seqlens, num_v_heads)``.
    ``enable_inter``/``enable_intra`` select the mode: (T,F) pure inter | (F,T) pure
    intra | (T,T) inter+intra | (F,F) no CP.

    - inter needs ``group``.
    - intra needs ``cu_seqlens`` (varlen), ``chunk_size`` and ``num_v_heads``.
    - ``is_train`` picks the intra decision's cost regime. It keys off the *step*, not
      the pass: a training step's forward and backward must reach the same decision,
      otherwise the two passes disagree on the partitioning.
    - ``g`` lets the calibrated model see the per-head decay, so a gated/SWA head whose
      warmup covers only the recent chunks is costed as such. Only read on arches where
      :data:`AUTOCP_MODEL` holds; the heuristic ignores it. Opt-in, and not used by the
      chunk driver's automatic path: it joins the ``tensor_cache`` key, so a caller that
      passes a fresh ``g`` every step gets a miss every step -- one device sync per call
      to read the gate, and no CUDA graph capture (a miss under capture asserts).
    - ``force_intra_cp`` bypasses the intra decision and always splits, for tests and
      profiling that need the intra path on configurations it would skip.
    """
    if enable_inter and enable_intra:
        assert group is not None and chunk_size is not None and num_v_heads is not None
        # inter split -> local per-card cu_seqlens + rank topology; then intra split
        # over that local sequence; merge both field groups into one context.
        inter_ctx = _calc_inter_cp_seqs(
            cu_seqlens, cu_seqlens_cpu=cu_seqlens_cpu, group=group,
            conv1d_kernel_size=conv1d_kernel_size,
        )
        intra_ctx = _calc_intra_cp_seqs(
            raw_cu_seqlens=inter_ctx.cu_seqlens, chunk_size=chunk_size,
            num_v_heads=num_v_heads, g=g if AUTOCP_MODEL else None,
            is_train=is_train, force_intra_cp=force_intra_cp,
        )
        return FlashQLACPContext(
            is_inter=True,
            is_intra=intra_ctx.is_intra,
            cu_seqlens=inter_ctx.cu_seqlens,
            group=inter_ctx.group,
            cu_seqlens_cpu=inter_ctx.cu_seqlens_cpu,
            is_last_rank=inter_ctx.is_last_rank,
            pre_num_ranks=inter_ctx.pre_num_ranks,
            is_first_rank=inter_ctx.is_first_rank,
            post_num_ranks=inter_ctx.post_num_ranks,
            conv1d_kernel_size=inter_ctx.conv1d_kernel_size,
            pre_num_conv_tokens=inter_ctx.pre_num_conv_tokens,
            intra_cp_cu_seqlens=intra_ctx.intra_cp_cu_seqlens,
            seq_map_r2c=intra_ctx.seq_map_r2c,
            seq_map_c2r=intra_ctx.seq_map_c2r,
            ht_mask=intra_ctx.ht_mask,
            ht_mask_bwd=intra_ctx.ht_mask_bwd,
        )

    if enable_inter:
        assert group is not None
        return _calc_inter_cp_seqs(
            cu_seqlens, cu_seqlens_cpu=cu_seqlens_cpu, group=group,
            conv1d_kernel_size=conv1d_kernel_size,
        )

    if enable_intra:
        assert cu_seqlens is not None and chunk_size is not None and num_v_heads is not None
        return _calc_intra_cp_seqs(
            raw_cu_seqlens=cu_seqlens, chunk_size=chunk_size,
            num_v_heads=num_v_heads, g=g if AUTOCP_MODEL else None,
            is_train=is_train, force_intra_cp=force_intra_cp,
        )

    return FlashQLACPContext(cu_seqlens=cu_seqlens)

# ---------------------------------------------------------------------------
# build inter-card context
# ---------------------------------------------------------------------------
@tensor_cache
def _calc_inter_cp_seqs(
    cu_seqlens: torch.LongTensor,
    cu_seqlens_cpu: torch.LongTensor | None = None,
    world_size: int | None = None,
    rank: int | None = None,
    group: "dist.ProcessGroup | None" = None,
    conv1d_kernel_size: int | None = None,
) -> FlashQLACPContext:
    if world_size is None:
        assert group is not None
        world_size = dist.get_world_size(group=group)
        rank = dist.get_rank(group=group)

    if cu_seqlens_cpu is None:
        cu_seqlens_cpu = cu_seqlens.cpu()
    cu_seqlens_cpu = cu_seqlens_cpu.to(dtype=torch.long)

    total_tokens = cu_seqlens_cpu[-1].item()
    assert total_tokens % world_size == 0, (
        f"inter-card CP requires total tokens ({total_tokens}) divisible by "
        f"world_size ({world_size}); pad/reshape the global sequence to a multiple of world_size."
    )
    part_len = total_tokens // world_size
    rank_start = part_len * rank
    rank_end = rank_start + part_len

    start_seq_idx = torch.searchsorted(cu_seqlens_cpu[1:], rank_start, side="right")
    end_seq_idx = torch.searchsorted(cu_seqlens_cpu[:-1], rank_end, side="left")
    subset_cu_seqlens = cu_seqlens_cpu[start_seq_idx: end_seq_idx + 1]

    local_cu_seqlens_cpu = (
        subset_cu_seqlens.clamp(min=rank_start, max=rank_end) - rank_start
    ).unique_consecutive().to(torch.int32)
    local_cu_seqlens_gpu = local_cu_seqlens_cpu.to(
        device=cu_seqlens.device, non_blocking=True)

    first_seq_global_start = cu_seqlens_cpu[start_seq_idx].item()
    last_seq_global_end = cu_seqlens_cpu[end_seq_idx].item()

    pre_num_conv_tokens = max(0, rank_start - first_seq_global_start)

    first_rank_of_first_seq = first_seq_global_start // part_len
    pre_num_ranks = rank - first_rank_of_first_seq
    is_first_rank = (rank == first_rank_of_first_seq)

    last_rank_of_last_seq = (last_seq_global_end - 1) // part_len
    post_num_ranks = last_rank_of_last_seq - rank
    is_last_rank = (rank == last_rank_of_last_seq)

    return FlashQLACPContext(
        is_inter=True,
        group=group,
        cu_seqlens=local_cu_seqlens_gpu,
        cu_seqlens_cpu=local_cu_seqlens_cpu,
        is_last_rank=is_last_rank,
        pre_num_ranks=pre_num_ranks,
        is_first_rank=is_first_rank,
        post_num_ranks=post_num_ranks,
        conv1d_kernel_size=conv1d_kernel_size,
        pre_num_conv_tokens=pre_num_conv_tokens,
    )

# ---------------------------------------------------------------------------
# build intra-card context
# ---------------------------------------------------------------------------
AUTOCP_MODEL = is_calibrated(ARCH)


def _heuristic_intra_cp(num_chunks: list[int], H: int,
                        is_train: bool) -> tuple[bool, int]:
    # Latency model: T = a·L_cp + b·(B·H·Lc/P) / L_cp + c
    # Minimizing T yields the theoretical optimum: L_cp* ∝ √(B·H·Lc / P), where P = MULTI_PROCESSOR_COUNT, L_cp = max_local_chunks
    # Scaled by empirical factor (3) and aligned to the nearest power of 2 for optimal SM scheduling & memory alignment.

    max_local_chunks = 2 ** round(
        math.log2(math.sqrt(H * sum(num_chunks) / MULTI_PROCESSOR_COUNT) * 3)
    )

    # Set min to 4 to ensure multi-stage pipelining in fused_gdr;
    max_local_chunks = max(max_local_chunks, 4)

    # Disable CP when sequences are too short or B * H naturally saturates SM occupancy.
    # CP has fixed overhead (warmup + correct_initial_states) that only pays off
    # when the longest sequence has enough chunks to amortize the cost.

    Be = sum(num_chunks) / max(num_chunks)

    if ARCH in ("sm90", "sm120", "sm121"):
        use_cp = Be * H <= 40 or (Be * H <= 56 and max(num_chunks) >= 128)
    elif ARCH in ("sm100", "sm103"):
        if is_train:
            use_cp = Be * H <= 56 and max(num_chunks) >= 16
        else:
            use_cp = (Be * H <= 56 and max(num_chunks) >= 256) or (
                Be * H <= 32 and max(num_chunks) >= 192
            )
    else:
        raise ValueError(f"no CP heuristic for {ARCH}")

    return use_cp, max_local_chunks


def _build_intra_cp_context(
    raw_cu_seqlens: torch.LongTensor,
    chunk_size: int,
    num_chunks: list[int],
    max_local_chunks: int,
) -> FlashQLACPContext:
    device = raw_cu_seqlens.device
    seqlen_dtype = raw_cu_seqlens.dtype
    raw_cu_seqlens_list = raw_cu_seqlens.tolist()

    cp_cu_seqlens = []
    ht_mask = []
    ht_mask_bwd = []
    seq_map_c2r = []
    seq_map_r2c = [0]
    max_local_tokens = max_local_chunks * chunk_size
    for i, c in enumerate(num_chunks):
        s = raw_cu_seqlens_list[i]
        e = raw_cu_seqlens_list[i + 1]
        if c > max_local_chunks:
            first = True
            while s < e:
                cp_cu_seqlens.append(s)
                ht_mask.append(False)
                ht_mask_bwd.append(first)
                first = False
                seq_map_c2r.append(i)
                s += max_local_tokens
            ht_mask[-1] = True
        else:
            cp_cu_seqlens.append(s)
            ht_mask.append(True)
            ht_mask_bwd.append(True)
            seq_map_c2r.append(i)
        seq_map_r2c.append(len(cp_cu_seqlens))
    cp_cu_seqlens.append(raw_cu_seqlens_list[-1])

    cp_cu_seqlens = torch.tensor(
        cp_cu_seqlens, dtype=seqlen_dtype, device=device, requires_grad=False
    )
    seq_map_c2r = torch.tensor(seq_map_c2r, dtype=seqlen_dtype, device=device)
    seq_map_r2c = torch.tensor(
        seq_map_r2c, dtype=seqlen_dtype, device=device, requires_grad=False
    )
    ht_mask = torch.tensor(
        ht_mask, dtype=torch.bool, device=device, requires_grad=False
    )
    ht_mask_bwd = torch.tensor(
        ht_mask_bwd, dtype=torch.bool, device=device, requires_grad=False
    )

    return FlashQLACPContext(
        is_intra=True,
        cu_seqlens=raw_cu_seqlens,
        intra_cp_cu_seqlens=cp_cu_seqlens,
        seq_map_r2c=seq_map_r2c,
        seq_map_c2r=seq_map_c2r,
        ht_mask=ht_mask,
        ht_mask_bwd=ht_mask_bwd,
    )


@tensor_cache
def _calc_intra_cp_seqs(
    raw_cu_seqlens: torch.LongTensor,
    chunk_size: int,
    num_v_heads: int,
    g: torch.Tensor | None = None,
    is_train: bool = False,
    force_intra_cp: bool = False,
) -> FlashQLACPContext:
    raw_cu_seqlens_list = raw_cu_seqlens.tolist()
    seqlens = [raw_cu_seqlens_list[i + 1] - raw_cu_seqlens_list[i]
               for i in range(len(raw_cu_seqlens_list) - 1)]
    num_chunks = [tilelang.cdiv(x, chunk_size) for x in seqlens]

    if AUTOCP_MODEL:
        use_cp, max_local_chunks = autocp_decide(
            num_chunks=num_chunks, num_v_heads=num_v_heads,
            P=MULTI_PROCESSOR_COUNT, chunk=chunk_size, is_train=is_train, g=g,
        )
    else:
        warnings.warn(
            "AUTOCP_MODEL is disabled; falling back to the heuristic intra-CP "
            "rule instead of the calibrated autocp model. Enable AUTOCP_MODEL "
            "for accurate CP decisions.",
            RuntimeWarning, stacklevel=2,
        )
        use_cp, max_local_chunks = _heuristic_intra_cp(
            num_chunks, num_v_heads, is_train)

    if force_intra_cp and not use_cp:
        use_cp = True
        if max_local_chunks is None:
            _, max_local_chunks = _heuristic_intra_cp(
                num_chunks, num_v_heads, is_train)

    if not use_cp:
        return FlashQLACPContext(is_intra=False, cu_seqlens=raw_cu_seqlens)

    return _build_intra_cp_context(
        raw_cu_seqlens, chunk_size, num_chunks, max_local_chunks)


# ---------------------------------------------------------------------------
# indexing tensors generation
# ---------------------------------------------------------------------------
@tensor_cache
def _create_cu_seqlens(
    batch_size: int,
    num_tokens: int,
    device_idx: int,
):
    return (
        torch.arange((batch_size + 1), dtype=torch.int32, device=f"cuda:{device_idx}")
        * num_tokens
    )


@tensor_cache
def _create_scan_seq_map(num_ranks: int, device_idx: int) -> torch.Tensor:
    seq_map = torch.zeros(2, dtype=torch.int32, device=f"cuda:{device_idx}")
    seq_map[1] = num_ranks + 1
    return seq_map


@tensor_cache
def _create_scan_fb_mask(num_ranks: int, num_v_heads: int, device_idx: int) -> torch.Tensor:
    return torch.ones((num_ranks + 1, num_v_heads), dtype=torch.bool, device=f"cuda:{device_idx}")'''},
    {"op": "create", "file": "fla-prefill/prefill_kernels/flashqla/ops/gated_delta_rule/qla_chunk/cp/preprocess.py", "content": r'''# Ported from flash_qla/ops/gated_delta_rule/chunk/cp/preprocess.py
#
# Verbatim except for package-relative import paths.
# Copyright (c) 2026 The Qwen team, Alibaba Group.
# Licensed under The MIT License [see LICENSE for details]
from __future__ import annotations

import warnings
from dataclasses import dataclass

import torch
import torch.distributed as dist

from .comm import all_gather_into_tensor, pack_hm, unpack_hm

@dataclass
class CPCache:
    h0: torch.Tensor | None = None            # fwd-corrected initial state fed to the main kernel
    mt: torch.Tensor | None = None            # per-chunk M (is_intra)
    m_first: torch.Tensor | None = None       # per-seq first-seq M, for the bwd inter gather (is_inter)
    fallback_bwd: torch.Tensor | None = None      # pure-intra bwd fallback mask
    num_warmup_bwd: torch.Tensor | None = None    # pure-intra bwd warmup counts


def _assert_inter_intra_supported(is_inter, is_intra, aggregate_card_state):
    """Combined inter+intra CP needs ``aggregate_card_state``, which only the
    SM100/SM103 kernels provide so far. Fail loudly instead of on a ``None`` call."""
    if is_inter and is_intra and aggregate_card_state is None:
        raise NotImplementedError(
            "Combined inter+intra CP requires `aggregate_card_state`, which is not "
            "implemented for this architecture (SM100/SM103 only). Use pure inter-card "
            "CP (build_cp_context(..., enable_inter=True)) or pure intra-card CP instead."
        )


# ---------------------------------------------------------------------------
# shared inter correction: gather this card's boundary (h, M) with its neighbours and
# correct it into a per-seq card state (fwd) / terminal grad (bwd).
# ---------------------------------------------------------------------------
def _inter_correct_fwd(h_seq, m_seq, initial_state, cp_context, state_v_first):
    """Gather per-seq (h, M) over the ``pre`` cards sharing this card's first local
    sequence and correct it; returns the per-seq card_h0 with seq[0] corrected (seq[1:]
    keep ``initial_state``). On the first rank the card_h0 is just ``initial_state``."""
    from prefill_kernels.flashqla.ops.gated_delta_rule.qla_chunk import correct_initial_states

    Hv = h_seq.shape[1]
    hm = pack_hm(h_seq[-1], m_seq[-1])
    ag_hm, _ = all_gather_into_tensor(hm, group=cp_context.group)
    rank = dist.get_rank(group=cp_context.group)
    pre = cp_context.pre_num_ranks
    h_buf, m_buf = unpack_hm(ag_hm[rank - pre: rank + 1], h_seq[-1], m_seq[-1])

    if cp_context.is_first_rank:
        return initial_state

    seq_map, fb_mask = cp_context.get_fwd_scan_tensors(Hv)
    cp_h0_all = correct_initial_states(
        raw_h0=None, ht_buffer=h_buf, mt_buffer=m_buf,
        fallback_mask=fb_mask, seq_map_r2c=seq_map, state_v_first=state_v_first,
    )
    if initial_state is None:
        card_h0 = torch.zeros(h_seq.shape, dtype=torch.float32, device=h_seq.device)
    else:
        card_h0 = initial_state.clone()
    card_h0[0] = cp_h0_all[h_buf.shape[0] - 1]
    return card_h0


def _inter_correct_bwd(dh_seq, m_first, dht, cp_context, state_v_first):
    """Gather per-seq dh over the ``post`` cards sharing this card's last local
    sequence and correct it; returns the per-seq terminal grad with seq[-1] set from
    the following cards (or ``dht`` unchanged when there is nothing to correct)."""
    from prefill_kernels.flashqla.ops.gated_delta_rule.qla_chunk import correct_terminal_states

    Hv = dh_seq.shape[1]
    N = dh_seq.shape[0]
    hm = pack_hm(dh_seq[0], m_first)
    ag_hm, _ = all_gather_into_tensor(hm, group=cp_context.group)
    rank = dist.get_rank(group=cp_context.group)
    post = cp_context.post_num_ranks
    dh_buf, m_buf = unpack_hm(ag_hm[rank: rank + 1 + post], dh_seq[0], m_first)

    if dht is None and cp_context.is_last_rank:
        return None
    card_dht = torch.zeros(dh_seq.shape, dtype=torch.float32, device=dh_seq.device) if dht is None else dht.clone()
    if not cp_context.is_last_rank:
        seq_map, fb_mask = cp_context.get_bwd_scan_tensors(Hv)
        cp_dht_all = correct_terminal_states(
            raw_dht=None, dht_buffer=dh_buf, mt_buffer=m_buf,
            fallback_mask=fb_mask, seq_map_r2c=seq_map, state_v_first=state_v_first,
        )
        card_dht[N - 1] = cp_dht_all[0]
    return card_dht


# ---------------------------------------------------------------------------
# forward
# ---------------------------------------------------------------------------
def cp_preprocess_fwd(
    cp_context,
    k: torch.Tensor,
    v: torch.Tensor,
    a: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    initial_state: torch.Tensor | None,
    state_v_first: bool,
    enable_fwd_cp_cache: bool,
):
    from prefill_kernels.flashqla.ops.gated_delta_rule.qla_chunk import (
        fused_gdr_h, correct_initial_states, aggregate_card_state,
        get_warmup_chunks, get_warmup_chunks_bidi,
    )

    is_inter, is_intra = cp_context.is_inter, cp_context.is_intra
    if not is_inter and not is_intra:
        return initial_state, None
    _assert_inter_intra_supported(is_inter, is_intra, aggregate_card_state)

    Hv = v.shape[2]
    chunk_size = a.shape[-1]
    fallback = num_warmup_bwd = fallback_bwd = None

    # --- Stage 1: prepare_h ---
    if is_intra:
        cp_cu = cp_context.intra_cp_cu_seqlens
        seq_map_r2c = cp_context.seq_map_r2c
        if enable_fwd_cp_cache or is_inter:
            num_warmup, num_warmup_bwd, fallback, fallback_bwd = get_warmup_chunks_bidi(
                g=g, cu_seqlens=cp_cu, ht_mask_fwd=cp_context.ht_mask,
                ht_mask_bwd=cp_context.ht_mask_bwd, chunk_size=chunk_size,
                seq_map_r2c=seq_map_r2c, force_inter_boundaries=is_inter,
            )
        else:
            num_warmup, fallback = get_warmup_chunks(
                g=g, cu_seqlens=cp_cu, ht_mask=cp_context.ht_mask, chunk_size=chunk_size,
            )
        _, ht, mt = fused_gdr_h(
            k=k, v=v, a=a, g=g, b=beta, initial_state=None,
            output_final_state=True, output_h=False, cu_seqlens=cp_cu,
            num_warmup_chunks=num_warmup, state_v_first=state_v_first,
        )
    else:
        cu = cp_context.cu_seqlens
        cu_cpu = cp_context.cu_seqlens_cpu.tolist()
        N = len(cu_cpu) - 1
        num_warmup = torch.zeros((N, Hv), dtype=cu.dtype, device=k.device)
        num_warmup[-1, :] = (cu_cpu[-1] - cu_cpu[-2] + chunk_size - 1) // chunk_size
        if N > 1:
            num_warmup[0, :] = (cu_cpu[1] - cu_cpu[0] + chunk_size - 1) // chunk_size
        _, ht, mt = fused_gdr_h(
            k=k, v=v, a=a, g=g, b=beta, initial_state=initial_state,
            output_final_state=True, output_h=False, cu_seqlens=cu,
            num_warmup_chunks=num_warmup, state_v_first=state_v_first,
        )

    # --- Stage 2: inter correction ---
    if is_inter:
        if is_intra:
            raw_h0 = initial_state
            if raw_h0 is not None and not cp_context.is_first_rank:
                raw_h0 = raw_h0.clone()
                raw_h0[0] = 0
            h_seq, m_seq = aggregate_card_state(
                ht, mt, fallback, seq_map_r2c, raw_h0=raw_h0,
                state_v_first=state_v_first, compute_m=True,
            )
        else:
            h_seq, m_seq = ht, mt
        card_h0 = _inter_correct_fwd(h_seq, m_seq, initial_state, cp_context, state_v_first)
    else:
        card_h0 = initial_state

    # --- Stage 3: intra correct ---
    if is_intra:
        cp_h0 = correct_initial_states(
            raw_h0=card_h0, ht_buffer=ht, mt_buffer=mt,
            fallback_mask=fallback, seq_map_r2c=seq_map_r2c, state_v_first=state_v_first,
        )
    else:
        cp_h0 = card_h0

    if is_intra and not is_inter and not enable_fwd_cp_cache:
        return cp_h0, None   # pure intra, uncached -> backward recomputes

    cp_cache = CPCache(
        h0=cp_h0,
        mt=mt if is_intra else None,
        m_first=m_seq[0] if is_inter else None,
        fallback_bwd=fallback_bwd,
        num_warmup_bwd=num_warmup_bwd,
    )
    return cp_h0, cp_cache


# ---------------------------------------------------------------------------
# backward
# ---------------------------------------------------------------------------
def cp_preprocess_bwd(
    cp_context,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    a: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    do: torch.Tensor,
    dht: torch.Tensor | None,
    scale: float,
    initial_state: torch.Tensor | None,
    state_v_first: bool,
    cp_cache,
):
    from prefill_kernels.flashqla.ops.gated_delta_rule.qla_chunk import (
        fused_gdr_h, fused_gdr_dh, correct_initial_states, correct_terminal_states,
        aggregate_card_state, get_warmup_chunks_bidi,
    )

    is_inter, is_intra = cp_context.is_inter, cp_context.is_intra
    if not is_inter and not is_intra:
        return initial_state, dht
    _assert_inter_intra_supported(is_inter, is_intra, aggregate_card_state)

    if fused_gdr_dh is None:
        raise NotImplementedError(
            "Backward pass (CP) is not implemented for SM120 (Blackwell). "
            "Only forward pass is supported on this architecture."
        )

    Hv = v.shape[2]
    chunk_size = a.shape[-1]
    mt = fallback = None

    # --- Stage 1: prepare_dh (recover the fwd-cached h0/mt first) ---
    if is_intra:
        cp_cu = cp_context.intra_cp_cu_seqlens
        seq_map_r2c = cp_context.seq_map_r2c
        # inter+intra has no recompute path -- the fwd cache is mandatory there.
        use_cache = is_inter or cp_cache is not None
        if use_cache and not is_inter:
            # The cache was sized by the forward partitioning; everything below indexes
            # it against this pass's. A mismatch reads past the end of h0 / mt (tilelang
            # does no bounds checking), so drop the stale cache and rebuild.
            n_part = cp_cu.numel() - 1
            if cp_cache.h0.shape[0] != n_part or cp_cache.mt.shape[0] != n_part:
                warnings.warn(
                    "forward CP cache does not match the backward partitioning "
                    f"(h0 {cp_cache.h0.shape[0]} rows, mt {cp_cache.mt.shape[0]}, "
                    f"pass has {n_part} CP partitions); ignoring the cache and "
                    "recomputing.",
                    RuntimeWarning, stacklevel=2,
                )
                use_cache = False
        if use_cache:
            cp_h0, mt = cp_cache.h0, cp_cache.mt
            num_warmup, fallback = cp_cache.num_warmup_bwd, cp_cache.fallback_bwd
        else:
            # pure intra, uncached -> recompute fwd h0/mt + bwd warmup.
            num_warmup_h, num_warmup, fallback_fwd, fallback = get_warmup_chunks_bidi(
                g=g, cu_seqlens=cp_cu, ht_mask_fwd=cp_context.ht_mask,
                ht_mask_bwd=cp_context.ht_mask_bwd, chunk_size=chunk_size,
            )
            _, ht_b, mt = fused_gdr_h(
                k=k, v=v, a=a, g=g, b=beta, initial_state=None,
                output_final_state=True, output_h=False, cu_seqlens=cp_cu,
                num_warmup_chunks=num_warmup_h, state_v_first=state_v_first,
            )
            cp_h0 = correct_initial_states(
                raw_h0=initial_state, ht_buffer=ht_b, mt_buffer=mt,
                fallback_mask=fallback_fwd, seq_map_r2c=seq_map_r2c, state_v_first=state_v_first,
            )
        _, dh = fused_gdr_dh(
            q=q, k=k, a=a, g=g, b=beta, do=do, dht=None,
            output_dh0=True, output_dh=False, scale=scale, cu_seqlens=cp_cu,
            num_warmup_chunks=num_warmup, state_v_first=state_v_first,
        )
    else:
        cu = cp_context.cu_seqlens
        cu_cpu = cp_context.cu_seqlens_cpu.tolist()
        N = len(cu_cpu) - 1
        cp_h0 = cp_cache.h0
        num_warmup = torch.zeros((N, Hv), dtype=cu.dtype, device=k.device)
        num_warmup[0, :] = (cu_cpu[1] - cu_cpu[0] + chunk_size - 1) // chunk_size
        _, dh = fused_gdr_dh(
            q=q, k=k, a=a, g=g, b=beta, do=do, dht=dht,
            output_dh0=True, output_dh=False, scale=scale, cu_seqlens=cu,
            num_warmup_chunks=num_warmup, state_v_first=state_v_first,
        )

    # --- Stage 2: inter correction ---
    if is_inter:
        if is_intra:
            raw_dht = dht
            if raw_dht is not None and not cp_context.is_last_rank:
                raw_dht = raw_dht.clone()
                raw_dht[-1] = 0
            # aggregate (reverse) -> per-seq dh; m_card is the fwd M product (cached).
            dh_seq, _ = aggregate_card_state(
                dh, mt, fallback, seq_map_r2c, raw_h0=raw_dht,
                state_v_first=state_v_first, reverse=True, transpose_m=True, compute_m=False,
            )
        else:
            dh_seq = dh
        card_dht = _inter_correct_bwd(dh_seq, cp_cache.m_first, dht, cp_context, state_v_first)
    else:
        card_dht = dht

    # --- Stage 3: intra correct ---
    if is_intra:
        cp_dht = correct_terminal_states(
            raw_dht=card_dht, dht_buffer=dh, mt_buffer=mt,
            fallback_mask=fallback, seq_map_r2c=seq_map_r2c, state_v_first=state_v_first,
        )
    else:
        cp_dht = card_dht

    return cp_h0, cp_dht
'''},
    {"op": "create", "file": "fla-prefill/prefill_kernels/flashqla/ops/gated_delta_rule/qla_chunk/hopper/__init__.py", "content": r'''# Ported from flash_qla/ops/gated_delta_rule/chunk/hopper/__init__.py
#
# Verbatim except for package-relative import paths.
# Copyright (c) 2026 The Qwen team, Alibaba Group.
# Licensed under The MIT License [see LICENSE for details]

from .fused_fwd import fused_gdr_fwd
from .fused_bwd import fused_gdr_bwd
from .prepare_h import fused_gdr_h
from .kkt_solve import kkt_solve
from .cp_fwd import (
    get_warmup_chunks, get_warmup_chunks_bidi, correct_initial_states,
    correct_terminal_states, aggregate_card_state,
)


__all__ = [
    "fused_gdr_fwd",
    "fused_gdr_bwd",
    "fused_gdr_h",
    "kkt_solve",
    "get_warmup_chunks",
    "get_warmup_chunks_bidi",
    "correct_initial_states",
    "correct_terminal_states",
    "aggregate_card_state",
]
'''},
    {"op": "create", "file": "fla-prefill/prefill_kernels/flashqla/ops/gated_delta_rule/qla_chunk/hopper/cp_bwd.py", "content": r'''# Ported from flash_qla/ops/gated_delta_rule/chunk/hopper/cp_bwd.py
#
# Verbatim except for package-relative import paths.
# Copyright (c) 2026 The Qwen team, Alibaba Group.
# Licensed under The MIT License [see LICENSE for details]

import torch
import tilelang
import tilelang.language as T

from prefill_kernels.flashqla.utils import prepare_chunk_offsets


@tilelang.jit(
    pass_configs={
        tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: True,
    },
)
def tilelang_prepare_dh_ws(
    H,
    Hg,
    DK,
    DV,
    chunk_size,
    scale,
    accum_dtype,
    qkva_dtype,
    g_dtype,
    b_dtype,
    dht_dtype,
    dh_dtype,
    o_dtype,
    seqlen_dtype,
    use_dht,
    store_dh0,
    store_dh,
    is_varlen,
    is_cp,
    state_v_first,
    num_stages=2,
):
    batch_size = T.dynamic("batch_size")
    num_tokens = T.dynamic("num_tokens")
    num_chunks = T.dynamic("num_chunks")
    block_S = chunk_size

    if is_varlen:
        q_shape = (1, num_tokens, Hg, DK)
        k_shape = (1, num_tokens, Hg, DK)
        a_shape = (1, num_tokens, H, chunk_size)
        g_shape = (1, num_tokens, H)
        b_shape = (1, num_tokens, H)
        do_shape = (1, num_tokens, H, DV)
        dh_shape = (
            (1, num_chunks, H, DV, DK)
            if state_v_first
            else (1, num_chunks, H, DK, DV)
        )
    else:
        q_shape = (batch_size, num_tokens, Hg, DK)
        k_shape = (batch_size, num_tokens, Hg, DK)
        a_shape = (batch_size, num_tokens, H, chunk_size)
        g_shape = (batch_size, num_tokens, H)
        b_shape = (batch_size, num_tokens, H)
        do_shape = (batch_size, num_tokens, H, DV)
        dh_shape = (
            (batch_size, num_chunks, H, DV, DK)
            if state_v_first
            else (batch_size, num_chunks, H, DK, DV)
        )
    dht_shape = (
        (batch_size, H, DV, DK)
        if state_v_first
        else (batch_size, H, DK, DV)
    )
    dh0_shape = (
        (batch_size, H, DV, DK)
        if state_v_first
        else (batch_size, H, DK, DV)
    )

    @T.prim_func
    def tilelang_prepare_dh_kernel(
        q: T.Tensor(q_shape, dtype=qkva_dtype),
        k: T.Tensor(k_shape, dtype=qkva_dtype),
        a: T.Tensor(a_shape, dtype=qkva_dtype),
        g: T.Tensor(g_shape, dtype=g_dtype),
        b: T.Tensor(b_shape, dtype=b_dtype),
        do: T.Tensor(do_shape, dtype=o_dtype),
        dht: T.Tensor(dht_shape, dtype=dht_dtype),
        cu_seqlens: T.Tensor([batch_size + 1], dtype=seqlen_dtype),
        chunk_offsets: T.Tensor([batch_size + 1], dtype=seqlen_dtype),
        num_warmup_chunks: T.Tensor([batch_size, H], dtype=seqlen_dtype),
        dh: T.Tensor(dh_shape, dtype=dh_dtype),
        dh0: T.Tensor(dh0_shape, dtype=accum_dtype),
    ):
        with T.Kernel(batch_size * H, threads=512) as (bbh,):
            bb, bh = bbh // H, bbh % H
            bhg = bh // (H // Hg)

            batch_idx = T.alloc_var("int32")
            seq_start_idx = T.alloc_var("int32")
            seq_end_idx = T.alloc_var("int32")
            chunk_start_idx = T.alloc_var("int32")

            batch_idx = 0 if is_varlen else bb
            seq_start_idx = cu_seqlens[bb] if is_varlen else 0
            seq_end_idx = cu_seqlens[bb + 1] if is_varlen else num_tokens
            chunk_start_idx = chunk_offsets[bb] if is_varlen else 0

            num_iters = T.alloc_var("int32")
            num_iters = (
                num_warmup_chunks[bb, bh]
                if is_cp
                else T.ceildiv(seq_end_idx - seq_start_idx, block_S)
            )

            # ===== Staged shared memory (pipeline) =====
            k_shared = T.alloc_shared(
                (num_stages, block_S, DK), dtype=qkva_dtype
            )
            q_shared = T.alloc_shared(
                (num_stages, block_S, DK), dtype=qkva_dtype
            )
            a_shared = T.alloc_shared(
                (num_stages, block_S, block_S), dtype=qkva_dtype
            )
            do_shared = T.alloc_shared(
                (num_stages, block_S, DV), dtype=o_dtype
            )
            g_shared = T.alloc_shared(
                (num_stages, block_S), dtype=accum_dtype, scope="shared"
            )
            b_shared = T.alloc_shared(
                (num_stages, block_S), dtype=accum_dtype, scope="shared"
            )

            # ===== Communication buffers =====
            dh_shared = T.alloc_shared(
                (DV, DK) if state_v_first else (DK, DV),
                dtype=qkva_dtype,
            )
            x_shared = T.alloc_shared((block_S, DK), dtype=qkva_dtype)
            y_shared = T.alloc_shared((block_S, DV), dtype=qkva_dtype)
            p_shared = T.alloc_shared((block_S, block_S), dtype=qkva_dtype)

            # ===== Fragments =====
            dh_fragment = T.alloc_fragment(
                (DV, DK) if state_v_first else (DK, DV),
                dtype=accum_dtype,
            )
            xy_fragment = T.alloc_fragment((block_S, DK), dtype=accum_dtype)
            p_fragment = T.alloc_fragment((block_S, block_S), dtype=accum_dtype)
            r_fragment = T.alloc_fragment((block_S, DK), dtype=accum_dtype)
            g_last_local_dh = T.alloc_local((1), dtype=accum_dtype)
            g_last_local_y = T.alloc_local((1), dtype=accum_dtype)

            # ===== Pipeline barriers =====
            data_is_ready = T.alloc_barrier(arrive_count=[96] * num_stages)
            data_is_free = T.alloc_barrier(arrive_count=[384] * num_stages)

            # ===== Compute barriers =====
            # bar_0: full sync (3 consumers 128 each + P3 32)
            bar_0 = T.alloc_barrier(arrive_count=416)
            # bar_1: stage 0 done (Consumer_PR 128 + Consumer_XY 128)
            bar_1 = T.alloc_barrier(arrive_count=256)
            # bar_2: stage 1 done (Consumer_PR 128 + Consumer_XY 128)
            bar_2 = T.alloc_barrier(arrive_count=256)
            # bar_3: stage 2 done (Consumer_dh 128 + Consumer_PR 128)
            bar_3 = T.alloc_barrier(arrive_count=256)
            # bar_4: stage 3 done (Consumer_dh 128 + Consumer_PR 128 + Consumer_XY 128)
            bar_4 = T.alloc_barrier(arrive_count=384)
            # bar_5: stage 4 done (Consumer_dh 128 + Consumer_XY 128)
            bar_5 = T.alloc_barrier(arrive_count=256)

            T.use_swizzle(10)

            tx = T.get_thread_binding()

            PRODUCER_NREG = 24
            CONSUMER_DH_NREG = 160
            CONSUMER_XY_NREG = 128
            CONSUMER_PR_NREG = 128

            if tx < 128:
                # ============ Consumer_dh ============
                # Owns dh_fragment accumulator.
                # Phase 1: dh = g_last * dh + X^T @ Y
                # Phase 2: dh += R^T @ dOg
                T.set_max_nreg(CONSUMER_DH_NREG, 1)

                if use_dht:
                    if state_v_first:
                        T.copy(dht[bb, bh, 0:DV, 0:DK], dh_fragment)
                    else:
                        T.copy(dht[bb, bh, 0:DK, 0:DV], dh_fragment)
                else:
                    T.clear(dh_fragment)

                for i_s in T.serial(num_iters):
                    T.barrier_wait(
                        data_is_ready[i_s % num_stages],
                        (i_s // num_stages + 0) % 2,
                    )
                    T.barrier_arrive(bar_0)

                    # [stage 0-2] exp(g), copy dh to shared 
                    T.barrier_wait(bar_0, i_s % 2)

                    # exp(g)
                    for j_s in T.Parallel(block_S):
                        g_shared[i_s % num_stages, j_s] = T.exp2(
                            g_shared[i_s % num_stages, j_s] * 1.442695
                        )
                    
                    # copy dh to shared
                    T.copy(dh_fragment, dh_shared)
                    T.fence_proxy_async()
                    
                    T.barrier_arrive(bar_3)
                    
                    # [stage 3] dh decay
                    
                    T.barrier_wait(bar_3, i_s % 2)
                    
                    # dh = g_last * dh  (g_shared already holds exp(g))
                    g_last_local_dh[0] = g_shared[i_s % num_stages, block_S - 1]
                    if state_v_first:
                        for j_v, j_k in T.Parallel(DV, DK):
                            dh_fragment[j_v, j_k] *= g_last_local_dh[0]
                    else:
                        for j_k, j_v in T.Parallel(DK, DV):
                            dh_fragment[j_k, j_v] *= g_last_local_dh[0]
                        
                    T.barrier_arrive(bar_4)

                    # [stage 4] wait Rg and dO ready
                    T.barrier_wait(bar_4, i_s % 2)
                    # dh += Rg^T @ dO
                    if state_v_first:
                        T.gemm(
                            do_shared[i_s % num_stages, :, :],
                            q_shared[i_s % num_stages, :, :],
                            dh_fragment,
                            transpose_A=True,
                            clear_accum=False,
                        )
                    else:
                        T.gemm(
                            q_shared[i_s % num_stages, :, :],
                            do_shared[i_s % num_stages, :, :],
                            dh_fragment,
                            transpose_A=True,
                            clear_accum=False,
                        )
                    T.barrier_arrive(bar_5)

                    # [stage 5] wait X and Y ready
                    T.barrier_wait(bar_5, i_s % 2)

                    if state_v_first:
                        T.gemm(
                            y_shared,
                            x_shared,
                            dh_fragment,
                            transpose_A=True,
                            clear_accum=False,
                        )
                    else:
                        T.gemm(
                            x_shared,
                            y_shared,
                            dh_fragment,
                            transpose_A=True,
                            clear_accum=False,
                        )

                    T.barrier_arrive(data_is_free[i_s % num_stages])

                if store_dh0:
                    if state_v_first:
                        T.copy(dh_fragment, dh0[bb, bh, 0:DV, 0:DK])
                    else:
                        T.copy(dh_fragment, dh0[bb, bh, 0:DK, 0:DV])

            elif tx < 256:
                # ============ Consumer_PR ============
                # Step 1: P = QK^T
                # Step 2: PL = -Lower(P)
                # Step 3: R = Q + PL @ X
                # Step 4: Rg = diag(g) @ R
                T.set_max_nreg(CONSUMER_PR_NREG, 1)

                for i_s in T.serial(num_iters):
                    T.barrier_wait(
                        data_is_ready[i_s % num_stages],
                        (i_s // num_stages + 0) % 2,
                    )
                    T.barrier_arrive(bar_0)

                    # [stage 0] full sync
                    T.barrier_wait(bar_0, i_s % 2)

                    # Step 1: P = Q @ K^T
                    T.gemm(
                        q_shared[i_s % num_stages, :, :],
                        k_shared[i_s % num_stages, :, :],
                        p_fragment,
                        transpose_B=True,
                        clear_accum=True,
                    )
                    
                    T.barrier_arrive(bar_1)
                    # [stage 1]
                    T.barrier_wait(bar_1, i_s % 2)
                    
                    # Step 2: PL = -Lower(P)
                    for j_s, j_t in T.Parallel(block_S, block_S):
                        if j_s < j_t:
                            p_fragment[j_s, j_t] = 0
                        else:
                            p_fragment[j_s, j_t] *= -1
                    T.copy(p_fragment, p_shared)
                    T.fence_proxy_async()
                    
                    T.barrier_arrive(bar_2)
                    # [stage 2]
                    T.barrier_wait(bar_2, i_s % 2)

                    # Step 3: R = Q + P @ X
                    T.copy(q_shared[i_s % num_stages, :, :], r_fragment)
                    T.gemm(
                        p_shared,
                        x_shared,
                        r_fragment,
                        clear_accum=False,
                    )

                    T.barrier_arrive(bar_3)
                    # [stage 3]
                    T.barrier_wait(bar_3, i_s % 2)
                    
                    # Step 4: Rg = scale * diag(g) @ R
                    for j_s, j_k in T.Parallel(block_S, DK):
                        r_fragment[j_s, j_k] *= scale * g_shared[i_s % num_stages, j_s]
                    T.copy(r_fragment, q_shared[i_s % num_stages, :, :])
                    T.fence_proxy_async()

                    T.barrier_arrive(bar_4)
                    T.barrier_arrive(data_is_free[i_s % num_stages])

            elif tx < 384:
                # ============ Consumer_XY ============
                # Step 1: Ab = A * diag(b)
                # Step 2: X = Ab @ K
                # Step 3: Y = K @ dh
                # Step 4: Yg = -g_last * Y
                T.set_max_nreg(CONSUMER_XY_NREG, 1)

                for i_s in T.serial(num_iters):
                    T.barrier_wait(
                        data_is_ready[i_s % num_stages],
                        (i_s // num_stages + 0) % 2,
                    )
                    T.barrier_arrive(bar_0)

                    # [stage 0] full sync
                    T.barrier_wait(bar_0, i_s % 2)
                    
                    # Step 1: Ab = A * diag(b)
                    for j_s, j_t in T.Parallel(block_S, block_S):
                        a_shared[i_s % num_stages, j_s, j_t] *= b_shared[i_s % num_stages, j_t]
                    T.fence_proxy_async()

                    T.barrier_arrive(bar_1)
                    # [stage 1]
                    T.barrier_wait(bar_1, i_s % 2)
                    # Step 2: X = Ab @ K
                    T.gemm(
                        a_shared[i_s % num_stages, :, :],
                        k_shared[i_s % num_stages, :, :],
                        xy_fragment,
                        clear_accum=True,
                    )
                    T.copy(xy_fragment, x_shared)
                    T.fence_proxy_async()
                    
                    T.barrier_arrive(bar_2)


                    # [stage 3]
                    T.barrier_wait(bar_3, i_s % 2)
                    
                    # Step 3: Y = K @ dh
                    if state_v_first:
                        T.gemm(
                            k_shared[i_s % num_stages, :, :],
                            dh_shared,
                            xy_fragment,
                            transpose_B=True,
                            clear_accum=True,
                        )
                    else:
                        T.gemm(
                            k_shared[i_s % num_stages, :, :],
                            dh_shared,
                            xy_fragment,
                            clear_accum=True,
                        )
                    
                    T.barrier_arrive(bar_4)
                    # [stage 4]
                    T.barrier_wait(bar_4, i_s % 2)
                    
                    # Step 4: Yg = -g_last * Y  (g_shared already holds exp(g))
                    g_last_local_y[0] = g_shared[i_s % num_stages, block_S - 1]
                    
                    for j_s, j_v in T.Parallel(block_S, DV):
                        xy_fragment[j_s, j_v] *= -g_last_local_y[0]
                        
                    T.copy(xy_fragment, y_shared)
                    T.fence_proxy_async()

                    T.barrier_arrive(bar_5)

                    T.barrier_arrive(data_is_free[i_s % num_stages])

            else:
                # ============ Producer ============
                T.set_max_nreg(PRODUCER_NREG, 0)

                if tx < 384 + 32:
                    # P0: TMA load K and Q
                    for i_s in T.serial(num_iters):
                        T.barrier_wait(
                            data_is_free[i_s % num_stages],
                            (i_s // num_stages + 1) % 2,
                        )
                        chunk_idx = num_iters - 1 - i_s
                        left = seq_start_idx + chunk_idx * block_S
                        right = left + block_S

                        if right <= seq_end_idx:
                            T.tma_copy(
                                k[batch_idx, left:right, bhg, 0:DK],
                                k_shared[i_s % num_stages, :, :],
                                barrier=data_is_ready[i_s % num_stages],
                            )
                        else:
                            for j_s, j_k in T.Parallel(block_S, DK):
                                if left + j_s < seq_end_idx:
                                    k_shared[i_s % num_stages, j_s, j_k] = k[batch_idx, left + j_s, bhg, j_k]
                                else:
                                    k_shared[i_s % num_stages, j_s, j_k] = 0
                        if right <= seq_end_idx:
                            T.tma_copy(
                                q[batch_idx, left:right, bhg, 0:DK],
                                q_shared[i_s % num_stages, :, :],
                                barrier=data_is_ready[i_s % num_stages],
                            )
                        else:
                            for j_s, j_k in T.Parallel(block_S, DK):
                                if left + j_s < seq_end_idx:
                                    q_shared[i_s % num_stages, j_s, j_k] = q[batch_idx, left + j_s, bhg, j_k]
                                else:
                                    q_shared[i_s % num_stages, j_s, j_k] = 0
                            T.fence_proxy_async()

                        T.barrier_arrive(
                            data_is_ready[i_s % num_stages]
                        )

                elif tx < 384 + 64:
                    # P1: TMA load dO and A
                    for i_s in T.serial(num_iters):
                        T.barrier_wait(
                            data_is_free[i_s % num_stages],
                            (i_s // num_stages + 1) % 2,
                        )
                        chunk_idx = num_iters - 1 - i_s
                        left = seq_start_idx + chunk_idx * block_S
                        right = left + block_S

                        if right <= seq_end_idx:
                            T.tma_copy(
                                do[batch_idx, left:right, bh, 0:DV],
                                do_shared[i_s % num_stages, :, :],
                                barrier=data_is_ready[i_s % num_stages],
                            )
                        else:
                            for j_s, j_v in T.Parallel(block_S, DV):
                                if left + j_s < seq_end_idx:
                                    do_shared[i_s % num_stages, j_s, j_v] = do[batch_idx, left + j_s, bh, j_v]
                                else:
                                    do_shared[i_s % num_stages, j_s, j_v] = 0
                        if right <= seq_end_idx:
                            T.tma_copy(
                                a[batch_idx, left:right, bh, 0:block_S],
                                a_shared[i_s % num_stages, :, :],
                                barrier=data_is_ready[i_s % num_stages],
                            )
                        else:
                            for j_s, j_t in T.Parallel(block_S, block_S):
                                if left + j_s < seq_end_idx:
                                    a_shared[i_s % num_stages, j_s, j_t] = a[batch_idx, left + j_s, bh, j_t]
                                else:
                                    a_shared[i_s % num_stages, j_s, j_t] = 0
                            T.fence_proxy_async()

                        T.barrier_arrive(
                            data_is_ready[i_s % num_stages]
                        )

                elif tx < 384 + 96:
                    # P2: scalar load g and b (with boundary handling)
                    for i_s in T.serial(num_iters):
                        T.barrier_wait(
                            data_is_free[i_s % num_stages],
                            (i_s // num_stages + 1) % 2,
                        )
                        chunk_idx = num_iters - 1 - i_s
                        left = seq_start_idx + chunk_idx * block_S
                        right = left + block_S

                        if right <= seq_end_idx:
                            for j_s in T.Parallel(block_S):
                                g_shared[i_s % num_stages, j_s] = g[
                                    batch_idx, left + j_s, bh
                                ]
                        else:
                            for j_s in T.Parallel(block_S):
                                if left + j_s < seq_end_idx:
                                    g_shared[i_s % num_stages, j_s] = g[
                                        batch_idx, left + j_s, bh
                                    ]
                                else:
                                    g_shared[i_s % num_stages, j_s] = g[
                                        batch_idx, seq_end_idx - 1, bh
                                    ]

                        if right <= seq_end_idx:
                            for j_s in T.Parallel(block_S):
                                b_shared[i_s % num_stages, j_s] = b[
                                    batch_idx, left + j_s, bh
                                ]
                        else:
                            for j_s in T.Parallel(block_S):
                                if left + j_s < seq_end_idx:
                                    b_shared[i_s % num_stages, j_s] = b[
                                        batch_idx, left + j_s, bh
                                    ]
                                else:
                                    b_shared[i_s % num_stages, j_s] = 0

                        T.barrier_arrive(
                            data_is_ready[i_s % num_stages]
                        )

                else:
                    # P3: store dh to global memory
                    for i_s in T.serial(num_iters):
                        T.barrier_arrive(bar_0)

                        T.barrier_wait(bar_0, i_s % 2)
                        T.barrier_wait(bar_3, i_s % 2)

                        if store_dh:
                            chunk_idx = num_iters - 1 - i_s
                            if state_v_first:
                                T.copy(
                                    dh_shared,
                                    dh[
                                        batch_idx,
                                        chunk_start_idx + chunk_idx,
                                        bh,
                                        0:DV,
                                        0:DK,
                                    ],
                                )
                            else:
                                T.copy(
                                    dh_shared,
                                    dh[
                                        batch_idx,
                                        chunk_start_idx + chunk_idx,
                                        bh,
                                        0:DK,
                                        0:DV,
                                    ],
                                )

    return tilelang_prepare_dh_kernel


def fused_gdr_dh_ws(
    q: torch.Tensor,
    k: torch.Tensor,
    a: torch.Tensor,
    g: torch.Tensor,
    b: torch.Tensor,
    do: torch.Tensor,
    dht: torch.Tensor | None = None,
    output_dh0: bool = True,
    output_dh: bool = True,
    scale: float | None = None,
    cu_seqlens: torch.LongTensor | None = None,
    num_warmup_chunks: torch.LongTensor | None = None,
    state_v_first: bool = False,
):
    batch_size, num_tokens, Hg, K = k.shape
    _, _, H, V = do.shape
    chunk_size = a.shape[-1]
    scale = scale or K ** (-0.5)
    assert K == V == 128
    assert chunk_size == 64

    if cu_seqlens is None:
        assert num_warmup_chunks is None
        real_batch_size = batch_size
        num_chunks = tilelang.cdiv(num_tokens, chunk_size) if output_dh else 0
        cu_seqlens = torch.empty(
            (batch_size + 1), dtype=torch.int32, device=k.device
        )
        chunk_offsets = torch.empty(
            (batch_size + 1), dtype=torch.int32, device=k.device
        )
        is_varlen = False
        is_cp = False
    else:
        real_batch_size = len(cu_seqlens) - 1
        chunk_offsets, num_chunks = prepare_chunk_offsets(
            cu_seqlens, chunk_size
        )
        chunk_offsets = chunk_offsets.to(cu_seqlens.dtype)
        num_chunks = num_chunks if output_dh else 0
        is_varlen = True
        if num_warmup_chunks is None:
            num_warmup_chunks = torch.empty(
                (real_batch_size, H),
                dtype=cu_seqlens.dtype,
                device=k.device,
            )
            is_cp = False
        else:
            is_cp = True

    use_dht = dht is not None
    if dht is None:
        dht = torch.empty(
            (real_batch_size, H, V, K)
            if state_v_first
            else (real_batch_size, H, K, V),
            dtype=torch.float32,
            device=k.device,
        )

    dh = torch.empty(
        (batch_size, num_chunks, H, V, K)
        if state_v_first
        else (batch_size, num_chunks, H, K, V),
        dtype=k.dtype,
        device=k.device,
    )
    dh0 = torch.empty(
        (real_batch_size, H, V, K)
        if state_v_first
        else (real_batch_size, H, K, V),
        dtype=torch.float32,
        device=k.device,
    )

    tilelang_prepare_dh_ws_kernel = tilelang_prepare_dh_ws(
        H,
        Hg,
        K,
        V,
        chunk_size,
        scale,
        qkva_dtype=k.dtype,
        g_dtype=g.dtype,
        b_dtype=b.dtype,
        dht_dtype=dht.dtype,
        dh_dtype=dh.dtype,
        o_dtype=do.dtype,
        seqlen_dtype=cu_seqlens.dtype,
        accum_dtype="float32",
        use_dht=use_dht,
        store_dh0=output_dh0,
        store_dh=output_dh,
        is_varlen=is_varlen,
        is_cp=is_cp,
        state_v_first=state_v_first,
    )
    tilelang_prepare_dh_ws_kernel(
        q, k, a, g, b, do, dht, cu_seqlens, chunk_offsets,
        num_warmup_chunks, dh, dh0,
    )

    if not output_dh0:
        dh0 = None
    if not output_dh:
        dh = None

    return dh, dh0
'''},
    {"op": "create", "file": "fla-prefill/prefill_kernels/flashqla/ops/gated_delta_rule/qla_chunk/hopper/cp_fwd.py", "content": r'''# Ported from flash_qla/ops/gated_delta_rule/chunk/hopper/cp_fwd.py
#
# Verbatim except for package-relative import paths.
# Copyright (c) 2026 The Qwen team, Alibaba Group.
# Licensed under The MIT License [see LICENSE for details]

import torch
import tilelang
import tilelang.language as T


@tilelang.jit()
def tilelang_get_warmup_chunks(
    num_heads,
    chunk_size,
    threshold,
    accum_dtype,
    g_dtype,
    mask_dtype,
    seqlen_dtype,
    reverse: bool = False,
):
    batch_size = T.dynamic("batch_size")
    num_tokens = T.dynamic("num_tokens")
    num_threads = tilelang.cdiv(num_heads, 32) * 32

    @T.prim_func
    def tilelang_get_warmup_chunks_kernel(
        g: T.Tensor([1, num_tokens, num_heads], dtype=g_dtype),
        ht_mask: T.Tensor([batch_size], dtype=mask_dtype),
        cu_seqlens: T.Tensor([batch_size + 1], dtype=seqlen_dtype),
        num_warmup_chunks: T.Tensor([batch_size, num_heads], dtype=seqlen_dtype),
        fallback_mask: T.Tensor([batch_size, num_heads], dtype=mask_dtype),
    ):
        with T.Kernel(batch_size, threads=num_threads) as (bb,):
            if ht_mask[bb]:
                for i_h in T.Parallel(num_heads):
                    num_warmup_chunks[bb, i_h] = 0
            else:
                seq_start_idx = T.alloc_var("int32")
                seq_end_idx = T.alloc_var("int32")
                num_iters = T.alloc_var("int32")
                seq_start_idx = cu_seqlens[bb]
                seq_end_idx = cu_seqlens[bb + 1]
                num_iters = (seq_end_idx - seq_start_idx) // chunk_size

                g_fragment = T.alloc_fragment((num_heads), dtype=accum_dtype)
                g_cumsum = T.alloc_fragment((num_heads), dtype=accum_dtype)
                n_fragment = T.alloc_fragment((num_heads), dtype=seqlen_dtype)
                f_fragment = T.alloc_fragment((num_heads), dtype=mask_dtype)
                T.clear(g_cumsum)
                T.fill(n_fragment, num_iters)
                T.fill(f_fragment, True)

                for i_s in T.serial(num_iters):
                    for i_h in T.Parallel(num_heads):
                        if reverse:
                            g_fragment[i_h] = g[
                                0,
                                seq_start_idx + (i_s + 1) * chunk_size - 1,
                                i_h,
                            ]
                        else:
                            g_fragment[i_h] = g[
                                0,
                                seq_end_idx - i_s * chunk_size - 1,
                                i_h,
                            ]
                    for i_h in T.Parallel(num_heads):
                        g_cumsum[i_h] += g_fragment[i_h]
                    for i_h in T.Parallel(num_heads):
                        if g_cumsum[i_h] < threshold and n_fragment[i_h] == num_iters:
                            n_fragment[i_h] = i_s + 1
                            f_fragment[i_h] = False

                for i_h in T.Parallel(num_heads):
                    num_warmup_chunks[bb, i_h] = n_fragment[i_h]
                for i_h in T.Parallel(num_heads):
                    fallback_mask[bb, i_h] = f_fragment[i_h]

    return tilelang_get_warmup_chunks_kernel


def get_warmup_chunks(
    g: torch.Tensor,  # [1, num_total_tokens, num_v_heads]
    cu_seqlens: torch.Tensor,  # [cp_real_batch_size + 1]
    ht_mask: torch.Tensor,  # [cp_real_batch_size]
    chunk_size: int = 64,
    threshold: float = -10.0,
    reverse: bool = False,
):
    batch_size, num_tokens, num_heads = g.shape
    real_batch_size = ht_mask.shape[0]
    assert cu_seqlens.shape[0] == real_batch_size + 1
    assert batch_size == 1
    assert chunk_size == 64

    tilelang_get_warmup_chunks_kernel = tilelang_get_warmup_chunks(
        num_heads=num_heads,
        chunk_size=chunk_size,
        threshold=threshold,
        accum_dtype="float32",
        g_dtype=g.dtype,
        mask_dtype=ht_mask.dtype,
        seqlen_dtype=cu_seqlens.dtype,
        reverse=reverse,
    )
    num_warmup_chunks = torch.empty(
        [real_batch_size, num_heads], dtype=cu_seqlens.dtype, device=cu_seqlens.device
    )
    fallback_mask = torch.empty(
        [real_batch_size, num_heads], dtype=ht_mask.dtype, device=cu_seqlens.device
    )
    tilelang_get_warmup_chunks_kernel(
        g, ht_mask, cu_seqlens, num_warmup_chunks, fallback_mask
    )

    return num_warmup_chunks, fallback_mask


@tilelang.jit()
def tilelang_get_warmup_chunks_bidi(
    num_heads,
    chunk_size,
    threshold,
    accum_dtype,
    g_dtype,
    mask_dtype,
    seqlen_dtype,
    force_inter_boundaries: bool = False,
):
    batch_size = T.dynamic("batch_size")
    num_tokens = T.dynamic("num_tokens")
    raw_batch_size = T.dynamic("raw_batch_size")
    num_threads = tilelang.cdiv(num_heads, 32) * 32

    @T.prim_func
    def tilelang_get_warmup_chunks_bidi_kernel(
        g: T.Tensor([1, num_tokens, num_heads], dtype=g_dtype),
        ht_mask_fwd: T.Tensor([batch_size], dtype=mask_dtype),
        ht_mask_bwd: T.Tensor([batch_size], dtype=mask_dtype),
        cu_seqlens: T.Tensor([batch_size + 1], dtype=seqlen_dtype),
        seq_map_r2c: T.Tensor([raw_batch_size + 1], dtype=seqlen_dtype),
        num_warmup_h: T.Tensor([batch_size, num_heads], dtype=seqlen_dtype),
        num_warmup_bwd_out: T.Tensor([batch_size, num_heads], dtype=seqlen_dtype),
        fallback_fwd: T.Tensor([batch_size, num_heads], dtype=mask_dtype),
        fallback_bwd: T.Tensor([batch_size, num_heads], dtype=mask_dtype),
    ):
        with T.Kernel(batch_size, threads=num_threads) as (bb,):
            seq_start_idx = T.alloc_var("int32")
            seq_end_idx = T.alloc_var("int32")
            num_iters = T.alloc_var("int32")
            seq_start_idx = cu_seqlens[bb]
            seq_end_idx = cu_seqlens[bb + 1]
            num_iters = T.ceildiv(seq_end_idx - seq_start_idx, chunk_size)

            bwd_g_idx = T.alloc_var("int32")

            g_fragment_fwd = T.alloc_fragment((num_heads), dtype=accum_dtype)
            g_fragment_bwd = T.alloc_fragment((num_heads), dtype=accum_dtype)
            g_cumsum_fwd = T.alloc_fragment((num_heads), dtype=accum_dtype)
            g_cumsum_bwd = T.alloc_fragment((num_heads), dtype=accum_dtype)
            n_fwd = T.alloc_fragment((num_heads), dtype=seqlen_dtype)
            n_bwd = T.alloc_fragment((num_heads), dtype=seqlen_dtype)
            f_fwd = T.alloc_fragment((num_heads), dtype=mask_dtype)
            f_bwd = T.alloc_fragment((num_heads), dtype=mask_dtype)

            T.clear(g_cumsum_fwd)
            T.clear(g_cumsum_bwd)

            if ht_mask_fwd[bb]:
                T.fill(n_fwd, 0)
                T.fill(f_fwd, False)
            else:
                T.fill(n_fwd, num_iters)
                T.fill(f_fwd, True)

            if ht_mask_bwd[bb]:
                T.fill(n_bwd, 0)
                T.fill(f_bwd, False)
            else:
                T.fill(n_bwd, num_iters)
                T.fill(f_bwd, True)

            for i_s in T.serial(num_iters):
                for i_h in T.Parallel(num_heads):
                    g_fragment_fwd[i_h] = g[
                        0,
                        seq_end_idx - i_s * chunk_size - 1,
                        i_h,
                    ]
                for i_h in T.Parallel(num_heads):
                    g_cumsum_fwd[i_h] += g_fragment_fwd[i_h]
                for i_h in T.Parallel(num_heads):
                    if g_cumsum_fwd[i_h] < threshold and n_fwd[i_h] == num_iters:
                        n_fwd[i_h] = i_s + 1
                        f_fwd[i_h] = False

                bwd_g_idx = seq_start_idx + (i_s + 1) * chunk_size - 1
                if bwd_g_idx >= seq_end_idx:
                    bwd_g_idx = seq_end_idx - 1
                for i_h in T.Parallel(num_heads):
                    g_fragment_bwd[i_h] = g[
                        0,
                        bwd_g_idx,
                        i_h,
                    ]
                for i_h in T.Parallel(num_heads):
                    g_cumsum_bwd[i_h] += g_fragment_bwd[i_h]
                for i_h in T.Parallel(num_heads):
                    if g_cumsum_bwd[i_h] < threshold and n_bwd[i_h] == num_iters:
                        n_bwd[i_h] = i_s + 1
                        f_bwd[i_h] = False

            if force_inter_boundaries:
                first_end = T.alloc_var("int32")
                last_start = T.alloc_var("int32")
                first_end = seq_map_r2c[1]
                last_start = seq_map_r2c[raw_batch_size - 1]
                if bb < first_end or bb >= last_start:
                    for i_h in T.Parallel(num_heads):
                        n_fwd[i_h] = num_iters
                        n_bwd[i_h] = num_iters
                        f_fwd[i_h] = True
                        f_bwd[i_h] = True

            for i_h in T.Parallel(num_heads):
                if n_fwd[i_h] > n_bwd[i_h]:
                    num_warmup_h[bb, i_h] = n_fwd[i_h]
                else:
                    num_warmup_h[bb, i_h] = n_bwd[i_h]
            for i_h in T.Parallel(num_heads):
                num_warmup_bwd_out[bb, i_h] = n_bwd[i_h]
            for i_h in T.Parallel(num_heads):
                fallback_fwd[bb, i_h] = f_fwd[i_h]
            for i_h in T.Parallel(num_heads):
                fallback_bwd[bb, i_h] = f_bwd[i_h]

    return tilelang_get_warmup_chunks_bidi_kernel


def get_warmup_chunks_bidi(
    g: torch.Tensor,
    cu_seqlens: torch.Tensor,
    ht_mask_fwd: torch.Tensor,
    ht_mask_bwd: torch.Tensor,
    chunk_size: int = 64,
    threshold: float = -10.0,
    seq_map_r2c: torch.Tensor = None,
    force_inter_boundaries: bool = False,
):
    batch_size, num_tokens, num_heads = g.shape
    real_batch_size = ht_mask_fwd.shape[0]
    assert cu_seqlens.shape[0] == real_batch_size + 1
    assert batch_size == 1
    assert chunk_size == 64
    if force_inter_boundaries:
        assert seq_map_r2c is not None, "force_inter_boundaries requires seq_map_r2c"
    seq_map = seq_map_r2c if seq_map_r2c is not None else cu_seqlens.new_zeros(2)

    tilelang_kernel = tilelang_get_warmup_chunks_bidi(
        num_heads=num_heads,
        chunk_size=chunk_size,
        threshold=threshold,
        accum_dtype="float32",
        g_dtype=g.dtype,
        mask_dtype=ht_mask_fwd.dtype,
        seqlen_dtype=cu_seqlens.dtype,
        force_inter_boundaries=force_inter_boundaries,
    )
    num_warmup_h = torch.empty(
        [real_batch_size, num_heads], dtype=cu_seqlens.dtype, device=cu_seqlens.device
    )
    num_warmup_bwd = torch.empty(
        [real_batch_size, num_heads], dtype=cu_seqlens.dtype, device=cu_seqlens.device
    )
    fallback_fwd = torch.empty(
        [real_batch_size, num_heads], dtype=ht_mask_fwd.dtype, device=cu_seqlens.device
    )
    fallback_bwd = torch.empty(
        [real_batch_size, num_heads], dtype=ht_mask_fwd.dtype, device=cu_seqlens.device
    )
    tilelang_kernel(
        g, ht_mask_fwd, ht_mask_bwd, cu_seqlens, seq_map,
        num_warmup_h, num_warmup_bwd, fallback_fwd, fallback_bwd,
    )

    return num_warmup_h, num_warmup_bwd, fallback_fwd, fallback_bwd


@tilelang.jit()
def tilelang_correct_h0(
    H,
    DK,
    DV,
    res_dtype,
    accum_dtype,
    h_buffer_dtype,
    m_buffer_dtype,
    seqlen_dtype,
    mask_dtype,
    use_raw_h0,
    state_v_first,
    reverse: bool = False,
    transpose_m: bool = False,
    store_intra_h0: bool = True,
    store_inter_h: bool = False,
    compute_m: bool = False,
    block_DV: int | None = None,
    num_stages: int | None = None,
):
    cp_batch_size = T.dynamic("cp_batch_size")
    raw_batch_size = T.dynamic("raw_batch_size")
    state_shape = (
        (cp_batch_size, H, DV, DK)
        if state_v_first
        else (cp_batch_size, H, DK, DV)
    )
    raw_state_shape = (
        (raw_batch_size, H, DV, DK)
        if state_v_first
        else (raw_batch_size, H, DK, DV)
    )
    
    wide_M = m_buffer_dtype.itemsize > 2
    if block_DV is None:
        block_DV = 64 if compute_m or (store_intra_h0 and wide_M) else 128
        block_DV = min(block_DV, DV)
    if num_stages is None:
        num_stages = 1 if store_intra_h0 or wide_M else 2

    tile_shape = (block_DV, DK) if state_v_first else (DK, block_DV)

    WS_THREADS = 256          # 128 math + 32 load + 32 store + 64 parked
    CONSUMER_NREG = 240
    PRODUCER_NREG = 24

    BAR_CONSUMER = 3

    @T.macro
    def scan_body(
        bb, bh, bv, seq_start_idx, seq_end_idx, num_iters,
        raw_h0, ht_buffer, mt_buffer, fallback_mask,
        cp_h0, h_card, m_card,
    ):
        lo = bv * block_DV

        # Ring buffers: filled by the load warp, drained by the math warpgroup.
        h_stage = T.alloc_shared((num_stages,) + tile_shape, dtype=h_buffer_dtype)
        m_stage = T.alloc_shared((num_stages, DK, DK), dtype=m_buffer_dtype)
        hp_stage = T.alloc_shared((num_stages,) + tile_shape, dtype=res_dtype)

        hd_shared = T.alloc_shared(tile_shape, dtype=m_buffer_dtype)
        mrun_shared = T.alloc_shared((DK, DK), dtype=m_buffer_dtype)

        h_fragment = T.alloc_fragment(tile_shape, dtype=accum_dtype)
        mrun_frag = T.alloc_fragment((DK, DK), dtype=accum_dtype)

        data_is_ready = T.alloc_barrier(arrive_count=[32] * num_stages)    # load -> math
        data_is_free = T.alloc_barrier(arrive_count=[128] * num_stages)    # math -> load
        hprev_ready = T.alloc_barrier(arrive_count=[128] * num_stages)     # math -> store
        hprev_free = T.alloc_barrier(arrive_count=[32] * num_stages)       # store -> math

        tx = T.get_thread_binding()

        if tx < 128:
            # ==================== math warpgroup ====================
            T.set_max_nreg(CONSUMER_NREG, 1)

            if use_raw_h0:
                if state_v_first:
                    T.copy(raw_h0[bb, bh, lo:lo + block_DV, 0:DK], h_fragment)
                else:
                    T.copy(raw_h0[bb, bh, 0:DK, lo:lo + block_DV], h_fragment)
            else:
                T.clear(h_fragment)

            if compute_m and bv == 0:
                for i, j in T.Parallel(DK, DK):   # M_running := identity
                    if i == j:
                        mrun_frag[i, j] = 1.0
                    else:
                        mrun_frag[i, j] = 0.0
                T.copy(mrun_frag, mrun_shared)

            for i_s in T.serial(num_iters):
                idx = seq_end_idx - 1 - i_s if reverse else seq_start_idx + i_s
                s = i_s % num_stages

                if store_intra_h0:
                    T.barrier_wait(hprev_free[s], (i_s // num_stages + 1) % 2)
                    T.copy(h_fragment, hp_stage[s, :, :])
                    T.fence_proxy_async()
                    T.barrier_arrive(hprev_ready[s])

                T.sync_threads(BAR_CONSUMER, 128)
                if fallback_mask[idx, bh]:
                    T.copy(h_fragment, hd_shared)     # save h_prev as a gemm operand
                    T.fence_proxy_async()
                T.sync_threads(BAR_CONSUMER, 128)

                T.barrier_wait(data_is_ready[s], (i_s // num_stages + 0) % 2)
                T.copy(h_stage[s, :, :], h_fragment)          # h_fragment = h_idx
                if fallback_mask[idx, bh]:
                    if state_v_first:
                        if transpose_m:
                            T.gemm(hd_shared, m_stage[s, :, :], h_fragment,
                                   clear_accum=False)
                        else:
                            T.gemm(hd_shared, m_stage[s, :, :], h_fragment,
                                   transpose_B=True, clear_accum=False)
                    else:
                        if transpose_m:
                            T.gemm(m_stage[s, :, :], hd_shared, h_fragment,
                                   transpose_A=True, clear_accum=False)
                        else:
                            T.gemm(m_stage[s, :, :], hd_shared, h_fragment,
                                   clear_accum=False)

                if compute_m and bv == 0:
                    if fallback_mask[idx, bh]:
                        T.clear(mrun_frag)
                        T.gemm(m_stage[s, :, :], mrun_shared, mrun_frag,
                               clear_accum=True)
                        T.sync_threads(BAR_CONSUMER, 128)   # WAR on mrun_shared
                        T.copy(mrun_frag, mrun_shared)
                        T.fence_proxy_async()
                    else:
                        T.clear(mrun_shared)
                    T.sync_threads(BAR_CONSUMER, 128)   # the next iteration reads it

                T.barrier_arrive(data_is_free[s])

            if store_inter_h:   # post-last-chunk exiting state = card-level h
                if state_v_first:
                    T.copy(h_fragment, h_card[bb, bh, lo:lo + block_DV, 0:DK])
                else:
                    T.copy(h_fragment, h_card[bb, bh, 0:DK, lo:lo + block_DV])
            if compute_m and bv == 0:
                T.copy(mrun_shared, m_card[bb, bh, 0:DK, 0:DK])

        else:
            T.set_max_nreg(PRODUCER_NREG, 0)

            if tx < 160:
                # ==================== load warp ====================
                for i_s in T.serial(num_iters):
                    idx = seq_end_idx - 1 - i_s if reverse else seq_start_idx + i_s
                    s = i_s % num_stages
                    T.barrier_wait(data_is_free[s], (i_s // num_stages + 1) % 2)
                    if state_v_first:
                        T.tma_copy(ht_buffer[idx, bh, lo:lo + block_DV, 0:DK],
                                   h_stage[s, :, :], barrier=data_is_ready[s])
                    else:
                        T.tma_copy(ht_buffer[idx, bh, 0:DK, lo:lo + block_DV],
                                   h_stage[s, :, :], barrier=data_is_ready[s])

                    if fallback_mask[idx, bh]:
                        T.tma_copy(mt_buffer[idx, bh, 0:DK, 0:DK],
                                   m_stage[s, :, :], barrier=data_is_ready[s])
                    T.barrier_arrive(data_is_ready[s])

            elif tx < 192:
                # ==================== store warp ====================
                if store_intra_h0:
                    for i_s in T.serial(num_iters):
                        idx = seq_end_idx - 1 - i_s if reverse else seq_start_idx + i_s
                        s = i_s % num_stages
                        T.barrier_wait(hprev_ready[s], (i_s // num_stages + 0) % 2)

                        if state_v_first:
                            T.copy(hp_stage[s, :, :],
                                   cp_h0[idx, bh, lo:lo + block_DV, 0:DK])
                        else:
                            T.copy(hp_stage[s, :, :],
                                   cp_h0[idx, bh, 0:DK, lo:lo + block_DV])
                        T.barrier_arrive(hprev_free[s])

    def _grid_prologue(bbhv, seq_map_r2c):
        bbh, bv = bbhv // T.ceildiv(DV, block_DV), bbhv % T.ceildiv(DV, block_DV)
        bb, bh = bbh // H, bbh % H
        seq_start_idx = T.Cast("int32", seq_map_r2c[bb])
        seq_end_idx = T.Cast("int32", seq_map_r2c[bb + 1])
        num_iters = seq_end_idx - seq_start_idx
        return bb, bh, bv, seq_start_idx, seq_end_idx, num_iters

    grid = T.ceildiv(DV, block_DV) * H * raw_batch_size

    if store_inter_h:
        if compute_m:
            @T.prim_func
            def tilelang_correct_h0_kernel(
                raw_h0: T.Tensor(raw_state_shape, dtype=res_dtype),
                ht_buffer: T.Tensor(state_shape, dtype=h_buffer_dtype),
                mt_buffer: T.Tensor([cp_batch_size, H, DK, DK], dtype=m_buffer_dtype),
                fallback_mask: T.Tensor([cp_batch_size, H], dtype=mask_dtype),
                seq_map_r2c: T.Tensor([raw_batch_size + 1], dtype=seqlen_dtype),
                h_card: T.Tensor(raw_state_shape, dtype=res_dtype),
                m_card: T.Tensor([raw_batch_size, H, DK, DK], dtype=res_dtype),
            ):
                with T.Kernel(grid, threads=WS_THREADS) as (bbhv,):
                    bb, bh, bv, s0, s1, ni = _grid_prologue(bbhv, seq_map_r2c)
                    scan_body(bb, bh, bv, s0, s1, ni, raw_h0, ht_buffer, mt_buffer,
                              fallback_mask, ht_buffer, h_card, m_card)
        else:
            @T.prim_func
            def tilelang_correct_h0_kernel(
                raw_h0: T.Tensor(raw_state_shape, dtype=res_dtype),
                ht_buffer: T.Tensor(state_shape, dtype=h_buffer_dtype),
                mt_buffer: T.Tensor([cp_batch_size, H, DK, DK], dtype=m_buffer_dtype),
                fallback_mask: T.Tensor([cp_batch_size, H], dtype=mask_dtype),
                seq_map_r2c: T.Tensor([raw_batch_size + 1], dtype=seqlen_dtype),
                h_card: T.Tensor(raw_state_shape, dtype=res_dtype),
            ):
                with T.Kernel(grid, threads=WS_THREADS) as (bbhv,):
                    bb, bh, bv, s0, s1, ni = _grid_prologue(bbhv, seq_map_r2c)
                    scan_body(bb, bh, bv, s0, s1, ni, raw_h0, ht_buffer, mt_buffer,
                              fallback_mask, ht_buffer, h_card, mt_buffer)

    elif use_raw_h0:
        # correct mode with a raw_h0 seed. h_card / m_card slots use placeholders.
        @T.prim_func
        def tilelang_correct_h0_kernel(
            raw_h0: T.Tensor(raw_state_shape, dtype=res_dtype),
            ht_buffer: T.Tensor(state_shape, dtype=h_buffer_dtype),
            mt_buffer: T.Tensor([cp_batch_size, H, DK, DK], dtype=m_buffer_dtype),
            fallback_mask: T.Tensor([cp_batch_size, H], dtype=mask_dtype),
            seq_map_r2c: T.Tensor([raw_batch_size + 1], dtype=seqlen_dtype),
            cp_h0: T.Tensor(state_shape, dtype=res_dtype),
        ):
            with T.Kernel(grid, threads=WS_THREADS) as (bbhv,):
                bb, bh, bv, s0, s1, ni = _grid_prologue(bbhv, seq_map_r2c)
                scan_body(bb, bh, bv, s0, s1, ni, raw_h0, ht_buffer, mt_buffer,
                          fallback_mask, cp_h0, ht_buffer, mt_buffer)

    else:
        # correct mode, zero seed.
        @T.prim_func
        def tilelang_correct_h0_kernel(
            ht_buffer: T.Tensor(state_shape, dtype=h_buffer_dtype),
            mt_buffer: T.Tensor([cp_batch_size, H, DK, DK], dtype=m_buffer_dtype),
            fallback_mask: T.Tensor([cp_batch_size, H], dtype=mask_dtype),
            seq_map_r2c: T.Tensor([raw_batch_size + 1], dtype=seqlen_dtype),
            cp_h0: T.Tensor(state_shape, dtype=res_dtype),
        ):
            with T.Kernel(grid, threads=WS_THREADS) as (bbhv,):
                bb, bh, bv, s0, s1, ni = _grid_prologue(bbhv, seq_map_r2c)
                # cp_h0 doubles as the unused raw_h0 slot (same dtype, never read).
                scan_body(bb, bh, bv, s0, s1, ni, cp_h0, ht_buffer, mt_buffer,
                          fallback_mask, cp_h0, ht_buffer, mt_buffer)

    return tilelang_correct_h0_kernel


def correct_initial_states(
    raw_h0: torch.Tensor
    | None,  # [raw_batch_size, num_v_heads, k_head_dim, v_head_dim]
    ht_buffer: torch.Tensor,  # [cp_batch_size, num_v_heads, k_head_dim, v_head_dim]
    mt_buffer: torch.Tensor,  # [cp_batch_size, num_v_heads, k_head_dim, k_head_dim]
    fallback_mask: torch.Tensor,  # [cp_batch_size, num_v_heads]
    seq_map_r2c: torch.Tensor,  # [raw_batch_size + 1]
    state_v_first: bool = False,
):
    cp_batch_size = fallback_mask.shape[0]
    _, num_heads, dim_2, dim_3 = ht_buffer.shape
    if state_v_first:
        v_head_dim, k_head_dim = dim_2, dim_3
    else:
        k_head_dim, v_head_dim = dim_2, dim_3
    assert k_head_dim == v_head_dim == 128

    if raw_h0 is None:
        res_dtype = torch.float32
        use_raw_h0 = False
    else:
        res_dtype = raw_h0.dtype
        use_raw_h0 = True

    tilelang_correct_h0_kernel = tilelang_correct_h0(
        H=num_heads,
        DK=k_head_dim,
        DV=v_head_dim,
        res_dtype=res_dtype,
        accum_dtype="float32",
        h_buffer_dtype=ht_buffer.dtype,
        m_buffer_dtype=mt_buffer.dtype,
        seqlen_dtype=seq_map_r2c.dtype,
        mask_dtype=fallback_mask.dtype,
        use_raw_h0=use_raw_h0,
        state_v_first=state_v_first,
    )
    cp_h0 = torch.empty(
        (cp_batch_size, num_heads, v_head_dim, k_head_dim)
        if state_v_first
        else (cp_batch_size, num_heads, k_head_dim, v_head_dim),
        dtype=res_dtype,
        device=ht_buffer.device,
    )
    if use_raw_h0:
        tilelang_correct_h0_kernel(
            raw_h0,
            ht_buffer,
            mt_buffer,
            fallback_mask,
            seq_map_r2c,
            cp_h0,
        )
    else:
        tilelang_correct_h0_kernel(
            ht_buffer,
            mt_buffer,
            fallback_mask,
            seq_map_r2c,
            cp_h0,
        )

    return cp_h0


def correct_terminal_states(
    raw_dht: torch.Tensor
    | None,  # [raw_batch_size, num_v_heads, k_head_dim, v_head_dim]
    dht_buffer: torch.Tensor,  # [cp_batch_size, num_v_heads, k_head_dim, v_head_dim]
    mt_buffer: torch.Tensor,  # [cp_batch_size, num_v_heads, k_head_dim, k_head_dim]
    fallback_mask: torch.Tensor,  # [cp_batch_size, num_v_heads]
    seq_map_r2c: torch.Tensor,  # [raw_batch_size + 1]
    state_v_first: bool = False,
):
    cp_batch_size = fallback_mask.shape[0]
    _, num_heads, dim_2, dim_3 = dht_buffer.shape
    if state_v_first:
        v_head_dim, k_head_dim = dim_2, dim_3
    else:
        k_head_dim, v_head_dim = dim_2, dim_3
    assert k_head_dim == v_head_dim == 128

    if raw_dht is None:
        res_dtype = torch.float32
        use_raw_h0 = False
    else:
        res_dtype = raw_dht.dtype
        use_raw_h0 = True

    tilelang_correct_ht_kernel = tilelang_correct_h0(
        H=num_heads,
        DK=k_head_dim,
        DV=v_head_dim,
        res_dtype=res_dtype,
        accum_dtype="float32",
        h_buffer_dtype=dht_buffer.dtype,
        m_buffer_dtype=mt_buffer.dtype,
        seqlen_dtype=seq_map_r2c.dtype,
        mask_dtype=fallback_mask.dtype,
        use_raw_h0=use_raw_h0,
        state_v_first=state_v_first,
        reverse=True,
        transpose_m=True,
    )
    cp_dht = torch.empty(
        (cp_batch_size, num_heads, v_head_dim, k_head_dim)
        if state_v_first
        else (cp_batch_size, num_heads, k_head_dim, v_head_dim),
        dtype=res_dtype,
        device=dht_buffer.device,
    )
    if use_raw_h0:
        tilelang_correct_ht_kernel(
            raw_dht,
            dht_buffer,
            mt_buffer,
            fallback_mask,
            seq_map_r2c,
            cp_dht,
        )
    else:
        tilelang_correct_ht_kernel(
            dht_buffer,
            mt_buffer,
            fallback_mask,
            seq_map_r2c,
            cp_dht,
        )

    return cp_dht


# ---------------------------------------------------------------------------
# card-level (h, M) aggregation for inter+intra CP
# ---------------------------------------------------------------------------
def aggregate_card_state(
    ht_buffer: torch.Tensor,   # [cp_batch_size, H, K, V] (or [.., V, K])
    mt_buffer: torch.Tensor,   # [cp_batch_size, H, K, K]
    fallback_mask: torch.Tensor,  # [cp_batch_size, H]
    seq_map_r2c: torch.Tensor,  # [raw_batch_size + 1]
    raw_h0: torch.Tensor | None = None,  # [raw_batch_size, H, K, V] (or [.., V, K])
    state_v_first: bool = False,
    reverse: bool = False,
    transpose_m: bool = False,
    compute_m: bool = True,
):
    raw_batch_size = seq_map_r2c.shape[0] - 1
    _, num_heads, dim_2, dim_3 = ht_buffer.shape
    if state_v_first:
        v_head_dim, k_head_dim = dim_2, dim_3
    else:
        k_head_dim, v_head_dim = dim_2, dim_3
    assert k_head_dim == v_head_dim == 128

    res_dtype = ht_buffer.dtype
    use_raw_h0 = raw_h0 is not None
    if use_raw_h0:
        raw_h0 = raw_h0.to(res_dtype)

    state_kernel = tilelang_correct_h0(
        H=num_heads,
        DK=k_head_dim,
        DV=v_head_dim,
        res_dtype=res_dtype,
        accum_dtype="float32",
        h_buffer_dtype=ht_buffer.dtype,
        m_buffer_dtype=mt_buffer.dtype,
        seqlen_dtype=seq_map_r2c.dtype,
        mask_dtype=fallback_mask.dtype,
        use_raw_h0=use_raw_h0,
        state_v_first=state_v_first,
        reverse=reverse,
        transpose_m=transpose_m,
        store_intra_h0=False,
        store_inter_h=True,
        compute_m=compute_m,
    )
    raw_state_shape = (
        (raw_batch_size, num_heads, v_head_dim, k_head_dim)
        if state_v_first
        else (raw_batch_size, num_heads, k_head_dim, v_head_dim)
    )
    h_card = torch.empty(raw_state_shape, dtype=res_dtype, device=ht_buffer.device)
    if not use_raw_h0:
        raw_h0 = torch.empty(raw_state_shape, dtype=res_dtype, device=ht_buffer.device)
    if compute_m:
        m_card = torch.empty(
            (raw_batch_size, num_heads, k_head_dim, k_head_dim),
            dtype=res_dtype,
            device=mt_buffer.device,
        )
        state_kernel(raw_h0, ht_buffer, mt_buffer, fallback_mask, seq_map_r2c, h_card, m_card)
        return h_card, m_card

    state_kernel(raw_h0, ht_buffer, mt_buffer, fallback_mask, seq_map_r2c, h_card)
    return h_card, None
'''},
    {"op": "create", "file": "fla-prefill/prefill_kernels/flashqla/ops/gated_delta_rule/qla_chunk/hopper/fused_bwd.py", "content": r'''# Ported from flash_qla/ops/gated_delta_rule/chunk/hopper/fused_bwd.py
#
# Verbatim except for package-relative import paths.
# Copyright (c) 2026 The Qwen team, Alibaba Group.
# Licensed under The MIT License [see LICENSE for details]

import torch
import tilelang
import tilelang.language as T

from prefill_kernels.flashqla.utils import prepare_chunk_offsets


@tilelang.jit(
    # out_idx=[-5, -4, -3, -2, -1],
    pass_configs={
        tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: True,
        tilelang.PassConfigKey.TL_DISABLE_DATA_RACE_CHECK: True,
    },
)
def tilelang_fused_chunk_gdr_bwd(
    H,
    Hg,
    DK,
    DV,
    chunk_size,
    scale,
    accum_dtype,
    qkva_dtype,
    g_dtype,
    b_dtype,
    h_dtype,
    o_dtype,
    seqlen_dtype,
    is_varlen,
    use_dht,
    state_v_first,
):
    batch_size = T.dynamic("batch_size")
    num_tokens = T.dynamic("num_tokens")
    num_chunks = T.dynamic("num_chunks")
    block_S = chunk_size

    if is_varlen:
        q_shape = (1, num_tokens, Hg, DK)
        k_shape = (1, num_tokens, Hg, DK)
        v_shape = (1, num_tokens, H, DV)
        o_shape = (1, num_tokens, H, DV)
        a_shape = (1, num_tokens, H, chunk_size)
        g_shape = (1, num_tokens, H)
        b_shape = (1, num_tokens, H)
        h_shape = (
            (1, num_chunks, H, DV, DK)
            if state_v_first
            else (1, num_chunks, H, DK, DV)
        )
    else:
        q_shape = (batch_size, num_tokens, Hg, DK)
        k_shape = (batch_size, num_tokens, Hg, DK)
        v_shape = (batch_size, num_tokens, H, DV)
        o_shape = (batch_size, num_tokens, H, DV)
        a_shape = (batch_size, num_tokens, H, chunk_size)
        g_shape = (batch_size, num_tokens, H)
        b_shape = (batch_size, num_tokens, H)
        h_shape = (
            (batch_size, num_chunks, H, DV, DK)
            if state_v_first
            else (batch_size, num_chunks, H, DK, DV)
        )
    h0_shape = (
        (batch_size, H, DV, DK)
        if state_v_first
        else (batch_size, H, DK, DV)
    )
    ht_shape = (
        (batch_size, H, DV, DK)
        if state_v_first
        else (batch_size, H, DK, DV)
    )

    @T.prim_func
    def tilelang_fused_chunk_gdr_bwd_kernel(
        do: T.Tensor(o_shape, dtype=o_dtype),
        dht: T.Tensor(ht_shape, dtype=accum_dtype),
        q: T.Tensor(q_shape, dtype=qkva_dtype),
        k: T.Tensor(k_shape, dtype=qkva_dtype),
        v: T.Tensor(v_shape, dtype=qkva_dtype),
        a: T.Tensor(a_shape, dtype=qkva_dtype),
        g: T.Tensor(g_shape, dtype=g_dtype),
        b: T.Tensor(b_shape, dtype=b_dtype),
        h: T.Tensor(h_shape, dtype=h_dtype),
        cu_seqlens: T.Tensor([batch_size + 1], dtype=seqlen_dtype),
        chunk_offsets: T.Tensor([batch_size + 1], dtype=seqlen_dtype),
        dq: T.Tensor(v_shape, dtype=qkva_dtype),
        dk: T.Tensor(v_shape, dtype=qkva_dtype),
        dv: T.Tensor(v_shape, dtype=qkva_dtype),
        dg: T.Tensor(g_shape, dtype=g_dtype),
        db: T.Tensor(b_shape, dtype=b_dtype),
        dh0: T.Tensor(h0_shape, dtype=accum_dtype),
    ):
        with T.Kernel(batch_size * H, threads=512) as (bbh,):
            bb, bh = bbh // H, bbh % H
            bhg = bh // (H // Hg)

            batch_idx = T.alloc_var("int32")
            seq_start_idx = T.alloc_var("int32")
            seq_end_idx = T.alloc_var("int32")
            chunk_start_idx = T.alloc_var("int32")
            batch_idx = 0 if is_varlen else bb
            seq_start_idx = cu_seqlens[bb] if is_varlen else 0
            seq_end_idx = cu_seqlens[bb + 1] if is_varlen else num_tokens
            chunk_start_idx = chunk_offsets[bb] if is_varlen else 0

            num_iters = T.alloc_var("int32")
            num_iters = T.ceildiv(seq_end_idx - seq_start_idx, block_S)

            # 2+2+2+2 + 1 + 4 = 13 units
            do_shared = T.alloc_shared((block_S, DV), dtype=o_dtype)
            q_shared = T.alloc_shared((block_S, DK), dtype=qkva_dtype)
            k_shared = T.alloc_shared((block_S, DK), dtype=qkva_dtype)
            v_shared = T.alloc_shared((block_S, DV), dtype=qkva_dtype)
            a_shared = T.alloc_shared((block_S, block_S), dtype=qkva_dtype)
            h_shared = T.alloc_shared(
                (DV, DK) if state_v_first else (DK, DV),
                dtype=h_dtype,
            )
            g_shared = T.alloc_shared((block_S), dtype=accum_dtype, scope="shared")
            g_exp_shared = T.alloc_shared((block_S), dtype=accum_dtype, scope="shared")
            g_rev_exp_shared = T.alloc_shared(
                (block_S), dtype=accum_dtype, scope="shared"
            )
            b_shared = T.alloc_shared((block_S), dtype=accum_dtype, scope="shared")

            # 2 units
            dqkv_shared = T.alloc_shared((block_S, DK), dtype=qkva_dtype)
            dg_shared = T.alloc_shared((block_S), dtype=accum_dtype, scope="shared")
            db_shared = T.alloc_shared((block_S), dtype=accum_dtype, scope="shared")

            # 1+1 + 2+2+2 + 4 = 12 units
            tmp_shared_1_1 = T.alloc_shared((block_S, block_S), dtype=qkva_dtype)
            tmp_shared_1_2 = T.alloc_shared((block_S, block_S), dtype=qkva_dtype)
            tmp_shared_1_3 = T.alloc_shared((block_S, block_S), dtype=qkva_dtype)
            tmp_shared_2_1 = T.alloc_shared((block_S, DK), dtype=qkva_dtype)
            tmp_shared_2_2 = T.alloc_shared((block_S, DK), dtype=qkva_dtype)
            tmp_shared_2_3 = T.alloc_shared((block_S, DK), dtype=qkva_dtype)
            tmp_shared_4_1 = T.alloc_shared(
                (DV, DK) if state_v_first else (DK, DV),
                dtype=qkva_dtype,
            )

            # CONSUMER_K
            dk_fragment = T.alloc_fragment((block_S, DK), dtype=accum_dtype)
            dv_fragment = T.alloc_fragment((block_S, DK), dtype=accum_dtype)
            odot_fragment_1 = T.alloc_fragment((block_S, DK), dtype=accum_dtype)
            dg_fragment_1 = T.alloc_fragment((block_S), dtype=accum_dtype)
            dg_last_local_1 = T.alloc_fragment((1), dtype=accum_dtype)

            # CONSUMER_A
            mask_fragment = T.alloc_fragment((block_S, block_S), dtype=accum_dtype)
            p_fragment = T.alloc_fragment((block_S, block_S), dtype=accum_dtype)
            a_fragment = T.alloc_fragment((block_S, block_S), dtype=accum_dtype)
            dp_fragment = T.alloc_fragment((block_S, block_S), dtype=accum_dtype)
            da_fragment = T.alloc_fragment((block_S, block_S), dtype=accum_dtype)
            hi_fragment = T.alloc_fragment((block_S, block_S), dtype="uint16")
            lo_fragment = T.alloc_fragment((block_S, block_S), dtype="uint16")
            uint32_fragment = T.alloc_fragment((block_S, block_S), dtype="uint32")
            u_fragment = T.alloc_fragment((block_S, DK), dtype=accum_dtype)
            dq_fragment = T.alloc_fragment((block_S, DK), dtype=accum_dtype)
            db_fragment = T.alloc_fragment((block_S), dtype=accum_dtype)
            odot_fragment_2 = T.alloc_fragment((block_S, DK), dtype=accum_dtype)
            dg_fragment_2 = T.alloc_fragment((block_S), dtype=accum_dtype)

            # CONSUMER_S
            dh_fragment = T.alloc_fragment(
                (DV, DK) if state_v_first else (DK, DV),
                dtype=accum_dtype,
            )
            _odot_fragment_3 = T.alloc_fragment(
                (DV, DK) if state_v_first else (DK, DV),
                dtype=accum_dtype,
            )
            reduce_fragment = T.alloc_fragment((128, 2), dtype=accum_dtype)
            dg_last_local_3 = T.alloc_fragment((1), dtype=accum_dtype)
            g_last_local_3 = T.alloc_local((1), dtype=accum_dtype)

            # 16 stages
            bar_00 = T.alloc_barrier(arrive_count=448)
            bar_01 = T.alloc_barrier(arrive_count=384)
            bar_02 = T.alloc_barrier(arrive_count=288)
            bar_03 = T.alloc_barrier(arrive_count=256)
            bar_04 = T.alloc_barrier(arrive_count=416)
            bar_05 = T.alloc_barrier(arrive_count=288)
            bar_06 = T.alloc_barrier(arrive_count=256)
            bar_07 = T.alloc_barrier(arrive_count=256)
            bar_08 = T.alloc_barrier(arrive_count=384)
            bar_09 = T.alloc_barrier(arrive_count=256)
            bar_10 = T.alloc_barrier(arrive_count=288)
            bar_11 = T.alloc_barrier(arrive_count=256)
            bar_12 = T.alloc_barrier(arrive_count=128)
            bar_13 = T.alloc_barrier(arrive_count=256)
            bar_14 = T.alloc_barrier(arrive_count=256)
            bar_15 = T.alloc_barrier(arrive_count=256)

            T.annotate_layout(
                {
                    do_shared: tilelang.layout.make_swizzled_layout(do_shared),
                    q_shared: tilelang.layout.make_swizzled_layout(q_shared),
                    k_shared: tilelang.layout.make_swizzled_layout(k_shared),
                    v_shared: tilelang.layout.make_swizzled_layout(v_shared),
                    a_shared: tilelang.layout.make_swizzled_layout(a_shared),
                    h_shared: tilelang.layout.make_swizzled_layout(h_shared),
                    dqkv_shared: tilelang.layout.make_swizzled_layout(dqkv_shared),
                    tmp_shared_1_1: tilelang.layout.make_swizzled_layout(
                        tmp_shared_1_1
                    ),
                    tmp_shared_1_2: tilelang.layout.make_swizzled_layout(
                        tmp_shared_1_2
                    ),
                    tmp_shared_1_3: tilelang.layout.make_swizzled_layout(
                        tmp_shared_1_3
                    ),
                    tmp_shared_2_1: tilelang.layout.make_swizzled_layout(
                        tmp_shared_2_1
                    ),
                    tmp_shared_2_2: tilelang.layout.make_swizzled_layout(
                        tmp_shared_2_2
                    ),
                    tmp_shared_2_3: tilelang.layout.make_swizzled_layout(
                        tmp_shared_2_3
                    ),
                    tmp_shared_4_1: tilelang.layout.make_swizzled_layout(
                        tmp_shared_4_1
                    ),
                }
            )

            # T.use_swizzle(10)

            tx = T.get_thread_binding()

            PRODUCER_NREG = 24
            CONSUMER_K_NREG = 144
            CONSUMER_A_NREG = 184
            CONSUMER_S_NREG = 160

            # Prefetch the last chunk of data
            if state_v_first:
                T.copy(
                    h[batch_idx, chunk_start_idx + num_iters - 1, bh, 0:DV, 0:DK],
                    h_shared,
                )
            else:
                T.copy(
                    h[batch_idx, chunk_start_idx + num_iters - 1, bh, 0:DK, 0:DV],
                    h_shared,
                )
            for j_s, j_k in T.Parallel(block_S, DK):
                if seq_start_idx + (num_iters - 1) * block_S + j_s < seq_end_idx:
                    q_shared[j_s, j_k] = q[
                        batch_idx,
                        seq_start_idx + (num_iters - 1) * block_S + j_s,
                        bhg,
                        j_k,
                    ]
                else:
                    q_shared[j_s, j_k] = 0
            for j_s, j_k in T.Parallel(block_S, DK):
                if seq_start_idx + (num_iters - 1) * block_S + j_s < seq_end_idx:
                    k_shared[j_s, j_k] = k[
                        batch_idx,
                        seq_start_idx + (num_iters - 1) * block_S + j_s,
                        bhg,
                        j_k,
                    ]
                else:
                    k_shared[j_s, j_k] = 0
            for j_s, j_v in T.Parallel(block_S, DV):
                if seq_start_idx + (num_iters - 1) * block_S + j_s < seq_end_idx:
                    v_shared[j_s, j_v] = v[
                        batch_idx,
                        seq_start_idx + (num_iters - 1) * block_S + j_s,
                        bh,
                        j_v,
                    ]
                else:
                    v_shared[j_s, j_v] = 0
            for j_s, j_t in T.Parallel(block_S, block_S):
                if seq_start_idx + (num_iters - 1) * block_S + j_s < seq_end_idx:
                    a_shared[j_s, j_t] = a[
                        batch_idx,
                        seq_start_idx + (num_iters - 1) * block_S + j_s,
                        bh,
                        j_t,
                    ]
                else:
                    a_shared[j_s, j_t] = 0
            for j_s, j_v in T.Parallel(block_S, DV):
                if seq_start_idx + (num_iters - 1) * block_S + j_s < seq_end_idx:
                    do_shared[j_s, j_v] = do[
                        batch_idx,
                        seq_start_idx + (num_iters - 1) * block_S + j_s,
                        bh,
                        j_v,
                    ]
                else:
                    do_shared[j_s, j_v] = 0
            for j_s in T.Parallel(block_S):
                if seq_start_idx + (num_iters - 1) * block_S + j_s < seq_end_idx:
                    g_shared[j_s] = g[
                        batch_idx, seq_start_idx + (num_iters - 1) * block_S + j_s, bh
                    ]
                else:
                    g_shared[j_s] = g[batch_idx, seq_end_idx - 1, bh]
            for j_s in T.Parallel(block_S):
                if seq_start_idx + (num_iters - 1) * block_S + j_s < seq_end_idx:
                    b_shared[j_s] = b[
                        batch_idx, seq_start_idx + (num_iters - 1) * block_S + j_s, bh
                    ]
                else:
                    b_shared[j_s] = 0
            T.fence_proxy_async()

            if tx < 128:
                T.set_max_nreg(CONSUMER_S_NREG, 1)

                if use_dht:
                    if state_v_first:
                        T.copy(dht[bb, bh, 0:DV, 0:DK], dh_fragment)
                    else:
                        T.copy(dht[bb, bh, 0:DK, 0:DV], dh_fragment)
                else:
                    T.clear(dh_fragment)
                T.copy(dh_fragment, tmp_shared_4_1)
                T.fence_proxy_async()

                for i_s in T.serial(num_iters):
                    T.barrier_arrive(bar_00)

                    # 00
                    T.barrier_wait(bar_00, (i_s + 0) % 2)
                    for j_s in T.Parallel(block_S):
                        g_exp_shared[j_s] = T.exp2(g_shared[j_s] * 1.442695)
                        g_rev_exp_shared[j_s] = T.exp2(
                            (g_shared[block_S - 1] - g_shared[j_s]) * 1.442695
                        )
                    T.barrier_arrive(bar_01)

                    # 01, 02, 03
                    T.barrier_wait(bar_01, (i_s + 0) % 2)
                    g_last_local_3[0] = g_exp_shared[block_S - 1]
                    # dS0 = g_last * dSt
                    if state_v_first:
                        for j_v, j_k in T.Parallel(DV, DK):
                            dh_fragment[j_v, j_k] *= g_last_local_3[0]
                    else:
                        for j_k, j_v in T.Parallel(DK, DV):
                            dh_fragment[j_k, j_v] *= g_last_local_3[0]
                    T.barrier_arrive(bar_04)

                    # 04, 05, 06, 07
                    T.barrier_wait(bar_04, (i_s + 0) % 2)
                    # dg_last += sum(dS0 * S0)
                    T.clear(reduce_fragment)
                    if state_v_first:
                        for j_v, j_k in T.Parallel(DV, DK):
                            reduce_fragment[
                                j_v % 64 // 16 * 32
                                + j_v % 8 * 4
                                + j_k % 8 // 2,
                                j_k % 2,
                            ] += dh_fragment[j_v, j_k] * h_shared[j_v, j_k]
                    else:
                        for j_k, j_v in T.Parallel(DK, DV):
                            reduce_fragment[
                                j_k % 64 // 16 * 32
                                + j_k % 8 * 4
                                + j_v % 8 // 2,
                                j_v % 2,
                            ] += dh_fragment[j_k, j_v] * h_shared[j_k, j_v]
                    T.barrier_arrive(bar_08)
                    T.barrier_wait(bar_08, (i_s + 0) % 2)
                    T.barrier_wait(bar_09, (i_s + 0) % 2)

                    # 10
                    T.barrier_wait(bar_10, (i_s + 0) % 2)
                    T.reduce_sum(
                        T.reshape(reduce_fragment, (128 * 2,)),
                        dg_last_local_3,
                        dim=0,
                        clear=True,
                    )
                    dg_shared[block_S - 1] += dg_last_local_3[0]
                    T.barrier_arrive(bar_11)

                    # 11
                    T.barrier_wait(bar_11, (i_s + 0) % 2)
                    # dS0 += K^T @ dVg
                    if state_v_first:
                        T.gemm(
                            tmp_shared_2_3,
                            tmp_shared_2_2,
                            dh_fragment,
                            transpose_A=True,
                            clear_accum=False,
                        )
                    else:
                        T.gemm(
                            tmp_shared_2_2,
                            tmp_shared_2_3,
                            dh_fragment,
                            transpose_A=True,
                            clear_accum=False,
                        )
                    T.barrier_arrive(bar_12)
                    T.barrier_wait(bar_12, (i_s + 0) % 2)

                    # 13
                    T.barrier_wait(bar_13, (i_s + 0) % 2)
                    # dOg = s * g * dO
                    for j_s, j_v in T.Parallel(block_S, DV):
                        tmp_shared_2_3[j_s, j_v] = (
                            scale * do_shared[j_s, j_v] * g_exp_shared[j_s]
                        )
                    T.fence_proxy_async()
                    T.barrier_arrive(bar_14)

                    # 14
                    T.barrier_wait(bar_14, (i_s + 0) % 2)
                    # dS0 += Q^T @ dOg
                    if state_v_first:
                        T.gemm(
                            tmp_shared_2_3,
                            tmp_shared_2_1,
                            dh_fragment,
                            transpose_A=True,
                            clear_accum=False,
                        )
                    else:
                        T.gemm(
                            tmp_shared_2_1,
                            tmp_shared_2_3,
                            dh_fragment,
                            transpose_A=True,
                            clear_accum=False,
                        )
                    T.barrier_arrive(bar_15)

                    # 15
                    T.barrier_wait(bar_15, (i_s + 0) % 2)
                    # S4[1] = dS0
                    T.copy(dh_fragment, tmp_shared_4_1)
                    T.fence_proxy_async()

                if state_v_first:
                    T.copy(dh_fragment, dh0[bb, bh, 0:DV, 0:DK])
                else:
                    T.copy(dh_fragment, dh0[bb, bh, 0:DK, 0:DV])

            elif tx < 256:
                T.set_max_nreg(CONSUMER_K_NREG, 1)

                for i_s in T.serial(num_iters):
                    T.barrier_arrive(bar_00)

                    # 16 == 00
                    T.barrier_wait(bar_00, (i_s + 0) % 2)
                    # S2[S] dK
                    if i_s > 0:
                        T.copy(dk_fragment, dqkv_shared)
                    T.barrier_arrive(bar_01)

                    # 01
                    T.barrier_wait(bar_01, (i_s + 0) % 2)
                    # dV' = K @ dSt
                    if state_v_first:
                        T.gemm(
                            k_shared,
                            tmp_shared_4_1,
                            dv_fragment,
                            transpose_B=True,
                            clear_accum=True,
                        )
                    else:
                        T.gemm(
                            k_shared, tmp_shared_4_1, dv_fragment, clear_accum=True
                        )
                    # dV' = g_last/g * dV'
                    for j_s, j_v in T.Parallel(block_S, DV):
                        dv_fragment[j_s, j_v] *= g_rev_exp_shared[j_s]
                    T.barrier_arrive(bar_02)

                    # 02
                    T.barrier_wait(bar_02, (i_s + 0) % 2)
                    # dV' += Pg^T @ dO
                    T.gemm(
                        tmp_shared_1_1,
                        do_shared,
                        dv_fragment,
                        transpose_A=True,
                        clear_accum=False,
                    )
                    T.barrier_arrive(bar_03)

                    # 03
                    T.barrier_wait(bar_03, (i_s + 0) % 2)
                    # S2[1] dV'
                    T.copy(dv_fragment, tmp_shared_2_1)
                    T.fence_proxy_async()
                    T.barrier_arrive(bar_04)

                    # 04
                    T.barrier_wait(bar_04, (i_s + 0) % 2)
                    # dV = Ag^T @ dV'
                    T.gemm(
                        tmp_shared_1_2,
                        tmp_shared_2_1,
                        dv_fragment,
                        transpose_A=True,
                        clear_accum=True,
                    )
                    # S2[S] dV
                    T.copy(dv_fragment, dqkv_shared)
                    T.barrier_arrive(bar_05)

                    # 05
                    T.barrier_wait(bar_05, (i_s + 0) % 2)
                    # dVg = -g * dV
                    for j_s, j_v in T.Parallel(block_S, DV):
                        dv_fragment[j_s, j_v] = (
                            -dv_fragment[j_s, j_v] * g_exp_shared[j_s]
                        )
                    # dg += sum(dVg * U)
                    T.copy(tmp_shared_2_3, odot_fragment_1)
                    for j_s, j_v in T.Parallel(block_S, DV):
                        odot_fragment_1[j_s, j_v] *= dv_fragment[j_s, j_v]
                    T.reduce_sum(odot_fragment_1, dg_fragment_1, dim=1, clear=True)
                    T.copy(dg_fragment_1, dg_shared)
                    # S2[3] dVg
                    T.copy(dv_fragment, tmp_shared_2_3)
                    T.fence_proxy_async()
                    T.barrier_arrive(bar_06)

                    # 06
                    T.barrier_wait(bar_06, (i_s + 0) % 2)
                    # S2[2] K
                    T.copy(k_shared, odot_fragment_1)
                    T.copy(odot_fragment_1, tmp_shared_2_2)
                    T.fence_proxy_async()
                    T.barrier_arrive(bar_07)

                    # 07
                    T.barrier_wait(bar_07, (i_s + 0) % 2)
                    # dK = V' @ dSt^T
                    if state_v_first:
                        T.gemm(
                            tmp_shared_2_1,
                            tmp_shared_4_1,
                            dk_fragment,
                            clear_accum=True,
                        )
                    else:
                        T.gemm(
                            tmp_shared_2_1,
                            tmp_shared_4_1,
                            dk_fragment,
                            transpose_B=True,
                            clear_accum=True,
                        )
                    T.barrier_arrive(bar_08)

                    # 08
                    T.barrier_wait(bar_08, (i_s + 0) % 2)
                    # dK = g_last/g * dK
                    for j_s, j_k in T.Parallel(block_S, DK):
                        dk_fragment[j_s, j_k] *= g_rev_exp_shared[j_s]
                    # dg -= sum(K * dK)
                    for j_s, j_k in T.Parallel(block_S, DK):
                        odot_fragment_1[j_s, j_k] *= -dk_fragment[j_s, j_k]
                    T.reduce_sum(odot_fragment_1, dg_fragment_1, dim=1, clear=True)
                    for j_s in T.Parallel(block_S):
                        dg_shared[j_s] += dg_fragment_1[j_s]
                    # dg_last += sum(K * dK)
                    T.reduce_sum(dg_fragment_1, dg_last_local_1, dim=0, clear=True)
                    # Sg[S] dg
                    dg_shared[block_S - 1] -= dg_last_local_1[0]
                    T.barrier_arrive(bar_09)

                    # 09
                    T.barrier_wait(bar_09, (i_s + 0) % 2)
                    # dK += dVg @ S0^T
                    if state_v_first:
                        T.gemm(
                            tmp_shared_2_3,
                            h_shared,
                            dk_fragment,
                            clear_accum=False,
                        )
                    else:
                        T.gemm(
                            tmp_shared_2_3,
                            h_shared,
                            dk_fragment,
                            transpose_B=True,
                            clear_accum=False,
                        )
                    T.barrier_arrive(bar_10)
                    T.barrier_wait(bar_10, (i_s + 0) % 2)

                    # 12
                    T.barrier_wait(bar_12, (i_s + 0) % 2)
                    # dK += dP^T @ Q
                    T.gemm(
                        tmp_shared_1_1,
                        tmp_shared_2_1,
                        dk_fragment,
                        transpose_A=True,
                        clear_accum=False,
                    )
                    T.barrier_arrive(bar_13)
                    T.barrier_wait(bar_13, (i_s + 0) % 2)

                    # 15
                    T.barrier_wait(bar_15, (i_s + 0) % 2)
                    # dK += dAs @ K
                    T.gemm(
                        tmp_shared_1_2, tmp_shared_2_2, dk_fragment, clear_accum=False
                    )

                for j_s, j_k in T.Parallel(block_S, DK):
                    if seq_start_idx + j_s < seq_end_idx:
                        dk[batch_idx, seq_start_idx + j_s, bh, j_k] = dk_fragment[
                            j_s, j_k
                        ]

            elif tx < 384:
                T.set_max_nreg(CONSUMER_A_NREG, 1)

                for i_s in T.serial(num_iters):
                    T.barrier_arrive(bar_00)

                    # 00
                    T.barrier_wait(bar_00, (i_s + 0) % 2)
                    # P = Q @ K^T
                    T.gemm(
                        q_shared,
                        k_shared,
                        p_fragment,
                        transpose_B=True,
                        clear_accum=True,
                    )
                    T.barrier_arrive(bar_01)

                    # 01
                    T.barrier_wait(bar_01, (i_s + 0) % 2)
                    # G = Lower(diag(g) @ I @ diag(1/g))
                    for j_s, j_t in T.Parallel(block_S, block_S):
                        mask_fragment[j_s, j_t] = g_shared[j_s] - g_shared[j_t]
                    for j_s, j_t in T.Parallel(block_S, block_S):
                        if j_s >= j_t:
                            mask_fragment[j_s, j_t] = T.exp2(
                                mask_fragment[j_s, j_t] * 1.442695
                            )
                        else:
                            mask_fragment[j_s, j_t] = 0
                    # Pg = s * P * G
                    for j_s, j_t in T.Parallel(block_S, block_S):
                        p_fragment[j_s, j_t] *= mask_fragment[j_s, j_t]
                    for j_s, j_t in T.Parallel(block_S, block_S):
                        p_fragment[j_s, j_t] *= scale
                    # S1[1] Pg
                    T.copy(p_fragment, tmp_shared_1_1)
                    T.fence_proxy_async()
                    T.barrier_arrive(bar_02)

                    # 02
                    T.barrier_wait(bar_02, (i_s + 0) % 2)
                    # Ab = Ar * b
                    T.copy(a_shared, a_fragment)
                    for j_s, j_t in T.Parallel(block_S, block_S):
                        a_fragment[j_s, j_t] *= b_shared[j_t]
                    # Ag = G * Ab
                    for j_s, j_t in T.Parallel(block_S, block_S):
                        a_fragment[j_s, j_t] *= mask_fragment[j_s, j_t]
                    # S1[2] Ag
                    T.copy(a_fragment, tmp_shared_1_2)
                    T.fence_proxy_async()
                    T.barrier_arrive(bar_03)

                    # 03
                    T.barrier_wait(bar_03, (i_s + 0) % 2)
                    # U = K @ S0
                    if state_v_first:
                        T.gemm(
                            k_shared,
                            h_shared,
                            u_fragment,
                            transpose_B=True,
                            clear_accum=True,
                        )
                    else:
                        T.gemm(k_shared, h_shared, u_fragment, clear_accum=True)
                    T.barrier_arrive(bar_04)

                    # 04
                    T.barrier_wait(bar_04, (i_s + 0) % 2)
                    # S2[3] U
                    T.copy(u_fragment, tmp_shared_2_3)
                    T.fence_proxy_async()
                    # W = V - g * U
                    for j_s, j_v in T.Parallel(block_S, DV):
                        u_fragment[j_s, j_v] *= -g_exp_shared[j_s]
                    for j_s, j_v in T.Parallel(block_S, DV):
                        u_fragment[j_s, j_v] += v_shared[j_s, j_v]
                    # S2[2] W
                    T.copy(u_fragment, tmp_shared_2_2)
                    T.fence_proxy_async()
                    T.barrier_arrive(bar_05)

                    # 05
                    T.barrier_wait(bar_05, (i_s + 0) % 2)
                    # dAg = dV' @ W^T
                    T.gemm(
                        tmp_shared_2_1,
                        tmp_shared_2_2,
                        da_fragment,
                        transpose_B=True,
                        clear_accum=True,
                    )
                    # V' = Ag @ W
                    T.gemm(
                        tmp_shared_1_2, tmp_shared_2_2, u_fragment, clear_accum=True
                    )
                    # S2[1] V'
                    T.copy(u_fragment, tmp_shared_2_1)
                    T.fence_proxy_async()
                    T.barrier_arrive(bar_06)

                    # 06
                    T.barrier_wait(bar_06, (i_s + 0) % 2)
                    # dPg = dO @ V'^T
                    T.gemm(
                        do_shared,
                        tmp_shared_2_1,
                        dp_fragment,
                        transpose_B=True,
                        clear_accum=True,
                    )
                    T.barrier_arrive(bar_07)

                    # 07
                    T.barrier_wait(bar_07, (i_s + 0) % 2)
                    # dAb = G * dAg
                    for j_s, j_t in T.Parallel(block_S, block_S):
                        da_fragment[j_s, j_t] *= mask_fragment[j_s, j_t]
                    # dg += sum((dPg * P) - (dPg * P)^T)
                    T.copy(tmp_shared_1_1, p_fragment)
                    for j_s, j_t in T.Parallel(block_S, block_S):
                        p_fragment[j_s, j_t] *= dp_fragment[j_s, j_t]
                    # dP = s * G * dPg
                    for j_s, j_t in T.Parallel(block_S, block_S):
                        dp_fragment[j_s, j_t] *= mask_fragment[j_s, j_t]
                    for j_s, j_t in T.Parallel(block_S, block_S):
                        dp_fragment[j_s, j_t] *= scale
                    # S1[1] dP
                    T.copy(dp_fragment, tmp_shared_1_1)
                    T.fence_proxy_async()
                    T.barrier_arrive(bar_08)

                    # 08
                    T.barrier_wait(bar_08, (i_s + 0) % 2)
                    # dQ = dO @ S0^T
                    if state_v_first:
                        T.gemm(
                            do_shared,
                            h_shared,
                            dq_fragment,
                            clear_accum=True,
                        )
                    else:
                        T.gemm(
                            do_shared,
                            h_shared,
                            dq_fragment,
                            transpose_B=True,
                            clear_accum=True,
                        )
                    T.barrier_arrive(bar_09)

                    # 09
                    T.barrier_wait(bar_09, (i_s + 0) % 2)
                    # dQ = s * g * dQ
                    for j_s, j_k in T.Parallel(block_S, DK):
                        dq_fragment[j_s, j_k] *= g_exp_shared[j_s]
                    for j_s, j_k in T.Parallel(block_S, DK):
                        dq_fragment[j_s, j_k] *= scale
                    # S2[1] Q
                    T.copy(q_shared, odot_fragment_2)
                    # dg += sum(Q * dQ)
                    T.copy(odot_fragment_2, tmp_shared_2_1)
                    T.fence_proxy_async()
                    for j_s, j_k in T.Parallel(block_S, DK):
                        odot_fragment_2[j_s, j_k] *= dq_fragment[j_s, j_k]
                    T.reduce_sum(odot_fragment_2, dg_fragment_2, dim=1, clear=True)
                    T.barrier_arrive(bar_10)

                    # 10
                    T.barrier_wait(bar_10, (i_s + 0) % 2)
                    # dQ += dP @ K
                    T.gemm(
                        tmp_shared_1_1, tmp_shared_2_2, dq_fragment, clear_accum=False
                    )
                    # S2[S] dQ
                    T.copy(dq_fragment, dqkv_shared)
                    T.barrier_arrive(bar_11)

                    # 11, 12
                    T.barrier_wait(bar_11, (i_s + 0) % 2)
                    # dAb * Ar
                    T.copy(a_shared, a_fragment)
                    for j_s, j_t in T.Parallel(block_S, block_S):
                        a_fragment[j_s, j_t] *= da_fragment[j_s, j_t]
                    T.copy(a_fragment, tmp_shared_1_3)
                    # dAb * Ab [ = G * dAg * Ab ]
                    for j_s, j_t in T.Parallel(block_S, block_S):
                        a_fragment[j_s, j_t] *= b_shared[j_t]
                    # dg += sum((dAb * Ab) - (dAb * Ab)^T)
                    for j_s, j_t in T.Parallel(block_S, block_S):
                        a_fragment[j_s, j_t] += p_fragment[j_s, j_t]
                    for j_s, j_t in T.Parallel(block_S, block_S):
                        x = T.reinterpret(a_fragment[j_s, j_t], dtype="uint32")
                        lo_fragment[j_s, j_t] = x & 0xffff
                        hi_fragment[j_s, j_t] = x >> 16
                    for j_s, j_t in T.Parallel(block_S, block_S // 2):
                        for j_t_vec in T.vectorized(2):
                            tmp_shared_1_2[j_s, j_t * 2 + j_t_vec] = T.reinterpret(
                                hi_fragment[j_s, j_t * 2 + j_t_vec],
                                dtype=qkva_dtype,
                            )
                    for j_s, j_t in T.Parallel(block_S, block_S // 2):
                        for j_t_vec in T.vectorized(2):
                            hi_fragment[j_s, j_t * 2 + j_t_vec] = T.reinterpret(
                                tmp_shared_1_2[j_t * 2 + j_t_vec, j_s],
                                dtype="uint16",
                            )
                    for j_s, j_t in T.Parallel(block_S, block_S // 2):
                        for j_t_vec in T.vectorized(2):
                            tmp_shared_1_2[j_s, j_t * 2 + j_t_vec] = T.reinterpret(
                                lo_fragment[j_s, j_t * 2 + j_t_vec],
                                dtype=qkva_dtype,
                            )
                    for j_s, j_t in T.Parallel(block_S, block_S // 2):
                        for j_t_vec in T.vectorized(2):
                            lo_fragment[j_s, j_t * 2 + j_t_vec] = T.reinterpret(
                                tmp_shared_1_2[j_t * 2 + j_t_vec, j_s],
                                dtype="uint16",
                            )
                    for j_s, j_t in T.Parallel(block_S, block_S):
                        uint32_fragment[j_s, j_t] = (hi_fragment[j_s, j_t] << 16) + \
                            lo_fragment[j_s, j_t]
                        p_fragment[j_s, j_t] = T.reinterpret(
                            uint32_fragment[j_s, j_t],
                            dtype=accum_dtype,
                        )
                    for j_s, j_t in T.Parallel(block_S, block_S):
                        a_fragment[j_s, j_t] -= p_fragment[j_s, j_t]
                    T.reduce_sum(a_fragment, dg_fragment_2, dim=1, clear=False)
                    # Sg[S] dg
                    for j_s in T.Parallel(block_S):
                        dg_shared[j_s] += dg_fragment_2[j_s]
                    # db = sum((dAb * Ar)^T)
                    for j_s, j_t in T.Parallel(block_S, block_S):
                        a_fragment[j_s, j_t] = tmp_shared_1_3[j_t, j_s]
                    T.reduce_sum(a_fragment, db_fragment, dim=1, clear=True)
                    # dAr = dAb * b
                    for j_s, j_t in T.Parallel(block_S, block_S):
                        da_fragment[j_s, j_t] *= b_shared[j_t]
                    # S1[2] dAr
                    T.copy(da_fragment, tmp_shared_1_2)
                    T.fence_proxy_async()
                    T.barrier_arrive(bar_13)

                    # 13
                    T.barrier_wait(bar_13, (i_s + 0) % 2)
                    # dA = -Ar^T @ dAr @ Ar^T
                    T.gemm(
                        a_shared,
                        tmp_shared_1_2,
                        da_fragment,
                        transpose_A=True,
                        clear_accum=True,
                    )
                    T.copy(da_fragment, tmp_shared_1_2)
                    T.fence_proxy_async()
                    T.gemm(
                        tmp_shared_1_2,
                        a_shared,
                        da_fragment,
                        transpose_B=True,
                        clear_accum=True,
                    )
                    # At = K @ K^T
                    T.gemm(
                        tmp_shared_2_2,
                        tmp_shared_2_2,
                        a_fragment,
                        transpose_B=True,
                        clear_accum=True,
                    )
                    T.barrier_arrive(bar_14)

                    # 14
                    T.barrier_wait(bar_14, (i_s + 0) % 2)
                    for j_s, j_t in T.Parallel(block_S, block_S):
                        if j_s <= j_t:
                            da_fragment[j_s, j_t] = 0
                        else:
                            da_fragment[j_s, j_t] = -da_fragment[j_s, j_t]
                    # db += sum(dA * At)
                    for j_s, j_t in T.Parallel(block_S, block_S):
                        a_fragment[j_s, j_t] *= da_fragment[j_s, j_t]
                    T.reduce_sum(a_fragment, db_fragment, dim=1, clear=False)
                    T.copy(db_fragment, db_shared)
                    # dAt = b * dA
                    for j_s, j_t in T.Parallel(block_S, block_S):
                        da_fragment[j_s, j_t] *= b_shared[j_s]
                    # dAs = dAt + dAt^T
                    T.copy(da_fragment, tmp_shared_1_2)
                    for j_s, j_t in T.Parallel(block_S, block_S):
                        da_fragment[j_s, j_t] += tmp_shared_1_2[j_t, j_s]
                    # S1[1] dAs
                    T.copy(da_fragment, tmp_shared_1_2)
                    T.fence_proxy_async()
                    T.barrier_arrive(bar_15)
                    T.barrier_wait(bar_15, (i_s + 0) % 2)

            else:
                T.set_max_nreg(PRODUCER_NREG, 0)

                if tx < 384 + 32:
                    for i_s in T.serial(num_iters - 1):
                        chunk_idx = num_iters - i_s - 2
                        left = seq_start_idx + chunk_idx * block_S
                        right = left + block_S

                        T.barrier_arrive(bar_00)
                        T.barrier_wait(bar_00, (i_s + 0) % 2)

                        T.barrier_wait(bar_03, (i_s + 0) % 2)
                        for j_s in T.Parallel(block_S):
                            g_shared[j_s] = g[batch_idx, left + j_s, bh]

                        T.barrier_wait(bar_05, (i_s + 0) % 2)
                        T.tma_copy(
                            v[batch_idx, left:right, bh, 0:DV],
                            v_shared,
                            barrier=bar_00,
                        )

                        T.barrier_wait(bar_07, (i_s + 0) % 2)
                        T.tma_copy(
                            k[batch_idx, left:right, bhg, 0:DK],
                            k_shared,
                            barrier=bar_00,
                        )

                        T.barrier_wait(bar_10, (i_s + 0) % 2)
                        T.tma_copy(
                            q[batch_idx, left:right, bhg, 0:DK],
                            q_shared,
                            barrier=bar_00,
                        )

                    if num_iters > 0:
                        T.barrier_arrive(bar_00)

                elif tx < 384 + 64:  #
                    if bb == batch_size - 1:
                        for j_s, j_v in T.Parallel(block_S, DV):
                            if seq_end_idx + j_s < num_tokens:
                                dv[batch_idx, seq_end_idx + j_s, bh, j_v] = 0
                        for j_s, j_k in T.Parallel(block_S, DK):
                            if seq_end_idx + j_s < num_tokens:
                                dq[batch_idx, seq_end_idx + j_s, bh, j_k] = 0
                        for j_s, j_k in T.Parallel(block_S, DK):
                            if seq_end_idx + j_s < num_tokens:
                                dk[batch_idx, seq_end_idx + j_s, bh, j_k] = 0

                    for i_s in T.serial(num_iters):
                        left = seq_start_idx + (num_iters - i_s - 1) * block_S
                        right = left + block_S

                        T.barrier_arrive(bar_00)
                        T.barrier_wait(bar_00, (i_s + 0) % 2)

                        T.barrier_wait(bar_01, (i_s + 0) % 2)
                        if i_s == 1:
                            for j_s, j_k in T.Parallel(block_S, DK):
                                if left + block_S + j_s < seq_end_idx:
                                    dk[batch_idx, left + block_S + j_s, bh, j_k] = (
                                        dqkv_shared[j_s, j_k]
                                    )
                        elif i_s > 1:
                            T.copy(
                                dqkv_shared,
                                dk[
                                    batch_idx,
                                    left + block_S : right + block_S,
                                    bh,
                                    0:DK,
                                ],
                            )
                        T.barrier_arrive(bar_04)
                        T.barrier_wait(bar_04, (i_s + 0) % 2)

                        T.barrier_wait(bar_05, (i_s + 0) % 2)
                        if i_s == 0:
                            for j_s, j_v in T.Parallel(block_S, DV):
                                if left + j_s < seq_end_idx:
                                    dv[batch_idx, left + j_s, bh, j_v] = dqkv_shared[
                                        j_s, j_v
                                    ]
                        else:
                            T.copy(dqkv_shared, dv[batch_idx, left:right, bh, 0:DV])
                        T.barrier_arrive(bar_10)
                        T.barrier_wait(bar_10, (i_s + 0) % 2)

                        T.barrier_wait(bar_11, (i_s + 0) % 2)
                        if i_s == 0:
                            for j_s, j_k in T.Parallel(block_S, DK):
                                if left + j_s < seq_end_idx:
                                    dq[batch_idx, left + j_s, bh, j_k] = dqkv_shared[
                                        j_s, j_k
                                    ]
                        else:
                            T.copy(dqkv_shared, dq[batch_idx, left:right, bh, 0:DK])

                elif tx < 384 + 96:  #
                    for i_s in T.serial(num_iters - 1):
                        chunk_idx = num_iters - i_s - 2
                        left = seq_start_idx + chunk_idx * block_S
                        right = left + block_S

                        T.barrier_arrive(bar_02)
                        T.barrier_wait(bar_02, (i_s + 0) % 2)

                        T.barrier_wait(bar_10, (i_s + 0) % 2)
                        if state_v_first:
                            T.tma_copy(
                                h[
                                    batch_idx,
                                    chunk_start_idx + chunk_idx,
                                    bh,
                                    0:DV,
                                    0:DK,
                                ],
                                h_shared,
                                barrier=bar_02,
                            )
                        else:
                            T.tma_copy(
                                h[
                                    batch_idx,
                                    chunk_start_idx + chunk_idx,
                                    bh,
                                    0:DK,
                                    0:DV,
                                ],
                                h_shared,
                                barrier=bar_02,
                            )

                        T.barrier_wait(bar_14, (i_s + 0) % 2)
                        T.tma_copy(
                            a[batch_idx, left:right, bh, 0:block_S],
                            a_shared,
                            barrier=bar_02,
                        )

                        T.tma_copy(
                            do[batch_idx, left:right, bh, 0:DV],
                            do_shared,
                            barrier=bar_02,
                        )

                        T.barrier_wait(bar_15, (i_s + 0) % 2)
                        for j_s in T.Parallel(block_S):
                            b_shared[j_s] = b[batch_idx, left + j_s, bh]

                    if num_iters > 0:
                        T.barrier_wait(bar_00, (num_iters - 1) % 2)
                        T.barrier_arrive(bar_02)

                else:
                    if bb == batch_size - 1:
                        for j_s in T.Parallel(block_S):
                            if seq_end_idx + j_s < num_tokens:
                                dg[batch_idx, seq_end_idx + j_s, bh] = 0
                        for j_s in T.Parallel(block_S):
                            if seq_end_idx + j_s < num_tokens:
                                db[batch_idx, seq_end_idx + j_s, bh] = 0

                    for i_s in T.serial(num_iters):
                        left = seq_start_idx + (num_iters - i_s - 1) * block_S

                        T.barrier_arrive(bar_05)
                        T.barrier_wait(bar_05, (i_s + 0) % 2)

                        T.barrier_wait(bar_15, (i_s + 0) % 2)

                        if i_s == 0:
                            for j_s in T.Parallel(block_S):
                                if left + j_s < seq_end_idx:
                                    dg[batch_idx, left + j_s, bh] = dg_shared[j_s]
                            if (seq_end_idx - seq_start_idx) % block_S > 0:
                                dg[batch_idx, seq_end_idx - 1, bh] += dg_shared[
                                    block_S - 1
                                ]
                        else:
                            for j_s in T.Parallel(block_S):
                                dg[batch_idx, left + j_s, bh] = dg_shared[j_s]

                        if i_s == 0:
                            for j_s in T.Parallel(block_S):
                                if left + j_s < seq_end_idx:
                                    db[batch_idx, left + j_s, bh] = db_shared[j_s]
                        else:
                            for j_s in T.Parallel(block_S):
                                db[batch_idx, left + j_s, bh] = db_shared[j_s]

    return tilelang_fused_chunk_gdr_bwd_kernel


def fused_gdr_bwd(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    a: torch.Tensor,
    g: torch.Tensor,
    b: torch.Tensor,
    do: torch.Tensor,
    dht: torch.Tensor,
    h: torch.Tensor,
    scale: float | None = None,
    cu_seqlens: torch.LongTensor | None = None,
    chunk_size: int = 64,
    state_v_first: bool = False,
):
    batch_size, num_tokens, Hg, K = k.shape
    _, _, H, V = v.shape
    scale = scale or K ** (-0.5)
    assert K == V == 128
    assert chunk_size == 64

    if cu_seqlens is None:
        real_batch_size = batch_size
        cu_seqlens = torch.empty((batch_size + 1), dtype=torch.int32, device=k.device)
        chunk_offsets = torch.empty(
            (batch_size + 1), dtype=torch.int32, device=k.device
        )
        is_varlen = False
    else:
        real_batch_size = len(cu_seqlens) - 1
        chunk_offsets, _ = prepare_chunk_offsets(cu_seqlens, chunk_size)
        chunk_offsets = chunk_offsets.to(cu_seqlens.dtype)
        is_varlen = True

    use_dht = dht is not None
    if dht is None:
        dht = torch.empty(
            (real_batch_size, H, V, K)
            if state_v_first
            else (real_batch_size, H, K, V),
            dtype=torch.float32,
            device=k.device,
        )
    dq = torch.empty_like(v)
    dk = torch.empty_like(v)
    dv = torch.empty_like(v)
    dg = torch.empty_like(g)
    db = torch.empty_like(b)
    dh0 = torch.empty_like(dht)

    tilelang_fused_chunk_gdr_bwd_kernel = tilelang_fused_chunk_gdr_bwd(
        H,
        Hg,
        K,
        V,
        chunk_size,
        scale,
        qkva_dtype=q.dtype,
        g_dtype=g.dtype,
        b_dtype=b.dtype,
        h_dtype=h.dtype,
        o_dtype=do.dtype,
        seqlen_dtype=cu_seqlens.dtype,
        accum_dtype="float32",
        is_varlen=is_varlen,
        use_dht=use_dht,
        state_v_first=state_v_first,
    )
    tilelang_fused_chunk_gdr_bwd_kernel(
        do,
        dht,
        q,
        k,
        v,
        a,
        g,
        b,
        h,
        cu_seqlens,
        chunk_offsets,
        dq,
        dk,
        dv,
        dg,
        db,
        dh0,
    )

    return dq, dk, dv, dg, db, dh0
'''},
    {"op": "create", "file": "fla-prefill/prefill_kernels/flashqla/ops/gated_delta_rule/qla_chunk/hopper/fused_fwd.py", "content": r'''# Ported from flash_qla/ops/gated_delta_rule/chunk/hopper/fused_fwd.py
#
# Verbatim except for package-relative import paths.
# Copyright (c) 2026 The Qwen team, Alibaba Group.
# Licensed under The MIT License [see LICENSE for details]

import torch
import tilelang
import tilelang.language as T

from prefill_kernels.flashqla.utils import prepare_chunk_offsets


MULTI_PROCESSOR_COUNT = torch.cuda.get_device_properties().multi_processor_count
TARGET_NUM_CTAS = int(MULTI_PROCESSOR_COUNT * 0.7)


@tilelang.jit(
    # out_idx=[-3, -2, -1],
    pass_configs={
        tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: True,
        # tilelang.PassConfigKey.TL_DISABLE_THREAD_STORAGE_SYNC: True,
    },
)
def tilelang_fused_chunk_gdr_fwd(
    H,
    Hg,
    DK,
    DV,
    chunk_size,
    scale,
    accum_dtype,
    qkva_dtype,
    g_dtype,
    b_dtype,
    h0_dtype,
    ht_dtype,
    h_dtype,
    o_dtype,
    seqlen_dtype,
    use_initial_state,
    store_final_state,
    store_h,
    store_o,
    is_varlen,
    is_cp,
    state_v_first,
    block_DV=128,
):
    batch_size = T.dynamic("batch_size")
    num_tokens = T.dynamic("num_tokens")
    num_chunks = T.dynamic("num_chunks")
    raw_batch_size = T.dynamic("raw_batch_size")
    block_S = chunk_size

    if is_varlen:
        q_shape = (1, num_tokens, Hg, DK)
        k_shape = (1, num_tokens, Hg, DK)
        v_shape = (1, num_tokens, H, DV)
        o_shape = (1, num_tokens, H, DV)
        a_shape = (1, num_tokens, H, chunk_size)
        g_shape = (1, num_tokens, H)
        b_shape = (1, num_tokens, H)
        h_shape = (
            (1, num_chunks, H, DV, DK)
            if state_v_first
            else (1, num_chunks, H, DK, DV)
        )
    else:
        q_shape = (batch_size, num_tokens, Hg, DK)
        k_shape = (batch_size, num_tokens, Hg, DK)
        v_shape = (batch_size, num_tokens, H, DV)
        o_shape = (batch_size, num_tokens, H, DV)
        a_shape = (batch_size, num_tokens, H, chunk_size)
        g_shape = (batch_size, num_tokens, H)
        b_shape = (batch_size, num_tokens, H)
        h_shape = (
            (batch_size, num_chunks, H, DV, DK)
            if state_v_first
            else (batch_size, num_chunks, H, DK, DV)
        )
    h0_shape = (
        (batch_size, H, DV, DK)
        if state_v_first
        else (batch_size, H, DK, DV)
    )
    ht_shape = (
        (raw_batch_size, H, DV, DK)
        if state_v_first
        else (raw_batch_size, H, DK, DV)
    )

    @T.prim_func
    def tilelang_fused_chunk_gdr_fwd_kernel(
        q: T.Tensor(q_shape, dtype=qkva_dtype),
        k: T.Tensor(k_shape, dtype=qkva_dtype),
        v: T.Tensor(v_shape, dtype=qkva_dtype),
        a: T.Tensor(a_shape, dtype=qkva_dtype),
        g: T.Tensor(g_shape, dtype=g_dtype),
        b: T.Tensor(b_shape, dtype=b_dtype),
        h0: T.Tensor(h0_shape, dtype=h0_dtype),
        cu_seqlens: T.Tensor([batch_size + 1], dtype=seqlen_dtype),
        chunk_offsets: T.Tensor([batch_size + 1], dtype=seqlen_dtype),
        cp_seq_map: T.Tensor([batch_size], dtype=seqlen_dtype),
        raw_cu_seqlens: T.Tensor([raw_batch_size + 1], dtype=seqlen_dtype),
        o: T.Tensor(o_shape, dtype=o_dtype),
        h: T.Tensor(h_shape, dtype=h_dtype),
        ht: T.Tensor(ht_shape, dtype=ht_dtype),
    ):
        with T.Kernel(T.ceildiv(DV, block_DV) * batch_size * H, threads=512) as (bbhv,):
            bbh, bv = bbhv // T.ceildiv(DV, block_DV), bbhv % T.ceildiv(DV, block_DV)
            bb, bh = bbh // H, bbh % H
            bhg = bh // (H // Hg)

            DV_start = bv * block_DV
            DV_end = (bv + 1) * block_DV

            batch_idx = T.alloc_var("int32")
            seq_start_idx = T.alloc_var("int32")
            seq_end_idx = T.alloc_var("int32")
            seq_split_idx = T.alloc_var("int32")
            chunk_start_idx = T.alloc_var("int32")
            chunk_split_idx = T.alloc_var("int32")

            batch_idx = 0 if is_varlen else bb
            seq_start_idx = cu_seqlens[bb] if is_varlen else 0
            seq_end_idx = cu_seqlens[bb + 1] if is_varlen else num_tokens
            chunk_start_idx = chunk_offsets[bb] if is_varlen else 0

            raw_batch_idx = T.alloc_var("int32")
            raw_seq_end_idx = T.alloc_var("int32")
            need_store_final_state = T.alloc_var("bool")
            raw_batch_idx = cp_seq_map[bb] if is_cp else bb
            raw_seq_end_idx = (
                raw_cu_seqlens[raw_batch_idx + 1] if is_cp else seq_end_idx
            )
            need_store_final_state = store_final_state & (
                raw_seq_end_idx == seq_end_idx
            )

            num_iters = T.alloc_var("int32")
            num_unmasked_iters = T.alloc_var("int32")
            num_iters = T.ceildiv(seq_end_idx - seq_start_idx, block_S)
            num_unmasked_iters = (seq_end_idx - seq_start_idx) // block_S

            q_shared = T.alloc_shared((2, block_S, DK), dtype=qkva_dtype)
            k_shared = T.alloc_shared((2, block_S, DK), dtype=qkva_dtype)
            v_shared = T.alloc_shared((2, block_S, block_DV), dtype=qkva_dtype)
            a_shared = T.alloc_shared((2, block_S, block_S), dtype=qkva_dtype)
            g_shared = T.alloc_shared((2, block_S), dtype=accum_dtype, scope="shared")
            b_shared = T.alloc_shared((2, block_S), dtype=accum_dtype, scope="shared")

            o_shared = T.alloc_shared((block_S, block_DV), dtype=o_dtype)
            h_shared = T.alloc_shared(
                (block_DV, DK) if state_v_first else (DK, block_DV),
                dtype=qkva_dtype,
            )
            vd_shared = T.alloc_shared((block_S, block_DV), dtype=qkva_dtype)
            vn_shared = T.alloc_shared((block_S, block_DV), dtype=qkva_dtype)
            p_shared = T.alloc_shared((block_S, block_S), dtype=qkva_dtype)
            g_exp_shared = T.alloc_shared((block_S), dtype=accum_dtype, scope="shared")
            g_rev_exp_shared = T.alloc_shared(
                (block_S), dtype=accum_dtype, scope="shared"
            )

            h_fragment = T.alloc_fragment(
                (block_DV, DK) if state_v_first else (DK, block_DV),
                dtype=accum_dtype,
            )
            o_fragment = T.alloc_fragment((block_S, block_DV), dtype=accum_dtype)
            v_fragment = T.alloc_fragment((block_S, block_DV), dtype=accum_dtype)
            u_fragment = T.alloc_fragment((block_S, block_DV), dtype=accum_dtype)
            p_fragment = T.alloc_fragment((block_S, block_S), dtype=accum_dtype)
            a_fragment = T.alloc_fragment((block_S, block_S), dtype=accum_dtype)
            g_fragment = T.alloc_fragment((block_S, block_S), dtype=accum_dtype)
            g_last_local = T.alloc_local((1), dtype=accum_dtype)

            data_is_ready = T.alloc_barrier(arrive_count=[96] * 2)
            data_is_free = T.alloc_barrier(arrive_count=[384] * 2)

            bar_o = T.alloc_barrier(arrive_count=128)
            bar_0 = T.alloc_barrier(arrive_count=416)
            bar_1 = T.alloc_barrier(arrive_count=256)
            _bar_2 = T.alloc_barrier(arrive_count=128)
            bar_3 = T.alloc_barrier(arrive_count=128)
            bar_4 = T.alloc_barrier(arrive_count=128)
            bar_5 = T.alloc_barrier(arrive_count=416)

            T.use_swizzle(10)

            tx = T.get_thread_binding()

            PRODUCER_NREG = 32
            CONSUMER_V_NREG = 128
            CONSUMER_S_NREG = 160
            CONSUMER_O_NREG = 128

            if tx < 128:
                T.set_max_nreg(CONSUMER_S_NREG, 1)

                # Initialize S
                if use_initial_state:
                    if state_v_first:
                        T.copy(
                            h0[bb, bh, DV_start:DV_end, 0:DK],
                            h_fragment,
                        )
                    else:
                        T.copy(
                            h0[bb, bh, 0:DK, DV_start:DV_end],
                            h_fragment,
                        )
                else:
                    T.clear(h_fragment)

                # Main Loop
                for i_s in T.serial(num_iters):
                    # [STAGE 0]
                    T.barrier_wait(data_is_ready[i_s % 2], (i_s // 2 + 0) % 2)
                    T.barrier_arrive(bar_0)

                    # [STAGE 0] 0
                    T.barrier_wait(bar_0, i_s % 2)
                    # S4[S] S
                    T.copy(h_fragment, h_shared)
                    T.fence_proxy_async()
                    T.barrier_arrive(bar_1)

                    # [STAGE 0] 2, 3, 4
                    T.barrier_wait(bar_1, i_s % 2)
                    # S = g_last * S
                    g_last_local[0] = g_exp_shared[block_S - 1]
                    if state_v_first:
                        for j_v, j_k in T.Parallel(block_DV, DK):
                            h_fragment[j_v, j_k] *= g_last_local[0]
                    else:
                        for j_k, j_v in T.Parallel(DK, block_DV):
                            h_fragment[j_k, j_v] *= g_last_local[0]
                    T.barrier_arrive(bar_5)

                    # [STAGE 0] 5
                    T.barrier_wait(bar_5, i_s % 2)
                    # S += K^T @ V'
                    if state_v_first:
                        T.gemm(
                            vn_shared,
                            k_shared[i_s % 2, :, :],
                            h_fragment,
                            transpose_A=True,
                            clear_accum=False,
                        )
                    else:
                        T.gemm(
                            k_shared[i_s % 2, :, :],
                            vn_shared,
                            h_fragment,
                            transpose_A=True,
                            clear_accum=False,
                        )

                    T.barrier_arrive(data_is_free[i_s % 2])

                # Store final S
                if need_store_final_state:
                    if state_v_first:
                        T.copy(
                            h_fragment,
                            ht[raw_batch_idx, bh, DV_start:DV_end, 0:DK],
                        )
                    else:
                        T.copy(
                            h_fragment,
                            ht[raw_batch_idx, bh, 0:DK, DV_start:DV_end],
                        )

            elif tx < 256:
                T.set_max_nreg(CONSUMER_V_NREG, 1)

                # Main Loop
                for i_s in T.serial(num_iters):
                    # [STAGE 0]
                    T.barrier_wait(data_is_ready[i_s % 2], (i_s // 2 + 0) % 2)
                    T.barrier_arrive(bar_0)

                    # [STAGE 0] 0
                    T.barrier_wait(bar_0, i_s % 2)
                    # Precompute g, g_last/g
                    for j_s in T.Parallel(block_S):
                        g_exp_shared[j_s] = T.exp2(g_shared[i_s % 2, j_s] * 1.442695)
                    for j_s in T.Parallel(block_S):
                        g_rev_exp_shared[j_s] = T.if_then_else(
                            seq_start_idx + i_s * block_S + j_s < seq_end_idx,
                            T.exp2(
                                (
                                    g_shared[i_s % 2, block_S - 1]
                                    - g_shared[i_s % 2, j_s]
                                )
                                * 1.442695
                            ),
                            0.0,
                        )
                    T.barrier_arrive(bar_1)

                    # [STAGE 0] 1
                    T.barrier_wait(bar_1, i_s % 2)
                    # U = K @ S
                    if state_v_first:
                        T.gemm(
                            k_shared[i_s % 2, :, :],
                            h_shared,
                            u_fragment,
                            transpose_B=True,
                            clear_accum=True,
                        )
                    else:
                        T.gemm(
                            k_shared[i_s % 2, :, :],
                            h_shared,
                            u_fragment,
                            clear_accum=True,
                        )

                    # [STAGE 0] 2
                    # W = V - g * U
                    for j_s, j_v in T.Parallel(block_S, block_DV):
                        u_fragment[j_s, j_v] *= -g_exp_shared[j_s]
                    for j_s, j_v in T.Parallel(block_S, block_DV):
                        u_fragment[j_s, j_v] += v_shared[i_s % 2, j_s, j_v]
                    # S2[V] W
                    for j_s, j_v in T.Parallel(block_S, block_DV):
                        v_shared[i_s % 2, j_s, j_v] = u_fragment[j_s, j_v]
                    T.fence_proxy_async()

                    # [STAGE 0] 3
                    T.barrier_wait(bar_3, i_s % 2)
                    # Vd = Ag @ W
                    T.gemm(
                        a_shared[i_s % 2, :, :],
                        v_shared[i_s % 2, :, :],
                        v_fragment,
                        clear_accum=True,
                    )
                    # S2[2] Vd
                    T.copy(v_fragment, vd_shared)
                    T.fence_proxy_async()
                    T.barrier_arrive(bar_4)

                    # [STAGE 0] 4
                    # V' = g_last/g Vd
                    for j_s, j_v in T.Parallel(block_S, block_DV):
                        v_fragment[j_s, j_v] *= g_rev_exp_shared[j_s]
                    # S2[1] V'
                    T.copy(v_fragment, vn_shared)
                    T.fence_proxy_async()
                    T.barrier_arrive(bar_5)

                    T.barrier_wait(bar_5, i_s % 2)

                    T.barrier_arrive(data_is_free[i_s % 2])

            elif tx < 384:
                T.set_max_nreg(CONSUMER_O_NREG, 1)

                # Main Loop
                for i_s in T.serial(num_iters):
                    # [STAGE 0]
                    T.barrier_wait(data_is_ready[i_s % 2], (i_s // 2 + 0) % 2)
                    T.barrier_arrive(bar_0)

                    # [STAGE 0] 0
                    T.barrier_wait(bar_0, i_s % 2)
                    # P = Q K^T
                    T.gemm(
                        q_shared[i_s % 2, :, :],
                        k_shared[i_s % 2, :, :],
                        p_fragment,
                        transpose_B=True,
                        clear_accum=True,
                    )

                    # [STAGE 0] 1
                    # G = Lower(diag(g) @ I @ diag(1/g))
                    for j_s, j_t in T.Parallel(block_S, block_S):
                        g_fragment[j_s, j_t] = (
                            g_shared[i_s % 2, j_s] - g_shared[i_s % 2, j_t]
                        )
                    for j_s, j_t in T.Parallel(block_S, block_S):
                        if j_s >= j_t:
                            g_fragment[j_s, j_t] = T.exp2(
                                g_fragment[j_s, j_t] * 1.442695
                            )
                        else:
                            g_fragment[j_s, j_t] = 0
                    # Ag = G * Ar * b
                    for j_s, j_t in T.Parallel(block_S, block_S):
                        a_fragment[j_s, j_t] = a_shared[i_s % 2, j_s, j_t]
                    for j_s, j_t in T.Parallel(block_S, block_S):
                        a_fragment[j_s, j_t] *= g_fragment[j_s, j_t]
                    for j_s, j_t in T.Parallel(block_S, block_S):
                        a_fragment[j_s, j_t] *= b_shared[i_s % 2, j_t]
                    for j_s, j_t in T.Parallel(block_S, block_S):
                        a_shared[i_s % 2, j_s, j_t] = a_fragment[j_s, j_t]

                    # [STAGE 0] 2
                    T.barrier_wait(bar_1, i_s % 2)
                    # O = Q @ S
                    if state_v_first:
                        T.gemm(
                            q_shared[i_s % 2, :, :],
                            h_shared,
                            o_fragment,
                            transpose_B=True,
                            clear_accum=True,
                        )
                    else:
                        T.gemm(
                            q_shared[i_s % 2, :, :],
                            h_shared,
                            o_fragment,
                            clear_accum=True,
                        )

                    # [STAGE 0] 3
                    # Pg = s * G * P
                    for j_s, j_t in T.Parallel(block_S, block_S):
                        p_fragment[j_s, j_t] *= scale * g_fragment[j_s, j_t]
                    # S1[1] Pg
                    T.copy(p_fragment, p_shared)
                    T.fence_proxy_async()
                    T.barrier_arrive(bar_3)
                    # O = s * g * O
                    for j_s, j_v in T.Parallel(block_S, block_DV):
                        o_fragment[j_s, j_v] *= scale * g_exp_shared[j_s]

                    # [STAGE 0] 4
                    T.barrier_wait(bar_4, i_s % 2)
                    # O += Pg @ Vd
                    T.gemm(p_shared, vd_shared, o_fragment, clear_accum=False)
                    T.barrier_arrive(bar_5)

                    # [STAGE 0] 5
                    T.barrier_wait(bar_5, i_s % 2)
                    # S2[S] O
                    T.copy(o_fragment, o_shared)

                    T.barrier_arrive(data_is_free[i_s % 2])

                T.barrier_arrive(bar_o)

            else:
                T.set_max_nreg(PRODUCER_NREG, 0)

                if tx < 384 + 32:
                    for i_s in T.serial(num_iters):
                        T.barrier_wait(data_is_free[i_s % 2], (i_s // 2 + 1) % 2)
                        left = seq_start_idx + i_s * block_S
                        right = left + block_S

                        # Load Q
                        if right <= seq_end_idx:
                            T.tma_copy(
                                q[batch_idx, left:right, bhg, 0:DK],
                                q_shared[i_s % 2, :, :],
                                barrier=data_is_ready[i_s % 2],
                            )
                        else:
                            for j_s, j_k in T.Parallel(block_S, DK):
                                if left + j_s < seq_end_idx:
                                    q_shared[i_s % 2, j_s, j_k] = q[batch_idx, left + j_s, bhg, j_k]
                                else:
                                    q_shared[i_s % 2, j_s, j_k] = 0
                        # Load K
                        if right <= seq_end_idx:
                            T.tma_copy(
                                k[batch_idx, left:right, bhg, 0:DK],
                                k_shared[i_s % 2, :, :],
                                barrier=data_is_ready[i_s % 2],
                            )
                        else:
                            for j_s, j_k in T.Parallel(block_S, DK):
                                if left + j_s < seq_end_idx:
                                    k_shared[i_s % 2, j_s, j_k] = k[batch_idx, left + j_s, bhg, j_k]
                                else:
                                    k_shared[i_s % 2, j_s, j_k] = 0
                            T.fence_proxy_async()

                        T.barrier_arrive(data_is_ready[i_s % 2])

                elif tx < 384 + 64:
                    for i_s in T.serial(num_iters):
                        T.barrier_wait(data_is_free[i_s % 2], (i_s // 2 + 1) % 2)
                        left = seq_start_idx + i_s * block_S
                        right = left + block_S

                        # Load V
                        if right <= seq_end_idx:
                            T.tma_copy(
                                v[batch_idx, left:right, bh, DV_start:DV_end],
                                v_shared[i_s % 2, :, :],
                                barrier=data_is_ready[i_s % 2],
                            )
                        else:
                            for j_s, j_v in T.Parallel(block_S, block_DV):
                                if left + j_s < seq_end_idx:
                                    v_shared[i_s % 2, j_s, j_v] = v[batch_idx, left + j_s, bh, DV_start + j_v]
                                else:
                                    v_shared[i_s % 2, j_s, j_v] = 0

                        # Load beta
                        if right <= seq_end_idx:
                            for j_s in T.Parallel(block_S):
                                b_shared[i_s % 2, j_s] = b[batch_idx, left + j_s, bh]
                        else:
                            for j_s in T.Parallel(block_S):
                                if left + j_s < seq_end_idx:
                                    b_shared[i_s % 2, j_s] = b[batch_idx, left + j_s, bh]
                                else:
                                    b_shared[i_s % 2, j_s] = 0

                        T.barrier_arrive(data_is_ready[i_s % 2])

                elif tx < 384 + 96:
                    for i_s in T.serial(num_iters):
                        T.barrier_wait(data_is_free[i_s % 2], (i_s // 2 + 1) % 2)
                        left = seq_start_idx + i_s * block_S
                        right = left + block_S

                        # Load A
                        if right <= seq_end_idx:
                            T.tma_copy(
                                a[batch_idx, left:right, bh, 0:block_S],
                                a_shared[i_s % 2, :, :],
                                barrier=data_is_ready[i_s % 2],
                            )
                        else:
                            for j_s, j_t in T.Parallel(block_S, block_S):
                                if left + j_s < seq_end_idx:
                                    a_shared[i_s % 2, j_s, j_t] = a[batch_idx, left + j_s, bh, j_t]
                                else:
                                    a_shared[i_s % 2, j_s, j_t] = 0
                        # Load gamma
                        if right <= seq_end_idx:
                            for j_s in T.Parallel(block_S):
                                g_shared[i_s % 2, j_s] = g[batch_idx, left + j_s, bh]
                        else:
                            for j_s in T.Parallel(block_S):
                                if left + j_s < seq_end_idx:
                                    g_shared[i_s % 2, j_s] = g[batch_idx, left + j_s, bh]
                                else:
                                    g_shared[i_s % 2, j_s] = g[batch_idx, seq_end_idx - 1, bh]

                        T.barrier_arrive(data_is_ready[i_s % 2])

                else:
                    for i_s in T.serial(num_unmasked_iters):
                        right = seq_start_idx + i_s * block_S
                        left = right - block_S

                        T.barrier_arrive(bar_0)

                        T.barrier_wait(bar_0, i_s % 2)
                        # Store O
                        if i_s > 0 and store_o:
                            T.copy(
                                o_shared,
                                o[batch_idx, left:right, bh, DV_start:DV_end],
                            )
                        T.barrier_arrive(bar_5)

                        T.barrier_wait(bar_1, i_s % 2)
                        # Store S
                        if store_h:
                            if state_v_first:
                                T.copy(
                                    h_shared,
                                    h[
                                        batch_idx,
                                        chunk_start_idx + i_s,
                                        bh,
                                        DV_start:DV_end,
                                        0:DK,
                                    ],
                                )
                            else:
                                T.copy(
                                    h_shared,
                                    h[batch_idx, chunk_start_idx + i_s, bh, 0:DK, DV_start:DV_end],
                                )

                    if num_unmasked_iters < num_iters:
                        seq_split_idx = seq_start_idx + num_unmasked_iters * block_S
                        chunk_split_idx = chunk_start_idx + num_unmasked_iters
                        right = seq_split_idx
                        left = right - block_S

                        T.barrier_arrive(bar_0)

                        T.barrier_wait(bar_0, num_unmasked_iters % 2)
                        # Store O
                        if num_unmasked_iters > 0 and store_o:
                            T.copy(
                                o_shared,
                                o[batch_idx, left:right, bh, DV_start:DV_end],
                            )
                        T.barrier_arrive(bar_5)

                        T.barrier_wait(bar_1, num_unmasked_iters % 2)
                        # Store S
                        if store_h:
                            if state_v_first:
                                T.copy(
                                    h_shared,
                                    h[
                                        batch_idx,
                                        chunk_split_idx,
                                        bh,
                                        DV_start:DV_end,
                                        0:DK,
                                    ],
                                )
                            else:
                                T.copy(
                                    h_shared,
                                    h[batch_idx, chunk_split_idx, bh, 0:DK, DV_start:DV_end],
                                )

                    seq_split_idx = seq_start_idx + (num_iters - 1) * block_S

                    # Store O
                    T.barrier_wait(bar_o, 0)
                    if store_o and num_iters > 0:
                        for j_s, j_v in T.Parallel(block_S, block_DV):
                            if seq_split_idx + j_s < seq_end_idx:
                                o[batch_idx, seq_split_idx + j_s, bh, DV_start + j_v] = \
                                    o_shared[j_s, j_v]
                        if bb == batch_size - 1:
                            for j_s, j_v in T.Parallel(block_S, block_DV):
                                if seq_end_idx + j_s < num_tokens:
                                    o[batch_idx, seq_end_idx + j_s, bh, DV_start + j_v] = 0

    return tilelang_fused_chunk_gdr_fwd_kernel


def fused_gdr_fwd(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    a: torch.Tensor,
    g: torch.Tensor,
    b: torch.Tensor,
    scale: float | None = None,
    initial_state: torch.Tensor | None = None,
    output_final_state: bool = True,
    output_h: bool = False,
    output_o: bool = True,
    cu_seqlens: torch.LongTensor | None = None,
    cp_seq_map: torch.LongTensor | None = None,
    raw_cu_seqlens: torch.LongTensor | None = None,
    state_v_first: bool = False,
):
    batch_size, num_tokens, Hg, K = k.shape
    _, _, H, V = v.shape
    chunk_size = a.shape[-1]
    scale = scale or K ** (-0.5)
    assert K == V == 128
    assert chunk_size == 64
    output_final_state = output_final_state or False
    output_h = output_h or False
    output_o = output_o if output_o is not None else True

    if cu_seqlens is None:
        real_batch_size = batch_size
        num_chunks = tilelang.cdiv(num_tokens, chunk_size) if output_h else 0
        cu_seqlens = torch.empty((batch_size + 1), dtype=torch.int32, device=k.device)
        chunk_offsets = torch.empty(
            (batch_size + 1), dtype=torch.int32, device=k.device
        )
        seqlen_dtype = torch.int32
        is_varlen = False
    else:
        real_batch_size = len(cu_seqlens) - 1
        chunk_offsets, num_chunks = prepare_chunk_offsets(cu_seqlens, chunk_size)
        chunk_offsets = chunk_offsets.to(cu_seqlens.dtype)
        num_chunks = num_chunks if output_h else 0
        seqlen_dtype = cu_seqlens.dtype
        is_varlen = True

    if cp_seq_map is None:
        cp_seq_map = torch.empty(
            (real_batch_size,), dtype=seqlen_dtype, device=k.device
        )
        is_cp = False
    else:
        is_cp = True

    use_initial_state = initial_state is not None
    if initial_state is None:
        initial_state = torch.empty(
            (real_batch_size, H, V, K)
            if state_v_first
            else (real_batch_size, H, K, V),
            dtype=torch.float32,
            device=k.device,
        )
    h = torch.empty(
        (batch_size, num_chunks, H, V, K)
        if state_v_first
        else (batch_size, num_chunks, H, K, V),
        dtype=k.dtype,
        device=k.device,
    )
    if raw_cu_seqlens is None:
        raw_cu_seqlens = torch.empty(
            (real_batch_size + 1,), dtype=seqlen_dtype, device=k.device
        )
        final_state = torch.empty(
            (real_batch_size, H, V, K)
            if state_v_first
            else (real_batch_size, H, K, V),
            dtype=torch.float32,
            device=k.device,
        )
    else:
        final_state = torch.empty(
            (raw_cu_seqlens.shape[0] - 1, H, V, K)
            if state_v_first
            else (raw_cu_seqlens.shape[0] - 1, H, K, V),
            dtype=torch.float32,
            device=k.device,
        )
    o = torch.empty_like(v)

    grid_size = real_batch_size * H
    if grid_size >= TARGET_NUM_CTAS:
        block_DV = 128
    elif grid_size * 2 >= TARGET_NUM_CTAS:
        block_DV = 64
    else:
        block_DV = 32

    tilelang_fused_chunk_gdr_fwd_kernel = tilelang_fused_chunk_gdr_fwd(
        H,
        Hg,
        K,
        V,
        chunk_size,
        scale,
        qkva_dtype=q.dtype,
        g_dtype=g.dtype,
        b_dtype=b.dtype,
        h0_dtype=initial_state.dtype,
        ht_dtype=final_state.dtype,
        h_dtype=h.dtype,
        o_dtype=o.dtype,
        seqlen_dtype=seqlen_dtype,
        accum_dtype="float32",
        use_initial_state=use_initial_state,
        store_final_state=output_final_state,
        store_h=output_h,
        store_o=output_o,
        is_varlen=is_varlen,
        is_cp=is_cp,
        state_v_first=state_v_first,
        block_DV=block_DV,
    )
    tilelang_fused_chunk_gdr_fwd_kernel(
        q,
        k,
        v,
        a,
        g,
        b,
        initial_state,
        cu_seqlens,
        chunk_offsets,
        cp_seq_map,
        raw_cu_seqlens,
        o,
        h,
        final_state,
    )

    if not output_final_state:
        final_state = None
    if not output_h:
        h = None
    if not output_o:
        o = None

    return o, h, final_state
'''},
    {"op": "create", "file": "fla-prefill/prefill_kernels/flashqla/ops/gated_delta_rule/qla_chunk/hopper/kkt_solve.py", "content": r'''# Ported from flash_qla/ops/gated_delta_rule/chunk/hopper/kkt_solve.py
#
# Verbatim except for package-relative import paths.
# Copyright (c) 2026 The Qwen team, Alibaba Group.
# Licensed under The MIT License [see LICENSE for details]

from typing import Optional

import torch
import tilelang
import tilelang.language as T

from prefill_kernels.flashqla.utils import prepare_chunk_indices


@tilelang.jit(
    # out_idx=[-1],
    pass_configs={
        tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: True,
    },
)
def tilelang_kkt_solve(
    H,
    Hg,
    DK,
    chunk_size,
    accum_dtype,
    qkva_dtype,
    b_dtype,
    seqlen_dtype,
    is_varlen,
):
    data_batch_size = T.dynamic("data_batch_size")
    real_batch_size = T.dynamic("real_batch_size")
    num_tokens = T.dynamic("num_tokens")
    num_chunks = T.dynamic("num_chunks")
    block_S = chunk_size

    k_shape = (data_batch_size, num_tokens, Hg, DK)
    a_shape = (data_batch_size, num_tokens, H, chunk_size)
    b_shape = (data_batch_size, num_tokens, H)

    @T.macro
    def kernel_body(
        bb,
        bc,
        bh,
        bhg,
        batch_idx,
        chunk_idx,
        seq_start_idx,
        seq_end_idx,
        k,
        b,
        a,
    ):
        left = seq_start_idx + chunk_idx * block_S
        right = left + block_S

        k_shared = T.alloc_shared((block_S, DK), dtype=qkva_dtype)
        b_shared = T.alloc_shared((block_S), dtype=accum_dtype, scope="shared")
        a64_fragment = T.alloc_fragment((block_S, block_S), dtype=accum_dtype)

        a16i_row = T.alloc_fragment((4, 16), dtype=accum_dtype)
        a16i_sum = T.alloc_fragment((4, 16), dtype=accum_dtype)

        a16i_shared = T.alloc_shared((4, 17, 16), dtype=accum_dtype)
        a16o_shared = T.alloc_shared((2, 17, 16), dtype=accum_dtype)
        a16o_fragment = T.alloc_fragment((2, 16, 16), dtype=accum_dtype)

        a32i_fragment = T.alloc_fragment((2, 32, 32), dtype=accum_dtype)
        a32i0_shared = T.alloc_shared((32, 32), dtype=accum_dtype)
        a32i1_shared = T.alloc_shared((32, 32), dtype=accum_dtype)
        a32o_shared = T.alloc_shared((32, 32), dtype=accum_dtype)
        a32o_fragment = T.alloc_fragment((32, 32), dtype=accum_dtype)

        a64_shared = T.alloc_shared((block_S, block_S), dtype=qkva_dtype)

        T.annotate_layout(
            {
                a16i_shared: tilelang.layout.make_linear_layout(a16i_shared),
                a16o_shared: tilelang.layout.make_linear_layout(a16o_shared),
            }
        )

        # Load K
        if right <= seq_end_idx:
            T.async_copy(k[bb, left:right, bhg, 0:DK], k_shared)  #
        else:
            for j_s, j_k in T.Parallel(block_S, DK):
                if left + j_s < seq_end_idx:
                    k_shared[j_s, j_k] = k[bb, left + j_s, bhg, j_k]
                else:
                    k_shared[j_s, j_k] = 0
            T.fence_proxy_async()

        # Load b
        if right <= seq_end_idx:
            for j_s in T.Parallel(block_S):
                b_shared[j_s] = b[bb, left + j_s, bh]
        else:
            for j_s in T.Parallel(block_S):
                if left + j_s < seq_end_idx:
                    b_shared[j_s] = b[bb, left + j_s, bh]
                else:
                    b_shared[j_s] = 0

        # A = K @ K^T
        if right <= seq_end_idx:
            T.ptx_wait_group(0)
        T.gemm(
            k_shared, k_shared, a64_fragment, transpose_B=True, clear_accum=True
        )

        # A = b * A
        for j_s, j_t in T.Parallel(block_S, block_S):
            a64_fragment[j_s, j_t] *= b_shared[j_s]

        # A = I + StrictLower(A)
        for j_s, j_t in T.Parallel(block_S, block_S):
            if j_s < j_t:
                a64_fragment[j_s, j_t] = 0
            elif j_s == j_t:
                a64_fragment[j_s, j_t] = 1

        # Prepare inversion input
        for j_s, j_t in T.Parallel(block_S, block_S):
            if j_s >= 32 and j_t < 32:
                a32o_shared[j_s - 32, j_t] = -a64_fragment[j_s, j_t]
            elif (j_s // 16) == (j_t // 16) + 1:
                a16o_shared[j_s // 32, j_s % 16, j_t % 16] = -a64_fragment[j_s, j_t]
            elif (j_s // 16) == (j_t // 16):
                a16i_shared[j_s // 16, j_s % 16, j_t % 16] = a64_fragment[j_s, j_t]

        # Diagonal 4x16x16
        T.clear(a16i_row)
        for k_s in T.unroll(1, 16):
            for j_s, k_t in T.Parallel(4, 16):
                if k_t < k_s:
                    a16i_row[j_s, k_t] = a16i_shared[j_s, k_s, k_t]
            T.clear(a16i_sum)
            for k_r in T.unroll(k_s):
                for j_s, k_t in T.Parallel(4, 16):
                    a16i_sum[j_s, k_t] -= (
                        a16i_shared[j_s, k_r, k_t] * a16i_row[j_s, k_r]
                    )
            for j_s, k_t in T.Parallel(4, 16):
                if k_t < k_s:
                    a16i_shared[j_s, k_s, k_t] = a16i_sum[j_s, k_t]

        # First level 2x16x16
        T.clear(a16o_fragment)
        for k_r in T.unroll(16):
            for j_s, k_s, k_t in T.Parallel(2, 16, 16):
                a16o_fragment[j_s, k_s, k_t] += (
                    a16i_shared[j_s * 2 + 1, k_s, k_r] * a16o_shared[j_s, k_r, k_t]
                )
        for j_s, k_s, k_t in T.Parallel(2, 16, 16):
            a16o_shared[j_s, k_t, k_s] = a16o_fragment[j_s, k_s, k_t]
        T.clear(a16o_fragment)
        for k_r in T.unroll(16):
            for j_s, k_s, k_t in T.Parallel(2, 16, 16):
                a16o_fragment[j_s, k_s, k_t] += (
                    a16o_shared[j_s, k_r, k_s] * a16i_shared[j_s * 2, k_r, k_t]
                )
        T.copy(a16o_fragment, a16o_shared[:, 0:16, 0:16])

        # Second level 1x32x32
        for j_s, k_s, k_t in T.Parallel(2, 32, 32):
            if k_s < 16 and k_t >= 16:
                a32i_fragment[j_s, k_s, k_t] = 0
        for j_s, k_s, k_t in T.Parallel(2, 32, 32):
            if k_s >= 16 and k_t < 16:
                a32i_fragment[j_s, k_s, k_t] = a16o_shared[j_s, k_s - 16, k_t]
        for j_s, k_s, k_t in T.Parallel(2, 32, 32):
            if k_s // 16 == k_t // 16:
                a32i_fragment[j_s, k_s, k_t] = a16i_shared[
                    j_s * 2 + k_s // 16, k_s % 16, k_t % 16
                ]
        for j_s, k_s, k_t in T.Parallel(2, 32, 32):
            if j_s == 0:
                a32i0_shared[k_s, k_t] = a32i_fragment[j_s, k_s, k_t]
            else:
                a32i1_shared[k_s, k_t] = a32i_fragment[j_s, k_s, k_t]
        T.gemm(a32i1_shared, a32o_shared, a32o_fragment, clear_accum=True)
        T.copy(a32o_fragment, a32o_shared)
        T.gemm(a32o_shared, a32i0_shared, a32o_fragment, clear_accum=True)

        # Combine inversion output
        for j_s, k_s, k_t in T.Parallel(2, 32, 32):
            a64_shared[j_s * 32 + k_s, j_s * 32 + k_t] = a32i_fragment[
                j_s, k_s, k_t
            ]
        for k_s, k_t in T.Parallel(32, 32):
            a64_shared[32 + k_s, k_t] = a32o_fragment[k_s, k_t]
        for k_s, k_t in T.Parallel(32, 32):
            a64_shared[k_s, 32 + k_t] = 0

        # Save A (unmasked)
        if right <= seq_end_idx:
            T.copy(a64_shared, a[bb, left:right, bh, 0:block_S])
        else:
            for j_s, j_t in T.Parallel(block_S, block_S):
                if left + j_s < seq_end_idx:
                    a[bb, left + j_s, bh, j_t] = a64_shared[j_s, j_t]

    if is_varlen:

        @T.prim_func
        def tilelang_kkt_solve_kernel(
            k: T.Tensor(k_shape, dtype=qkva_dtype),
            b: T.Tensor(b_shape, dtype=b_dtype),
            cu_seqlens: T.Tensor([real_batch_size + 1], dtype=seqlen_dtype),
            chunk_indices: T.Tensor([num_chunks, 2], dtype=seqlen_dtype),
            a: T.Tensor(a_shape, dtype=qkva_dtype),
        ):
            with T.Kernel(num_chunks * H, threads=128) as (bch,):
                bc, bh = bch // H, bch % H
                bhg = bh // (H // Hg)

                batch_idx = T.alloc_var("int32")
                chunk_idx = T.alloc_var("int32")
                seq_start_idx = T.alloc_var("int32")
                seq_end_idx = T.alloc_var("int32")

                bb = 0
                batch_idx = chunk_indices[bc, 0]
                chunk_idx = chunk_indices[bc, 1]
                seq_start_idx = cu_seqlens[batch_idx]
                seq_end_idx = cu_seqlens[batch_idx + 1]

                kernel_body(
                    bb,
                    bc,
                    bh,
                    bhg,
                    batch_idx,
                    chunk_idx,
                    seq_start_idx,
                    seq_end_idx,
                    k,
                    b,
                    a,
                )

    else:

        @T.prim_func
        def tilelang_kkt_solve_kernel(
            k: T.Tensor(k_shape, dtype=qkva_dtype),
            b: T.Tensor(b_shape, dtype=b_dtype),
            a: T.Tensor(a_shape, dtype=qkva_dtype),
            num_chunks: T.int32,
        ):
            with T.Kernel(num_chunks * H, threads=128) as (bch,):
                bc, bh = bch // H, bch % H
                bhg = bh // (H // Hg)

                batch_idx = T.alloc_var("int32")
                chunk_idx = T.alloc_var("int32")
                seq_start_idx = T.alloc_var("int32")
                seq_end_idx = T.alloc_var("int32")

                bb = bc % data_batch_size
                batch_idx = bb
                chunk_idx = bc // data_batch_size
                seq_start_idx = 0
                seq_end_idx = num_tokens

                kernel_body(
                    bb,
                    bc,
                    bh,
                    bhg,
                    batch_idx,
                    chunk_idx,
                    seq_start_idx,
                    seq_end_idx,
                    k,
                    b,
                    a,
                )

    return tilelang_kkt_solve_kernel


def kkt_solve(
    k: torch.Tensor,
    b: torch.Tensor,
    chunk_size: int = 64,
    cu_seqlens: Optional[torch.LongTensor] = None,
):
    batch_size, num_tokens, Hg, K = k.shape
    _, _, H = b.shape
    assert K == 128
    assert chunk_size == 64

    if cu_seqlens is None:
        num_chunks = batch_size * tilelang.cdiv(num_tokens, chunk_size)
        seqlen_dtype = "int32"
        is_varlen = False
    else:
        chunk_indices = prepare_chunk_indices(cu_seqlens, chunk_size)
        seqlen_dtype = cu_seqlens.dtype
        is_varlen = True

    a = torch.empty(
        (batch_size, num_tokens, H, chunk_size), dtype=k.dtype, device=k.device
    )

    tilelang_kkt_solve_kernel = tilelang_kkt_solve(
        H,
        Hg,
        K,
        chunk_size,
        qkva_dtype=k.dtype,
        b_dtype=b.dtype,
        seqlen_dtype=seqlen_dtype,
        accum_dtype="float32",
        is_varlen=is_varlen,
    )
    if is_varlen:
        tilelang_kkt_solve_kernel(k, b, cu_seqlens, chunk_indices, a)
    else:
        tilelang_kkt_solve_kernel(k, b, a, num_chunks)

    return a
'''},
    {"op": "create", "file": "fla-prefill/prefill_kernels/flashqla/ops/gated_delta_rule/qla_chunk/hopper/prepare_h.py", "content": r'''# Ported from flash_qla/ops/gated_delta_rule/chunk/hopper/prepare_h.py
#
# Verbatim except for package-relative import paths.
# Copyright (c) 2026 The Qwen team, Alibaba Group.
# Licensed under The MIT License [see LICENSE for details]

import torch
import tilelang
import tilelang.language as T

from prefill_kernels.flashqla.utils import prepare_chunk_offsets


@tilelang.jit(
    pass_configs={
        tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: True,
    },
)
def tilelang_prepare_h(
    H,
    Hg,
    DK,
    DV,
    chunk_size,
    accum_dtype,
    qkva_dtype,
    g_dtype,
    b_dtype,
    h0_dtype,
    ht_dtype,
    h_dtype,
    seqlen_dtype,
    use_initial_state,
    store_final_state,
    store_h,
    is_varlen,
    is_cp,
    state_v_first,
    num_stages=2,
):
    batch_size = T.dynamic("batch_size")
    num_tokens = T.dynamic("num_tokens")
    num_chunks = T.dynamic("num_chunks")
    block_S = chunk_size

    if is_varlen:
        k_shape = (1, num_tokens, Hg, DK)
        v_shape = (1, num_tokens, H, DV)
        a_shape = (1, num_tokens, H, chunk_size)
        g_shape = (1, num_tokens, H)
        b_shape = (1, num_tokens, H)
        h_shape = (
            (1, num_chunks, H, DV, DK)
            if state_v_first
            else (1, num_chunks, H, DK, DV)
        )
    else:
        k_shape = (batch_size, num_tokens, Hg, DK)
        v_shape = (batch_size, num_tokens, H, DV)
        a_shape = (batch_size, num_tokens, H, chunk_size)
        g_shape = (batch_size, num_tokens, H)
        b_shape = (batch_size, num_tokens, H)
        h_shape = (
            (batch_size, num_chunks, H, DV, DK)
            if state_v_first
            else (batch_size, num_chunks, H, DK, DV)
        )
    h0_shape = (
        (batch_size, H, DV, DK)
        if state_v_first
        else (batch_size, H, DK, DV)
    )
    ht_shape = (
        (batch_size, H, DV, DK)
        if state_v_first
        else (batch_size, H, DK, DV)
    )
    m_shape = (batch_size, H, DK, DK)

    @T.prim_func
    def tilelang_prepare_h_kernel(
        k: T.Tensor(k_shape, dtype=qkva_dtype),
        v: T.Tensor(v_shape, dtype=qkva_dtype),
        a: T.Tensor(a_shape, dtype=qkva_dtype),
        g: T.Tensor(g_shape, dtype=g_dtype),
        b: T.Tensor(b_shape, dtype=b_dtype),
        h0: T.Tensor(h0_shape, dtype=h0_dtype),
        cu_seqlens: T.Tensor([batch_size + 1], dtype=seqlen_dtype),
        chunk_offsets: T.Tensor([batch_size + 1], dtype=seqlen_dtype),
        num_warmup_chunks: T.Tensor([batch_size, H], dtype=seqlen_dtype),
        h: T.Tensor(h_shape, dtype=h_dtype),
        ht: T.Tensor(ht_shape, dtype=ht_dtype),
        mt: T.Tensor(m_shape, dtype=ht_dtype),
    ):
        with T.Kernel(batch_size * H, threads=512) as (bbh,):
            bb, bh = bbh // H, bbh % H
            bhg = bh // (H // Hg)

            batch_idx = T.alloc_var("int32")
            seq_start_idx = T.alloc_var("int32")
            seq_end_idx = T.alloc_var("int32")
            _seq_split_idx = T.alloc_var("int32")
            chunk_start_idx = T.alloc_var("int32")
            _chunk_split_idx = T.alloc_var("int32")

            batch_idx = 0 if is_varlen else bb
            seq_start_idx = cu_seqlens[bb] if is_varlen else 0
            seq_end_idx = cu_seqlens[bb + 1] if is_varlen else num_tokens
            chunk_start_idx = chunk_offsets[bb] if is_varlen else 0

            num_iters = T.alloc_var("int32")
            num_iters = (
                num_warmup_chunks[bb, bh]
                if is_cp
                else T.ceildiv(seq_end_idx - seq_start_idx, block_S)
            )

            calc_mt = T.alloc_var("bool")
            calc_mt = is_cp and num_iters >= T.ceildiv(
                seq_end_idx - seq_start_idx, block_S
            )
            if is_cp:
                if seq_end_idx - num_iters * block_S > seq_start_idx:
                    seq_start_idx = seq_end_idx - num_iters * block_S

            k_shared = T.alloc_shared((num_stages, block_S, DK), dtype=qkva_dtype)
            v_shared = T.alloc_shared((num_stages, block_S, DV), dtype=qkva_dtype)
            a_shared = T.alloc_shared((num_stages, block_S, block_S), dtype=qkva_dtype)
            g_shared = T.alloc_shared(
                (num_stages, block_S), dtype=accum_dtype, scope="shared"
            )
            b_shared = T.alloc_shared(
                (num_stages, block_S), dtype=accum_dtype, scope="shared"
            )
            h_shared = T.alloc_shared(
                (DV, DK) if state_v_first else (DK, DV),
                dtype=qkva_dtype,
            )
            x_shared = T.alloc_shared((block_S, DK), dtype=qkva_dtype)
            y_shared = T.alloc_shared((block_S, DV), dtype=qkva_dtype)
            m_shared_L = T.alloc_shared((DK, DK // 2), dtype=qkva_dtype)
            m_shared_R = T.alloc_shared((DK, DK // 2), dtype=qkva_dtype)
            z_shared_L = T.alloc_shared((block_S, DK // 2), dtype=qkva_dtype)
            z_shared_R = T.alloc_shared((block_S, DK // 2), dtype=qkva_dtype)
            g_rev_exp_shared = T.alloc_shared(
                (block_S), dtype=accum_dtype, scope="shared"
            )

            h_fragment = T.alloc_fragment(
                (DV, DK) if state_v_first else (DK, DV),
                dtype=accum_dtype,
            )
            x_fragment = T.alloc_fragment((block_S, DK), dtype=accum_dtype)
            y_fragment = T.alloc_fragment((block_S, DV), dtype=accum_dtype)
            m_fragment_L = T.alloc_fragment((DK, DK // 2), dtype=accum_dtype)
            m_fragment_R = T.alloc_fragment((DK, DK // 2), dtype=accum_dtype)
            z_fragment_L = T.alloc_fragment((block_S, DK // 2), dtype=accum_dtype)
            z_fragment_R = T.alloc_fragment((block_S, DK // 2), dtype=accum_dtype)
            g_last_local_S = T.alloc_local((1), dtype=accum_dtype)
            g_last_local_X = T.alloc_local((1), dtype=accum_dtype)
            g_last_local_Y = T.alloc_local((1), dtype=accum_dtype)
            g_prod_X = T.alloc_fragment((1), dtype=accum_dtype)
            g_prod_Y = T.alloc_fragment((1), dtype=accum_dtype)

            data_is_ready = T.alloc_barrier(arrive_count=[96] * num_stages)
            data_is_free = T.alloc_barrier(arrive_count=[384] * num_stages)

            bar_0 = T.alloc_barrier(arrive_count=416)
            bar_1 = T.alloc_barrier(arrive_count=256)
            bar_2 = T.alloc_barrier(arrive_count=384)
            bar_3 = T.alloc_barrier(arrive_count=128)

            T.use_swizzle(10)

            tx = T.get_thread_binding()

            PRODUCER_NREG = 24
            CONSUMER_S_NREG = 168
            CONSUMER_X_NREG = 160
            CONSUMER_Y_NREG = 160

            if tx < 128:
                T.set_max_nreg(CONSUMER_S_NREG, 1)

                # Initialize S
                if use_initial_state:
                    if state_v_first:
                        T.copy(h0[bb, bh, 0:DV, 0:DK], h_fragment)
                    else:
                        T.copy(h0[bb, bh, 0:DK, 0:DV], h_fragment)
                else:
                    T.clear(h_fragment)

                # Main Loop
                for i_s in T.serial(num_iters):
                    # [STAGE = i_s % num_stages]
                    T.barrier_wait(
                        data_is_ready[i_s % num_stages], (i_s // num_stages + 0) % 2
                    )
                    T.barrier_arrive(bar_0)

                    # [STAGE = i_s % num_stages] 0
                    T.barrier_wait(bar_0, i_s % 2)
                    # S4[1] S
                    T.copy(h_fragment, h_shared)
                    T.fence_proxy_async()
                    T.barrier_arrive(bar_1)

                    # [STAGE = i_s % num_stages] 1
                    T.barrier_wait(bar_1, i_s % 2)
                    # S = g_last * S
                    g_last_local_S[0] = T.exp2(
                        g_shared[i_s % num_stages, block_S - 1] * 1.442695
                    )
                    if state_v_first:
                        for j_v, j_k in T.Parallel(DV, DK):
                            h_fragment[j_v, j_k] *= g_last_local_S[0]
                    else:
                        for j_k, j_v in T.Parallel(DK, DV):
                            h_fragment[j_k, j_v] *= g_last_local_S[0]
                    T.barrier_arrive(bar_2)

                    # [STAGE = i_s % num_stages] 2
                    T.barrier_wait(bar_2, i_s % 2)
                    # S += X^T @ Y
                    if state_v_first:
                        T.gemm(
                            y_shared,
                            x_shared,
                            h_fragment,
                            transpose_A=True,
                            clear_accum=False,
                        )
                    else:
                        T.gemm(
                            x_shared,
                            y_shared,
                            h_fragment,
                            transpose_A=True,
                            clear_accum=False,
                        )
                    T.barrier_arrive(bar_3)

                    T.barrier_arrive(data_is_free[i_s % num_stages])

                # Store final S
                if store_final_state:
                    if state_v_first:
                        T.copy(h_fragment, ht[bb, bh, 0:DV, 0:DK])
                    else:
                        T.copy(h_fragment, ht[bb, bh, 0:DK, 0:DV])

            elif tx < 256:
                T.set_max_nreg(CONSUMER_X_NREG, 1)

                if calc_mt:
                    for j_k, j_v in T.Parallel(DK, DK // 2):
                        if j_k == j_v + DK // 2:
                            m_fragment_R[j_k, j_v] = 1
                        else:
                            m_fragment_R[j_k, j_v] = 0
                    g_prod_X[0] = 0

                # Main Loop
                for i_s in T.serial(num_iters):
                    # [STAGE = i_s % num_stages]
                    T.barrier_wait(
                        data_is_ready[i_s % num_stages], (i_s // num_stages + 0) % 2
                    )
                    T.barrier_arrive(bar_0)

                    # [STAGE = i_s % num_stages] 0
                    T.barrier_wait(bar_0, i_s % 2)
                    # X = A^T @ K
                    T.gemm(
                        a_shared[i_s % num_stages, :, :],
                        k_shared[i_s % num_stages, :, :],
                        x_fragment,
                        transpose_A=True,
                        clear_accum=True,
                    )

                    # [STAGE = i_s % num_stages] 1
                    # X = - b * X
                    for j_s, j_k in T.Parallel(block_S, DK):
                        x_fragment[j_s, j_k] *= -b_shared[i_s % num_stages, j_s]
                    # S2[1] X
                    T.copy(x_fragment, x_shared)
                    T.fence_proxy_async()
                    T.barrier_arrive(bar_2)

                    if calc_mt:
                        # [STAGE = i_s % num_stages] 2
                        g_prod_X[0] += g_shared[i_s % num_stages, block_S - 1]
                        # S4[2] M
                        T.copy(m_fragment_R, m_shared_R)
                        T.fence_proxy_async()

                        # [STAGE = i_s % num_stages] 3
                        T.barrier_wait(bar_3, i_s % 2)
                        # Z = K @ M
                        T.gemm(
                            k_shared[i_s % num_stages, :, :],
                            m_shared_R,
                            z_fragment_R,
                            clear_accum=True,
                        )
                        # S4[2] Z
                        T.copy(z_fragment_R, z_shared_R)
                        T.fence_proxy_async()
                        # M += X^T @ Z
                        T.gemm(
                            x_shared,
                            z_shared_R,
                            m_fragment_R,
                            transpose_A=True,
                            clear_accum=False,
                        )

                    T.barrier_arrive(data_is_free[i_s % num_stages])

                if calc_mt:
                    g_last_local_X[0] = T.exp2(g_prod_X[0] * 1.442695)
                    for j_k, j_v in T.Parallel(DK, DK // 2):
                        m_fragment_R[j_k, j_v] *= g_last_local_X[0]
                    T.copy(m_fragment_R, mt[bb, bh, 0:DK, DK // 2 :])
                else:
                    T.clear(m_fragment_R)
                    T.copy(m_fragment_R, mt[bb, bh, 0:DK, DK // 2 :])

            elif tx < 384:
                T.set_max_nreg(CONSUMER_Y_NREG, 1)

                if calc_mt:
                    for j_k, j_v in T.Parallel(DK, DK // 2):
                        if j_k == j_v:
                            m_fragment_L[j_k, j_v] = 1
                        else:
                            m_fragment_L[j_k, j_v] = 0
                    g_prod_Y[0] = 0

                # Main Loop
                for i_s in T.serial(num_iters):
                    # [STAGE = i_s % num_stages]
                    T.barrier_wait(
                        data_is_ready[i_s % num_stages], (i_s // num_stages + 0) % 2
                    )
                    T.barrier_arrive(bar_0)

                    # [STAGE = i_s % num_stages] 0
                    T.barrier_wait(bar_0, i_s % 2)
                    # Precompute g_last/g
                    g_last_local_Y[0] = g_shared[i_s % num_stages, block_S - 1]
                    for j_s in T.Parallel(block_S):
                        g_rev_exp_shared[j_s] = T.exp2(
                            (g_last_local_Y[0] - g_shared[i_s % num_stages, j_s])
                            * 1.442695
                        )
                    g_last_local_Y[0] = T.exp2(g_last_local_Y[0] * 1.442695)
                    T.barrier_arrive(bar_1)

                    # [STAGE = i_s % num_stages] 1
                    T.barrier_wait(bar_1, i_s % 2)
                    # U = K @ S
                    if state_v_first:
                        T.gemm(
                            k_shared[i_s % num_stages, :, :],
                            h_shared,
                            y_fragment,
                            transpose_B=True,
                            clear_accum=True,
                        )
                    else:
                        T.gemm(
                            k_shared[i_s % num_stages, :, :],
                            h_shared,
                            y_fragment,
                            clear_accum=True,
                        )
                    # Y = g_last * U - g_last/g * V
                    for j_s, j_v in T.Parallel(block_S, DV):
                        y_fragment[j_s, j_v] *= g_last_local_Y[0]
                    for j_s, j_v in T.Parallel(block_S, DV):
                        y_fragment[j_s, j_v] -= (
                            v_shared[i_s % num_stages, j_s, j_v] * g_rev_exp_shared[j_s]
                        )
                    # S2[2] Y
                    T.copy(y_fragment, y_shared)
                    T.fence_proxy_async()
                    T.barrier_arrive(bar_2)

                    if calc_mt:
                        # [STAGE = i_s % num_stages] 2
                        g_prod_Y[0] += g_shared[i_s % num_stages, block_S - 1]
                        # S4[2] M
                        T.copy(m_fragment_L, m_shared_L)
                        T.fence_proxy_async()

                        # [STAGE = i_s % num_stages] 3
                        T.barrier_wait(bar_3, i_s % 2)
                        # Z = K @ M
                        T.gemm(
                            k_shared[i_s % num_stages, :, :],
                            m_shared_L,
                            z_fragment_L,
                            clear_accum=True,
                        )
                        # S4[2] Z
                        T.copy(z_fragment_L, z_shared_L)
                        T.fence_proxy_async()
                        # M += X^T @ Z
                        T.gemm(
                            x_shared,
                            z_shared_L,
                            m_fragment_L,
                            transpose_A=True,
                            clear_accum=False,
                        )

                    T.barrier_arrive(data_is_free[i_s % num_stages])

                if calc_mt:
                    g_last_local_Y[0] = T.exp2(g_prod_Y[0] * 1.442695)
                    for j_k, j_v in T.Parallel(DK, DK // 2):
                        m_fragment_L[j_k, j_v] *= g_last_local_Y[0]
                    T.copy(m_fragment_L, mt[bb, bh, 0:DK, : DK // 2])
                else:
                    T.clear(m_fragment_L)
                    T.copy(m_fragment_L, mt[bb, bh, 0:DK, : DK // 2])

            else:
                T.set_max_nreg(PRODUCER_NREG, 0)

                if tx < 384 + 32:
                    for i_s in T.serial(num_iters):
                        T.barrier_wait(
                            data_is_free[i_s % num_stages], (i_s // num_stages + 1) % 2
                        )
                        left = seq_start_idx + i_s * block_S
                        right = left + block_S

                        # Load K
                        if right <= seq_end_idx:
                            T.tma_copy(
                                k[batch_idx, left:right, bhg, 0:DK],
                                k_shared[i_s % num_stages, :, :],
                                barrier=data_is_ready[i_s % num_stages],
                            )
                        else:
                            for j_s, j_k in T.Parallel(block_S, DK):
                                if left + j_s < seq_end_idx:
                                    k_shared[i_s % num_stages, j_s, j_k] = k[batch_idx, left + j_s, bhg, j_k]
                                else:
                                    k_shared[i_s % num_stages, j_s, j_k] = 0
                            T.fence_proxy_async()

                        T.barrier_arrive(data_is_ready[i_s % num_stages])

                elif tx < 384 + 64:
                    for i_s in T.serial(num_iters):
                        T.barrier_wait(
                            data_is_free[i_s % num_stages], (i_s // num_stages + 1) % 2
                        )
                        left = seq_start_idx + i_s * block_S
                        right = left + block_S

                        # Load V
                        if right <= seq_end_idx:
                            T.tma_copy(
                                v[batch_idx, left:right, bh, 0:DV],
                                v_shared[i_s % num_stages, :, :],
                                barrier=data_is_ready[i_s % num_stages],
                            )
                        else:
                            for j_s, j_v in T.Parallel(block_S, DV):
                                if left + j_s < seq_end_idx:
                                    v_shared[i_s % num_stages, j_s, j_v] = v[batch_idx, left + j_s, bh, j_v]
                                else:
                                    v_shared[i_s % num_stages, j_s, j_v] = 0
                        # Load A
                        if right <= seq_end_idx:
                            T.tma_copy(
                                a[batch_idx, left:right, bh, 0:block_S],
                                a_shared[i_s % num_stages, :, :],
                                barrier=data_is_ready[i_s % num_stages],
                            )
                        else:
                            for j_s, j_t in T.Parallel(block_S, block_S):
                                if left + j_s < seq_end_idx:
                                    a_shared[i_s % num_stages, j_s, j_t] = a[batch_idx, left + j_s, bh, j_t]
                                else:
                                    a_shared[i_s % num_stages, j_s, j_t] = 0
                            T.fence_proxy_async()

                        T.barrier_arrive(data_is_ready[i_s % num_stages])

                elif tx < 384 + 96:
                    for i_s in T.serial(num_iters):
                        T.barrier_wait(
                            data_is_free[i_s % num_stages], (i_s // num_stages + 1) % 2
                        )
                        left = seq_start_idx + i_s * block_S
                        right = left + block_S

                        # Load gamma
                        if right <= seq_end_idx:
                            for j_s in T.Parallel(block_S):
                                g_shared[i_s % num_stages, j_s] = g[
                                    batch_idx, left + j_s, bh
                                ]
                        else:
                            for j_s in T.Parallel(block_S):
                                if left + j_s < seq_end_idx:
                                    g_shared[i_s % num_stages, j_s] = g[
                                        batch_idx, left + j_s, bh
                                    ]
                                else:
                                    g_shared[i_s % num_stages, j_s] = g[
                                        batch_idx, seq_end_idx - 1, bh
                                    ]
                        # Load beta
                        if right <= seq_end_idx:
                            for j_s in T.Parallel(block_S):
                                b_shared[i_s % num_stages, j_s] = b[
                                    batch_idx, left + j_s, bh
                                ]
                        else:
                            for j_s in T.Parallel(block_S):
                                if left + j_s < seq_end_idx:
                                    b_shared[i_s % num_stages, j_s] = b[
                                        batch_idx, left + j_s, bh
                                    ]
                                else:
                                    b_shared[i_s % num_stages, j_s] = 0

                        T.barrier_arrive(data_is_ready[i_s % num_stages])

                else:
                    for i_s in T.serial(num_iters):
                        T.barrier_arrive(bar_0)

                        T.barrier_wait(bar_0, i_s % 2)
                        T.barrier_wait(bar_1, i_s % 2)
                        # Store S
                        if store_h:
                            if state_v_first:
                                T.copy(
                                    h_shared,
                                    h[
                                        batch_idx,
                                        chunk_start_idx + i_s,
                                        bh,
                                        0:DV,
                                        0:DK,
                                    ],
                                )
                            else:
                                T.copy(
                                    h_shared,
                                    h[
                                        batch_idx,
                                        chunk_start_idx + i_s,
                                        bh,
                                        0:DK,
                                        0:DV,
                                    ],
                                )

    return tilelang_prepare_h_kernel


def fused_gdr_h(
    k: torch.Tensor,
    v: torch.Tensor,
    a: torch.Tensor,
    g: torch.Tensor,
    b: torch.Tensor,
    initial_state: torch.Tensor | None = None,
    output_final_state: bool = True,
    output_h: bool = True,
    cu_seqlens: torch.LongTensor | None = None,
    num_warmup_chunks: torch.LongTensor | None = None,
    state_v_first: bool = False,
):
    batch_size, num_tokens, Hg, K = k.shape
    _, _, H, V = v.shape
    chunk_size = a.shape[-1]
    assert K == V == 128
    assert chunk_size == 64
    output_final_state = output_final_state or False
    output_h = output_h or False

    if cu_seqlens is None:
        assert num_warmup_chunks is None
        real_batch_size = batch_size
        num_chunks = tilelang.cdiv(num_tokens, chunk_size) if output_h else 0
        cu_seqlens = torch.empty((batch_size + 1), dtype=torch.int32, device=k.device)
        chunk_offsets = torch.empty(
            (batch_size + 1), dtype=torch.int32, device=k.device
        )
        is_varlen = False
        is_cp = False
    else:
        real_batch_size = len(cu_seqlens) - 1
        chunk_offsets, num_chunks = prepare_chunk_offsets(cu_seqlens, chunk_size)
        chunk_offsets = chunk_offsets.to(cu_seqlens.dtype)
        num_chunks = num_chunks if output_h else 0
        is_varlen = True
        if num_warmup_chunks is None:
            num_warmup_chunks = torch.empty(
                (real_batch_size, H), dtype=cu_seqlens.dtype, device=k.device
            )
            is_cp = False
        else:
            is_cp = True

    use_initial_state = initial_state is not None
    if initial_state is None:
        initial_state = torch.empty(
            (real_batch_size, H, V, K)
            if state_v_first
            else (real_batch_size, H, K, V),
            dtype=torch.float32,
            device=k.device,
        )
    h = torch.empty(
        (batch_size, num_chunks, H, V, K)
        if state_v_first
        else (batch_size, num_chunks, H, K, V),
        dtype=k.dtype,
        device=k.device,
    )
    ht_dtype = k.dtype if is_cp else torch.float32
    final_state = torch.empty(
        (real_batch_size, H, V, K)
        if state_v_first
        else (real_batch_size, H, K, V),
        dtype=ht_dtype,
        device=k.device,
    )
    final_correction = torch.empty(
        (real_batch_size, H, K, K), dtype=ht_dtype, device=k.device
    )

    tilelang_prepare_h_kernel = tilelang_prepare_h(
        H,
        Hg,
        K,
        V,
        chunk_size,
        qkva_dtype=k.dtype,
        g_dtype=g.dtype,
        b_dtype=b.dtype,
        h0_dtype=initial_state.dtype,
        ht_dtype=final_state.dtype,
        h_dtype=h.dtype,
        seqlen_dtype=cu_seqlens.dtype,
        accum_dtype="float32",
        use_initial_state=use_initial_state,
        store_final_state=output_final_state,
        store_h=output_h,
        is_varlen=is_varlen,
        is_cp=is_cp,
        state_v_first=state_v_first,
    )
    tilelang_prepare_h_kernel(
        k,
        v,
        a,
        g,
        b,
        initial_state,
        cu_seqlens,
        chunk_offsets,
        num_warmup_chunks,
        h,
        final_state,
        final_correction,
    )

    if not output_final_state:
        final_state = None
        final_correction = None
    if not output_h:
        h = None

    return h, final_state, final_correction
'''},
    {"op": "create", "file": "fla-prefill/prefill_kernels/flashqla/ops/utils/__init__.py", "content": r'''# Ported from flash_qla/ops/utils/__init__.py
#
# Verbatim except for package-relative import paths.
# Copyright (c) 2026 The Qwen team, Alibaba Group.
# Licensed under The MIT License [see LICENSE for details]

from .cumsum import chunk_local_cumsum
from .group_reduce import group_reduce_vector


__all__ = [
    "chunk_local_cumsum",
    "group_reduce_vector",
]
'''},
    {"op": "create", "file": "fla-prefill/prefill_kernels/flashqla/ops/utils/cumsum.py", "content": r'''# Ported from flash_qla/ops/utils/cumsum.py
#
# Verbatim except for package-relative import paths.
# Copyright (c) 2026 The Qwen team, Alibaba Group.
# Licensed under The MIT License [see LICENSE for details]

import torch
import tilelang
import tilelang.language as T

from prefill_kernels.flashqla.utils import prepare_chunk_indices


@tilelang.jit(
    # out_idx=[-1],
)
def tilelang_chunk_local_cumsum(
    H,
    chunk_size,
    accum_dtype,
    g_dtype,
    seqlen_dtype,
    is_varlen,
    reverse,
    zero_last_chunk,
):
    data_batch_size = T.dynamic("data_batch_size")
    real_batch_size = T.dynamic("real_batch_size")
    num_tokens = T.dynamic("num_tokens")
    num_chunks = T.dynamic("num_chunks")
    block_S = chunk_size

    g_shape = (data_batch_size, num_tokens, H)

    @T.macro
    def kernel_body(
        bb,
        bc,
        batch_idx,
        chunk_idx,
        seq_start_idx,
        seq_end_idx,
        g_raw,
        g_cumsum,
    ):
        left = seq_start_idx + chunk_idx * block_S
        right = left + block_S

        g_fragment = T.alloc_fragment((H, block_S), dtype=accum_dtype)
        gT_fragment = T.alloc_fragment((block_S, H), dtype=g_dtype)
        gT_shared = T.alloc_shared((block_S, H + 1), dtype=g_dtype)

        if right <= seq_end_idx:
            T.copy(g_raw[bb, left:right, 0:H], gT_fragment)
        else:
            for j, i in T.Parallel(block_S, H):
                if left + j < seq_end_idx:
                    gT_fragment[j, i] = g_raw[bb, left + j, i]
                else:
                    gT_fragment[j, i] = 0
        T.copy(gT_fragment, gT_shared[:, :H])

        for i, j in T.Parallel(H, block_S):
            g_fragment[i, j] = gT_shared[j, i]

        T.cumsum(g_fragment, dim=1, reverse=reverse)

        for i, j in T.Parallel(H, block_S):
            gT_shared[j, i] = g_fragment[i, j]

        T.copy(gT_shared[:, :H], gT_fragment)
        if right <= seq_end_idx:
            T.copy(gT_fragment, g_cumsum[bb, left:right, 0:H])
        else:
            for j, i in T.Parallel(block_S, H):
                if left + j < seq_end_idx:
                    g_cumsum[bb, left + j, i] = gT_fragment[j, i]

    if is_varlen:

        @T.prim_func
        def tilelang_chunk_local_cumsum_kernel(
            g_raw: T.Tensor(g_shape, dtype=g_dtype),
            cu_seqlens: T.Tensor([real_batch_size + 1], dtype=seqlen_dtype),
            chunk_indices: T.Tensor([num_chunks, 2], dtype=seqlen_dtype),
            g_cumsum: T.Tensor(g_shape, dtype=g_dtype),
        ):
            with T.Kernel(num_chunks, threads=128) as (bc,):
                bb = 0
                batch_idx = chunk_indices[bc, 0]
                chunk_idx = chunk_indices[bc, 1]
                seq_start_idx = cu_seqlens[batch_idx]
                seq_end_idx = cu_seqlens[batch_idx + 1]

                kernel_body(
                    bb,
                    bc,
                    batch_idx,
                    chunk_idx,
                    seq_start_idx,
                    seq_end_idx,
                    g_raw,
                    g_cumsum,
                )

                if zero_last_chunk:
                    left = seq_start_idx + chunk_idx * block_S
                    if batch_idx == real_batch_size - 1 and left + block_S >= seq_end_idx:
                        for j, i in T.Parallel(block_S, H):
                            if seq_end_idx + j < num_tokens:
                                g_cumsum[bb, seq_end_idx + j, i] = 0

    else:

        @T.prim_func
        def tilelang_chunk_local_cumsum_kernel(
            g_raw: T.Tensor(g_shape, dtype=g_dtype),
            g_cumsum: T.Tensor(g_shape, dtype=g_dtype),
            num_chunks: T.int32,
        ):
            with T.Kernel(num_chunks, threads=128) as (bc,):
                bb = bc % data_batch_size
                batch_idx = bb
                chunk_idx = bc // data_batch_size
                seq_start_idx = 0
                seq_end_idx = num_tokens

                kernel_body(
                    bb,
                    bc,
                    batch_idx,
                    chunk_idx,
                    seq_start_idx,
                    seq_end_idx,
                    g_raw,
                    g_cumsum,
                )

    return tilelang_chunk_local_cumsum_kernel


def chunk_local_cumsum(
    g: torch.Tensor,
    chunk_size: int = 64,
    cu_seqlens: torch.LongTensor | None = None,
    reverse: bool = False,
    zero_last_chunk: bool = False,
):
    batch_size, num_tokens, H = g.shape
    assert g.stride(-1) == 1

    if cu_seqlens is None:
        num_chunks = batch_size * tilelang.cdiv(num_tokens, chunk_size)
        seqlen_dtype = "int32"
        is_varlen = False
    else:
        chunk_indices = prepare_chunk_indices(cu_seqlens, chunk_size)
        seqlen_dtype = cu_seqlens.dtype
        is_varlen = True

    # zero_last_chunk is used by backward gradients.  Start from zero as the
    # padding can be longer than the single tile required by the next TMA
    # consumer, and the valid chunks below overwrite their complete domain.
    g_cumsum = torch.zeros_like(g) if zero_last_chunk else torch.empty_like(g)

    tilelang_chunk_local_cumsum_kernel = tilelang_chunk_local_cumsum(
        H,
        chunk_size,
        g_dtype=g.dtype,
        seqlen_dtype=seqlen_dtype,
        accum_dtype="float32",
        is_varlen=is_varlen,
        reverse=reverse,
        zero_last_chunk=zero_last_chunk,
    )
    if is_varlen:
        tilelang_chunk_local_cumsum_kernel(g, cu_seqlens, chunk_indices, g_cumsum)
    else:
        tilelang_chunk_local_cumsum_kernel(g, g_cumsum, num_chunks)

    return g_cumsum
'''},
    {"op": "create", "file": "fla-prefill/prefill_kernels/flashqla/ops/utils/group_reduce.py", "content": r'''# Ported from flash_qla/ops/utils/group_reduce.py
#
# Verbatim except for package-relative import paths.
# Copyright (c) 2026 The Qwen team, Alibaba Group.
# Licensed under The MIT License [see LICENSE for details]

import torch
import tilelang
import tilelang.language as T


@tilelang.jit(
    # out_idx=[-1],
)
def tilelang_group_reduce_vector(
    H,
    Hg,
    DK,
    accum_dtype,
    qkva_dtype,
    block_size: int = 16,
):
    batch_size = T.dynamic("batch_size")
    num_tokens = T.dynamic("num_tokens")

    group_size = H // Hg

    buffer_shape = (batch_size, num_tokens, H, DK)
    dqk_shape = (batch_size, num_tokens, Hg, DK)

    @T.prim_func
    def tilelang_group_reduce_vector_kernel(
        buffer: T.Tensor(buffer_shape, dtype=qkva_dtype),
        result: T.Tensor(dqk_shape, dtype=qkva_dtype),
    ):
        with T.Kernel(
            tilelang.cdiv(num_tokens, block_size), Hg, batch_size, threads=128
        ) as (bt, bhg, bb):
            buffer_fragment = T.alloc_fragment((block_size, DK), dtype=accum_dtype)
            result_fragment = T.alloc_fragment((block_size, DK), dtype=accum_dtype)

            T.clear(result_fragment)
            for i in T.serial(group_size):
                T.copy(
                    buffer[
                        bb,
                        bt * block_size : (bt + 1) * block_size,
                        bhg * group_size + i,
                        0:DK,
                    ],
                    buffer_fragment,
                )
                for j, k in T.Parallel(block_size, DK):
                    result_fragment[j, k] += buffer_fragment[j, k]
            T.copy(
                result_fragment,
                result[bb, bt * block_size : (bt + 1) * block_size, bhg, 0:DK],
            )

    return tilelang_group_reduce_vector_kernel


def group_reduce_vector(
    buffer: torch.Tensor,
    Hg: int,
):
    batch_size, num_tokens, H, K = buffer.shape

    result = torch.empty(
        (batch_size, num_tokens, Hg, K), dtype=buffer.dtype, device=buffer.device
    )

    tilelang_group_reduce_vector_kernel = tilelang_group_reduce_vector(
        H,
        Hg,
        K,
        qkva_dtype=buffer.dtype,
        accum_dtype="float32",
    )
    tilelang_group_reduce_vector_kernel(buffer, result)

    return result
'''},
    {"op": "create", "file": "fla-prefill/prefill_kernels/flashqla/utils/__init__.py", "content": r'''# Ported from flash_qla/utils/__init__.py
#
# Verbatim except for package-relative import paths.
# Copyright (c) 2026 The Qwen team, Alibaba Group.
# Licensed under The MIT License [see LICENSE for details]

from .pack import pad_and_reshape, pack, unpack, fill_last_chunk_of_g
from .qla_math import l2norm, l2norm_fwd, l2norm_bwd
from .index import prepare_chunk_indices, prepare_chunk_offsets, tensor_cache
from .contiguous import input_guard


__all__ = [
    "pad_and_reshape",
    "pack",
    "unpack",
    "fill_last_chunk_of_g",
    "l2norm",
    "l2norm_fwd",
    "l2norm_bwd",
    "prepare_chunk_indices",
    "prepare_chunk_offsets",
    "tensor_cache",
    "input_guard",
]
'''},
    {"op": "create", "file": "fla-prefill/prefill_kernels/flashqla/utils/contiguous.py", "content": r'''# Ported from flash_qla/utils/contiguous.py
#
# Verbatim except for package-relative import paths.
# Copyright (c) 2023-2025, Songlin Yang, Yu Zhang

import contextlib
import functools
from collections.abc import Callable

import torch


def input_guard(
    fn: Callable[..., torch.Tensor],
) -> Callable[..., torch.Tensor]:
    """
    A decorator to make sure all input tensors are contiguous and set the device based on input tensors.
    """

    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        contiguous_args = (i if not isinstance(i, torch.Tensor) else i.contiguous() for i in args)
        contiguous_kwargs = {k: (v if not isinstance(v, torch.Tensor) else v.contiguous()) for k, v in kwargs.items()}

        tensor = None
        for arg in args:
            if isinstance(arg, torch.Tensor):
                tensor = arg
                break
        if tensor is None:
            for value in kwargs.values():
                if isinstance(value, torch.Tensor):
                    tensor = value
                    break

        if tensor is not None:
            ctx = torch.cuda.device(tensor.device.index)
        else:
            ctx = contextlib.nullcontext()

        with ctx:
            return fn(*contiguous_args, **contiguous_kwargs)

    return wrapper
'''},
    {"op": "create", "file": "fla-prefill/prefill_kernels/flashqla/utils/index.py", "content": r'''# Ported from flash_qla/utils/index.py
#
# Verbatim except for package-relative import paths.
# Copyright (c) 2023-2025, Songlin Yang, Yu Zhang

import functools
from typing import Any
from collections.abc import Callable

import torch
import tilelang

_KEY_VALUE_TYPES = (int, float, bool, str, bytes, type(None))


def _same_key(a: Any, b: Any) -> bool:
    if a is b:
        return True
    return type(a) is type(b) and isinstance(a, _KEY_VALUE_TYPES) and a == b


def tensor_cache(fn: Callable[..., torch.Tensor]) -> Callable[..., torch.Tensor]:
    """
    A decorator that caches the most recent results of a function with tensor inputs.
    This decorator will store the output of the decorated function for the most recent set of input tensors.
    The dynamic cache is limited to a fixed size (default is 4). CUDA graph
    capture entries are marked static and are not evicted.
    Args:
        fn (Callable[..., torch.Tensor]):
            The function to be decorated. It should take tensor inputs and return tensor outputs.
    Returns:
        Callable[..., torch.Tensor]:
            A wrapped version of the input function with single-entry caching.
    """

    cache_entries = []
    cache_size = 4
    dynamic_cache_size = 0

    @functools.wraps(fn)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        nonlocal cache_entries, dynamic_cache_size
        assert torch.cuda.is_available()
        is_capturing = torch.cuda.is_current_stream_capturing()

        for i, entry in enumerate(cache_entries):
            last_args, last_kwargs, last_result, is_static = entry
            if len(args) == len(last_args) and len(kwargs) == len(last_kwargs):
                if all(_same_key(a, b) for a, b in zip(args, last_args)) and all(
                    k in last_kwargs and _same_key(v, last_kwargs[k])
                    for k, v in kwargs.items()
                ):
                    if is_capturing and not is_static:
                        cache_entries[i] = (
                            last_args,
                            last_kwargs,
                            last_result,
                            True,
                        )
                        dynamic_cache_size -= 1
                    elif not is_static:
                        cache_entries = (
                            cache_entries[:i]
                            + cache_entries[i + 1 :]
                            + [entry]
                        )
                    return last_result

        assert not is_capturing, (
            f"FLA tensor_cache miss during CUDA graph capture: {fn.__name__}"
        )
        result = fn(*args, **kwargs)

        if dynamic_cache_size >= cache_size:
            while cache_entries:
                entry = cache_entries[0]
                cache_entries = cache_entries[1:]
                if entry[3]:
                    cache_entries.append(entry)
                else:
                    dynamic_cache_size -= 1
                    break

        cache_entries.append((args, kwargs, result, False))
        dynamic_cache_size += 1
        return result

    return wrapper


@tensor_cache
def prepare_lens(cu_seqlens: torch.LongTensor) -> torch.LongTensor:
    return torch.diff(cu_seqlens)


@tensor_cache
def _fallback_prepare_chunk_indices(
    cu_seqlens: torch.LongTensor,
    chunk_size: int,
) -> torch.LongTensor:
    indices = torch.cat(
        [
            torch.arange(n)
            for n in tilelang.cdiv(prepare_lens(cu_seqlens), chunk_size).tolist()
        ]
    )
    return torch.stack([indices.eq(0).cumsum(0) - 1, indices], 1).to(cu_seqlens)


@tensor_cache
def _fallback_prepare_chunk_offsets(
    cu_seqlens: torch.LongTensor,
    chunk_size: int,
) -> torch.LongTensor:
    seqlens = torch.diff(cu_seqlens)
    num_chunks_per_seq = (seqlens + chunk_size - 1) // chunk_size
    chunk_offsets = torch.zeros_like(cu_seqlens)
    chunk_offsets[1:] = torch.cumsum(num_chunks_per_seq, dim=0)
    return chunk_offsets, chunk_offsets[-1].item()


def prepare_varlen_metadata(
    cu_seqlens: torch.Tensor,
    cu_seqlens_cpu: torch.Tensor,
) -> torch.Tensor:
    """Attach chunk offsets, count, and indices using CPU lengths and the backend chunk size."""
    from prefill_kernels.flashqla.ops.gated_delta_rule.qla_chunk import CHUNK_SIZE

    lengths = cu_seqlens_cpu.diff()

    counts = (lengths + CHUNK_SIZE - 1) // CHUNK_SIZE
    offsets = torch.cat((counts.new_zeros(1), counts.cumsum(0)))
    # Match the original indices.eq(0).cumsum()-1 semantics, including empty documents.
    positions = torch.cat([torch.arange(n) for n in counts.tolist()]) if counts.numel() else torch.empty(0, dtype=torch.long)
    indices = torch.stack((positions.eq(0).cumsum(0) - 1, positions), dim=1)
    cu_seqlens._flash_qla_prepared_varlen = (
        CHUNK_SIZE,
        offsets.to(cu_seqlens, non_blocking=True),
        int(offsets[-1]),
        indices.to(cu_seqlens, non_blocking=True),
    )
    return cu_seqlens


def prepare_chunk_indices(cu_seqlens: torch.Tensor, chunk_size: int) -> torch.Tensor:
    prepared = getattr(cu_seqlens, "_flash_qla_prepared_varlen", None)
    if prepared is not None and prepared[0] == chunk_size:
        return prepared[3]
    return _fallback_prepare_chunk_indices(cu_seqlens, chunk_size)


def prepare_chunk_offsets(
    cu_seqlens: torch.Tensor, chunk_size: int,
) -> tuple[torch.Tensor, int]:
    prepared = getattr(cu_seqlens, "_flash_qla_prepared_varlen", None)
    if prepared is not None and prepared[0] == chunk_size:
        return prepared[1:3]
    return _fallback_prepare_chunk_offsets(cu_seqlens, chunk_size)
'''},
    {"op": "create", "file": "fla-prefill/prefill_kernels/flashqla/utils/qla_math.py", "content": r'''# Ported from flash_qla/utils/math.py
#
# Verbatim except for package-relative import paths.
# Copyright (c) 2026 The Qwen team, Alibaba Group.
# Licensed under The MIT License [see LICENSE for details]

import torch

from .contiguous import input_guard


@torch.compile
def l2norm_fwd_compiled(
    x: torch.Tensor,
    eps: float = 1e-6,
    dim: int = -1,
):
    x_f32 = x.to(torch.float32)
    sum_sq = (x_f32 * x_f32).sum(dim=dim, keepdim=True) + eps
    rstd = torch.rsqrt(sum_sq)
    y = (x * rstd).to(x.dtype)
    return y, rstd


def l2norm_fwd(
    x: torch.Tensor,
    eps: float = 1e-6,
    dim: int = -1,
):
    assert dim == -1 or dim == len(x.shape) - 1
    assert x.stride(-1) == 1
    raw_shape = x.shape
    x = x.view(-1, raw_shape[-1])
    torch._dynamo.mark_dynamic(x, 0)
    y, rstd = l2norm_fwd_compiled(x, eps, dim)
    y = y.view(raw_shape)
    rstd = rstd.view(*raw_shape[:-1])
    return y, rstd


@torch.compile
def l2norm_bwd_compiled(
    dy: torch.Tensor,
    y: torch.Tensor,
    rstd: torch.Tensor,
    eps: float = 1e-6,
    dim: int = -1,
):
    y_f32 = y.to(torch.float32)
    dy_f32 = dy.to(torch.float32)
    dot = (dy_f32 * y_f32).sum(dim=-1, keepdim=True)
    dx = (dy_f32 - dot * y_f32) * rstd
    return dx


def l2norm_bwd(
    y: torch.Tensor,
    rstd: torch.Tensor,
    dy: torch.Tensor,
    eps: float = 1e-6,
    dim: int = -1,
):
    assert dim == -1 or dim == len(dy.shape) - 1
    assert y.stride(-1) == 1
    assert dy.stride(-1) == 1
    raw_shape = dy.shape
    y = y.view(-1, raw_shape[-1])
    dy = dy.view(-1, raw_shape[-1])
    rstd = rstd.view(-1, 1)
    torch._dynamo.mark_dynamic(y, 0)
    torch._dynamo.mark_dynamic(dy, 0)
    torch._dynamo.mark_dynamic(rstd, 0)
    dx = l2norm_bwd_compiled(dy, y, rstd, eps, dim)
    dx = dx.view(raw_shape)
    return dx


class L2NormFunction(torch.autograd.Function):

    @staticmethod
    @input_guard
    def forward(
        ctx,
        x,
        eps=1e-6,
    ):
        y, rstd = l2norm_fwd(x, eps)
        ctx.eps = eps
        ctx.save_for_backward(y, rstd)
        return y

    @staticmethod
    @input_guard
    def backward(ctx, dy):
        y, rstd = ctx.saved_tensors
        dx = l2norm_bwd(y, rstd, dy, ctx.eps)
        return dx, None, None


def l2norm(
    x: torch.Tensor,
    eps: float = 1e-6,
) -> torch.Tensor:
    return L2NormFunction.apply(x, eps)
'''},
    {"op": "create", "file": "fla-prefill/prefill_kernels/flashqla/utils/pack.py", "content": r'''# Ported from flash_qla/utils/pack.py
#
# Verbatim except for package-relative import paths.
# Copyright (c) 2026 The Qwen team, Alibaba Group.
# Licensed under The MIT License [see LICENSE for details]

import torch


def unpack(
    x: torch.Tensor,  # [B, T, H]
    cu_seqlens: torch.Tensor,
):
    assert x.shape[0] == 1
    assert len(cu_seqlens.shape) == 1
    max_len = (cu_seqlens[1:] - cu_seqlens[:-1]).max().item()
    batch_size = cu_seqlens.shape[0] - 1
    y = torch.zeros((batch_size, max_len, *x.shape[2:]), dtype=x.dtype, device=x.device)
    for i in range(batch_size):
        start = cu_seqlens[i].item()
        end = cu_seqlens[i + 1].item()
        y[i, : end - start] = x[0, start:end]
    return y


def pack(
    x: torch.Tensor,  # [B, T, H]
    cu_seqlens: torch.Tensor,
):
    assert len(cu_seqlens.shape) == 1
    sum_len = cu_seqlens[-1].item()
    batch_size = cu_seqlens.shape[0] - 1
    y = torch.empty((1, sum_len, *x.shape[2:]), dtype=x.dtype, device=x.device)
    for i in range(batch_size):
        start = cu_seqlens[i].item()
        end = cu_seqlens[i + 1].item()
        y[0, start:end] = x[i, : end - start]
    return y


def pad_and_reshape(
    x: torch.Tensor,
    dim: int,
    chunk_size: int = 64,
):
    sequence_length = x.shape[dim]
    pad_size = (chunk_size - sequence_length % chunk_size) % chunk_size
    zeros = [
        0,
    ] * (2 * (len(x.shape) - 1 - dim))
    padded = torch.nn.functional.pad(x, (*zeros, 0, pad_size))
    return padded.reshape((*x.shape[:dim], -1, chunk_size, *x.shape[dim + 1 :]))


def fill_last_chunk_of_g(
    g: torch.Tensor,
    num_tokens: int,
    cu_seqlens: torch.Tensor,
    chunk_size: int = 64,
    reverse: bool = False,
):
    if cu_seqlens is None:
        last_chunk_size = num_tokens % chunk_size
        if last_chunk_size > 0:
            if reverse:
                g[:, -1, last_chunk_size - 1] += g[:, -1, -1]
            else:
                g[:, -1, last_chunk_size:] = g[
                    :, -1, last_chunk_size - 1 : last_chunk_size
                ]
    else:
        for i in range(cu_seqlens.shape[0] - 1):
            start = cu_seqlens[i].item()
            end = cu_seqlens[i + 1].item()
            last_chunk_idx = (end - start) // chunk_size
            last_chunk_size = (end - start) % chunk_size
            if last_chunk_size > 0:
                if reverse:
                    g[i, last_chunk_idx, last_chunk_size - 1] += g[
                        i, last_chunk_idx, -1
                    ]
                else:
                    g[i, last_chunk_idx, last_chunk_size:] = g[
                        i, last_chunk_idx, last_chunk_size - 1 : last_chunk_size
                    ]
    return g
'''},
    {"op": "create", "file": "fla-prefill/prefill_kernels/gdn_gate.py", "content": r'''"""Gate and beta activations of the GDN operator in one elementwise kernel.

The operator takes the raw gate inputs (A_log, a, dt_bias, b); the chunked
kernel called next takes the activated per-token decay and beta.  One Triton
kernel computes both:

    g    = -exp(A_log) * softplus(a + dt_bias)     (log space; exp(g) if EXP)
    beta = sigmoid(b)

each [T, H] float32.
"""
import torch
import triton
import triton.language as tl

BLOCK = 1024


@triton.jit(do_not_specialize=["N"])
def _gdn_gate_kernel(a, b, A_log, dt_bias, g, beta, N,
                     H: tl.constexpr, BLOCK: tl.constexpr, EXP: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = offs < N
    h = offs % H
    x = tl.load(a + offs, mask=m, other=0.0).to(tl.float32) + tl.load(dt_bias + h, mask=m, other=0.0)
    sp = tl.where(x < 20.0, tl.log(1.0 + tl.exp(x)), x)
    gl = -tl.exp(tl.load(A_log + h, mask=m, other=0.0)) * sp
    if EXP:
        gl = tl.exp(gl)
    tl.store(g + offs, gl, mask=m)
    tl.store(beta + offs, tl.sigmoid(tl.load(b + offs, mask=m, other=0.0).to(tl.float32)), mask=m)


def gdn_gate(a, b, A_log, dt_bias, exp=False):
    """a, b [T, H]; A_log, dt_bias [H] -> (g, beta), each [T, H] float32."""
    T, H = a.shape
    a, b = a.contiguous(), b.contiguous()
    A_log, dt_bias = A_log.float().contiguous(), dt_bias.float().contiguous()
    g = torch.empty((T, H), dtype=torch.float32, device=a.device)
    beta = torch.empty((T, H), dtype=torch.float32, device=a.device)
    N = T * H
    _gdn_gate_kernel[(triton.cdiv(N, BLOCK),)](a, b, A_log, dt_bias, g, beta, N, H=H, BLOCK=BLOCK, EXP=exp,
                                               num_warps=4)
    return g, beta
'''},
]
