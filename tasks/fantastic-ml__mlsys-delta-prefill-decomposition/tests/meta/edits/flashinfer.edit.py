"""flashinfer: FlashInfer CuTe-DSL GDN prefill (sm90 path)"""

OPS = [
    {"op": "replace", "file": "fla-prefill/prefill_kernels/__init__.py", "start_line": 1, "end_line": 68, "content": r'''"""Prefill kernels for chunked delta-rule attention: GDN and KDA.

flashinfer: Ye et al., MLSys 2025, arXiv:2501.01005;
flashinfer-ai/flashinfer.









The benchmark calls gdn_prefill(q, k, v, state, A_log, a, dt_bias, b,
cu_seqlens, scale) and kda_prefill(q, k, v, state, A_log, g, dt_bias, b,
cu_seqlens, scale); both return (output, new_state) with the state in k-last
layout.  See the starter for the full operator definitions.
"""
import torch

from fla.ops.kda import chunk_kda

from .flashinfer_gdn import chunk_gated_delta_rule
from .gdn_gate import gdn_gate

KDA_LOWER_BOUND = -5.0


@torch.no_grad()
def gdn_prefill(q, k, v, state, A_log, a, dt_bias, b, cu_seqlens, scale):
    g, beta = gdn_gate(a, b, A_log, dt_bias, exp=True)
    o, s = chunk_gated_delta_rule(q, k, v, g, beta, scale=scale, initial_state=state,
                                  output_final_state=True, cu_seqlens=cu_seqlens)
    return o, s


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
    {"op": "create", "file": "fla-prefill/prefill_kernels/flashinfer_gdn/gdn_prefill.py", "content": r'''# Ported from flashinfer/gdn_prefill.py
#
# Verbatim except for package-relative import paths.
"""
Copyright (c) 2025 by FlashInfer team.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

  http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
"""

import math
import warnings
import collections
import functools
import weakref
from typing import Callable, Literal, Optional, Tuple, Union, cast
import torch

from .api_logging import flashinfer_api
from .cute_dsl.availability import is_cute_dsl_arch_supported
from .fi_trace.templates.gdn import gdn_prefill_trace

try:
    from .jit import cake_gdn as _cake_gdn

    _CAKE_GDN_AVAILABLE = True
except (ImportError, RuntimeError):
    _cake_gdn = None
    _CAKE_GDN_AVAILABLE = False
from .utils import get_compute_capability, get_device_name, get_device_sm_count
from .gdn_kernels import (
    _chunk_gated_delta_rule_gdn_cp_sm100,
    chunk_gated_delta_rule_sm90,
    chunk_gated_delta_rule_sm100,
    chunk_gated_delta_rule_sm120,
    cp_delta_rule_dsl_sm90,
    cp_delta_rule_dsl_sm100,
    cp_delta_rule_dsl_sm120,
)
from .gdn_kernels.delta_rule_dsl.varlen_helper import (
    is_integer_dtype,
    should_use_cp_host,
)


_STATE_DTYPES: tuple[torch.dtype, ...] = (
    torch.float32,
    torch.bfloat16,
    torch.float16,
    torch.float8_e4m3fn,
    torch.float8_e5m2,
)

_GDN_CP_STATE_DTYPES: tuple[torch.dtype, ...] = (
    torch.float32,
    torch.bfloat16,
    torch.float16,
)


# Resolved cu_seqlens / metadata ints keyed by tensor identity; bounded LRU so
# a long-running server with rotating metadata tensors cannot grow it without
# limit.  One entry per distinct live metadata tensor is all a replay needs.
_CAKE_GDN_HOST_INTS_MAX = 1024
_CAKE_GDN_HOST_INTS: collections.OrderedDict[
    tuple[int, int, Optional[int], int],
    tuple[weakref.ReferenceType[torch.Tensor], tuple[int, ...]],
] = collections.OrderedDict()


@functools.cache
def _cake_gdn_arch(device_index: int) -> "_cake_gdn.CakeGDNArch":
    """Resolve the Cake GDN architecture of one CUDA device once."""

    major, minor = torch.cuda.get_device_capability(device_index)
    return _cake_gdn.arch_for_compute_capability(major, minor)


@functools.cache
def _cake_gdn_sm_count(device_index: int) -> int:
    """Streaming-multiprocessor count of one CUDA device, resolved once."""

    return int(torch.cuda.get_device_properties(device_index).multi_processor_count)


@functools.cache
def _cake_gdn_sentinel(device_index: int, dtype: torch.dtype) -> torch.Tensor:
    """One-element placeholder passed for absent optional tensors.

    The kernel never reads or writes it (the matching specialization flag is
    off), so one tensor per device and dtype serves every call and keeps the
    launch path allocation-free.
    """

    return torch.empty(1, dtype=dtype, device=torch.device("cuda", device_index))


def _cake_gdn_host_ints(values: torch.Tensor, *, purpose: str) -> tuple[int, ...]:
    """Resolve immutable CUDA integer metadata once, outside Graph capture."""

    # Inference tensors intentionally have no version counter.  Their metadata
    # is immutable by this adapter's contract, so object identity and storage
    # identity are the available cache key during inference and Graph replay.
    version = None if values.is_inference() else int(values._version)
    key = (
        int(values.device.index or 0),
        int(values.data_ptr()),
        version,
        int(values.numel()),
    )
    cached = _CAKE_GDN_HOST_INTS.get(key)
    if cached is not None and cached[0]() is values:
        _CAKE_GDN_HOST_INTS.move_to_end(key)
        return cached[1]
    if torch.cuda.is_current_stream_capturing():
        raise _cake_gdn.CakeGDNUnsupportedError(
            f"GDN non-CP prefill requires one eager {purpose} resolution before CUDA Graph capture"
        )
    resolved = tuple(int(value) for value in values.detach().cpu().tolist())
    _CAKE_GDN_HOST_INTS[key] = (weakref.ref(values), resolved)
    while len(_CAKE_GDN_HOST_INTS) > _CAKE_GDN_HOST_INTS_MAX:
        _CAKE_GDN_HOST_INTS.popitem(last=False)
    return resolved


def _cake_gdn_prefill_seq_lens(
    cu_seqlens: torch.Tensor, total_seq_len: int
) -> tuple[int, ...]:
    """Resolve immutable launch metadata once, outside CUDA Graph capture."""

    offsets = _cake_gdn_host_ints(cu_seqlens, purpose="cu_seqlens metadata")
    if (
        len(offsets) < 2
        or offsets[0] != 0
        or offsets[-1] != total_seq_len
        or any(end < start for start, end in zip(offsets, offsets[1:], strict=False))
    ):
        raise _cake_gdn.CakeGDNUnsupportedError(
            "GDN non-CP prefill requires monotonic cu_seqlens spanning all input tokens"
        )
    seq_lens = tuple(
        end - start for start, end in zip(offsets, offsets[1:], strict=False)
    )
    return seq_lens


def _cake_gdn_assert_state_slots(
    indices: torch.Tensor, pool_size: int, *, name: str, allow_minus_one: bool
) -> None:
    """Validate CUDA-resident state slots without a host synchronization."""

    in_pool = (indices >= 0) & (indices < pool_size)
    valid = ((indices == -1) | in_pool) if allow_minus_one else in_pool
    torch._assert_async(
        valid.all(),
        f"{name} must contain "
        + ("-1 or " if allow_minus_one else "")
        + f"slots in [0, {pool_size})",
    )


def _cake_gdn_prefill_dtype_name(dtype: torch.dtype) -> str:
    names = {
        torch.float32: "float32",
        torch.bfloat16: "bfloat16",
        torch.float16: "float16",
        torch.float8_e4m3fn: "float8_e4m3fn",
        torch.float8_e5m2: "float8_e5m2",
    }
    try:
        return names[dtype]
    except KeyError as exc:
        raise _cake_gdn.CakeGDNUnsupportedError(
            f"unsupported GDN non-CP prefill dtype {dtype}"
        ) from exc


def _run_cake_gdn_prefill(
    *,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: Optional[torch.Tensor],
    beta: Optional[torch.Tensor],
    scale: float,
    initial_state: Optional[torch.Tensor],
    output_final_state: bool,
    cu_seqlens: torch.Tensor,
    use_qk_l2norm_in_kernel: bool,
    output: torch.Tensor,
    output_state: Optional[torch.Tensor],
    state_checkpoints: Optional[torch.Tensor],
    checkpoint_cu_starts: Optional[torch.Tensor],
    checkpoint_every_n_tokens: int,
    state_indices: Optional[torch.Tensor],
) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
    """Launch one exact manifest-backed GDN non-CP non-CP prefill row."""

    if not _CAKE_GDN_AVAILABLE or _cake_gdn is None:
        raise RuntimeError("the source-only Cake GDN backend is not installed")
    if use_qk_l2norm_in_kernel:
        raise _cake_gdn.CakeGDNUnsupportedError(
            "GDN non-CP non-CP prefill requires caller-normalized Q/K"
        )
    tensors = tuple(
        tensor
        for tensor in (
            q,
            k,
            v,
            g,
            beta,
            initial_state,
            cu_seqlens,
            output,
            output_state,
            state_checkpoints,
            checkpoint_cu_starts,
            state_indices,
        )
        if tensor is not None
    )
    if q.device.type != "cuda" or any(tensor.device != q.device for tensor in tensors):
        raise _cake_gdn.CakeGDNUnsupportedError(
            "GDN non-CP prefill requires all tensors on one CUDA device"
        )
    device_index = int(
        q.device.index if q.device.index is not None else torch.cuda.current_device()
    )
    arch = _cake_gdn_arch(device_index)
    if q.dtype not in (torch.float16, torch.bfloat16) or any(
        tensor.dtype != q.dtype for tensor in (k, v, output)
    ):
        raise _cake_gdn.CakeGDNUnsupportedError(
            "GDN non-CP prefill requires matching FP16 or BF16 Q/K/V/output"
        )
    if any(not tensor.is_contiguous() for tensor in (q, k, v, output)):
        raise _cake_gdn.CakeGDNUnsupportedError(
            "GDN non-CP prefill requires contiguous Q/K/V/output"
        )
    if q.ndim != 3 or k.ndim != 3 or v.ndim != 3 or output.ndim != 3:
        raise _cake_gdn.CakeGDNUnsupportedError(
            "GDN non-CP prefill tensors must be rank 3"
        )
    total_seq_len, num_q_heads, head_size = map(int, q.shape)
    num_k_heads, num_v_heads = int(k.shape[1]), int(v.shape[1])
    num_o_heads = max(num_q_heads, num_v_heads)
    if (
        total_seq_len <= 0
        or head_size != 128
        or tuple(k.shape) != (total_seq_len, num_k_heads, 128)
        or tuple(v.shape) != (total_seq_len, num_v_heads, 128)
        or tuple(output.shape) != (total_seq_len, num_o_heads, 128)
    ):
        raise _cake_gdn.CakeGDNUnsupportedError(
            "GDN non-CP prefill requires exact [tokens,heads,128] tensors"
        )
    if (
        cu_seqlens.ndim != 1
        or cu_seqlens.dtype not in (torch.int32, torch.int64)
        or not cu_seqlens.is_contiguous()
    ):
        raise _cake_gdn.CakeGDNUnsupportedError(
            "GDN non-CP prefill requires contiguous int32/int64 cu_seqlens"
        )
    seq_lens = _cake_gdn_prefill_seq_lens(cu_seqlens, total_seq_len)
    num_seqs = len(seq_lens)
    gates_present = g is not None and beta is not None

    gate = g
    if gate is None:
        gate = torch.ones(
            (total_seq_len, num_o_heads), dtype=torch.float32, device=q.device
        )
    update_gate = beta
    if update_gate is None:
        update_gate = torch.ones_like(gate)
    for name, tensor in (("g", gate), ("beta", update_gate)):
        if (
            tensor.dtype != torch.float32
            or tuple(tensor.shape) != (total_seq_len, num_o_heads)
            or not tensor.is_contiguous()
        ):
            raise _cake_gdn.CakeGDNUnsupportedError(
                f"GDN non-CP prefill requires contiguous FP32 {name} [tokens,heads]"
            )

    if output_final_state and output_state is None:
        output_state = torch.empty(
            (num_seqs, num_o_heads, 128, 128),
            dtype=torch.float32,
            device=q.device,
        )
    active_states = [
        tensor
        for tensor in (
            initial_state,
            output_state if output_final_state else None,
            state_checkpoints if checkpoint_every_n_tokens else None,
        )
        if tensor is not None
    ]
    state_dtype = active_states[0].dtype if active_states else torch.float32
    if any(tensor.dtype != state_dtype for tensor in active_states):
        raise _cake_gdn.CakeGDNUnsupportedError(
            "GDN non-CP prefill requires one state dtype across initial/final/checkpoints"
        )
    state_dtype_name = _cake_gdn_prefill_dtype_name(state_dtype)
    for name, tensor in (
        ("initial_state", initial_state),
        ("output_state", output_state if output_final_state else None),
    ):
        if tensor is None:
            continue
        if (
            tensor.ndim != 4
            or tuple(tensor.shape[1:]) != (num_o_heads, 128, 128)
            or tuple(tensor.stride()[1:]) != (16384, 128, 1)
        ):
            raise _cake_gdn.CakeGDNUnsupportedError(
                f"GDN non-CP prefill requires {name} with contiguous [H,V,K] rows"
            )
    if state_indices is not None and (
        state_indices.ndim != 1
        or int(state_indices.numel()) != num_seqs
        or state_indices.dtype not in (torch.int32, torch.int64)
        or not state_indices.is_contiguous()
    ):
        raise _cake_gdn.CakeGDNUnsupportedError(
            "GDN non-CP prefill requires one contiguous integer state index per sequence"
        )
    if state_indices is not None:
        indexed_pools = tuple(
            tensor
            for tensor in (
                initial_state,
                output_state if output_final_state else None,
            )
            if tensor is not None
        )
        if indexed_pools:
            _cake_gdn_assert_state_slots(
                state_indices,
                min(int(tensor.shape[0]) for tensor in indexed_pools),
                name="GDN non-CP prefill state_indices",
                allow_minus_one=False,
            )
    if checkpoint_every_n_tokens:
        if (
            state_checkpoints is None
            or checkpoint_cu_starts is None
            or not state_checkpoints.is_contiguous()
            or checkpoint_cu_starts.ndim != 1
            or checkpoint_cu_starts.dtype not in (torch.int32, torch.int64)
            or not checkpoint_cu_starts.is_contiguous()
        ):
            raise _cake_gdn.CakeGDNUnsupportedError(
                "GDN non-CP checkpoint prefill requires contiguous state/cumulative buffers"
            )
        checkpoint_counts = tuple(
            length // checkpoint_every_n_tokens for length in seq_lens
        )
        expected_checkpoint_cu_list = [0]
        for count in checkpoint_counts:
            expected_checkpoint_cu_list.append(expected_checkpoint_cu_list[-1] + count)
        expected_checkpoint_cu = tuple(expected_checkpoint_cu_list)
        if tuple(state_checkpoints.shape) != (
            expected_checkpoint_cu[-1],
            num_o_heads,
            128,
            128,
        ):
            raise _cake_gdn.CakeGDNUnsupportedError(
                "GDN non-CP state_checkpoints must have shape "
                "[sum(floor(seq_len/interval)),H,128,128]"
            )
        observed_checkpoint_cu = _cake_gdn_host_ints(
            checkpoint_cu_starts,
            purpose="checkpoint cumulative metadata",
        )
        if observed_checkpoint_cu != expected_checkpoint_cu:
            raise _cake_gdn.CakeGDNUnsupportedError(
                "GDN non-CP checkpoint_cu_starts does not match cu_seqlens and checkpoint interval"
            )

    route = _cake_gdn.select_cake_gdn_prefill_variant(
        arch=arch,
        io_dtype=_cake_gdn_prefill_dtype_name(q.dtype),
        state_dtype=state_dtype_name,
        num_seqs=num_seqs,
        total_seq_len=total_seq_len,
        max_seq_len=max(seq_lens),
        num_q_heads=num_q_heads,
        num_k_heads=num_k_heads,
        num_v_heads=num_v_heads,
        use_initial_state=initial_state is not None,
        store_final_state=output_final_state,
        checkpoint_every_n_tokens=checkpoint_every_n_tokens,
        use_state_indices=state_indices is not None,
        gates_present=gates_present,
        seq_lens=seq_lens,
    )
    entry = _cake_gdn.load_cake_gdn_kernel(route.variant_name, arch)
    active_clusters = _cake_gdn_sm_count(device_index)
    dvsplit = route.route_id.endswith(".dvsplit")
    total_tiles = num_seqs * num_o_heads * (2 if dvsplit else 1)
    if dvsplit or total_tiles <= 128:
        grid_x = min(active_clusters, total_tiles)
    else:
        max_chunks = max((length + 63) // 64 for length in seq_lens)
        if max_chunks <= 8:
            grid_x = min(128, total_tiles)
        elif active_clusters in (148, 160) and total_tiles == 256:
            grid_x = 128
        else:
            grid_x = min(active_clusters, total_tiles)

    empty_i32 = _cake_gdn_sentinel(device_index, torch.int32)
    cu_seqlens_i32 = (
        cu_seqlens if cu_seqlens.dtype == torch.int32 else cu_seqlens.to(torch.int32)
    )
    state_indices_i32 = (
        empty_i32
        if state_indices is None
        else state_indices
        if state_indices.dtype == torch.int32
        else state_indices.to(torch.int32)
    )
    empty_state = _cake_gdn_sentinel(device_index, state_dtype)
    launch_initial_state = initial_state if initial_state is not None else empty_state
    launch_output_state = (
        output_state if output_final_state and output_state is not None else empty_state
    )
    launch_checkpoints = (
        state_checkpoints
        if checkpoint_every_n_tokens and state_checkpoints is not None
        else empty_state
    )
    cu_checkpoints_i32 = (
        empty_i32
        if checkpoint_every_n_tokens == 0 or checkpoint_cu_starts is None
        else checkpoint_cu_starts
        if checkpoint_cu_starts.dtype == torch.int32
        else checkpoint_cu_starts.to(torch.int32)
    )
    tensormap_workspace = torch.empty(grid_x * 512, dtype=torch.uint8, device=q.device)
    entry(
        q,
        k,
        v,
        output,
        gate,
        update_gate,
        cu_seqlens_i32,
        state_indices_i32,
        launch_initial_state,
        launch_output_state,
        launch_checkpoints,
        cu_checkpoints_i32,
        tensormap_workspace,
        int(initial_state.stride(0))
        if initial_state is not None
        else num_o_heads * 16384,
        int(output_state.stride(0))
        if output_final_state and output_state is not None
        else num_o_heads * 16384,
        checkpoint_every_n_tokens,
        scale,
        num_seqs,
        num_q_heads,
        num_v_heads,
        total_tiles,
        grid_x,
        1,
        1,
    )
    if output_final_state:
        assert output_state is not None
        return output, output_state
    return output


def _format_dtype_list(dtypes: tuple[torch.dtype, ...]) -> str:
    return ", ".join(str(dtype).removeprefix("torch.") for dtype in dtypes)


def _use_gdn_cp_sm100(
    *,
    initial_state: Optional[torch.Tensor],
    output_state: Optional[torch.Tensor],
    checkpoint_every_n_tokens: int,
    state_checkpoints: Optional[torch.Tensor],
    checkpoint_cu_starts: Optional[torch.Tensor],
    cp_chunk_len: Optional[int],
) -> bool:
    """Select GDN CP using state dtypes and checkpoint layout."""

    checkpoint_enabled = checkpoint_every_n_tokens > 0
    if checkpoint_enabled:
        if (
            state_checkpoints is None
            or state_checkpoints.dtype != torch.float32
            or checkpoint_cu_starts is None
            or checkpoint_cu_starts.dtype not in (torch.int32, torch.int64)
            or not checkpoint_cu_starts.is_cuda
            or cp_chunk_len not in (None, checkpoint_every_n_tokens)
        ):
            return False
    elif state_checkpoints is not None or checkpoint_cu_starts is not None:
        return False
    if cp_chunk_len is not None and (cp_chunk_len <= 0 or cp_chunk_len % 64 != 0):
        return False
    return all(
        tensor is None or tensor.dtype in _GDN_CP_STATE_DTYPES
        for tensor in (initial_state, output_state)
    )


def _is_gdn_cp_sm100_supported_shape(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
) -> bool:
    """Return whether tensor shapes satisfy the generated backend contract."""

    if (
        q.ndim != 3
        or k.ndim != 3
        or v.ndim != 3
        or q.shape[0] != k.shape[0]
        or q.shape[0] != v.shape[0]
        or q.shape[2] != 128
        or k.shape[2] != 128
        or v.shape[2] != 128
    ):
        return False
    hq, hk, hv = int(q.shape[1]), int(k.shape[1]), int(v.shape[1])
    return bool(
        hq > 0
        and hk > 0
        and hv > 0
        and ((hq == hk and hv % hq == 0) or (hk == hv and hq % hk == 0))
    )


def _cp_delta_rule_rejection_reason(
    *,
    arch_major: int,
    use_gdn_cp_backend: bool,
    cuda_version: tuple[int, int],
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: Optional[torch.Tensor],
    beta: Optional[torch.Tensor],
    output: torch.Tensor,
    initial_state: Optional[torch.Tensor],
    output_state: Optional[torch.Tensor],
    checkpoint_every_n_tokens: int,
    state_checkpoints: Optional[torch.Tensor],
    checkpoint_cu_starts: Optional[torch.Tensor],
    state_indices: Optional[torch.Tensor],
    cp_chunk_len: Optional[int],
) -> Optional[str]:
    if arch_major == 9:
        if cp_delta_rule_dsl_sm90 is None:
            return "CP delta rule SM90 DSL kernel is unavailable"
    elif arch_major == 10:
        if use_gdn_cp_backend and cuda_version < (12, 8):
            return "GDN CP SM100 kernel requires CUDA 12.8 or newer"
        if not use_gdn_cp_backend and cuda_version < (13, 0):
            return "CP delta rule SM100 DSL kernel requires CUDA 13 or newer"
        if use_gdn_cp_backend and _chunk_gated_delta_rule_gdn_cp_sm100 is None:
            return "GDN CP SM100 kernel is unavailable"
        if not use_gdn_cp_backend and cp_delta_rule_dsl_sm100 is None:
            return "CP delta rule SM100 DSL kernel is unavailable"
    elif arch_major == 12:
        if cp_delta_rule_dsl_sm120 is None:
            return "CP delta rule SM120 DSL kernel is unavailable"
    else:
        return "CP delta rule is currently implemented only for SM90, SM100, and SM120"
    if q.shape[-1] != 128:
        return f"CP delta rule only supports head_size=128, got {q.shape[-1]}"
    if q.dtype not in (torch.float16, torch.bfloat16):
        return f"CP delta rule only supports fp16/bf16 inputs, got {q.dtype}"
    if k.dtype != q.dtype or v.dtype != q.dtype or output.dtype != q.dtype:
        return "CP delta rule requires q/k/v/output dtypes to match"
    for name, tensor in (("g", g), ("beta", beta)):
        if tensor is not None:
            if tensor.dtype != torch.float32:
                return f"CP delta rule requires {name} to be float32"
            if not tensor.is_contiguous():
                return f"CP delta rule requires {name} to be contiguous"
    for name, tensor in (
        ("q", q),
        ("k", k),
        ("v", v),
        ("output", output),
    ):
        if tensor is None:
            continue
        if not tensor.is_contiguous():
            return f"CP delta rule requires {name} to be contiguous"
    if initial_state is not None and not initial_state.is_contiguous():
        if not use_gdn_cp_backend and state_indices is None:
            return "CP delta rule requires initial_state to be contiguous"
    return None


@flashinfer_api(trace=gdn_prefill_trace)
def chunk_gated_delta_rule(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: Optional[torch.Tensor] = None,
    beta: Optional[torch.Tensor] = None,
    scale: Optional[float] = None,
    initial_state: Optional[torch.Tensor] = None,
    output_final_state: bool = False,
    cu_seqlens: Optional[torch.Tensor] = None,
    use_qk_l2norm_in_kernel: bool = False,
    output: Optional[torch.Tensor] = None,
    output_state: Optional[torch.Tensor] = None,
    state_checkpoints: Optional[torch.Tensor] = None,
    checkpoint_cu_starts: Optional[torch.Tensor] = None,
    checkpoint_every_n_tokens: int = 0,
    use_cp: Literal["auto"] | bool = "auto",
    state_indices: Optional[torch.Tensor] = None,
    _cp_chunk_len: Optional[int] = None,
    backend: Literal["auto", "flashinfer", "cake_gdn", "cudnn"] = "auto",
    max_seqlen: Optional[int] = None,
) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
    r"""Chunked Gated Delta Rule (GDN) attention for prefill.

    Implements the gated delta rule linear attention mechanism for efficient
    training and inference.  Supports both GQA (grouped query attention)
    and GVA (grouped value attention) configurations.

    Parameters
    ----------
    q : torch.Tensor
        Queries of shape ``[total_seq_len, num_q_heads, head_size]``.  Must
        be contiguous and on CUDA.
    k : torch.Tensor
        Keys of shape ``[total_seq_len, num_k_heads, head_size]``.  Must be
        contiguous and on CUDA.
    v : torch.Tensor
        Values of shape ``[total_seq_len, num_v_heads, head_size]``.  Must
        be contiguous and on CUDA.
    g : torch.Tensor, optional
        Forget gate (alpha) of shape ``[total_seq_len, num_sab_heads]``
        where ``num_sab_heads = max(num_q_heads, num_v_heads)``.  Must be
        float32.  Defaults to all ones when ``None``.
    beta : torch.Tensor, optional
        Update gate (beta) of shape ``[total_seq_len, num_sab_heads]``.
        Must be float32.  Defaults to all ones when ``None``.
    scale : float, optional
        Scale factor for the attention scores.  Defaults to
        ``1 / sqrt(head_size)`` when ``None``.
    initial_state : torch.Tensor, optional
        Initial KV state. Packed, sequence-ordered shape
        ``[num_seqs, num_sab_heads, head_size, head_size]``.  Must be
        float32, bfloat16, float16, float8_e4m3fn, or float8_e5m2. Starts from zero state
        when ``None``.  When ``state_indices`` is given (SM90/SM100/SM103/SM120),
        this is instead the state **pool** ``[N_pool, num_sab_heads,
        head_size, head_size]`` and sequence ``i`` reads its initial state
        from row ``state_indices[i]``; on SM100/SM103 every rank-4 positive,
        non-overlapping stride layout is accepted.
    output_final_state : bool
        Whether to output the final state.  Default: ``False``.
    cu_seqlens : torch.Tensor
        Cumulative sequence lengths of shape ``[num_seqs + 1]``, integer
        int32 or int64 dtype on the same CUDA device as ``q``. Required for
        variable-length sequences (varlen mode); must not be ``None``.
        Repeated adjacent offsets represent legal zero-length sequences.
    use_qk_l2norm_in_kernel : bool
        Whether to L2-normalize each Q/K head with epsilon ``1e-6``.
        Normalization accumulates in float32 and rounds back to the input
        dtype before the chunked kernel. Default: ``False``.
    output : torch.Tensor, optional
        Pre-allocated output tensor of shape
        ``[total_seq_len, num_o_heads, head_size]`` where ``num_o_heads =
        max(num_q_heads, num_v_heads)``.  Allocated automatically when
        ``None``.
    output_state : torch.Tensor, optional
        Pre-allocated output state tensor. Packed, sequence-ordered shape
        ``[num_seqs, num_sab_heads, head_size, head_size]``. May be float32,
        bfloat16, float16, float8_e4m3fn, or float8_e5m2. Required when
        ``output_final_state=True``.  When ``state_indices`` is given it is
        instead the output state **pool** ``[N_pool, ...]`` and sequence
        ``i``'s final state is written to row ``state_indices[i]`` (in place
        when ``output_state is initial_state``); it must be provided by the
        caller (auto-allocation is rejected, since a compact ``[num_seqs, ...]``
        buffer would be indexed out of bounds by the pool slot ids).
        SM100/SM103 accepts the same positive, non-overlapping rank-4 stride
        layouts as ``initial_state``.
    state_checkpoints : torch.Tensor, optional
        Pre-allocated checkpoint tensor of shape ``[total_checkpoints,
        num_sab_heads, head_size, head_size]``. May be float32, bfloat16,
        float16, float8_e4m3fn, or float8_e5m2. Required when
        ``checkpoint_every_n_tokens > 0``. Context-parallel checkpointing is
        currently supported on SM90, SM100, and SM120.
    checkpoint_cu_starts : torch.Tensor, optional
        Cumulative checkpoint counts of shape ``[num_seqs + 1]``, int32 or
        int64 on the same CUDA device as ``q``.
        ``checkpoint_cu_starts[i+1] - checkpoint_cu_starts[i]`` is the
        number of checkpoints for sequence ``i`` (= ``seq_len_i //
        checkpoint_every_n_tokens``).  Required when
        ``checkpoint_every_n_tokens > 0``. The values must be monotonic and
        consistent with ``cu_seqlens``; this caller precondition is not checked
        at launch to avoid a device-to-host synchronization.
    checkpoint_every_n_tokens : int
        Store intermediate state every N tokens.  Must be a multiple of the
        chunk size (64).  ``0`` disables checkpointing (default).
    use_cp : Literal["auto"] | bool, optional:
        Whether to use context parallelism when low-parallelism heuristics
        match. SM100/SM103 uses the generated GDN CP-only four-stage
        implementation for structurally supported shapes. Other legal
        configurations retain the CuTe-DSL implementation.
        ``"auto"`` enables conservative routing, ``True`` requires CP support,
        and ``False`` disables CP. Default: ``"auto"``.
    state_indices : torch.Tensor, optional
        Int32 or int64 tensor of shape ``[num_seqs]``
        (SM90/SM100/SM103/SM120). When provided,
        ``initial_state`` and ``output_state`` are treated as a state pool whose
        first dimension is indexed by these slot ids rather than laid out in
        sequence order: sequence ``i`` reads its initial state from row
        ``state_indices[i]`` and writes its final state back to the same row
        (in place when ``output_state is initial_state``). This lets callers
        that keep a paged/indexed state pool avoid gathering the active rows
        into a packed buffer and scattering the result back. The pool may be
        any positive, non-overlapping rank-4 stride layout on SM100/SM103.
        ``None`` (default) keeps sequence-ordered row mapping without requiring
        the physical view itself to be contiguous.

        The ids **must be unique**: as with any indexed scatter, two sequences
        sharing a slot id would concurrently write the same pool row across
        work tiles, leaving that row's final state nondeterministic. Uniqueness
        is a caller precondition (not checked at launch, to avoid a per-call
        host sync); the caller's slot allocator is expected to guarantee it.
    _cp_chunk_len : int, optional
        Internal context-parallel chunk-length override used for testing and
        tuning. ``None`` lets the CP backend select the length automatically;
        an explicit value must be a multiple of 64.
    backend : {"auto", "flashinfer", "cake_gdn", "cudnn"}
        ``auto`` uses the same SM90/SM100/SM120 kernels and context-parallel
        routing as ``flashinfer``. Cake kernels require an explicit ``cake_gdn``
        request. Use ``backend="cake_gdn", use_cp=True`` for Cake CP on
        SM100/SM103; ``use_cp=False`` or ``"auto"`` retains Cake non-CP.
        Explicit Cake requests fail for unsupported inputs without falling
        back to another backend.
        ``cudnn`` runs cuDNN's fused SM100 linear-attention engine through
        :func:`flashinfer.cudnn.cudnn_chunk_gated_delta_rule`.
    max_seqlen : int, optional
        Safe upper bound on the maximum logical sequence length, no larger
        than ``total_seq_len``. CP kernels use this host-side hint to
        bound their per-sequence launch grids without reading ``cu_seqlens``
        back from the GPU. When omitted, CP uses ``total_seq_len``, which is
        correct for any batch; passing the exact maximum of a batched call
        lets CP launch smaller grids.

    Returns
    -------
    torch.Tensor or Tuple[torch.Tensor, torch.Tensor]
        When ``output_final_state=False``, the output tensor of shape
        ``[total_seq_len, num_o_heads, head_size]``.  Otherwise a tuple
        ``(output, final_state)`` where ``final_state`` has shape
        ``[num_seqs, num_sab_heads, head_size, head_size]`` — or, when
        ``state_indices`` is given, the state pool ``[N_pool, ...]`` itself
        (i.e. ``output_state``), whose rows named by ``state_indices`` now
        hold the updated final states.

    Notes
    -----
    - Supports GQA (``num_q_heads > num_k_heads = num_v_heads``) and GVA
      (``num_v_heads > num_q_heads = num_k_heads``).
    - The final state layout is ``[N, H, V, K]``.
    - Requires SM90 (Hopper) or SM100 (Blackwell) architecture. The SM100
      path requires ``head_size == 128``. On SM100/SM103, ``gdn_cp`` supports
      structurally legal equal-head, GQA, and GVA shapes on CUDA 12.8,
      CUDA 12.9, and CUDA 13.
    """
    if backend not in ("auto", "flashinfer", "cake_gdn", "cudnn"):
        raise ValueError(f"unsupported GDN backend: {backend!r}")
    if (
        backend == "cake_gdn"
        and use_cp is not True
        and (not _CAKE_GDN_AVAILABLE or _cake_gdn is None)
    ):
        raise RuntimeError("the source-only Cake GDN backend is not installed")
    if use_cp not in ("auto", True, False):
        raise ValueError(f'use_cp must be "auto", True, or False, got {use_cp!r}')
    if checkpoint_every_n_tokens < 0:
        raise ValueError(
            f"checkpoint_every_n_tokens must be non-negative, "
            f"got {checkpoint_every_n_tokens}"
        )
    if checkpoint_every_n_tokens > 0:
        if checkpoint_every_n_tokens % 64 != 0:
            raise ValueError(
                f"checkpoint_every_n_tokens must be a multiple of the chunk size (64), "
                f"got {checkpoint_every_n_tokens}"
            )
        if state_checkpoints is None or checkpoint_cu_starts is None:
            raise ValueError(
                "state_checkpoints and checkpoint_cu_starts must both be provided "
                "when checkpoint_every_n_tokens > 0"
            )
    if checkpoint_every_n_tokens == 0 and (
        state_checkpoints is not None or checkpoint_cu_starts is not None
    ):
        raise ValueError(
            "state_checkpoints and checkpoint_cu_starts must be None "
            "when checkpoint_every_n_tokens == 0"
        )

    assert cu_seqlens is not None, "cu_seqlens is required for varlen mode"
    if not is_integer_dtype(cu_seqlens.dtype):
        raise ValueError(
            f"cu_seqlens must have an integer dtype, got {cu_seqlens.dtype}"
        )

    num_seqs = cu_seqlens.size(0) - 1
    total_seq_len = q.size(0)
    if num_seqs <= 0:
        raise ValueError("cu_seqlens must contain at least two entries")
    # Without a hint, only the packed length is a bound that holds for
    # every batch; a smaller one leaves the tail of the longest sequence
    # unprocessed.
    cp_max_seqlen = max_seqlen if max_seqlen is not None else total_seq_len
    if type(cp_max_seqlen) is not int or cp_max_seqlen < 0:
        raise ValueError("max_seqlen must be a nonnegative integer")
    if total_seq_len and cp_max_seqlen == 0:
        raise ValueError("max_seqlen must be positive when q is nonempty")
    minimum_cp_max_seqlen = (total_seq_len + num_seqs - 1) // num_seqs
    if cp_max_seqlen < minimum_cp_max_seqlen:
        raise ValueError(
            "max_seqlen cannot be smaller than ceil(total_seq_len / num_seqs)"
        )
    if cp_max_seqlen > total_seq_len:
        raise ValueError("max_seqlen cannot exceed total_seq_len")
    num_q_heads = q.size(1)
    num_v_heads = v.size(1)
    head_size = q.size(2)
    num_o_heads = max(num_q_heads, num_v_heads)
    num_sab_heads = num_o_heads

    if backend == "cudnn":
        from .cudnn import cudnn_chunk_gated_delta_rule

        unsupported = [
            name
            for name, requested in (
                ("use_cp", use_cp is True or _cp_chunk_len is not None),
                ("checkpoint_every_n_tokens", checkpoint_every_n_tokens > 0),
                ("state_indices", state_indices is not None),
            )
            if requested
        ]
        if unsupported:
            raise NotImplementedError(
                'chunk_gated_delta_rule(backend="cudnn") does not support '
                + ", ".join(unsupported)
            )
        return cudnn_chunk_gated_delta_rule(
            q,
            k,
            v,
            g,
            beta,
            scale,
            initial_state=initial_state,
            output_final_state=output_final_state,
            cu_seqlens=cu_seqlens,
            use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
            output=output,
            output_state=output_state,
        )

    if checkpoint_every_n_tokens > 0:
        assert state_checkpoints is not None and checkpoint_cu_starts is not None
        if state_checkpoints.dtype not in _STATE_DTYPES:
            raise ValueError(
                "state_checkpoints must have dtype "
                f"{_format_dtype_list(_STATE_DTYPES)}, "
                f"got {state_checkpoints.dtype}"
            )
        if state_checkpoints.ndim != 4:
            raise ValueError(
                f"state_checkpoints must be 4D "
                f"[total_checkpoints, num_sab_heads, head_size, head_size], "
                f"got {state_checkpoints.ndim}D"
            )
        if not is_integer_dtype(checkpoint_cu_starts.dtype):
            raise ValueError(
                "checkpoint_cu_starts must have an integer dtype, "
                f"got {checkpoint_cu_starts.dtype}"
            )
        if checkpoint_cu_starts.ndim != 1:
            raise ValueError(
                f"checkpoint_cu_starts must be 1D [num_seqs + 1], "
                f"got {checkpoint_cu_starts.ndim}D"
            )
        if checkpoint_cu_starts.size(0) != num_seqs + 1:
            raise ValueError(
                f"checkpoint_cu_starts must have {num_seqs + 1} elements, "
                f"got {checkpoint_cu_starts.size(0)}"
            )
        expected_shape = (
            state_checkpoints.size(0),
            num_sab_heads,
            head_size,
            head_size,
        )
        if tuple(state_checkpoints.shape[1:]) != expected_shape[1:]:
            raise ValueError(
                f"state_checkpoints shape mismatch: expected "
                f"[*, {num_sab_heads}, {head_size}, {head_size}], "
                f"got {list(state_checkpoints.shape)}"
            )

    # Allocate output if not provided
    if output is None:
        output = torch.empty(
            (total_seq_len, num_o_heads, head_size),
            dtype=q.dtype,
            device=q.device,
        )

    device = q.device
    _scale = scale if scale is not None and scale != 0.0 else 1.0 / math.sqrt(head_size)

    _sm_count = get_device_sm_count(device)
    _cuda_version_parts = torch.version.cuda.split(".") if torch.version.cuda else []
    _cuda_version = (
        (int(_cuda_version_parts[0]), int(_cuda_version_parts[1]))
        if len(_cuda_version_parts) >= 2
        else (0, 0)
    )
    _cuda_major = _cuda_version[0]
    _device_capability = get_compute_capability(device)
    _arch_major = _device_capability[0]
    _device_name = get_device_name(device)
    cp_heuristic_matches = _arch_major in (9, 10, 12) and should_use_cp_host(
        num_seqs * num_sab_heads,
        _sm_count,
        _device_name,
        device_capability=_device_capability,
    )
    will_use_cp = use_cp is True or (
        backend != "cake_gdn" and use_cp == "auto" and cp_heuristic_matches
    )
    use_gdn_cp_backend = bool(
        backend == "cake_gdn"
        and will_use_cp
        and _device_capability in ((10, 0), (10, 3))
        and _use_gdn_cp_sm100(
            initial_state=initial_state,
            output_state=output_state,
            checkpoint_every_n_tokens=checkpoint_every_n_tokens,
            state_checkpoints=state_checkpoints,
            checkpoint_cu_starts=checkpoint_cu_starts,
            cp_chunk_len=_cp_chunk_len,
        )
        and _is_gdn_cp_sm100_supported_shape(q, k, v)
    )
    if backend == "cake_gdn" and will_use_cp and not use_gdn_cp_backend:
        raise ValueError(
            "Cake GDN CP requires SM100/SM103 and supported head, state and "
            "checkpoint configurations"
        )
    if state_indices is not None:
        if not is_integer_dtype(state_indices.dtype):
            raise ValueError(
                f"state_indices must have an integer dtype, got {state_indices.dtype}"
            )
        if state_indices.shape != (num_seqs,):
            raise ValueError(
                f"state_indices must have shape {(num_seqs,)}, "
                f"got {tuple(state_indices.shape)}"
            )
        # Reject unsupported dispatch paths rather than silently reading/writing
        # the state in packed, sequence-ordered layout.
        if _arch_major not in (9, 10, 12):
            raise NotImplementedError(
                "state_indices is only supported on the SM90/SM100/SM103/SM120 GDN "
                f"prefill kernels; got compute-capability major {_arch_major}, "
                f"use_cp={use_cp!r}."
            )
        # The kernel writes each final state to output_state[state_indices[i]],
        # so a compact [num_seqs, ...] auto-allocation would be indexed out of
        # bounds by arbitrary pool slot ids. Require the caller to pass the pool.
        if output_final_state and output_state is None:
            raise ValueError(
                "state_indices requires an explicit output_state pool sized like "
                "the state pool ([N_pool, H, V, K]); refusing to auto-allocate a "
                "compact [num_seqs, ...] tensor that would be indexed out of bounds."
            )
    if (
        use_qk_l2norm_in_kernel
        and _arch_major in (9, 10, 12)
        and (_arch_major != 10 or _cuda_major >= 13)
        and is_cute_dsl_arch_supported(*_device_capability)
    ):
        # The chunked backends consume caller-normalized operands. Honor the
        # public flag before dispatch; unnormalized keys can make the delta
        # recurrence expansive and produce nonfinite outputs. Unsupported
        # configurations must reach the backend checks without compiling here.
        from .gdn_kernels.qk_l2norm import normalize_qk

        q, k = normalize_qk(q, k)
        use_qk_l2norm_in_kernel = False

    if will_use_cp:
        cp_rejection_reason = _cp_delta_rule_rejection_reason(
            arch_major=_arch_major,
            use_gdn_cp_backend=use_gdn_cp_backend,
            cuda_version=_cuda_version,
            q=q,
            k=k,
            v=v,
            g=g,
            beta=beta,
            output=output,
            initial_state=initial_state,
            output_state=output_state,
            checkpoint_every_n_tokens=checkpoint_every_n_tokens,
            state_checkpoints=state_checkpoints,
            checkpoint_cu_starts=checkpoint_cu_starts,
            state_indices=state_indices,
            cp_chunk_len=_cp_chunk_len,
        )
        if cp_rejection_reason is not None:
            if use_cp is True:
                raise ValueError(cp_rejection_reason)
            warnings.warn(
                f"CP delta rule heuristic matched but CP dispatch is unavailable: {cp_rejection_reason}; "
                "falling back to non-CP delta rule.",
                RuntimeWarning,
                stacklevel=2,
            )
        else:
            if output_final_state and output_state is None:
                output_state = torch.empty(
                    (num_seqs, num_sab_heads, head_size, head_size),
                    dtype=torch.float32,
                    device=device,
                )
            if use_gdn_cp_backend:
                gdn_cp_backend = cast(
                    Callable[..., None], _chunk_gated_delta_rule_gdn_cp_sm100
                )
                gdn_cp_backend(
                    output,
                    output_state,
                    q,
                    k,
                    v,
                    g,
                    beta,
                    cu_seqlens,
                    _scale,
                    initial_state=initial_state,
                    state_indices=state_indices,
                    state_checkpoints=state_checkpoints,
                    checkpoint_cu_starts=checkpoint_cu_starts,
                    checkpoint_every_n_tokens=checkpoint_every_n_tokens,
                    cp_chunk_len=_cp_chunk_len,
                    max_seqlen=cp_max_seqlen,
                    output_final_state=output_final_state,
                    use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
                )
                if output_final_state:
                    return output, output_state
                return output
            _g = (
                g
                if g is not None
                else torch.ones(
                    total_seq_len, num_sab_heads, dtype=torch.float32, device=device
                )
            )
            _beta = (
                beta
                if beta is not None
                else torch.ones(
                    total_seq_len, num_sab_heads, dtype=torch.float32, device=device
                )
            )
            cp_delta_rule_dsl = cast(
                Callable[..., None],
                {
                    9: cp_delta_rule_dsl_sm90,
                    10: cp_delta_rule_dsl_sm100,
                    12: cp_delta_rule_dsl_sm120,
                }[_arch_major],
            )
            state_indices_kwargs = (
                {"state_indices": state_indices} if state_indices is not None else {}
            )
            checkpoint_kwargs = (
                {
                    "state_checkpoints": state_checkpoints,
                    "checkpoint_cu_starts": checkpoint_cu_starts,
                    "checkpoint_every_n_tokens": checkpoint_every_n_tokens,
                }
                if _arch_major in (9, 10, 12)
                else {}
            )
            cp_delta_rule_dsl(
                output,
                output_state,
                q,
                k,
                v,
                _g,
                _beta,
                cu_seqlens,
                _scale,
                initial_state=initial_state,
                max_seqlen=cp_max_seqlen,
                cp_chunk_len=_cp_chunk_len,
                **state_indices_kwargs,
                **checkpoint_kwargs,
            )
            if output_final_state:
                return output, output_state
            return output
    # Cake GDN specializations require an explicit backend request.
    # The explicit request is dispatched below; automatic dispatch uses
    # the architecture-specific paths.
    if backend == "cake_gdn":
        return _run_cake_gdn_prefill(
            q=q,
            k=k,
            v=v,
            g=g,
            beta=beta,
            scale=_scale,
            initial_state=initial_state,
            output_final_state=output_final_state,
            cu_seqlens=cu_seqlens,
            use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
            output=output,
            output_state=output_state,
            state_checkpoints=state_checkpoints,
            checkpoint_cu_starts=checkpoint_cu_starts,
            checkpoint_every_n_tokens=checkpoint_every_n_tokens,
            state_indices=state_indices,
        )

    if _arch_major == 10:
        if _cuda_major < 13:
            raise NotImplementedError(
                "Blackwell GDN prefill is only supported on CUDA 13+"
            )
        if chunk_gated_delta_rule_sm100 is None:
            raise NotImplementedError("Blackwell GDN prefill kernel is unavailable")

        # Blackwell SM100 and SM103 path (CuTe DSL kernel)
        assert head_size == 128, (
            f"Blackwell GDN prefill requires head_size=128, got {head_size}"
        )

        # Allocate output_state only when needed
        if not output_final_state:
            output_state = None
        elif output_state is None:
            output_state = torch.empty(
                (num_seqs, num_sab_heads, head_size, head_size),
                dtype=torch.float32,
                device=device,
            )

        _g = (
            g
            if g is not None
            else torch.ones(
                total_seq_len, num_sab_heads, dtype=torch.float32, device=device
            )
        )
        _beta = (
            beta
            if beta is not None
            else torch.ones(
                total_seq_len, num_sab_heads, dtype=torch.float32, device=device
            )
        )

        chunk_gated_delta_rule_sm100(
            q,
            k,
            v,
            _g,
            _beta,
            output,
            cu_seqlens,
            initial_state,
            output_state,
            _scale,
            checkpoint_every_n_tokens=checkpoint_every_n_tokens,
            cu_checkpoints=checkpoint_cu_starts,
            output_checkpoints=state_checkpoints,
            state_indices=state_indices,
        )
    elif _arch_major == 12:
        # SM120 Blackwell path (CuTe DSL kernel)
        if chunk_gated_delta_rule_sm120 is None:
            raise NotImplementedError("SM120 GDN prefill DSL kernel is unavailable")
        if output_state is None:
            output_state_shape = (
                initial_state.shape
                if state_indices is not None and initial_state is not None
                else (num_seqs, num_sab_heads, head_size, head_size)
            )
            output_state = torch.empty(
                output_state_shape, dtype=torch.float32, device=device
            )
        chunk_gated_delta_rule_sm120(
            output,
            output_state,
            q,
            k,
            v,
            initial_state,
            g,
            beta,
            cu_seqlens,
            _scale,
            state_checkpoints,
            checkpoint_cu_starts,
            checkpoint_every_n_tokens,
            state_indices=state_indices,
        )
    elif _arch_major == 9:
        # SM90 Hopper path (CuTe DSL kernel)
        if chunk_gated_delta_rule_sm90 is None:
            raise NotImplementedError("SM90 GDN prefill DSL kernel is unavailable")

        if output_state is None:
            output_state = torch.empty(
                (num_seqs, num_sab_heads, head_size, head_size),
                dtype=torch.float32,
                device=device,
            )

        chunk_gated_delta_rule_sm90(
            output,
            output_state,
            q,
            k,
            v,
            initial_state,
            g,
            beta,
            cu_seqlens,
            _scale,
            state_checkpoints,
            checkpoint_cu_starts,
            checkpoint_every_n_tokens,
            state_indices=state_indices,
        )
    else:
        raise NotImplementedError("GDN prefill DSL kernel is unavailable")

    if output_final_state:
        return output, output_state
    else:
        return output
'''},
    {"op": "create", "file": "fla-prefill/prefill_kernels/flashinfer_gdn/gdn_kernels/__init__.py", "content": r'''# Ported from flashinfer/gdn_kernels/__init__.py
#
# Verbatim except for package-relative import paths.
"""
GDN (Gated Delta Rule) Kernels - CuTe DSL Implementations
=========================================================

This module provides CuTe-DSL implementations of GDN kernels.

The prefill API layer is in ../gdn_prefill.py. This submodule
provides CuTe DSL kernel implementations for specific use cases.

Exported Kernels:
- gated_delta_rule: BF16 hidden state decode kernel (T=1)
- gated_delta_rule_mtp: BF16 hidden state MTP kernel (T>=1)
- gated_delta_rule_bf16state_cooprow: backward compat alias for gated_delta_rule
- gated_delta_rule_bf16state_cooprow_mtp: backward compat alias for gated_delta_rule_mtp
- run_pretranspose_decode: Pretranspose (V-major) decode kernel
- run_nontranspose_decode: Nontranspose (K-major) decode kernel
- run_mtp_decode: Multi-token processing decode kernel
- get_mtp_config, get_tile_v_mtp, get_vec_size_mtp: MTP hyperparameter helpers
- gated_delta_rule_mtp_ucache: u/d-cache spec-decode verify kernel (ring append,
  read-only state; legacy 16-deep flat ring)
- gated_delta_rule_mtp_ucache_flush: fused verify+flush ucache kernel (32-slot
  rotating ring; folds the window into the checkpoint state)
"""

try:
    from .gdn_decode_bf16_state import (
        gated_delta_rule,
        gated_delta_rule_mtp,
        gated_delta_rule_bf16state_cooprow,  # backward compat alias
        gated_delta_rule_bf16state_cooprow_mtp,  # backward compat alias
    )

    _has_cute_dsl = True
except (ImportError, RuntimeError):
    _has_cute_dsl = False
    gated_delta_rule = None  # type: ignore
    gated_delta_rule_mtp = None  # type: ignore
    gated_delta_rule_bf16state_cooprow = None  # type: ignore
    gated_delta_rule_bf16state_cooprow_mtp = None  # type: ignore

# Bank-conflict-eliminated, no-prepack, OUTPUT-ONLY BF16-state MTP decode (v18).
# Alternative implementation of the bf16_state MTP kernel for the output-only
# (frozen-state) case; consumes H0 in its natural (pool, HV, V, K) bf16 layout.
try:
    from .gdn_decode_bf16_wy_output_only import (
        gated_delta_rule_mtp as gated_delta_rule_mtp_wy_output_only,
    )

    _GDN_DECODE_BF16_WY_OUTPUT_ONLY_AVAILABLE = True
except (ImportError, RuntimeError):
    _GDN_DECODE_BF16_WY_OUTPUT_ONLY_AVAILABLE = False
    gated_delta_rule_mtp_wy_output_only = None  # type: ignore

# ReplaySSM u/d-cache spec-decode kernels. NOTE: the two ring formats are NOT
# compatible — verify-only uses the legacy 16-deep flat ring (no cache_base),
# the flush kernel a 32-slot rotating ring. Storage dtypes for the flush kernel
# are chosen at import time via GDN_UCACHE_{IO,STATE,RING}_DTYPE.
try:
    from .gdn_decode_bf16_wy_ucache import gated_delta_rule_mtp_ucache
except (ImportError, RuntimeError):
    gated_delta_rule_mtp_ucache = None  # type: ignore

try:
    from .gdn_decode_bf16_wy_ucache_flush import gated_delta_rule_mtp_ucache_flush
except (ImportError, RuntimeError):
    gated_delta_rule_mtp_ucache_flush = None  # type: ignore

try:
    from .gdn_decode_pretranspose import run_pretranspose_decode
except (ImportError, RuntimeError):
    run_pretranspose_decode = None  # type: ignore

try:
    from .gdn_decode_nontranspose import run_nontranspose_decode
except (ImportError, RuntimeError):
    run_nontranspose_decode = None  # type: ignore

try:
    from .gdn_decode_mtp import (
        run_mtp_decode,
        get_tile_v_mtp,
        get_vec_size_mtp,
        get_mtp_config,
    )
except (ImportError, RuntimeError):
    run_mtp_decode = None  # type: ignore
    get_tile_v_mtp = None  # type: ignore
    get_vec_size_mtp = None  # type: ignore
    get_mtp_config = None  # type: ignore

try:
    from .blackwell import (
        _chunk_gated_delta_rule_gdn_cp_sm100,
        chunk_gated_delta_rule_sm100,
        cp_delta_rule_dsl_sm100,
    )
except (ImportError, RuntimeError):
    _chunk_gated_delta_rule_gdn_cp_sm100 = None  # type: ignore
    chunk_gated_delta_rule_sm100 = None  # type: ignore
    cp_delta_rule_dsl_sm100 = None  # type: ignore

try:
    from .delta_rule_dsl import (
        chunk_gated_delta_rule_sm90,
        chunk_gated_delta_rule_sm120,
        cp_delta_rule_dsl_sm90,
        cp_delta_rule_dsl_sm120,
    )
except (ImportError, RuntimeError):
    chunk_gated_delta_rule_sm90 = None  # type: ignore
    chunk_gated_delta_rule_sm120 = None  # type: ignore
    cp_delta_rule_dsl_sm90 = None  # type: ignore
    cp_delta_rule_dsl_sm120 = None  # type: ignore

__all__ = [
    "gated_delta_rule",
    "gated_delta_rule_mtp",
    "gated_delta_rule_mtp_ucache",
    "gated_delta_rule_mtp_ucache_flush",
    "gated_delta_rule_mtp_wy_output_only",
    "gated_delta_rule_bf16state_cooprow",
    "gated_delta_rule_bf16state_cooprow_mtp",
    "run_pretranspose_decode",
    "run_nontranspose_decode",
    "run_mtp_decode",
    "get_tile_v_mtp",
    "get_vec_size_mtp",
    "get_mtp_config",
    "chunk_gated_delta_rule_sm90",
    "chunk_gated_delta_rule_sm100",
    "chunk_gated_delta_rule_sm120",
    "cp_delta_rule_dsl_sm90",
    "cp_delta_rule_dsl_sm100",
    "cp_delta_rule_dsl_sm120",
]
'''},
    {"op": "create", "file": "fla-prefill/prefill_kernels/flashinfer_gdn/cute_dsl/availability.py", "content": r'''# Ported from flashinfer/cute_dsl/availability.py
#
# Verbatim except for package-relative import paths.
"""
Copyright (c) 2026 by FlashInfer team.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

  http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
"""

"""Availability probes for the optional CuTe DSL stack.

These probes answer "is the CuTe DSL installed, and can it target this
device?" so callers can dispatch to a CuTe-DSL backend or fall back to a
plain-CUDA one. They must therefore be importable *without* the DSL: this
module imports nothing from ``cutlass`` at module scope, and the few
functions that need the DSL's own metadata import it lazily inside a
``try``. Keep it that way -- a top-level ``import cutlass`` here would make
the guard depend on the thing it guards, and ``import flashinfer`` would
hard-require ``nvidia-cutlass-dsl`` again.

``flashinfer.cute_dsl.utils`` re-exports everything defined here for
backwards compatibility, but that module *does* require the DSL. Import
from this module on any path that runs before the DSL is known present.
"""

import functools
import importlib.util
import os
from typing import Optional

__all__ = [
    "is_cute_dsl_available",
    "is_rubin_cute_dsl_available",
    "is_cute_dsl_experimental_available",
    "is_cute_dsl_arch_supported",
    "cute_dsl_compile_arch",
    "require_cute_dsl_arch",
]


def is_cute_dsl_available() -> bool:
    r"""Return ``True`` when the optional CuTe DSL stack is importable.

    Probes for ``cutlass`` and ``cutlass.cute`` via :func:`importlib.util.find_spec`.
    Used by higher-level wrappers to decide whether to dispatch to a CuTe-DSL
    backend (e.g. :func:`flashinfer.quantization.mxfp4_quantize`,
    :class:`flashinfer.cute_dsl.attention.wrappers.BatchDecodeCuteDSLWrapper`)
    or fall back to a plain-CUDA implementation.

    Returns
    -------
    bool
        ``True`` if both ``cutlass`` and ``cutlass.cute`` are importable in the
        current Python environment.
    """
    return (
        importlib.util.find_spec("cutlass") is not None
        and importlib.util.find_spec("cutlass.cute") is not None
    )


@functools.cache
def is_rubin_cute_dsl_available() -> bool:
    r"""Return ``True`` when the installed CuTe DSL exposes the Rubin (SM107) API.

    The SM107 kernels are built on ``cutlass.utils.rubin_helpers``, which is only
    present from CuTe DSL 4.8 onwards. FlashInfer continues to support older DSL
    releases, so those kernels are imported lazily and this probe decides whether
    they are offered at all: on an older DSL the rest of the package still works
    and only the SM107 CuTe DSL paths are unavailable.

    Returns
    -------
    bool
        ``True`` if ``cutlass.utils.rubin_helpers`` is importable.
    """
    return (
        is_cute_dsl_available()
        and importlib.util.find_spec("cutlass.utils.rubin_helpers") is not None
    )


@functools.cache
def is_cute_dsl_experimental_available() -> bool:
    r"""Return ``True`` when the installed CuTe DSL exposes ``cutlass.experimental``.

    The namespace landed in CuTe DSL 4.7, while FlashInfer's dependency floor is
    4.6.2, so kernels built on it probe before importing and an older DSL loses
    only those kernels.

    Returns
    -------
    bool
        ``True`` if ``cutlass.experimental`` is importable.
    """
    return (
        is_cute_dsl_available()
        and importlib.util.find_spec("cutlass.experimental") is not None
    )


@functools.cache
def is_cute_dsl_arch_supported(
    major: int, minor: int, native_only: bool = False
) -> bool:
    r"""Return ``True`` when the installed CuTe DSL can target compute
    capability ``(major, minor)``.

    :func:`is_cute_dsl_available` only checks that the package is importable;
    the installed DSL may still lack the *device's* architecture (its
    ``cutlass.base_dsl.arch.Arch`` enum resolves names like ``sm_107a`` and
    raises ``KeyError`` for unknown members — e.g. a DSL release that
    predates the device). Dispatchers must consult this before selecting a
    CuTe-DSL backend so unsupported devices get a clean fallback/skip instead
    of a ``KeyError`` from deep inside kernel compilation.

    When the device's own architecture is missing but the DSL has the
    family-conditional target for its major line (e.g. ``sm_100f`` for an
    sm_107 device), kernels restricted to family-portable features still
    compile and run correctly; this probe then pins the DSL's default target
    via the ``CUTE_DSL_ARCH`` environment variable and reports the arch
    supported. Pass ``native_only=True`` for kernels that require
    architecture-specific instructions (e.g. block-scaled ``tcgen05.mma``
    kinds, which the DSL only accepts for ``sm_100a``/``sm_103a`` targets).
    """
    if not is_cute_dsl_available():
        return False
    try:
        from cutlass.base_dsl.arch import Arch

        for name in (f"sm_{major}{minor}a", f"sm_{major}{minor}"):
            try:
                Arch[name]
                return True
            except KeyError:
                continue
        if native_only:
            return False
        family = _family_fallback_arch(major, minor)
        if family is not None:
            # The device's native arch is absent, but the DSL has the
            # family-conditional target (e.g. ``sm_100f`` for an sm_107
            # device); family-portable kernels compile and run correctly
            # when the DSL targets it. Ground truth is the target the DSL
            # captured at first ``cutlass`` import (from ``CUTE_DSL_ARCH``),
            # not ``os.environ`` now: an env var set after that import does
            # not retarget the DSL, so checking the environment here would
            # report supported while ``cute.compile`` still fails.
            target = _dsl_captured_arch()
            if target is None:
                # Internal API unavailable: fall back to the env-var proxy.
                target = os.environ.get("CUTE_DSL_ARCH", "")
            if target.replace("_", "").lower() == family.replace("_", "").lower():
                return True
        return False
    except Exception:
        # Arch module layout changed or import failed: fall back to
        # "package available" semantics rather than disabling the backend.
        return True


def _family_fallback_arch(major: int, minor: int) -> Optional[str]:
    r"""Return the DSL's family-conditional target covering ``(major,
    minor)`` (e.g. ``"sm_100f"`` for an sm_107 device), or ``None``."""
    try:
        from cutlass.base_dsl.arch import Arch

        name = f"sm_{major}0f"
        Arch[name]
        return name
    except Exception:
        return None


def _dsl_captured_arch() -> Optional[str]:
    r"""Return the compile target the DSL captured when ``cutlass`` was first
    imported (e.g. ``"sm_100f"`` when ``CUTE_DSL_ARCH`` was exported before
    the process started), or ``None`` if the internal API is unavailable."""
    try:
        from cutlass.cutlass_dsl import CuTeDSL

        return str(CuTeDSL._get_dsl().envar.arch)
    except Exception:
        return None


def cute_dsl_compile_arch(major: int, minor: int) -> str:
    r"""Return the arch name to pass to ``cute.GPUArch`` for a device.

    Prefers the device's own arch (e.g. ``sm_107a``). When the installed DSL
    predates the device but is targeting the family-conditional arch because
    the user exported ``CUTE_DSL_ARCH=sm_100f``, returns that instead --
    handing it ``sm_107a`` would raise ``KeyError`` from inside the DSL's
    ``Arch`` enum, which is the failure this exists to prevent.

    Raises :class:`NotImplementedError` when neither is available, so callers
    fail with an actionable message instead of a bare ``KeyError``.
    """
    from cutlass.base_dsl.arch import Arch

    for name in (f"sm_{major}{minor}a", f"sm_{major}{minor}"):
        try:
            Arch[name]
            return name
        except KeyError:
            continue
    # Native arch absent. is_cute_dsl_arch_supported returns True here only
    # when the DSL is already targeting the family arch, which is exactly when
    # compiling for it is valid.
    if is_cute_dsl_arch_supported(major, minor):
        family = _family_fallback_arch(major, minor)
        if family is not None:
            return family
    raise NotImplementedError(
        f"the installed CuTe DSL cannot target sm_{major}{minor}; export "
        f"CUTE_DSL_ARCH=sm_{major}0f before starting the process to build "
        f"family-portable kernels on this device"
    )


def require_cute_dsl_arch(device, native_only: bool = False) -> None:
    r"""Raise :class:`NotImplementedError` when the installed CuTe DSL cannot
    target ``device``'s architecture (see :func:`is_cute_dsl_arch_supported`)."""
    import torch

    major, minor = torch.cuda.get_device_capability(device)
    if not is_cute_dsl_arch_supported(major, minor, native_only=native_only):
        hint = ""
        if not native_only:
            family = _family_fallback_arch(major, minor)
            if family is not None:
                hint = (
                    f"; family-portable CuTe-DSL kernels can run on this device "
                    f"when CUTE_DSL_ARCH={family} is exported in the environment "
                    f"before the process starts (see the release notes)"
                )
        raise NotImplementedError(
            f"the installed CuTe DSL does not support sm_{major}{minor} on this device{hint}"
        )
'''},
    {"op": "create", "file": "fla-prefill/prefill_kernels/flashinfer_gdn/gdn_kernels/delta_rule_dsl/__init__.py", "content": r'''# Ported from flashinfer/gdn_kernels/delta_rule_dsl/__init__.py
#
# Verbatim except for package-relative import paths.
try:
    from .delta_rule_sm90 import (
        delta_rule_prefill_dsl_sm90 as chunk_gated_delta_rule_sm90,
    )
except ImportError:
    chunk_gated_delta_rule_sm90 = None  # type: ignore

try:
    from .delta_rule_sm120 import delta_rule_prefill_dsl as chunk_gated_delta_rule_sm120
except (ImportError, RuntimeError):
    chunk_gated_delta_rule_sm120 = None  # type: ignore

try:
    from .delta_rule_cp_sm90 import cp_delta_rule_dsl_sm90
except (ImportError, RuntimeError):
    cp_delta_rule_dsl_sm90 = None  # type: ignore

try:
    from .delta_rule_cp_sm120 import cp_delta_rule_dsl_sm120
except (ImportError, RuntimeError):
    cp_delta_rule_dsl_sm120 = None  # type: ignore

__all__ = [
    "chunk_gated_delta_rule_sm90",
    "chunk_gated_delta_rule_sm120",
    "cp_delta_rule_dsl_sm90",
    "cp_delta_rule_dsl_sm120",
]
'''},
    {"op": "create", "file": "fla-prefill/prefill_kernels/flashinfer_gdn/gdn_kernels/delta_rule_dsl/alpha.py", "content": r'''# Ported from flashinfer/gdn_kernels/delta_rule_dsl/alpha.py
#
# Verbatim except for package-relative import paths.
import cutlass
import cutlass.cute as cute


# ─── AlphaProcessor ──────────────────────────────────────────────────────────
# Translates FlatMainloopTmaWarpSpecializedDeltaRule::AlphaProcessor.


class AlphaProcessor:
    CUMSUM_LOG = 0
    CUMPROD = 1
    CUMPROD_SCALE = 2
    CUMPROD_END_RCP = 2
    CUMPROD_NEG_END_RCP = 2
    NUM_CHANNELS = 3

    @cute.jit
    def run(
        self,
        vecs: cute.Tensor,
        scale: cutlass.Float32,
        channel2_neg_end_rcp: cutlass.Constexpr = False,
        channel2_end_rcp: cutlass.Constexpr = False,
    ):
        WARP_SIZE = 32
        blk_q = cute.size(vecs.shape[0])
        num_iters = blk_q // WARP_SIZE

        lane_id = cute.arch.lane_idx()

        # vecs shape (blk_q, NUM_CHANNELS) col-major.
        vecs_32 = cute.flat_divide(vecs, (WARP_SIZE,))

        frag = cute.make_rmem_tensor(num_iters, cutlass.Float32)
        for i in cutlass.range_constexpr(num_iters):
            raw = cutlass.Float32(vecs_32[lane_id, i, AlphaProcessor.CUMSUM_LOG])
            frag[i] = cute.math.log2(raw + cutlass.Float32(1e-10), fastmath=True)

        for log_off in cutlass.range_constexpr(5):  # offsets 1, 2, 4, 8, 16
            off = 1 << log_off
            for i in cutlass.range_constexpr(num_iters):
                v = cute.arch.shuffle_sync_up(frag[i], off, mask_and_clamp=0)
                if lane_id >= off:
                    frag[i] = frag[i] + v

        for i in cutlass.range_constexpr(1, num_iters):
            carry = cute.arch.shuffle_sync(frag[i - 1], 31)
            frag[i] = frag[i] + carry

        if cutlass.const_expr(channel2_neg_end_rcp or channel2_end_rcp):
            end_log = cute.arch.shuffle_sync(frag[num_iters - 1], 31)
        for i in cutlass.range_constexpr(num_iters):
            vecs_32[lane_id, i, AlphaProcessor.CUMSUM_LOG] = frag[i]
            cumprod = cute.math.exp2(frag[i], fastmath=True)
            vecs_32[lane_id, i, AlphaProcessor.CUMPROD] = cumprod
            if cutlass.const_expr(channel2_neg_end_rcp):
                vecs_32[
                    lane_id, i, AlphaProcessor.CUMPROD_NEG_END_RCP
                ] = -cute.math.exp2(end_log - frag[i], fastmath=True)
            elif cutlass.const_expr(channel2_end_rcp):
                vecs_32[lane_id, i, AlphaProcessor.CUMPROD_END_RCP] = cute.math.exp2(
                    end_log - frag[i], fastmath=True
                )
            else:
                vecs_32[lane_id, i, AlphaProcessor.CUMPROD_SCALE] = cumprod * scale
'''},
    {"op": "create", "file": "fla-prefill/prefill_kernels/flashinfer_gdn/gdn_kernels/delta_rule_dsl/collective_inverse_hmma.py", "content": r'''# Ported from flashinfer/gdn_kernels/delta_rule_dsl/collective_inverse_hmma.py
#
# Verbatim except for package-relative import paths.
import cutlass
import cutlass.cute as cute
from cutlass.cute.nvgpu import warp
from .helpers import SM80, select_tensor_10


# ─── CollectiveInverse ───────────────────────────────────────────────────────
# Translates flat::collective::CollectiveInverse<Element, GarbageFilledDiagonal,
# GarbageFilledUpperTriangular>.
# Inverts a 64×64 lower-triangular smem matrix in-place (I + lower_tril(K)).
# Warp group: 128 threads (4 warps). Layout of sT: (64,64) col-major.


class CollectiveInverse:
    def __init__(
        self,
        garbage_filled_diagonal: bool = True,
        garbage_filled_upper_triangular: bool = False,
    ):
        self.garbage_filled_diagonal = garbage_filled_diagonal
        self.garbage_filled_upper_triangular = garbage_filled_upper_triangular

    # ── Level 1: NxN Gauss elimination on diagonal blocks ───────────────────────

    @cute.jit
    def compute_diagonal_inverse_NxN(
        self,
        mat: cute.Tensor,
        tid_in_group: cutlass.Int32,
        N: cutlass.Constexpr,
    ):
        """Invert one NxN lower-triangular block in-place.
        N threads participate; each owns its own row."""
        MASK_N = (N - 1) | ((32 - N) << 8)

        # Match C++ CollectiveInverse: vectorize the row load/store. Scalar U16
        # indexing here creates excessive shared-memory wavefronts on the KK buffer.
        row = cute.make_rmem_tensor(N, cutlass.Float16)
        cute.autovec_copy(mat[tid_in_group, None], row)

        # Apply I + lower_tril masking in fp32.
        frag = cute.make_rmem_tensor(N, cutlass.Float32)
        for j in cutlass.range_constexpr(N):
            raw = cutlass.Float32(row[j])
            if cutlass.const_expr(
                self.garbage_filled_diagonal or self.garbage_filled_upper_triangular
            ):
                if tid_in_group == cutlass.Int32(j):
                    frag[j] = cutlass.Float32(1.0)
                elif tid_in_group < cutlass.Int32(j):
                    frag[j] = cutlass.Float32(0.0)
                else:
                    frag[j] = raw
            else:
                frag[j] = raw

        # Gaussian elimination: row-reduce to produce inv(I + lower_tril(K))
        for src_row in cutlass.range_constexpr(N - 1):
            row_scale = -frag[src_row]
            for i in cutlass.range_constexpr(src_row):
                src_val = cute.arch.shuffle_sync(
                    frag[i], cutlass.Int32(src_row), mask_and_clamp=MASK_N
                )
                if tid_in_group > cutlass.Int32(src_row):
                    frag[i] = frag[i] + row_scale * src_val
            if tid_in_group > cutlass.Int32(src_row):
                frag[src_row] = row_scale

        row_out = cute.make_rmem_tensor(N, cutlass.Float16)
        for j in cutlass.range_constexpr(N):
            row_out[j] = cutlass.Float16(frag[j])
        cute.autovec_copy(row_out, mat[tid_in_group, None])

    # ── Level 2: 8×8 blocks → 16×16 blockwise inverse ───────────────────────────
    # Translates blockwise_diagonal_inversed_8x8_to_16x16 (col-major path).
    # Called by all 32 threads of one warp.
    # mat: (16, 16) smem slice (one 16×16 diagonal block).

    @cute.jit
    def blockwise_8x8_to_16x16(self, mat: cute.Tensor):
        lane_id = cute.arch.lane_idx()

        tiled_mma = cute.make_tiled_mma(
            warp.MmaF16BF16Op(cutlass.Float16, cutlass.Float32, (16, 8, 8)),
            (1, 1, 1),
            permutation_mnk=(16, 8, 8),
        )

        mat_2x2 = cute.flat_divide(mat, (8, 8))
        sDinv = mat_2x2[None, None, 1, 1]
        sC = select_tensor_10(mat_2x2[None, None, 1, 0])
        sAinv = select_tensor_10(mat_2x2[None, None, 0, 0])
        sO = mat_2x2[None, None, 1, 0]

        # Broadcast sDinv (8,8) → (16,8) by stride-0 on the extra M dimension
        sDinv_bcast = cute.make_tensor(
            sDinv.iterator,
            cute.make_layout(
                ((cute.size(sDinv, mode=[0]), 2), cute.size(sDinv, mode=[1])),
                stride=((sDinv.layout.stride[0], 0), sDinv.layout.stride[1]),
            ),
        )
        sO_bcast = cute.make_tensor(
            sO.iterator,
            cute.make_layout(
                ((cute.size(sO, mode=[0]), 2), cute.size(sO, mode=[1])),
                stride=((sO.layout.stride[0], 0), sO.layout.stride[1]),
            ),
        )

        thr_mma = tiled_mma.get_slice(lane_id)
        tOrDinv = thr_mma.make_fragment_A(thr_mma.partition_A(sDinv_bcast))
        tOrC = thr_mma.make_fragment_B(thr_mma.partition_B(sC))
        tOrAinv = thr_mma.make_fragment_B(thr_mma.partition_B(sAinv))
        tDCrDC = cute.make_rmem_tensor(
            thr_mma.partition_shape_C((16, 8)), cutlass.Float32
        )
        tOrO = cute.make_rmem_tensor(
            thr_mma.partition_shape_C((16, 8)), cutlass.Float32
        )

        # Row-major copy atoms: A→LdMatrix_N, B→LdMatrix_T, C→StMatrix_N
        dinv_atom = cute.make_copy_atom(
            warp.LdMatrix8x8x16bOp(transpose=False, num_matrices=1), cutlass.Float16
        )
        b_atom = cute.make_copy_atom(
            warp.LdMatrix8x8x16bOp(transpose=True, num_matrices=1), cutlass.Float16
        )
        o_atom = cute.make_copy_atom(
            warp.StMatrix8x8x16bOp(transpose=False, num_matrices=1), cutlass.Float16
        )

        D_tiled_copy = cute.make_tiled_copy_A(dinv_atom, tiled_mma)
        C_tiled_copy = cute.make_tiled_copy_B(b_atom, tiled_mma)
        A_tiled_copy = cute.make_tiled_copy_B(b_atom, tiled_mma)
        O_tiled_copy = cute.make_tiled_copy_C(o_atom, tiled_mma)

        D_thr_copy = D_tiled_copy.get_slice(lane_id)
        C_thr_copy = C_tiled_copy.get_slice(lane_id)
        A_thr_copy = A_tiled_copy.get_slice(lane_id)
        O_thr_copy = O_tiled_copy.get_slice(lane_id)

        tOsDinv = D_thr_copy.partition_S(sDinv_bcast)
        tOrDinv_cv = D_thr_copy.retile(tOrDinv)
        tOsC = C_thr_copy.partition_S(sC)
        tOrC_cv = C_thr_copy.retile(tOrC)
        tOsAinv = A_thr_copy.partition_S(sAinv)
        tOrAinv_cv = A_thr_copy.retile(tOrAinv)
        tOsO = O_thr_copy.partition_D(sO_bcast)
        tOrO_f16 = cute.make_fragment_like(tOrO, cutlass.Float16)
        tOrO_cv = O_thr_copy.retile(tOrO_f16)

        # ── Step 1: tDCrDC = -inv(D) @ C ─────────────────────────────────────────
        # Load only the first MMA_M slice of D_inv (rows 0-7 of the 16-row broadcast)
        cute.copy(D_tiled_copy, tOsDinv[None, None, 0], tOrDinv_cv[None, None, 0])
        cute.copy(C_tiled_copy, tOsC, tOrC_cv)
        tDCrDC.fill(0.0)
        cute.gemm(tiled_mma, tDCrDC, tOrDinv, tOrC, tDCrDC)
        for i in cutlass.range_constexpr(cute.size(tDCrDC)):
            tDCrDC[i] = -tDCrDC[i]

        # ── Step 2: tOrO = tDCrDC @ inv(A) ───────────────────────────────────────
        tOrDC = SM80.make_acc_into_op(tDCrDC, tiled_mma, cutlass.Float16)

        cute.copy(A_tiled_copy, tOsAinv, tOrAinv_cv)
        tOrO.fill(0.0)
        cute.gemm(tiled_mma, tOrO, tOrDC, tOrAinv, tOrO)

        # ── Write output (first MMA_M slice → sO rows 0-7) ───────────────────────
        tOrO_f16.store(tOrO.load().to(cutlass.Float16))
        cute.copy(O_tiled_copy, tOrO_cv[None, None, 0], tOsO[None, None, 0])

    # ── Level 3: 16×16 blocks → 32×32 blockwise inverse ─────────────────────────
    # Called by one warp (thread_idx 0-31 or 32-63, i.e. thread_idx<64 in the WG).
    # mat: (32, 32) smem slice.

    @cute.jit
    def blockwise_16x16_to_32x32(self, mat: cute.Tensor):
        lane_id = cute.arch.lane_idx()

        tiled_mma = cute.make_tiled_mma(
            warp.MmaF16BF16Op(cutlass.Float16, cutlass.Float32, (16, 8, 16)),
            (1, 1, 1),
            permutation_mnk=(16, 16, 16),
        )

        mat_2x2 = cute.flat_divide(mat, (16, 16))
        sDinv = mat_2x2[None, None, 1, 1]
        sC = select_tensor_10(mat_2x2[None, None, 1, 0])
        sAinv = select_tensor_10(mat_2x2[None, None, 0, 0])
        sO = mat_2x2[None, None, 1, 0]

        thr_mma = tiled_mma.get_slice(lane_id)
        tOrDinv = thr_mma.make_fragment_A(thr_mma.partition_A(sDinv))
        tOrC = thr_mma.make_fragment_B(thr_mma.partition_B(sC))
        tOrAinv = thr_mma.make_fragment_B(thr_mma.partition_B(sAinv))
        tDCrDC = cute.make_rmem_tensor(
            thr_mma.partition_shape_C((16, 16)), cutlass.Float32
        )
        tOrO = cute.make_rmem_tensor(
            thr_mma.partition_shape_C((16, 16)), cutlass.Float32
        )

        dinv_atom = cute.make_copy_atom(
            warp.LdMatrix8x8x16bOp(transpose=False, num_matrices=2), cutlass.Float16
        )
        b_atom = cute.make_copy_atom(
            warp.LdMatrix8x8x16bOp(transpose=True, num_matrices=2), cutlass.Float16
        )
        o_atom = cute.make_copy_atom(
            warp.StMatrix8x8x16bOp(transpose=False, num_matrices=2), cutlass.Float16
        )

        D_tiled_copy = cute.make_tiled_copy_A(dinv_atom, tiled_mma)
        C_tiled_copy = cute.make_tiled_copy_B(b_atom, tiled_mma)
        A_tiled_copy = cute.make_tiled_copy_B(b_atom, tiled_mma)
        O_tiled_copy = cute.make_tiled_copy_C(o_atom, tiled_mma)

        D_thr_copy = D_tiled_copy.get_slice(lane_id)
        C_thr_copy = C_tiled_copy.get_slice(lane_id)
        A_thr_copy = A_tiled_copy.get_slice(lane_id)
        O_thr_copy = O_tiled_copy.get_slice(lane_id)

        tOsDinv = D_thr_copy.partition_S(sDinv)
        tOrDinv_cv = D_thr_copy.retile(tOrDinv)
        tOsC = C_thr_copy.partition_S(sC)
        tOrC_cv = C_thr_copy.retile(tOrC)
        tOsAinv = A_thr_copy.partition_S(sAinv)
        tOrAinv_cv = A_thr_copy.retile(tOrAinv)
        tOsO = O_thr_copy.partition_D(sO)
        tOrO_f16 = cute.make_fragment_like(tOrO, cutlass.Float16)
        tOrO_cv = O_thr_copy.retile(tOrO_f16)

        # ── Step 1: tDCrDC = -inv(D) @ C ─────────────────────────────────────────
        cute.copy(D_tiled_copy, tOsDinv, tOrDinv_cv)
        cute.copy(C_tiled_copy, tOsC, tOrC_cv)
        tDCrDC.fill(0.0)
        cute.gemm(tiled_mma, tDCrDC, tOrDinv, tOrC, tDCrDC)
        for i in cutlass.range_constexpr(cute.size(tDCrDC)):
            tDCrDC[i] = -tDCrDC[i]

        # ── Step 2: tOrO = tDCrDC @ inv(A) ───────────────────────────────────────
        tOrDC = SM80.make_acc_into_op(tDCrDC, tiled_mma, cutlass.Float16)

        cute.copy(A_tiled_copy, tOsAinv, tOrAinv_cv)
        tOrO.fill(0.0)
        cute.gemm(tiled_mma, tOrO, tOrDC, tOrAinv, tOrO)

        tOrO_f16.store(tOrO.load().to(cutlass.Float16))
        cute.copy(O_tiled_copy, tOrO_cv, tOsO)

    # ── Level 4: 32×32 blocks → 64×64 blockwise inverse ─────────────────────────
    # Called by all 4 warps (128 threads).
    # sT: (64, 64) smem tensor (the full matrix).

    @cute.jit
    def blockwise_32x32_to_64x64(self, sT: cute.Tensor, barrier_id: cutlass.Int32):
        lane_id = cute.arch.lane_idx()
        warp_id = cute.arch.warp_idx() % 4  # WG-local warp ID 0..3
        x = warp_id // 2  # 0 or 1
        y = warp_id % 2  # 0 or 1

        # TiledMMA1: 16×16×32  (for -inv(D)@C, 1 K-pass of K=32)
        tiled_mma1 = cute.make_tiled_mma(
            warp.MmaF16BF16Op(cutlass.Float16, cutlass.Float32, (16, 8, 16)),
            (1, 1, 1),
            permutation_mnk=(16, 16, 32),
        )
        # TiledMMA2: 16×32×16  (for (-inv(D)@C)@inv(A), N=32 output)
        tiled_mma2 = cute.make_tiled_mma(
            warp.MmaF16BF16Op(cutlass.Float16, cutlass.Float32, (16, 8, 16)),
            (1, 1, 1),
            permutation_mnk=(16, 32, 16),
        )

        mat_2x2 = cute.flat_divide(sT, (32, 32))
        mat_16x2_2x2 = cute.logical_divide(mat_2x2, (16, 16))

        # Per-warp tile slices (each warp handles one 16×32 or 32×16 sub-tile)
        sDinv = mat_16x2_2x2[(None, y), None, 1, 1]
        sC = select_tensor_10(mat_16x2_2x2[None, (None, x), 1, 0])
        sAinv = select_tensor_10(mat_16x2_2x2[(None, x), None, 0, 0])
        sO = mat_16x2_2x2[(None, y), None, 1, 0]

        thr_mma1 = tiled_mma1.get_slice(lane_id)
        thr_mma2 = tiled_mma2.get_slice(lane_id)

        tOrDinv = thr_mma1.make_fragment_A(thr_mma1.partition_A(sDinv))
        tOrC = thr_mma1.make_fragment_B(thr_mma1.partition_B(sC))
        tOrAinv = thr_mma2.make_fragment_B(thr_mma2.partition_B(sAinv))

        tDCrDC = cute.make_rmem_tensor(
            thr_mma1.partition_shape_C((16, 16)), cutlass.Float32
        )
        tOrO = cute.make_rmem_tensor(
            thr_mma2.partition_shape_C((16, 32)), cutlass.Float32
        )

        dinv_atom = cute.make_copy_atom(
            warp.LdMatrix8x8x16bOp(transpose=False, num_matrices=4), cutlass.Float16
        )
        c_atom = cute.make_copy_atom(
            warp.LdMatrix8x8x16bOp(transpose=True, num_matrices=4), cutlass.Float16
        )
        ainv_atom = cute.make_copy_atom(
            warp.LdMatrix8x8x16bOp(transpose=True, num_matrices=2), cutlass.Float16
        )
        O_atom_s2r = cute.make_copy_atom(
            warp.LdMatrix8x8x16bOp(transpose=False, num_matrices=4), cutlass.Float16
        )
        O_atom_r2s = cute.make_copy_atom(
            warp.StMatrix8x8x16bOp(transpose=False, num_matrices=4), cutlass.Float16
        )

        D_tiled_copy = cute.make_tiled_copy_A(dinv_atom, tiled_mma1)
        C_tiled_copy = cute.make_tiled_copy_B(c_atom, tiled_mma1)
        A_tiled_copy = cute.make_tiled_copy_B(ainv_atom, tiled_mma2)
        O_tiled_s2r = cute.make_tiled_copy_C(O_atom_s2r, tiled_mma2)
        O_tiled_r2s = cute.make_tiled_copy_C(O_atom_r2s, tiled_mma2)

        D_thr_copy = D_tiled_copy.get_slice(lane_id)
        C_thr_copy = C_tiled_copy.get_slice(lane_id)
        A_thr_copy = A_tiled_copy.get_slice(lane_id)
        O_thr_s2r = O_tiled_s2r.get_slice(lane_id)
        O_thr_r2s = O_tiled_r2s.get_slice(lane_id)

        tOsDinv = D_thr_copy.partition_S(sDinv)
        tOrDinv_cv = D_thr_copy.retile(tOrDinv)
        tOsC = C_thr_copy.partition_S(sC)
        tOrC_cv = C_thr_copy.retile(tOrC)
        tOsAinv = A_thr_copy.partition_S(sAinv)
        tOrAinv_cv = A_thr_copy.retile(tOrAinv)

        # ── Step 1: tDCrDC = -inv(D) @ C ─────────────────────────────────────────
        cute.copy(D_tiled_copy, tOsDinv, tOrDinv_cv)
        cute.copy(C_tiled_copy, tOsC, tOrC_cv)
        tDCrDC.fill(0.0)
        cute.gemm(tiled_mma1, tDCrDC, tOrDinv, tOrC, tDCrDC)
        for i in cutlass.range_constexpr(cute.size(tDCrDC)):
            tDCrDC[i] = -tDCrDC[i]

        # ── Step 2: tOrO = tDCrDC @ inv(A) ───────────────────────────────────────
        tOrDC = SM80.make_acc_into_op(tDCrDC, tiled_mma2, cutlass.Float16)

        cute.copy(A_tiled_copy, tOsAinv, tOrAinv_cv)
        tOrO.fill(0.0)
        cute.gemm(tiled_mma2, tOrO, tOrDC, tOrAinv, tOrO)

        tOrO_f16 = cute.make_fragment_like(tOrO, cutlass.Float16)
        tOrO_f16.store(tOrO.load().to(cutlass.Float16))

        # ── Cross-warp reduction: warps with x=0 write first, x=1 reads+adds+writes
        cute.arch.barrier(barrier_id=barrier_id, number_of_threads=128)

        tOsO = O_thr_r2s.partition_D(sO)
        tOrO_cv = O_thr_r2s.retile(tOrO_f16)
        if x == 0:
            cute.copy(O_tiled_r2s, tOrO_cv, tOsO)

        cute.arch.barrier(barrier_id=barrier_id, number_of_threads=128)

        if x == 1:
            tOrO_red = cute.make_fragment_like(tOrO_f16)
            tOsO_s = O_thr_s2r.partition_S(sO)
            tOrO_red_cv = O_thr_s2r.retile(tOrO_red)
            cute.copy(O_tiled_s2r, tOsO_s, tOrO_red_cv)
            for i in cutlass.range_constexpr(cute.size(tOrO_f16)):
                tOrO_f16[i] = tOrO_f16[i] + tOrO_red[i]
            cute.copy(O_tiled_r2s, tOrO_cv, tOsO)

    @cute.jit
    def run(self, sT: cute.Tensor, barrier_id: cutlass.Int32):
        """Invert a 64×64 col-major smem tensor in-place.
        Must be called by 128 threads (1 warp group) with barrier_id free for use."""
        tidx, _, _ = cute.arch.thread_idx()
        thread_idx = tidx % 128

        # ── Level 1: 8×8 Gauss on diagonal 8×8 blocks (threads 0-63) ────────────
        t8x8 = cute.flat_divide(sT, (8, 8))
        if thread_idx < 64:
            blk = thread_idx // 8
            self.compute_diagonal_inverse_NxN(
                t8x8[None, None, blk, blk], thread_idx % 8, 8
            )

        cute.arch.barrier(barrier_id=barrier_id, number_of_threads=128)

        # ── Level 2: 16×16 blockwise inverse (all 4 warps → 4 diagonal blocks) ──
        t16x16 = cute.flat_divide(sT, (16, 16))
        blk2 = thread_idx // 32
        self.blockwise_8x8_to_16x16(t16x16[None, None, blk2, blk2])

        cute.arch.barrier(barrier_id=barrier_id, number_of_threads=128)

        # ── Level 3: 32×32 blockwise inverse (threads 0-63 → 2 diagonal blocks) ─
        t32x32 = cute.flat_divide(sT, (32, 32))
        if thread_idx < 64:
            blk3 = thread_idx // 32
            self.blockwise_16x16_to_32x32(t32x32[None, None, blk3, blk3])

        cute.arch.barrier(barrier_id=barrier_id, number_of_threads=128)

        # ── Level 4: 64×64 blockwise inverse (all 4 warps) ───────────────────────
        self.blockwise_32x32_to_64x64(sT, barrier_id)
'''},
    {"op": "create", "file": "fla-prefill/prefill_kernels/flashinfer_gdn/gdn_kernels/delta_rule_dsl/collective_store_tma.py", "content": r'''# Ported from flashinfer/gdn_kernels/delta_rule_dsl/collective_store_tma.py
#
# Verbatim except for package-relative import paths.
import cutlass
import cutlass.cute as cute
import cutlass.pipeline as pipeline
import cutlass._mlir.dialects.cute as _cute_ir
from cutlass.cute.nvgpu import cpasync
from cutlass.utils.tensormap_manager import TensorMapManager, TensorMapUpdateMode
from .helpers import smid, tensormap_replace_global_dim_1


class CollectiveStoreTma:
    def __init__(self, blk_q: int, d: int):
        self.BLK_Q = blk_q
        self.D = d

    @cute.jit
    def tail_tensormap_gmem_ptr(self, g_tensormaps: cute.Tensor):
        manager = TensorMapManager(TensorMapUpdateMode.GMEM, 128)
        return manager.get_tensormap_ptr(
            g_tensormaps.iterator + smid() * cutlass.Int32(128)
        )

    @cute.jit
    def tail_tensormap_generic_ptr(self, g_tensormaps: cute.Tensor):
        manager = TensorMapManager(TensorMapUpdateMode.GMEM, 128)
        return manager.get_tensormap_ptr(
            g_tensormaps.iterator + smid() * cutlass.Int32(128),
            address_space=_cute_ir.AddressSpace.generic,
        )

    @cute.jit
    def can_process(
        self,
        sO: cute.Tensor,
        work_desc,
        blk: cutlass.Int32,
        num_blocks: cutlass.Int32,
        num_seqs: cutlass.Int32,
    ):
        # 1. Intermediate full tiles always use the base descriptor.
        # 2. A full last tile also uses the base descriptor.
        # 3. The final sequence can rely on TMA OOB handling at allocation end.
        # Otherwise, the last tile of a packed non-final sequence needs a
        # temporary descriptor with the seqlen dimension shrunk to this sequence.
        can_process = work_desc.seq_idx == num_seqs - cutlass.Int32(1)
        if blk < num_blocks - cutlass.Int32(1):
            can_process = True
        if work_desc.seq_len % cutlass.Int32(self.BLK_Q) == cutlass.Int32(0):
            can_process = True
        return can_process

    @cute.jit
    def create_tensormap_for_tail(
        self,
        tma_atom_o: cute.CopyAtom,
        g_tensormaps: cute.Tensor,
        work_desc,
    ):
        tail_ptr = self.tail_tensormap_gmem_ptr(g_tensormaps)
        with cute.arch.elect_one():
            cpasync.copy_tensormap(tma_atom_o, tail_ptr)
        cute.arch.sync_warp()
        with cute.arch.elect_one():
            tensormap_replace_global_dim_1(
                tail_ptr,
                work_desc.tok_offset + work_desc.seq_len,
            )
        cute.arch.sync_warp()
        cpasync.fence_tma_desc_release()

    @cute.jit
    def partition_sd(
        self,
        sO: cute.Tensor,
        tma_atom_o: cute.CopyAtom,
        tma_tensor_o: cute.Tensor,
        work_desc,
        o_head_idx: cutlass.Int32,
        blk: cutlass.Int32,
        stage_idx: cutlass.Int32,
    ):
        mO = cute.domain_offset(
            (cutlass.Int32(0), work_desc.tok_offset + blk * cutlass.Int32(self.BLK_Q)),
            tma_tensor_o[None, None, o_head_idx],
        )
        gO = cute.zipped_divide(mO, (self.D, self.BLK_Q))[
            (
                (None, None),
                (cutlass.Int32(0), cutlass.Int32(0)),
            )
        ]
        sO_pipe = sO[None, None, stage_idx]
        return cpasync.tma_partition(
            tma_atom_o,
            0,
            cute.make_layout(1),
            cute.group_modes(sO_pipe, 0, 2),
            cute.group_modes(gO, 0, 2),
        )

    @cute.jit
    def issue_store(
        self,
        sO: cute.Tensor,
        tma_atom_o: cute.CopyAtom,
        tma_tensor_o: cute.Tensor,
        work_desc,
        o_head_idx: cutlass.Int32,
        blk: cutlass.Int32,
        stage_idx: cutlass.Int32,
    ):
        cute.arch.fence_view_async_shared()
        tOsO, tOgO = self.partition_sd(
            sO, tma_atom_o, tma_tensor_o, work_desc, o_head_idx, blk, stage_idx
        )
        cute.copy(tma_atom_o, tOsO, tOgO)
        cute.arch.cp_async_bulk_commit_group()

    @cute.jit
    def issue_tail_store(
        self,
        sO: cute.Tensor,
        tma_atom_o: cute.CopyAtom,
        tma_tensor_o: cute.Tensor,
        g_tensormaps: cute.Tensor,
        work_desc,
        o_head_idx: cutlass.Int32,
        blk: cutlass.Int32,
        stage_idx: cutlass.Int32,
    ):
        cute.arch.fence_view_async_shared()
        tOsO, tOgO = self.partition_sd(
            sO, tma_atom_o, tma_tensor_o, work_desc, o_head_idx, blk, stage_idx
        )
        tail_gmem_ptr = self.tail_tensormap_gmem_ptr(g_tensormaps)
        tail_generic_ptr = self.tail_tensormap_generic_ptr(g_tensormaps)
        cpasync.fence_tma_desc_acquire(tail_gmem_ptr)
        cute.copy(
            tma_atom_o,
            tOsO,
            tOgO,
            tma_desc_ptr=tail_generic_ptr,
        )
        cute.arch.cp_async_bulk_commit_group()

    @cute.jit
    def step(
        self,
        sO: cute.Tensor,
        tma_atom_o: cute.CopyAtom,
        tma_tensor_o: cute.Tensor,
        g_tensormaps: cute.Tensor,
        o_pipeline,
        o_consumer_state,
        work_desc,
        o_head_idx: cutlass.Int32,
        blk: cutlass.Int32,
        num_blocks: cutlass.Int32,
        num_seqs: cutlass.Int32,
    ):
        # Full tiles can use the base descriptor. A non-final packed sequence tail
        # must shrink the seqlen dimension in a temporary descriptor so TMA OOB
        # handling stops at this sequence instead of writing into the next one.
        if blk == cutlass.Int32(0):
            if not self.can_process(
                sO, work_desc, num_blocks - cutlass.Int32(1), num_blocks, num_seqs
            ):
                self.create_tensormap_for_tail(tma_atom_o, g_tensormaps, work_desc)

        o_pipeline.consumer_wait(o_consumer_state)
        if self.can_process(sO, work_desc, blk, num_blocks, num_seqs):
            self.issue_store(
                sO,
                tma_atom_o,
                tma_tensor_o,
                work_desc,
                o_head_idx,
                blk,
                o_consumer_state.index,
            )
        else:
            self.issue_tail_store(
                sO,
                tma_atom_o,
                tma_tensor_o,
                g_tensormaps,
                work_desc,
                o_head_idx,
                blk,
                o_consumer_state.index,
            )
        cute.arch.cp_async_bulk_wait_group(0)
        o_pipeline.consumer_release(o_consumer_state)
        o_consumer_state.advance()
        return o_consumer_state

    @cute.jit
    def run(
        self,
        sO: cute.Tensor,
        tma_atom_o: cute.CopyAtom,
        tma_tensor_o: cute.Tensor,
        g_tensormaps: cute.Tensor,
        o_pipeline,
        num_blocks: cutlass.Int32,
        work_desc,
        num_seqs: cutlass.Int32,
        o_stage: int,
        num_q_heads: cutlass.Int32,
        num_v_heads: cutlass.Int32,
    ):
        o_head_idx = work_desc.o_head_idx(num_q_heads, num_v_heads)
        o_consumer_state = pipeline.make_pipeline_state(
            pipeline.PipelineUserType.Consumer, o_stage
        )
        for blk in cutlass.range(num_blocks, unroll=1):
            o_consumer_state = self.step(
                sO,
                tma_atom_o,
                tma_tensor_o,
                g_tensormaps,
                o_pipeline,
                o_consumer_state,
                work_desc,
                o_head_idx,
                blk,
                num_blocks,
                num_seqs,
            )
'''},
    {"op": "create", "file": "fla-prefill/prefill_kernels/flashinfer_gdn/gdn_kernels/delta_rule_dsl/custom_compile_cache.py", "content": r'''# Ported from flashinfer/gdn_kernels/delta_rule_dsl/custom_compile_cache.py
#
# Verbatim except for package-relative import paths.
import functools
import os
import tempfile
import warnings
from collections.abc import Hashable
from functools import lru_cache

import cutlass.cute as cute
import torch
from cutlass.base_dsl.compiler import DumpDir


_in_mem_compile_cache: dict = {}


@lru_cache(maxsize=8)
def _sm12x_gpu_arch_cached(device_type: str, device_index: int | None) -> cute.GPUArch:
    device = (
        torch.device(device_type)
        if device_index is None
        else torch.device(device_type, device_index)
    )
    major, minor = torch.cuda.get_device_capability(device)
    if major != 12:
        raise RuntimeError(
            f"sm12x_gpu_arch requires an SM12x device, got compute capability "
            f"{major}.{minor}"
        )
    return cute.GPUArch(f"sm_{major}{minor}a")


def sm12x_gpu_arch(device: str | torch.device = "cuda") -> cute.GPUArch:
    """Return the on-device CuteDSL arch for SM12x (``sm_120a`` / ``sm_121a``)."""
    d = torch.device(device)
    if d.type == "cuda" and d.index is None:
        d = torch.device("cuda", torch.cuda.current_device())
    return _sm12x_gpu_arch_cached(d.type, d.index)


def sm12x_compile_options(
    device: str | torch.device = "cuda",
) -> tuple[cute.GPUArch]:
    return (sm12x_gpu_arch(device),)


_TMA_CLUSTER_LOAD = (
    "cp.async.bulk.tensor.3d.shared::cluster.global.tile."
    "mbarrier::complete_tx::bytes.L2::cache_hint"
)


def _as_options_tuple(options):
    if options is None:
        return ()
    if isinstance(options, tuple):
        return options
    return (options,)


class KeyedCompileMixin:
    def manual_cache_key(self, *attr_names):
        collected_attrs = tuple(
            (attr_name, getattr(self, attr_name)) for attr_name in attr_names
        )
        compile_key = (type(self).__mro__,) + collected_attrs
        hash(compile_key)
        setattr(self, "_KeyedCompileMixin_compile_key", compile_key)  # noqa: B010

    def _get_compile_key(self):
        compile_key = getattr(self, "_KeyedCompileMixin_compile_key", None)
        if compile_key is None:
            warnings.warn(
                f"{type(self).__name__} is using automatic DSL compile-cache key generation; "
                "call manual_cache_key(...) at the end of __init__ to avoid host launch overhead.",
                RuntimeWarning,
                stacklevel=2,
            )
            collected_attrs = tuple(
                (attr_name, attr_value)
                for attr_name, attr_value in sorted(self.__dict__.items())
                if not attr_name.startswith("_")
            )
            compile_key = (str(type(self).__mro__),) + tuple(collected_attrs)
            try:
                hash(compile_key)
            except TypeError:
                collected_attrs = tuple(
                    (attr_name, attr_value)
                    for attr_name, attr_value in collected_attrs
                    if isinstance(attr_value, Hashable)
                )
                compile_key = (str(type(self).__mro__),) + tuple(collected_attrs)
            setattr(self, "_KeyedCompileMixin_compile_key", compile_key)  # noqa: B010

        return compile_key


@functools.cache
def _compile_options_tuple_key(options):
    return tuple((type(option), option.value) for option in options)


def _compile_options_key(options):
    if options is None:
        return None
    return _compile_options_tuple_key(_as_options_tuple(options))


def _option_value(options, option_type):
    for option in _as_options_tuple(options):
        if isinstance(option, option_type):
            return option.value
    return None


def _has_option_value(options, option_type, option_value):
    for option in _as_options_tuple(options):
        if isinstance(option, option_type) and option.value == option_value:
            return True
    return False


def _needs_sm12x_ptx_check(options):
    # Arch-specific SM12x targets share the same cluster-TMA restriction.
    return _has_option_value(options, cute.GPUArch, "sm_120a") or _has_option_value(
        options, cute.GPUArch, "sm_121a"
    )


def _ptx_check_compile_options(options, dump_dir):
    options = _as_options_tuple(options)

    has_keep_ptx = _has_option_value(options, cute.KeepPTX, True)
    has_dump_dir = _option_value(options, DumpDir)
    extras = []
    if not has_keep_ptx:
        extras.append(cute.KeepPTX(True))
    if has_dump_dir:
        dump_dir = _option_value(options, DumpDir)
        if dump_dir:
            os.makedirs(dump_dir, exist_ok=True)
    else:
        extras.append(DumpDir(dump_dir))
    return options + tuple(extras)


def _read_ptx_text(ptx_artifact):
    if isinstance(ptx_artifact, str) and os.path.exists(ptx_artifact):
        with open(ptx_artifact, "r", encoding="utf-8") as f:
            return f.read()
    return ptx_artifact


def _sm12x_ptx_check(compiled_fn):
    ptx = _read_ptx_text(getattr(compiled_fn, "__ptx__", None))
    if not ptx:
        raise RuntimeError("Unable to inspect generated PTX for the SM12x GDN kernel")
    if _TMA_CLUSTER_LOAD in ptx:
        raise RuntimeError(
            "SM12x GDN kernel compilation produced unsupported cluster-scoped TMA loads. "
            "The compiler does not support the requested SM12x kernel. "
            "See https://github.com/NVIDIA/cutlass/issues/3170."
        )


def cached_compile(func, *args, compile_options=None, **kwargs):
    cache_key = (func._get_compile_key(), _compile_options_key(compile_options))
    compiled_fn = _in_mem_compile_cache.get(cache_key)

    if compiled_fn is None:
        _needs_ptx_check = _needs_sm12x_ptx_check(compile_options)
        if not _needs_ptx_check:
            compiled_fn = cute.compile[compile_options](func, *args, **kwargs)
        else:
            with tempfile.TemporaryDirectory(prefix="cutedsl_ptx_check_") as tempdir:
                compile_options = _ptx_check_compile_options(compile_options, tempdir)
                compiled_fn = cute.compile[compile_options](func, *args, **kwargs)
                _sm12x_ptx_check(compiled_fn)

        _in_mem_compile_cache[cache_key] = compiled_fn

    return compiled_fn


def get_cached_compile(func, compile_options=None):
    cache_key = (func._get_compile_key(), _compile_options_key(compile_options))
    return _in_mem_compile_cache.get(cache_key)
'''},
    {"op": "create", "file": "fla-prefill/prefill_kernels/flashinfer_gdn/gdn_kernels/delta_rule_dsl/delta_rule_sm90.py", "content": r'''# Ported from flashinfer/gdn_kernels/delta_rule_dsl/delta_rule_sm90.py
#
# Verbatim except for package-relative import paths.
import functools
from enum import IntEnum

import torch
import cutlass
import cutlass.cute as cute
import cutlass.pipeline as pipeline
from cutlass.cute.nvgpu import warp, warpgroup, cpasync
from ...utils import get_device_sm_count, _get_cache_buf
from .alpha import AlphaProcessor
from .collective_store_tma import CollectiveStoreTma
from .custom_compile_cache import KeyedCompileMixin, cached_compile, get_cached_compile
from .collective_inverse_hmma import CollectiveInverse
from .helpers import SM90, round_down, select_tensor_10, state_dtype_to_cutlass
from .schedule import WorkDesc
from .varlen_helper import is_integer_dtype


_SM90_COMPILE_OPTIONS = (cute.EnableTVMFFI(True), cute.GPUArch("sm_90a"))


# ─── Named-barrier IDs used by the compute kernel ────────────────────────────
# Must not conflict with each other or with pipeline barrier storage.


class NamedBarrier(IntEnum):
    MATH_WG0 = 4  # OrderedMathBarriers: StreamkBarrier0
    MATH_WG1 = 5  # OrderedMathBarriers: StreamkBarrier1
    KK_SYNC = 13  # sync all 128 WG0 threads before collective_inverse


class WarpGroupRole(IntEnum):
    LDST = 0
    MATH_STATE0 = 1
    MATH_STATE1 = 2
    MATH_AUX = 3


class LoadStoreWarpRole(IntEnum):
    STORE_O = 0
    LOAD_QKV = 1
    LOAD_BETA = 2
    LOAD_ALPHA = 3


class MathWarpGroupRole(IntEnum):
    STATE0 = 0
    STATE1 = 1
    AUX = 2
    KK = 0
    QK = 1


# ─── Warp-specialized delta-rule kernel ───────────────────────────────────────
# Grid: (num_seqs * num_sab_heads, 1, 1)
# Block: 512 threads → WG0=LD/ST, WG1/WG2=state math, WG3=aux math.
#
# needs_alpha / needs_beta / needs_init_state are class attributes set in __init__.
# The JIT compiler specialises per instance, so they are compile-time booleans
# inside the kernel without any parameter-passing trickery.


class _FullyFusedDeltaRuleSm90(KeyedCompileMixin):
    @staticmethod
    def get_register_requirements(
        max_threads_per_block: int,
        min_blocks_per_multiprocessor: int,
        num_state_mma_warp_groups: int,
        threads_per_warp_group: int,
    ) -> tuple[int, int, int]:
        reg_alloc_granularity = 8
        load_registers = 40 - 2 * reg_alloc_granularity
        aux_registers = 128 - load_registers
        total_registers = (
            round_down(
                64 * 1024 // min_blocks_per_multiprocessor,
                max_threads_per_block * reg_alloc_granularity,
            )
            // threads_per_warp_group
        )
        state_mma_registers = round_down(
            (total_registers - load_registers - aux_registers)
            // num_state_mma_warp_groups,
            reg_alloc_granularity,
        )
        return (
            min(248, load_registers),
            min(248, state_mma_registers),
            min(248, aux_registers),
        )

    @staticmethod
    def can_implement(
        num_q_heads: int,
        num_k_heads: int,
        num_v_heads: int,
        head_size: int,
        element_size: int,
    ) -> bool:
        ratio = (
            num_q_heads // num_v_heads
            if num_q_heads > num_v_heads
            else num_v_heads // num_q_heads
        )
        is_gva_enabled = num_v_heads > num_q_heads

        is_gqa_like = (
            (num_k_heads == num_v_heads)
            and (num_q_heads == ratio * num_k_heads)
            and (num_q_heads == ratio * num_v_heads)
        )
        is_gva_like = (
            (num_q_heads == num_k_heads)
            and (num_v_heads == ratio * num_q_heads)
            and (num_v_heads == ratio * num_k_heads)
        )

        alignment = 16 // element_size
        return (
            ((not is_gva_enabled and is_gqa_like) or (is_gva_enabled and is_gva_like))
            and (head_size <= 128)
            and ((head_size % alignment) == 0)
        )

    def __init__(
        self,
        needs_alpha: bool,
        needs_beta: bool,
        needs_init_state: bool,
        needs_checkpointing: bool,
        dtype: type[cutlass.Numeric] = cutlass.Float16,
        acc_dtype: type[cutlass.Numeric] = cutlass.Float32,
        initial_state_dtype: type[cutlass.Numeric] = cutlass.Float32,
        state_dtype: type[cutlass.Numeric] = cutlass.Float32,
        checkpoint_state_dtype: type[cutlass.Numeric] = cutlass.Float32,
        use_state_indices: bool = False,
        cu_seqlens_dtype: torch.dtype = torch.int64,
        state_indices_dtype: torch.dtype | None = None,
        checkpoint_cu_starts_dtype: torch.dtype | None = None,
        state_inner_strides: tuple[int, ...] | None = None,
        init_state_inner_strides: tuple[int, ...] | None = None,
    ):
        self.needs_alpha = needs_alpha
        self.needs_beta = needs_beta
        self.needs_init_state = needs_init_state
        self.needs_checkpointing = needs_checkpointing
        self.dtype = dtype
        self.acc_dtype = acc_dtype
        self.initial_state_dtype = initial_state_dtype
        self.state_dtype = state_dtype
        self.checkpoint_state_dtype = checkpoint_state_dtype
        self.use_state_indices = use_state_indices
        self.cu_seqlens_dtype = cu_seqlens_dtype
        self.state_indices_dtype = state_indices_dtype
        self.checkpoint_cu_starts_dtype = checkpoint_cu_starts_dtype
        self.state_inner_strides = state_inner_strides
        self.init_state_inner_strides = init_state_inner_strides
        self.inverse_dtype = cutlass.Float16
        self.BLK_Q = 64
        self.BLK_KV = 64
        self.D = 128
        self.q_stage = 2
        self.k_stage = 3
        self.v_stage = 2
        self.o_stage = 2
        self.qk_stage = 2
        self.kk_stage = 2
        self.alpha_beta_stage = 5
        self.manual_cache_key(
            "needs_alpha",
            "needs_beta",
            "needs_init_state",
            "needs_checkpointing",
            "dtype",
            "acc_dtype",
            "initial_state_dtype",
            "state_dtype",
            "checkpoint_state_dtype",
            "use_state_indices",
            "cu_seqlens_dtype",
            "state_indices_dtype",
            "checkpoint_cu_starts_dtype",
            "state_inner_strides",
            "init_state_inner_strides",
            "inverse_dtype",
            "BLK_Q",
            "BLK_KV",
            "D",
            "q_stage",
            "k_stage",
            "v_stage",
            "o_stage",
            "qk_stage",
            "kk_stage",
            "alpha_beta_stage",
        )

    def get_next_work(
        self,
        cu_seqlens: cute.Tensor,
        num_q_heads: cutlass.Int32,
        num_v_heads: cutlass.Int32,
        num_sab_heads: cutlass.Int32,
    ) -> WorkDesc:
        bx, _, _ = cute.arch.block_idx()
        seq_idx = bx // num_sab_heads
        o_head_idx = bx % num_sab_heads
        q_head_idx = o_head_idx * num_q_heads // num_sab_heads
        v_head_idx = o_head_idx * num_v_heads // num_sab_heads
        tok_start = cu_seqlens[seq_idx]
        seq_len = cutlass.Int32(cu_seqlens[seq_idx + 1] - tok_start)

        return WorkDesc(
            seq_idx=seq_idx,
            private_q_head_idx=q_head_idx,
            private_v_head_idx=v_head_idx,
            tok_offset=tok_start,
            seq_len=seq_len,
            tile_idx=cutlass.Int32(0),
        )

    # ─── Ordered 2-WG math barriers ───────────────────────────────────────────
    # Translates flat::OrderedNamedBarriers<UseReservedNB, NB0, NB1>.
    # wg_idx: MathWarpGroupRole.KK or MathWarpGroupRole.QK.

    @cute.jit
    def _math_order_init(self, wg_idx: cutlass.Int32):
        """Pre-arrive at WG0's barrier so WG0 is unblocked on the first wait."""
        if wg_idx == MathWarpGroupRole.QK:
            cute.arch.barrier_arrive(
                barrier_id=NamedBarrier.MATH_WG0, number_of_threads=256
            )

    @cute.jit
    def _math_order_wait(self, wg_idx: cutlass.Int32):
        """Arrive+wait on this WG's own ordered barrier."""
        if wg_idx == MathWarpGroupRole.KK:
            cute.arch.barrier(barrier_id=NamedBarrier.MATH_WG0, number_of_threads=256)
        else:
            cute.arch.barrier(barrier_id=NamedBarrier.MATH_WG1, number_of_threads=256)

    @cute.jit
    def _math_order_notify(self, wg_idx: cutlass.Int32):
        """Arrive at the other WG's barrier to unblock it."""
        if wg_idx == MathWarpGroupRole.KK:
            cute.arch.barrier_arrive(
                barrier_id=NamedBarrier.MATH_WG1, number_of_threads=256
            )
        else:
            cute.arch.barrier_arrive(
                barrier_id=NamedBarrier.MATH_WG0, number_of_threads=256
            )

    # ─── kk_store_and_inv ─────────────────────────────────────────────────────

    @cute.jit
    def _kk_store_and_inv(
        self,
        tKKrKK: cute.Tensor,  # fp32 KK accumulator (from 128-thread kk_tiled_mma)
        kk_tiled_mma,
        kk_thread_idx: cutlass.Int32,
        sKK_inv: cute.Tensor,  # (BlkKV, BlkKV) 8×8-tiled smem
        sKK_opd: cute.Tensor,  # sKK_inv storage recast as Element for MMA operand
        sBeta: cute.Tensor,  # (BlkKV, StagesBeta) - used when needs_beta
        beta_pipe_idx: cutlass.Int32,
        tKKcMkk: cute.Tensor,  # coordinate mapping for KK fragment
    ):
        """Store tKKrKK → sKK_inv, Inverse, optionally reload+beta."""
        stsm_atom = cute.make_copy_atom(
            warp.StMatrix8x8x16bOp(transpose=False, num_matrices=4), self.inverse_dtype
        )
        tiled_store = cute.make_tiled_copy_C(stsm_atom, kk_tiled_mma)
        thr_store = tiled_store.get_slice(kk_thread_idx)
        tKKsKK = thr_store.partition_D(sKK_inv)
        tKKrKK_cv = thr_store.retile(tKKrKK)
        tKKrKK_inv = cute.make_fragment_like(tKKrKK_cv, self.inverse_dtype)
        for i in cutlass.range_constexpr(cute.size(tKKrKK_cv)):
            tKKrKK_inv[i] = self.inverse_dtype(tKKrKK_cv[i])
        cute.copy(tiled_store, tKKrKK_inv, tKKsKK)

        cute.arch.barrier(barrier_id=NamedBarrier.KK_SYNC, number_of_threads=128)
        CollectiveInverse().run(sKK_inv, NamedBarrier.KK_SYNC)

        if cutlass.const_expr(self.needs_beta or self.dtype != self.inverse_dtype):
            cute.arch.barrier(barrier_id=NamedBarrier.KK_SYNC, number_of_threads=128)
            ldsm_atom = cute.make_copy_atom(
                warp.LdMatrix8x8x16bOp(transpose=False, num_matrices=4),
                self.inverse_dtype,
            )
            tiled_load = cute.make_tiled_copy_C(ldsm_atom, kk_tiled_mma)
            thr_load = tiled_load.get_slice(kk_thread_idx)
            tKKrKK_cpy = cute.make_fragment_like(tKKrKK_inv)
            tKKrKK_cvt = cute.make_fragment_like(tKKrKK_inv, self.dtype)
            cute.copy(tiled_load, thr_load.partition_S(sKK_inv), tKKrKK_cpy)
            tKKcMkk_cv = thr_load.retile(tKKcMkk)

            for i in cutlass.range_constexpr(cute.size(tKKrKK_cpy)):
                if cutlass.const_expr(self.needs_beta):
                    _, t = tKKcMkk_cv[i]
                    tKKrKK_cvt[i] = self.dtype(
                        cutlass.Float32(tKKrKK_cpy[i])
                        * cutlass.Float32(sBeta[t, beta_pipe_idx])
                    )
                else:
                    tKKrKK_cvt[i] = self.dtype(tKKrKK_cpy[i])

            tKKsKK2 = thr_store.partition_D(sKK_opd)
            cute.copy(tiled_store, tKKrKK_cvt, tKKsKK2)

    # ─── qk_and_kk_epi ───────────────────────────────────────────────────────

    @cute.jit
    def qk_and_kk_epi(
        self,
        tQKrQK: cute.Tensor,
        tKKrKK: cute.Tensor,
        tQKcMqk: cute.Tensor,
        tKKcMkk: cute.Tensor,
        sAlpha: cute.Tensor,
        sBeta: cute.Tensor,
        alpha_stage: cutlass.Int32,
        beta_stage: cutlass.Int32,
        is_final_block: bool,
        B: cutlass.Int32,
        scale: cutlass.Float32,
    ):
        if cutlass.const_expr(self.needs_beta):
            beta_row = sBeta[None, beta_stage]
            for i in cutlass.range_constexpr(cute.size(tKKcMkk)):
                s, _ = tKKcMkk[i]
                tKKrKK[i] = tKKrKK[i] * cutlass.Float32(beta_row[s])

        if cutlass.const_expr(self.needs_alpha):
            alpha_cumlog = sAlpha[None, AlphaProcessor.CUMSUM_LOG, alpha_stage]
            for i in cutlass.range_constexpr(cute.size(tKKcMkk)):
                # s, t = tKKcMkk[i]
                s, t = tQKcMqk[i]
                alpha = cute.math.exp2(
                    cutlass.Float32(alpha_cumlog[s]) - cutlass.Float32(alpha_cumlog[t]),
                    fastmath=True,
                )
                tQKrQK[i] = tQKrQK[i] * alpha * scale
                tKKrKK[i] = tKKrKK[i] * alpha
        else:
            for i in cutlass.range_constexpr(cute.size(tQKrQK)):
                tQKrQK[i] = tQKrQK[i] * scale

        for i in cutlass.range_constexpr(cute.size(tKKcMkk)):
            # s, t = tKKcMkk[i]
            s, t = tQKcMqk[i]
            pred = s >= t
            tQKrQK[i] = tQKrQK[i] if pred else cutlass.Float32(0.0)
            tKKrKK[i] = tKKrKK[i] if pred else cutlass.Float32(0.0)
            if cutlass.const_expr(is_final_block):
                pred = s < B and t < B
                tQKrQK[i] = tQKrQK[i] if pred else cutlass.Float32(0.0)
                tKKrKK[i] = tKKrKK[i] if pred else cutlass.Float32(0.0)

    # ─── qk_store ─────────────────────────────────────────────────────────────

    @cute.jit
    def qk_store(
        self,
        tQKrQK: cute.Tensor,
        sQK: cute.Tensor,
        qk_tiled_mma,
        qk_thread_idx: cutlass.Int32,
    ):
        stsm_atom = cute.make_copy_atom(
            warp.StMatrix8x8x16bOp(transpose=False, num_matrices=4), self.dtype
        )
        qk_tiled_copy = cute.make_tiled_copy_C(stsm_atom, qk_tiled_mma)
        qk_thr_copy = qk_tiled_copy.get_slice(qk_thread_idx)
        tQKsQK = qk_thr_copy.partition_D(sQK)
        tQKrQK_cvt = cute.make_fragment_like(tQKrQK, self.dtype)
        tQKrQK_cvt_cv = qk_thr_copy.retile(tQKrQK_cvt)
        for i in cutlass.range_constexpr(cute.size(tQKrQK)):
            tQKrQK_cvt[i] = self.dtype(tQKrQK[i])
        cute.copy(qk_tiled_copy, tQKrQK_cvt_cv, tQKsQK)

    # ─── o1_epi ───────────────────────────────────────────────────────────────

    @cute.jit
    def o1_epi(
        self,
        tOrO: cute.Tensor,
        tOcO: cute.Tensor,
        sAlpha: cute.Tensor,
        alpha_stage: cutlass.Int32,
        scale: cutlass.Float32,
    ):
        if cutlass.const_expr(self.needs_alpha):
            alpha_cpscale = sAlpha[None, AlphaProcessor.CUMPROD_SCALE, alpha_stage]
            for i in cutlass.range_constexpr(cute.size(tOrO)):
                _, tok_q = tOcO[i]
                tOrO[i] = cutlass.Float32(alpha_cpscale[tok_q]) * tOrO[i]
        else:
            for i in cutlass.range_constexpr(cute.size(tOrO)):
                tOrO[i] = scale * tOrO[i]

    # ─── sk_epi ───────────────────────────────────────────────────────────────

    @cute.jit
    def sk_epi(
        self,
        tSKrSK: cute.Tensor,
        tSKcSK: cute.Tensor,
        sAlpha: cute.Tensor,
        alpha_stage: cutlass.Int32,
    ):
        if cutlass.const_expr(self.needs_alpha):
            alpha_cp = sAlpha[None, AlphaProcessor.CUMPROD, alpha_stage]
            for i in cutlass.range_constexpr(cute.size(tSKrSK)):
                _, tok_kv = tSKcSK[i]
                tSKrSK[i] = tSKrSK[i] * cutlass.Float32(alpha_cp[tok_kv])

    # ─── sk_load_v ────────────────────────────────────────────────────────────

    @cute.jit
    def sk_load_v(
        self,
        tSKrSK: cute.Tensor,
        sV_DS: cute.Tensor,
        sk_tiled_copy_C,
        sk_thr_copy_C,
        v_stage: cutlass.Int32,
    ) -> cute.Tensor:
        tSKrV = cute.make_fragment_like(tSKrSK, self.dtype)
        tSKrV_cv = sk_thr_copy_C.retile(tSKrV)
        tSKsV = sk_thr_copy_C.partition_S(sV_DS)
        cute.copy(sk_tiled_copy_C, tSKsV[None, None, None, v_stage], tSKrV_cv)
        return tSKrV

    # ─── kv_decay_v ───────────────────────────────────────────────────────────

    @cute.jit
    def kv_decay_v(
        self,
        tKVrV: cute.Tensor,
        tKVcV: cute.Tensor,
        sAlpha: cute.Tensor,
        alpha_stage: cutlass.Int32,
        is_final_block: bool,
        B: cutlass.Int32,
    ):
        if cutlass.const_expr(self.needs_alpha):
            alpha_cumlog = sAlpha[None, AlphaProcessor.CUMSUM_LOG, alpha_stage]
            block_log = cutlass.Float32(alpha_cumlog[B - cutlass.Int32(1)])
            for i in cutlass.range_constexpr(cute.size(tKVrV)):
                _, tok = tKVcV[i]
                coeff = cute.math.exp2(
                    block_log - cutlass.Float32(alpha_cumlog[tok]), fastmath=True
                )
                if cutlass.const_expr(is_final_block):
                    if tok >= B:
                        coeff = cutlass.Float32(0.0)
                tKVrV[i] = self.dtype(cutlass.Float32(tKVrV[i]) * coeff)
        else:
            for i in cutlass.range_constexpr(cute.size(tKVrV)):
                _, tok = tKVcV[i]
                if cutlass.const_expr(is_final_block):
                    if tok >= B:
                        tKVrV[i] = self.dtype(0.0)

    # ─── o_store ──────────────────────────────────────────────────────────────

    @cute.jit
    def o_store(
        self,
        tOrO: cute.Tensor,
        tOsO: cute.Tensor,
        o_tiled_copy_r2s,
        o_thr_copy_r2s,
    ):
        tOrO_f16 = cute.make_fragment_like(tOrO, self.dtype)
        for i in cutlass.range_constexpr(cute.size(tOrO)):
            tOrO_f16[i] = self.dtype(tOrO[i])
        tOrO_cv = o_thr_copy_r2s.retile(tOrO_f16)
        cute.arch.fence_view_async_shared()
        cute.copy(o_tiled_copy_r2s, tOrO_cv, tOsO)
        cute.arch.fence_view_async_shared()

    # ─── TMA load helpers ────────────────────────────────────────────────────

    @cute.jit
    def load_qkv_tma(
        self,
        sQ_SD: cute.Tensor,
        sK_DS: cute.Tensor,
        sV_DS: cute.Tensor,
        tma_atom_q: cute.CopyAtom,
        tma_tensor_q: cute.Tensor,
        tma_atom_k: cute.CopyAtom,
        tma_tensor_k: cute.Tensor,
        tma_atom_v: cute.CopyAtom,
        tma_tensor_v: cute.Tensor,
        q_pipeline,
        q_producer_state,
        k_pipeline,
        k_producer_state,
        v_pipeline,
        v_producer_state,
        blk: cutlass.Int32,
        tok_start,
        q_head_idx: cutlass.Int32,
        k_head_idx: cutlass.Int32,
        v_head_idx: cutlass.Int32,
    ):
        blk_tok = tok_start + blk * cutlass.Int32(self.BLK_KV)

        sK = sK_DS[None, None, k_producer_state.index]
        mK = cute.domain_offset(
            (cutlass.Int32(0), blk_tok),
            tma_tensor_k[None, None, k_head_idx],
        )
        gK = cute.zipped_divide(mK, (self.D, self.BLK_KV))[
            ((None, None), (cutlass.Int32(0), cutlass.Int32(0)))
        ]
        tKsK, tKgK = cpasync.tma_partition(
            tma_atom_k,
            0,
            cute.make_layout(1),
            cute.group_modes(sK, 0, 2),
            cute.group_modes(gK, 0, 2),
        )
        k_pipeline.producer_acquire(k_producer_state)
        cute.copy(
            tma_atom_k,
            tKgK,
            tKsK,
            tma_bar_ptr=k_pipeline.producer_get_barrier(k_producer_state),
        )
        k_pipeline.producer_commit(k_producer_state)
        k_producer_state.advance()

        sQ = sQ_SD[None, None, q_producer_state.index]
        mQ = cute.domain_offset(
            (blk_tok, cutlass.Int32(0)),
            tma_tensor_q[None, None, q_head_idx],
        )
        gQ = cute.zipped_divide(mQ, (self.BLK_Q, self.D))[
            ((None, None), (cutlass.Int32(0), cutlass.Int32(0)))
        ]
        tQsQ, tQgQ = cpasync.tma_partition(
            tma_atom_q,
            0,
            cute.make_layout(1),
            cute.group_modes(sQ, 0, 2),
            cute.group_modes(gQ, 0, 2),
        )
        q_pipeline.producer_acquire(q_producer_state)
        cute.copy(
            tma_atom_q,
            tQgQ,
            tQsQ,
            tma_bar_ptr=q_pipeline.producer_get_barrier(q_producer_state),
        )
        q_pipeline.producer_commit(q_producer_state)
        q_producer_state.advance()

        sV = sV_DS[None, None, v_producer_state.index]
        mV = cute.domain_offset(
            (cutlass.Int32(0), blk_tok),
            tma_tensor_v[None, None, v_head_idx],
        )
        gV = cute.zipped_divide(mV, (self.D, self.BLK_KV))[
            ((None, None), (cutlass.Int32(0), cutlass.Int32(0)))
        ]
        tVsV, tVgV = cpasync.tma_partition(
            tma_atom_v,
            0,
            cute.make_layout(1),
            cute.group_modes(sV, 0, 2),
            cute.group_modes(gV, 0, 2),
        )
        v_pipeline.producer_acquire(v_producer_state)
        cute.copy(
            tma_atom_v,
            tVgV,
            tVsV,
            tma_bar_ptr=v_pipeline.producer_get_barrier(v_producer_state),
        )
        v_pipeline.producer_commit(v_producer_state)
        v_producer_state.advance()
        return q_producer_state, k_producer_state, v_producer_state

    # ─── load_alpha ───────────────────────────────────────────────────────────
    # Translates FlatMainloopTmaWarpSpecializedDeltaRule::load_alpha (scalar load).
    # Caller must sync before calling AlphaProcessor on the loaded data.

    @cute.jit
    def load_alpha(
        self,
        sAlpha: cute.Tensor,
        g_alpha: cute.Tensor,
        blk_tok: cutlass.Int32,
        tok_end,
        sab_head_idx: cutlass.Int32,
        num_sab_heads: cutlass.Int32,
        alpha_stage: cutlass.Int32,
    ):
        lane_id = cute.arch.lane_idx()
        sAlpha_k = sAlpha[None, None, alpha_stage]
        num_iters = self.BLK_Q // 32
        for i in cutlass.range_constexpr(num_iters):
            row = cutlass.Int32(i * 32) + lane_id
            tok = blk_tok + row
            if tok < tok_end:
                sAlpha_k[row, AlphaProcessor.CUMSUM_LOG] = g_alpha[
                    tok * num_sab_heads + sab_head_idx
                ]
            else:
                sAlpha_k[row, AlphaProcessor.CUMSUM_LOG] = cutlass.Float32(1.0)

    # ─── load_beta ────────────────────────────────────────────────────────────
    # Translates FlatMainloopTmaWarpSpecializedDeltaRule::load_beta.

    @cute.jit
    def load_beta(
        self,
        sBeta: cute.Tensor,
        g_beta: cute.Tensor,
        blk_tok: cutlass.Int32,
        tok_end,
        sab_head_idx: cutlass.Int32,
        num_sab_heads: cutlass.Int32,
        beta_stage: cutlass.Int32,
    ):
        lane_id = cute.arch.lane_idx()
        sBeta_k = sBeta[None, beta_stage]
        num_iters = self.BLK_KV // 32
        for i in cutlass.range_constexpr(num_iters):
            row = cutlass.Int32(i * 32) + lane_id
            tok = blk_tok + row
            if tok < tok_end:
                sBeta_k[row] = g_beta[tok * num_sab_heads + sab_head_idx]
            else:
                sBeta_k[row] = cutlass.Float32(0.0)

    # ─── kv_load / kv_store ───────────────────────────────────────────────────

    @cute.jit
    def kv_load(
        self,
        tKVrKV: cute.Tensor,
        gKV: cute.Tensor,
        kv_tiled_mma,
        thread_idx: cutlass.Int32,
    ):
        copy_atom_kv = cute.make_copy_atom(
            cute.nvgpu.CopyUniversalOp(), gKV.element_type
        )
        tiled_copy_kv = cute.make_tiled_copy_C(copy_atom_kv, kv_tiled_mma)
        thr_copy_kv = tiled_copy_kv.get_slice(thread_idx)
        tKVgKV = thr_copy_kv.partition_S(select_tensor_10(gKV))
        tKVrKV_storage = cute.make_rmem_tensor_like(tKVrKV, gKV.element_type)
        cute.copy(tiled_copy_kv, tKVgKV, tKVrKV_storage)
        tKVrKV.store(tKVrKV_storage.load().to(self.acc_dtype))

    @cute.jit
    def kv_store(
        self,
        tKVrKV: cute.Tensor,
        gKV: cute.Tensor,
        kv_tiled_mma,
        thread_idx: cutlass.Int32,
    ):
        copy_atom_kv = cute.make_copy_atom(
            cute.nvgpu.CopyUniversalOp(), gKV.element_type
        )
        tiled_copy_kv = cute.make_tiled_copy_C(copy_atom_kv, kv_tiled_mma)
        thr_copy_kv = tiled_copy_kv.get_slice(thread_idx)
        tKVgKV = thr_copy_kv.partition_D(select_tensor_10(gKV))
        tKVrKV_storage = cute.make_rmem_tensor_like(tKVrKV, gKV.element_type)
        tKVrKV_storage.store(tKVrKV.load().to(gKV.element_type))
        cute.copy(tiled_copy_kv, tKVrKV_storage, tKVgKV)

    @cute.jit
    def maybe_store_checkpoint(
        self,
        tKVrKV: cute.Tensor,
        g_state_checkpoints: cute.Tensor,
        checkpoint_cu_starts: cute.Tensor,
        checkpoint_every_n_tokens: cutlass.Int32,
        kv_tiled_mma,
        thread_idx: cutlass.Int32,
        seq_idx: cutlass.Int32,
        o_head_idx: cutlass.Int32,
        num_sab_heads: cutlass.Int32,
        total_checkpoints: cutlass.Int32,
        block_end: cutlass.Int32,
        seq_len: cutlass.Int32,
    ):
        if cutlass.const_expr(self.needs_checkpointing):
            if (
                block_end <= seq_len
                and block_end % checkpoint_every_n_tokens == cutlass.Int32(0)
            ):
                checkpoint_idx = (
                    cutlass.Int32(checkpoint_cu_starts[seq_idx])
                    + block_end // checkpoint_every_n_tokens
                    - cutlass.Int32(1)
                )
                checkpoint_layout = cute.make_ordered_layout(
                    (self.D, self.D, num_sab_heads, total_checkpoints),
                    order=(0, 1, 2, 3),
                )
                mCheckpoint = cute.make_tensor(
                    g_state_checkpoints.iterator, checkpoint_layout
                )
                gCheckpointKV = mCheckpoint[None, None, o_head_idx, checkpoint_idx]
                self.kv_store(tKVrKV, gCheckpointKV, kv_tiled_mma, thread_idx)

    # ─── compute_loop_body ───────────────────────────────────────────────────
    # Translates the C++ compute_loop_body lambda captured inside compute().
    # Called by Math WGs (tidx >= 128) for one block iteration.

    @cute.jit
    def compute_loop_body(
        self,
        # Smem tensors (staged; caller indexes the active stage)
        sQ_SD: cute.Tensor,  # (BlkQ, D, StagesQ)  – row-major atom, swizzled
        sK_SD: cute.Tensor,  # (BlkKV, D, StagesK) – same atom
        sK_DS: cute.Tensor,  # (D, BlkKV, StagesK) – K transposed
        sV_DS: cute.Tensor,  # (D, BlkKV, StagesV) – V transposed
        sQK: cute.Tensor,  # (BlkQ, BlkKV, StagesQK)
        sKK_inv: cute.Tensor,  # (BlkKV, BlkKV, StagesKK)
        sKK_opd: cute.Tensor,  # sKK_inv storage recast as Element
        sO: cute.Tensor,  # O output smem (staged)
        sAlpha: cute.Tensor,  # (BlkQ, AlphaProcessor.NUM_CHANNELS, StagesAlpha) or zero-shaped
        kv_tiled_mma,
        # Mainloop pipelines and active read states
        q_pipeline,
        q_consumer_state,
        k_pipeline,
        k_consumer_state,
        v_pipeline,
        v_consumer_state,
        o_pipeline,
        o_producer_state,
        qk_pipeline,
        qk_consumer_state,
        kk_pipeline,
        kk_consumer_state,
        alpha_pipeline,
        alpha_consumer_state,
        # Compile-time flags
        is_first_block: bool,
        is_final_block: bool,
        # Valid token count for masking on final block
        B: cutlass.Int32,
        # Running KV state (D×D fp32, in registers across all blocks)
        tKVrKV: cute.Tensor,
        # Scale factor
        scale: cutlass.Float32,
        # WG role: MathWarpGroupRole.STATE0 or MathWarpGroupRole.STATE1.
        wg_idx: cutlass.Int32,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        thread_idx = tidx - cutlass.Int32(128)  # relative to compute threads
        # ── TiledMMAs ─────────────────────────────────────────────────────────
        blk_q = cute.size(sQ_SD, mode=[0])
        blk_kv = cute.size(sK_SD, mode=[0])
        d = cute.size(sQ_SD, mode=[1])
        mma_atom_o1 = cute.make_mma_atom(
            warpgroup.MmaF16BF16Op(
                self.dtype,
                self.acc_dtype,
                (64, blk_q, 16),
                warpgroup.OperandSource.RMEM,
                cute.nvgpu.OperandMajorMode.K,
                cute.nvgpu.OperandMajorMode.K,
            )
        )
        mma_atom_o2 = cute.make_mma_atom(
            warpgroup.MmaF16BF16Op(
                self.dtype,
                self.acc_dtype,
                (64, blk_q, 16),
                warpgroup.OperandSource.RMEM,
                cute.nvgpu.OperandMajorMode.K,
                cute.nvgpu.OperandMajorMode.K,
            )
        )
        mma_atom_sk = cute.make_mma_atom(
            warpgroup.MmaF16BF16Op(
                self.dtype,
                self.acc_dtype,
                (64, blk_kv, 16),
                warpgroup.OperandSource.RMEM,
                cute.nvgpu.OperandMajorMode.K,
                cute.nvgpu.OperandMajorMode.K,
            )
        )
        mma_atom_newv = cute.make_mma_atom(
            warpgroup.MmaF16BF16Op(
                self.dtype,
                self.acc_dtype,
                (64, blk_kv, 16),
                warpgroup.OperandSource.RMEM,
                cute.nvgpu.OperandMajorMode.K,
                cute.nvgpu.OperandMajorMode.K,
            )
        )

        # O1/O2/SK/NewV: two state warpgroups cooperate as in the C++ Hopper GMMA path.
        o1_tiled_mma = cute.make_tiled_mma(mma_atom_o1, cute.make_layout((2, 1, 1)))
        o2_tiled_mma = cute.make_tiled_mma(mma_atom_o2, cute.make_layout((2, 1, 1)))
        sk_tiled_mma = cute.make_tiled_mma(mma_atom_sk, cute.make_layout((2, 1, 1)))
        newv_tiled_mma = cute.make_tiled_mma(mma_atom_newv, cute.make_layout((2, 1, 1)))

        # ── Thread slices ─────────────────────────────────────────────────────
        sk_thr_mma = sk_tiled_mma.get_slice(thread_idx)
        newv_thr_mma = newv_tiled_mma.get_slice(thread_idx)
        o1_thr_mma = o1_tiled_mma.get_slice(thread_idx)
        o2_thr_mma = o2_tiled_mma.get_slice(thread_idx)
        kv_thr_mma = kv_tiled_mma.get_slice(thread_idx)

        # ── Copy atoms ────────────────────────────────────────────────────────
        ldsm_t4 = cute.make_copy_atom(
            warp.LdMatrix8x8x16bOp(transpose=True, num_matrices=4), self.dtype
        )

        # ── SK copies ─────────────────────────────────────────────────────────
        # SK C: V loaded from sV_DS (col-major D×BlkKV) with LDSM_T.
        sk_tiled_copy_C = cute.make_tiled_copy_C(ldsm_t4, sk_tiled_mma)
        sk_thr_copy_C = sk_tiled_copy_C.get_slice(thread_idx)
        tSKsK = sk_thr_mma.partition_B(sK_SD)
        tSKrK = sk_thr_mma.make_fragment_B(tSKsK)

        # ── NewV copies ───────────────────────────────────────────────────────
        tNewVsB = newv_thr_mma.partition_B(sKK_opd)
        tNewVrB = newv_thr_mma.make_fragment_B(tNewVsB)

        # ── KV copies ─────────────────────────────────────────────────────────
        tKVsK = kv_thr_mma.partition_B(sK_DS)
        tKVrK = kv_thr_mma.make_fragment_B(tKVsK)

        # ── O1/O2 copies ──────────────────────────────────────────────────────
        tOsQ = o1_thr_mma.partition_B(sQ_SD)
        tOrQ = o1_thr_mma.make_fragment_B(tOsQ)
        tOsQK = o2_thr_mma.partition_B(sQK)
        tOrQK = o2_thr_mma.make_fragment_B(tOsQK)

        # ── O store (R→S STSM) ────────────────────────────────────────────────
        o_stsm = cute.make_copy_atom(
            warp.StMatrix8x8x16bOp(transpose=True, num_matrices=4), self.dtype
        )
        o_tiled_copy_r2s = cute.make_tiled_copy_C(o_stsm, o1_tiled_mma)
        o_thr_copy_r2s = o_tiled_copy_r2s.get_slice(thread_idx)
        tOsO = o_thr_copy_r2s.partition_D(sO)

        # ── Coordinate tensors for masking / alpha/beta indexing ──────────────
        cO = cute.make_identity_tensor((d, blk_q))
        tOcO = o1_thr_mma.partition_C(cO)
        cSK = cute.make_identity_tensor((d, blk_kv))
        tSKcSK = sk_thr_mma.partition_C(cSK)
        cV = cute.make_identity_tensor((d, blk_kv))
        tKVcV = kv_thr_mma.partition_A(cV)

        # ── O1: KV_state @ Q (both state WGs, skip on first block) ───────────
        q_pipeline.consumer_wait(q_consumer_state)
        if cutlass.const_expr(self.needs_alpha):
            alpha_pipeline.consumer_wait(alpha_consumer_state)
            cute.arch.fence_view_async_shared()
        tOrO = o1_thr_mma.make_fragment_C(o1_thr_mma.partition_shape_C((d, blk_q)))
        if cutlass.const_expr(not is_first_block):
            tOrKV = SM90.make_acc_into_op(tKVrKV, o1_tiled_mma, self.dtype)
            SM90.warpgroup_fence_operand(tOrKV)
            SM90.warpgroup_fence_operand(tOrO)
            cute.nvgpu.warpgroup.fence()
            self._math_order_wait(wg_idx)
            SM90.wgmma_gemm_zero_acc(
                o1_tiled_mma,
                tOrO,
                tOrKV,
                tOrQ[None, None, None, q_consumer_state.index],
            )
            cute.nvgpu.warpgroup.commit_group()
            self._math_order_notify(wg_idx)
            cute.nvgpu.warpgroup.wait_group(0)
            self.o1_epi(tOrO, tOcO, sAlpha, alpha_consumer_state.index, scale)
        q_pipeline.consumer_release(q_consumer_state)
        q_consumer_state.advance()

        # ── SK: KV_state @ K^T (result negated below via V - SK) ─────────────
        k_pipeline.consumer_wait(k_consumer_state)
        tSKrSK = sk_thr_mma.make_fragment_C(sk_thr_mma.partition_shape_C((d, blk_kv)))
        if cutlass.const_expr(not is_first_block):
            tSKrS = SM90.make_acc_into_op(tKVrKV, sk_tiled_mma, self.dtype)
            SM90.warpgroup_fence_operand(tSKrSK)
            SM90.warpgroup_fence_operand(tSKrS)
            cute.nvgpu.warpgroup.fence()
            self._math_order_wait(wg_idx)
            SM90.wgmma_gemm_zero_acc(
                sk_tiled_mma,
                tSKrSK,
                tSKrS,
                tSKrK[None, None, None, k_consumer_state.index],
            )
            cute.nvgpu.warpgroup.commit_group()
            self._math_order_notify(wg_idx)
            cute.nvgpu.warpgroup.wait_group(0)

        # ── Load V from smem ──────────────────────────────────────────────────
        v_pipeline.consumer_wait(v_consumer_state)
        tSKrV = self.sk_load_v(
            tSKrSK,
            sV_DS,
            sk_tiled_copy_C,
            sk_thr_copy_C,
            v_consumer_state.index,
        )

        # sk_epi + V - SK  (SK=0 on first block, so V - SK = V)
        if cutlass.const_expr(not is_first_block):
            self.sk_epi(tSKrSK, tSKcSK, sAlpha, alpha_consumer_state.index)
            for i in cutlass.range_constexpr(cute.size(tSKrV)):
                tSKrV[i] = tSKrV[i] - self.dtype(tSKrSK[i])

        # ── NewV = (V - SK) @ T^T  (ordered: WG0 first) ──────────────────────
        tNewVrA = SM90.make_acc_into_op(tSKrV, newv_tiled_mma, self.dtype)
        tNewVrC = newv_thr_mma.make_fragment_C(
            newv_thr_mma.partition_shape_C((d, blk_kv))
        )
        kk_pipeline.consumer_wait(kk_consumer_state)
        SM90.warpgroup_fence_operand(tNewVrA)
        SM90.warpgroup_fence_operand(tNewVrC)
        cute.nvgpu.warpgroup.fence()
        self._math_order_wait(wg_idx)
        SM90.wgmma_gemm_zero_acc(
            newv_tiled_mma,
            tNewVrC,
            tNewVrA,
            tNewVrB[None, None, None, kk_consumer_state.index],
        )
        cute.nvgpu.warpgroup.commit_group()
        self._math_order_notify(wg_idx)
        cute.nvgpu.warpgroup.wait_group(0)
        v_pipeline.consumer_release(v_consumer_state)
        v_consumer_state.advance()
        kk_pipeline.consumer_release(kk_consumer_state)
        kk_consumer_state.advance()

        # ── O2 = O1 + NewV @ QK  (ordered: WG0 first) ────────────────────────
        tOrV_or_tKVrV = SM90.make_acc_into_op(tNewVrC, kv_tiled_mma, self.dtype)
        qk_pipeline.consumer_wait(qk_consumer_state)
        SM90.warpgroup_fence_operand(tOrV_or_tKVrV)
        SM90.warpgroup_fence_operand(tOrO)
        cute.nvgpu.warpgroup.fence()
        self._math_order_wait(wg_idx)
        SM90.wgmma_gemm(
            o2_tiled_mma,
            tOrO,
            tOrV_or_tKVrV,
            tOrQK[None, None, None, qk_consumer_state.index],
            not is_first_block,
        )
        cute.nvgpu.warpgroup.commit_group()
        self._math_order_notify(wg_idx)
        cute.nvgpu.warpgroup.wait_group(0)
        qk_pipeline.consumer_release(qk_consumer_state)
        qk_consumer_state.advance()

        # ── O store to smem ───────────────────────────────────────────────────
        o_pipeline.producer_acquire(o_producer_state)
        self.o_store(
            tOrO,
            tOsO[None, None, None, o_producer_state.index],
            o_tiled_copy_r2s,
            o_thr_copy_r2s,
        )
        o_pipeline.producer_commit(o_producer_state)
        o_producer_state.advance()

        # ── KV state update ───────────────────────────────────────────────────
        block_coeff = cutlass.Float32(1.0)
        if cutlass.const_expr(self.needs_alpha):
            block_coeff = cutlass.Float32(
                sAlpha[
                    B - cutlass.Int32(1),
                    AlphaProcessor.CUMPROD,
                    alpha_consumer_state.index,
                ]
            )

        for i in cutlass.range(cute.size(tKVrKV), unroll_full=True):
            tKVrKV[i] = block_coeff * tKVrKV[i]

        self.kv_decay_v(
            tOrV_or_tKVrV, tKVcV, sAlpha, alpha_consumer_state.index, is_final_block, B
        )

        # KV += NewV @ K
        SM90.warpgroup_fence_operand(tOrV_or_tKVrV)
        SM90.warpgroup_fence_operand(tKVrKV)
        cute.nvgpu.warpgroup.fence()
        self._math_order_wait(wg_idx)
        SM90.wgmma_gemm(
            kv_tiled_mma,
            tKVrKV,
            tOrV_or_tKVrV,
            tKVrK[None, None, None, k_consumer_state.index],
            True,
        )
        cute.nvgpu.warpgroup.commit_group()
        self._math_order_notify(wg_idx)
        cute.nvgpu.warpgroup.wait_group(0)
        k_pipeline.consumer_release(k_consumer_state)
        k_consumer_state.advance()
        if cutlass.const_expr(self.needs_alpha):
            alpha_pipeline.consumer_release(alpha_consumer_state)
            alpha_consumer_state.advance()
        return (
            q_consumer_state,
            k_consumer_state,
            v_consumer_state,
            o_producer_state,
            qk_consumer_state,
            kk_consumer_state,
            alpha_consumer_state,
        )

    # ─── Warp role entry points ──────────────────────────────────────────────
    # The current DSL bridge still uses CTA-wide sync epochs, but each role owns
    # its own loop, matching the C++ warp-specialized dispatch shape.

    @cute.jit
    def run_load_qkv_role(
        self,
        sQ_SD: cute.Tensor,
        sK_DS: cute.Tensor,
        sV_DS: cute.Tensor,
        tma_atom_q: cute.CopyAtom,
        tma_tensor_q: cute.Tensor,
        tma_atom_k: cute.CopyAtom,
        tma_tensor_k: cute.Tensor,
        tma_atom_v: cute.CopyAtom,
        tma_tensor_v: cute.Tensor,
        q_pipeline,
        k_pipeline,
        v_pipeline,
        num_blocks: cutlass.Int32,
        tok_start,
        q_head_idx: cutlass.Int32,
        k_head_idx: cutlass.Int32,
        v_head_idx: cutlass.Int32,
    ):
        q_producer_state = pipeline.make_pipeline_state(
            pipeline.PipelineUserType.Producer, self.q_stage
        )
        k_producer_state = pipeline.make_pipeline_state(
            pipeline.PipelineUserType.Producer, self.k_stage
        )
        v_producer_state = pipeline.make_pipeline_state(
            pipeline.PipelineUserType.Producer, self.v_stage
        )
        for blk in cutlass.range(num_blocks, unroll=1):
            (
                q_producer_state,
                k_producer_state,
                v_producer_state,
            ) = self.load_qkv_tma(
                sQ_SD,
                sK_DS,
                sV_DS,
                tma_atom_q,
                tma_tensor_q,
                tma_atom_k,
                tma_tensor_k,
                tma_atom_v,
                tma_tensor_v,
                q_pipeline,
                q_producer_state,
                k_pipeline,
                k_producer_state,
                v_pipeline,
                v_producer_state,
                blk,
                tok_start,
                q_head_idx,
                k_head_idx,
                v_head_idx,
            )

    @cute.jit
    def run_load_alpha_role(
        self,
        sAlpha: cute.Tensor,
        g_alpha: cute.Tensor,
        alpha_pipeline,
        scale: cutlass.Float32,
        num_blocks: cutlass.Int32,
        tok_start,
        tok_end,
        sab_head_idx: cutlass.Int32,
        num_sab_heads: cutlass.Int32,
    ):
        alpha_producer_state = pipeline.make_pipeline_state(
            pipeline.PipelineUserType.Producer, self.alpha_beta_stage
        )
        for blk in cutlass.range(num_blocks, unroll=1):
            blk_tok = tok_start + blk * cutlass.Int32(self.BLK_Q)
            if cutlass.const_expr(self.needs_alpha):
                alpha_pipeline.producer_acquire(alpha_producer_state)
                cute.arch.fence_view_async_shared()
                self.load_alpha(
                    sAlpha,
                    g_alpha,
                    blk_tok,
                    tok_end,
                    sab_head_idx,
                    num_sab_heads,
                    alpha_producer_state.index,
                )
                AlphaProcessor().run(
                    sAlpha[None, None, alpha_producer_state.index], scale
                )
                cute.arch.fence_view_async_shared()
                alpha_pipeline.producer_commit(alpha_producer_state)
                alpha_producer_state.advance()

    @cute.jit
    def run_load_beta_role(
        self,
        sBeta: cute.Tensor,
        g_beta: cute.Tensor,
        beta_pipeline,
        num_blocks: cutlass.Int32,
        tok_start,
        tok_end,
        sab_head_idx: cutlass.Int32,
        num_sab_heads: cutlass.Int32,
    ):
        beta_producer_state = pipeline.make_pipeline_state(
            pipeline.PipelineUserType.Producer, self.alpha_beta_stage
        )
        for blk in cutlass.range(num_blocks, unroll=1):
            blk_tok = tok_start + blk * cutlass.Int32(self.BLK_KV)
            if cutlass.const_expr(self.needs_beta):
                beta_pipeline.producer_acquire(beta_producer_state)
                cute.arch.fence_view_async_shared()
                self.load_beta(
                    sBeta,
                    g_beta,
                    blk_tok,
                    tok_end,
                    sab_head_idx,
                    num_sab_heads,
                    beta_producer_state.index,
                )
                cute.arch.fence_view_async_shared()
                beta_pipeline.producer_commit(beta_producer_state)
                beta_producer_state.advance()

    @cute.jit
    def run_state_math_role(
        self,
        sQ_SD: cute.Tensor,
        sK_SD: cute.Tensor,
        sK_DS: cute.Tensor,
        sV_DS: cute.Tensor,
        sQK: cute.Tensor,
        sKK_inv: cute.Tensor,
        sKK_opd: cute.Tensor,
        sO: cute.Tensor,
        sAlpha: cute.Tensor,
        q_pipeline,
        k_pipeline,
        v_pipeline,
        o_pipeline,
        qk_pipeline,
        kk_pipeline,
        alpha_pipeline,
        g_state: cute.Tensor,
        g_init_state: cute.Tensor,
        g_state_indices: cute.Tensor,
        g_state_checkpoints: cute.Tensor,
        checkpoint_cu_starts: cute.Tensor,
        work_desc: WorkDesc,
        scale: cutlass.Float32,
        wg_idx: cutlass.Int32,
        math_tidx: cutlass.Int32,
        num_blocks: cutlass.Int32,
        num_q_heads: cutlass.Int32,
        num_v_heads: cutlass.Int32,
        num_sab_heads: cutlass.Int32,
        num_seqs: cutlass.Int32,
        total_checkpoints: cutlass.Int32,
        checkpoint_every_n_tokens: cutlass.Int32,
    ):
        self._math_order_init(wg_idx)
        q_consumer_state = pipeline.make_pipeline_state(
            pipeline.PipelineUserType.Consumer, self.q_stage
        )
        k_consumer_state = pipeline.make_pipeline_state(
            pipeline.PipelineUserType.Consumer, self.k_stage
        )
        v_consumer_state = pipeline.make_pipeline_state(
            pipeline.PipelineUserType.Consumer, self.v_stage
        )
        o_producer_state = pipeline.make_pipeline_state(
            pipeline.PipelineUserType.Producer, self.o_stage
        )
        qk_consumer_state = pipeline.make_pipeline_state(
            pipeline.PipelineUserType.Consumer, self.qk_stage
        )
        kk_consumer_state = pipeline.make_pipeline_state(
            pipeline.PipelineUserType.Consumer, self.kk_stage
        )
        alpha_consumer_state = pipeline.make_pipeline_state(
            pipeline.PipelineUserType.Consumer, self.alpha_beta_stage
        )

        kv_tiled_mma = cute.make_tiled_mma(
            cute.make_mma_atom(
                warpgroup.MmaF16BF16Op(
                    self.dtype,
                    self.acc_dtype,
                    (64, self.D, 16),
                    warpgroup.OperandSource.RMEM,
                    cute.nvgpu.OperandMajorMode.K,
                    cute.nvgpu.OperandMajorMode.MN,
                )
            ),
            cute.make_layout((2, 1, 1)),
        )
        kv_thr_mma = kv_tiled_mma.get_slice(math_tidx)
        tKVrKV = kv_thr_mma.make_fragment_C(
            kv_thr_mma.partition_shape_C((self.D, self.D))
        )
        tKVrKV.fill(self.acc_dtype(0.0))

        packed_state_layout = cute.make_ordered_layout(
            (self.D, self.D, num_sab_heads, num_seqs), order=(0, 1, 2, 3)
        )
        state_ref_shape = (g_state.shape[0], g_state.shape[1], self.D, self.D)
        state_ref_layout = cute.make_layout(state_ref_shape, stride=g_state.stride)
        indexed_state_layout = cute.select(state_ref_layout, mode=[3, 2, 1, 0])
        state_idx = work_desc.seq_idx
        if cutlass.const_expr(self.use_state_indices):
            state_idx = cutlass.Int32(g_state_indices[work_desc.seq_idx])
            state_layout = indexed_state_layout
        else:
            state_layout = packed_state_layout
        o_head_idx = work_desc.o_head_idx(num_q_heads, num_v_heads)
        mState = cute.make_tensor(g_state.iterator, state_layout)
        gStateKV = mState[None, None, o_head_idx, state_idx]
        if cutlass.const_expr(self.needs_init_state):
            init_state_ref_layout = cute.make_layout(
                state_ref_shape, stride=g_init_state.stride
            )
            indexed_init_state_layout = cute.select(
                init_state_ref_layout, mode=[3, 2, 1, 0]
            )
            if cutlass.const_expr(self.use_state_indices):
                init_state_layout = indexed_init_state_layout
            else:
                init_state_layout = packed_state_layout
            mInitState = cute.make_tensor(g_init_state.iterator, init_state_layout)
            gInitKV = mInitState[None, None, o_head_idx, state_idx]
            self.kv_load(tKVrKV, gInitKV, kv_tiled_mma, math_tidx)

        first_B = work_desc.seq_len
        if first_B > cutlass.Int32(self.BLK_KV):
            first_B = cutlass.Int32(self.BLK_KV)
        if cutlass.const_expr(self.needs_init_state):
            (
                q_consumer_state,
                k_consumer_state,
                v_consumer_state,
                o_producer_state,
                qk_consumer_state,
                kk_consumer_state,
                alpha_consumer_state,
            ) = self.compute_loop_body(
                sQ_SD,
                sK_SD,
                sK_DS,
                sV_DS,
                sQK,
                sKK_inv,
                sKK_opd,
                sO,
                sAlpha,
                kv_tiled_mma,
                q_pipeline,
                q_consumer_state,
                k_pipeline,
                k_consumer_state,
                v_pipeline,
                v_consumer_state,
                o_pipeline,
                o_producer_state,
                qk_pipeline,
                qk_consumer_state,
                kk_pipeline,
                kk_consumer_state,
                alpha_pipeline,
                alpha_consumer_state,
                False,
                True,
                first_B,
                tKVrKV,
                scale,
                wg_idx,
            )
        else:
            (
                q_consumer_state,
                k_consumer_state,
                v_consumer_state,
                o_producer_state,
                qk_consumer_state,
                kk_consumer_state,
                alpha_consumer_state,
            ) = self.compute_loop_body(
                sQ_SD,
                sK_SD,
                sK_DS,
                sV_DS,
                sQK,
                sKK_inv,
                sKK_opd,
                sO,
                sAlpha,
                kv_tiled_mma,
                q_pipeline,
                q_consumer_state,
                k_pipeline,
                k_consumer_state,
                v_pipeline,
                v_consumer_state,
                o_pipeline,
                o_producer_state,
                qk_pipeline,
                qk_consumer_state,
                kk_pipeline,
                kk_consumer_state,
                alpha_pipeline,
                alpha_consumer_state,
                True,
                True,
                first_B,
                tKVrKV,
                scale,
                wg_idx,
            )
        self.maybe_store_checkpoint(
            tKVrKV,
            g_state_checkpoints,
            checkpoint_cu_starts,
            checkpoint_every_n_tokens,
            kv_tiled_mma,
            math_tidx,
            work_desc.seq_idx,
            o_head_idx,
            num_sab_heads,
            total_checkpoints,
            cutlass.Int32(self.BLK_KV),
            work_desc.seq_len,
        )

        for blk in cutlass.range(
            cutlass.Int32(1), num_blocks - cutlass.Int32(1), cutlass.Int32(1), unroll=1
        ):
            (
                q_consumer_state,
                k_consumer_state,
                v_consumer_state,
                o_producer_state,
                qk_consumer_state,
                kk_consumer_state,
                alpha_consumer_state,
            ) = self.compute_loop_body(
                sQ_SD,
                sK_SD,
                sK_DS,
                sV_DS,
                sQK,
                sKK_inv,
                sKK_opd,
                sO,
                sAlpha,
                kv_tiled_mma,
                q_pipeline,
                q_consumer_state,
                k_pipeline,
                k_consumer_state,
                v_pipeline,
                v_consumer_state,
                o_pipeline,
                o_producer_state,
                qk_pipeline,
                qk_consumer_state,
                kk_pipeline,
                kk_consumer_state,
                alpha_pipeline,
                alpha_consumer_state,
                False,
                False,
                cutlass.Int32(self.BLK_KV),
                tKVrKV,
                scale,
                wg_idx,
            )
            self.maybe_store_checkpoint(
                tKVrKV,
                g_state_checkpoints,
                checkpoint_cu_starts,
                checkpoint_every_n_tokens,
                kv_tiled_mma,
                math_tidx,
                work_desc.seq_idx,
                o_head_idx,
                num_sab_heads,
                total_checkpoints,
                (blk + cutlass.Int32(1)) * cutlass.Int32(self.BLK_KV),
                work_desc.seq_len,
            )

        if num_blocks != cutlass.Int32(1):
            last_blk = num_blocks - cutlass.Int32(1)
            last_B = work_desc.seq_len - last_blk * cutlass.Int32(self.BLK_KV)
            (
                q_consumer_state,
                k_consumer_state,
                v_consumer_state,
                o_producer_state,
                qk_consumer_state,
                kk_consumer_state,
                alpha_consumer_state,
            ) = self.compute_loop_body(
                sQ_SD,
                sK_SD,
                sK_DS,
                sV_DS,
                sQK,
                sKK_inv,
                sKK_opd,
                sO,
                sAlpha,
                kv_tiled_mma,
                q_pipeline,
                q_consumer_state,
                k_pipeline,
                k_consumer_state,
                v_pipeline,
                v_consumer_state,
                o_pipeline,
                o_producer_state,
                qk_pipeline,
                qk_consumer_state,
                kk_pipeline,
                kk_consumer_state,
                alpha_pipeline,
                alpha_consumer_state,
                False,
                True,
                last_B,
                tKVrKV,
                scale,
                wg_idx,
            )
            self.maybe_store_checkpoint(
                tKVrKV,
                g_state_checkpoints,
                checkpoint_cu_starts,
                checkpoint_every_n_tokens,
                kv_tiled_mma,
                math_tidx,
                work_desc.seq_idx,
                o_head_idx,
                num_sab_heads,
                total_checkpoints,
                (last_blk + cutlass.Int32(1)) * cutlass.Int32(self.BLK_KV),
                work_desc.seq_len,
            )
        self.kv_store(tKVrKV, gStateKV, kv_tiled_mma, math_tidx)

    @cute.jit
    def run_aux_loop_body(
        self,
        sQK: cute.Tensor,
        sKK_inv: cute.Tensor,
        sKK_opd: cute.Tensor,
        sAlpha: cute.Tensor,
        sBeta: cute.Tensor,
        q_pipeline,
        q_consumer_state,
        k_pipeline,
        k_consumer_state,
        qk_pipeline,
        qk_producer_state,
        kk_pipeline,
        kk_producer_state,
        alpha_pipeline,
        alpha_consumer_state,
        beta_pipeline,
        beta_consumer_state,
        work_desc: WorkDesc,
        scale: cutlass.Float32,
        blk: cutlass.Int32,
        is_final_block: bool,
        qk_tiled_mma,
        kk_tiled_mma,
        tQKrQ: cute.Tensor,
        tQKrK: cute.Tensor,
        tKKrA: cute.Tensor,
        tKKrB: cute.Tensor,
        tQKcMqk: cute.Tensor,
        tKKcMkk: cute.Tensor,
        aux_tidx: cutlass.Int32,
    ):
        B = cutlass.Int32(self.BLK_KV)
        if cutlass.const_expr(is_final_block):
            B = work_desc.seq_len - blk * cutlass.Int32(self.BLK_KV)

        k_pipeline.consumer_wait(k_consumer_state)

        tKKrKK = kk_tiled_mma.get_slice(aux_tidx).make_fragment_C(
            kk_tiled_mma.get_slice(aux_tidx).partition_shape_C(
                (self.BLK_KV, self.BLK_KV)
            )
        )
        cute.nvgpu.warpgroup.fence()
        SM90.wgmma_gemm_zero_acc(
            kk_tiled_mma,
            tKKrKK,
            tKKrA[None, None, None, k_consumer_state.index],
            tKKrB[None, None, None, k_consumer_state.index],
        )
        cute.nvgpu.warpgroup.commit_group()

        q_pipeline.consumer_wait(q_consumer_state)
        tQKrQK = qk_tiled_mma.get_slice(aux_tidx).make_fragment_C(
            qk_tiled_mma.get_slice(aux_tidx).partition_shape_C(
                (self.BLK_Q, self.BLK_KV)
            )
        )
        cute.nvgpu.warpgroup.fence()
        SM90.wgmma_gemm_zero_acc(
            qk_tiled_mma,
            tQKrQK,
            tQKrQ[None, None, None, q_consumer_state.index],
            tQKrK[None, None, None, k_consumer_state.index],
        )
        cute.nvgpu.warpgroup.commit_group()
        cute.nvgpu.warpgroup.wait_group(0)

        k_pipeline.consumer_release(k_consumer_state)
        k_consumer_state.advance()
        q_pipeline.consumer_release(q_consumer_state)
        q_consumer_state.advance()

        if cutlass.const_expr(self.needs_alpha):
            alpha_pipeline.consumer_wait(alpha_consumer_state)
        if cutlass.const_expr(self.needs_beta):
            beta_pipeline.consumer_wait(beta_consumer_state)
        cute.arch.fence_view_async_shared()

        self.qk_and_kk_epi(
            tQKrQK,
            tKKrKK,
            tQKcMqk,
            tKKcMkk,
            sAlpha,
            sBeta,
            alpha_consumer_state.index,
            beta_consumer_state.index,
            is_final_block,
            B,
            scale,
        )

        kk_pipeline.producer_acquire(kk_producer_state)
        self._kk_store_and_inv(
            tKKrKK,
            kk_tiled_mma,
            aux_tidx,
            sKK_inv[None, None, kk_producer_state.index],
            sKK_opd[None, None, kk_producer_state.index],
            sBeta,
            beta_consumer_state.index,
            tKKcMkk,
        )
        cute.arch.fence_view_async_shared()
        kk_pipeline.producer_commit(kk_producer_state)
        kk_producer_state.advance()

        qk_pipeline.producer_acquire(qk_producer_state)
        self.qk_store(
            tQKrQK,
            sQK[None, None, qk_producer_state.index],
            qk_tiled_mma,
            aux_tidx,
        )
        cute.arch.fence_view_async_shared()
        qk_pipeline.producer_commit(qk_producer_state)
        qk_producer_state.advance()

        if cutlass.const_expr(self.needs_alpha):
            alpha_pipeline.consumer_release(alpha_consumer_state)
            alpha_consumer_state.advance()
        if cutlass.const_expr(self.needs_beta):
            beta_pipeline.consumer_release(beta_consumer_state)
            beta_consumer_state.advance()

        return (
            q_consumer_state,
            k_consumer_state,
            qk_producer_state,
            kk_producer_state,
            alpha_consumer_state,
            beta_consumer_state,
        )

    @cute.jit
    def run_aux_math_role(
        self,
        sQ_SD: cute.Tensor,
        sK_SD: cute.Tensor,
        sQK: cute.Tensor,
        sKK_inv: cute.Tensor,
        sKK_opd: cute.Tensor,
        sAlpha: cute.Tensor,
        sBeta: cute.Tensor,
        q_pipeline,
        k_pipeline,
        qk_pipeline,
        kk_pipeline,
        alpha_pipeline,
        beta_pipeline,
        work_desc: WorkDesc,
        scale: cutlass.Float32,
        math_tidx: cutlass.Int32,
        num_blocks: cutlass.Int32,
    ):
        aux_tidx = math_tidx % cutlass.Int32(128)

        qk_tiled_mma = cute.make_tiled_mma(
            cute.make_mma_atom(
                warpgroup.MmaF16BF16Op(
                    self.dtype,
                    self.acc_dtype,
                    (self.BLK_Q, self.BLK_KV, 16),
                    warpgroup.OperandSource.SMEM,
                    cute.nvgpu.OperandMajorMode.K,
                    cute.nvgpu.OperandMajorMode.K,
                )
            ),
            cute.make_layout((1, 1, 1)),
        )
        kk_tiled_mma = cute.make_tiled_mma(
            cute.make_mma_atom(
                warpgroup.MmaF16BF16Op(
                    self.dtype,
                    self.acc_dtype,
                    (self.BLK_KV, self.BLK_KV, 16),
                    warpgroup.OperandSource.SMEM,
                    cute.nvgpu.OperandMajorMode.K,
                    cute.nvgpu.OperandMajorMode.K,
                )
            ),
            cute.make_layout((1, 1, 1)),
        )

        qk_thr_mma = qk_tiled_mma.get_slice(aux_tidx)
        kk_thr_mma = kk_tiled_mma.get_slice(aux_tidx)

        tQKsQ = qk_thr_mma.partition_A(sQ_SD)
        tQKsK = qk_thr_mma.partition_B(sK_SD)
        tQKrQ = qk_thr_mma.make_fragment_A(tQKsQ)
        tQKrK = qk_thr_mma.make_fragment_B(tQKsK)

        tKKsA = kk_thr_mma.partition_A(sK_SD)
        tKKsB = kk_thr_mma.partition_B(sK_SD)
        tKKrA = kk_thr_mma.make_fragment_A(tKKsA)
        tKKrB = kk_thr_mma.make_fragment_B(tKKsB)

        cMqk = cute.make_identity_tensor((self.BLK_Q, self.BLK_KV))
        tQKcMqk = qk_thr_mma.partition_C(cMqk)
        tKKcMkk = kk_thr_mma.partition_C(cMqk)

        q_consumer_state = pipeline.make_pipeline_state(
            pipeline.PipelineUserType.Consumer, self.q_stage
        )
        k_consumer_state = pipeline.make_pipeline_state(
            pipeline.PipelineUserType.Consumer, self.k_stage
        )
        qk_producer_state = pipeline.make_pipeline_state(
            pipeline.PipelineUserType.Producer, self.qk_stage
        )
        kk_producer_state = pipeline.make_pipeline_state(
            pipeline.PipelineUserType.Producer, self.kk_stage
        )
        alpha_consumer_state = pipeline.make_pipeline_state(
            pipeline.PipelineUserType.Consumer, self.alpha_beta_stage
        )
        beta_consumer_state = pipeline.make_pipeline_state(
            pipeline.PipelineUserType.Consumer, self.alpha_beta_stage
        )

        for blk in cutlass.range(num_blocks - cutlass.Int32(1), unroll=1):
            (
                q_consumer_state,
                k_consumer_state,
                qk_producer_state,
                kk_producer_state,
                alpha_consumer_state,
                beta_consumer_state,
            ) = self.run_aux_loop_body(
                sQK,
                sKK_inv,
                sKK_opd,
                sAlpha,
                sBeta,
                q_pipeline,
                q_consumer_state,
                k_pipeline,
                k_consumer_state,
                qk_pipeline,
                qk_producer_state,
                kk_pipeline,
                kk_producer_state,
                alpha_pipeline,
                alpha_consumer_state,
                beta_pipeline,
                beta_consumer_state,
                work_desc,
                scale,
                blk,
                False,
                qk_tiled_mma,
                kk_tiled_mma,
                tQKrQ,
                tQKrK,
                tKKrA,
                tKKrB,
                tQKcMqk,
                tKKcMkk,
                aux_tidx,
            )

        last_blk = num_blocks - cutlass.Int32(1)
        (
            q_consumer_state,
            k_consumer_state,
            qk_producer_state,
            kk_producer_state,
            alpha_consumer_state,
            beta_consumer_state,
        ) = self.run_aux_loop_body(
            sQK,
            sKK_inv,
            sKK_opd,
            sAlpha,
            sBeta,
            q_pipeline,
            q_consumer_state,
            k_pipeline,
            k_consumer_state,
            qk_pipeline,
            qk_producer_state,
            kk_pipeline,
            kk_producer_state,
            alpha_pipeline,
            alpha_consumer_state,
            beta_pipeline,
            beta_consumer_state,
            work_desc,
            scale,
            last_blk,
            True,
            qk_tiled_mma,
            kk_tiled_mma,
            tQKrQ,
            tQKrK,
            tKKrA,
            tKKrB,
            tQKcMqk,
            tKKcMkk,
            aux_tidx,
        )

    # ─── Kernel entry point ───────────────────────────────────────────────────

    @cute.jit
    def __call__(
        self,
        g_q: cute.Tensor,
        g_k: cute.Tensor,
        g_v: cute.Tensor,
        g_o: cute.Tensor,
        g_alpha: cute.Tensor,
        g_beta: cute.Tensor,
        g_state: cute.Tensor,
        g_init_state: cute.Tensor,
        g_state_indices: cute.Tensor,
        g_state_checkpoints: cute.Tensor,
        checkpoint_cu_starts: cute.Tensor,
        g_tensormaps: cute.Tensor,
        cu_seqlens: cute.Tensor,
        scale: cutlass.Float32,
        num_q_heads: cutlass.Int32,
        num_k_heads: cutlass.Int32,
        num_v_heads: cutlass.Int32,
        num_sab_heads: cutlass.Int32,
        num_seqs: cutlass.Int32,
        total_checkpoints: cutlass.Int32,
        checkpoint_every_n_tokens: cutlass.Int32,
        grid_x: int,
        stream,
    ):
        qkv_smem_layout_atom = warpgroup.make_smem_layout_atom(
            warpgroup.SmemLayoutAtomKind.K_SW128,
            self.dtype,
        )
        q_storage_layout = cute.coalesce(
            cute.tile_to_shape(
                qkv_smem_layout_atom,
                (self.BLK_Q, self.D, self.q_stage),
                order=(0, 1, 2),
            ),
            target_profile=(1, 1, 1),
        )
        q_smem_layout = cute.slice_(q_storage_layout, (None, None, 0))
        k_storage_layout_sd = cute.coalesce(
            cute.tile_to_shape(
                qkv_smem_layout_atom,
                (self.BLK_KV, self.D, self.k_stage),
                order=(0, 1, 2),
            ),
            target_profile=(1, 1, 1),
        )
        k_storage_layout_ds = cute.select(k_storage_layout_sd, [1, 0, 2])
        v_storage_layout_sd = cute.coalesce(
            cute.tile_to_shape(
                qkv_smem_layout_atom,
                (self.BLK_KV, self.D, self.v_stage),
                order=(0, 1, 2),
            ),
            target_profile=(1, 1, 1),
        )
        v_storage_layout_ds = cute.select(v_storage_layout_sd, [1, 0, 2])
        k_smem_layout = cute.slice_(k_storage_layout_ds, (None, None, 0))
        v_smem_layout = cute.slice_(v_storage_layout_ds, (None, None, 0))
        o_smem_layout_atom = warpgroup.make_smem_layout_atom(
            warpgroup.SmemLayoutAtomKind.MN_SW32,
            self.dtype,
        )
        o_storage_layout = cute.tile_to_shape(
            o_smem_layout_atom,
            (self.D, self.BLK_Q, self.o_stage),
            order=(1, 0, 2),
        )
        o_smem_layout = cute.slice_(o_storage_layout, (None, None, 0))

        tma_load_op = cpasync.CopyBulkTensorTileG2SOp()
        tma_atom_q, tma_tensor_q = cpasync.make_tiled_tma_atom(
            tma_load_op, g_q, q_smem_layout, (self.BLK_Q, self.D)
        )
        tma_atom_k, tma_tensor_k = cpasync.make_tiled_tma_atom(
            tma_load_op, g_k, k_smem_layout, (self.D, self.BLK_KV)
        )
        tma_atom_v, tma_tensor_v = cpasync.make_tiled_tma_atom(
            tma_load_op, g_v, v_smem_layout, (self.D, self.BLK_KV)
        )

        tma_store_op = cpasync.CopyBulkTensorTileS2GOp()
        tma_atom_o, tma_tensor_o = cpasync.make_tiled_tma_atom(
            tma_store_op, g_o, o_smem_layout, (self.D, self.BLK_Q)
        )

        dtype_bytes = self.dtype.width // 8
        self.tma_load_q_bytes = cute.size(q_smem_layout) * dtype_bytes
        self.tma_load_k_bytes = cute.size(k_smem_layout) * dtype_bytes
        self.tma_load_v_bytes = cute.size(v_smem_layout) * dtype_bytes

        qk_layout_atom = cute.make_layout((8, 8), stride=(8, 1))
        qk_storage_layout = cute.tile_to_shape(
            qk_layout_atom, (self.BLK_Q, self.BLK_KV, self.qk_stage), order=(0, 1, 2)
        )
        kk_storage_layout = cute.tile_to_shape(
            qk_layout_atom, (self.BLK_KV, self.BLK_KV, self.kk_stage), order=(0, 1, 2)
        )
        alpha_storage_layout = cute.make_layout(
            (self.BLK_Q, AlphaProcessor.NUM_CHANNELS, self.alpha_beta_stage)
        )
        beta_storage_layout = cute.make_layout((self.BLK_KV, self.alpha_beta_stage))

        @cute.struct
        class SharedStorage:
            q_mbar_ptr: cute.struct.MemRange[cutlass.Int64, self.q_stage * 2]
            k_mbar_ptr: cute.struct.MemRange[cutlass.Int64, self.k_stage * 2]
            v_mbar_ptr: cute.struct.MemRange[cutlass.Int64, self.v_stage * 2]
            o_mbar_ptr: cute.struct.MemRange[cutlass.Int64, self.o_stage * 2]
            qk_mbar_ptr: cute.struct.MemRange[cutlass.Int64, self.qk_stage * 2]
            kk_mbar_ptr: cute.struct.MemRange[cutlass.Int64, self.kk_stage * 2]
            alpha_mbar_ptr: cute.struct.MemRange[
                cutlass.Int64, self.alpha_beta_stage * 2
            ]
            beta_mbar_ptr: cute.struct.MemRange[
                cutlass.Int64, self.alpha_beta_stage * 2
            ]

            smem_q: cute.struct.Align[
                cute.struct.MemRange[self.dtype, cute.cosize(q_storage_layout)],
                128,
            ]
            smem_k: cute.struct.Align[
                cute.struct.MemRange[self.dtype, cute.cosize(k_storage_layout_sd)],
                128,
            ]
            smem_v: cute.struct.Align[
                cute.struct.MemRange[self.dtype, cute.cosize(v_storage_layout_sd)],
                128,
            ]
            smem_qk: cute.struct.Align[
                cute.struct.MemRange[self.dtype, cute.cosize(qk_storage_layout)],
                16,
            ]
            smem_kk: cute.struct.Align[
                cute.struct.MemRange[
                    self.inverse_dtype, cute.cosize(kk_storage_layout)
                ],
                16,
            ]
            smem_o: cute.struct.Align[
                cute.struct.MemRange[self.dtype, cute.cosize(o_storage_layout)],
                128,
            ]
            smem_alpha: cute.struct.Align[
                cute.struct.MemRange[
                    cutlass.Float32, cute.cosize(alpha_storage_layout)
                ],
                16,
            ]
            smem_beta: cute.struct.Align[
                cute.struct.MemRange[cutlass.Float32, cute.cosize(beta_storage_layout)],
                16,
            ]

        self.shared_storage = SharedStorage

        self.kernel(
            g_alpha,
            g_beta,
            tma_atom_q,
            tma_tensor_q,
            tma_atom_k,
            tma_tensor_k,
            tma_atom_v,
            tma_tensor_v,
            tma_atom_o,
            tma_tensor_o,
            g_state,
            g_init_state,
            g_state_indices,
            g_state_checkpoints,
            checkpoint_cu_starts,
            g_tensormaps,
            cu_seqlens,
            scale,
            num_q_heads,
            num_k_heads,
            num_v_heads,
            num_sab_heads,
            num_seqs,
            total_checkpoints,
            checkpoint_every_n_tokens,
        ).launch(
            grid=(grid_x, 1, 1),
            block=(512, 1, 1),
            max_number_threads=(512, 1, 1),
            stream=stream,
            min_blocks_per_mp=1,
        )

    @cute.kernel
    def kernel(
        self,
        g_alpha: cute.Tensor,
        g_beta: cute.Tensor,
        tma_atom_q: cute.CopyAtom,
        tma_tensor_q: cute.Tensor,
        tma_atom_k: cute.CopyAtom,
        tma_tensor_k: cute.Tensor,
        tma_atom_v: cute.CopyAtom,
        tma_tensor_v: cute.Tensor,
        tma_atom_o: cute.CopyAtom,
        tma_tensor_o: cute.Tensor,
        g_state: cute.Tensor,
        g_init_state: cute.Tensor,
        g_state_indices: cute.Tensor,
        g_state_checkpoints: cute.Tensor,
        checkpoint_cu_starts: cute.Tensor,
        g_tensormaps: cute.Tensor,
        cu_seqlens: cute.Tensor,
        scale: cutlass.Float32,
        num_q_heads: cutlass.Int32,
        num_k_heads: cutlass.Int32,
        num_v_heads: cutlass.Int32,
        num_sab_heads: cutlass.Int32,
        num_seqs: cutlass.Int32,
        total_checkpoints: cutlass.Int32,
        checkpoint_every_n_tokens: cutlass.Int32,
    ):
        NUM_LOAD_WARP_GROUPS = 1
        NUM_STATE_MMA_WARP_GROUPS = 2
        NUM_AUX_MMA_WARP_GROUPS = 1
        THREADS_PER_WARP_GROUP = 128
        WARPS_PER_WARP_GROUP = 4
        MIN_BLOCKS_PER_MP = 1
        MAX_THREADS_PER_BLOCK = (
            NUM_LOAD_WARP_GROUPS + NUM_STATE_MMA_WARP_GROUPS + NUM_AUX_MMA_WARP_GROUPS
        ) * THREADS_PER_WARP_GROUP
        (
            load_registers,
            state_mma_registers,
            aux_mma_registers,
        ) = self.get_register_requirements(
            MAX_THREADS_PER_BLOCK,
            MIN_BLOCKS_PER_MP,
            NUM_STATE_MMA_WARP_GROUPS,
            THREADS_PER_WARP_GROUP,
        )

        tidx, _, _ = cute.arch.thread_idx()
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        warp_group_idx = cute.arch.make_warp_uniform(
            tidx // cutlass.Int32(THREADS_PER_WARP_GROUP)
        )
        ldst_warp_role = cute.arch.make_warp_uniform(
            warp_idx % cutlass.Int32(WARPS_PER_WARP_GROUP)
        )

        if warp_idx == LoadStoreWarpRole.LOAD_QKV:
            cpasync.prefetch_descriptor(tma_atom_q)
            cpasync.prefetch_descriptor(tma_atom_k)
            cpasync.prefetch_descriptor(tma_atom_v)
            cpasync.prefetch_descriptor(tma_atom_o)

        work_desc = self.get_next_work(
            cu_seqlens,
            num_q_heads,
            num_v_heads,
            num_sab_heads,
        )
        tok_end = work_desc.tok_offset + work_desc.seq_len
        num_blocks = (
            work_desc.seq_len + cutlass.Int32(self.BLK_KV) - cutlass.Int32(1)
        ) // cutlass.Int32(self.BLK_KV)

        # math_tidx / wg_idx: valid for Math WG threads; LdSt WG gets negative values (unused)
        math_tidx = tidx - cutlass.Int32(THREADS_PER_WARP_GROUP)
        wg_idx = math_tidx // cutlass.Int32(THREADS_PER_WARP_GROUP)

        # ── Smem allocation ───────────────────────────────────────────────────
        allocator = cutlass.utils.SmemAllocator()
        storage = allocator.allocate(self.shared_storage)

        qkv_smem_layout_atom = warpgroup.make_smem_layout_atom(
            warpgroup.SmemLayoutAtomKind.K_SW128,
            self.dtype,
        )
        q_layout_sd = cute.coalesce(
            cute.tile_to_shape(
                qkv_smem_layout_atom,
                (self.BLK_Q, self.D, self.q_stage),
                order=(0, 1, 2),
            ),
            target_profile=(1, 1, 1),
        )
        sQ_SD = storage.smem_q.get_tensor(q_layout_sd.outer, swizzle=q_layout_sd.inner)

        k_layout_sd = cute.coalesce(
            cute.tile_to_shape(
                qkv_smem_layout_atom,
                (self.BLK_KV, self.D, self.k_stage),
                order=(0, 1, 2),
            ),
            target_profile=(1, 1, 1),
        )
        k_layout_ds = cute.select(k_layout_sd, [1, 0, 2])
        sK_SD = storage.smem_k.get_tensor(k_layout_sd.outer, swizzle=k_layout_sd.inner)
        sK_DS = storage.smem_k.get_tensor(k_layout_ds.outer, swizzle=k_layout_ds.inner)

        v_layout_sd = cute.coalesce(
            cute.tile_to_shape(
                qkv_smem_layout_atom,
                (self.BLK_KV, self.D, self.v_stage),
                order=(0, 1, 2),
            ),
            target_profile=(1, 1, 1),
        )
        v_layout_ds = cute.select(v_layout_sd, [1, 0, 2])
        sV_DS = storage.smem_v.get_tensor(v_layout_ds.outer, swizzle=v_layout_ds.inner)

        qk_layout_atom = cute.make_layout((8, 8), stride=(8, 1))
        qk_layout = cute.tile_to_shape(
            qk_layout_atom, (self.BLK_Q, self.BLK_KV, self.qk_stage), order=(0, 1, 2)
        )
        sQK = storage.smem_qk.get_tensor(qk_layout)

        kk_layout = cute.tile_to_shape(
            qk_layout_atom, (self.BLK_KV, self.BLK_KV, self.kk_stage), order=(0, 1, 2)
        )
        sKK_inv = storage.smem_kk.get_tensor(kk_layout)
        kk_opd_ptr = cute.recast_ptr(storage.smem_kk.data_ptr(), dtype=self.dtype)
        sKK_opd = cute.make_tensor(kk_opd_ptr, kk_layout)

        o_smem_layout_atom = warpgroup.make_smem_layout_atom(
            warpgroup.SmemLayoutAtomKind.MN_SW32,
            self.dtype,
        )
        o_layout = cute.tile_to_shape(
            o_smem_layout_atom,
            (self.D, self.BLK_Q, self.o_stage),
            order=(1, 0, 2),
        )
        sO = storage.smem_o.get_tensor(o_layout.outer, swizzle=o_layout.inner)
        alpha_layout = cute.make_layout(
            (self.BLK_Q, AlphaProcessor.NUM_CHANNELS, self.alpha_beta_stage)
        )
        sAlpha = storage.smem_alpha.get_tensor(alpha_layout)

        beta_layout = cute.make_layout((self.BLK_KV, self.alpha_beta_stage))
        sBeta = storage.smem_beta.get_tensor(beta_layout)

        load_producer_group = pipeline.CooperativeGroup(pipeline.Agent.Thread, 1)
        # PipelineTmaAsync release is signalled by one lane per consumer warp.
        qk_load_consumer_group = pipeline.CooperativeGroup(
            pipeline.Agent.Thread,
            (NUM_STATE_MMA_WARP_GROUPS + NUM_AUX_MMA_WARP_GROUPS)
            * WARPS_PER_WARP_GROUP,
        )
        v_consumer_group = pipeline.CooperativeGroup(
            pipeline.Agent.Thread,
            NUM_STATE_MMA_WARP_GROUPS * WARPS_PER_WARP_GROUP,
        )
        vector_producer_group = pipeline.CooperativeGroup(pipeline.Agent.Thread, 32)
        alpha_consumer_group = pipeline.CooperativeGroup(
            pipeline.Agent.Thread,
            (NUM_AUX_MMA_WARP_GROUPS + NUM_STATE_MMA_WARP_GROUPS)
            * THREADS_PER_WARP_GROUP,
        )
        beta_consumer_group = pipeline.CooperativeGroup(
            pipeline.Agent.Thread, NUM_AUX_MMA_WARP_GROUPS * THREADS_PER_WARP_GROUP
        )
        o_producer_group = pipeline.CooperativeGroup(
            pipeline.Agent.Thread, NUM_STATE_MMA_WARP_GROUPS * THREADS_PER_WARP_GROUP
        )
        o_consumer_group = pipeline.CooperativeGroup(pipeline.Agent.Thread, 32)
        q_pipeline = pipeline.PipelineTmaAsync.create(
            barrier_storage=storage.q_mbar_ptr.data_ptr(),
            num_stages=self.q_stage,
            producer_group=load_producer_group,
            consumer_group=qk_load_consumer_group,
            tx_count=self.tma_load_q_bytes,
            cta_layout_vmnk=cute.make_layout((1, 1, 1, 1)),
        )
        k_pipeline = pipeline.PipelineTmaAsync.create(
            barrier_storage=storage.k_mbar_ptr.data_ptr(),
            num_stages=self.k_stage,
            producer_group=load_producer_group,
            consumer_group=qk_load_consumer_group,
            tx_count=self.tma_load_k_bytes,
            cta_layout_vmnk=cute.make_layout((1, 1, 1, 1)),
        )
        v_pipeline = pipeline.PipelineTmaAsync.create(
            barrier_storage=storage.v_mbar_ptr.data_ptr(),
            num_stages=self.v_stage,
            producer_group=load_producer_group,
            consumer_group=v_consumer_group,
            tx_count=self.tma_load_v_bytes,
            cta_layout_vmnk=cute.make_layout((1, 1, 1, 1)),
        )
        o_pipeline = pipeline.PipelineAsync.create(
            barrier_storage=storage.o_mbar_ptr.data_ptr(),
            num_stages=self.o_stage,
            producer_group=o_producer_group,
            consumer_group=o_consumer_group,
        )
        qk_pipeline = pipeline.PipelineAsync.create(
            barrier_storage=storage.qk_mbar_ptr.data_ptr(),
            num_stages=self.qk_stage,
            producer_group=pipeline.CooperativeGroup(
                pipeline.Agent.Thread,
                NUM_AUX_MMA_WARP_GROUPS * THREADS_PER_WARP_GROUP,
            ),
            consumer_group=pipeline.CooperativeGroup(
                pipeline.Agent.Thread,
                NUM_STATE_MMA_WARP_GROUPS * THREADS_PER_WARP_GROUP,
            ),
        )
        kk_pipeline = pipeline.PipelineAsync.create(
            barrier_storage=storage.kk_mbar_ptr.data_ptr(),
            num_stages=self.kk_stage,
            producer_group=pipeline.CooperativeGroup(
                pipeline.Agent.Thread,
                NUM_AUX_MMA_WARP_GROUPS * THREADS_PER_WARP_GROUP,
            ),
            consumer_group=pipeline.CooperativeGroup(
                pipeline.Agent.Thread,
                NUM_STATE_MMA_WARP_GROUPS * THREADS_PER_WARP_GROUP,
            ),
        )
        alpha_pipeline = pipeline.PipelineAsync.create(
            barrier_storage=storage.alpha_mbar_ptr.data_ptr(),
            num_stages=self.alpha_beta_stage,
            producer_group=vector_producer_group,
            consumer_group=alpha_consumer_group,
        )
        beta_pipeline = pipeline.PipelineAsync.create(
            barrier_storage=storage.beta_mbar_ptr.data_ptr(),
            num_stages=self.alpha_beta_stage,
            producer_group=vector_producer_group,
            consumer_group=beta_consumer_group,
        )
        cute.arch.mbarrier_init_fence()
        cute.arch.sync_threads()

        if (
            work_desc.seq_len != cutlass.Int32(0)
            and warp_group_idx == WarpGroupRole.LDST
        ):
            cute.arch.setmaxregister_decrease(load_registers)
            if ldst_warp_role == LoadStoreWarpRole.LOAD_QKV:
                self.run_load_qkv_role(
                    sQ_SD,
                    sK_DS,
                    sV_DS,
                    tma_atom_q,
                    tma_tensor_q,
                    tma_atom_k,
                    tma_tensor_k,
                    tma_atom_v,
                    tma_tensor_v,
                    q_pipeline,
                    k_pipeline,
                    v_pipeline,
                    num_blocks,
                    work_desc.tok_offset,
                    work_desc.q_head_idx(),
                    work_desc.k_head_idx(num_q_heads, num_v_heads),
                    work_desc.v_head_idx(),
                )
            elif ldst_warp_role == LoadStoreWarpRole.STORE_O:
                CollectiveStoreTma(self.BLK_Q, self.D).run(
                    sO,
                    tma_atom_o,
                    tma_tensor_o,
                    g_tensormaps,
                    o_pipeline,
                    num_blocks,
                    work_desc,
                    num_seqs,
                    self.o_stage,
                    num_q_heads,
                    num_v_heads,
                )
            elif ldst_warp_role == LoadStoreWarpRole.LOAD_BETA:
                self.run_load_beta_role(
                    sBeta,
                    g_beta,
                    beta_pipeline,
                    num_blocks,
                    work_desc.tok_offset,
                    tok_end,
                    work_desc.o_head_idx(num_q_heads, num_v_heads),
                    num_sab_heads,
                )
            elif ldst_warp_role == LoadStoreWarpRole.LOAD_ALPHA:
                self.run_load_alpha_role(
                    sAlpha,
                    g_alpha,
                    alpha_pipeline,
                    scale,
                    num_blocks,
                    work_desc.tok_offset,
                    tok_end,
                    work_desc.o_head_idx(num_q_heads, num_v_heads),
                    num_sab_heads,
                )
        elif work_desc.seq_len != cutlass.Int32(0):
            if warp_group_idx == WarpGroupRole.MATH_AUX:
                cute.arch.setmaxregister_decrease(aux_mma_registers)
                self.run_aux_math_role(
                    sQ_SD,
                    sK_SD,
                    sQK,
                    sKK_inv,
                    sKK_opd,
                    sAlpha,
                    sBeta,
                    q_pipeline,
                    k_pipeline,
                    qk_pipeline,
                    kk_pipeline,
                    alpha_pipeline,
                    beta_pipeline,
                    work_desc,
                    scale,
                    math_tidx,
                    num_blocks,
                )
            else:
                cute.arch.setmaxregister_increase(state_mma_registers)
                self.run_state_math_role(
                    sQ_SD,
                    sK_SD,
                    sK_DS,
                    sV_DS,
                    sQK,
                    sKK_inv,
                    sKK_opd,
                    sO,
                    sAlpha,
                    q_pipeline,
                    k_pipeline,
                    v_pipeline,
                    o_pipeline,
                    qk_pipeline,
                    kk_pipeline,
                    alpha_pipeline,
                    g_state,
                    g_init_state,
                    g_state_indices,
                    g_state_checkpoints,
                    checkpoint_cu_starts,
                    work_desc,
                    scale,
                    wg_idx,
                    math_tidx,
                    num_blocks,
                    num_q_heads,
                    num_v_heads,
                    num_sab_heads,
                    num_seqs,
                    total_checkpoints,
                    checkpoint_every_n_tokens,
                )


# ─── Public API ──────────────────────────────────────────────────────────────


@functools.cache
def _get_prefill_kernel(
    needs_alpha,
    needs_beta,
    needs_init_state,
    needs_checkpointing,
    kernel_dtype,
    initial_state_dtype,
    state_dtype,
    checkpoint_state_dtype,
    use_state_indices,
    cu_seqlens_dtype,
    state_indices_dtype,
    checkpoint_cu_starts_dtype,
    state_inner_strides,
    init_state_inner_strides,
):
    return _FullyFusedDeltaRuleSm90(
        needs_alpha,
        needs_beta,
        needs_init_state,
        needs_checkpointing,
        kernel_dtype,
        initial_state_dtype=state_dtype_to_cutlass(initial_state_dtype),
        state_dtype=state_dtype_to_cutlass(state_dtype),
        checkpoint_state_dtype=state_dtype_to_cutlass(checkpoint_state_dtype),
        use_state_indices=use_state_indices,
        cu_seqlens_dtype=cu_seqlens_dtype,
        state_indices_dtype=state_indices_dtype,
        checkpoint_cu_starts_dtype=checkpoint_cu_starts_dtype,
        state_inner_strides=state_inner_strides,
        init_state_inner_strides=init_state_inner_strides,
    )


def delta_rule_prefill_dsl_sm90(
    o: torch.Tensor,  # (total_seqlen, num_o_heads, D) fp16/bf16, output
    state: torch.Tensor,  # (num_seqs, num_sab_heads, D, D) fp32, output
    q: torch.Tensor,  # (total_seqlen, num_q_heads, D)
    k: torch.Tensor,  # (total_seqlen, num_k_heads, D)
    v: torch.Tensor,  # (total_seqlen, num_v_heads, D)
    init_state: torch.Tensor | None,  # (num_seqs, num_sab_heads, D, D) fp32, optional
    alpha: torch.Tensor | None,
    beta: torch.Tensor | None,
    cu_seqlens: torch.Tensor,  # (num_seqs+1,) int64
    scale: float,
    state_checkpoints: torch.Tensor | None = None,
    checkpoint_cu_starts: torch.Tensor | None = None,
    checkpoint_every_n_tokens: int = 0,
    state_indices: torch.Tensor | None = None,
):
    import cuda.bindings.driver as cuda_driver

    device = q.device
    D = q.shape[-1]

    num_seqs = cu_seqlens.shape[0] - 1
    num_q_heads = q.shape[1]
    num_k_heads = k.shape[1]
    num_v_heads = v.shape[1]
    num_sab_heads = max(num_q_heads, num_v_heads)

    if not _FullyFusedDeltaRuleSm90.can_implement(
        num_q_heads, num_k_heads, num_v_heads, D, q.element_size()
    ):
        raise RuntimeError("can_implement failed")
    if D != 128:
        raise RuntimeError(f"DSL kernel only supports D=128, got {D}")

    needs_alpha = alpha is not None
    needs_beta = beta is not None
    needs_init_state = init_state is not None
    needs_checkpointing = checkpoint_every_n_tokens > 0
    use_state_indices = state_indices is not None
    kernel_dtype = {
        torch.float16: cutlass.Float16,
        torch.bfloat16: cutlass.BFloat16,
    }.get(q.dtype)
    if kernel_dtype is None:
        raise RuntimeError(f"DSL kernel only supports fp16/bf16 inputs, got {q.dtype}")

    if k.dtype != q.dtype or v.dtype != q.dtype or o.dtype != q.dtype:
        raise RuntimeError(
            f"q/k/v/o dtypes must match, got {q.dtype}, {k.dtype}, {v.dtype}, {o.dtype}"
        )
    if alpha is not None and alpha.dtype != torch.float32:
        raise RuntimeError(f"alpha must have dtype torch.float32, got {alpha.dtype}")
    if beta is not None and beta.dtype != torch.float32:
        raise RuntimeError(f"beta must have dtype torch.float32, got {beta.dtype}")
    if init_state is not None:
        state_dtype_to_cutlass(init_state.dtype)
    state_dtype_to_cutlass(state.dtype)
    if state_checkpoints is not None:
        state_dtype_to_cutlass(state_checkpoints.dtype)
    if not is_integer_dtype(cu_seqlens.dtype):
        raise RuntimeError(
            f"cu_seqlens must have an integer dtype, got {cu_seqlens.dtype}"
        )

    expected_state_tail = (num_sab_heads, D, D)
    for name, tensor in (("state", state), ("init_state", init_state)):
        if tensor is None:
            continue
        if (
            not use_state_indices and tensor.shape != (num_seqs, *expected_state_tail)
        ) or (use_state_indices and tuple(tensor.shape[1:]) != expected_state_tail):
            raise RuntimeError(
                f"{name} must have shape "
                f"{('[N_pool]' if use_state_indices else f'[{num_seqs}]')} + {expected_state_tail}, "
                f"got {tuple(tensor.shape)}"
            )
    if use_state_indices and (
        not is_integer_dtype(state_indices.dtype) or state_indices.shape != (num_seqs,)
    ):
        raise RuntimeError(
            f"state_indices must have shape {(num_seqs,)} and an integer dtype"
        )

    for name, tensor in (
        ("q", q),
        ("k", k),
        ("v", v),
        ("o", o),
        ("cu_seqlens", cu_seqlens),
    ):
        if not tensor.is_contiguous():
            raise RuntimeError(f"{name} must be contiguous")
    for name, tensor in (
        ("alpha", alpha),
        ("beta", beta),
        ("state_indices", state_indices),
    ):
        if tensor is not None and not tensor.is_contiguous():
            raise RuntimeError(f"{name} must be contiguous")
    for name, tensor in (("state", state), ("init_state", init_state)):
        if tensor is None:
            continue
        if not use_state_indices and not tensor.is_contiguous():
            raise RuntimeError(f"{name} must be contiguous")

    total_seqlen = q.shape[0]
    num_o_heads = o.shape[1]
    q_tma = q.as_strided(
        (total_seqlen, D, num_q_heads),
        (num_q_heads * D, 1, D),
    )
    k_tma = k.as_strided(
        (D, total_seqlen, num_k_heads),
        (1, num_k_heads * D, D),
    )
    v_tma = v.as_strided(
        (D, total_seqlen, num_v_heads),
        (1, num_v_heads * D, D),
    )
    o_tma = o.as_strided(
        (D, total_seqlen, num_o_heads),
        (1, num_o_heads * D, D),
    )
    total_checkpoints = state_checkpoints.shape[0] if needs_checkpointing else 1

    workspace_size = get_device_sm_count(device) * 128
    tensormaps_t = _get_cache_buf("gdn_prefill_tensormaps", workspace_size, device)
    stream = cuda_driver.CUstream(torch.cuda.current_stream(device).cuda_stream)

    delta_rule_kernel = _get_prefill_kernel(
        needs_alpha,
        needs_beta,
        needs_init_state,
        needs_checkpointing,
        kernel_dtype,
        initial_state_dtype=(init_state.dtype if needs_init_state else torch.float32),
        state_dtype=state.dtype,
        checkpoint_state_dtype=(
            state_checkpoints.dtype if needs_checkpointing else torch.float32
        ),
        use_state_indices=use_state_indices,
        cu_seqlens_dtype=cu_seqlens.dtype,
        state_indices_dtype=state_indices.dtype if use_state_indices else None,
        checkpoint_cu_starts_dtype=(
            checkpoint_cu_starts.dtype if needs_checkpointing else None
        ),
        state_inner_strides=(tuple(state.stride()[1:]) if use_state_indices else None),
        init_state_inner_strides=(
            tuple(init_state.stride()[1:])
            if use_state_indices and needs_init_state
            else None
        ),
    )

    compiled_delta_rule_kernel = get_cached_compile(
        delta_rule_kernel, _SM90_COMPILE_OPTIONS
    )
    if compiled_delta_rule_kernel is None:
        from_dlpack = lambda *args, **kwargs: cute.runtime.from_dlpack(
            *args, **{**kwargs, "enable_tvm_ffi": True}
        )
        kernel_args = (
            from_dlpack(q_tma, assumed_align=16).mark_layout_dynamic(leading_dim=1),
            from_dlpack(k_tma, assumed_align=16).mark_layout_dynamic(leading_dim=0),
            from_dlpack(v_tma, assumed_align=16).mark_layout_dynamic(leading_dim=0),
            from_dlpack(o_tma, assumed_align=16).mark_layout_dynamic(leading_dim=0),
            (
                from_dlpack(alpha.reshape(-1), assumed_align=16).mark_layout_dynamic()
                if needs_alpha
                else None
            ),
            (
                from_dlpack(beta.reshape(-1), assumed_align=16).mark_layout_dynamic()
                if needs_beta
                else None
            ),
            from_dlpack(state, assumed_align=16).mark_layout_dynamic(),
            (
                from_dlpack(init_state, assumed_align=16).mark_layout_dynamic()
                if needs_init_state
                else None
            ),
            (
                from_dlpack(state_indices, assumed_align=4).mark_layout_dynamic()
                if use_state_indices
                else None
            ),
            (
                from_dlpack(
                    state_checkpoints.reshape(-1), assumed_align=16
                ).mark_layout_dynamic()
                if needs_checkpointing
                else None
            ),
            (
                from_dlpack(checkpoint_cu_starts, assumed_align=8).mark_layout_dynamic()
                if needs_checkpointing
                else None
            ),
            from_dlpack(tensormaps_t, assumed_align=128).mark_layout_dynamic(),
            from_dlpack(cu_seqlens, assumed_align=8).mark_layout_dynamic(),
            cutlass.Float32(scale),
            cutlass.Int32(num_q_heads),
            cutlass.Int32(num_k_heads),
            cutlass.Int32(num_v_heads),
            cutlass.Int32(num_sab_heads),
            cutlass.Int32(num_seqs),
            cutlass.Int32(total_checkpoints),
            cutlass.Int32(checkpoint_every_n_tokens),
            num_seqs * num_sab_heads,
            stream,
        )
        compiled_delta_rule_kernel = cached_compile(
            delta_rule_kernel,
            *kernel_args,
            compile_options=_SM90_COMPILE_OPTIONS,
        )
    compiled_delta_rule_kernel(
        q_tma,
        k_tma,
        v_tma,
        o_tma,
        alpha.reshape(-1) if needs_alpha else None,
        beta.reshape(-1) if needs_beta else None,
        state,
        init_state if needs_init_state else None,
        state_indices if use_state_indices else None,
        state_checkpoints.reshape(-1) if needs_checkpointing else None,
        checkpoint_cu_starts if needs_checkpointing else None,
        tensormaps_t,
        cu_seqlens,
        scale,
        num_q_heads,
        num_k_heads,
        num_v_heads,
        num_sab_heads,
        num_seqs,
        total_checkpoints,
        checkpoint_every_n_tokens,
        num_seqs * num_sab_heads,
        stream,
    )
'''},
    {"op": "create", "file": "fla-prefill/prefill_kernels/flashinfer_gdn/gdn_kernels/delta_rule_dsl/delta_rule_cp_sm90.py", "content": r'''# Ported from flashinfer/gdn_kernels/delta_rule_dsl/delta_rule_cp_sm90.py
#
# Verbatim except for package-relative import paths.
import functools
import math
from enum import IntEnum

import torch
import cutlass
import cutlass.cute as cute
import cutlass.pipeline as pipeline
from cutlass.cute.nvgpu import cpasync
from cutlass.cute.nvgpu import warp
from cutlass.cute.nvgpu import warpgroup

from ...utils import (
    _get_cache_buf,
    get_compute_capability,
    get_device_name,
    get_device_sm_count,
)
from .alpha import AlphaProcessor
from .collective_inverse_hmma import CollectiveInverse
from .collective_store_tma import CollectiveStoreTma
from .custom_compile_cache import KeyedCompileMixin, cached_compile, get_cached_compile
from .helpers import (
    SM90,
    TF32,
    WarpMmaTF32Op,
    load_tensor_as_c,
    load_tensor_as_a,
    round_down,
    select_tensor_10,
    state_dtype_to_cutlass,
)
from .varlen_helper import (
    CP_CHUNK_LEN_GRANULARITY,
    choose_cp_chunk_len_host,
    chunks_for_len,
    is_integer_dtype,
    max_num_chunks_host,
    varlen_chunk_idx,
    varlen_chunk_valid_len,
    workspace_num_chunks_host,
)
from .delta_rule_sm90 import (
    _FullyFusedDeltaRuleSm90,
    WarpGroupRole,
    LoadStoreWarpRole,
)
from .schedule import WorkDesc


_SM90_COMPILE_OPTIONS = (cute.EnableTVMFFI(True), cute.GPUArch("sm_90a"))


def _get_cp_workspace(name, shape, dtype, device):
    nbytes = math.prod(shape) * dtype.itemsize
    return _get_cache_buf(name, nbytes, device)[:nbytes].view(dtype).view(shape)


class NamedBarrier(IntEnum):
    MATH_WG0 = 4
    MATH_WG1 = 5
    MATH_SYNC = 6


class CPDeltaRuleTPrecomputeSm90(KeyedCompileMixin):
    def __init__(
        self,
        dtype: type[cutlass.Numeric] = cutlass.Float16,
        acc_dtype: type[cutlass.Numeric] = cutlass.Float32,
        cu_seqlens_dtype: torch.dtype = torch.int64,
    ):
        self.dtype = dtype
        self.acc_dtype = acc_dtype
        self.cu_seqlens_dtype = cu_seqlens_dtype
        self.inverse_dtype = cutlass.Float16
        self.BLK = 64
        self.D = 128
        self.manual_cache_key(
            "dtype", "acc_dtype", "cu_seqlens_dtype", "inverse_dtype", "BLK", "D"
        )

    @cute.jit
    def load_k_tile_tma(
        self,
        tma_atom_k: cute.CopyAtom,
        tma_tensor_k: cute.Tensor,
        sK_DS: cute.Tensor,
        k_pipeline,
        k_producer_state,
        tok_offset,
        head_idx: cutlass.Int32,
    ):
        mK = cute.domain_offset(
            (0, tok_offset),
            tma_tensor_k[None, None, head_idx],
        )
        gK = cute.zipped_divide(mK, (self.D, self.BLK))[((None, None), (0, 0))]
        tKsK, tKgK = cpasync.tma_partition(
            tma_atom_k,
            0,
            cute.make_layout(1),
            cute.group_modes(sK_DS, 0, 2),
            cute.group_modes(gK, 0, 2),
        )
        k_pipeline.producer_acquire(k_producer_state)
        cute.copy(
            tma_atom_k,
            tKgK,
            tKsK,
            tma_bar_ptr=k_pipeline.producer_get_barrier(k_producer_state),
        )
        k_pipeline.producer_commit(k_producer_state)

    @cute.jit
    def load_beta_tile(
        self,
        g_beta: cute.Tensor,
        sBeta: cute.Tensor,
        beta_pipeline,
        beta_producer_state,
        tok_offset,
        head_idx: cutlass.Int32,
        valid_len: cutlass.Int32,
        num_heads: cutlass.Int32,
        tidx: cutlass.Int32,
    ):
        lane = tidx % 32
        beta_pipeline.producer_acquire(beta_producer_state)
        for i in cutlass.range_constexpr(2):
            row = lane + i * 32
            beta = cutlass.Float32(0.0)
            if row < valid_len:
                offset = (tok_offset + row) * num_heads + head_idx
                beta = cutlass.Float32(g_beta[offset])
            sBeta[row] = beta
        cute.arch.fence_view_async_shared()
        beta_pipeline.producer_commit(beta_producer_state)

    @cute.jit
    def store_ikk_to_smem(
        self,
        tKKrKK: cute.Tensor,
        kk_tiled_mma,
        thread_idx: cutlass.Int32,
        sKK_inv: cute.Tensor,
        tKKcMkk: cute.Tensor,
    ):
        stsm_atom = cute.make_copy_atom(
            warp.StMatrix8x8x16bOp(transpose=False, num_matrices=4), self.inverse_dtype
        )
        tiled_store = cute.make_tiled_copy_C(stsm_atom, kk_tiled_mma)
        thr_store = tiled_store.get_slice(thread_idx)
        tKKsKK = thr_store.partition_D(sKK_inv)
        tKKrKK_cv = thr_store.retile(tKKrKK)
        tKKcMkk_cv = thr_store.retile(tKKcMkk)
        tKKrIKK = cute.make_fragment_like(tKKrKK_cv, self.inverse_dtype)
        for i in cutlass.range_constexpr(cute.size(tKKrKK_cv)):
            row, col = tKKcMkk_cv[i]
            value = cutlass.Float32(0.0)
            if row > col:
                value = cutlass.Float32(tKKrKK_cv[i])
            tKKrIKK[i] = self.inverse_dtype(value)
        cute.copy(tiled_store, tKKrIKK, tKKsKK)

    @cute.jit
    def kk_epi(
        self,
        tKKrKK: cute.Tensor,
        tKKcMkk: cute.Tensor,
        sBeta: cute.Tensor,
    ):
        for i in cutlass.range_constexpr(cute.size(tKKrKK)):
            row, col = tKKcMkk[i]
            value = cutlass.Float32(0.0)
            if row > col:
                beta = cutlass.Float32(sBeta[row])
                value = cutlass.Float32(tKKrKK[i]) * beta
            tKKrKK[i] = value

    @cute.jit
    def store_t_to_gmem(
        self,
        sKK_inv: cute.Tensor,
        sBeta: cute.Tensor,
        gT_CR: cute.Tensor,
        valid_len: cutlass.Int32,
        kk_tiled_mma,
        tidx: cutlass.Int32,
    ):
        ldsm_atom = cute.make_copy_atom(
            warp.LdMatrix8x8x16bOp(transpose=False, num_matrices=4), self.inverse_dtype
        )
        tiled_load = cute.make_tiled_copy_C(ldsm_atom, kk_tiled_mma)
        thr_load = tiled_load.get_slice(tidx)
        tTsT = thr_load.partition_S(sKK_inv)
        tTrInv = cute.make_rmem_tensor(
            kk_tiled_mma.partition_shape_C((self.BLK, self.BLK)), self.inverse_dtype
        )
        tTrInv_cv = thr_load.retile(tTrInv)
        cute.copy(tiled_load, tTsT, tTrInv_cv)

        store_atom = cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), self.dtype)
        tiled_store = cute.make_tiled_copy_C(store_atom, kk_tiled_mma)
        thr_store = tiled_store.get_slice(tidx)
        tTgT = thr_store.partition_D(gT_CR)
        cT_CR = cute.make_identity_tensor((self.BLK, self.BLK))
        tTcT = thr_store.partition_D(cT_CR)
        tTrInv_store = thr_store.retile(tTrInv)
        tTrT = cute.make_rmem_tensor(
            kk_tiled_mma.partition_shape_C((self.BLK, self.BLK)), self.dtype
        )
        tTrT_store = thr_store.retile(tTrT)

        for i in cutlass.range_constexpr(cute.size(tTrT_store)):
            col, row = tTcT[i]
            value = cutlass.Float32(0.0)
            if row < valid_len and col < valid_len:
                beta = cutlass.Float32(sBeta[row])
                value = -beta * cutlass.Float32(tTrInv_store[i])
            tTrT_store[i] = self.dtype(value)
        cute.autovec_copy(tTrT_store, tTgT)

    @cute.jit
    def __call__(
        self,
        g_k_tma: cute.Tensor,
        g_beta: cute.Tensor,
        g_t: cute.Tensor,
        cu_seqlens: cute.Tensor,
        num_k_heads: cutlass.Int32,
        num_sab_heads: cutlass.Int32,
        total_t_blocks: cutlass.Int32,
        max_t_blocks_per_seq: cutlass.Int32,
        num_seqs: cutlass.Int32,
        stream,
    ):
        qkv_smem_layout_atom = warpgroup.make_smem_layout_atom(
            warpgroup.SmemLayoutAtomKind.K_SW128,
            self.dtype,
        )
        k_storage_layout_sd = cute.tile_to_shape(
            qkv_smem_layout_atom, (self.BLK, self.D), order=(0, 1)
        )
        k_storage_layout_ds = cute.select(k_storage_layout_sd, [1, 0])
        kk_layout_atom = cute.make_layout((8, 8), stride=(8, 1))
        kk_layout = cute.tile_to_shape(
            kk_layout_atom, (self.BLK, self.BLK), order=(0, 1)
        )
        beta_layout = cute.make_layout(self.BLK)

        tma_load_op = cpasync.CopyBulkTensorTileG2SOp()
        tma_atom_k, tma_tensor_k = cpasync.make_tiled_tma_atom(
            tma_load_op,
            g_k_tma,
            k_storage_layout_ds,
            (self.D, self.BLK),
        )
        self.tma_load_k_bytes = cute.size(k_storage_layout_ds) * (self.dtype.width // 8)

        @cute.struct
        class SharedStorage:
            k_mbar_ptr: cute.struct.MemRange[cutlass.Int64, 2]
            beta_mbar_ptr: cute.struct.MemRange[cutlass.Int64, 2]
            smem_k: cute.struct.Align[
                cute.struct.MemRange[self.dtype, cute.cosize(k_storage_layout_sd)], 128
            ]
            smem_kk: cute.struct.Align[
                cute.struct.MemRange[self.inverse_dtype, cute.cosize(kk_layout)], 16
            ]
            smem_beta: cute.struct.Align[
                cute.struct.MemRange[cutlass.Float32, cute.cosize(beta_layout)], 16
            ]

        self.shared_storage = SharedStorage
        self.kernel(
            tma_atom_k,
            tma_tensor_k,
            g_beta,
            g_t,
            cu_seqlens,
            num_k_heads,
            num_sab_heads,
            total_t_blocks,
            num_seqs,
        ).launch(
            grid=(num_sab_heads * max_t_blocks_per_seq, num_seqs, 1),
            block=(128, 1, 1),
            max_number_threads=(128, 1, 1),
            stream=stream,
            min_blocks_per_mp=8,
        )

    @cute.kernel
    def kernel(
        self,
        tma_atom_k: cute.CopyAtom,
        tma_tensor_k: cute.Tensor,
        g_beta: cute.Tensor,
        g_t: cute.Tensor,
        cu_seqlens: cute.Tensor,
        num_k_heads: cutlass.Int32,
        num_sab_heads: cutlass.Int32,
        total_t_blocks: cutlass.Int32,
        num_seqs: cutlass.Int32,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        bx, seq_idx, _ = cute.arch.block_idx()
        sab_head_idx = bx % num_sab_heads
        k_head_idx = sab_head_idx * num_k_heads // num_sab_heads
        block_idx_in_seq = bx // num_sab_heads
        seq_start = cu_seqlens[seq_idx]
        seq_len = cutlass.Int32(cu_seqlens[seq_idx + 1] - seq_start)
        num_blocks = chunks_for_len(seq_len, self.BLK)
        if block_idx_in_seq < num_blocks:
            tok_offset = seq_start + block_idx_in_seq * self.BLK
            t_block_idx = varlen_chunk_idx(
                seq_idx, seq_start, block_idx_in_seq, self.BLK
            )
            valid_len = varlen_chunk_valid_len(seq_len, block_idx_in_seq, self.BLK)
            mT = cute.make_tensor(
                g_t.iterator,
                cute.make_ordered_layout(
                    (self.BLK, self.BLK, num_sab_heads, total_t_blocks),
                    order=(0, 1, 2, 3),
                ),
            )
            gT = mT[None, None, sab_head_idx, t_block_idx]

            qkv_smem_layout_atom = warpgroup.make_smem_layout_atom(
                warpgroup.SmemLayoutAtomKind.K_SW128,
                self.dtype,
            )
            k_storage_layout_sd = cute.tile_to_shape(
                qkv_smem_layout_atom, (self.BLK, self.D), order=(0, 1)
            )
            k_storage_layout_ds = cute.select(k_storage_layout_sd, [1, 0])
            kk_layout_atom = cute.make_layout((8, 8), stride=(8, 1))
            kk_layout = cute.tile_to_shape(
                kk_layout_atom, (self.BLK, self.BLK), order=(0, 1)
            )
            beta_layout = cute.make_layout(self.BLK)

            allocator = cutlass.utils.SmemAllocator()
            storage = allocator.allocate(self.shared_storage)
            sK_DS = storage.smem_k.get_tensor(
                k_storage_layout_ds.outer, swizzle=k_storage_layout_ds.inner
            )
            sK_SD = select_tensor_10(sK_DS)
            sKK_inv = storage.smem_kk.get_tensor(kk_layout)
            sBeta = storage.smem_beta.get_tensor(beta_layout)

            load_producer_group = pipeline.CooperativeGroup(pipeline.Agent.Thread, 1)
            tma_consumer_group = pipeline.CooperativeGroup(pipeline.Agent.Thread, 4)
            vector_producer_group = pipeline.CooperativeGroup(pipeline.Agent.Thread, 32)
            vector_consumer_group = pipeline.CooperativeGroup(
                pipeline.Agent.Thread, 128
            )
            k_pipeline = pipeline.PipelineTmaAsync.create(
                barrier_storage=storage.k_mbar_ptr.data_ptr(),
                num_stages=1,
                producer_group=load_producer_group,
                consumer_group=tma_consumer_group,
                tx_count=self.tma_load_k_bytes,
                cta_layout_vmnk=cute.make_layout((1, 1, 1, 1)),
            )
            beta_pipeline = pipeline.PipelineAsync.create(
                barrier_storage=storage.beta_mbar_ptr.data_ptr(),
                num_stages=1,
                producer_group=vector_producer_group,
                consumer_group=vector_consumer_group,
            )
            k_producer_state = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Producer, 1
            )
            beta_producer_state = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Producer, 1
            )
            k_consumer_state = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Consumer, 1
            )
            beta_consumer_state = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Consumer, 1
            )
            cute.arch.mbarrier_init_fence()
            cute.arch.sync_threads()

            if warp_idx == 1:
                cpasync.prefetch_descriptor(tma_atom_k)
                self.load_k_tile_tma(
                    tma_atom_k,
                    tma_tensor_k,
                    sK_DS,
                    k_pipeline,
                    k_producer_state,
                    tok_offset,
                    k_head_idx,
                )
            elif warp_idx == 2:
                self.load_beta_tile(
                    g_beta,
                    sBeta,
                    beta_pipeline,
                    beta_producer_state,
                    tok_offset,
                    sab_head_idx,
                    valid_len,
                    num_sab_heads,
                    tidx,
                )

            k_pipeline.consumer_wait(k_consumer_state)
            beta_pipeline.consumer_wait(beta_consumer_state)
            cute.arch.fence_view_async_shared()
            cute.arch.sync_threads()

            kk_tiled_mma = cute.make_tiled_mma(
                cute.make_mma_atom(
                    warpgroup.MmaF16BF16Op(
                        self.dtype,
                        self.acc_dtype,
                        (self.BLK, self.BLK, 16),
                        warpgroup.OperandSource.SMEM,
                        cute.nvgpu.OperandMajorMode.K,
                        cute.nvgpu.OperandMajorMode.K,
                    )
                ),
                cute.make_layout((1, 1, 1)),
            )
            kk_thr_mma = kk_tiled_mma.get_slice(tidx)
            tKKsA = kk_thr_mma.partition_A(sK_SD)
            tKKsB = kk_thr_mma.partition_B(sK_SD)
            tKKrA = kk_thr_mma.make_fragment_A(tKKsA)
            tKKrB = kk_thr_mma.make_fragment_B(tKKsB)
            tKKrKK = kk_thr_mma.make_fragment_C(
                kk_thr_mma.partition_shape_C((self.BLK, self.BLK))
            )
            cMkk = cute.make_identity_tensor((self.BLK, self.BLK))
            tKKcMkk = kk_thr_mma.partition_C(cMkk)

            cute.nvgpu.warpgroup.fence()
            SM90.wgmma_gemm_zero_acc(kk_tiled_mma, tKKrKK, tKKrA, tKKrB)
            cute.nvgpu.warpgroup.commit_group()
            cute.nvgpu.warpgroup.wait_group(0)
            k_pipeline.consumer_release(k_consumer_state)

            self.kk_epi(tKKrKK, tKKcMkk, sBeta)
            self.store_ikk_to_smem(tKKrKK, kk_tiled_mma, tidx, sKK_inv, tKKcMkk)
            cute.arch.barrier(barrier_id=NamedBarrier.MATH_SYNC, number_of_threads=128)
            CollectiveInverse().run(sKK_inv, NamedBarrier.MATH_SYNC)
            cute.arch.barrier(barrier_id=NamedBarrier.MATH_SYNC, number_of_threads=128)
            self.store_t_to_gmem(
                sKK_inv,
                sBeta,
                gT,
                valid_len,
                kk_tiled_mma,
                tidx,
            )
            beta_pipeline.consumer_release(beta_consumer_state)


@functools.cache
def _get_t_precompute_kernel(kernel_dtype, cu_seqlens_dtype):
    return CPDeltaRuleTPrecomputeSm90(kernel_dtype, cu_seqlens_dtype=cu_seqlens_dtype)


def cp_delta_rule_t_precompute_dsl_sm90(
    k: torch.Tensor,
    beta: torch.Tensor,
    cu_seqlens: torch.Tensor,
    total_seqlen: int,
    max_seqlen: int | None = None,
    *,
    _skip_check: bool = False,
    _device=None,
    _stream=None,
):
    """Precompute signed, beta-folded CP T tiles on SM90.

    Flat varlen input returns `T := -(inv(IKK) beta)^T` with shape
    `(total_t_blocks, num_heads, 64, 64)`, where
    `total_t_blocks = chunk_bound(num_seqs, total_seqlen, 64)`.

    Inputs must already be contiguous. This wrapper validates that contract but
    does not materialize contiguous copies.
    """
    import cuda.bindings.driver as cuda_driver

    device = k.device if _device is None else _device
    if not _skip_check:
        if k.ndim != 3:
            raise RuntimeError(
                f"k must have shape (total_seqlen, num_k_heads, D), got {tuple(k.shape)}"
            )
        if beta.ndim != 2 or beta.shape[0] != k.shape[0]:
            raise RuntimeError(
                f"beta must have shape (total_seqlen, num_sab_heads), got {tuple(beta.shape)}"
            )
        if total_seqlen != k.shape[0]:
            raise RuntimeError(
                f"total_seqlen must match k.shape[0], got {total_seqlen} and {k.shape[0]}"
            )
        if not is_integer_dtype(cu_seqlens.dtype):
            raise RuntimeError(
                f"cu_seqlens must have an integer dtype, got {cu_seqlens.dtype}"
            )
        if not cu_seqlens.is_contiguous():
            raise RuntimeError("cu_seqlens must be contiguous")
    num_seqs = cu_seqlens.shape[0] - 1
    if max_seqlen is None:
        raise RuntimeError("max_seqlen must be provided")
    if not _skip_check and max_seqlen <= 0:
        raise RuntimeError(f"max_seqlen must be positive, got {max_seqlen}")
    _, num_k_heads, d = k.shape
    num_sab_heads = beta.shape[1]
    if not _skip_check:
        if num_sab_heads < num_k_heads or num_sab_heads % num_k_heads != 0:
            raise RuntimeError(
                "beta heads must be a positive multiple of k heads, "
                f"got beta heads={num_sab_heads} and k heads={num_k_heads}"
            )
        if k.shape[-1] != 128:
            raise RuntimeError(
                f"CPDeltaRuleTPrecomputeSm90 only supports D=128, got {k.shape[-1]}"
            )
        if k.dtype not in (torch.float16, torch.bfloat16):
            raise RuntimeError(
                f"CPDeltaRuleTPrecomputeSm90 only supports fp16/bf16 inputs, got {k.dtype}"
            )
        if beta.dtype != torch.float32:
            raise RuntimeError(f"beta must have dtype torch.float32, got {beta.dtype}")
        for name, tensor in (("k", k), ("beta", beta)):
            if not tensor.is_contiguous():
                raise RuntimeError(f"{name} must be contiguous")
    total_t_blocks = workspace_num_chunks_host(cu_seqlens, 64, total_seqlen)
    max_t_blocks_per_seq = max_num_chunks_host(max_seqlen, 64)
    t = _get_cp_workspace(
        "gdn_cp_sm90_t",
        (total_t_blocks, num_sab_heads, 64, 64),
        k.dtype,
        device,
    )
    if total_t_blocks == 0:
        return t
    k_tma = k.as_strided(
        (d, total_seqlen, num_k_heads),
        (1, num_k_heads * d, d),
    )

    kernel_dtype = {
        torch.float16: cutlass.Float16,
        torch.bfloat16: cutlass.BFloat16,
    }[k.dtype]

    stream = (
        _stream
        if _stream is not None
        else cuda_driver.CUstream(torch.cuda.current_stream(device).cuda_stream)
    )

    kernel = _get_t_precompute_kernel(kernel_dtype, cu_seqlens.dtype)
    compiled = get_cached_compile(kernel, _SM90_COMPILE_OPTIONS)
    if compiled is None:
        from_dlpack = lambda *args, **kwargs: cute.runtime.from_dlpack(
            *args, **{**kwargs, "enable_tvm_ffi": True}
        )
        kernel_args = (
            from_dlpack(k_tma, assumed_align=16).mark_layout_dynamic(leading_dim=0),
            from_dlpack(beta.reshape(-1), assumed_align=16).mark_layout_dynamic(),
            from_dlpack(t.view(-1), assumed_align=128).mark_layout_dynamic(),
            from_dlpack(cu_seqlens, assumed_align=8).mark_layout_dynamic(),
            cutlass.Int32(num_k_heads),
            cutlass.Int32(num_sab_heads),
            cutlass.Int32(total_t_blocks),
            cutlass.Int32(max_t_blocks_per_seq),
            cutlass.Int32(num_seqs),
            stream,
        )
        compiled = cached_compile(
            kernel, *kernel_args, compile_options=_SM90_COMPILE_OPTIONS
        )
    compiled(
        k_tma,
        beta.reshape(-1),
        t.view(-1),
        cu_seqlens,
        num_k_heads,
        num_sab_heads,
        total_t_blocks,
        max_t_blocks_per_seq,
        num_seqs,
        stream,
    )
    return t


class CPDeltaRuleMNPrecomputeSm90(KeyedCompileMixin):
    class WarpGroupRole(IntEnum):
        LOAD = 0
        MATH0 = 1
        MATH1 = 2

    class LoadWarpRole(IntEnum):
        LOAD_K = 0
        LOAD_V = 1
        LOAD_T = 2
        LOAD_ALPHA = 3

    @staticmethod
    def get_register_requirements(
        max_threads_per_block: int,
        min_blocks_per_multiprocessor: int,
        num_mma_warp_groups: int,
        threads_per_warp_group: int,
    ) -> tuple[int, int]:
        reg_alloc_granularity = 8
        load_registers = 40 - 2 * reg_alloc_granularity
        total_registers = (
            round_down(
                64 * 1024 // min_blocks_per_multiprocessor,
                max_threads_per_block * reg_alloc_granularity,
            )
            // threads_per_warp_group
        )
        mma_registers = round_down(
            (total_registers - load_registers) // num_mma_warp_groups,
            reg_alloc_granularity,
        )
        return min(248, load_registers), min(248, mma_registers)

    def __init__(
        self,
        dtype: type[cutlass.Numeric] = cutlass.Float16,
        acc_dtype: type[cutlass.Numeric] = cutlass.Float32,
        cu_seqlens_dtype: torch.dtype = torch.int64,
    ):
        self.dtype = dtype
        self.acc_dtype = acc_dtype
        self.cu_seqlens_dtype = cu_seqlens_dtype
        self.BLK = 64
        self.D = 128
        self.k_stage = 3
        self.v_stage = 2
        self.t_stage = 2
        self.alpha_stage = 4
        self.manual_cache_key(
            "dtype",
            "acc_dtype",
            "cu_seqlens_dtype",
            "BLK",
            "D",
            "k_stage",
            "v_stage",
            "t_stage",
            "alpha_stage",
        )

    @cute.jit
    def _math_order_init(self, wg_idx: cutlass.Int32):
        if cutlass.const_expr(wg_idx == self.WarpGroupRole.MATH1):
            cute.arch.barrier_arrive(
                barrier_id=NamedBarrier.MATH_WG0, number_of_threads=256
            )

    @cute.jit
    def _math_order_wait(self, wg_idx: cutlass.Int32):
        if cutlass.const_expr(wg_idx == self.WarpGroupRole.MATH0):
            cute.arch.barrier(barrier_id=NamedBarrier.MATH_WG0, number_of_threads=256)
        else:
            cute.arch.barrier(barrier_id=NamedBarrier.MATH_WG1, number_of_threads=256)

    @cute.jit
    def _math_order_notify(self, wg_idx: cutlass.Int32):
        if cutlass.const_expr(wg_idx == self.WarpGroupRole.MATH0):
            cute.arch.barrier_arrive(
                barrier_id=NamedBarrier.MATH_WG1, number_of_threads=256
            )
        else:
            cute.arch.barrier_arrive(
                barrier_id=NamedBarrier.MATH_WG0, number_of_threads=256
            )

    @cute.jit
    def store_acc_to_smem(
        self,
        tCrC: cute.Tensor,
        sC: cute.Tensor,
        tiled_mma,
        thread_idx: cutlass.Int32,
    ):
        stsm_atom = cute.make_copy_atom(
            warp.StMatrix8x8x16bOp(transpose=True, num_matrices=4), self.dtype
        )
        tiled_copy = cute.make_tiled_copy_C(stsm_atom, tiled_mma)
        thr_copy = tiled_copy.get_slice(thread_idx)
        tCsC = thr_copy.partition_D(sC)
        tCsC_align = cute.make_tensor(tCsC.iterator.align(16), tCsC.layout)
        tCrC_cvt = cute.make_fragment_like(tCrC, self.dtype)
        for i in cutlass.range(cute.size(tCrC), unroll_full=True):
            tCrC_cvt[i] = self.dtype(tCrC[i])
        tCrC_cvt_cv = thr_copy.retile(tCrC_cvt)
        cute.copy(tiled_copy, tCrC_cvt_cv, tCsC_align)

    @cute.jit
    def store_acc_to_gmem(
        self,
        tCrC: cute.Tensor,
        gC: cute.Tensor,
        tiled_mma,
        thread_idx: cutlass.Int32,
    ):
        copy_atom = cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), self.acc_dtype)
        tiled_copy = cute.make_tiled_copy_C(copy_atom, tiled_mma)
        thr_copy = tiled_copy.get_slice(thread_idx)
        tCgC = thr_copy.partition_D(gC)
        tCrC_cv = thr_copy.retile(tCrC)
        cute.autovec_copy(tCrC_cv, tCgC)

    @cute.jit
    def load_tensor_block_tma(
        self,
        tma_atom: cute.CopyAtom,
        tma_tensor: cute.Tensor,
        sTensor: cute.Tensor,
        tensor_pipeline,
        tensor_producer_state,
        tok_offset,
        t_block_start: cutlass.Int32,
        head_idx: cutlass.Int32,
        blk: cutlass.Int32,
        is_transfer: bool,
    ):
        sTensor_stage = sTensor[None, None, tensor_producer_state.index]
        if cutlass.const_expr(is_transfer):
            mTensor = tma_tensor[None, None, head_idx, t_block_start + blk]
            gTensor = cute.zipped_divide(mTensor, (self.BLK, self.BLK))[
                ((None, None), (0, 0))
            ]
        else:
            block_tok = blk * self.BLK
            mTensor = cute.domain_offset(
                (0, tok_offset + block_tok),
                tma_tensor[None, None, head_idx],
            )
            gTensor = cute.zipped_divide(mTensor, (self.D, self.BLK))[
                ((None, None), (0, 0))
            ]

        tTsT, tTgT = cpasync.tma_partition(
            tma_atom,
            0,
            cute.make_layout(1),
            cute.group_modes(sTensor_stage, 0, 2),
            cute.group_modes(gTensor, 0, 2),
        )

        tensor_pipeline.producer_acquire(tensor_producer_state)
        cute.copy(
            tma_atom,
            tTgT,
            tTsT,
            tma_bar_ptr=tensor_pipeline.producer_get_barrier(tensor_producer_state),
        )
        tensor_pipeline.producer_commit(tensor_producer_state)
        tensor_producer_state.advance()
        return tensor_producer_state

    @cute.jit
    def load_alpha_block(
        self,
        g_alpha: cute.Tensor,
        sAlpha: cute.Tensor,
        tok_offset,
        head_idx: cutlass.Int32,
        blk: cutlass.Int32,
        chunk_len: cutlass.Int32,
        num_heads: cutlass.Int32,
        alpha_stage: cutlass.Int32,
        tidx: cutlass.Int32,
    ):
        lane = tidx % 32
        sAlpha_stage = sAlpha[None, None, alpha_stage]
        for i in cutlass.range_constexpr(2):
            row = lane + i * 32
            tok = blk * self.BLK + row
            alpha = cutlass.Float32(1.0)
            if tok < chunk_len:
                alpha = cutlass.Float32(
                    g_alpha[(tok_offset + tok) * num_heads + head_idx]
                )
            sAlpha_stage[row, AlphaProcessor.CUMSUM_LOG] = alpha

    @cute.jit
    def scale_acc_by_scalar(
        self,
        tCrC: cute.Tensor,
        coeff: cutlass.Float32,
    ):
        for i in cutlass.range(cute.size(tCrC), unroll_full=True):
            tCrC[i] = cutlass.Float32(tCrC[i]) * coeff

    @cute.jit
    def compute_loop_body(
        self,
        sV_DS: cute.Tensor,
        sK_DS: cute.Tensor,
        sT: cute.Tensor,
        sX_DS: cute.Tensor,
        sAlpha: cute.Tensor,
        k_pipeline,
        k_consumer_state,
        v_pipeline,
        v_consumer_state,
        t_pipeline,
        t_consumer_state,
        alpha_pipeline,
        alpha_consumer_state,
        tTransferT: cute.Tensor,
        tStateT: cute.Tensor,
        valid_len: cutlass.Int32,
        thread_idx: cutlass.Int32,
        wg_idx: cutlass.Int32,
        is_first_block: bool,
    ):
        # ── Tiled MMAs ───────────────────────────────────────────────────────
        x_tiled_mma = cute.make_tiled_mma(
            cute.make_mma_atom(
                warpgroup.MmaF16BF16Op(
                    self.dtype,
                    self.acc_dtype,
                    (64, self.BLK, 16),
                    warpgroup.OperandSource.SMEM,
                    cute.nvgpu.OperandMajorMode.MN,
                    cute.nvgpu.OperandMajorMode.K,
                )
            ),
            cute.make_layout((2, 1, 1)),
        )
        z_tiled_mma = cute.make_tiled_mma(
            cute.make_mma_atom(
                warpgroup.MmaF16BF16Op(
                    self.dtype,
                    self.acc_dtype,
                    (64, self.BLK, 16),
                    warpgroup.OperandSource.RMEM,
                    cute.nvgpu.OperandMajorMode.K,
                    cute.nvgpu.OperandMajorMode.K,
                )
            ),
            cute.make_layout((2, 1, 1)),
        )
        y_tiled_mma = z_tiled_mma
        trans_tiled_mma = cute.make_tiled_mma(
            cute.make_mma_atom(
                warpgroup.MmaF16BF16Op(
                    self.dtype,
                    self.acc_dtype,
                    (64, self.D, 16),
                    warpgroup.OperandSource.RMEM,
                    cute.nvgpu.OperandMajorMode.K,
                    cute.nvgpu.OperandMajorMode.MN,
                )
            ),
            cute.make_layout((2, 1, 1)),
        )
        state_tiled_mma = trans_tiled_mma

        x_thr_mma = x_tiled_mma.get_slice(thread_idx)
        z_thr_mma = z_tiled_mma.get_slice(thread_idx)
        y_thr_mma = z_thr_mma
        trans_thr_mma = trans_tiled_mma.get_slice(thread_idx)
        state_thr_mma = trans_thr_mma

        cK = cute.make_identity_tensor((self.D, self.BLK))

        # ── Load current block ───────────────────────────────────────────────
        k_pipeline.consumer_wait(k_consumer_state)
        v_pipeline.consumer_wait(v_consumer_state)
        t_pipeline.consumer_wait(t_consumer_state)
        alpha_pipeline.consumer_wait(alpha_consumer_state)
        cute.arch.fence_view_async_shared()

        sK = sK_DS[None, None, k_consumer_state.index]
        sV = sV_DS[None, None, v_consumer_state.index]
        sT_blk = sT[None, None, t_consumer_state.index]
        sAlpha_blk = sAlpha[None, None, alpha_consumer_state.index]
        sK_SD = select_tensor_10(sK)

        block_coeff = cutlass.Float32(sAlpha_blk[valid_len - 1, AlphaProcessor.CUMPROD])

        # ── X = T_fused K, stored as Xt = X^T for state and transfer ────────
        tXrK = x_thr_mma.make_fragment_A(x_thr_mma.partition_A(sK))
        tXrT = x_thr_mma.make_fragment_B(x_thr_mma.partition_B(sT_blk))
        tXrX = x_thr_mma.make_fragment_C(
            x_thr_mma.partition_shape_C((self.D, self.BLK))
        )
        SM90.warpgroup_fence_operand(tXrX)
        cute.nvgpu.warpgroup.fence()
        self._math_order_wait(wg_idx)
        SM90.wgmma_gemm_zero_acc(x_tiled_mma, tXrX, tXrK, tXrT)
        cute.nvgpu.warpgroup.commit_group()
        self._math_order_notify(wg_idx)
        cute.nvgpu.warpgroup.wait_group(0)
        self.store_acc_to_smem(tXrX, sX_DS, x_tiled_mma, thread_idx)
        # ensure X is visible in shared memory for WGMMA (async proxy).
        # 2 math order barrier can guarantee it, so we don't need an extra barrier here
        cute.arch.fence_view_async_shared()

        # ── Transfer: Z = M K^T, M <- gamma_end (M + Z X) ───────────────────
        tZrK = z_thr_mma.make_fragment_B(z_thr_mma.partition_B(sK_SD))
        if cutlass.const_expr(
            is_first_block
        ):  # first iter transfer matrix is identity, skip MMA
            self._math_order_wait(wg_idx)
            tTRANSrZ = load_tensor_as_a(
                sK, trans_thr_mma, thread_idx, (self.D, self.BLK), self.dtype, False
            )
            self._math_order_notify(wg_idx)
        else:
            tZrTrans = SM90.make_acc_into_op(tTransferT, z_tiled_mma, self.dtype)
            tZrZ = z_thr_mma.make_fragment_C(
                z_thr_mma.partition_shape_C((self.D, self.BLK))
            )
            SM90.warpgroup_fence_operand(tZrTrans)
            SM90.warpgroup_fence_operand(tZrZ)
            cute.nvgpu.warpgroup.fence()
            self._math_order_wait(wg_idx)
            SM90.wgmma_gemm_zero_acc(z_tiled_mma, tZrZ, tZrTrans, tZrK)
            cute.nvgpu.warpgroup.commit_group()
            self._math_order_notify(wg_idx)
            cute.nvgpu.warpgroup.wait_group(0)
            tTRANSrZ = SM90.make_acc_into_op(tZrZ, trans_tiled_mma, self.dtype)

        tTRANSrX = trans_thr_mma.make_fragment_B(trans_thr_mma.partition_B(sX_DS))
        SM90.warpgroup_fence_operand(tTRANSrZ)
        SM90.warpgroup_fence_operand(tTransferT)
        cute.nvgpu.warpgroup.fence()
        self._math_order_wait(wg_idx)
        SM90.wgmma_gemm(trans_tiled_mma, tTransferT, tTRANSrZ, tTRANSrX, True)
        cute.nvgpu.warpgroup.commit_group()
        self._math_order_notify(wg_idx)
        cute.nvgpu.warpgroup.wait_group(0)
        self.scale_acc_by_scalar(tTransferT, block_coeff)

        # ── State: Y = gamma_end S K^T - gamma_end V^T Gamma^-1, S <- gamma_end S + Y X
        tYrY = y_thr_mma.make_fragment_C(
            y_thr_mma.partition_shape_C((self.D, self.BLK))
        )
        tYcK = y_thr_mma.partition_C(cK)
        tYrV = load_tensor_as_c(
            sV,
            y_tiled_mma,
            thread_idx,
            (self.D, self.BLK),
            self.dtype,
            False,
            self.acc_dtype,
        )
        for i in cutlass.range(cute.size(tYrY), unroll_full=True):
            _, token = tYcK[i]
            neg_end_rcp = sAlpha_blk[token, AlphaProcessor.CUMPROD_NEG_END_RCP]
            tYrV[i] = tYrV[i] * neg_end_rcp

        tYrK = tZrK
        if cutlass.const_expr(not is_first_block):
            tYrS = SM90.make_acc_into_op(tStateT, y_tiled_mma, self.dtype)
            SM90.warpgroup_fence_operand(tYrS)
            SM90.warpgroup_fence_operand(tYrY)
            cute.nvgpu.warpgroup.fence()
            self._math_order_wait(wg_idx)
            SM90.wgmma_gemm_zero_acc(y_tiled_mma, tYrY, tYrS, tYrK)
            cute.nvgpu.warpgroup.commit_group()
            self._math_order_notify(wg_idx)
            cute.nvgpu.warpgroup.wait_group(0)

            for i in cutlass.range(cute.size(tYrY), unroll_full=True):
                tYrY[i] = block_coeff * tYrY[i] + tYrV[i]
        else:
            cute.basic_copy(tYrV, tYrY)

        tSTATErY = SM90.make_acc_into_op(tYrY, state_tiled_mma, self.dtype)
        tSTATErX = state_thr_mma.make_fragment_B(state_thr_mma.partition_B(sX_DS))
        SM90.warpgroup_fence_operand(tSTATErY)
        self.scale_acc_by_scalar(tStateT, block_coeff)
        SM90.warpgroup_fence_operand(tStateT)
        cute.nvgpu.warpgroup.fence()
        self._math_order_wait(wg_idx)
        SM90.wgmma_gemm(state_tiled_mma, tStateT, tSTATErY, tSTATErX, True)
        cute.nvgpu.warpgroup.commit_group()
        self._math_order_notify(wg_idx)
        cute.nvgpu.warpgroup.wait_group(0)

        k_pipeline.consumer_release(k_consumer_state)
        k_consumer_state.advance()
        v_pipeline.consumer_release(v_consumer_state)
        v_consumer_state.advance()
        t_pipeline.consumer_release(t_consumer_state)
        t_consumer_state.advance()
        alpha_pipeline.consumer_release(alpha_consumer_state)
        alpha_consumer_state.advance()
        return (
            k_consumer_state,
            v_consumer_state,
            t_consumer_state,
            alpha_consumer_state,
        )

    @cute.jit
    def run_load_tensor_role(
        self,
        tma_atom: cute.CopyAtom,
        tma_tensor: cute.Tensor,
        sTensor: cute.Tensor,
        tensor_pipeline,
        tensor_producer_state,
        tok_offset,
        t_block_start: cutlass.Int32,
        head_idx: cutlass.Int32,
        num_blocks: cutlass.Int32,
        is_transfer: bool,
    ):
        for blk in cutlass.range(num_blocks, unroll=1):
            tensor_producer_state = self.load_tensor_block_tma(
                tma_atom,
                tma_tensor,
                sTensor,
                tensor_pipeline,
                tensor_producer_state,
                tok_offset,
                t_block_start,
                head_idx,
                blk,
                is_transfer,
            )
        return tensor_producer_state

    @cute.jit
    def run_load_alpha_role(
        self,
        g_alpha: cute.Tensor,
        sAlpha: cute.Tensor,
        alpha_pipeline,
        alpha_producer_state,
        tok_offset,
        head_idx: cutlass.Int32,
        chunk_len: cutlass.Int32,
        num_blocks: cutlass.Int32,
        num_heads: cutlass.Int32,
        tidx: cutlass.Int32,
    ):
        for blk in cutlass.range(num_blocks, unroll=1):
            alpha_pipeline.producer_acquire(alpha_producer_state)
            cute.arch.fence_view_async_shared()
            self.load_alpha_block(
                g_alpha,
                sAlpha,
                tok_offset,
                head_idx,
                blk,
                chunk_len,
                num_heads,
                alpha_producer_state.index,
                tidx,
            )
            AlphaProcessor().run(
                sAlpha[None, None, alpha_producer_state.index],
                cutlass.Float32(1.0),
                True,
            )
            cute.arch.fence_view_async_shared()
            alpha_pipeline.producer_commit(alpha_producer_state)
            alpha_producer_state.advance()
        return alpha_producer_state

    @cute.jit
    def run_math_role(
        self,
        sV_DS: cute.Tensor,
        sK_DS: cute.Tensor,
        sT: cute.Tensor,
        sX_DS: cute.Tensor,
        sAlpha: cute.Tensor,
        k_pipeline,
        k_consumer_state,
        v_pipeline,
        v_consumer_state,
        t_pipeline,
        t_consumer_state,
        alpha_pipeline,
        alpha_consumer_state,
        g_transfer_t: cute.Tensor,
        g_state_t: cute.Tensor,
        chunk_idx: cutlass.Int32,
        head_idx: cutlass.Int32,
        chunk_len: cutlass.Int32,
        num_blocks: cutlass.Int32,
        num_heads: cutlass.Int32,
        num_chunks: cutlass.Int32,
        wg_idx: cutlass.Int32,
        tidx: cutlass.Int32,
    ):
        acc_mma = cute.make_tiled_mma(
            cute.make_mma_atom(
                warpgroup.MmaF16BF16Op(
                    self.dtype,
                    self.acc_dtype,
                    (64, self.D, 16),
                    warpgroup.OperandSource.RMEM,
                    cute.nvgpu.OperandMajorMode.K,
                    cute.nvgpu.OperandMajorMode.MN,
                )
            ),
            cute.make_layout((2, 1, 1)),
        )
        acc_thr = acc_mma.get_slice(tidx)
        tTransferT = acc_thr.make_fragment_C(
            acc_thr.partition_shape_C((self.D, self.D))
        )
        tStateT = acc_thr.make_fragment_C(acc_thr.partition_shape_C((self.D, self.D)))
        cTransfer = cute.make_identity_tensor((self.D, self.D))
        tTransferC = acc_thr.partition_C(cTransfer)
        tStateT.fill(self.acc_dtype(0.0))
        for i in cutlass.range(cute.size(tTransferT), unroll_full=True):
            row, col = tTransferC[i]
            value = cutlass.Float32(0.0)
            if row == col:
                value = cutlass.Float32(1.0)
            tTransferT[i] = value

        valid_len = chunk_len
        if valid_len > self.BLK:
            valid_len = self.BLK

        (
            k_consumer_state,
            v_consumer_state,
            t_consumer_state,
            alpha_consumer_state,
        ) = self.compute_loop_body(
            sV_DS,
            sK_DS,
            sT,
            sX_DS,
            sAlpha,
            k_pipeline,
            k_consumer_state,
            v_pipeline,
            v_consumer_state,
            t_pipeline,
            t_consumer_state,
            alpha_pipeline,
            alpha_consumer_state,
            tTransferT,
            tStateT,
            valid_len,
            tidx,
            wg_idx,
            True,
        )

        for blk in cutlass.range(1, num_blocks, 1, unroll=1):
            block_start = blk * self.BLK
            valid_len = chunk_len - block_start
            if valid_len > self.BLK:
                valid_len = self.BLK

            (
                k_consumer_state,
                v_consumer_state,
                t_consumer_state,
                alpha_consumer_state,
            ) = self.compute_loop_body(
                sV_DS,
                sK_DS,
                sT,
                sX_DS,
                sAlpha,
                k_pipeline,
                k_consumer_state,
                v_pipeline,
                v_consumer_state,
                t_pipeline,
                t_consumer_state,
                alpha_pipeline,
                alpha_consumer_state,
                tTransferT,
                tStateT,
                valid_len,
                tidx,
                wg_idx,
                False,
            )

        out_layout = cute.make_layout(
            (self.D, self.D, num_heads, num_chunks),
            stride=(self.D, 1, self.D * self.D, self.D * self.D * num_heads),
        )
        mTransferT = cute.make_tensor(g_transfer_t.iterator, out_layout)
        mStateT = cute.make_tensor(g_state_t.iterator, out_layout)
        self.store_acc_to_gmem(
            tTransferT, mTransferT[None, None, head_idx, chunk_idx], acc_mma, tidx
        )
        self.store_acc_to_gmem(
            tStateT, mStateT[None, None, head_idx, chunk_idx], acc_mma, tidx
        )
        return (
            k_consumer_state,
            v_consumer_state,
            t_consumer_state,
            alpha_consumer_state,
        )

    @cute.jit
    def __call__(
        self,
        g_k: cute.Tensor,
        g_v: cute.Tensor,
        g_t: cute.Tensor,
        g_alpha: cute.Tensor,
        g_transfer_t: cute.Tensor,
        g_state_t: cute.Tensor,
        g_cu_seqlens: cute.Tensor,
        chunk_len: cutlass.Int32,
        num_k_heads: cutlass.Int32,
        num_v_heads: cutlass.Int32,
        num_sab_heads: cutlass.Int32,
        total_cp_chunks: cutlass.Int32,
        max_cp_chunks_per_seq: cutlass.Int32,
        num_seqs: cutlass.Int32,
        stream,
    ):
        qkv_smem_layout_atom = warpgroup.make_smem_layout_atom(
            warpgroup.SmemLayoutAtomKind.K_SW128,
            self.dtype,
        )
        k_storage_layout_sd = cute.tile_to_shape(
            qkv_smem_layout_atom,
            (self.BLK, self.D, self.k_stage),
            order=(0, 1, 2),
        )
        k_storage_layout_ds = cute.select(k_storage_layout_sd, [1, 0, 2])
        k_tma_layout_ds = cute.slice_(k_storage_layout_ds, (None, None, 0))
        v_storage_layout_sd = cute.tile_to_shape(
            qkv_smem_layout_atom,
            (self.BLK, self.D, self.v_stage),
            order=(0, 1, 2),
        )
        v_storage_layout_ds = cute.select(v_storage_layout_sd, [1, 0, 2])
        v_tma_layout_ds = cute.slice_(v_storage_layout_ds, (None, None, 0))
        x_smem_layout_atom = cute.make_layout((8, 8), stride=(8, 1))
        x_storage_layout_sd = cute.tile_to_shape(
            x_smem_layout_atom,
            (self.BLK, self.D),
            order=(0, 1),
        )
        x_storage_layout_ds = cute.select(x_storage_layout_sd, [1, 0])
        t_storage_layout = cute.tile_to_shape(
            qkv_smem_layout_atom,
            (self.BLK, self.BLK, self.t_stage),
            order=(0, 1, 2),
        )
        t_tma_layout = cute.slice_(t_storage_layout, (None, None, 0))
        tma_load_op = cpasync.CopyBulkTensorTileG2SOp()
        tma_atom_k, tma_tensor_k = cpasync.make_tiled_tma_atom(
            tma_load_op, g_k, k_tma_layout_ds, (self.D, self.BLK)
        )
        tma_atom_v, tma_tensor_v = cpasync.make_tiled_tma_atom(
            tma_load_op, g_v, v_tma_layout_ds, (self.D, self.BLK)
        )
        tma_atom_t, tma_tensor_t = cpasync.make_tiled_tma_atom(
            tma_load_op, g_t, t_tma_layout, (self.BLK, self.BLK)
        )
        dtype_bytes = self.dtype.width // 8
        self.tma_load_k_bytes = cute.size(k_tma_layout_ds) * dtype_bytes
        self.tma_load_v_bytes = cute.size(v_tma_layout_ds) * dtype_bytes
        self.tma_load_t_bytes = cute.size(t_tma_layout) * dtype_bytes

        @cute.struct
        class SharedStorage:
            k_mbar_ptr: cute.struct.MemRange[cutlass.Int64, self.k_stage * 2]
            v_mbar_ptr: cute.struct.MemRange[cutlass.Int64, self.v_stage * 2]
            t_mbar_ptr: cute.struct.MemRange[cutlass.Int64, self.t_stage * 2]
            alpha_mbar_ptr: cute.struct.MemRange[cutlass.Int64, self.alpha_stage * 2]
            smem_v: cute.struct.Align[
                cute.struct.MemRange[self.dtype, cute.cosize(v_storage_layout_sd)], 128
            ]
            smem_k: cute.struct.Align[
                cute.struct.MemRange[self.dtype, cute.cosize(k_storage_layout_sd)], 128
            ]
            smem_x: cute.struct.Align[
                cute.struct.MemRange[self.dtype, cute.cosize(x_storage_layout_ds)], 128
            ]
            smem_t: cute.struct.Align[
                cute.struct.MemRange[self.dtype, cute.cosize(t_storage_layout)], 16
            ]
            smem_alpha: cute.struct.Align[
                cute.struct.MemRange[
                    cutlass.Float32,
                    self.BLK * AlphaProcessor.NUM_CHANNELS * self.alpha_stage,
                ],
                16,
            ]

        self.shared_storage = SharedStorage
        self.kernel(
            g_alpha,
            tma_atom_k,
            tma_tensor_k,
            tma_atom_v,
            tma_tensor_v,
            tma_atom_t,
            tma_tensor_t,
            g_transfer_t,
            g_state_t,
            g_cu_seqlens,
            chunk_len,
            num_k_heads,
            num_v_heads,
            num_sab_heads,
            total_cp_chunks,
            num_seqs,
        ).launch(
            grid=(num_sab_heads * max_cp_chunks_per_seq, num_seqs, 1),
            block=(384, 1, 1),
            max_number_threads=(384, 1, 1),
            stream=stream,
            min_blocks_per_mp=1,
        )

    @cute.kernel
    def kernel(
        self,
        g_alpha: cute.Tensor,
        tma_atom_k: cute.CopyAtom,
        tma_tensor_k: cute.Tensor,
        tma_atom_v: cute.CopyAtom,
        tma_tensor_v: cute.Tensor,
        tma_atom_t: cute.CopyAtom,
        tma_tensor_t: cute.Tensor,
        g_transfer_t: cute.Tensor,
        g_state_t: cute.Tensor,
        g_cu_seqlens: cute.Tensor,
        chunk_len: cutlass.Int32,
        num_k_heads: cutlass.Int32,
        num_v_heads: cutlass.Int32,
        num_sab_heads: cutlass.Int32,
        total_cp_chunks: cutlass.Int32,
        num_seqs: cutlass.Int32,
    ):
        NUM_LOAD_WARP_GROUPS = 1
        NUM_MMA_WARP_GROUPS = 2
        THREADS_PER_WARP_GROUP = 128
        MIN_BLOCKS_PER_MP = 1
        MAX_THREADS_PER_BLOCK = (
            NUM_LOAD_WARP_GROUPS + NUM_MMA_WARP_GROUPS
        ) * THREADS_PER_WARP_GROUP
        load_registers, mma_registers = self.get_register_requirements(
            MAX_THREADS_PER_BLOCK,
            MIN_BLOCKS_PER_MP,
            NUM_MMA_WARP_GROUPS,
            THREADS_PER_WARP_GROUP,
        )

        tidx, _, _ = cute.arch.thread_idx()
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        warp_group_idx = cute.arch.make_warp_uniform(tidx // THREADS_PER_WARP_GROUP)
        local_tidx = tidx % THREADS_PER_WARP_GROUP
        bx, seq_idx, _ = cute.arch.block_idx()
        sab_head_idx = bx % num_sab_heads
        k_head_idx = sab_head_idx * num_k_heads // num_sab_heads
        v_head_idx = sab_head_idx * num_v_heads // num_sab_heads
        chunk_idx_in_seq = bx // num_sab_heads
        seq_start = g_cu_seqlens[seq_idx]
        seq_len = cutlass.Int32(g_cu_seqlens[seq_idx + 1] - seq_start)
        num_cp_chunks = chunks_for_len(seq_len, chunk_len)
        is_valid_chunk = chunk_idx_in_seq < num_cp_chunks

        tok_offset = seq_start + chunk_idx_in_seq * chunk_len
        cp_chunk_idx = varlen_chunk_idx(seq_idx, seq_start, chunk_idx_in_seq, chunk_len)
        valid_chunk_len = varlen_chunk_valid_len(seq_len, chunk_idx_in_seq, chunk_len)
        num_blocks = (valid_chunk_len + self.BLK - 1) // self.BLK
        t_blocks_per_cp_chunk = (chunk_len + self.BLK - 1) // self.BLK
        t_block_start = varlen_chunk_idx(
            seq_idx, seq_start, chunk_idx_in_seq * t_blocks_per_cp_chunk, self.BLK
        )

        qkv_smem_layout_atom = warpgroup.make_smem_layout_atom(
            warpgroup.SmemLayoutAtomKind.K_SW128,
            self.dtype,
        )
        k_storage_layout_sd = cute.tile_to_shape(
            qkv_smem_layout_atom,
            (self.BLK, self.D, self.k_stage),
            order=(0, 1, 2),
        )
        k_storage_layout_ds = cute.select(k_storage_layout_sd, [1, 0, 2])
        v_storage_layout_sd = cute.tile_to_shape(
            qkv_smem_layout_atom,
            (self.BLK, self.D, self.v_stage),
            order=(0, 1, 2),
        )
        v_storage_layout_ds = cute.select(v_storage_layout_sd, [1, 0, 2])
        x_smem_layout_atom = cute.make_layout((8, 8), stride=(8, 1))
        x_storage_layout_sd = cute.tile_to_shape(
            x_smem_layout_atom,
            (self.BLK, self.D),
            order=(0, 1),
        )
        x_storage_layout_ds = cute.select(x_storage_layout_sd, [1, 0])
        t_storage_layout = cute.tile_to_shape(
            qkv_smem_layout_atom,
            (self.BLK, self.BLK, self.t_stage),
            order=(0, 1, 2),
        )

        alpha_layout = cute.make_layout(
            (self.BLK, AlphaProcessor.NUM_CHANNELS, self.alpha_stage)
        )

        allocator = cutlass.utils.SmemAllocator()
        storage = allocator.allocate(self.shared_storage)
        sV_DS = storage.smem_v.get_tensor(
            v_storage_layout_ds.outer, swizzle=v_storage_layout_ds.inner
        )
        sK_DS = storage.smem_k.get_tensor(
            k_storage_layout_ds.outer, swizzle=k_storage_layout_ds.inner
        )
        sX_DS = storage.smem_x.get_tensor(x_storage_layout_ds)
        sT = storage.smem_t.get_tensor(
            t_storage_layout.outer, swizzle=t_storage_layout.inner
        )
        sAlpha = storage.smem_alpha.get_tensor(alpha_layout)

        ldst_warp_role = cute.arch.make_warp_uniform(warp_idx % 4)
        if ldst_warp_role == self.LoadWarpRole.LOAD_K:
            cpasync.prefetch_descriptor(tma_atom_k)
        elif ldst_warp_role == self.LoadWarpRole.LOAD_V:
            cpasync.prefetch_descriptor(tma_atom_v)
        elif ldst_warp_role == self.LoadWarpRole.LOAD_T:
            cpasync.prefetch_descriptor(tma_atom_t)

        load_producer_group = pipeline.CooperativeGroup(pipeline.Agent.Thread, 1)
        load_consumer_group = pipeline.CooperativeGroup(pipeline.Agent.Thread, 8)
        alpha_producer_group = pipeline.CooperativeGroup(pipeline.Agent.Thread, 32)
        alpha_consumer_group = pipeline.CooperativeGroup(pipeline.Agent.Thread, 256)
        k_pipeline = pipeline.PipelineTmaAsync.create(
            barrier_storage=storage.k_mbar_ptr.data_ptr(),
            num_stages=self.k_stage,
            producer_group=load_producer_group,
            consumer_group=load_consumer_group,
            tx_count=self.tma_load_k_bytes,
            cta_layout_vmnk=cute.make_layout((1, 1, 1, 1)),
        )
        v_pipeline = pipeline.PipelineTmaAsync.create(
            barrier_storage=storage.v_mbar_ptr.data_ptr(),
            num_stages=self.v_stage,
            producer_group=load_producer_group,
            consumer_group=load_consumer_group,
            tx_count=self.tma_load_v_bytes,
            cta_layout_vmnk=cute.make_layout((1, 1, 1, 1)),
        )
        t_pipeline = pipeline.PipelineTmaAsync.create(
            barrier_storage=storage.t_mbar_ptr.data_ptr(),
            num_stages=self.t_stage,
            producer_group=load_producer_group,
            consumer_group=load_consumer_group,
            tx_count=self.tma_load_t_bytes,
            cta_layout_vmnk=cute.make_layout((1, 1, 1, 1)),
        )
        alpha_pipeline = pipeline.PipelineAsync.create(
            barrier_storage=storage.alpha_mbar_ptr.data_ptr(),
            num_stages=self.alpha_stage,
            producer_group=alpha_producer_group,
            consumer_group=alpha_consumer_group,
        )
        k_producer_state = pipeline.make_pipeline_state(
            pipeline.PipelineUserType.Producer, self.k_stage
        )
        v_producer_state = pipeline.make_pipeline_state(
            pipeline.PipelineUserType.Producer, self.v_stage
        )
        t_producer_state = pipeline.make_pipeline_state(
            pipeline.PipelineUserType.Producer, self.t_stage
        )
        alpha_producer_state = pipeline.make_pipeline_state(
            pipeline.PipelineUserType.Producer, self.alpha_stage
        )
        k_consumer_state = pipeline.make_pipeline_state(
            pipeline.PipelineUserType.Consumer, self.k_stage
        )
        v_consumer_state = pipeline.make_pipeline_state(
            pipeline.PipelineUserType.Consumer, self.v_stage
        )
        t_consumer_state = pipeline.make_pipeline_state(
            pipeline.PipelineUserType.Consumer, self.t_stage
        )
        alpha_consumer_state = pipeline.make_pipeline_state(
            pipeline.PipelineUserType.Consumer, self.alpha_stage
        )
        cute.arch.mbarrier_init_fence()
        if warp_group_idx == self.WarpGroupRole.MATH1:
            self._math_order_init(self.WarpGroupRole.MATH1)
        cute.arch.sync_threads()

        if is_valid_chunk:
            if warp_group_idx == self.WarpGroupRole.LOAD:
                cute.arch.setmaxregister_decrease(load_registers)
                if ldst_warp_role == self.LoadWarpRole.LOAD_K:
                    k_producer_state = self.run_load_tensor_role(
                        tma_atom_k,
                        tma_tensor_k,
                        sK_DS,
                        k_pipeline,
                        k_producer_state,
                        tok_offset,
                        t_block_start,
                        k_head_idx,
                        num_blocks,
                        False,
                    )
                elif ldst_warp_role == self.LoadWarpRole.LOAD_V:
                    v_producer_state = self.run_load_tensor_role(
                        tma_atom_v,
                        tma_tensor_v,
                        sV_DS,
                        v_pipeline,
                        v_producer_state,
                        tok_offset,
                        t_block_start,
                        v_head_idx,
                        num_blocks,
                        False,
                    )
                elif ldst_warp_role == self.LoadWarpRole.LOAD_T:
                    t_producer_state = self.run_load_tensor_role(
                        tma_atom_t,
                        tma_tensor_t,
                        sT,
                        t_pipeline,
                        t_producer_state,
                        tok_offset,
                        t_block_start,
                        sab_head_idx,
                        num_blocks,
                        True,
                    )
                else:
                    alpha_producer_state = self.run_load_alpha_role(
                        g_alpha,
                        sAlpha,
                        alpha_pipeline,
                        alpha_producer_state,
                        tok_offset,
                        sab_head_idx,
                        valid_chunk_len,
                        num_blocks,
                        num_sab_heads,
                        local_tidx,
                    )
            elif warp_group_idx == self.WarpGroupRole.MATH0:
                cute.arch.setmaxregister_increase(mma_registers)
                math_tidx = tidx - THREADS_PER_WARP_GROUP
                (
                    k_consumer_state,
                    v_consumer_state,
                    t_consumer_state,
                    alpha_consumer_state,
                ) = self.run_math_role(
                    sV_DS,
                    sK_DS,
                    sT,
                    sX_DS,
                    sAlpha,
                    k_pipeline,
                    k_consumer_state,
                    v_pipeline,
                    v_consumer_state,
                    t_pipeline,
                    t_consumer_state,
                    alpha_pipeline,
                    alpha_consumer_state,
                    g_transfer_t,
                    g_state_t,
                    cp_chunk_idx,
                    sab_head_idx,
                    valid_chunk_len,
                    num_blocks,
                    num_sab_heads,
                    total_cp_chunks,
                    self.WarpGroupRole.MATH0,
                    math_tidx,
                )
            else:
                cute.arch.setmaxregister_increase(mma_registers)
                math_tidx = tidx - THREADS_PER_WARP_GROUP
                (
                    k_consumer_state,
                    v_consumer_state,
                    t_consumer_state,
                    alpha_consumer_state,
                ) = self.run_math_role(
                    sV_DS,
                    sK_DS,
                    sT,
                    sX_DS,
                    sAlpha,
                    k_pipeline,
                    k_consumer_state,
                    v_pipeline,
                    v_consumer_state,
                    t_pipeline,
                    t_consumer_state,
                    alpha_pipeline,
                    alpha_consumer_state,
                    g_transfer_t,
                    g_state_t,
                    cp_chunk_idx,
                    sab_head_idx,
                    valid_chunk_len,
                    num_blocks,
                    num_sab_heads,
                    total_cp_chunks,
                    self.WarpGroupRole.MATH1,
                    math_tidx,
                )


@functools.cache
def _get_mn_precompute_kernel(kernel_dtype, cu_seqlens_dtype):
    return CPDeltaRuleMNPrecomputeSm90(kernel_dtype, cu_seqlens_dtype=cu_seqlens_dtype)


def cp_delta_rule_mn_precompute_dsl_sm90(
    k: torch.Tensor,
    v: torch.Tensor,
    t: torch.Tensor,
    alpha: torch.Tensor,
    cu_seqlens: torch.Tensor,
    total_seqlen: int,
    cp_chunk_len: int = 4096,
    max_seqlen: int | None = None,
    *,
    _skip_check: bool = False,
    _device=None,
    _stream=None,
):
    """Run the SM90 CP preprocess kernel and return its native output layout.

    Flat varlen input returns transfer/state workspaces with shape
    `(total_cp_chunks, num_heads, DimV, DimK)`, where
    `total_cp_chunks = chunk_bound(num_seqs, total_seqlen, cp_chunk_len)`.

    Inputs must already be contiguous. This wrapper validates that contract but
    does not materialize contiguous copies.
    """
    import cuda.bindings.driver as cuda_driver

    device = k.device if _device is None else _device
    if not _skip_check:
        if k.ndim != 3:
            raise RuntimeError(
                f"k must have shape (total_seqlen, num_k_heads, D), got {tuple(k.shape)}"
            )
        if v.ndim != 3 or v.shape[0] != k.shape[0] or v.shape[2] != k.shape[2]:
            raise RuntimeError(
                f"v must have shape (total_seqlen, num_v_heads, D), got {tuple(v.shape)}"
            )
        if alpha.ndim != 2 or alpha.shape[0] != k.shape[0]:
            raise RuntimeError(
                f"alpha must have shape (total_seqlen, num_sab_heads), got {tuple(alpha.shape)}"
            )
        if total_seqlen != k.shape[0]:
            raise RuntimeError(
                f"total_seqlen must match k.shape[0], got {total_seqlen} and {k.shape[0]}"
            )
        if cp_chunk_len % 64 != 0:
            raise RuntimeError(
                f"cp_chunk_len must be a multiple of 64, got {cp_chunk_len}"
            )
        if not is_integer_dtype(cu_seqlens.dtype):
            raise RuntimeError(
                f"cu_seqlens must have an integer dtype, got {cu_seqlens.dtype}"
            )
        if not cu_seqlens.is_contiguous():
            raise RuntimeError("cu_seqlens must be contiguous")
    num_seqs = cu_seqlens.shape[0] - 1
    if max_seqlen is None:
        raise RuntimeError("max_seqlen must be provided")
    if not _skip_check and max_seqlen <= 0:
        raise RuntimeError(f"max_seqlen must be positive, got {max_seqlen}")
    _, num_k_heads, d = k.shape
    num_v_heads = v.shape[1]
    num_sab_heads = alpha.shape[1]
    if not _skip_check:
        if num_sab_heads < num_k_heads or num_sab_heads % num_k_heads != 0:
            raise RuntimeError(
                "alpha heads must be a positive multiple of k heads, "
                f"got alpha heads={num_sab_heads} and k heads={num_k_heads}"
            )
        if num_sab_heads < num_v_heads or num_sab_heads % num_v_heads != 0:
            raise RuntimeError(
                "alpha heads must be a positive multiple of v heads, "
                f"got alpha heads={num_sab_heads} and v heads={num_v_heads}"
            )
    total_t_blocks = workspace_num_chunks_host(cu_seqlens, 64, total_seqlen)
    if not _skip_check and t.shape != (total_t_blocks, num_sab_heads, 64, 64):
        raise RuntimeError(
            "t must have shape "
            f"{(total_t_blocks, num_sab_heads, 64, 64)}, got {tuple(t.shape)}"
        )
    total_cp_chunks = workspace_num_chunks_host(cu_seqlens, cp_chunk_len, total_seqlen)
    if not _skip_check:
        if k.shape[-1] != 128:
            raise RuntimeError(
                f"CPDeltaRuleMNPrecomputeSm90 only supports D=128, got {k.shape[-1]}"
            )
        if k.dtype not in (torch.float16, torch.bfloat16):
            raise RuntimeError(
                f"CPDeltaRuleMNPrecomputeSm90 only supports fp16/bf16 inputs, got {k.dtype}"
            )
        if t.dtype != k.dtype:
            raise RuntimeError(
                f"t dtype must match k dtype, got {t.dtype} and {k.dtype}"
            )
        for name, tensor in (("k", k), ("v", v), ("t", t), ("alpha", alpha)):
            if not tensor.is_contiguous():
                raise RuntimeError(f"{name} must be contiguous")
    max_cp_chunks_per_seq = max_num_chunks_host(max_seqlen, cp_chunk_len)
    k_tma = k.as_strided(
        (d, total_seqlen, num_k_heads),
        (1, num_k_heads * d, d),
    )
    v_tma = v.as_strided(
        (d, total_seqlen, num_v_heads),
        (1, num_v_heads * d, d),
    )
    t_tma = t.as_strided(
        (64, 64, num_sab_heads, total_t_blocks),
        (
            64,
            1,
            64 * 64,
            num_sab_heads * 64 * 64,
        ),
    )
    workspace_shape = (total_cp_chunks, num_sab_heads, d, d)
    transfer_t = _get_cp_workspace(
        "gdn_cp_sm90_local_transfer", workspace_shape, torch.float32, device
    )
    state_t = _get_cp_workspace(
        "gdn_cp_sm90_local_state", workspace_shape, torch.float32, device
    )
    if total_cp_chunks == 0:
        return transfer_t, state_t

    kernel_dtype = {
        torch.float16: cutlass.Float16,
        torch.bfloat16: cutlass.BFloat16,
    }[k.dtype]

    stream = (
        _stream
        if _stream is not None
        else cuda_driver.CUstream(torch.cuda.current_stream(device).cuda_stream)
    )

    kernel = _get_mn_precompute_kernel(kernel_dtype, cu_seqlens.dtype)
    compiled = get_cached_compile(kernel, _SM90_COMPILE_OPTIONS)
    if compiled is None:
        from_dlpack = lambda *args, **kwargs: cute.runtime.from_dlpack(
            *args, **{**kwargs, "enable_tvm_ffi": True}
        )
        kernel_args = (
            from_dlpack(k_tma, assumed_align=16).mark_layout_dynamic(leading_dim=0),
            from_dlpack(v_tma, assumed_align=16).mark_layout_dynamic(leading_dim=0),
            from_dlpack(t_tma, assumed_align=16).mark_layout_dynamic(leading_dim=1),
            from_dlpack(alpha.view(-1), assumed_align=16).mark_layout_dynamic(),
            from_dlpack(transfer_t.view(-1), assumed_align=16).mark_layout_dynamic(),
            from_dlpack(state_t.view(-1), assumed_align=16).mark_layout_dynamic(),
            from_dlpack(cu_seqlens, assumed_align=8).mark_layout_dynamic(),
            cutlass.Int32(cp_chunk_len),
            cutlass.Int32(num_k_heads),
            cutlass.Int32(num_v_heads),
            cutlass.Int32(num_sab_heads),
            cutlass.Int32(total_cp_chunks),
            cutlass.Int32(max_cp_chunks_per_seq),
            cutlass.Int32(num_seqs),
            stream,
        )
        compiled = cached_compile(
            kernel, *kernel_args, compile_options=_SM90_COMPILE_OPTIONS
        )
    compiled(
        k_tma,
        v_tma,
        t_tma,
        alpha.view(-1),
        transfer_t.view(-1),
        state_t.view(-1),
        cu_seqlens,
        cp_chunk_len,
        num_k_heads,
        num_v_heads,
        num_sab_heads,
        total_cp_chunks,
        max_cp_chunks_per_seq,
        num_seqs,
        stream,
    )
    return transfer_t, state_t


class CPDeltaRuleFixupHmmaSm90(KeyedCompileMixin):
    class WarpGroupRole(IntEnum):
        LOAD = 0
        MATH = 1

    class LoadWarpRole(IntEnum):
        LOAD_M = 0
        LOAD_N = 1

    @staticmethod
    def get_register_requirement(
        max_threads_per_block: int,
        min_blocks_per_multiprocessor: int,
    ) -> int:
        reg_alloc_granularity = 8
        registers_per_thread = (
            round_down(
                64 * 1024 // min_blocks_per_multiprocessor,
                max_threads_per_block * reg_alloc_granularity,
            )
            // max_threads_per_block
        )
        return min(248, registers_per_thread)

    def __init__(
        self,
        needs_initial_state: bool = False,
        initial_state_dtype: type[cutlass.Numeric] = cutlass.Float32,
        use_state_indices: bool = False,
        cu_seqlens_dtype: torch.dtype = torch.int64,
        state_indices_dtype: torch.dtype | None = None,
        initial_state_inner_strides: tuple[int, ...] | None = None,
    ):
        self.needs_initial_state = needs_initial_state
        self.initial_state_dtype = initial_state_dtype
        self.use_state_indices = use_state_indices
        self.cu_seqlens_dtype = cu_seqlens_dtype
        self.state_indices_dtype = state_indices_dtype
        self.initial_state_inner_strides = initial_state_inner_strides
        self.D = 128
        self.rows_per_cta = 64
        self.row_ctas = 2
        self.threads_per_cta = 256
        self.num_warps = 8
        self.m_stage = 2
        self.n_stage = 2
        self.num_col_tiles = 16
        self.num_row_tiles = 4
        self.num_tiles = 64
        self.k_tiles = 16
        self.min_blocks_per_mp = 1
        self.registers_per_thread = self.get_register_requirement(
            self.threads_per_cta,
            self.min_blocks_per_mp,
        )
        self.use_3xtf32 = False
        self.manual_cache_key(
            "needs_initial_state",
            "initial_state_dtype",
            "use_state_indices",
            "cu_seqlens_dtype",
            "state_indices_dtype",
            "initial_state_inner_strides",
            "D",
            "rows_per_cta",
            "row_ctas",
            "threads_per_cta",
            "num_warps",
            "m_stage",
            "n_stage",
            "num_col_tiles",
            "num_row_tiles",
            "num_tiles",
            "k_tiles",
            "min_blocks_per_mp",
            "registers_per_thread",
            "use_3xtf32",
        )

    @cute.jit
    def load_fixup_tma(
        self,
        tma_atom: cute.CopyAtom,
        tma_tensor: cute.Tensor,
        sTensor: cute.Tensor,
        tensor_pipeline,
        tensor_producer_state,
        chunk_start: cutlass.Int32,
        chunk_idx_in_seq: cutlass.Int32,
        head_idx: cutlass.Int32,
        row_cta_idx: cutlass.Int32,
        is_state: bool,
    ):
        chunk_idx = chunk_start + chunk_idx_in_seq
        sTensor_stage = sTensor[None, None, tensor_producer_state.index]
        if cutlass.const_expr(is_state):
            row_offset = row_cta_idx * self.rows_per_cta
            mTensor = cute.domain_offset(
                (row_offset, 0),
                tma_tensor[None, None, head_idx, chunk_idx],
            )
            gTensor = cute.zipped_divide(mTensor, (self.rows_per_cta, self.D))[
                ((None, None), (0, 0))
            ]
        else:
            gTensor = cute.zipped_divide(
                tma_tensor[None, None, head_idx, chunk_idx], (self.D, self.D)
            )[((None, None), (0, 0))]

        tTsT, tTgT = cpasync.tma_partition(
            tma_atom,
            0,
            cute.make_layout(1),
            cute.group_modes(sTensor_stage, 0, 2),
            cute.group_modes(gTensor, 0, 2),
        )
        tensor_pipeline.producer_acquire(tensor_producer_state)
        cute.copy(
            tma_atom,
            tTgT,
            tTsT,
            tma_bar_ptr=tensor_pipeline.producer_get_barrier(tensor_producer_state),
        )
        tensor_pipeline.producer_commit(tensor_producer_state)
        tensor_producer_state.advance()
        return tensor_producer_state

    @cute.jit
    def store_fixed_state(
        self,
        tiled_store_C,
        tSMrState_store: cute.Tensor,
        tSMgFixedState: cute.Tensor,
        chunk_idx: cutlass.Int32,
    ):
        tSMgFixedState_stage = tSMgFixedState[None, None, None, chunk_idx]
        tSMgFixedState_stage = cute.make_tensor(
            tSMgFixedState_stage.iterator.align(8),
            tSMgFixedState_stage.layout,
        )
        cute.copy(tiled_store_C, tSMrState_store, tSMgFixedState_stage)

    @cute.jit
    def run_fixup_loop(
        self,
        sM: cute.Tensor,
        sN: cute.Tensor,
        m_pipeline,
        m_consumer_state,
        n_pipeline,
        n_consumer_state,
        gFixedState: cute.Tensor,
        gInitialState: cute.Tensor,
        num_chunks: cutlass.Int32,
        total_cp_chunks: cutlass.Int32,
        chunk_start: cutlass.Int32,
        seq_idx: cutlass.Int32,
        head_idx: cutlass.Int32,
        row_cta_idx: cutlass.Int32,
        math_tidx: cutlass.Int32,
    ):
        warp_idx = math_tidx // 32
        lane_idx = math_tidx - warp_idx * 32
        tiled_mma = cute.make_tiled_mma(WarpMmaTF32Op((16, 8, 8)))
        copy_atom = cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), cutlass.Float32)
        store_atom = cute.make_copy_atom(
            cute.nvgpu.CopyR2GOp(), cutlass.Float32, num_bits_per_copy=64
        )
        tiled_copy_C = cute.make_tiled_copy_C(copy_atom, tiled_mma)
        tiled_store_C = cute.make_tiled_copy_C(store_atom, tiled_mma)
        thr_copy_C = tiled_copy_C.get_slice(lane_idx)  # for N, local state
        thr_store_C = tiled_store_C.get_slice(lane_idx)

        tSMrS = cute.make_rmem_tensor(
            tiled_mma.partition_shape_C((16, self.D)), cutlass.Float32
        )
        tSMrM = cute.make_rmem_tensor(
            tiled_mma.partition_shape_B((self.D, self.D)), cutlass.Float32
        )
        sM_NK = select_tensor_10(sM)
        tSMrState = cute.make_rmem_tensor(
            tiled_mma.partition_shape_C((16, self.D)), cutlass.Float32
        )
        tSMrState_cv = thr_copy_C.retile(tSMrState)
        tSMrState_store = thr_store_C.retile(tSMrState)

        row_base = warp_idx * 16
        global_row_base = row_cta_idx * self.rows_per_cta + row_base
        sN_warp = cute.local_tile(sN, (16, self.D, self.n_stage), (warp_idx, 0, 0))
        gFixedState_warp = cute.local_tile(
            gFixedState[None, None, head_idx, None],
            (16, self.D, total_cp_chunks),
            (global_row_base // 16, 0, 0),
        )
        if cutlass.const_expr(self.needs_initial_state):
            gInitialState_warp = cute.local_tile(
                gInitialState[None, None, head_idx, seq_idx],
                (16, self.D),
                (global_row_base // 16, 0),
            )
        tSMsN = thr_copy_C.partition_S(sN_warp)
        tSMgFixedState = thr_store_C.partition_D(gFixedState_warp)
        if cutlass.const_expr(self.needs_initial_state):
            tSMgInitialState = thr_copy_C.partition_S(gInitialState_warp)

        start = cutlass.Int32(0)
        if cutlass.const_expr(not self.needs_initial_state):
            # NOTE: assume initial state is always zero, S_c1 = S_init @ M + N,
            # then the state after fixup for the first chunk is N automatically.

            # skip the first recurrence
            start = cutlass.Int32(1)
            # init tSMrState from N
            n_pipeline.consumer_wait(n_consumer_state)
            cute.arch.fence_view_async_shared()
            cute.autovec_copy(
                tSMsN[None, None, None, n_consumer_state.index], tSMrState_cv
            )
            n_pipeline.consumer_release(n_consumer_state)
            n_consumer_state.advance()
            # and

            self.store_fixed_state(
                tiled_store_C, tSMrState_store, tSMgFixedState, chunk_start
            )
        else:
            # do normal recurrence for the first chunk
            start = cutlass.Int32(0)

            # init tSMrState from initial_state
            tSMrInitialState = cute.make_rmem_tensor_like(
                tSMrState_cv, self.initial_state_dtype
            )
            cute.autovec_copy(tSMgInitialState, tSMrInitialState)
            tSMrState_cv.store(tSMrInitialState.load().to(cutlass.Float32))

        for chunk_idx in cutlass.range(start, num_chunks, unroll=1):
            TF32.convert_tf32_c_to_kpermuted_a(tSMrState, tSMrS)
            n_pipeline.consumer_wait(n_consumer_state)
            m_pipeline.consumer_wait(m_consumer_state)
            cute.arch.fence_view_async_shared()
            cute.autovec_copy(
                tSMsN[None, None, None, n_consumer_state.index], tSMrState_cv
            )

            TF32.load_tf32_kpermuted_b(
                tSMrM, sM_NK[None, None, m_consumer_state.index], lane_idx
            )
            for iter_k in cutlass.range_constexpr(self.k_tiles):
                tSMrS_h = cute.recast_tensor(
                    tSMrS[None, None, iter_k], cutlass.TFloat32
                )
                tSMrM_h = cute.recast_tensor(
                    tSMrM[None, None, iter_k], cutlass.TFloat32
                )
                cute.gemm(tiled_mma, tSMrState, tSMrS_h, tSMrM_h, tSMrState)
                if cutlass.const_expr(self.use_3xtf32):
                    tSMrM_l = TF32.convert_fp32_to_tf32_residual(
                        tSMrM[None, None, iter_k]
                    )
                    cute.gemm(tiled_mma, tSMrState, tSMrS_h, tSMrM_l, tSMrState)
                    tSMrS_l = TF32.convert_fp32_to_tf32_residual(
                        tSMrS[None, None, iter_k]
                    )
                    tSMrM_h = cute.recast_tensor(
                        tSMrM[None, None, iter_k], cutlass.TFloat32
                    )
                    cute.gemm(tiled_mma, tSMrState, tSMrS_l, tSMrM_h, tSMrState)

            n_pipeline.consumer_release(n_consumer_state)
            n_consumer_state.advance()
            m_pipeline.consumer_release(m_consumer_state)
            m_consumer_state.advance()

            self.store_fixed_state(
                tiled_store_C, tSMrState_store, tSMgFixedState, chunk_start + chunk_idx
            )

        return m_consumer_state, n_consumer_state

    @cute.jit
    def __call__(
        self,
        g_transfer_t: cute.Tensor,
        g_local_state_t: cute.Tensor,
        g_initial_state_t: cute.Tensor,
        g_state_indices_t: cute.Tensor,
        g_fixed_state_t: cute.Tensor,
        g_cu_seqlens: cute.Tensor,
        chunk_len: cutlass.Int32,
        total_cp_chunks: cutlass.Int32,
        num_seqs: cutlass.Int32,
        num_heads: cutlass.Int32,
        stream,
    ):
        smem_layout_atom = warpgroup.make_smem_layout_atom(
            warpgroup.SmemLayoutAtomKind.K_INTER,
            cutlass.Float32,
        )
        transfer_layout = cute.tile_to_shape(
            smem_layout_atom, (self.D, self.D, self.m_stage), order=(0, 1, 2)
        )
        state_layout = cute.tile_to_shape(
            smem_layout_atom, (self.rows_per_cta, self.D, self.n_stage), order=(0, 1, 2)
        )
        transfer_tma_layout = cute.slice_(transfer_layout, (None, None, 0))
        state_tma_layout = cute.slice_(state_layout, (None, None, 0))
        tma_load_op = cpasync.CopyBulkTensorTileG2SOp()
        tma_atom_m, tma_tensor_m = cpasync.make_tiled_tma_atom(
            tma_load_op,
            g_transfer_t,
            transfer_tma_layout,
            (self.D, self.D),
        )
        tma_atom_n, tma_tensor_n = cpasync.make_tiled_tma_atom(
            tma_load_op,
            g_local_state_t,
            state_tma_layout,
            (self.rows_per_cta, self.D),
        )
        self.tma_load_m_bytes = cute.size(transfer_tma_layout) * 4
        self.tma_load_n_bytes = cute.size(state_tma_layout) * 4

        @cute.struct
        class SharedStorage:
            m_mbar_ptr: cute.struct.MemRange[cutlass.Int64, self.m_stage * 2]
            n_mbar_ptr: cute.struct.MemRange[cutlass.Int64, self.n_stage * 2]
            smem_m: cute.struct.Align[
                cute.struct.MemRange[cutlass.Float32, cute.cosize(transfer_layout)], 128
            ]
            smem_n: cute.struct.Align[
                cute.struct.MemRange[cutlass.Float32, cute.cosize(state_layout)], 128
            ]

        self.shared_storage = SharedStorage
        self.kernel(
            tma_atom_m,
            tma_tensor_m,
            tma_atom_n,
            tma_tensor_n,
            g_initial_state_t,
            g_state_indices_t,
            g_fixed_state_t,
            g_cu_seqlens,
            chunk_len,
            total_cp_chunks,
            num_seqs,
            num_heads,
        ).launch(
            grid=(num_seqs * num_heads * self.row_ctas, 1, 1),
            block=(self.threads_per_cta, 1, 1),
            max_number_threads=(self.threads_per_cta, 1, 1),
            stream=stream,
            min_blocks_per_mp=self.min_blocks_per_mp,
        )

    @cute.kernel
    def kernel(
        self,
        tma_atom_m: cute.CopyAtom,
        tma_tensor_m: cute.Tensor,
        tma_atom_n: cute.CopyAtom,
        tma_tensor_n: cute.Tensor,
        g_initial_state_t: cute.Tensor,
        g_state_indices_t: cute.Tensor,
        g_fixed_state_t: cute.Tensor,
        g_cu_seqlens: cute.Tensor,
        chunk_len: cutlass.Int32,
        total_cp_chunks: cutlass.Int32,
        num_seqs: cutlass.Int32,
        num_heads: cutlass.Int32,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        warp_group_idx = cute.arch.make_warp_uniform(tidx // 128)
        local_tidx = tidx % 128
        bx, _, _ = cute.arch.block_idx()
        row_cta_idx = bx % self.row_ctas
        head_seq_idx = bx // self.row_ctas
        head_idx = head_seq_idx % num_heads
        seq_idx = head_seq_idx // num_heads
        seq_start = g_cu_seqlens[seq_idx]
        seq_len = cutlass.Int32(g_cu_seqlens[seq_idx + 1] - seq_start)
        num_chunks = chunks_for_len(seq_len, chunk_len)
        chunk_start = varlen_chunk_idx(seq_idx, seq_start, 0, chunk_len)

        smem_layout_atom = warpgroup.make_smem_layout_atom(
            warpgroup.SmemLayoutAtomKind.K_INTER,
            cutlass.Float32,
        )
        transfer_layout = cute.tile_to_shape(
            smem_layout_atom, (self.D, self.D, self.m_stage), order=(0, 1, 2)
        )
        state_layout = cute.tile_to_shape(
            smem_layout_atom, (self.rows_per_cta, self.D, self.n_stage), order=(0, 1, 2)
        )
        out_layout = cute.make_layout(
            (self.D, self.D, num_heads, total_cp_chunks),
            stride=(self.D, 1, self.D * self.D, self.D * self.D * num_heads),
        )
        allocator = cutlass.utils.SmemAllocator()
        storage = allocator.allocate(self.shared_storage)
        sM = storage.smem_m.get_tensor(
            transfer_layout.outer, swizzle=transfer_layout.inner
        )
        sN = storage.smem_n.get_tensor(state_layout.outer, swizzle=state_layout.inner)
        gFixedState = cute.make_tensor(g_fixed_state_t.iterator.align(128), out_layout)
        fixed_state_layout = cute.make_layout(
            (self.D, self.D, num_heads, num_seqs),
            stride=(self.D, 1, self.D * self.D, self.D * self.D * num_heads),
        )
        state_idx = seq_idx
        if cutlass.const_expr(self.use_state_indices):
            state_idx = cutlass.Int32(g_state_indices_t[seq_idx])
        if cutlass.const_expr(self.needs_initial_state):
            initial_state_ref_layout = cute.make_layout(
                (
                    g_initial_state_t.shape[0],
                    g_initial_state_t.shape[1],
                    self.D,
                    self.D,
                ),
                stride=g_initial_state_t.stride,
            )
            indexed_initial_state_layout = cute.select(
                initial_state_ref_layout, mode=[2, 3, 1, 0]
            )
            if cutlass.const_expr(self.use_state_indices):
                initial_state_layout = indexed_initial_state_layout
            else:
                initial_state_layout = fixed_state_layout
            gInitialState = cute.make_tensor(
                g_initial_state_t.iterator, initial_state_layout
            )
        else:
            gInitialState = gFixedState

        ldst_warp_role = cute.arch.make_warp_uniform(warp_idx % 4)
        if warp_group_idx == self.WarpGroupRole.LOAD:
            if ldst_warp_role == self.LoadWarpRole.LOAD_M:
                cpasync.prefetch_descriptor(tma_atom_m)
            elif ldst_warp_role == self.LoadWarpRole.LOAD_N:
                cpasync.prefetch_descriptor(tma_atom_n)

        producer_group = pipeline.CooperativeGroup(pipeline.Agent.Thread, 1)
        consumer_group = pipeline.CooperativeGroup(pipeline.Agent.Thread, 4)
        m_pipeline = pipeline.PipelineTmaAsync.create(
            barrier_storage=storage.m_mbar_ptr.data_ptr(),
            num_stages=self.m_stage,
            producer_group=producer_group,
            consumer_group=consumer_group,
            tx_count=self.tma_load_m_bytes,
            cta_layout_vmnk=cute.make_layout((1, 1, 1, 1)),
        )
        n_pipeline = pipeline.PipelineTmaAsync.create(
            barrier_storage=storage.n_mbar_ptr.data_ptr(),
            num_stages=self.n_stage,
            producer_group=producer_group,
            consumer_group=consumer_group,
            tx_count=self.tma_load_n_bytes,
            cta_layout_vmnk=cute.make_layout((1, 1, 1, 1)),
        )
        m_producer_state = pipeline.make_pipeline_state(
            pipeline.PipelineUserType.Producer, self.m_stage
        )
        n_producer_state = pipeline.make_pipeline_state(
            pipeline.PipelineUserType.Producer, self.n_stage
        )
        m_consumer_state = pipeline.make_pipeline_state(
            pipeline.PipelineUserType.Consumer, self.m_stage
        )
        n_consumer_state = pipeline.make_pipeline_state(
            pipeline.PipelineUserType.Consumer, self.n_stage
        )
        cute.arch.mbarrier_init_fence()
        cute.arch.sync_threads()

        if warp_group_idx == self.WarpGroupRole.LOAD:
            cute.arch.setmaxregister_decrease(40)
            if ldst_warp_role == self.LoadWarpRole.LOAD_M and num_chunks > 0:
                if cutlass.const_expr(self.needs_initial_state):
                    for chunk_idx in cutlass.range(0, num_chunks, 1, unroll=1):
                        m_producer_state = self.load_fixup_tma(
                            tma_atom_m,
                            tma_tensor_m,
                            sM,
                            m_pipeline,
                            m_producer_state,
                            chunk_start,
                            chunk_idx,
                            head_idx,
                            row_cta_idx,
                            False,
                        )
                else:
                    for chunk_idx in cutlass.range(1, num_chunks, 1, unroll=1):
                        m_producer_state = self.load_fixup_tma(
                            tma_atom_m,
                            tma_tensor_m,
                            sM,
                            m_pipeline,
                            m_producer_state,
                            chunk_start,
                            chunk_idx,
                            head_idx,
                            row_cta_idx,
                            False,
                        )
            elif ldst_warp_role == self.LoadWarpRole.LOAD_N and num_chunks > 0:
                for chunk_idx in cutlass.range(0, num_chunks, 1, unroll=1):
                    n_producer_state = self.load_fixup_tma(
                        tma_atom_n,
                        tma_tensor_n,
                        sN,
                        n_pipeline,
                        n_producer_state,
                        chunk_start,
                        chunk_idx,
                        head_idx,
                        row_cta_idx,
                        True,
                    )
        else:
            cute.arch.setmaxregister_increase(self.registers_per_thread)
            if num_chunks > 0:
                math_tidx = local_tidx
                self.run_fixup_loop(
                    sM,
                    sN,
                    m_pipeline,
                    m_consumer_state,
                    n_pipeline,
                    n_consumer_state,
                    gFixedState,
                    gInitialState,
                    num_chunks,
                    total_cp_chunks,
                    chunk_start,
                    state_idx,
                    head_idx,
                    row_cta_idx,
                    math_tidx,
                )


class CPDeltaRuleFixupSimtSm90(KeyedCompileMixin):
    def __init__(
        self,
        needs_initial_state: bool = False,
        initial_state_dtype: type[cutlass.Numeric] = cutlass.Float32,
        rows_per_cta: int = 4,
        use_state_indices: bool = False,
        cu_seqlens_dtype: torch.dtype = torch.int64,
        state_indices_dtype: torch.dtype | None = None,
        initial_state_inner_strides: tuple[int, ...] | None = None,
    ):
        self.needs_initial_state = needs_initial_state
        self.initial_state_dtype = initial_state_dtype
        self.use_state_indices = use_state_indices
        self.cu_seqlens_dtype = cu_seqlens_dtype
        self.state_indices_dtype = state_indices_dtype
        self.initial_state_inner_strides = initial_state_inner_strides
        self.D = 128
        self.rows_per_cta = rows_per_cta
        self.row_ctas = self.D // self.rows_per_cta
        self.threads_per_cta = 128
        self.num_warps = 4
        self.min_blocks_per_mp = 2
        self.registers_per_thread = 256
        self.manual_cache_key(
            "needs_initial_state",
            "initial_state_dtype",
            "use_state_indices",
            "cu_seqlens_dtype",
            "state_indices_dtype",
            "initial_state_inner_strides",
            "D",
            "rows_per_cta",
            "row_ctas",
            "threads_per_cta",
            "num_warps",
            "min_blocks_per_mp",
            "registers_per_thread",
        )

    @cute.jit
    def init_state_tile(
        self,
        sState: cute.Tensor,
        gFixedState: cute.Tensor,
        gLocalState: cute.Tensor,
        gInitialState: cute.Tensor,
        col: cutlass.Int32,
    ) -> cutlass.Int32:
        start = cutlass.Int32(0)
        if cutlass.const_expr(self.needs_initial_state):
            for i in cutlass.range_constexpr(self.rows_per_cta):
                sState[i, col] = gInitialState[i, col].to(cutlass.Float32)
        else:
            start = cutlass.Int32(1)
            for i in cutlass.range_constexpr(self.rows_per_cta):
                value = gLocalState[i, col, 0]
                sState[i, col] = value
                gFixedState[i, col, 0] = value
        return start

    @cute.jit
    def load_transfer_fragment(
        self,
        rM: cute.Tensor,
        gTransferTile: cute.Tensor,
        chunk_idx: cutlass.Int32,
        k_tile: cutlass.Int32,
    ):
        for j in cutlass.range_constexpr(16):
            rM[j] = gTransferTile[(j, chunk_idx), (k_tile, 0)]

    @cute.jit
    def load_local_state_fragment(
        self,
        rAcc: cute.Tensor,
        gLocalState: cute.Tensor,
        chunk_idx: cutlass.Int32,
        col: cutlass.Int32,
    ):
        for i in cutlass.range_constexpr(self.rows_per_cta):
            rAcc[i] = gLocalState[i, col, chunk_idx]

    @cute.jit
    def accumulate_state_fragment(
        self,
        rAcc: cute.Tensor,
        sState: cute.Tensor,
        rM: cute.Tensor,
        k: cutlass.Int32,
    ):
        for i in cutlass.range_constexpr(self.rows_per_cta):
            for j in cutlass.range_constexpr(16):
                rAcc[i] = rAcc[i] + sState[i, k + cutlass.Int32(j)] * rM[j]

    @cute.jit
    def run_simt_fixup_loop(
        self,
        sState: cute.Tensor,
        gTransfer: cute.Tensor,
        gLocalState: cute.Tensor,
        gFixedState: cute.Tensor,
        num_chunks: cutlass.Int32,
        col: cutlass.Int32,
        start: cutlass.Int32,
    ):
        rAcc = cute.make_rmem_tensor(self.rows_per_cta, cutlass.Float32)
        rM = cute.make_rmem_tensor(16, cutlass.Float32)
        rM_next = cute.make_rmem_tensor(16, cutlass.Float32)
        # ((k_in_tile, chunk_idx), (k_tile, _)); column is fixed by this thread.
        gTransferTile = cute.zipped_divide(gTransfer[None, col, None], (16, num_chunks))
        k_tiles = cute.size(gTransferTile, mode=[1, 0])
        last_k_tile = k_tiles - 1
        rAccNext = cute.make_rmem_tensor(self.rows_per_cta, cutlass.Float32)
        if start < num_chunks:
            self.load_local_state_fragment(rAcc, gLocalState, start, col)
            self.load_transfer_fragment(rM, gTransferTile, start, cutlass.Int32(0))

        for chunk_idx in cutlass.range(start, num_chunks, unroll=1):
            next_chunk_idx = chunk_idx + cutlass.Int32(1)
            for iter_k in cutlass.range_constexpr(last_k_tile):
                self.load_transfer_fragment(
                    rM_next,
                    gTransferTile,
                    chunk_idx,
                    cutlass.Int32(iter_k + 1),
                )
                self.accumulate_state_fragment(
                    rAcc, sState, rM, cutlass.Int32(iter_k * 16)
                )
                for j in cutlass.range_constexpr(16):
                    rM[j] = rM_next[j]

            # Last K tile owns the inter-chunk handoff: preload next chunk
            # before the final accumulation, then publish the new state.
            if next_chunk_idx < num_chunks:
                self.load_local_state_fragment(
                    rAccNext,
                    gLocalState,
                    next_chunk_idx,
                    col,
                )
                self.load_transfer_fragment(
                    rM_next,
                    gTransferTile,
                    next_chunk_idx,
                    cutlass.Int32(0),
                )
            self.accumulate_state_fragment(
                rAcc, sState, rM, cutlass.Int32(last_k_tile * 16)
            )
            cute.arch.sync_threads()
            for i in cutlass.range_constexpr(self.rows_per_cta):
                value = rAcc[i]
                sState[i, col] = value
                gFixedState[i, col, chunk_idx] = value
            cute.arch.sync_threads()
            if next_chunk_idx < num_chunks:
                for i in cutlass.range_constexpr(self.rows_per_cta):
                    rAcc[i] = rAccNext[i]
                for j in cutlass.range_constexpr(16):
                    rM[j] = rM_next[j]

    @cute.jit
    def zero_invalid_slots(
        self,
        gFixedState: cute.Tensor,
        gap_len: cutlass.Int32,
        col: cutlass.Int32,
    ):
        for slot in cutlass.range(0, gap_len, unroll=1):
            for i in cutlass.range_constexpr(self.rows_per_cta):
                gFixedState[i, col, slot] = cutlass.Float32(0.0)

    @cute.jit
    def __call__(
        self,
        g_transfer_t: cute.Tensor,
        g_local_state_t: cute.Tensor,
        g_initial_state_t: cute.Tensor,
        g_state_indices_t: cute.Tensor,
        g_fixed_state_t: cute.Tensor,
        g_cu_seqlens: cute.Tensor,
        chunk_len: cutlass.Int32,
        total_cp_chunks: cutlass.Int32,
        num_seqs: cutlass.Int32,
        num_heads: cutlass.Int32,
        stream,
    ):
        state_layout = cute.make_layout((self.rows_per_cta, self.D), stride=(self.D, 1))

        @cute.struct
        class SharedStorage:
            smem_state: cute.struct.Align[
                cute.struct.MemRange[cutlass.Float32, cute.cosize(state_layout)], 128
            ]

        self.shared_storage = SharedStorage
        self.kernel(
            g_transfer_t,
            g_local_state_t,
            g_initial_state_t,
            g_state_indices_t,
            g_fixed_state_t,
            g_cu_seqlens,
            chunk_len,
            total_cp_chunks,
            num_seqs,
            num_heads,
        ).launch(
            grid=(num_seqs * num_heads * self.row_ctas, 1, 1),
            block=(self.threads_per_cta, 1, 1),
            max_number_threads=(self.threads_per_cta, 1, 1),
            stream=stream,
            min_blocks_per_mp=self.min_blocks_per_mp,
        )

    @cute.kernel
    def kernel(
        self,
        g_transfer_t: cute.Tensor,
        g_local_state_t: cute.Tensor,
        g_initial_state_t: cute.Tensor,
        g_state_indices_t: cute.Tensor,
        g_fixed_state_t: cute.Tensor,
        g_cu_seqlens: cute.Tensor,
        chunk_len: cutlass.Int32,
        total_cp_chunks: cutlass.Int32,
        num_seqs: cutlass.Int32,
        num_heads: cutlass.Int32,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        bx, _, _ = cute.arch.block_idx()
        row_cta_idx = bx % self.row_ctas
        head_seq_idx = bx // self.row_ctas
        head_idx = head_seq_idx % num_heads
        seq_idx = head_seq_idx // num_heads
        seq_start = g_cu_seqlens[seq_idx]
        seq_end = g_cu_seqlens[seq_idx + 1]
        seq_len = cutlass.Int32(seq_end - seq_start)
        num_chunks = chunks_for_len(seq_len, chunk_len)
        chunk_start = varlen_chunk_idx(seq_idx, seq_start, 0, chunk_len)
        gap_start = chunk_start + num_chunks
        gap_end = total_cp_chunks
        if seq_idx + cutlass.Int32(1) < num_seqs:
            gap_end = varlen_chunk_idx(
                seq_idx + cutlass.Int32(1), seq_end, 0, chunk_len
            )

        cute.arch.setmaxregister_increase(self.registers_per_thread)
        state_layout = cute.make_layout((self.rows_per_cta, self.D), stride=(self.D, 1))
        out_layout = cute.make_layout(
            (self.D, self.D, num_heads, total_cp_chunks),
            stride=(self.D, 1, self.D * self.D, self.D * self.D * num_heads),
        )
        workspace_layout = out_layout
        allocator = cutlass.utils.SmemAllocator()
        storage = allocator.allocate(self.shared_storage)
        gTransfer = cute.make_tensor(g_transfer_t.iterator.align(128), workspace_layout)
        gLocalState = cute.make_tensor(
            g_local_state_t.iterator.align(128), workspace_layout
        )
        gFixedState = cute.make_tensor(g_fixed_state_t.iterator.align(128), out_layout)
        fixed_state_layout = cute.make_layout(
            (self.D, self.D, num_heads, num_seqs),
            stride=(self.D, 1, self.D * self.D, self.D * self.D * num_heads),
        )
        state_idx = seq_idx
        if cutlass.const_expr(self.use_state_indices):
            state_idx = cutlass.Int32(g_state_indices_t[seq_idx])
        if cutlass.const_expr(self.needs_initial_state):
            initial_state_ref_layout = cute.make_layout(
                (
                    g_initial_state_t.shape[0],
                    g_initial_state_t.shape[1],
                    self.D,
                    self.D,
                ),
                stride=g_initial_state_t.stride,
            )
            indexed_initial_state_layout = cute.select(
                initial_state_ref_layout, mode=[2, 3, 1, 0]
            )
            if cutlass.const_expr(self.use_state_indices):
                initial_state_layout = indexed_initial_state_layout
            else:
                initial_state_layout = fixed_state_layout
            gInitialState = cute.make_tensor(
                g_initial_state_t.iterator, initial_state_layout
            )
        else:
            gInitialState = gFixedState

        sState = storage.smem_state.get_tensor(state_layout)
        gTransfer_head = gTransfer[None, None, head_idx, None]
        gLocalState_cta = cute.local_tile(
            gLocalState[None, None, head_idx, None],
            (self.rows_per_cta, self.D, total_cp_chunks),
            (row_cta_idx, 0, 0),
        )
        gFixedState_cta = cute.local_tile(
            gFixedState[None, None, head_idx, None],
            (self.rows_per_cta, self.D, total_cp_chunks),
            (row_cta_idx, 0, 0),
        )
        gTransfer_seq = cute.domain_offset((0, 0, chunk_start), gTransfer_head)
        gLocalState_seq = cute.domain_offset((0, 0, chunk_start), gLocalState_cta)
        gFixedState_seq = cute.domain_offset((0, 0, chunk_start), gFixedState_cta)
        if cutlass.const_expr(self.needs_initial_state):
            gInitialState_cta = cute.local_tile(
                gInitialState[None, None, head_idx, state_idx],
                (self.rows_per_cta, self.D),
                (row_cta_idx, 0),
            )
        else:
            gInitialState_cta = gFixedState_seq
        col = tidx

        cute.arch.sync_threads()
        if num_chunks > 0:
            start = self.init_state_tile(
                sState,
                gFixedState_seq,
                gLocalState_seq,
                gInitialState_cta,
                col,
            )
            cute.arch.sync_threads()
            self.run_simt_fixup_loop(
                sState,
                gTransfer_seq,
                gLocalState_seq,
                gFixedState_seq,
                num_chunks,
                col,
                start,
            )
        gFixedState_gap = cute.domain_offset((0, 0, gap_start), gFixedState_cta)
        self.zero_invalid_slots(gFixedState_gap, gap_end - gap_start, col)


@functools.cache
def _get_fixup_kernel(
    needs_initial_state,
    initial_state_dtype,
    kernel_kind,
    use_state_indices,
    cu_seqlens_dtype,
    state_indices_dtype,
    initial_state_inner_strides,
):
    if kernel_kind == "simt_row4":
        return CPDeltaRuleFixupSimtSm90(
            needs_initial_state=needs_initial_state,
            initial_state_dtype=state_dtype_to_cutlass(initial_state_dtype),
            rows_per_cta=4,
            use_state_indices=use_state_indices,
            cu_seqlens_dtype=cu_seqlens_dtype,
            state_indices_dtype=state_indices_dtype,
            initial_state_inner_strides=initial_state_inner_strides,
        )
    if kernel_kind == "simt_row8":
        return CPDeltaRuleFixupSimtSm90(
            needs_initial_state=needs_initial_state,
            initial_state_dtype=state_dtype_to_cutlass(initial_state_dtype),
            rows_per_cta=8,
            use_state_indices=use_state_indices,
            cu_seqlens_dtype=cu_seqlens_dtype,
            state_indices_dtype=state_indices_dtype,
            initial_state_inner_strides=initial_state_inner_strides,
        )
    if kernel_kind == "hmma":
        return CPDeltaRuleFixupHmmaSm90(
            needs_initial_state=needs_initial_state,
            initial_state_dtype=state_dtype_to_cutlass(initial_state_dtype),
            use_state_indices=use_state_indices,
            cu_seqlens_dtype=cu_seqlens_dtype,
            state_indices_dtype=state_indices_dtype,
            initial_state_inner_strides=initial_state_inner_strides,
        )
    raise ValueError(f"Unsupported fixup kernel kind: {kernel_kind}")


def cp_delta_rule_fixup_dsl_sm90(
    local_transfer: torch.Tensor,
    local_state: torch.Tensor,
    cu_seqlens: torch.Tensor,
    total_seqlen: int,
    cp_chunk_len: int = 4096,
    initial_state: torch.Tensor | None = None,
    state_indices: torch.Tensor | None = None,
    *,
    _skip_check: bool = False,
    _kernel_kind: str | None = None,
    _device=None,
    _stream=None,
):
    """Fix CP precompute chunk artifacts into global chunk-boundary states.

    Flat varlen workspaces use the native
    `(total_cp_chunks, num_heads, DimV, DimK)` layout produced by
    `cp_delta_rule_mn_precompute_dsl_sm90`.
    """
    import cuda.bindings.driver as cuda_driver

    device = local_transfer.device if _device is None else _device
    if not _skip_check:
        if local_transfer.ndim != 4:
            raise RuntimeError(
                "local_transfer must have shape (num_chunks, num_heads, DimV, DimK), "
                f"got {tuple(local_transfer.shape)}"
            )
        if local_state.shape != local_transfer.shape:
            raise RuntimeError(
                "local_state shape must match local_transfer shape, "
                f"got {tuple(local_state.shape)} and {tuple(local_transfer.shape)}"
            )
        if local_transfer.shape[-2:] != (128, 128):
            raise RuntimeError(
                f"CPDeltaRuleFixupSm90 only supports D=128, got {tuple(local_transfer.shape[-2:])}"
            )
        if local_transfer.dtype != torch.float32 or local_state.dtype != torch.float32:
            raise RuntimeError(
                "CPDeltaRuleFixupSm90 only supports float32 inputs, "
                f"got {local_transfer.dtype} and {local_state.dtype}"
            )
        use_state_indices = state_indices is not None
        if initial_state is not None:
            expected_tail = (local_transfer.shape[1], 128, 128)
            if (
                not use_state_indices
                and initial_state.shape != (cu_seqlens.shape[0] - 1, *expected_tail)
            ) or (
                use_state_indices and tuple(initial_state.shape[1:]) != expected_tail
            ):
                raise RuntimeError(
                    "initial_state must have shape "
                    f"{('[N_pool]' if use_state_indices else f'[{cu_seqlens.shape[0] - 1}]')} "
                    f"+ {expected_tail}, got {tuple(initial_state.shape)}"
                )
            state_dtype_to_cutlass(initial_state.dtype)
        if use_state_indices and (
            not is_integer_dtype(state_indices.dtype)
            or state_indices.shape != (cu_seqlens.shape[0] - 1,)
        ):
            raise RuntimeError(
                f"state_indices must have shape {(cu_seqlens.shape[0] - 1,)} and an integer dtype"
            )
        for name, tensor in (
            ("local_transfer", local_transfer),
            ("local_state", local_state),
            ("state_indices", state_indices),
        ):
            if tensor is None:
                continue
            if not tensor.is_contiguous():
                raise RuntimeError(f"{name} must be contiguous")
        if initial_state is not None:
            if not use_state_indices and not initial_state.is_contiguous():
                raise RuntimeError("initial_state must be contiguous")
    total_cp_chunks, num_heads, _, _ = local_transfer.shape
    if not _skip_check:
        if cp_chunk_len <= 0:
            raise RuntimeError(f"cp_chunk_len must be positive, got {cp_chunk_len}")
        if not is_integer_dtype(cu_seqlens.dtype):
            raise RuntimeError(
                f"cu_seqlens must have an integer dtype, got {cu_seqlens.dtype}"
            )
        expected_chunks = workspace_num_chunks_host(
            cu_seqlens, cp_chunk_len, total_seqlen
        )
        if expected_chunks != total_cp_chunks:
            raise RuntimeError(
                "local_transfer/local_state first dim must equal "
                f"chunk_bound(num_seqs, total_seqlen, cp_chunk_len)={expected_chunks}, got {total_cp_chunks}"
            )
        if not cu_seqlens.is_contiguous():
            raise RuntimeError("cu_seqlens must be contiguous")
    num_seqs = cu_seqlens.shape[0] - 1

    fixed_state = _get_cp_workspace(
        "gdn_cp_sm90_fixed_state", local_state.shape, local_state.dtype, device
    )
    if total_cp_chunks == 0:
        return fixed_state

    stream = (
        _stream
        if _stream is not None
        else cuda_driver.CUstream(torch.cuda.current_stream(device).cuda_stream)
    )
    d = local_transfer.shape[-1]
    local_transfer_tma = local_transfer.as_strided(
        (d, d, num_heads, total_cp_chunks),
        (d, 1, d * d, num_heads * d * d),
    )
    local_state_tma = local_state.as_strided(
        (d, d, num_heads, total_cp_chunks),
        (d, 1, d * d, num_heads * d * d),
    )

    needs_initial_state = initial_state is not None
    use_state_indices = state_indices is not None
    if _kernel_kind is None:
        if num_heads <= 8:
            _kernel_kind = "simt_row4"
        elif num_heads <= 16:
            _kernel_kind = "simt_row8"
        else:
            _kernel_kind = "hmma"
    kernel = _get_fixup_kernel(
        needs_initial_state,
        initial_state.dtype if needs_initial_state else torch.float32,
        _kernel_kind,
        use_state_indices,
        cu_seqlens.dtype,
        state_indices.dtype if use_state_indices else None,
        (
            tuple(initial_state.stride()[1:])
            if use_state_indices and needs_initial_state
            else None
        ),
    )
    compiled = get_cached_compile(kernel, _SM90_COMPILE_OPTIONS)
    if compiled is None:
        from_dlpack = lambda *args, **kwargs: cute.runtime.from_dlpack(
            *args, **{**kwargs, "enable_tvm_ffi": True}
        )
        initial_state_cute = (
            from_dlpack(initial_state, assumed_align=16).mark_layout_dynamic()
            if needs_initial_state
            else None
        )
        state_indices_cute = (
            from_dlpack(state_indices, assumed_align=4).mark_layout_dynamic()
            if use_state_indices
            else None
        )
        kernel_args = (
            from_dlpack(local_transfer_tma, assumed_align=128).mark_layout_dynamic(
                leading_dim=1
            ),
            from_dlpack(local_state_tma, assumed_align=128).mark_layout_dynamic(
                leading_dim=1
            ),
            initial_state_cute,
            state_indices_cute,
            from_dlpack(
                fixed_state.reshape(-1), assumed_align=128
            ).mark_layout_dynamic(),
            from_dlpack(cu_seqlens, assumed_align=8).mark_layout_dynamic(),
            cutlass.Int32(cp_chunk_len),
            cutlass.Int32(total_cp_chunks),
            cutlass.Int32(num_seqs),
            cutlass.Int32(num_heads),
            stream,
        )
        compiled = cached_compile(
            kernel, *kernel_args, compile_options=_SM90_COMPILE_OPTIONS
        )
    compiled(
        local_transfer_tma,
        local_state_tma,
        initial_state if needs_initial_state else None,
        state_indices if use_state_indices else None,
        fixed_state.reshape(-1),
        cu_seqlens,
        cp_chunk_len,
        total_cp_chunks,
        num_seqs,
        num_heads,
        stream,
    )
    return fixed_state


class CPDeltaRulePrefillSm90(_FullyFusedDeltaRuleSm90):
    def __init__(
        self,
        dtype: type[cutlass.Numeric] = cutlass.Float16,
        acc_dtype: type[cutlass.Numeric] = cutlass.Float32,
        needs_initial_state: bool = False,
        store_final_state: bool = True,
        initial_state_dtype: type[cutlass.Numeric] = cutlass.Float32,
        state_dtype: type[cutlass.Numeric] = cutlass.Float32,
        checkpoint_state_dtype: type[cutlass.Numeric] = cutlass.Float32,
        use_state_indices: bool = False,
        needs_checkpointing: bool = False,
        cu_seqlens_dtype: torch.dtype = torch.int64,
        state_indices_dtype: torch.dtype | None = None,
        checkpoint_cu_starts_dtype: torch.dtype | None = None,
        state_inner_strides: tuple[int, ...] | None = None,
        initial_state_inner_strides: tuple[int, ...] | None = None,
    ):
        super().__init__(
            True,
            False,
            True,
            needs_checkpointing,
            dtype,
            acc_dtype,
            use_state_indices=use_state_indices,
            cu_seqlens_dtype=cu_seqlens_dtype,
            state_indices_dtype=state_indices_dtype,
            checkpoint_cu_starts_dtype=checkpoint_cu_starts_dtype,
            state_inner_strides=state_inner_strides,
            init_state_inner_strides=initial_state_inner_strides,
        )
        self.needs_initial_state = needs_initial_state
        self.store_final_state = store_final_state
        self.initial_state_dtype = initial_state_dtype
        self.state_dtype = state_dtype
        self.checkpoint_state_dtype = checkpoint_state_dtype
        self.t_stage = 2
        self.manual_cache_key(
            "needs_alpha",
            "needs_beta",
            "needs_init_state",
            "needs_checkpointing",
            "needs_initial_state",
            "store_final_state",
            "initial_state_dtype",
            "state_dtype",
            "checkpoint_state_dtype",
            "use_state_indices",
            "cu_seqlens_dtype",
            "state_indices_dtype",
            "checkpoint_cu_starts_dtype",
            "state_inner_strides",
            "init_state_inner_strides",
            "dtype",
            "acc_dtype",
            "inverse_dtype",
            "BLK_Q",
            "BLK_KV",
            "D",
            "q_stage",
            "k_stage",
            "v_stage",
            "o_stage",
            "qk_stage",
            "kk_stage",
            "alpha_beta_stage",
            "t_stage",
        )

    @cute.jit
    def load_t_tma(
        self,
        sT: cute.Tensor,
        tma_atom_t: cute.CopyAtom,
        tma_tensor_t: cute.Tensor,
        t_pipeline,
        t_producer_state,
        blk: cutlass.Int32,
        t_block_start: cutlass.Int32,
        head_idx: cutlass.Int32,
    ):
        sT_stage = sT[None, None, t_producer_state.index]
        mT = tma_tensor_t[None, None, head_idx, t_block_start + blk]
        gT = cute.zipped_divide(mT, (self.BLK_KV, self.BLK_KV))[((None, None), (0, 0))]
        tTsT, tTgT = cpasync.tma_partition(
            tma_atom_t,
            0,
            cute.make_layout(1),
            cute.group_modes(sT_stage, 0, 2),
            cute.group_modes(gT, 0, 2),
        )
        t_pipeline.producer_acquire(t_producer_state)
        cute.copy(
            tma_atom_t,
            tTgT,
            tTsT,
            tma_bar_ptr=t_pipeline.producer_get_barrier(t_producer_state),
        )
        t_pipeline.producer_commit(t_producer_state)
        t_producer_state.advance()
        return t_producer_state

    @cute.jit
    def run_load_t_role(
        self,
        sT: cute.Tensor,
        tma_atom_t: cute.CopyAtom,
        tma_tensor_t: cute.Tensor,
        t_pipeline,
        num_blocks: cutlass.Int32,
        t_block_start: cutlass.Int32,
        head_idx: cutlass.Int32,
    ):
        t_producer_state = pipeline.make_pipeline_state(
            pipeline.PipelineUserType.Producer, self.t_stage
        )
        for blk in cutlass.range(num_blocks, unroll=1):
            t_producer_state = self.load_t_tma(
                sT,
                tma_atom_t,
                tma_tensor_t,
                t_pipeline,
                t_producer_state,
                blk,
                t_block_start,
                head_idx,
            )

    @cute.jit
    def cp_qk_and_t_epi(
        self,
        tQKrQK: cute.Tensor,
        tQKcMqk: cute.Tensor,
        sT: cute.Tensor,
        sQK: cute.Tensor,
        sKK_opd: cute.Tensor,
        sAlpha: cute.Tensor,
        alpha_stage: cutlass.Int32,
        is_final_block: bool,
        B: cutlass.Int32,
        scale: cutlass.Float32,
        qk_tiled_mma,
        kk_tiled_mma,
        aux_tidx: cutlass.Int32,
    ):
        alpha_log = sAlpha[None, AlphaProcessor.CUMSUM_LOG, alpha_stage]
        stsm_atom = cute.make_copy_atom(
            warp.StMatrix8x8x16bOp(transpose=False, num_matrices=4), self.dtype
        )
        qk_tiled_store = cute.make_tiled_copy_C(stsm_atom, qk_tiled_mma)
        kk_tiled_store = cute.make_tiled_copy_C(stsm_atom, kk_tiled_mma)
        qk_thr_store = qk_tiled_store.get_slice(aux_tidx)
        kk_thr_store = kk_tiled_store.get_slice(aux_tidx)
        tQKsQK = qk_thr_store.partition_D(sQK)
        tKKsKK = kk_thr_store.partition_D(sKK_opd)
        tQKcMqk_cv = kk_thr_store.retile(tQKcMqk)
        tQKrQK_cv = kk_thr_store.retile(tQKrQK)
        tQKrQK_cvt = cute.make_fragment_like(tQKrQK, self.dtype)
        tQKrQK_cvt_cv = kk_thr_store.retile(tQKrQK_cvt)
        tKKrT = cute.make_fragment_like(tKKsKK, self.dtype)

        for i in cutlass.range_constexpr(cute.size(tKKrT)):
            s, t = tQKcMqk_cv[i]
            gamma = cutlass.Float32(0.0)
            qk_value = cutlass.Float32(0.0)
            t_value = cutlass.Float32(0.0)
            pred = s >= t
            if cutlass.const_expr(is_final_block):
                pred = pred and s < B and t < B
            if pred:
                gamma = cute.math.exp2(
                    cutlass.Float32(alpha_log[s]) - cutlass.Float32(alpha_log[t]),
                    fastmath=True,
                )
            qk_value = tQKrQK_cv[i] * gamma * scale
            t_value = -gamma * cutlass.Float32(sT[t, s])
            if cutlass.const_expr(is_final_block):
                qk_value = qk_value if pred else cutlass.Float32(0.0)
                t_value = t_value if pred else cutlass.Float32(0.0)

            tQKrQK_cvt_cv[i] = self.dtype(qk_value)
            tKKrT[i] = self.dtype(t_value)
        cute.copy(qk_tiled_store, qk_thr_store.retile(tQKrQK_cvt), tQKsQK)
        cute.copy(kk_tiled_store, tKKrT, tKKsKK)

    @cute.jit
    def run_aux_loop_body(
        self,
        sQK: cute.Tensor,
        sT: cute.Tensor,
        sKK_opd: cute.Tensor,
        sAlpha: cute.Tensor,
        q_pipeline,
        q_consumer_state,
        k_pipeline,
        k_consumer_state,
        t_pipeline,
        t_consumer_state,
        qk_pipeline,
        qk_producer_state,
        kk_pipeline,
        kk_producer_state,
        alpha_pipeline,
        alpha_consumer_state,
        work_desc: WorkDesc,
        scale: cutlass.Float32,
        blk: cutlass.Int32,
        is_final_block: bool,
        qk_tiled_mma,
        kk_tiled_mma,
        tQKrQ: cute.Tensor,
        tQKrK: cute.Tensor,
        tQKcMqk: cute.Tensor,
        tKKcMkk: cute.Tensor,
        aux_tidx: cutlass.Int32,
    ):
        B = self.BLK_KV
        if cutlass.const_expr(is_final_block):
            B = work_desc.seq_len - blk * self.BLK_KV

        k_pipeline.consumer_wait(k_consumer_state)
        q_pipeline.consumer_wait(q_consumer_state)
        tQKrQK = qk_tiled_mma.get_slice(aux_tidx).make_fragment_C(
            qk_tiled_mma.get_slice(aux_tidx).partition_shape_C(
                (self.BLK_Q, self.BLK_KV)
            )
        )
        cute.nvgpu.warpgroup.fence()
        SM90.wgmma_gemm_zero_acc(
            qk_tiled_mma,
            tQKrQK,
            tQKrQ[None, None, None, q_consumer_state.index],
            tQKrK[None, None, None, k_consumer_state.index],
        )
        cute.nvgpu.warpgroup.commit_group()
        cute.nvgpu.warpgroup.wait_group(0)
        k_pipeline.consumer_release(k_consumer_state)
        k_consumer_state.advance()
        q_pipeline.consumer_release(q_consumer_state)
        q_consumer_state.advance()

        alpha_pipeline.consumer_wait(alpha_consumer_state)
        t_pipeline.consumer_wait(t_consumer_state)
        cute.arch.fence_view_async_shared()

        kk_pipeline.producer_acquire(kk_producer_state)
        qk_pipeline.producer_acquire(qk_producer_state)
        self.cp_qk_and_t_epi(
            tQKrQK,
            tQKcMqk,
            sT[None, None, t_consumer_state.index],
            sQK[None, None, qk_producer_state.index],
            sKK_opd[None, None, kk_producer_state.index],
            sAlpha,
            alpha_consumer_state.index,
            is_final_block,
            B,
            scale,
            qk_tiled_mma,
            kk_tiled_mma,
            aux_tidx,
        )
        cute.arch.fence_view_async_shared()
        kk_pipeline.producer_commit(kk_producer_state)
        kk_producer_state.advance()
        t_pipeline.consumer_release(t_consumer_state)
        t_consumer_state.advance()
        qk_pipeline.producer_commit(qk_producer_state)
        qk_producer_state.advance()

        alpha_pipeline.consumer_release(alpha_consumer_state)
        alpha_consumer_state.advance()
        return (
            q_consumer_state,
            k_consumer_state,
            t_consumer_state,
            qk_producer_state,
            kk_producer_state,
            alpha_consumer_state,
        )

    @cute.jit
    def run_aux_math_role(
        self,
        sQ_SD: cute.Tensor,
        sK_SD: cute.Tensor,
        sQK: cute.Tensor,
        sT: cute.Tensor,
        sKK_opd: cute.Tensor,
        sAlpha: cute.Tensor,
        q_pipeline,
        k_pipeline,
        t_pipeline,
        qk_pipeline,
        kk_pipeline,
        alpha_pipeline,
        work_desc: WorkDesc,
        scale: cutlass.Float32,
        math_tidx: cutlass.Int32,
        num_blocks: cutlass.Int32,
    ):
        aux_tidx = math_tidx % 128

        qk_tiled_mma = cute.make_tiled_mma(
            cute.make_mma_atom(
                warpgroup.MmaF16BF16Op(
                    self.dtype,
                    self.acc_dtype,
                    (self.BLK_Q, self.BLK_KV, 16),
                    warpgroup.OperandSource.SMEM,
                    cute.nvgpu.OperandMajorMode.K,
                    cute.nvgpu.OperandMajorMode.K,
                )
            ),
            cute.make_layout((1, 1, 1)),
        )
        kk_tiled_mma = cute.make_tiled_mma(
            cute.make_mma_atom(
                warpgroup.MmaF16BF16Op(
                    self.dtype,
                    self.acc_dtype,
                    (self.BLK_KV, self.BLK_KV, 16),
                    warpgroup.OperandSource.SMEM,
                    cute.nvgpu.OperandMajorMode.K,
                    cute.nvgpu.OperandMajorMode.K,
                )
            ),
            cute.make_layout((1, 1, 1)),
        )

        qk_thr_mma = qk_tiled_mma.get_slice(aux_tidx)
        kk_thr_mma = kk_tiled_mma.get_slice(aux_tidx)

        tQKsQ = qk_thr_mma.partition_A(sQ_SD)
        tQKsK = qk_thr_mma.partition_B(sK_SD)
        tQKrQ = qk_thr_mma.make_fragment_A(tQKsQ)
        tQKrK = qk_thr_mma.make_fragment_B(tQKsK)

        cMqk = cute.make_identity_tensor((self.BLK_Q, self.BLK_KV))
        tQKcMqk = qk_thr_mma.partition_C(cMqk)
        tKKcMkk = kk_thr_mma.partition_C(cMqk)

        q_consumer_state = pipeline.make_pipeline_state(
            pipeline.PipelineUserType.Consumer, self.q_stage
        )
        k_consumer_state = pipeline.make_pipeline_state(
            pipeline.PipelineUserType.Consumer, self.k_stage
        )
        t_consumer_state = pipeline.make_pipeline_state(
            pipeline.PipelineUserType.Consumer, self.t_stage
        )
        qk_producer_state = pipeline.make_pipeline_state(
            pipeline.PipelineUserType.Producer, self.qk_stage
        )
        kk_producer_state = pipeline.make_pipeline_state(
            pipeline.PipelineUserType.Producer, self.kk_stage
        )
        alpha_consumer_state = pipeline.make_pipeline_state(
            pipeline.PipelineUserType.Consumer, self.alpha_beta_stage
        )

        for blk in cutlass.range(num_blocks - 1, unroll=1):
            (
                q_consumer_state,
                k_consumer_state,
                t_consumer_state,
                qk_producer_state,
                kk_producer_state,
                alpha_consumer_state,
            ) = self.run_aux_loop_body(
                sQK,
                sT,
                sKK_opd,
                sAlpha,
                q_pipeline,
                q_consumer_state,
                k_pipeline,
                k_consumer_state,
                t_pipeline,
                t_consumer_state,
                qk_pipeline,
                qk_producer_state,
                kk_pipeline,
                kk_producer_state,
                alpha_pipeline,
                alpha_consumer_state,
                work_desc,
                scale,
                blk,
                False,
                qk_tiled_mma,
                kk_tiled_mma,
                tQKrQ,
                tQKrK,
                tQKcMqk,
                tKKcMkk,
                aux_tidx,
            )

        last_blk = num_blocks - 1
        self.run_aux_loop_body(
            sQK,
            sT,
            sKK_opd,
            sAlpha,
            q_pipeline,
            q_consumer_state,
            k_pipeline,
            k_consumer_state,
            t_pipeline,
            t_consumer_state,
            qk_pipeline,
            qk_producer_state,
            kk_pipeline,
            kk_producer_state,
            alpha_pipeline,
            alpha_consumer_state,
            work_desc,
            scale,
            last_blk,
            True,
            qk_tiled_mma,
            kk_tiled_mma,
            tQKrQ,
            tQKrK,
            tQKcMqk,
            tKKcMkk,
            aux_tidx,
        )

    @cute.jit
    def run_cp_state_math_role(
        self,
        sQ_SD: cute.Tensor,
        sK_SD: cute.Tensor,
        sK_DS: cute.Tensor,
        sV_DS: cute.Tensor,
        sQK: cute.Tensor,
        sKK_inv: cute.Tensor,
        sKK_opd: cute.Tensor,
        sO: cute.Tensor,
        sAlpha: cute.Tensor,
        q_pipeline,
        k_pipeline,
        v_pipeline,
        o_pipeline,
        qk_pipeline,
        kk_pipeline,
        alpha_pipeline,
        g_state: cute.Tensor,
        g_fixed_state: cute.Tensor,
        g_initial_state: cute.Tensor,
        g_state_indices: cute.Tensor,
        g_state_checkpoints: cute.Tensor,
        checkpoint_cu_starts: cute.Tensor,
        work_desc: WorkDesc,
        public_seq_idx: cutlass.Int32,
        fixed_state_idx: cutlass.Int32,
        load_fixed_state,
        load_initial_state,
        store_state,
        seq_block_offset: cutlass.Int32,
        full_seq_len: cutlass.Int32,
        scale: cutlass.Float32,
        wg_idx: cutlass.Int32,
        math_tidx: cutlass.Int32,
        num_blocks: cutlass.Int32,
        num_q_heads: cutlass.Int32,
        num_v_heads: cutlass.Int32,
        num_sab_heads: cutlass.Int32,
        num_chunks: cutlass.Int32,
        num_seqs: cutlass.Int32,
        total_checkpoints: cutlass.Int32,
        checkpoint_every_n_tokens: cutlass.Int32,
    ):
        self._math_order_init(wg_idx)
        q_consumer_state = pipeline.make_pipeline_state(
            pipeline.PipelineUserType.Consumer, self.q_stage
        )
        k_consumer_state = pipeline.make_pipeline_state(
            pipeline.PipelineUserType.Consumer, self.k_stage
        )
        v_consumer_state = pipeline.make_pipeline_state(
            pipeline.PipelineUserType.Consumer, self.v_stage
        )
        o_producer_state = pipeline.make_pipeline_state(
            pipeline.PipelineUserType.Producer, self.o_stage
        )
        qk_consumer_state = pipeline.make_pipeline_state(
            pipeline.PipelineUserType.Consumer, self.qk_stage
        )
        kk_consumer_state = pipeline.make_pipeline_state(
            pipeline.PipelineUserType.Consumer, self.kk_stage
        )
        alpha_consumer_state = pipeline.make_pipeline_state(
            pipeline.PipelineUserType.Consumer, self.alpha_beta_stage
        )

        kv_tiled_mma = cute.make_tiled_mma(
            cute.make_mma_atom(
                warpgroup.MmaF16BF16Op(
                    self.dtype,
                    self.acc_dtype,
                    (64, self.D, 16),
                    warpgroup.OperandSource.RMEM,
                    cute.nvgpu.OperandMajorMode.K,
                    cute.nvgpu.OperandMajorMode.MN,
                )
            ),
            cute.make_layout((2, 1, 1)),
        )
        kv_thr_mma = kv_tiled_mma.get_slice(math_tidx)
        tKVrKV = kv_thr_mma.make_fragment_C(
            kv_thr_mma.partition_shape_C((self.D, self.D))
        )
        tKVrKV.fill(self.acc_dtype(0.0))

        packed_state_layout = cute.make_ordered_layout(
            (self.D, self.D, num_sab_heads, num_seqs), order=(0, 1, 2, 3)
        )
        state_ref_shape = (g_state.shape[0], g_state.shape[1], self.D, self.D)
        state_ref_layout = cute.make_layout(state_ref_shape, stride=g_state.stride)
        indexed_state_layout = cute.select(state_ref_layout, mode=[3, 2, 1, 0])
        state_idx = public_seq_idx
        if cutlass.const_expr(self.use_state_indices):
            state_idx = cutlass.Int32(g_state_indices[public_seq_idx])
        output_state_idx = public_seq_idx
        if cutlass.const_expr(self.use_state_indices and self.store_final_state):
            output_state_idx = state_idx
            state_layout = indexed_state_layout
        else:
            state_layout = packed_state_layout
        o_head_idx = work_desc.o_head_idx(num_q_heads, num_v_heads)
        mState = cute.make_tensor(g_state.iterator, state_layout)
        gStateKV = mState[None, None, o_head_idx, output_state_idx]
        if cutlass.const_expr(self.needs_initial_state):
            initial_state_ref_layout = cute.make_layout(
                state_ref_shape, stride=g_initial_state.stride
            )
            indexed_initial_state_layout = cute.select(
                initial_state_ref_layout, mode=[3, 2, 1, 0]
            )
            if cutlass.const_expr(self.use_state_indices):
                initial_state_layout = indexed_initial_state_layout
            else:
                initial_state_layout = packed_state_layout
            mInitialState = cute.make_tensor(
                g_initial_state.iterator, initial_state_layout
            )
            gInitialKV = mInitialState[None, None, o_head_idx, state_idx]
        fixed_state_layout = cute.make_ordered_layout(
            (self.D, self.D, num_sab_heads, num_chunks), order=(0, 1, 2, 3)
        )
        mFixedState = cute.make_tensor(g_fixed_state.iterator, fixed_state_layout)
        gFixedKV = mFixedState[None, None, o_head_idx, fixed_state_idx]
        if cutlass.const_expr(self.needs_initial_state):
            if load_initial_state:
                self.kv_load(tKVrKV, gInitialKV, kv_tiled_mma, math_tidx)
        if load_fixed_state:
            self.kv_load(tKVrKV, gFixedKV, kv_tiled_mma, math_tidx)

        first_B = work_desc.seq_len
        if first_B > self.BLK_KV:
            first_B = self.BLK_KV
        (
            q_consumer_state,
            k_consumer_state,
            v_consumer_state,
            o_producer_state,
            qk_consumer_state,
            kk_consumer_state,
            alpha_consumer_state,
        ) = self.compute_loop_body(
            sQ_SD,
            sK_SD,
            sK_DS,
            sV_DS,
            sQK,
            sKK_inv,
            sKK_opd,
            sO,
            sAlpha,
            kv_tiled_mma,
            q_pipeline,
            q_consumer_state,
            k_pipeline,
            k_consumer_state,
            v_pipeline,
            v_consumer_state,
            o_pipeline,
            o_producer_state,
            qk_pipeline,
            qk_consumer_state,
            kk_pipeline,
            kk_consumer_state,
            alpha_pipeline,
            alpha_consumer_state,
            False,
            True,
            first_B,
            tKVrKV,
            scale,
            wg_idx,
        )
        self.maybe_store_checkpoint(
            tKVrKV,
            g_state_checkpoints,
            checkpoint_cu_starts,
            checkpoint_every_n_tokens,
            kv_tiled_mma,
            math_tidx,
            public_seq_idx,
            o_head_idx,
            num_sab_heads,
            total_checkpoints,
            seq_block_offset + cutlass.Int32(self.BLK_KV),
            full_seq_len,
        )

        for blk in cutlass.range(1, num_blocks - 1, 1, unroll=1):
            (
                q_consumer_state,
                k_consumer_state,
                v_consumer_state,
                o_producer_state,
                qk_consumer_state,
                kk_consumer_state,
                alpha_consumer_state,
            ) = self.compute_loop_body(
                sQ_SD,
                sK_SD,
                sK_DS,
                sV_DS,
                sQK,
                sKK_inv,
                sKK_opd,
                sO,
                sAlpha,
                kv_tiled_mma,
                q_pipeline,
                q_consumer_state,
                k_pipeline,
                k_consumer_state,
                v_pipeline,
                v_consumer_state,
                o_pipeline,
                o_producer_state,
                qk_pipeline,
                qk_consumer_state,
                kk_pipeline,
                kk_consumer_state,
                alpha_pipeline,
                alpha_consumer_state,
                False,
                False,
                self.BLK_KV,
                tKVrKV,
                scale,
                wg_idx,
            )
            self.maybe_store_checkpoint(
                tKVrKV,
                g_state_checkpoints,
                checkpoint_cu_starts,
                checkpoint_every_n_tokens,
                kv_tiled_mma,
                math_tidx,
                public_seq_idx,
                o_head_idx,
                num_sab_heads,
                total_checkpoints,
                seq_block_offset
                + (blk + cutlass.Int32(1)) * cutlass.Int32(self.BLK_KV),
                full_seq_len,
            )

        if num_blocks != 1:
            last_blk = num_blocks - 1
            last_B = work_desc.seq_len - last_blk * self.BLK_KV
            (
                q_consumer_state,
                k_consumer_state,
                v_consumer_state,
                o_producer_state,
                qk_consumer_state,
                kk_consumer_state,
                alpha_consumer_state,
            ) = self.compute_loop_body(
                sQ_SD,
                sK_SD,
                sK_DS,
                sV_DS,
                sQK,
                sKK_inv,
                sKK_opd,
                sO,
                sAlpha,
                kv_tiled_mma,
                q_pipeline,
                q_consumer_state,
                k_pipeline,
                k_consumer_state,
                v_pipeline,
                v_consumer_state,
                o_pipeline,
                o_producer_state,
                qk_pipeline,
                qk_consumer_state,
                kk_pipeline,
                kk_consumer_state,
                alpha_pipeline,
                alpha_consumer_state,
                False,
                True,
                last_B,
                tKVrKV,
                scale,
                wg_idx,
            )
            self.maybe_store_checkpoint(
                tKVrKV,
                g_state_checkpoints,
                checkpoint_cu_starts,
                checkpoint_every_n_tokens,
                kv_tiled_mma,
                math_tidx,
                public_seq_idx,
                o_head_idx,
                num_sab_heads,
                total_checkpoints,
                seq_block_offset
                + (last_blk + cutlass.Int32(1)) * cutlass.Int32(self.BLK_KV),
                full_seq_len,
            )
        if cutlass.const_expr(self.store_final_state):
            if store_state:
                self.kv_store(tKVrKV, gStateKV, kv_tiled_mma, math_tidx)

    @cute.jit
    def __call__(
        self,
        g_q: cute.Tensor,
        g_k: cute.Tensor,
        g_v: cute.Tensor,
        g_t: cute.Tensor,
        g_o: cute.Tensor,
        g_alpha: cute.Tensor,
        g_state: cute.Tensor,
        g_fixed_state: cute.Tensor,
        g_initial_state: cute.Tensor,
        g_state_indices: cute.Tensor,
        g_state_checkpoints: cute.Tensor,
        checkpoint_cu_starts: cute.Tensor,
        g_tensormaps: cute.Tensor,
        g_cu_seqlens: cute.Tensor,
        scale: cutlass.Float32,
        num_q_heads: cutlass.Int32,
        num_k_heads: cutlass.Int32,
        num_v_heads: cutlass.Int32,
        num_sab_heads: cutlass.Int32,
        chunk_len: cutlass.Int32,
        total_cp_chunks: cutlass.Int32,
        max_cp_chunks_per_seq: cutlass.Int32,
        num_seqs: cutlass.Int32,
        total_checkpoints: cutlass.Int32,
        checkpoint_every_n_tokens: cutlass.Int32,
        stream,
    ):
        qkv_smem_layout_atom = warpgroup.make_smem_layout_atom(
            warpgroup.SmemLayoutAtomKind.K_SW128,
            self.dtype,
        )
        q_storage_layout = cute.coalesce(
            cute.tile_to_shape(
                qkv_smem_layout_atom,
                (self.BLK_Q, self.D, self.q_stage),
                order=(0, 1, 2),
            ),
            target_profile=(1, 1, 1),
        )
        q_smem_layout = cute.slice_(q_storage_layout, (None, None, 0))
        k_storage_layout_sd = cute.coalesce(
            cute.tile_to_shape(
                qkv_smem_layout_atom,
                (self.BLK_KV, self.D, self.k_stage),
                order=(0, 1, 2),
            ),
            target_profile=(1, 1, 1),
        )
        k_storage_layout_ds = cute.select(k_storage_layout_sd, [1, 0, 2])
        v_storage_layout_sd = cute.coalesce(
            cute.tile_to_shape(
                qkv_smem_layout_atom,
                (self.BLK_KV, self.D, self.v_stage),
                order=(0, 1, 2),
            ),
            target_profile=(1, 1, 1),
        )
        v_storage_layout_ds = cute.select(v_storage_layout_sd, [1, 0, 2])
        k_smem_layout = cute.slice_(k_storage_layout_ds, (None, None, 0))
        v_smem_layout = cute.slice_(v_storage_layout_ds, (None, None, 0))
        o_smem_layout_atom = warpgroup.make_smem_layout_atom(
            warpgroup.SmemLayoutAtomKind.MN_SW32,
            self.dtype,
        )
        o_storage_layout = cute.tile_to_shape(
            o_smem_layout_atom,
            (self.D, self.BLK_Q, self.o_stage),
            order=(1, 0, 2),
        )
        o_smem_layout = cute.slice_(o_storage_layout, (None, None, 0))

        qk_layout_atom = cute.make_layout((8, 8), stride=(8, 1))
        t_storage_layout = cute.tile_to_shape(
            qk_layout_atom, (self.BLK_KV, self.BLK_KV, self.t_stage), order=(0, 1, 2)
        )
        t_smem_layout = cute.slice_(t_storage_layout, (None, None, 0))

        tma_load_op = cpasync.CopyBulkTensorTileG2SOp()
        tma_atom_q, tma_tensor_q = cpasync.make_tiled_tma_atom(
            tma_load_op, g_q, q_smem_layout, (self.BLK_Q, self.D)
        )
        tma_atom_k, tma_tensor_k = cpasync.make_tiled_tma_atom(
            tma_load_op, g_k, k_smem_layout, (self.D, self.BLK_KV)
        )
        tma_atom_v, tma_tensor_v = cpasync.make_tiled_tma_atom(
            tma_load_op, g_v, v_smem_layout, (self.D, self.BLK_KV)
        )
        tma_atom_t, tma_tensor_t = cpasync.make_tiled_tma_atom(
            tma_load_op, g_t, t_smem_layout, (self.BLK_KV, self.BLK_KV)
        )

        tma_store_op = cpasync.CopyBulkTensorTileS2GOp()
        tma_atom_o, tma_tensor_o = cpasync.make_tiled_tma_atom(
            tma_store_op, g_o, o_smem_layout, (self.D, self.BLK_Q)
        )

        dtype_bytes = self.dtype.width // 8
        self.tma_load_q_bytes = cute.size(q_smem_layout) * dtype_bytes
        self.tma_load_k_bytes = cute.size(k_smem_layout) * dtype_bytes
        self.tma_load_v_bytes = cute.size(v_smem_layout) * dtype_bytes
        self.tma_load_t_bytes = cute.size(t_smem_layout) * dtype_bytes

        qk_storage_layout = cute.tile_to_shape(
            qk_layout_atom, (self.BLK_Q, self.BLK_KV, self.qk_stage), order=(0, 1, 2)
        )
        kk_storage_layout = cute.tile_to_shape(
            qk_layout_atom, (self.BLK_KV, self.BLK_KV, self.kk_stage), order=(0, 1, 2)
        )
        alpha_storage_layout = cute.make_layout(
            (self.BLK_Q, AlphaProcessor.NUM_CHANNELS, self.alpha_beta_stage)
        )

        @cute.struct
        class SharedStorage:
            q_mbar_ptr: cute.struct.MemRange[cutlass.Int64, self.q_stage * 2]
            k_mbar_ptr: cute.struct.MemRange[cutlass.Int64, self.k_stage * 2]
            v_mbar_ptr: cute.struct.MemRange[cutlass.Int64, self.v_stage * 2]
            t_mbar_ptr: cute.struct.MemRange[cutlass.Int64, self.t_stage * 2]
            o_mbar_ptr: cute.struct.MemRange[cutlass.Int64, self.o_stage * 2]
            qk_mbar_ptr: cute.struct.MemRange[cutlass.Int64, self.qk_stage * 2]
            kk_mbar_ptr: cute.struct.MemRange[cutlass.Int64, self.kk_stage * 2]
            alpha_mbar_ptr: cute.struct.MemRange[
                cutlass.Int64, self.alpha_beta_stage * 2
            ]

            smem_q: cute.struct.Align[
                cute.struct.MemRange[self.dtype, cute.cosize(q_storage_layout)], 128
            ]
            smem_k: cute.struct.Align[
                cute.struct.MemRange[self.dtype, cute.cosize(k_storage_layout_sd)], 128
            ]
            smem_v: cute.struct.Align[
                cute.struct.MemRange[self.dtype, cute.cosize(v_storage_layout_sd)], 128
            ]
            smem_t: cute.struct.Align[
                cute.struct.MemRange[self.dtype, cute.cosize(t_storage_layout)], 16
            ]
            smem_qk: cute.struct.Align[
                cute.struct.MemRange[self.dtype, cute.cosize(qk_storage_layout)], 16
            ]
            smem_kk: cute.struct.Align[
                cute.struct.MemRange[self.dtype, cute.cosize(kk_storage_layout)], 16
            ]
            smem_o: cute.struct.Align[
                cute.struct.MemRange[self.dtype, cute.cosize(o_storage_layout)], 128
            ]
            smem_alpha: cute.struct.Align[
                cute.struct.MemRange[
                    cutlass.Float32, cute.cosize(alpha_storage_layout)
                ],
                16,
            ]

        self.shared_storage = SharedStorage  # type: ignore
        self.kernel(
            g_alpha,
            tma_atom_q,
            tma_tensor_q,
            tma_atom_k,
            tma_tensor_k,
            tma_atom_v,
            tma_tensor_v,
            tma_atom_t,
            tma_tensor_t,
            tma_atom_o,
            tma_tensor_o,
            g_state,
            g_fixed_state,
            g_initial_state,
            g_state_indices,
            g_state_checkpoints,
            checkpoint_cu_starts,
            g_tensormaps,
            g_cu_seqlens,
            scale,
            num_q_heads,
            num_k_heads,
            num_v_heads,
            num_sab_heads,
            chunk_len,
            total_cp_chunks,
            num_seqs,
            total_checkpoints,
            checkpoint_every_n_tokens,
        ).launch(
            grid=(num_sab_heads * max_cp_chunks_per_seq, num_seqs, 1),
            block=(512, 1, 1),
            max_number_threads=(512, 1, 1),
            stream=stream,
            min_blocks_per_mp=1,
        )

    @cute.kernel
    def kernel(
        self,
        g_alpha: cute.Tensor,
        tma_atom_q: cute.CopyAtom,
        tma_tensor_q: cute.Tensor,
        tma_atom_k: cute.CopyAtom,
        tma_tensor_k: cute.Tensor,
        tma_atom_v: cute.CopyAtom,
        tma_tensor_v: cute.Tensor,
        tma_atom_t: cute.CopyAtom,
        tma_tensor_t: cute.Tensor,
        tma_atom_o: cute.CopyAtom,
        tma_tensor_o: cute.Tensor,
        g_state: cute.Tensor,
        g_fixed_state: cute.Tensor,
        g_initial_state: cute.Tensor,
        g_state_indices: cute.Tensor,
        g_state_checkpoints: cute.Tensor,
        checkpoint_cu_starts: cute.Tensor,
        g_tensormaps: cute.Tensor,
        g_cu_seqlens: cute.Tensor,
        scale: cutlass.Float32,
        num_q_heads: cutlass.Int32,
        num_k_heads: cutlass.Int32,
        num_v_heads: cutlass.Int32,
        num_sab_heads: cutlass.Int32,
        chunk_len: cutlass.Int32,
        total_cp_chunks: cutlass.Int32,
        num_seqs: cutlass.Int32,
        total_checkpoints: cutlass.Int32,
        checkpoint_every_n_tokens: cutlass.Int32,
    ):
        NUM_LOAD_WARP_GROUPS = 1
        NUM_STATE_MMA_WARP_GROUPS = 2
        NUM_AUX_MMA_WARP_GROUPS = 1
        THREADS_PER_WARP_GROUP = 128
        WARPS_PER_WARP_GROUP = 4
        MIN_BLOCKS_PER_MP = 1
        MAX_THREADS_PER_BLOCK = (
            NUM_LOAD_WARP_GROUPS + NUM_STATE_MMA_WARP_GROUPS + NUM_AUX_MMA_WARP_GROUPS
        ) * THREADS_PER_WARP_GROUP
        (
            load_registers,
            state_mma_registers,
            aux_mma_registers,
        ) = self.get_register_requirements(
            MAX_THREADS_PER_BLOCK,
            MIN_BLOCKS_PER_MP,
            NUM_STATE_MMA_WARP_GROUPS,
            THREADS_PER_WARP_GROUP,
        )

        tidx, _, _ = cute.arch.thread_idx()
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        warp_group_idx = cute.arch.make_warp_uniform(tidx // THREADS_PER_WARP_GROUP)
        ldst_warp_role = cute.arch.make_warp_uniform(warp_idx % WARPS_PER_WARP_GROUP)

        bx, seq_idx, _ = cute.arch.block_idx()
        o_head_idx = bx % num_sab_heads
        q_head_idx = o_head_idx * num_q_heads // num_sab_heads
        k_head_idx = o_head_idx * num_k_heads // num_sab_heads
        v_head_idx = o_head_idx * num_v_heads // num_sab_heads
        chunk_idx_in_seq = bx // num_sab_heads
        seq_start = g_cu_seqlens[seq_idx]
        seq_len = cutlass.Int32(g_cu_seqlens[seq_idx + 1] - seq_start)
        num_cp_chunks = chunks_for_len(seq_len, chunk_len)
        is_valid_chunk = chunk_idx_in_seq < num_cp_chunks

        tok_offset = seq_start + chunk_idx_in_seq * chunk_len
        cp_chunk_idx = varlen_chunk_idx(seq_idx, seq_start, chunk_idx_in_seq, chunk_len)
        valid_chunk_len = varlen_chunk_valid_len(seq_len, chunk_idx_in_seq, chunk_len)
        num_blocks = (valid_chunk_len + self.BLK_KV - 1) // self.BLK_KV
        t_blocks_per_cp_chunk = (chunk_len + self.BLK_KV - 1) // self.BLK_KV
        t_block_start = varlen_chunk_idx(
            seq_idx, seq_start, chunk_idx_in_seq * t_blocks_per_cp_chunk, self.BLK_KV
        )
        work_desc = WorkDesc(
            seq_idx=cp_chunk_idx,
            private_q_head_idx=q_head_idx,
            private_v_head_idx=v_head_idx,
            tok_offset=tok_offset,
            seq_len=valid_chunk_len,
            tile_idx=0,
        )
        load_fixed_state = chunk_idx_in_seq != 0
        load_initial_state = chunk_idx_in_seq == 0
        fixed_state_idx = cp_chunk_idx
        if load_fixed_state:
            fixed_state_idx = cp_chunk_idx - 1
        store_state = chunk_idx_in_seq == num_cp_chunks - 1

        if warp_idx == LoadStoreWarpRole.LOAD_QKV:
            cpasync.prefetch_descriptor(tma_atom_q)
            cpasync.prefetch_descriptor(tma_atom_k)
            cpasync.prefetch_descriptor(tma_atom_v)
            cpasync.prefetch_descriptor(tma_atom_o)
        elif warp_idx == LoadStoreWarpRole.LOAD_BETA:
            cpasync.prefetch_descriptor(tma_atom_t)

        math_tidx = tidx - THREADS_PER_WARP_GROUP
        wg_idx = math_tidx // THREADS_PER_WARP_GROUP

        allocator = cutlass.utils.SmemAllocator()
        storage = allocator.allocate(self.shared_storage)

        qkv_smem_layout_atom = warpgroup.make_smem_layout_atom(
            warpgroup.SmemLayoutAtomKind.K_SW128,
            self.dtype,
        )
        q_layout_sd = cute.coalesce(
            cute.tile_to_shape(
                qkv_smem_layout_atom,
                (self.BLK_Q, self.D, self.q_stage),
                order=(0, 1, 2),
            ),
            target_profile=(1, 1, 1),
        )
        sQ_SD = storage.smem_q.get_tensor(q_layout_sd.outer, swizzle=q_layout_sd.inner)

        k_layout_sd = cute.coalesce(
            cute.tile_to_shape(
                qkv_smem_layout_atom,
                (self.BLK_KV, self.D, self.k_stage),
                order=(0, 1, 2),
            ),
            target_profile=(1, 1, 1),
        )
        k_layout_ds = cute.select(k_layout_sd, [1, 0, 2])
        sK_SD = storage.smem_k.get_tensor(k_layout_sd.outer, swizzle=k_layout_sd.inner)
        sK_DS = storage.smem_k.get_tensor(k_layout_ds.outer, swizzle=k_layout_ds.inner)

        v_layout_sd = cute.coalesce(
            cute.tile_to_shape(
                qkv_smem_layout_atom,
                (self.BLK_KV, self.D, self.v_stage),
                order=(0, 1, 2),
            ),
            target_profile=(1, 1, 1),
        )
        v_layout_ds = cute.select(v_layout_sd, [1, 0, 2])
        sV_DS = storage.smem_v.get_tensor(v_layout_ds.outer, swizzle=v_layout_ds.inner)

        qk_layout_atom = cute.make_layout((8, 8), stride=(8, 1))
        qk_layout = cute.tile_to_shape(
            qk_layout_atom, (self.BLK_Q, self.BLK_KV, self.qk_stage), order=(0, 1, 2)
        )
        kk_layout = cute.tile_to_shape(
            qk_layout_atom, (self.BLK_KV, self.BLK_KV, self.kk_stage), order=(0, 1, 2)
        )
        t_layout = cute.tile_to_shape(
            qk_layout_atom, (self.BLK_KV, self.BLK_KV, self.t_stage), order=(0, 1, 2)
        )
        sQK = storage.smem_qk.get_tensor(qk_layout)
        sKK_opd = storage.smem_kk.get_tensor(kk_layout)
        sKK_inv = sKK_opd
        sT = storage.smem_t.get_tensor(t_layout)

        o_smem_layout_atom = warpgroup.make_smem_layout_atom(
            warpgroup.SmemLayoutAtomKind.MN_SW32,
            self.dtype,
        )
        o_layout = cute.tile_to_shape(
            o_smem_layout_atom,
            (self.D, self.BLK_Q, self.o_stage),
            order=(1, 0, 2),
        )
        sO = storage.smem_o.get_tensor(o_layout.outer, swizzle=o_layout.inner)
        alpha_layout = cute.make_layout(
            (self.BLK_Q, AlphaProcessor.NUM_CHANNELS, self.alpha_beta_stage)
        )
        sAlpha = storage.smem_alpha.get_tensor(alpha_layout)

        load_producer_group = pipeline.CooperativeGroup(pipeline.Agent.Thread, 1)
        qk_load_consumer_group = pipeline.CooperativeGroup(
            pipeline.Agent.Thread,
            (NUM_STATE_MMA_WARP_GROUPS + NUM_AUX_MMA_WARP_GROUPS)
            * WARPS_PER_WARP_GROUP,
        )
        v_consumer_group = pipeline.CooperativeGroup(
            pipeline.Agent.Thread,
            NUM_STATE_MMA_WARP_GROUPS * WARPS_PER_WARP_GROUP,
        )
        t_consumer_group = pipeline.CooperativeGroup(
            pipeline.Agent.Thread,
            NUM_AUX_MMA_WARP_GROUPS * WARPS_PER_WARP_GROUP,
        )
        vector_producer_group = pipeline.CooperativeGroup(pipeline.Agent.Thread, 32)
        alpha_consumer_group = pipeline.CooperativeGroup(
            pipeline.Agent.Thread,
            (NUM_AUX_MMA_WARP_GROUPS + NUM_STATE_MMA_WARP_GROUPS)
            * THREADS_PER_WARP_GROUP,
        )
        o_producer_group = pipeline.CooperativeGroup(
            pipeline.Agent.Thread, NUM_STATE_MMA_WARP_GROUPS * THREADS_PER_WARP_GROUP
        )
        o_consumer_group = pipeline.CooperativeGroup(pipeline.Agent.Thread, 32)
        q_pipeline = pipeline.PipelineTmaAsync.create(
            barrier_storage=storage.q_mbar_ptr.data_ptr(),
            num_stages=self.q_stage,
            producer_group=load_producer_group,
            consumer_group=qk_load_consumer_group,
            tx_count=self.tma_load_q_bytes,
            cta_layout_vmnk=cute.make_layout((1, 1, 1, 1)),
        )
        k_pipeline = pipeline.PipelineTmaAsync.create(
            barrier_storage=storage.k_mbar_ptr.data_ptr(),
            num_stages=self.k_stage,
            producer_group=load_producer_group,
            consumer_group=qk_load_consumer_group,
            tx_count=self.tma_load_k_bytes,
            cta_layout_vmnk=cute.make_layout((1, 1, 1, 1)),
        )
        v_pipeline = pipeline.PipelineTmaAsync.create(
            barrier_storage=storage.v_mbar_ptr.data_ptr(),
            num_stages=self.v_stage,
            producer_group=load_producer_group,
            consumer_group=v_consumer_group,
            tx_count=self.tma_load_v_bytes,
            cta_layout_vmnk=cute.make_layout((1, 1, 1, 1)),
        )
        t_pipeline = pipeline.PipelineTmaAsync.create(
            barrier_storage=storage.t_mbar_ptr.data_ptr(),
            num_stages=self.t_stage,
            producer_group=load_producer_group,
            consumer_group=t_consumer_group,
            tx_count=self.tma_load_t_bytes,
            cta_layout_vmnk=cute.make_layout((1, 1, 1, 1)),
        )
        o_pipeline = pipeline.PipelineAsync.create(
            barrier_storage=storage.o_mbar_ptr.data_ptr(),
            num_stages=self.o_stage,
            producer_group=o_producer_group,
            consumer_group=o_consumer_group,
        )
        qk_pipeline = pipeline.PipelineAsync.create(
            barrier_storage=storage.qk_mbar_ptr.data_ptr(),
            num_stages=self.qk_stage,
            producer_group=pipeline.CooperativeGroup(
                pipeline.Agent.Thread,
                NUM_AUX_MMA_WARP_GROUPS * THREADS_PER_WARP_GROUP,
            ),
            consumer_group=pipeline.CooperativeGroup(
                pipeline.Agent.Thread,
                NUM_STATE_MMA_WARP_GROUPS * THREADS_PER_WARP_GROUP,
            ),
        )
        kk_pipeline = pipeline.PipelineAsync.create(
            barrier_storage=storage.kk_mbar_ptr.data_ptr(),
            num_stages=self.kk_stage,
            producer_group=pipeline.CooperativeGroup(
                pipeline.Agent.Thread,
                NUM_AUX_MMA_WARP_GROUPS * THREADS_PER_WARP_GROUP,
            ),
            consumer_group=pipeline.CooperativeGroup(
                pipeline.Agent.Thread,
                NUM_STATE_MMA_WARP_GROUPS * THREADS_PER_WARP_GROUP,
            ),
        )
        alpha_pipeline = pipeline.PipelineAsync.create(
            barrier_storage=storage.alpha_mbar_ptr.data_ptr(),
            num_stages=self.alpha_beta_stage,
            producer_group=vector_producer_group,
            consumer_group=alpha_consumer_group,
        )
        cute.arch.mbarrier_init_fence()
        cute.arch.sync_threads()

        if is_valid_chunk:
            if warp_group_idx == WarpGroupRole.LDST:
                cute.arch.setmaxregister_decrease(load_registers)
                if ldst_warp_role == LoadStoreWarpRole.LOAD_QKV:
                    self.run_load_qkv_role(
                        sQ_SD,
                        sK_DS,
                        sV_DS,
                        tma_atom_q,
                        tma_tensor_q,
                        tma_atom_k,
                        tma_tensor_k,
                        tma_atom_v,
                        tma_tensor_v,
                        q_pipeline,
                        k_pipeline,
                        v_pipeline,
                        num_blocks,
                        work_desc.tok_offset,
                        q_head_idx,
                        k_head_idx,
                        v_head_idx,
                    )
                elif ldst_warp_role == LoadStoreWarpRole.STORE_O:
                    CollectiveStoreTma(self.BLK_Q, self.D).run(
                        sO,
                        tma_atom_o,
                        tma_tensor_o,
                        g_tensormaps,
                        o_pipeline,
                        num_blocks,
                        work_desc,
                        total_cp_chunks,
                        self.o_stage,
                        num_q_heads,
                        num_v_heads,
                    )
                elif ldst_warp_role == LoadStoreWarpRole.LOAD_BETA:
                    self.run_load_t_role(
                        sT,
                        tma_atom_t,
                        tma_tensor_t,
                        t_pipeline,
                        num_blocks,
                        t_block_start,
                        o_head_idx,
                    )
                elif ldst_warp_role == LoadStoreWarpRole.LOAD_ALPHA:
                    self.run_load_alpha_role(
                        sAlpha,
                        g_alpha,
                        alpha_pipeline,
                        scale,
                        num_blocks,
                        work_desc.tok_offset,
                        work_desc.tok_offset + work_desc.seq_len,
                        o_head_idx,
                        num_sab_heads,
                    )
            else:
                if warp_group_idx == WarpGroupRole.MATH_AUX:
                    cute.arch.setmaxregister_decrease(aux_mma_registers)
                    self.run_aux_math_role(
                        sQ_SD,
                        sK_SD,
                        sQK,
                        sT,
                        sKK_opd,
                        sAlpha,
                        q_pipeline,
                        k_pipeline,
                        t_pipeline,
                        qk_pipeline,
                        kk_pipeline,
                        alpha_pipeline,
                        work_desc,
                        scale,
                        math_tidx,
                        num_blocks,
                    )
                else:
                    cute.arch.setmaxregister_increase(state_mma_registers)
                    self.run_cp_state_math_role(
                        sQ_SD,
                        sK_SD,
                        sK_DS,
                        sV_DS,
                        sQK,
                        sKK_inv,
                        sKK_opd,
                        sO,
                        sAlpha,
                        q_pipeline,
                        k_pipeline,
                        v_pipeline,
                        o_pipeline,
                        qk_pipeline,
                        kk_pipeline,
                        alpha_pipeline,
                        g_state,
                        g_fixed_state,
                        g_initial_state,
                        g_state_indices,
                        g_state_checkpoints,
                        checkpoint_cu_starts,
                        work_desc,
                        seq_idx,
                        fixed_state_idx,
                        load_fixed_state,
                        load_initial_state,
                        store_state,
                        chunk_idx_in_seq * chunk_len,
                        seq_len,
                        scale,
                        wg_idx,
                        math_tidx,
                        num_blocks,
                        num_q_heads,
                        num_v_heads,
                        num_sab_heads,
                        total_cp_chunks,
                        num_seqs,
                        total_checkpoints,
                        checkpoint_every_n_tokens,
                    )


@functools.cache
def _get_prefill_kernel(
    kernel_dtype,
    needs_initial_state,
    store_final_state,
    initial_state_dtype,
    state_dtype,
    checkpoint_state_dtype,
    use_state_indices,
    needs_checkpointing,
    cu_seqlens_dtype,
    state_indices_dtype,
    checkpoint_cu_starts_dtype,
    state_inner_strides,
    initial_state_inner_strides,
):
    return CPDeltaRulePrefillSm90(
        kernel_dtype,
        needs_initial_state=needs_initial_state,
        store_final_state=store_final_state,
        initial_state_dtype=state_dtype_to_cutlass(initial_state_dtype),
        state_dtype=state_dtype_to_cutlass(state_dtype),
        checkpoint_state_dtype=state_dtype_to_cutlass(checkpoint_state_dtype),
        use_state_indices=use_state_indices,
        needs_checkpointing=needs_checkpointing,
        cu_seqlens_dtype=cu_seqlens_dtype,
        state_indices_dtype=state_indices_dtype,
        checkpoint_cu_starts_dtype=checkpoint_cu_starts_dtype,
        state_inner_strides=state_inner_strides,
        initial_state_inner_strides=initial_state_inner_strides,
    )


def cp_delta_rule_prefill_dsl_sm90(
    o: torch.Tensor,
    state: torch.Tensor | None,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    t: torch.Tensor,
    fixed_state: torch.Tensor,
    alpha: torch.Tensor,
    scale: float,
    cu_seqlens: torch.Tensor,
    total_seqlen: int,
    cp_chunk_len: int = 4096,
    max_seqlen: int | None = None,
    initial_state: torch.Tensor | None = None,
    state_indices: torch.Tensor | None = None,
    state_checkpoints: torch.Tensor | None = None,
    checkpoint_cu_starts: torch.Tensor | None = None,
    checkpoint_every_n_tokens: int = 0,
    *,
    _skip_check: bool = False,
    _device=None,
    _stream=None,
):
    """Run CP main prefill with precomputed T and fixed-up chunk states.

    Flat varlen input consumes flat Q/K/V/O/alpha tensors and varlen T/fixed-state
    workspaces. `state` is the public per-sequence final state in native
    `(DimV, DimK)` layout.
    """
    import cuda.bindings.driver as cuda_driver

    device = q.device if _device is None else _device
    needs_checkpointing = checkpoint_every_n_tokens > 0
    if not _skip_check:
        if q.ndim != 3:
            raise RuntimeError(
                f"q must have shape (total_seqlen, num_q_heads, D), got {tuple(q.shape)}"
            )
        if k.ndim != 3 or v.ndim != 3 or o.ndim != 3:
            raise RuntimeError(
                "k, v, and o must have shape (total_seqlen, num_heads, D), "
                f"got k={tuple(k.shape)}, v={tuple(v.shape)}, o={tuple(o.shape)}"
            )
        if (
            k.shape[0] != q.shape[0]
            or v.shape[0] != q.shape[0]
            or o.shape[0] != q.shape[0]
        ):
            raise RuntimeError("q, k, v, and o must have the same total_seqlen")
        if (
            k.shape[2] != q.shape[2]
            or v.shape[2] != q.shape[2]
            or o.shape[2] != q.shape[2]
        ):
            raise RuntimeError("q, k, v, and o must have the same D")
        if alpha.ndim != 2 or alpha.shape[0] != q.shape[0]:
            raise RuntimeError(
                f"alpha must have shape (total_seqlen, num_sab_heads), got {tuple(alpha.shape)}"
            )
        if total_seqlen != q.shape[0]:
            raise RuntimeError(
                f"total_seqlen must match q.shape[0], got {total_seqlen} and {q.shape[0]}"
            )
        if cp_chunk_len % 64 != 0:
            raise RuntimeError(
                f"cp_chunk_len must be a multiple of 64, got {cp_chunk_len}"
            )
        if checkpoint_every_n_tokens < 0 or checkpoint_every_n_tokens % 64 != 0:
            raise RuntimeError(
                "checkpoint_every_n_tokens must be a non-negative multiple of 64, "
                f"got {checkpoint_every_n_tokens}"
            )
        if needs_checkpointing and (
            state_checkpoints is None or checkpoint_cu_starts is None
        ):
            raise RuntimeError(
                "state_checkpoints and checkpoint_cu_starts are required when checkpointing is enabled"
            )
        if not is_integer_dtype(cu_seqlens.dtype):
            raise RuntimeError(
                f"cu_seqlens must have an integer dtype, got {cu_seqlens.dtype}"
            )
        if not cu_seqlens.is_contiguous():
            raise RuntimeError("cu_seqlens must be contiguous")
    num_seqs = cu_seqlens.shape[0] - 1
    if max_seqlen is None:
        raise RuntimeError("max_seqlen must be provided")
    if not _skip_check and max_seqlen <= 0:
        raise RuntimeError(f"max_seqlen must be positive, got {max_seqlen}")
    _, num_q_heads, d = q.shape
    num_k_heads = k.shape[1]
    num_v_heads = v.shape[1]
    num_sab_heads = max(num_q_heads, num_v_heads)
    total_t_blocks = workspace_num_chunks_host(cu_seqlens, 64, total_seqlen)
    total_cp_chunks = workspace_num_chunks_host(cu_seqlens, cp_chunk_len, total_seqlen)
    if not _skip_check:
        if o.shape[1] != num_sab_heads:
            raise RuntimeError(
                f"o heads must equal max(q heads, v heads)={num_sab_heads}, got {o.shape[1]}"
            )
        if alpha.shape[1] != num_sab_heads:
            raise RuntimeError(
                f"alpha heads must equal max(q heads, v heads)={num_sab_heads}, got {alpha.shape[1]}"
            )
        if not _FullyFusedDeltaRuleSm90.can_implement(
            num_q_heads, num_k_heads, num_v_heads, d, q.element_size()
        ):
            raise RuntimeError(
                "CPDeltaRulePrefillSm90 only supports head counts where q/v heads are positive multiples "
                f"of k heads, got q={num_q_heads}, k={num_k_heads}, v={num_v_heads}"
            )
        if t.shape != (total_t_blocks, num_sab_heads, 64, 64):
            raise RuntimeError(
                "t must have shape "
                f"{(total_t_blocks, num_sab_heads, 64, 64)}, got {tuple(t.shape)}"
            )
        expected_fixed_state_shape = (total_cp_chunks, num_sab_heads, d, d)
        expected_state_shape = (num_seqs, num_sab_heads, d, d)
        use_state_indices = state_indices is not None
        if fixed_state.shape != expected_fixed_state_shape or (
            state is not None
            and (
                (not use_state_indices and state.shape != expected_state_shape)
                or (
                    use_state_indices
                    and tuple(state.shape[1:]) != expected_state_shape[1:]
                )
            )
        ):
            raise RuntimeError(
                "fixed_state/state must have shapes "
                f"{expected_fixed_state_shape} and {expected_state_shape}, "
                f"got {tuple(fixed_state.shape)} and "
                f"{None if state is None else tuple(state.shape)}"
            )
        if initial_state is not None and (
            (not use_state_indices and initial_state.shape != expected_state_shape)
            or (
                use_state_indices
                and tuple(initial_state.shape[1:]) != expected_state_shape[1:]
            )
        ):
            raise RuntimeError(
                f"initial_state must have shape "
                f"{('[N_pool]' if use_state_indices else f'[{num_seqs}]')} + {expected_state_shape[1:]}, "
                f"got {tuple(initial_state.shape)}"
            )
        if use_state_indices and (
            not is_integer_dtype(state_indices.dtype)
            or state_indices.shape != (num_seqs,)
        ):
            raise RuntimeError(
                f"state_indices must have shape {(num_seqs,)} and an integer dtype"
            )
        if q.shape[-1] != 128:
            raise RuntimeError(
                f"CPDeltaRulePrefillSm90 only supports D=128, got {q.shape[-1]}"
            )
        if q.dtype not in (torch.float16, torch.bfloat16):
            raise RuntimeError(
                f"CPDeltaRulePrefillSm90 only supports fp16/bf16 inputs, got {q.dtype}"
            )
        if (
            k.dtype != q.dtype
            or v.dtype != q.dtype
            or o.dtype != q.dtype
            or t.dtype != q.dtype
        ):
            raise RuntimeError(
                "q/k/v/o/t dtypes must match, "
                f"got q={q.dtype}, k={k.dtype}, v={v.dtype}, o={o.dtype}, t={t.dtype}"
            )
        if alpha.dtype != torch.float32:
            raise RuntimeError(
                f"alpha must have dtype torch.float32, got {alpha.dtype}"
            )
        if initial_state is not None:
            state_dtype_to_cutlass(initial_state.dtype)
        if state is not None:
            state_dtype_to_cutlass(state.dtype)
        if needs_checkpointing:
            state_dtype_to_cutlass(state_checkpoints.dtype)
            if tuple(state_checkpoints.shape[1:]) != (num_sab_heads, d, d):
                raise RuntimeError(
                    "state_checkpoints must have shape "
                    f"[*, {num_sab_heads}, {d}, {d}], got {tuple(state_checkpoints.shape)}"
                )
            if not is_integer_dtype(
                checkpoint_cu_starts.dtype
            ) or checkpoint_cu_starts.shape != (num_seqs + 1,):
                raise RuntimeError(
                    f"checkpoint_cu_starts must have shape {(num_seqs + 1,)} and an integer dtype"
                )
        for name, tensor in (
            ("q", q),
            ("k", k),
            ("v", v),
            ("t", t),
            ("fixed_state", fixed_state),
            ("alpha", alpha),
            ("o", o),
            ("state_indices", state_indices),
            ("state_checkpoints", state_checkpoints),
            ("checkpoint_cu_starts", checkpoint_cu_starts),
        ):
            if tensor is None:
                continue
            if not tensor.is_contiguous():
                raise RuntimeError(f"{name} must be contiguous")
        for name, tensor in (("state", state), ("initial_state", initial_state)):
            if tensor is None:
                continue
            if not use_state_indices and not tensor.is_contiguous():
                raise RuntimeError(f"{name} must be contiguous")
    max_cp_chunks_per_seq = max_num_chunks_host(max_seqlen, cp_chunk_len)
    if total_cp_chunks == 0:
        return
    q_tma = q.as_strided(
        (total_seqlen, d, num_q_heads),
        (num_q_heads * d, 1, d),
    )
    k_tma = k.as_strided(
        (d, total_seqlen, num_k_heads),
        (1, num_k_heads * d, d),
    )
    v_tma = v.as_strided(
        (d, total_seqlen, num_v_heads),
        (1, num_v_heads * d, d),
    )
    o_tma = o.as_strided(
        (d, total_seqlen, num_sab_heads),
        (1, num_sab_heads * d, d),
    )
    t_tma = t.as_strided(
        (64, 64, num_sab_heads, total_t_blocks),
        (
            64,
            1,
            64 * 64,
            num_sab_heads * 64 * 64,
        ),
    )

    kernel_dtype = {
        torch.float16: cutlass.Float16,
        torch.bfloat16: cutlass.BFloat16,
    }[q.dtype]

    workspace_size = get_device_sm_count(device) * 128
    tensormaps_t = _get_cache_buf("gdn_cp_prefill_tensormaps", workspace_size, device)
    stream = (
        _stream
        if _stream is not None
        else cuda_driver.CUstream(torch.cuda.current_stream(device).cuda_stream)
    )

    needs_initial_state = initial_state is not None
    store_final_state = state is not None
    use_state_indices = state_indices is not None
    kernel = _get_prefill_kernel(
        kernel_dtype,
        needs_initial_state=needs_initial_state,
        store_final_state=store_final_state,
        initial_state_dtype=(
            initial_state.dtype if needs_initial_state else torch.float32
        ),
        state_dtype=state.dtype if store_final_state else torch.float32,
        checkpoint_state_dtype=(
            state_checkpoints.dtype if needs_checkpointing else torch.float32
        ),
        use_state_indices=use_state_indices,
        needs_checkpointing=needs_checkpointing,
        cu_seqlens_dtype=cu_seqlens.dtype,
        state_indices_dtype=state_indices.dtype if use_state_indices else None,
        checkpoint_cu_starts_dtype=(
            checkpoint_cu_starts.dtype if needs_checkpointing else None
        ),
        state_inner_strides=(
            tuple(state.stride()[1:])
            if use_state_indices and store_final_state
            else None
        ),
        initial_state_inner_strides=(
            tuple(initial_state.stride()[1:])
            if use_state_indices and needs_initial_state
            else None
        ),
    )
    state_arg = state if store_final_state else fixed_state
    compiled = get_cached_compile(kernel, _SM90_COMPILE_OPTIONS)
    if compiled is None:
        from_dlpack = lambda *args, **kwargs: cute.runtime.from_dlpack(
            *args, **{**kwargs, "enable_tvm_ffi": True}
        )
        initial_state_cute = (
            from_dlpack(initial_state, assumed_align=16).mark_layout_dynamic()
            if needs_initial_state
            else None
        )
        state_indices_cute = (
            from_dlpack(state_indices, assumed_align=4).mark_layout_dynamic()
            if use_state_indices
            else None
        )
        total_checkpoints = state_checkpoints.shape[0] if needs_checkpointing else 1
        state_checkpoints_cute = (
            from_dlpack(
                state_checkpoints.reshape(-1), assumed_align=16
            ).mark_layout_dynamic()
            if needs_checkpointing
            else None
        )
        checkpoint_cu_cute = (
            from_dlpack(checkpoint_cu_starts, assumed_align=8).mark_layout_dynamic()
            if needs_checkpointing
            else None
        )
        kernel_args = (
            from_dlpack(q_tma, assumed_align=16).mark_layout_dynamic(leading_dim=1),
            from_dlpack(k_tma, assumed_align=16).mark_layout_dynamic(leading_dim=0),
            from_dlpack(v_tma, assumed_align=16).mark_layout_dynamic(leading_dim=0),
            from_dlpack(t_tma, assumed_align=16).mark_layout_dynamic(leading_dim=1),
            from_dlpack(o_tma, assumed_align=16).mark_layout_dynamic(leading_dim=0),
            from_dlpack(alpha.reshape(-1), assumed_align=16).mark_layout_dynamic(),
            from_dlpack(state_arg, assumed_align=16).mark_layout_dynamic(),
            from_dlpack(
                fixed_state.reshape(-1), assumed_align=16
            ).mark_layout_dynamic(),
            initial_state_cute,
            state_indices_cute,
            state_checkpoints_cute,
            checkpoint_cu_cute,
            from_dlpack(tensormaps_t, assumed_align=128).mark_layout_dynamic(),
            from_dlpack(cu_seqlens, assumed_align=8).mark_layout_dynamic(),
            cutlass.Float32(scale),
            cutlass.Int32(num_q_heads),
            cutlass.Int32(num_k_heads),
            cutlass.Int32(num_v_heads),
            cutlass.Int32(num_sab_heads),
            cutlass.Int32(cp_chunk_len),
            cutlass.Int32(total_cp_chunks),
            cutlass.Int32(max_cp_chunks_per_seq),
            cutlass.Int32(num_seqs),
            cutlass.Int32(total_checkpoints),
            cutlass.Int32(checkpoint_every_n_tokens),
            stream,
        )
        compiled = cached_compile(
            kernel, *kernel_args, compile_options=_SM90_COMPILE_OPTIONS
        )
    compiled(
        q_tma,
        k_tma,
        v_tma,
        t_tma,
        o_tma,
        alpha.reshape(-1),
        state_arg,
        fixed_state.reshape(-1),
        initial_state if needs_initial_state else None,
        state_indices if use_state_indices else None,
        state_checkpoints.reshape(-1) if needs_checkpointing else None,
        checkpoint_cu_starts if needs_checkpointing else None,
        tensormaps_t,
        cu_seqlens,
        scale,
        num_q_heads,
        num_k_heads,
        num_v_heads,
        num_sab_heads,
        cp_chunk_len,
        total_cp_chunks,
        max_cp_chunks_per_seq,
        num_seqs,
        state_checkpoints.shape[0] if needs_checkpointing else 1,
        checkpoint_every_n_tokens,
        stream,
    )


def cp_delta_rule_dsl_sm90(
    o: torch.Tensor,
    state: torch.Tensor | None,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    alpha: torch.Tensor,
    beta: torch.Tensor,
    cu_seqlens: torch.Tensor,
    scale: float,
    *,
    initial_state: torch.Tensor | None = None,
    state_indices: torch.Tensor | None = None,
    state_checkpoints: torch.Tensor | None = None,
    checkpoint_cu_starts: torch.Tensor | None = None,
    checkpoint_every_n_tokens: int = 0,
    max_seqlen: int | None = None,
    cp_chunk_len: int | None = None,
    cp_chunk_len_granularity: int = CP_CHUNK_LEN_GRANULARITY,
):
    """Run the CP SM90 delta-rule prefill pipeline on flat varlen tensors.

    Q/K/V/alpha/beta/O/state follow the same public layout as the non-CP
    prefill path. Internal T, M, N, and fixed-state tensors use the varlen
    workspace layout.
    """
    import cuda.bindings.driver as cuda_driver

    device = q.device
    device_name = get_device_name(device)
    device_capability = get_compute_capability(device)
    num_sms = get_device_sm_count(device)
    stream = cuda_driver.CUstream(torch.cuda.current_stream(device).cuda_stream)

    total_seqlen = q.shape[0]
    num_seqs = cu_seqlens.shape[0] - 1
    if max_seqlen is None and num_seqs == 1:
        max_seqlen = total_seqlen
    if max_seqlen is None:
        raise RuntimeError("max_seqlen must be provided when num_seqs != 1")
    if max_seqlen <= 0:
        raise RuntimeError(f"max_seqlen must be positive, got {max_seqlen}")
    if cp_chunk_len is None:
        num_heads = max(q.shape[1], v.shape[1])
        cp_chunk_len = choose_cp_chunk_len_host(
            max_seqlen,
            num_heads,
            num_sms,
            chunk_len_granularity=cp_chunk_len_granularity,
            device_capability=device_capability,
            total_seqlen=total_seqlen,
            num_seqs=num_seqs,
            device_name=device_name,
        )
    if q.ndim != 3:
        raise RuntimeError(
            f"q must have shape (total_seqlen, num_q_heads, D), got {tuple(q.shape)}"
        )
    if k.ndim != 3 or v.ndim != 3 or o.ndim != 3:
        raise RuntimeError(
            "k, v, and o must have shape (total_seqlen, num_heads, D), "
            f"got k={tuple(k.shape)}, v={tuple(v.shape)}, o={tuple(o.shape)}"
        )
    if k.shape[0] != q.shape[0] or v.shape[0] != q.shape[0] or o.shape[0] != q.shape[0]:
        raise RuntimeError("q, k, v, and o must have the same total_seqlen")
    if k.shape[2] != q.shape[2] or v.shape[2] != q.shape[2] or o.shape[2] != q.shape[2]:
        raise RuntimeError("q, k, v, and o must have the same D")
    if alpha.ndim != 2 or alpha.shape[0] != q.shape[0]:
        raise RuntimeError(
            f"alpha must have shape (total_seqlen, num_sab_heads), got {tuple(alpha.shape)}"
        )
    if beta.ndim != 2 or beta.shape[0] != q.shape[0]:
        raise RuntimeError(
            f"beta must have shape (total_seqlen, num_sab_heads), got {tuple(beta.shape)}"
        )
    if cp_chunk_len % 64 != 0:
        raise RuntimeError(f"cp_chunk_len must be a multiple of 64, got {cp_chunk_len}")
    needs_checkpointing = checkpoint_every_n_tokens > 0
    if checkpoint_every_n_tokens < 0 or checkpoint_every_n_tokens % 64 != 0:
        raise RuntimeError(
            "checkpoint_every_n_tokens must be a non-negative multiple of 64, "
            f"got {checkpoint_every_n_tokens}"
        )
    if needs_checkpointing and (
        state_checkpoints is None or checkpoint_cu_starts is None
    ):
        raise RuntimeError(
            "state_checkpoints and checkpoint_cu_starts are required when checkpointing is enabled"
        )
    if not is_integer_dtype(cu_seqlens.dtype):
        raise RuntimeError(
            f"cu_seqlens must have an integer dtype, got {cu_seqlens.dtype}"
        )
    if not cu_seqlens.is_contiguous():
        raise RuntimeError("cu_seqlens must be contiguous")
    _, num_q_heads, d = q.shape
    num_k_heads = k.shape[1]
    num_v_heads = v.shape[1]
    num_sab_heads = max(num_q_heads, num_v_heads)
    if o.shape[1] != num_sab_heads:
        raise RuntimeError(
            f"o heads must equal max(q heads, v heads)={num_sab_heads}, got {o.shape[1]}"
        )
    if alpha.shape[1] != num_sab_heads:
        raise RuntimeError(
            f"alpha heads must equal max(q heads, v heads)={num_sab_heads}, got {alpha.shape[1]}"
        )
    if beta.shape[1] != num_sab_heads:
        raise RuntimeError(
            f"beta heads must equal max(q heads, v heads)={num_sab_heads}, got {beta.shape[1]}"
        )
    if not _FullyFusedDeltaRuleSm90.can_implement(
        num_q_heads, num_k_heads, num_v_heads, d, q.element_size()
    ):
        raise RuntimeError(
            "CPDeltaRuleSm90 only supports head counts where q/v heads are positive multiples "
            f"of k heads, got q={num_q_heads}, k={num_k_heads}, v={num_v_heads}"
        )
    expected_state_shape = (num_seqs, num_sab_heads, d, d)
    use_state_indices = state_indices is not None
    if state is not None and (
        (not use_state_indices and state.shape != expected_state_shape)
        or (use_state_indices and tuple(state.shape[1:]) != expected_state_shape[1:])
    ):
        raise RuntimeError(
            f"state must have shape "
            f"{('[N_pool]' if use_state_indices else f'[{num_seqs}]')} + {expected_state_shape[1:]}, "
            f"got {tuple(state.shape)}"
        )
    if initial_state is not None and (
        (not use_state_indices and initial_state.shape != expected_state_shape)
        or (
            use_state_indices
            and tuple(initial_state.shape[1:]) != expected_state_shape[1:]
        )
    ):
        raise RuntimeError(
            f"initial_state must have shape "
            f"{('[N_pool]' if use_state_indices else f'[{num_seqs}]')} + {expected_state_shape[1:]}, "
            f"got {tuple(initial_state.shape)}"
        )
    if use_state_indices and (
        not is_integer_dtype(state_indices.dtype) or state_indices.shape != (num_seqs,)
    ):
        raise RuntimeError(
            f"state_indices must have shape {(num_seqs,)} and an integer dtype"
        )
    if q.shape[-1] != 128:
        raise RuntimeError(f"CPDeltaRuleSm90 only supports D=128, got {q.shape[-1]}")
    if q.dtype not in (torch.float16, torch.bfloat16):
        raise RuntimeError(
            f"CPDeltaRuleSm90 only supports fp16/bf16 inputs, got {q.dtype}"
        )
    if k.dtype != q.dtype or v.dtype != q.dtype or o.dtype != q.dtype:
        raise RuntimeError(
            "q/k/v/o dtypes must match, "
            f"got q={q.dtype}, k={k.dtype}, v={v.dtype}, o={o.dtype}"
        )
    if alpha.dtype != torch.float32 or beta.dtype != torch.float32:
        raise RuntimeError(
            f"alpha/beta must have dtype torch.float32, got {alpha.dtype} and {beta.dtype}"
        )
    if initial_state is not None:
        state_dtype_to_cutlass(initial_state.dtype)
    if state is not None:
        state_dtype_to_cutlass(state.dtype)
    if needs_checkpointing:
        state_dtype_to_cutlass(state_checkpoints.dtype)
        if tuple(state_checkpoints.shape[1:]) != (num_sab_heads, d, d):
            raise RuntimeError(
                "state_checkpoints must have shape "
                f"[*, {num_sab_heads}, {d}, {d}], got {tuple(state_checkpoints.shape)}"
            )
        if not is_integer_dtype(
            checkpoint_cu_starts.dtype
        ) or checkpoint_cu_starts.shape != (num_seqs + 1,):
            raise RuntimeError(
                f"checkpoint_cu_starts must have shape {(num_seqs + 1,)} and an integer dtype"
            )
    for name, tensor in (
        ("q", q),
        ("k", k),
        ("v", v),
        ("alpha", alpha),
        ("beta", beta),
        ("o", o),
        ("state_indices", state_indices),
        ("state_checkpoints", state_checkpoints),
        ("checkpoint_cu_starts", checkpoint_cu_starts),
    ):
        if tensor is None:
            continue
        if not tensor.is_contiguous():
            raise RuntimeError(f"{name} must be contiguous")
    for name, tensor in (("state", state), ("initial_state", initial_state)):
        if tensor is None:
            continue
        if not use_state_indices and not tensor.is_contiguous():
            raise RuntimeError(f"{name} must be contiguous")

    t = cp_delta_rule_t_precompute_dsl_sm90(
        k,
        beta,
        cu_seqlens,
        total_seqlen,
        max_seqlen=max_seqlen,
        _skip_check=True,
        _device=device,
        _stream=stream,
    )
    local_transfer, local_state = cp_delta_rule_mn_precompute_dsl_sm90(
        k,
        v,
        t,
        alpha,
        cu_seqlens,
        total_seqlen,
        cp_chunk_len=cp_chunk_len,
        max_seqlen=max_seqlen,
        _skip_check=True,
        _device=device,
        _stream=stream,
    )
    fixed_state = cp_delta_rule_fixup_dsl_sm90(
        local_transfer,
        local_state,
        cu_seqlens,
        total_seqlen,
        cp_chunk_len=cp_chunk_len,
        initial_state=initial_state,
        state_indices=state_indices,
        _skip_check=True,
        _device=device,
        _stream=stream,
    )

    cp_delta_rule_prefill_dsl_sm90(
        o,
        state,
        q,
        k,
        v,
        t,
        fixed_state,
        alpha,
        scale,
        cu_seqlens,
        total_seqlen,
        cp_chunk_len=cp_chunk_len,
        max_seqlen=max_seqlen,
        initial_state=initial_state,
        state_indices=state_indices,
        state_checkpoints=state_checkpoints,
        checkpoint_cu_starts=checkpoint_cu_starts,
        checkpoint_every_n_tokens=checkpoint_every_n_tokens,
        _skip_check=True,
        _device=device,
        _stream=stream,
    )
'''},
    {"op": "create", "file": "fla-prefill/prefill_kernels/flashinfer_gdn/gdn_kernels/delta_rule_dsl/helpers.py", "content": r'''# Ported from flashinfer/gdn_kernels/delta_rule_dsl/helpers.py
#
# Verbatim except for package-relative import paths.
from dataclasses import dataclass

import torch
import cutlass
import cutlass.cute as cute
import cutlass._mlir.dialects.cute_nvgpu as _cute_nvgpu_ir
from cutlass.cute import core as cute_core
from cutlass.cute.atom import Trait, make_atom
from cutlass.cute.nvgpu import warp, warpgroup
from cutlass.cute.typing import Shape
from cutlass.cutlass_dsl import T
from cutlass._mlir.dialects import llvm


def round_down(a: int, b: int) -> int:
    return (a // b) * b


def state_dtype_to_cutlass(dtype: torch.dtype) -> type[cutlass.Numeric]:
    state_dtypes = {
        torch.float32: cutlass.Float32,
        torch.bfloat16: cutlass.BFloat16,
        torch.float16: cutlass.Float16,
        torch.float8_e4m3fn: cutlass.Float8E4M3FN,
        torch.float8_e5m2: cutlass.Float8E5M2,
    }
    if dtype not in state_dtypes:
        raise ValueError(
            f"Unsupported state dtype {dtype}, expected float32, bfloat16, "
            "float16, float8_e4m3fn, or float8_e5m2"
        )
    return state_dtypes[dtype]


@dataclass(frozen=True)
class WarpMmaTF32Op(warp.WarpMmaOp):
    shape_mnk: Shape

    def __post_init__(self) -> None:
        if self.shape_mnk != (16, 8, 8):
            raise ValueError(
                f"WarpMmaTF32Op only supports (16, 8, 8), got {self.shape_mnk}"
            )

    def _make_trait(self, *, loc=None, ip=None, **kwargs):
        shape_mnk = cute_core._pack_shape(self.shape_mnk, loc=loc, ip=ip)
        ty = _cute_nvgpu_ir.MmaAtomSM80Type.get(
            shape_mnk.type.attribute,
            cutlass.TFloat32.mlir_type,
            cutlass.TFloat32.mlir_type,
            cutlass.Float32.mlir_type,
        )
        return WarpMmaTF32Trait(make_atom(ty, loc=loc, ip=ip))

    def _verify_fragment_A(self, input, *, loc=None, ip=None):
        return True

    def _verify_fragment_B(self, input, *, loc=None, ip=None):
        return True


class WarpMmaTF32Trait(Trait):
    pass


class TF32:
    @staticmethod
    @cute.jit
    def round_to_tf32_f32(value: cutlass.Float32) -> cutlass.Float32:
        bits = llvm.inline_asm(
            T.i32(),
            [value.ir_value()],
            "cvt.rz.tf32.f32 $0, $1;",
            "=r,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
        )
        return cutlass.Float32(llvm.bitcast(T.f32(), bits))

    @staticmethod
    @cute.jit
    def convert_fp32_to_tf32_residual(tensor: cute.Tensor):
        residual = cute.make_rmem_tensor_like(tensor, cutlass.Float32)
        for i in cutlass.range_constexpr(cute.size(residual)):
            value = tensor[i]
            residual[i] = value - TF32.round_to_tf32_f32(value)
        return cute.recast_tensor(residual, cutlass.TFloat32)

    @staticmethod
    @cute.jit
    def convert_tf32_c_to_kpermuted_a(tCrC: cute.Tensor, tCrA: cute.Tensor):
        for i in cutlass.range(cute.size(tCrA), unroll_full=True):
            tCrA[i] = tCrC[i]
        for m in cutlass.range_constexpr(cute.size(tCrA, mode=[1])):
            for k in cutlass.range_constexpr(cute.size(tCrA, mode=[2])):
                tmp = tCrA[(1, 0), m, k]
                tCrA[(1, 0), m, k] = tCrA[(0, 1), m, k]
                tCrA[(0, 1), m, k] = tmp

    @staticmethod
    @cute.jit
    def load_tf32_kpermuted_b(
        tCrB: cute.Tensor,
        sB_NK: cute.Tensor,
        lane_idx: cutlass.Int32,
    ):
        sB_8x8 = cute.flat_divide(sB_NK, (8, 8))
        n = lane_idx // 4
        k = lane_idx - n * 4
        for iter_n in cutlass.range_constexpr(cute.size(tCrB, mode=[1])):
            for iter_k in cutlass.range_constexpr(cute.size(tCrB, mode=[2])):
                tCrB[0, iter_n, iter_k] = sB_8x8[n, k * 2, iter_n, iter_k]
                tCrB[1, iter_n, iter_k] = sB_8x8[n, k * 2 + 1, iter_n, iter_k]


@cute.jit
def select_tensor_10(t: cute.Tensor) -> cute.Tensor:
    """select_tensor<1,0>: swap first two modes of a 2-D tensor."""
    return cute.make_tensor(
        t.iterator.align(t.iterator.max_alignment),
        cute.make_layout(
            (t.layout.shape[1], t.layout.shape[0]) + t.layout.shape[2:],
            stride=(t.layout.stride[1], t.layout.stride[0]) + t.layout.stride[2:],
        ),
    )


@cute.jit
def smid():
    return cutlass.Int32(
        llvm.inline_asm(
            T.i32(),
            [],
            "mov.u32 $0, %smid;",
            "=r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
        )
    )


@cute.jit
def tensormap_replace_global_dim_1(
    tensormap_ptr: cute.Pointer,
    new_val: cutlass.Int32,
):
    ptr_i64 = tensormap_ptr.toint().ir_value()
    llvm.inline_asm(
        None,
        [ptr_i64, new_val.ir_value()],
        "tensormap.replace.tile.global_dim.global.b1024.b32 [$0], 1, $1;",
        "l,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
    )


@cute.jit
def load_tensor_as_c(
    sTensor: cute.Tensor,
    tiled_mma,
    thread_idx: cutlass.Int32,
    c_shape,
    src_dtype,
    is_src_n_major: bool,
    dst_dtype=None,
) -> cute.Tensor:
    if cutlass.const_expr(dst_dtype is None):
        dst_dtype = src_dtype
    if cutlass.const_expr(is_src_n_major):
        ldsm_atom = cute.make_copy_atom(
            warp.LdMatrix8x8x16bOp(transpose=False, num_matrices=4), src_dtype
        )
    else:
        ldsm_atom = cute.make_copy_atom(
            warp.LdMatrix8x8x16bOp(transpose=True, num_matrices=4), src_dtype
        )
    tiled_copy = cute.make_tiled_copy_C(ldsm_atom, tiled_mma)
    thr_copy = tiled_copy.get_slice(thread_idx)
    tCrSrc = cute.make_rmem_tensor(tiled_mma.partition_shape_C(c_shape), src_dtype)
    tCrSrc_cv = thr_copy.retile(tCrSrc)
    tCsC = thr_copy.partition_S(sTensor)
    cute.copy(tiled_copy, tCsC, tCrSrc_cv)
    if cutlass.const_expr(dst_dtype is src_dtype):
        return tCrSrc
    tCrC = cute.make_rmem_tensor_like(tCrSrc, dst_dtype)
    for i in cutlass.range(cute.size(tCrC), unroll_full=True):
        tCrC[i] = dst_dtype(tCrSrc[i])
    return tCrC


@cute.jit
def load_tensor_as_a(
    sTensor: cute.Tensor,
    tiled_mma,
    thread_idx: cutlass.Int32,
    a_shape,
    src_dtype,
    is_src_k_major: bool,
    dst_dtype=None,
) -> cute.Tensor:
    if cutlass.const_expr(dst_dtype is None):
        dst_dtype = src_dtype
    if cutlass.const_expr(is_src_k_major):
        ldsm_atom = cute.make_copy_atom(
            warp.LdMatrix8x8x16bOp(transpose=False, num_matrices=4), src_dtype
        )
    else:
        ldsm_atom = cute.make_copy_atom(
            warp.LdMatrix8x8x16bOp(transpose=True, num_matrices=4), src_dtype
        )
    tiled_copy = cute.make_tiled_copy_A(ldsm_atom, tiled_mma)
    thr_copy = tiled_copy.get_slice(thread_idx)
    tArSrc = cute.make_rmem_tensor(tiled_mma.partition_shape_A(a_shape), src_dtype)
    tArSrc_cv = thr_copy.retile(tArSrc)
    tAsA = thr_copy.partition_S(sTensor)
    cute.copy(tiled_copy, tAsA, tArSrc_cv)
    if cutlass.const_expr(dst_dtype is src_dtype):
        return tArSrc
    tArA = cute.make_rmem_tensor_like(tArSrc, dst_dtype)
    for i in cutlass.range(cute.size(tArA), unroll_full=True):
        tArA[i] = dst_dtype(tArSrc[i])
    return tArA


@cute.jit
def load_tensor_as_b(
    sTensor: cute.Tensor,
    tiled_mma,
    thread_idx: cutlass.Int32,
    b_shape,
    src_dtype,
    is_src_k_major: bool,
    dst_dtype=None,
) -> cute.Tensor:
    if cutlass.const_expr(dst_dtype is None):
        dst_dtype = src_dtype
    if cutlass.const_expr(is_src_k_major):
        ldsm_atom = cute.make_copy_atom(
            warp.LdMatrix8x8x16bOp(transpose=False, num_matrices=4), src_dtype
        )
    else:
        ldsm_atom = cute.make_copy_atom(
            warp.LdMatrix8x8x16bOp(transpose=True, num_matrices=4), src_dtype
        )
    tiled_copy = cute.make_tiled_copy_B(ldsm_atom, tiled_mma)
    thr_copy = tiled_copy.get_slice(thread_idx)
    tBrSrc = cute.make_rmem_tensor(tiled_mma.partition_shape_B(b_shape), src_dtype)
    tBrSrc_cv = thr_copy.retile(tBrSrc)
    tBsB = thr_copy.partition_S(sTensor)
    cute.copy(tiled_copy, tBsB, tBrSrc_cv)
    if cutlass.const_expr(dst_dtype is src_dtype):
        return tBrSrc
    tBrB = cute.make_rmem_tensor_like(tBrSrc, dst_dtype)
    for i in cutlass.range(cute.size(tBrB), unroll_full=True):
        tBrB[i] = dst_dtype(tBrSrc[i])
    return tBrB


class SM80:
    @staticmethod
    @cute.jit
    def convert_c_layout_to_a_layout(c_layout, tiled_mma):
        c_frag_atom_size = cute.size(c_layout, mode=[0])
        a_frag_atom_size = cute.size(tiled_mma.tv_layout_A, mode=[1])
        ratio = a_frag_atom_size // c_frag_atom_size
        if cutlass.const_expr(ratio == 1):
            return c_layout

        divided = cute.logical_divide(c_layout, (None, None, ratio))
        frag_layout = cute.flatten(
            cute.make_layout(
                (divided.shape[0], divided.shape[2][0]),
                stride=(divided.stride[0], divided.stride[2][0]),
            )
        )
        return cute.make_layout(
            (frag_layout.shape, divided.shape[1], divided.shape[2][1]),
            stride=(
                frag_layout.stride,
                divided.stride[1],
                divided.stride[2][1],
            ),
        )

    @staticmethod
    @cute.jit
    def make_acc_into_op(acc: cute.Tensor, tiled_mma, dtype) -> cute.Tensor:
        operand = cute.make_fragment_like(
            SM80.convert_c_layout_to_a_layout(acc.layout, tiled_mma),
            dtype,
        )
        operand_as_acc = cute.make_tensor(operand.iterator, acc.layout)
        operand_as_acc.store(acc.load().to(dtype))
        return operand


class SM90:
    @staticmethod
    @cute.jit
    def wgmma_gemm(
        tiled_mma,
        C: cute.Tensor,
        A: cute.Tensor,
        B: cute.Tensor,
        accumulate: bool,
    ):
        for k_block_idx in cutlass.range(cute.size(A, mode=[2]), unroll_full=True):
            tiled_mma.set(
                warpgroup.Field.ACCUMULATE,
                accumulate or k_block_idx != 0,
            )
            cute.gemm(
                tiled_mma,
                C,
                A[None, None, k_block_idx],
                B[None, None, k_block_idx],
                C,
            )

    @staticmethod
    @cute.jit
    def wgmma_gemm_zero_acc(
        tiled_mma,
        C: cute.Tensor,
        A: cute.Tensor,
        B: cute.Tensor,
    ):
        SM90.wgmma_gemm(tiled_mma, C, A, B, False)

    @staticmethod
    @cute.jit
    def _warpgroup_fence_reg_f32(reg: cutlass.Float32) -> cutlass.Float32:
        return cutlass.Float32(
            llvm.inline_asm(
                T.f32(),
                [reg.ir_value()],
                "",
                "=f,0",
                has_side_effects=True,
                is_align_stack=False,
                asm_dialect=llvm.AsmDialect.AD_ATT,
            )
        )

    @staticmethod
    @cute.jit
    def _warpgroup_fence_reg_u32(reg: cutlass.Uint32) -> cutlass.Uint32:
        return cutlass.Uint32(
            llvm.inline_asm(
                T.i32(),
                [reg.ir_value()],
                "",
                "=r,0",
                has_side_effects=True,
                is_align_stack=False,
                asm_dialect=llvm.AsmDialect.AD_ATT,
            )
        )

    @staticmethod
    @cute.jit
    def warpgroup_fence_operand(frg: cute.Tensor):
        if cutlass.const_expr(frg.element_type is cutlass.Float32):
            f32_frg = cute.recast_tensor(frg, cutlass.Float32)
            for i in cutlass.range(cute.size(f32_frg), unroll_full=True):
                f32_frg[i] = SM90._warpgroup_fence_reg_f32(f32_frg[i])
        else:
            u32_frg = cute.recast_tensor(frg, cutlass.Uint32)
            for i in cutlass.range(cute.size(u32_frg), unroll_full=True):
                u32_frg[i] = SM90._warpgroup_fence_reg_u32(u32_frg[i])

    @staticmethod
    @cute.jit
    def convert_c_layout_to_a_layout(c_layout, operand_layout):
        return cute.make_layout(
            (
                operand_layout,
                c_layout.shape[1],
                (
                    c_layout.shape[2],
                    cute.size(c_layout, mode=[0]) // cute.size(operand_layout),
                ),
            ),
            stride=(
                c_layout.stride[0],
                c_layout.stride[1],
                (
                    c_layout.stride[2],
                    cute.size(operand_layout, mode=[2]) * c_layout.stride[0][2],
                ),
            ),
        )

    @staticmethod
    @cute.jit
    def make_acc_into_op(acc: cute.Tensor, tiled_mma, dtype) -> cute.Tensor:
        operand = cute.make_rmem_tensor_like(
            SM90.convert_c_layout_to_a_layout(
                acc.layout,
                tiled_mma.tv_layout_A.shape[1],
            ),
            dtype,
        )
        operand_as_acc = cute.make_tensor(operand.iterator, acc.layout)
        operand_as_acc.store(acc.load().to(dtype))
        return operand
'''},
    {"op": "create", "file": "fla-prefill/prefill_kernels/flashinfer_gdn/gdn_kernels/delta_rule_dsl/schedule.py", "content": r'''# Ported from flashinfer/gdn_kernels/delta_rule_dsl/schedule.py
#
# Verbatim except for package-relative import paths.
from dataclasses import dataclass
from typing import Any

import cutlass
import cutlass.cute as cute


@dataclass
class WorkDesc:
    # coord
    seq_idx: cutlass.Int32
    private_q_head_idx: cutlass.Int32
    private_v_head_idx: cutlass.Int32
    tok_offset: Any

    # shape
    seq_len: cutlass.Int32

    # update by mainloop
    tile_idx: cutlass.Int32

    def is_valid(self, num_seqs: cutlass.Int32):
        return self.seq_idx >= cutlass.Int32(0) and self.seq_idx < num_seqs

    def q_head_idx(self):
        return self.private_q_head_idx

    @staticmethod
    @cute.jit
    def is_gva(num_q_heads: cutlass.Int32, num_v_heads: cutlass.Int32):
        return num_v_heads > num_q_heads

    @cute.jit
    def k_head_idx(self, num_q_heads: cutlass.Int32, num_v_heads: cutlass.Int32):
        k_head_idx = self.private_v_head_idx
        if WorkDesc.is_gva(num_q_heads, num_v_heads):
            k_head_idx = self.private_q_head_idx
        return k_head_idx

    def v_head_idx(self):
        return self.private_v_head_idx

    @cute.jit
    def o_head_idx(self, num_q_heads: cutlass.Int32, num_v_heads: cutlass.Int32):
        o_head_idx = self.private_q_head_idx
        if WorkDesc.is_gva(num_q_heads, num_v_heads):
            o_head_idx = self.private_v_head_idx
        return o_head_idx
'''},
    {"op": "create", "file": "fla-prefill/prefill_kernels/flashinfer_gdn/gdn_kernels/delta_rule_dsl/varlen_helper.py", "content": r'''# Ported from flashinfer/gdn_kernels/delta_rule_dsl/varlen_helper.py
#
# Verbatim except for package-relative import paths.
import math

import torch
import cutlass
import cutlass.cute as cute


BLK = 64
CP_CHUNK_LEN_GRANULARITY = 512
CP_DEFAULT_SHORT_FIXUP_TO_PREFILL_WORKLOAD_RATIO_NUMERATOR = 1
CP_DEFAULT_SHORT_FIXUP_TO_PREFILL_WORKLOAD_RATIO_DENOMINATOR = 1
CP_SM120_SHORT_FIXUP_TO_PREFILL_WORKLOAD_RATIO_NUMERATOR = 1
CP_SM120_SHORT_FIXUP_TO_PREFILL_WORKLOAD_RATIO_DENOMINATOR = 2
CP_SM120_SHORT_HEURISTIC_MAX_HEADS = 16
CP_SM100_PARALLELISM_THRESHOLD_DENOMINATOR = 4
CP_HBM_PARALLELISM_THRESHOLD_NUMERATOR = 1
CP_HBM_PARALLELISM_THRESHOLD_DENOMINATOR = 2
CP_GDDR_PARALLELISM_THRESHOLD_NUMERATOR = 1
CP_GDDR_PARALLELISM_THRESHOLD_DENOMINATOR = 3


_INTEGER_DTYPES = (
    torch.int32,
    torch.int64,
)


def is_integer_dtype(dtype: torch.dtype) -> bool:
    return dtype in _INTEGER_DTYPES


def integer_dtype_to_cutlass(dtype: torch.dtype) -> type[cutlass.Numeric]:
    try:
        return {
            torch.int32: cutlass.Int32,
            torch.int64: cutlass.Int64,
        }[dtype]
    except KeyError as err:
        raise RuntimeError(f"expected an integer dtype, got {dtype}") from err


def _ceil_div(a, b):
    return (a + b - 1) // b


def _round_up(a, b):
    return _ceil_div(a, b) * b


def chunk_bound_host(num_items: int, total: int, chunk_size: int) -> int:
    if chunk_size <= 0:
        raise RuntimeError(f"chunk_size must be positive, got {chunk_size}")
    m = min(num_items, total)
    return m + (total - m) // chunk_size


def workspace_num_chunks_host(
    cu_seqlens: torch.Tensor, chunk_size: int, total_seqlen: int
) -> int:
    if cu_seqlens.ndim != 1:
        raise RuntimeError(f"cu_seqlens must be 1D, got {tuple(cu_seqlens.shape)}")
    num_seqs = cu_seqlens.numel() - 1
    return chunk_bound_host(num_seqs, total_seqlen, chunk_size)


def max_num_chunks_host(max_seqlen: int, chunk_size: int) -> int:
    return (max_seqlen + chunk_size - 1) // chunk_size


def is_gddr_device_host(device_name: str) -> bool:
    """Best-effort device-class check for host-side CP dispatch.

    Unknown datacenter names default to the HBM threshold. Consumer/workstation
    names default to the GDDR threshold.
    """
    lowered = device_name.lower()
    gddr_markers = ("geforce", "rtx", "workstation")
    return any(marker in lowered for marker in gddr_markers)


def cp_parallelism_threshold_host(device_name: str) -> tuple[int, int]:
    if is_gddr_device_host(device_name):
        return (
            CP_GDDR_PARALLELISM_THRESHOLD_NUMERATOR,
            CP_GDDR_PARALLELISM_THRESHOLD_DENOMINATOR,
        )
    return (
        CP_HBM_PARALLELISM_THRESHOLD_NUMERATOR,
        CP_HBM_PARALLELISM_THRESHOLD_DENOMINATOR,
    )


def cp_short_workload_ratio_host(
    device_capability: tuple[int, int] | None = None,
    num_heads: int | None = None,
) -> tuple[int, int] | None:
    if device_capability is not None and device_capability[0] == 12:
        if num_heads is None or num_heads > CP_SM120_SHORT_HEURISTIC_MAX_HEADS:
            return None
        return (
            CP_SM120_SHORT_FIXUP_TO_PREFILL_WORKLOAD_RATIO_NUMERATOR,
            CP_SM120_SHORT_FIXUP_TO_PREFILL_WORKLOAD_RATIO_DENOMINATOR,
        )
    return (
        CP_DEFAULT_SHORT_FIXUP_TO_PREFILL_WORKLOAD_RATIO_NUMERATOR,
        CP_DEFAULT_SHORT_FIXUP_TO_PREFILL_WORKLOAD_RATIO_DENOMINATOR,
    )


def should_use_cp_host(
    num_parallel_work: int,
    num_sms: int,
    device_name: str,
    device_capability: tuple[int, int] | None = None,
) -> bool:
    """Return whether a public wrapper should dispatch to the CP path.

    `num_parallel_work` is the non-CP kernel parallelism, typically batch times
    output/state heads. CP is selected only when that parallelism is strictly
    below the card-specific threshold.
    """
    if device_capability is not None and device_capability[0] == 10:
        return num_parallel_work * CP_SM100_PARALLELISM_THRESHOLD_DENOMINATOR < num_sms

    threshold_num, threshold_den = cp_parallelism_threshold_host(device_name)
    return num_parallel_work * threshold_den < num_sms * threshold_num


def choose_cp_chunk_len_host(
    max_seqlen: int,
    num_heads: int,
    num_sms: int,
    chunk_len_granularity: int = CP_CHUNK_LEN_GRANULARITY,
    device_capability: tuple[int, int] | None = None,
    total_seqlen: int | None = None,
    num_seqs: int = 1,
    device_name: str = "",
) -> int:
    """Choose a CP chunk length for the CP workspace kernels.

    MN precompute launches one CTA per sequence chunk and state head. Pick the
    smallest granularity-aligned chunk length whose safely bounded CTA count is
    at most one wave.
    """
    assert chunk_len_granularity % 64 == 0
    if total_seqlen is None:
        total_seqlen = max_seqlen

    # Short sequences are dominated by the fixup recurrence and
    # prefill recurrence. Balance S / C * F against C / BLK * P, with tunable
    # F/P measured from fixed-iteration profiles.
    # S / C: Number of chunks per sequence
    # C / BLK: Number of prefill iterations per chunk
    # F: Fixup recurrence cost per iteration
    # P: Prefill recurrence cost per iteration
    # Then S / C * F = C / BLK * P => C = sqrt(S * BLK * F / P)
    ratio = cp_short_workload_ratio_host(device_capability, num_heads)
    if ratio is not None:
        ratio_num, ratio_den = ratio
        threshold_num, threshold_den = cp_parallelism_threshold_host(device_name)

        approx_ctas = _ceil_div(total_seqlen, chunk_len_granularity) * num_heads
        if approx_ctas * threshold_den < num_sms * threshold_num:
            square = _ceil_div(max_seqlen * BLK * ratio_num, ratio_den)
            balanced_chunk_len = math.isqrt(square)
            if balanced_chunk_len * balanced_chunk_len < square:
                balanced_chunk_len += 1
            return max(BLK, _round_up(balanced_chunk_len, BLK))

    # Target one wave of MN CTAs. Account for the known longest sequence, then
    # safely bound the chunks contributed by all remaining uneven sequences.
    target_chunks = max(1, num_sms // num_heads)
    remaining_seqlen = max(0, total_seqlen - max_seqlen)
    remaining_seqs = max(0, num_seqs - 1)

    def chunk_bound_for_len(chunk_len: int) -> int:
        return _ceil_div(max_seqlen, chunk_len) + chunk_bound_host(
            remaining_seqs, remaining_seqlen, chunk_len
        )

    lo = 1
    hi = max(1, _ceil_div(max_seqlen, chunk_len_granularity))
    while lo < hi:
        mid = (lo + hi) // 2
        if chunk_bound_for_len(mid * chunk_len_granularity) <= target_chunks:
            hi = mid
        else:
            lo = mid + 1
    return lo * chunk_len_granularity


@cute.jit
def chunk_bound(seq_idx: cutlass.Int32, total, chunk_size) -> cutlass.Int32:
    m = seq_idx
    if total < m:
        m = cutlass.Int32(total)
    return cutlass.Int32(m + (total - m) // chunk_size)


@cute.jit
def chunks_for_len(seq_len: cutlass.Int32, chunk_size) -> cutlass.Int32:
    chunk_size_value = chunk_size
    if cutlass.const_expr(isinstance(chunk_size, cute.FastDivmodDivisorV2)):
        chunk_size_value = chunk_size.divisor
    return (seq_len + chunk_size_value - cutlass.Int32(1)) // chunk_size


@cute.jit
def logical_chunk_to_work_desc(
    cu_seqlens: cute.Tensor,
    logical_chunk_idx: cutlass.Int32,
    chunk_size: cutlass.Int32,
    num_seqs: cutlass.Int32,
):
    seq_idx = cutlass.Int32(0)
    chunk_idx_in_seq = logical_chunk_idx
    running = cutlass.Int32(0)
    for candidate_seq in cutlass.range(num_seqs, unroll=1):
        seq_start = cu_seqlens[candidate_seq]
        seq_len = cutlass.Int32(
            cu_seqlens[candidate_seq + cutlass.Int32(1)] - seq_start
        )
        seq_chunks = chunks_for_len(seq_len, chunk_size)
        next_running = running + seq_chunks
        if logical_chunk_idx >= running and logical_chunk_idx < next_running:
            seq_idx = candidate_seq
            chunk_idx_in_seq = logical_chunk_idx - running
        running = next_running
    return seq_idx, chunk_idx_in_seq


@cute.jit
def varlen_chunk_idx(
    seq_idx: cutlass.Int32,
    tok_idx_start,
    chunk_idx_in_seq: cutlass.Int32,
    chunk_size,
) -> cutlass.Int32:
    return chunk_bound(seq_idx, tok_idx_start, chunk_size) + chunk_idx_in_seq


@cute.jit
def varlen_chunk_valid_len(
    seq_len: cutlass.Int32,
    chunk_idx_in_seq: cutlass.Int32,
    chunk_size: cutlass.Int32,
) -> cutlass.Int32:
    remaining = seq_len - chunk_idx_in_seq * chunk_size
    if remaining > chunk_size:
        remaining = chunk_size
    return remaining
'''},
    {"op": "create", "file": "fla-prefill/prefill_kernels/flashinfer_gdn/utils.py", "content": r'''# Ported from flashinfer/utils.py (the functions the GDN prefill path uses)
#
# Verbatim except for package-relative import paths.
import functools
from typing import Dict, List, Tuple

import torch

_cache_buf: Dict[Tuple[str, torch.device], torch.Tensor] = {}
_cache_buf_retired: List[torch.Tensor] = []


def _get_cache_buf(
    name: str, num_bytes: int, device: torch.device, zero_init: bool = False
) -> torch.Tensor:
    """Return the process-wide ``name`` scratch buffer, grown to ``num_bytes``."""
    key = (name, device)
    buf = _cache_buf.get(key)
    if buf is None or buf.size(0) < num_bytes:
        if buf is not None:
            _cache_buf_retired.append(buf)
        if zero_init:
            buf = torch.zeros(num_bytes, dtype=torch.uint8, device=device)
        else:
            buf = torch.empty(num_bytes, dtype=torch.uint8, device=device)
        _cache_buf[key] = buf
    return buf


@functools.cache
def get_device_properties(device: torch.device):
    return torch.cuda.get_device_properties(device)


@functools.cache
def get_compute_capability(device: torch.device) -> Tuple[int, int]:
    if device.type != "cuda":
        raise ValueError("device must be a cuda device")
    properties = get_device_properties(device)
    return properties.major, properties.minor


@functools.cache
def get_device_sm_count(device: torch.device) -> int:
    return get_device_properties(device).multi_processor_count


@functools.cache
def get_device_name(device: torch.device) -> str:
    return get_device_properties(device).name
'''},
    {"op": "create", "file": "fla-prefill/prefill_kernels/flashinfer_gdn/api_logging.py", "content": r'''# Stand-in for flashinfer/api_logging.py: with logging off (FLASHINFER_LOGLEVEL=0,
# the default) upstream's decorator returns the function unchanged.


def flashinfer_api(func=None, *, trace=None):
    if func is None:
        return lambda f: f
    return func
'''},
    {"op": "create", "file": "fla-prefill/prefill_kernels/flashinfer_gdn/fi_trace/__init__.py", "content": r''''''},
    {"op": "create", "file": "fla-prefill/prefill_kernels/flashinfer_gdn/fi_trace/templates/__init__.py", "content": r''''''},
    {"op": "create", "file": "fla-prefill/prefill_kernels/flashinfer_gdn/fi_trace/templates/gdn.py", "content": r'''# Stand-in for flashinfer/trace/templates/gdn.py (API tracing metadata, unused here).
gdn_prefill_trace = None
'''},
    {"op": "create", "file": "fla-prefill/prefill_kernels/flashinfer_gdn/cute_dsl/__init__.py", "content": r''''''},
    {"op": "create", "file": "fla-prefill/prefill_kernels/flashinfer_gdn/__init__.py", "content": r'''# FlashInfer's GDN prefill (sm90 path), ported as a package.
from .gdn_prefill import chunk_gated_delta_rule  # noqa: F401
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
