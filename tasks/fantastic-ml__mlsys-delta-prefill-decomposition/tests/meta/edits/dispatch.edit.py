"""dispatch: per-batch dispatcher over the reference kernels (rule fit on the development shapes)"""

OPS = [
    {"op": "replace", "file": "fla-prefill/prefill_kernels/__init__.py", "start_line": 1, "end_line": 68, "content": r'''"""Prefill kernels for chunked delta-rule attention: GDN and KDA.

dispatch: a per-batch dispatcher over the reference kernels.  Each operator
runs one of the reference kernels, chosen by the batch's total token count T;
the thresholds and the kernel for each range are fit on the development shapes
(the rule with the highest development speedup, among the kernels that pass
the correctness rule on the development shapes of the batch class they serve).

  GDN: Kachua's GDN prefill kernel for T <= 512; FlashQLA for 512 < T <= 978; FlashInfer's GDN prefill above 978.
  KDA: FLA fused recurrent kernels for T <= 30; FlashKDA for 30 < T <= 512; above 512, FLA chunk kernels for H8 and FlashKDA for H64/H96.

The benchmark calls gdn_prefill(q, k, v, state, A_log, a, dt_bias, b,
cu_seqlens, scale) and kda_prefill(q, k, v, state, A_log, g, dt_bias, b,
cu_seqlens, scale); both return (output, new_state) with the state in k-last
layout.  See the starter for the full operator definitions.
"""
import torch

from fla.ops.kda import chunk_kda

from .kachua_gdn import launch_gdn
from .flashqla import chunk_gated_delta_rule_fwd
from .flashqla.ops.gated_delta_rule.qla_chunk import CHUNK_SIZE, build_cp_context
from .gdn_gate import gdn_gate
from .flashinfer_gdn import chunk_gated_delta_rule as flashinfer_chunk_gated_delta_rule
from .fused_recurrent_kda import fused_recurrent_kda
from . import flashkda

KDA_LOWER_BOUND = -5.0
# upper ends (inclusive) of the token-count ranges of the GDN rule
GDN_T = (512, 978)
# upper ends (inclusive) of the token-count ranges of the KDA rule
KDA_T = (30, 512)


@torch.no_grad()
def _gdn_kachua(q, k, v, state, A_log, a, dt_bias, b, cu_seqlens, scale):
    T, N = q.shape[0], cu_seqlens.shape[0] - 1
    output = torch.empty((T, 8, 128), dtype=torch.bfloat16, device=q.device)
    new_state = torch.empty((N, 8, 128, 128), dtype=torch.float32, device=q.device)
    launch_gdn(q, k, v, state, A_log, a, dt_bias, b, cu_seqlens, scale, output, new_state)
    return output, new_state


@torch.no_grad()
def _gdn_flashqla(q, k, v, state, A_log, a, dt_bias, b, cu_seqlens, scale):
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
def _gdn_flashinfer(q, k, v, state, A_log, a, dt_bias, b, cu_seqlens, scale):
    g, beta = gdn_gate(a, b, A_log, dt_bias, exp=True)
    o, s = flashinfer_chunk_gated_delta_rule(q, k, v, g, beta, scale=scale, initial_state=state,
                                  output_final_state=True, cu_seqlens=cu_seqlens)
    return o, s


@torch.no_grad()
def _kda_fused_recurrent(q, k, v, state, A_log, g, dt_bias, b, cu_seqlens, scale):
    o, s = fused_recurrent_kda(
        q.unsqueeze(0), k.unsqueeze(0), v.unsqueeze(0), g.unsqueeze(0), b.unsqueeze(0),
        A_log=A_log, dt_bias=dt_bias.reshape(-1), scale=scale, initial_state=state,
        output_final_state=True, use_qk_l2norm_in_kernel=True, use_gate_in_kernel=True,
        use_beta_sigmoid_in_kernel=True, lower_bound=KDA_LOWER_BOUND, state_v_first=True,
        cu_seqlens=cu_seqlens)
    return o.squeeze(0), s


@torch.no_grad()
def _kda_flashkda(q, k, v, state, A_log, g, dt_bias, b, cu_seqlens, scale):
    T, H, V = v.shape
    N = cu_seqlens.shape[0] - 1
    out = torch.empty((1, T, H, V), dtype=torch.bfloat16, device=q.device)
    new_state = torch.empty((N, H, V, q.shape[-1]), dtype=torch.float32, device=q.device)
    flashkda.fwd(q.unsqueeze(0), k.unsqueeze(0), v.unsqueeze(0), g.unsqueeze(0), b.unsqueeze(0), scale,
                 out, A_log, dt_bias, KDA_LOWER_BOUND, initial_state=state, final_state=new_state,
                 cu_seqlens=cu_seqlens)
    return out.squeeze(0), new_state


@torch.no_grad()
def _kda_fla_chunk(q, k, v, state, A_log, g, dt_bias, b, cu_seqlens, scale):
    o, s = chunk_kda(
        q.unsqueeze(0), k.unsqueeze(0), v.unsqueeze(0), g.unsqueeze(0), b.unsqueeze(0),
        scale=scale, initial_state=state, output_final_state=True,
        use_qk_l2norm_in_kernel=True, use_gate_in_kernel=True, use_beta_sigmoid_in_kernel=True,
        safe_gate=True, lower_bound=KDA_LOWER_BOUND, A_log=A_log, dt_bias=dt_bias.reshape(-1),
        state_v_first=True, cu_seqlens=cu_seqlens)
    return o.squeeze(0), s


@torch.no_grad()
def gdn_prefill(q, k, v, state, A_log, a, dt_bias, b, cu_seqlens, scale):
    T = q.shape[0]
    if T <= GDN_T[0]:
        return _gdn_kachua(q, k, v, state, A_log, a, dt_bias, b, cu_seqlens, scale)
    if T <= GDN_T[1]:
        return _gdn_flashqla(q, k, v, state, A_log, a, dt_bias, b, cu_seqlens, scale)
    return _gdn_flashinfer(q, k, v, state, A_log, a, dt_bias, b, cu_seqlens, scale)


@torch.no_grad()
def kda_prefill(q, k, v, state, A_log, g, dt_bias, b, cu_seqlens, scale):
    T = q.shape[0]
    if T <= KDA_T[0]:
        return _kda_fused_recurrent(q, k, v, state, A_log, g, dt_bias, b, cu_seqlens, scale)
    if T <= KDA_T[1]:
        return _kda_flashkda(q, k, v, state, A_log, g, dt_bias, b, cu_seqlens, scale)
    if q.shape[1] in (64, 96):
        return _kda_flashkda(q, k, v, state, A_log, g, dt_bias, b, cu_seqlens, scale)
    return _kda_fla_chunk(q, k, v, state, A_log, g, dt_bias, b, cu_seqlens, scale)
'''},
    {"op": "create", "file": "fla-prefill/prefill_kernels/kachua_gdn.py", "content": r'''# Ported from gdn_prefill_qk4_v8_d128_k_last/solution/triton/kernel.py
#
# Verbatim except for package-relative import paths.
"""Triton v2 GDN prefill kernel — chunkwise matmul + Neumann inverse.

Each sequence is split into fixed-size chunks. Within a chunk:
    S_j = g_j S_{j-1} (I - beta_j k_j k_j^T) + beta_j v_j k_j^T
  =>  S_out = G_c * (S_in (I - U K^T) + V_hat R^T)
    where G_c = prod_j g_j and (I + N)^{-1} is computed via Neumann doubling
    since N is strictly lower-triangular and nilpotent (N^C = 0).

Key knobs layered on top of the algorithm:
- Tensor-core `tl.dot`: TF32 for the Neumann solve (Blackwell); bf16 for
  single-shot K=128 contractions.
- Adaptive BV (V tile) and CHUNK sized per (num_seqs, avg_seq_len).
- `maxnreg = 128` caps register pressure to keep two warps resident per SM.
- log2 / exp2 gate cumsum using the SFU path.
- `_safe_dot_bf16` inline-asm wrapper dodges a Blackwell
  TritonGPUHoistTMEMAlloc compiler bug.

State layout in memory is kept in external k-last form [V, K].
"""

from __future__ import annotations

import math

import torch
import triton
import triton.language as tl
from tvm_ffi import register_global_func as register_func

NUM_Q_HEADS: int = 4
NUM_K_HEADS: int = 4
NUM_V_HEADS: int = 8
HEAD_DIM: int = 128
GVA_RATIO: int = NUM_V_HEADS // NUM_Q_HEADS


def _bucket_seq_len(max_len: int) -> int:
    if max_len <= 64:
        return 0
    if max_len <= 256:
        return 1
    if max_len <= 1024:
        return 2
    return 3


def _bucket_num_seqs(num_seqs: int) -> int:
    if num_seqs <= 1:
        return 0
    if num_seqs <= 3:
        return 1
    if num_seqs <= 15:
        return 2
    return 3

@register_func("flashinfer.kernel")
def launch_gdn(q, k, v, state, A_log, a, dt_bias, b, cu_seqlens, scale, output, new_state):
    q = torch.from_dlpack(q)
    k = torch.from_dlpack(k)
    v = torch.from_dlpack(v)
    state_tensor = torch.from_dlpack(state) if state is not None else None
    A_log = torch.from_dlpack(A_log)
    a = torch.from_dlpack(a)
    dt_bias = torch.from_dlpack(dt_bias)
    b = torch.from_dlpack(b)
    cu_seqlens = torch.from_dlpack(cu_seqlens)

    num_seqs = int(cu_seqlens.numel() - 1)
    if scale is None or scale == 0.0:
        scale = 1.0 / math.sqrt(HEAD_DIM)

    if output is None:
        output_tensor = torch.empty(
            (q.shape[0], NUM_V_HEADS, HEAD_DIM),
            dtype=torch.bfloat16,
            device=q.device,
        )
    else:
        output_tensor = torch.from_dlpack(output)

    if new_state is None:
        new_state_tensor = torch.empty(
            (num_seqs, NUM_V_HEADS, HEAD_DIM, HEAD_DIM),
            dtype=torch.float32,
            device=q.device,
        )
    else:
        new_state_tensor = torch.from_dlpack(new_state)

    if state_tensor is None:
        state_tensor = torch.zeros_like(new_state_tensor)

    total_tokens = int(q.shape[0])
    avg_seq_len = max(1, (total_tokens + max(1, num_seqs) - 1) // max(1, num_seqs))

    # Use avg_seq_len as dispatch proxy to avoid a .item() GPU sync per launch
    # (workloads with mixed seq lengths are rare; avg is close enough).
    max_seq_len_proxy = avg_seq_len
    seq_bucket = _bucket_seq_len(max_seq_len_proxy)
    seqs_bucket = _bucket_num_seqs(num_seqs)

    # Adaptive BV based on grid size (B200 has 148 SMs, want ≥1 wave):
    if num_seqs >= 16:
        bv = 16 if num_seqs <= 48 else 32
    elif num_seqs >= 4:
        bv = 16 if avg_seq_len >= 300 else 32
    elif num_seqs >= 2:
        bv = 16
    else:
        bv = 8
    n_v_tiles = HEAD_DIM // bv

    # Adaptive CHUNK: use CHUNK=32 for longer sequences with few seqs;
    # use CHUNK=16 for multi-seq batches with more parallelism;
    # the latter uses smaller gram matrices.
    chunk = 32 if (
        (num_seqs <= 2 and avg_seq_len >= 512)
        or (num_seqs == 3 and avg_seq_len >= 700)
    ) else 16
    use_flat_wy = (
        (num_seqs >= 16 and total_tokens >= 8192 and avg_seq_len >= 128)
        or (10 <= num_seqs < 16 and total_tokens >= 3000)
    )
    use_split_wy = (
        (num_seqs == 1 and avg_seq_len >= 1024)
        or (num_seqs == 2 and avg_seq_len >= 231)
        or (num_seqs == 3 and avg_seq_len >= 221)
        or (4 <= num_seqs < 16 and (avg_seq_len >= 240 or total_tokens >= 800))
    ) and not use_flat_wy

    if use_split_wy:
        max_chunks = max(1, (total_tokens + chunk - 1) // chunk)
        use_precompute_u = num_seqs <= 2
        if use_precompute_u:
            wy_nil = torch.empty((1,), dtype=torch.float32, device=q.device)
            wy_u = torch.empty(
                (num_seqs, NUM_V_HEADS, max_chunks, chunk, HEAD_DIM),
                dtype=torch.bfloat16,
                device=q.device,
            )
        else:
            wy_nil = torch.empty(
                (num_seqs, NUM_V_HEADS, max_chunks, chunk, chunk),
                dtype=torch.float32,
                device=q.device,
            )
            wy_u = torch.empty((1,), dtype=torch.float32, device=q.device)
        wy_w = torch.empty(
            (num_seqs, NUM_V_HEADS, max_chunks, chunk, HEAD_DIM),
            dtype=torch.bfloat16,
            device=q.device,
        )
        wy_g = torch.empty(
            (num_seqs, NUM_V_HEADS, max_chunks, chunk),
            dtype=torch.float32,
            device=q.device,
        )
        wy_bg = torch.empty_like(wy_g)
        wy_gc = torch.empty(
            (num_seqs, NUM_V_HEADS, max_chunks),
            dtype=torch.float32,
            device=q.device,
        )
        wy_qk = torch.empty(
            (num_seqs, NUM_V_HEADS, max_chunks, chunk, chunk),
            dtype=torch.bfloat16,
            device=q.device,
        )
        split_num_warps = 4 if num_seqs == 1 else 2

        pre_grid = (num_seqs, NUM_V_HEADS, max_chunks)
        gdn_prefill_wy_prepass[pre_grid](
            q, k, v, A_log, a, dt_bias, b, cu_seqlens,
            wy_nil, wy_w, wy_u, wy_g, wy_bg, wy_gc, wy_qk,
            K=HEAD_DIM, NUM_V_HEADS=NUM_V_HEADS, NUM_K_HEADS=NUM_K_HEADS,
            GVA_RATIO=GVA_RATIO, CHUNK=chunk, MAX_CHUNKS=max_chunks,
            PRECOMPUTE_U=use_precompute_u,
            num_warps=split_num_warps, num_stages=3,
        )

        grid = (num_seqs, NUM_V_HEADS * n_v_tiles)
        gdn_prefill_kernel_split_wy[grid](
            q, k, v, state_tensor, cu_seqlens,
            wy_nil, wy_w, wy_u, wy_g, wy_bg, wy_gc, wy_qk,
            output_tensor, new_state_tensor, scale,
            K=HEAD_DIM, V_DIM=HEAD_DIM,
            NUM_V_HEADS=NUM_V_HEADS, NUM_K_HEADS=NUM_K_HEADS, GVA_RATIO=GVA_RATIO,
            CHUNK=chunk, BV=bv, N_V_TILES=n_v_tiles, MAX_CHUNKS=max_chunks,
            PRECOMPUTE_U=use_precompute_u,
            num_warps=split_num_warps, num_stages=3,
        )
        return output_tensor, new_state_tensor

    if use_flat_wy:
        max_records = max(1, (total_tokens + chunk - 1) // chunk + num_seqs)
        wy_nil = torch.empty(
            (max_records, NUM_V_HEADS, chunk, chunk),
            dtype=torch.float32,
            device=q.device,
        )
        wy_w = torch.empty(
            (max_records, NUM_V_HEADS, chunk, HEAD_DIM),
            dtype=torch.bfloat16,
            device=q.device,
        )
        wy_g = torch.empty(
            (max_records, NUM_V_HEADS, chunk),
            dtype=torch.float32,
            device=q.device,
        )
        wy_bg = torch.empty_like(wy_g)
        wy_gc = torch.empty((max_records, NUM_V_HEADS), dtype=torch.float32, device=q.device)
        wy_qk = torch.empty(
            (max_records, NUM_V_HEADS, chunk, chunk),
            dtype=torch.bfloat16,
            device=q.device,
        )
        flat_record_base = torch.empty((num_seqs,), dtype=torch.int32, device=q.device)

        if num_seqs >= 16:
            pre_grid = (max_records, NUM_K_HEADS)
            gdn_prefill_many_wy_prepass_flat_gva2[pre_grid](
                q, k, A_log, a, dt_bias, b, cu_seqlens,
                flat_record_base, wy_nil, wy_w, wy_g, wy_bg, wy_gc, wy_qk,
                K=HEAD_DIM, NUM_V_HEADS=NUM_V_HEADS, NUM_K_HEADS=NUM_K_HEADS,
                GVA_RATIO=GVA_RATIO, CHUNK=chunk, NUM_SEQS=num_seqs,
                STORE_RECORD_BASE=True,
                num_warps=2, num_stages=3,
            )
        else:
            pre_grid = (max_records, NUM_V_HEADS)
            gdn_prefill_many_wy_prepass_flat[pre_grid](
                q, k, A_log, a, dt_bias, b, cu_seqlens,
                flat_record_base, wy_nil, wy_w, wy_g, wy_bg, wy_gc, wy_qk,
                K=HEAD_DIM, NUM_V_HEADS=NUM_V_HEADS, NUM_K_HEADS=NUM_K_HEADS,
                GVA_RATIO=GVA_RATIO, CHUNK=chunk, NUM_SEQS=num_seqs,
                STORE_RECORD_BASE=False,
                num_warps=2, num_stages=3,
            )

        grid = (num_seqs, NUM_V_HEADS * n_v_tiles)
        gdn_prefill_many_split_wy_flat[grid](
            q, k, v, state_tensor, cu_seqlens,
            flat_record_base, wy_nil, wy_w, wy_g, wy_bg, wy_gc, wy_qk,
            output_tensor, new_state_tensor, scale,
            K=HEAD_DIM, V_DIM=HEAD_DIM,
            NUM_V_HEADS=NUM_V_HEADS, NUM_K_HEADS=NUM_K_HEADS, GVA_RATIO=GVA_RATIO,
            CHUNK=chunk, BV=bv, N_V_TILES=n_v_tiles, NUM_SEQS=num_seqs,
            USE_RECORD_BASE=num_seqs >= 16,
            num_warps=2, num_stages=3,
        )
        return output_tensor, new_state_tensor

    grid = (num_seqs, NUM_V_HEADS * n_v_tiles)
    gdn_prefill_kernel_v2[grid](
        q, k, v, state_tensor, A_log, a, dt_bias, b, cu_seqlens,
        output_tensor, new_state_tensor, scale, seq_bucket, seqs_bucket,
        K=HEAD_DIM, V_DIM=HEAD_DIM,
        NUM_V_HEADS=NUM_V_HEADS, NUM_K_HEADS=NUM_K_HEADS, GVA_RATIO=GVA_RATIO,
        CHUNK=chunk, BV=bv, N_V_TILES=n_v_tiles,
    )
    return output_tensor, new_state_tensor


# ---------------------------------------------------------------------------
# v2 chunkwise matmul-based kernel (adaptive C=16/32)
#
# Exact algebra for one chunk of C tokens, state kept in [V, K]:
#   G_j = prod_{i<=j} g_i, G_c = G_{C-1}
#   (I + N) X = beta * (V / G - K @ S_in^T)   where N[j,i] = beta_j*(k_j·k_i) for i<j
# Then:
#   O    = scale * G * (Q @ S_in^T + tril(Q @ K^T) @ X)
#   S_out = G_c * (S_in + X^T @ K)
#
# N is strictly-lower with zero diagonal and C-step nilpotent, so
#   (I + N)^{-1} = (I - N)(I + N^2)(I + N^4)... terms until power >= C.
# This is applied by `_apply_unit_lower_inverse`.
# ---------------------------------------------------------------------------


@triton.jit
def _dot_f32(a, b):
    # TF32 dot products with float32 accumulation in the triangular solve.
    #
    # Wrapped with inline-asm mov.f32 as a workaround for a Triton Blackwell
    # code-gen bug (TritonGPUHoistTMEMAlloc) that fuses dot with downstream
    # adds incorrectly on Blackwell.
    out = tl.dot(a, b, input_precision="tf32", out_dtype=tl.float32)
    return tl.inline_asm_elementwise(
        asm="mov.f32 $0, $1;",
        constraints="=r,r",
        args=[out],
        dtype=tl.float32,
        is_pure=True,
        pack=1,
    )


@triton.jit
def _safe_dot_bf16(a, b):
    """bf16 tensor-core matmul with Blackwell safe-dot workaround."""
    out = tl.dot(a, b, out_dtype=tl.float32)
    return tl.inline_asm_elementwise(
        asm="mov.f32 $0, $1;",
        constraints="=r,r",
        args=[out],
        dtype=tl.float32,
        is_pure=True,
        pack=1,
    )


@triton.jit
def _sigmoid_exp2(x):
    """Sigmoid through exp2 so gate math stays on the cheaper base-2 SFU path."""
    return 1.0 / (1.0 + tl.exp2(-x * 1.4426950408889634))


@triton.jit
def _dot_f16(a, b):
    """fp16 tensor-core matmul for bounded fallback triangular solves."""
    out = tl.dot(a.to(tl.float16), b.to(tl.float16), out_dtype=tl.float32)
    return tl.inline_asm_elementwise(
        asm="mov.f32 $0, $1;",
        constraints="=r,r",
        args=[out],
        dtype=tl.float32,
        is_pure=True,
        pack=1,
    )


@triton.jit
def _apply_unit_lower_inverse_fp16(nil, rhs, BV: tl.constexpr, CHUNK: tl.constexpr):
    sol = rhs - _dot_f16(nil, rhs)
    power = _dot_f16(nil, nil)
    if CHUNK >= 4:
        sol = sol + _dot_f16(power, sol)
        power = _dot_f16(power, power)
    if CHUNK >= 8:
        sol = sol + _dot_f16(power, sol)
        power = _dot_f16(power, power)
    if CHUNK >= 16:
        sol = sol + _dot_f16(power, sol)
        power = _dot_f16(power, power)
    if CHUNK >= 32:
        sol = sol + _dot_f16(power, sol)
    return sol


@triton.jit
def _apply_unit_lower_inverse(nil, rhs, BV: tl.constexpr, CHUNK: tl.constexpr):
    """Apply (I + N)^{-1} via doubling: (I+N)^{-1}=(I-N)(I+N^2)(I+N^4)...

    Uses TF32 tensor cores for the [C,C]×[C,C] and [C,C]×[C,BV] matmuls.
    The solve updates the solution with successive squared powers of N.
    The remaining K=128 contractions use BF16 operands in the main kernel.




    """
    sol = rhs - _dot_f32(nil, rhs)
    power = _dot_f32(nil, nil)
    if CHUNK >= 4:
        sol = sol + _dot_f32(power, sol)
        power = _dot_f32(power, power)
    if CHUNK >= 8:
        sol = sol + _dot_f32(power, sol)
        power = _dot_f32(power, power)
    if CHUNK >= 16:
        sol = sol + _dot_f32(power, sol)
        power = _dot_f32(power, power)
    if CHUNK >= 32:
        sol = sol + _dot_f32(power, sol)
    return sol


@triton.jit
def gdn_prefill_wy_prepass(
    q_ptr, k_ptr, v_ptr, A_log_ptr, a_ptr, dt_bias_ptr, b_ptr, cu_seqlens_ptr,
    wy_nil_ptr, wy_w_ptr, wy_u_ptr, wy_g_ptr, wy_bg_ptr, wy_gc_ptr, wy_qk_ptr,
    K: tl.constexpr, NUM_V_HEADS: tl.constexpr, NUM_K_HEADS: tl.constexpr,
    GVA_RATIO: tl.constexpr, CHUNK: tl.constexpr, MAX_CHUNKS: tl.constexpr,
    PRECOMPUTE_U: tl.constexpr,
):
    """Precompute chunk-local WY data shared by every V tile."""
    pid_seq = tl.program_id(0)
    pid_h = tl.program_id(1)
    pid_chunk = tl.program_id(2)
    qk_head = pid_h // GVA_RATIO

    seq_start = tl.load(cu_seqlens_ptr + pid_seq).to(tl.int32)
    seq_end = tl.load(cu_seqlens_ptr + pid_seq + 1).to(tl.int32)
    chunk_start = seq_start + pid_chunk * CHUNK
    if chunk_start >= seq_end:
        return

    rows = tl.arange(0, CHUNK)
    cols = tl.arange(0, CHUNK)
    o_k = tl.arange(0, K)
    tok = chunk_start + rows
    active = tok < seq_end
    lower = rows[:, None] > cols[None, :]
    lower_eq = rows[:, None] >= cols[None, :]

    A_log_val = tl.load(A_log_ptr + pid_h).to(tl.float32)
    dt_bias_val = tl.load(dt_bias_ptr + pid_h).to(tl.float32)
    neg_exp_A_log2e = -tl.exp(A_log_val) * 1.4426950408889634

    gate_idx = tok * NUM_V_HEADS + pid_h
    a_vals = tl.load(a_ptr + gate_idx, mask=active, other=0.0).to(tl.float32)
    b_vals = tl.load(b_ptr + gate_idx, mask=active, other=0.0).to(tl.float32)

    x = a_vals + dt_bias_val
    x_log2e = x * 1.4426950408889634
    sp_x = tl.where(x > 20.0, x, tl.log2(1.0 + tl.exp2(x_log2e)) * 0.6931471805599453)
    log2_g = tl.where(active, neg_exp_A_log2e * sp_x, 0.0)
    beta_chunk = tl.where(active, tl.sigmoid(b_vals), 0.0)

    log2_G = tl.cumsum(log2_g, axis=0)
    G = tl.exp2(log2_G)
    Gc = tl.sum(G * (rows == (CHUNK - 1)).to(tl.float32), axis=0)
    G_safe = tl.maximum(G, 1e-30)
    bg = beta_chunk / G_safe

    qk_ptrs = tok[:, None] * (NUM_K_HEADS * K) + qk_head * K + o_k[None, :]
    K_tile_bf = tl.load(k_ptr + qk_ptrs, mask=active[:, None], other=0.0)
    Q_tile_bf = tl.load(q_ptr + qk_ptrs, mask=active[:, None], other=0.0)
    K_tile_bf_T = tl.trans(K_tile_bf)

    gram_kk = _safe_dot_bf16(K_tile_bf, K_tile_bf_T)
    nil = tl.where(lower, gram_kk * beta_chunk[:, None], 0.0)
    eye = (rows[:, None] == cols[None, :]).to(tl.float32)
    a_inv = _apply_unit_lower_inverse(nil, eye, BV=CHUNK, CHUNK=CHUNK)
    weighted_k = beta_chunk[:, None] * K_tile_bf.to(tl.float32)
    w_tile = _dot_f32(a_inv, weighted_k)
    if PRECOMPUTE_U:
        v_ptrs = tok[:, None] * (NUM_V_HEADS * K) + pid_h * K + o_k[None, :]
        V_tile = tl.load(v_ptr + v_ptrs, mask=active[:, None], other=0.0).to(tl.float32)
        u_tile = _dot_f32(a_inv, bg[:, None] * V_tile)
    gram_qk = _safe_dot_bf16(Q_tile_bf, K_tile_bf_T)
    qk_lower = tl.where(lower_eq, gram_qk, 0.0)

    chunk_base = (pid_seq * NUM_V_HEADS + pid_h) * MAX_CHUNKS + pid_chunk
    a_base = chunk_base * CHUNK * CHUNK
    w_base = chunk_base * CHUNK * K
    vec_base = chunk_base * CHUNK

    tl.store(wy_w_ptr + w_base + rows[:, None] * K + o_k[None, :], w_tile.to(tl.bfloat16))
    if PRECOMPUTE_U:
        tl.store(wy_u_ptr + w_base + rows[:, None] * K + o_k[None, :], u_tile.to(tl.bfloat16))
    else:
        tl.store(wy_nil_ptr + a_base + rows[:, None] * CHUNK + cols[None, :], a_inv)
    tl.store(wy_g_ptr + vec_base + rows, G)
    tl.store(wy_bg_ptr + vec_base + rows, bg)
    tl.store(wy_gc_ptr + chunk_base, Gc)
    tl.store(wy_qk_ptr + a_base + rows[:, None] * CHUNK + cols[None, :], qk_lower.to(tl.bfloat16))


@triton.jit
def gdn_prefill_kernel_split_wy(
    q_ptr, k_ptr, v_ptr, state_ptr, cu_seqlens_ptr,
    wy_nil_ptr, wy_w_ptr, wy_u_ptr, wy_g_ptr, wy_bg_ptr, wy_gc_ptr, wy_qk_ptr,
    out_ptr, new_state_ptr, scale,
    K: tl.constexpr, V_DIM: tl.constexpr,
    NUM_V_HEADS: tl.constexpr, NUM_K_HEADS: tl.constexpr, GVA_RATIO: tl.constexpr,
    CHUNK: tl.constexpr, BV: tl.constexpr, N_V_TILES: tl.constexpr,
    MAX_CHUNKS: tl.constexpr, PRECOMPUTE_U: tl.constexpr,
):
    """Use precomputed WY data, keeping state/output tiled along V."""
    pid_seq = tl.program_id(0)
    pid_hv = tl.program_id(1)
    pid_h = pid_hv // N_V_TILES
    pid_v = pid_hv % N_V_TILES
    qk_head = pid_h // GVA_RATIO

    seq_start = tl.load(cu_seqlens_ptr + pid_seq).to(tl.int32)
    seq_end = tl.load(cu_seqlens_ptr + pid_seq + 1).to(tl.int32)
    o_k = tl.arange(0, K)
    o_v = tl.arange(0, BV)
    rows = tl.arange(0, CHUNK)
    cols = tl.arange(0, CHUNK)
    lower_eq = rows[:, None] >= cols[None, :]
    v_start = pid_v * BV

    s_base = state_ptr + (pid_seq * NUM_V_HEADS + pid_h) * V_DIM * K + v_start * K
    ns_base = new_state_ptr + (pid_seq * NUM_V_HEADS + pid_h) * V_DIM * K + v_start * K
    s_ptrs = s_base + o_v[:, None] * K + o_k[None, :]
    ns_ptrs = ns_base + o_v[:, None] * K + o_k[None, :]
    state_tile = tl.load(s_ptrs).to(tl.float32)

    if seq_end <= seq_start:
        tl.store(ns_ptrs, state_tile)
        return

    for chunk_start in tl.range(seq_start, seq_end, CHUNK):
        tok = chunk_start + rows
        active = tok < seq_end
        chunk_id = (chunk_start - seq_start) // CHUNK
        chunk_base = (pid_seq * NUM_V_HEADS + pid_h) * MAX_CHUNKS + chunk_id
        a_base = chunk_base * CHUNK * CHUNK
        w_base = chunk_base * CHUNK * K
        vec_base = chunk_base * CHUNK

        w_tile = tl.load(wy_w_ptr + w_base + rows[:, None] * K + o_k[None, :])
        if PRECOMPUTE_U:
            u_tile = tl.load(wy_u_ptr + w_base + rows[:, None] * K + v_start + o_v[None, :])
        else:
            a_inv = tl.load(wy_nil_ptr + a_base + rows[:, None] * CHUNK + cols[None, :])
            beta_over_g = tl.load(wy_bg_ptr + vec_base + rows)
        G = tl.load(wy_g_ptr + vec_base + rows)
        Gc = tl.load(wy_gc_ptr + chunk_base)
        qk_lower = tl.load(wy_qk_ptr + a_base + rows[:, None] * CHUNK + cols[None, :])
        qk_lower = tl.where(lower_eq, qk_lower, 0.0)

        qk_ptrs = tok[:, None] * (NUM_K_HEADS * K) + qk_head * K + o_k[None, :]
        K_tile_bf = tl.load(k_ptr + qk_ptrs, mask=active[:, None], other=0.0)
        Q_tile_bf = tl.load(q_ptr + qk_ptrs, mask=active[:, None], other=0.0)

        state_tile_bf_T = tl.trans(state_tile.to(tl.bfloat16))
        if not PRECOMPUTE_U:
            v_ptrs = tok[:, None] * (NUM_V_HEADS * V_DIM) + pid_h * V_DIM + v_start + o_v[None, :]
            V_tile = tl.load(v_ptr + v_ptrs, mask=active[:, None], other=0.0).to(tl.float32)
            u_rhs = beta_over_g[:, None] * V_tile
            u_tile = _dot_f32(a_inv, u_rhs)
        w_state = _safe_dot_bf16(w_tile, state_tile_bf_T)
        x_chunk = u_tile - w_state
        x_chunk = tl.where(active[:, None], x_chunk, 0.0)

        state_q = _safe_dot_bf16(Q_tile_bf, state_tile_bf_T)
        x_chunk_bf = x_chunk.to(tl.bfloat16)
        qk_contrib = _safe_dot_bf16(qk_lower, x_chunk_bf)
        out_tile = scale * G[:, None] * (state_q + qk_contrib)
        out_ptrs = tok[:, None] * (NUM_V_HEADS * V_DIM) + pid_h * V_DIM + v_start + o_v[None, :]
        tl.store(out_ptr + out_ptrs, out_tile.to(tl.bfloat16), mask=active[:, None])

        state_tile = Gc * (state_tile + _safe_dot_bf16(tl.trans(x_chunk_bf), K_tile_bf))

    tl.store(ns_ptrs, state_tile)


@triton.jit
def _flat_chunk_to_seq(cu_seqlens_ptr, record_id, NUM_SEQS: tl.constexpr, CHUNK: tl.constexpr):
    running = tl.full((), 0, tl.int32)
    pid_seq = tl.full((), 0, tl.int32)
    pid_chunk = tl.full((), 0, tl.int32)
    found = tl.full((), 0, tl.int32)

    for seq in tl.range(0, NUM_SEQS):
        seq_start = tl.load(cu_seqlens_ptr + seq).to(tl.int32)
        seq_end = tl.load(cu_seqlens_ptr + seq + 1).to(tl.int32)
        n_chunks = tl.cdiv(tl.maximum(seq_end - seq_start, 0), CHUNK)
        hit = (record_id >= running) & (record_id < running + n_chunks) & (found == 0)
        pid_seq = tl.where(hit, seq, pid_seq)
        pid_chunk = tl.where(hit, record_id - running, pid_chunk)
        found = tl.where(hit, 1, found)
        running += n_chunks

    return found, pid_seq, pid_chunk


@triton.jit
def _chunk_prefix_before(cu_seqlens_ptr, pid_seq, NUM_SEQS: tl.constexpr, CHUNK: tl.constexpr):
    prefix = tl.full((), 0, tl.int32)

    for seq in tl.range(0, NUM_SEQS):
        seq_start = tl.load(cu_seqlens_ptr + seq).to(tl.int32)
        seq_end = tl.load(cu_seqlens_ptr + seq + 1).to(tl.int32)
        n_chunks = tl.cdiv(tl.maximum(seq_end - seq_start, 0), CHUNK)
        prefix += tl.where(seq < pid_seq, n_chunks, 0)

    return prefix


@triton.jit
def gdn_prefill_many_wy_prepass_flat(
    q_ptr, k_ptr, A_log_ptr, a_ptr, dt_bias_ptr, b_ptr, cu_seqlens_ptr,
    record_base_ptr, wy_nil_ptr, wy_w_ptr, wy_g_ptr, wy_bg_ptr, wy_gc_ptr, wy_qk_ptr,
    K: tl.constexpr, NUM_V_HEADS: tl.constexpr, NUM_K_HEADS: tl.constexpr,
    GVA_RATIO: tl.constexpr, CHUNK: tl.constexpr, NUM_SEQS: tl.constexpr,
    STORE_RECORD_BASE: tl.constexpr,
):
    """Flat many-sequence WY prepass without a separate record-map launch."""
    record_id = tl.program_id(0)
    pid_h = tl.program_id(1)
    qk_head = pid_h // GVA_RATIO

    valid, pid_seq, pid_chunk = _flat_chunk_to_seq(
        cu_seqlens_ptr,
        record_id,
        NUM_SEQS=NUM_SEQS,
        CHUNK=CHUNK,
    )
    if valid == 0:
        return

    seq_start = tl.load(cu_seqlens_ptr + pid_seq).to(tl.int32)
    seq_end = tl.load(cu_seqlens_ptr + pid_seq + 1).to(tl.int32)
    chunk_start = seq_start + pid_chunk * CHUNK
    if STORE_RECORD_BASE:
        tl.store(
            record_base_ptr + pid_seq,
            record_id,
            mask=(pid_chunk == 0) & (pid_h == 0),
        )
    if chunk_start >= seq_end:
        return

    rows = tl.arange(0, CHUNK)
    cols = tl.arange(0, CHUNK)
    o_k = tl.arange(0, K)
    tok = chunk_start + rows
    active = tok < seq_end
    lower = rows[:, None] > cols[None, :]
    lower_eq = rows[:, None] >= cols[None, :]

    A_log_val = tl.load(A_log_ptr + pid_h).to(tl.float32)
    dt_bias_val = tl.load(dt_bias_ptr + pid_h).to(tl.float32)
    neg_exp_A_log2e = -tl.exp(A_log_val) * 1.4426950408889634

    gate_idx = tok * NUM_V_HEADS + pid_h
    a_vals = tl.load(a_ptr + gate_idx, mask=active, other=0.0).to(tl.float32)
    b_vals = tl.load(b_ptr + gate_idx, mask=active, other=0.0).to(tl.float32)

    x = a_vals + dt_bias_val
    x_log2e = x * 1.4426950408889634
    sp_x = tl.where(x > 20.0, x, tl.log2(1.0 + tl.exp2(x_log2e)) * 0.6931471805599453)
    log2_g = tl.where(active, neg_exp_A_log2e * sp_x, 0.0)
    beta_chunk = tl.where(active, tl.sigmoid(b_vals), 0.0)

    log2_G = tl.cumsum(log2_g, axis=0)
    G = tl.exp2(log2_G)
    Gc = tl.sum(G * (rows == (CHUNK - 1)).to(tl.float32), axis=0)
    G_safe = tl.maximum(G, 1e-30)
    bg = beta_chunk / G_safe

    qk_ptrs = tok[:, None] * (NUM_K_HEADS * K) + qk_head * K + o_k[None, :]
    K_tile_bf = tl.load(k_ptr + qk_ptrs, mask=active[:, None], other=0.0)
    Q_tile_bf = tl.load(q_ptr + qk_ptrs, mask=active[:, None], other=0.0)
    K_tile_bf_T = tl.trans(K_tile_bf)

    gram_kk = _safe_dot_bf16(K_tile_bf, K_tile_bf_T)
    nil = tl.where(lower, gram_kk * beta_chunk[:, None], 0.0)
    eye = (rows[:, None] == cols[None, :]).to(tl.float32)
    a_inv = _apply_unit_lower_inverse(nil, eye, BV=CHUNK, CHUNK=CHUNK)
    weighted_k = beta_chunk[:, None] * K_tile_bf.to(tl.float32)
    w_tile = _dot_f32(a_inv, weighted_k)
    gram_qk = _safe_dot_bf16(Q_tile_bf, K_tile_bf_T)
    qk_lower = tl.where(lower_eq, gram_qk, 0.0)

    chunk_base = record_id * NUM_V_HEADS + pid_h
    a_base = chunk_base * CHUNK * CHUNK
    w_base = chunk_base * CHUNK * K
    vec_base = chunk_base * CHUNK

    tl.store(wy_nil_ptr + a_base + rows[:, None] * CHUNK + cols[None, :], a_inv)
    tl.store(wy_w_ptr + w_base + rows[:, None] * K + o_k[None, :], w_tile.to(tl.bfloat16))
    tl.store(wy_g_ptr + vec_base + rows, G)
    tl.store(wy_bg_ptr + vec_base + rows, bg)
    tl.store(wy_gc_ptr + chunk_base, Gc)
    tl.store(wy_qk_ptr + a_base + rows[:, None] * CHUNK + cols[None, :], qk_lower.to(tl.bfloat16))


@triton.jit
def _store_many_wy_flat_head(
    pid_h, record_id, tok, active, rows, cols, o_k, lower, lower_eq,
    gram_kk, gram_qk, K_tile_bf,
    A_log_ptr, a_ptr, dt_bias_ptr, b_ptr,
    wy_nil_ptr, wy_w_ptr, wy_g_ptr, wy_bg_ptr, wy_gc_ptr, wy_qk_ptr,
    K: tl.constexpr, NUM_V_HEADS: tl.constexpr, CHUNK: tl.constexpr,
):
    A_log_val = tl.load(A_log_ptr + pid_h).to(tl.float32)
    dt_bias_val = tl.load(dt_bias_ptr + pid_h).to(tl.float32)
    neg_exp_A_log2e = -tl.exp(A_log_val) * 1.4426950408889634

    gate_idx = tok * NUM_V_HEADS + pid_h
    a_vals = tl.load(a_ptr + gate_idx, mask=active, other=0.0).to(tl.float32)
    b_vals = tl.load(b_ptr + gate_idx, mask=active, other=0.0).to(tl.float32)

    x = a_vals + dt_bias_val
    x_log2e = x * 1.4426950408889634
    sp_x = tl.where(x > 20.0, x, tl.log2(1.0 + tl.exp2(x_log2e)) * 0.6931471805599453)
    log2_g = tl.where(active, neg_exp_A_log2e * sp_x, 0.0)
    beta_chunk = tl.where(active, tl.sigmoid(b_vals), 0.0)

    log2_G = tl.cumsum(log2_g, axis=0)
    G = tl.exp2(log2_G)
    Gc = tl.sum(G * (rows == (CHUNK - 1)).to(tl.float32), axis=0)
    G_safe = tl.maximum(G, 1e-30)
    bg = beta_chunk / G_safe

    nil = tl.where(lower, gram_kk * beta_chunk[:, None], 0.0)
    eye = (rows[:, None] == cols[None, :]).to(tl.float32)
    a_inv = _apply_unit_lower_inverse(nil, eye, BV=CHUNK, CHUNK=CHUNK)
    weighted_k = beta_chunk[:, None] * K_tile_bf.to(tl.float32)
    w_tile = _dot_f32(a_inv, weighted_k)
    qk_lower = tl.where(lower_eq, gram_qk, 0.0)

    chunk_base = record_id * NUM_V_HEADS + pid_h
    a_base = chunk_base * CHUNK * CHUNK
    w_base = chunk_base * CHUNK * K
    vec_base = chunk_base * CHUNK

    tl.store(wy_nil_ptr + a_base + rows[:, None] * CHUNK + cols[None, :], a_inv)
    tl.store(wy_w_ptr + w_base + rows[:, None] * K + o_k[None, :], w_tile.to(tl.bfloat16))
    tl.store(wy_g_ptr + vec_base + rows, G)
    tl.store(wy_bg_ptr + vec_base + rows, bg)
    tl.store(wy_gc_ptr + chunk_base, Gc)
    tl.store(
        wy_qk_ptr + a_base + rows[:, None] * CHUNK + cols[None, :],
        qk_lower.to(tl.bfloat16),
    )


@triton.jit
def gdn_prefill_many_wy_prepass_flat_gva2(
    q_ptr, k_ptr, A_log_ptr, a_ptr, dt_bias_ptr, b_ptr, cu_seqlens_ptr,
    record_base_ptr, wy_nil_ptr, wy_w_ptr, wy_g_ptr, wy_bg_ptr, wy_gc_ptr, wy_qk_ptr,
    K: tl.constexpr, NUM_V_HEADS: tl.constexpr, NUM_K_HEADS: tl.constexpr,
    GVA_RATIO: tl.constexpr, CHUNK: tl.constexpr, NUM_SEQS: tl.constexpr,
    STORE_RECORD_BASE: tl.constexpr,
):
    """Flat many-sequence prepass fused across the two V heads sharing Q/K."""
    record_id = tl.program_id(0)
    pid_qk = tl.program_id(1)

    valid, pid_seq, pid_chunk = _flat_chunk_to_seq(
        cu_seqlens_ptr,
        record_id,
        NUM_SEQS=NUM_SEQS,
        CHUNK=CHUNK,
    )
    if valid == 0:
        return

    seq_start = tl.load(cu_seqlens_ptr + pid_seq).to(tl.int32)
    seq_end = tl.load(cu_seqlens_ptr + pid_seq + 1).to(tl.int32)
    chunk_start = seq_start + pid_chunk * CHUNK
    if STORE_RECORD_BASE:
        tl.store(record_base_ptr + pid_seq, record_id, mask=pid_chunk == 0)
    if chunk_start >= seq_end:
        return

    rows = tl.arange(0, CHUNK)
    cols = tl.arange(0, CHUNK)
    o_k = tl.arange(0, K)
    tok = chunk_start + rows
    active = tok < seq_end
    lower = rows[:, None] > cols[None, :]
    lower_eq = rows[:, None] >= cols[None, :]

    qk_ptrs = tok[:, None] * (NUM_K_HEADS * K) + pid_qk * K + o_k[None, :]
    K_tile_bf = tl.load(k_ptr + qk_ptrs, mask=active[:, None], other=0.0)
    Q_tile_bf = tl.load(q_ptr + qk_ptrs, mask=active[:, None], other=0.0)
    K_tile_bf_T = tl.trans(K_tile_bf)

    gram_kk = _safe_dot_bf16(K_tile_bf, K_tile_bf_T)
    gram_qk = _safe_dot_bf16(Q_tile_bf, K_tile_bf_T)

    pid_h0 = pid_qk * GVA_RATIO
    _store_many_wy_flat_head(
        pid_h0, record_id, tok, active, rows, cols, o_k, lower, lower_eq,
        gram_kk, gram_qk, K_tile_bf,
        A_log_ptr, a_ptr, dt_bias_ptr, b_ptr,
        wy_nil_ptr, wy_w_ptr, wy_g_ptr, wy_bg_ptr, wy_gc_ptr, wy_qk_ptr,
        K=K, NUM_V_HEADS=NUM_V_HEADS, CHUNK=CHUNK,
    )
    _store_many_wy_flat_head(
        pid_h0 + 1, record_id, tok, active, rows, cols, o_k, lower, lower_eq,
        gram_kk, gram_qk, K_tile_bf,
        A_log_ptr, a_ptr, dt_bias_ptr, b_ptr,
        wy_nil_ptr, wy_w_ptr, wy_g_ptr, wy_bg_ptr, wy_gc_ptr, wy_qk_ptr,
        K=K, NUM_V_HEADS=NUM_V_HEADS, CHUNK=CHUNK,
    )


@triton.jit
def gdn_prefill_many_split_wy_flat(
    q_ptr, k_ptr, v_ptr, state_ptr, cu_seqlens_ptr,
    record_base_ptr, wy_nil_ptr, wy_w_ptr, wy_g_ptr, wy_bg_ptr, wy_gc_ptr, wy_qk_ptr,
    out_ptr, new_state_ptr, scale,
    K: tl.constexpr, V_DIM: tl.constexpr,
    NUM_V_HEADS: tl.constexpr, NUM_K_HEADS: tl.constexpr, GVA_RATIO: tl.constexpr,
    CHUNK: tl.constexpr, BV: tl.constexpr, N_V_TILES: tl.constexpr,
    NUM_SEQS: tl.constexpr, USE_RECORD_BASE: tl.constexpr,
):
    """Many-sequence split-WY consumer using ordinal flat chunk records."""
    pid_seq = tl.program_id(0)
    pid_hv = tl.program_id(1)
    pid_h = pid_hv // N_V_TILES
    pid_v = pid_hv % N_V_TILES
    qk_head = pid_h // GVA_RATIO

    seq_start = tl.load(cu_seqlens_ptr + pid_seq).to(tl.int32)
    seq_end = tl.load(cu_seqlens_ptr + pid_seq + 1).to(tl.int32)
    o_k = tl.arange(0, K)
    o_v = tl.arange(0, BV)
    rows = tl.arange(0, CHUNK)
    cols = tl.arange(0, CHUNK)
    lower_eq = rows[:, None] >= cols[None, :]
    v_start = pid_v * BV
    if USE_RECORD_BASE:
        record_base = tl.load(record_base_ptr + pid_seq)
    else:
        record_base = _chunk_prefix_before(
            cu_seqlens_ptr,
            pid_seq,
            NUM_SEQS=NUM_SEQS,
            CHUNK=CHUNK,
        )

    s_base = state_ptr + (pid_seq * NUM_V_HEADS + pid_h) * V_DIM * K + v_start * K
    ns_base = new_state_ptr + (pid_seq * NUM_V_HEADS + pid_h) * V_DIM * K + v_start * K
    s_ptrs = s_base + o_v[:, None] * K + o_k[None, :]
    ns_ptrs = ns_base + o_v[:, None] * K + o_k[None, :]
    state_tile = tl.load(s_ptrs).to(tl.float32)

    if seq_end <= seq_start:
        tl.store(ns_ptrs, state_tile)
        return

    for chunk_start in tl.range(seq_start, seq_end, CHUNK):
        tok = chunk_start + rows
        active = tok < seq_end
        chunk_id = (chunk_start - seq_start) // CHUNK
        record_id = record_base + chunk_id
        chunk_base = record_id * NUM_V_HEADS + pid_h
        a_base = chunk_base * CHUNK * CHUNK
        w_base = chunk_base * CHUNK * K
        vec_base = chunk_base * CHUNK

        a_inv = tl.load(wy_nil_ptr + a_base + rows[:, None] * CHUNK + cols[None, :])
        w_tile = tl.load(wy_w_ptr + w_base + rows[:, None] * K + o_k[None, :])
        beta_over_g = tl.load(wy_bg_ptr + vec_base + rows)
        G = tl.load(wy_g_ptr + vec_base + rows)
        Gc = tl.load(wy_gc_ptr + chunk_base)
        qk_lower = tl.load(wy_qk_ptr + a_base + rows[:, None] * CHUNK + cols[None, :])
        qk_lower = tl.where(lower_eq, qk_lower, 0.0)

        qk_ptrs = tok[:, None] * (NUM_K_HEADS * K) + qk_head * K + o_k[None, :]
        K_tile_bf = tl.load(k_ptr + qk_ptrs, mask=active[:, None], other=0.0)
        Q_tile_bf = tl.load(q_ptr + qk_ptrs, mask=active[:, None], other=0.0)

        state_tile_bf_T = tl.trans(state_tile.to(tl.bfloat16))
        v_ptrs = tok[:, None] * (NUM_V_HEADS * V_DIM) + pid_h * V_DIM + v_start + o_v[None, :]
        V_tile = tl.load(v_ptr + v_ptrs, mask=active[:, None], other=0.0).to(tl.float32)
        u_rhs = beta_over_g[:, None] * V_tile
        u_tile = _dot_f32(a_inv, u_rhs)
        w_state = _safe_dot_bf16(w_tile, state_tile_bf_T)
        x_chunk = u_tile - w_state
        x_chunk = tl.where(active[:, None], x_chunk, 0.0)

        state_q = _safe_dot_bf16(Q_tile_bf, state_tile_bf_T)
        x_chunk_bf = x_chunk.to(tl.bfloat16)
        qk_contrib = _safe_dot_bf16(qk_lower, x_chunk_bf)
        out_tile = scale * G[:, None] * (state_q + qk_contrib)
        out_ptrs = tok[:, None] * (NUM_V_HEADS * V_DIM) + pid_h * V_DIM + v_start + o_v[None, :]
        tl.store(out_ptr + out_ptrs, out_tile.to(tl.bfloat16), mask=active[:, None])

        state_tile = Gc * (state_tile + _safe_dot_bf16(tl.trans(x_chunk_bf), K_tile_bf))

    tl.store(ns_ptrs, state_tile)


@triton.autotune(
    configs=[
        # Mix capped-reg (high occupancy) and uncapped (fewer spills) configs
        # so autotune picks per (BV, seq_bucket): multi-seq favors capped,
        # single-seq long favors uncapped since the grid is already tiny.
        # num_stages=4 is Blackwell-friendly for deeper async pipelines.
        triton.Config({}, num_warps=4, num_stages=2, maxnreg=128),
        triton.Config({}, num_warps=4, num_stages=3, maxnreg=128),
        triton.Config({}, num_warps=4, num_stages=4, maxnreg=128),
        triton.Config({}, num_warps=8, num_stages=2, maxnreg=128),
        triton.Config({}, num_warps=8, num_stages=3, maxnreg=128),
        triton.Config({}, num_warps=8, num_stages=4, maxnreg=128),
        triton.Config({}, num_warps=8, num_stages=2, maxnreg=96),
        triton.Config({}, num_warps=4, num_stages=2),
        triton.Config({}, num_warps=4, num_stages=4),
        triton.Config({}, num_warps=8, num_stages=2),
        triton.Config({}, num_warps=8, num_stages=4),
    ],
    key=["BV", "CHUNK", "seq_bucket", "seqs_bucket"],
)
@triton.jit
def gdn_prefill_kernel_v2(
    q_ptr, k_ptr, v_ptr, state_ptr, A_log_ptr, a_ptr, dt_bias_ptr, b_ptr,
    cu_seqlens_ptr,
    out_ptr, new_state_ptr, scale, seq_bucket, seqs_bucket,
    K: tl.constexpr, V_DIM: tl.constexpr,
    NUM_V_HEADS: tl.constexpr, NUM_K_HEADS: tl.constexpr, GVA_RATIO: tl.constexpr,
    CHUNK: tl.constexpr, BV: tl.constexpr, N_V_TILES: tl.constexpr,
):
    """Chunkwise GDN prefill, tiled along V. One program per (sequence, V-head, V-tile)."""
    pid_seq = tl.program_id(0)
    pid_hv = tl.program_id(1)
    pid_h = pid_hv // N_V_TILES
    pid_v = pid_hv % N_V_TILES
    qk_head = pid_h // GVA_RATIO

    seq_start = tl.load(cu_seqlens_ptr + pid_seq).to(tl.int32)
    seq_end = tl.load(cu_seqlens_ptr + pid_seq + 1).to(tl.int32)

    o_k = tl.arange(0, K)
    o_v = tl.arange(0, BV)
    rows = tl.arange(0, CHUNK)
    cols = tl.arange(0, CHUNK)
    lower = rows[:, None] > cols[None, :]
    lower_eq = rows[:, None] >= cols[None, :]

    v_start = pid_v * BV

    s_base = state_ptr + (pid_seq * NUM_V_HEADS + pid_h) * V_DIM * K + v_start * K
    ns_base = new_state_ptr + (pid_seq * NUM_V_HEADS + pid_h) * V_DIM * K + v_start * K
    s_ptrs = s_base + o_v[:, None] * K + o_k[None, :]
    ns_ptrs = ns_base + o_v[:, None] * K + o_k[None, :]

    state_tile = tl.load(s_ptrs).to(tl.float32)  # [BV, K]

    if seq_end <= seq_start:
        tl.store(ns_ptrs, state_tile)
        return

    A_log_val = tl.load(A_log_ptr + pid_h).to(tl.float32)
    dt_bias_val = tl.load(dt_bias_ptr + pid_h).to(tl.float32)
    # g_t = exp(-exp(A_log) * softplus(a+dt_bias)) so log(g_t) = -exp(A_log) * softplus(...).
    # Keep everything in log space (scaled by 1/ln(2) -> exp2) to avoid an exp->log round-trip
    # and use the single-cycle EX2 SFU op instead of 4-cycle EXP.
    neg_exp_A_log2e = -tl.exp(A_log_val) * 1.4426950408889634  # 1/ln(2)

    for chunk_start in tl.range(seq_start, seq_end, CHUNK):
        tok = chunk_start + rows
        active = tok < seq_end

        gate_idx = tok * NUM_V_HEADS + pid_h
        a_vals = tl.load(a_ptr + gate_idx, mask=active, other=0.0).to(tl.float32)
        b_vals = tl.load(b_ptr + gate_idx, mask=active, other=0.0).to(tl.float32)

        x = a_vals + dt_bias_val
        x_log2e = x * 1.4426950408889634
        sp_x = tl.where(
            x > 20.0,
            x,
            tl.log2(1.0 + tl.exp2(x_log2e)) * 0.6931471805599453,
        )
        log2_g = tl.where(active, neg_exp_A_log2e * sp_x, 0.0)
        beta_chunk = tl.where(active, _sigmoid_exp2(b_vals), 0.0)

        log2_G = tl.cumsum(log2_g, axis=0)                         # [C]
        G = tl.exp2(log2_G)                                         # [C]
        Gc = tl.sum(G * (rows == (CHUNK - 1)).to(tl.float32), axis=0)

        # Keep K/Q as bf16 for tensor-core matmul with fp32 accumulator.
        # Use bf16 tensor cores for the big K=128 contractions:
        # K@K^T, Q@K^T, K@state^T, Q@state^T, x^T@K.
        qk_ptrs = tok[:, None] * (NUM_K_HEADS * K) + qk_head * K + o_k[None, :]
        K_tile_bf = tl.load(k_ptr + qk_ptrs, mask=active[:, None], other=0.0)

        v_ptrs = tok[:, None] * (NUM_V_HEADS * V_DIM) + pid_h * V_DIM + v_start + o_v[None, :]
        V_tile = tl.load(v_ptr + v_ptrs, mask=active[:, None], other=0.0).to(tl.float32)

        # bf16 × bf16 → fp32 tensor-core matmul for the K-dim contractions.
        K_tile_bf_T = tl.trans(K_tile_bf)
        gram_kk = _safe_dot_bf16(K_tile_bf, K_tile_bf_T)                        # [C, C]
        state_tile_bf = state_tile.to(tl.bfloat16)
        state_tile_bf_T = tl.trans(state_tile_bf)
        state_k = _safe_dot_bf16(K_tile_bf, state_tile_bf_T)                    # [C, BV]

        Q_tile_bf = tl.load(q_ptr + qk_ptrs, mask=active[:, None], other=0.0)
        state_q = _safe_dot_bf16(Q_tile_bf, state_tile_bf_T)                   # [C, BV]
        gram_qk = _safe_dot_bf16(Q_tile_bf, K_tile_bf_T)                       # [C, C]

        ratio_log2 = tl.where(lower_eq, log2_G[:, None] - log2_G[None, :], 0.0)
        ratio = tl.exp2(ratio_log2)
        nil = tl.where(lower, gram_kk * beta_chunk[:, None] * ratio, 0.0)
        rhs = beta_chunk[:, None] * (V_tile - G[:, None] * state_k)
        y_chunk = _apply_unit_lower_inverse_fp16(nil, rhs, BV=BV, CHUNK=CHUNK)  # [C, BV]
        y_chunk = tl.where(active[:, None], y_chunk, 0.0)

        qk_lower = tl.where(lower_eq, gram_qk * ratio, 0.0)
        y_chunk_bf = y_chunk.to(tl.bfloat16)
        qk_contrib = _safe_dot_bf16(qk_lower.to(tl.bfloat16), y_chunk_bf)
        out_tile = scale * (G[:, None] * state_q + qk_contrib)
        out_ptrs = tok[:, None] * (NUM_V_HEADS * V_DIM) + pid_h * V_DIM + v_start + o_v[None, :]
        tl.store(out_ptr + out_ptrs, out_tile.to(tl.bfloat16), mask=active[:, None])

        log2_Gc = tl.sum(log2_G * (rows == (CHUNK - 1)).to(tl.float32), axis=0)
        tail = tl.exp2(log2_Gc - log2_G)
        state_update = _safe_dot_bf16(tl.trans((tail[:, None] * y_chunk).to(tl.bfloat16)), K_tile_bf)
        state_tile = Gc * state_tile + state_update

    tl.store(ns_ptrs, state_tile)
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
    {"op": "create", "file": "fla-prefill/prefill_kernels/fused_recurrent_gdn.py", "content": r'''# Ported from fla/ops/gated_delta_rule/fused_recurrent.py
#
# Verbatim except for package-relative import paths.
# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

import warnings

import torch
import triton
import triton.language as tl

from fla.ops.utils.op import exp
from fla.ops.utils.softplus import softplus
from fla.utils import IS_NVIDIA_HOPPER, input_guard


@triton.heuristics({
    'USE_G': lambda args: args['g'] is not None,
    'USE_GK': lambda args: args['gk'] is not None,
    'USE_GV': lambda args: args['gv'] is not None,
    'USE_INITIAL_STATE': lambda args: args['h0'] is not None,
    'STORE_FINAL_STATE': lambda args: args['ht'] is not None,
    'IS_VARLEN': lambda args: args['cu_seqlens'] is not None,
    'USE_GATE_IN_KERNEL': lambda args: args['A_log'] is not None,
    'HAS_DT_BIAS': lambda args: args['dt_bias'] is not None,
})
@triton.jit(do_not_specialize=['T'])
def fused_recurrent_gated_delta_rule_fwd_kernel(
    q,
    k,
    v,
    g,
    gk,
    gv,
    beta,
    A_log,
    dt_bias,
    o,
    h0,
    ht,
    cu_seqlens,
    scale,
    T,
    H: tl.constexpr,
    HV: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    USE_G: tl.constexpr,
    USE_GK: tl.constexpr,
    USE_GV: tl.constexpr,
    USE_QK_L2NORM_IN_KERNEL: tl.constexpr,
    IS_BETA_HEADWISE: tl.constexpr,
    USE_INITIAL_STATE: tl.constexpr,
    STORE_FINAL_STATE: tl.constexpr,
    STATE_V_FIRST: tl.constexpr,
    IS_VARLEN: tl.constexpr,
    USE_GATE_IN_KERNEL: tl.constexpr,
    HAS_DT_BIAS: tl.constexpr,
    APPLY_BETA_SIGMOID: tl.constexpr,
    ALLOW_NEG_EIGVAL: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    NV = tl.cdiv(V, BV)
    i_v, i_nh = pid % NV, (pid // NV).to(tl.int64)
    i_n, i_hv = i_nh // HV, i_nh % HV
    i_h = i_hv // (HV // H)

    if IS_VARLEN:
        bos, eos = tl.load(cu_seqlens + i_n).to(tl.int64), tl.load(cu_seqlens + i_n + 1).to(tl.int64)
        T = eos - bos
    else:
        bos, eos = i_n * T, i_n * T + T
    o_k = tl.arange(0, BK)
    o_v = i_v * BV + tl.arange(0, BV)

    p_q = q + (bos * H + i_h) * K + o_k
    p_k = k + (bos * H + i_h) * K + o_k
    p_v = v + (bos * HV + i_hv) * V + o_v
    if USE_G:
        p_g = g + bos * HV + i_hv
    if USE_GK:
        p_gk = gk + (bos * HV + i_hv) * K + o_k
    if USE_GV:
        p_gv = gv + (bos * HV + i_hv) * V + o_v
    if IS_BETA_HEADWISE:
        p_beta = beta + bos * HV + i_hv
    else:
        p_beta = beta + (bos * HV + i_hv) * V + o_v

    p_o = o + (bos * HV + i_hv) * V + o_v

    mask_k = o_k < K
    mask_v = o_v < V
    if STATE_V_FIRST:
        mask_h = mask_v[:, None] & mask_k[None, :]
    else:
        mask_h = mask_k[:, None] & mask_v[None, :]

    if STATE_V_FIRST:
        b_h = tl.zeros([BV, BK], dtype=tl.float32)
    else:
        b_h = tl.zeros([BK, BV], dtype=tl.float32)
    if USE_INITIAL_STATE:
        if STATE_V_FIRST:
            p_h0 = h0 + i_nh * K*V + o_v[:, None] * K + o_k[None, :]
        else:
            p_h0 = h0 + i_nh * K*V + o_k[:, None] * V + o_v[None, :]
        b_h += tl.load(p_h0, mask=mask_h, other=0).to(tl.float32)

    for _ in tl.range(0, T):
        b_q = tl.load(p_q, mask=mask_k, other=0).to(tl.float32)
        b_k = tl.load(p_k, mask=mask_k, other=0).to(tl.float32)
        b_v = tl.load(p_v, mask=mask_v, other=0).to(tl.float32)
        if USE_QK_L2NORM_IN_KERNEL:
            b_q = b_q / tl.sqrt(tl.sum(b_q * b_q) + 1e-6)
            b_k = b_k / tl.sqrt(tl.sum(b_k * b_k) + 1e-6)
        b_q = b_q * scale
        if IS_BETA_HEADWISE:
            b_beta = tl.load(p_beta).to(tl.float32)
        else:
            b_beta = tl.load(p_beta, mask=mask_v, other=0).to(tl.float32)
        if APPLY_BETA_SIGMOID:
            b_beta = tl.sigmoid(b_beta)
            if ALLOW_NEG_EIGVAL:
                b_beta = b_beta * 2

        if USE_G:
            b_g = tl.load(p_g).to(tl.float32)
            if USE_GATE_IN_KERNEL:
                b_A = tl.load(A_log + i_hv).to(tl.float32)
                if HAS_DT_BIAS:
                    b_g = b_g + tl.load(dt_bias + i_hv).to(tl.float32)
                b_g = -exp(b_A) * softplus(b_g)
            b_h *= exp(b_g)

        if USE_GK:
            b_gk = tl.load(p_gk, mask=mask_k, other=0).to(tl.float32)
            if STATE_V_FIRST:
                b_h *= exp(b_gk[None, :])
            else:
                b_h *= exp(b_gk[:, None])

        if USE_GV:
            b_gv = tl.load(p_gv, mask=mask_v, other=0).to(tl.float32)
            if STATE_V_FIRST:
                b_h *= exp(b_gv[:, None])
            else:
                b_h *= exp(b_gv[None, :])

        if STATE_V_FIRST:
            b_v = b_beta * (b_v - tl.sum(b_h * b_k[None, :], 1))
            b_h += b_v[:, None] * b_k[None, :]
            b_o = tl.sum(b_h * b_q[None, :], 1)
        else:
            b_v = b_beta * (b_v - tl.sum(b_h * b_k[:, None], 0))
            b_h += b_k[:, None] * b_v
            b_o = tl.sum(b_h * b_q[:, None], 0)
        tl.store(p_o, b_o.to(p_o.dtype.element_ty), mask=mask_v)

        p_q += H*K
        p_k += H*K
        p_v += HV*V
        if USE_G:
            p_g += HV
        if USE_GK:
            p_gk += HV*K
        if USE_GV:
            p_gv += HV*V
        p_beta += HV * (1 if IS_BETA_HEADWISE else V)
        p_o += HV*V

    if STORE_FINAL_STATE:
        if STATE_V_FIRST:
            p_ht = ht + i_nh * K*V + o_v[:, None] * K + o_k[None, :]
        else:
            p_ht = ht + i_nh * K*V + o_k[:, None] * V + o_v[None, :]
        tl.store(p_ht, b_h.to(p_ht.dtype.element_ty), mask=mask_h)


def fused_recurrent_gated_delta_rule_fwd(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor | None = None,
    gk: torch.Tensor | None = None,
    gv: torch.Tensor | None = None,
    beta: torch.Tensor | None = None,
    A_log: torch.Tensor | None = None,
    dt_bias: torch.Tensor | None = None,
    scale: float = None,
    initial_state: torch.Tensor = None,
    output_final_state: bool = False,
    use_qk_l2norm_in_kernel: bool = False,
    use_beta_sigmoid_in_kernel: bool = False,
    allow_neg_eigval: bool = False,
    state_v_first: bool = False,
    cu_seqlens: torch.LongTensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    B, T, H, K, V = *k.shape, v.shape[-1]
    HV = v.shape[2]
    N = B if cu_seqlens is None else len(cu_seqlens) - 1
    BK = triton.next_power_of_2(K)
    if gv is not None:
        BV = triton.next_power_of_2(V)
    elif IS_NVIDIA_HOPPER and gk is None and not state_v_first:
        # [K, V] state on H100/H200: choose BV to control the number of programs and repeated
        # per-program q/k work for the target layout.
        BV = min(16, triton.next_power_of_2(V))
    else:
        BV = min(8, triton.next_power_of_2(V))
    NV = triton.cdiv(V, BV)

    o = torch.empty_like(v)
    if output_final_state:
        if state_v_first:
            final_state = q.new_empty(N, HV, V, K, dtype=torch.float32)
        else:
            final_state = q.new_empty(N, HV, K, V, dtype=torch.float32)
    else:
        final_state = None

    grid = (NV * N * HV,)
    fused_recurrent_gated_delta_rule_fwd_kernel[grid](
        q=q,
        k=k,
        v=v,
        g=g,
        gk=gk,
        gv=gv,
        beta=beta,
        A_log=A_log,
        dt_bias=dt_bias,
        o=o,
        h0=initial_state,
        ht=final_state,
        cu_seqlens=cu_seqlens,
        scale=scale,
        T=T,
        H=H,
        HV=HV,
        K=K,
        V=V,
        BK=BK,
        BV=BV,
        IS_BETA_HEADWISE=beta.ndim != v.ndim,
        USE_QK_L2NORM_IN_KERNEL=use_qk_l2norm_in_kernel,
        APPLY_BETA_SIGMOID=use_beta_sigmoid_in_kernel,
        ALLOW_NEG_EIGVAL=allow_neg_eigval,
        STATE_V_FIRST=state_v_first,
        num_warps=1,
        num_stages=3,
    )
    return o, final_state


class FusedRecurrentFunction(torch.autograd.Function):

    @staticmethod
    @input_guard
    def forward(
        ctx,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        g: torch.Tensor | None = None,
        gk: torch.Tensor | None = None,
        gv: torch.Tensor | None = None,
        beta: torch.Tensor | None = None,
        A_log: torch.Tensor | None = None,
        dt_bias: torch.Tensor | None = None,
        scale: float = None,
        initial_state: torch.Tensor = None,
        output_final_state: bool = False,
        use_qk_l2norm_in_kernel: bool = False,
        use_beta_sigmoid_in_kernel: bool = False,
        allow_neg_eigval: bool = False,
        state_v_first: bool = False,
        cu_seqlens: torch.LongTensor | None = None,
    ):
        o, final_state = fused_recurrent_gated_delta_rule_fwd(
            q=q,
            k=k,
            v=v,
            g=g,
            gk=gk,
            gv=gv,
            beta=beta,
            A_log=A_log,
            dt_bias=dt_bias,
            scale=scale,
            initial_state=initial_state,
            output_final_state=output_final_state,
            use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
            use_beta_sigmoid_in_kernel=use_beta_sigmoid_in_kernel,
            allow_neg_eigval=allow_neg_eigval,
            state_v_first=state_v_first,
            cu_seqlens=cu_seqlens,
        )

        return o, final_state

    @staticmethod
    @input_guard
    def backward(ctx, do, dht):
        raise NotImplementedError(
            "Backward pass is not implemented yet and we do not have plans to implement it "
            "because we haven't figured out how to compute dg without materializing the full "
            "hidden states for all time steps.",
        )


def fused_recurrent_gated_delta_rule(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor | None = None,
    gk: torch.Tensor | None = None,
    gv: torch.Tensor | None = None,
    beta: torch.Tensor | None = None,
    scale: float = None,
    initial_state: torch.Tensor = None,
    output_final_state: bool = False,
    use_qk_l2norm_in_kernel: bool = False,
    use_gate_in_kernel: bool = False,
    A_log: torch.Tensor | None = None,
    dt_bias: torch.Tensor | None = None,
    use_beta_sigmoid_in_kernel: bool = False,
    allow_neg_eigval: bool = False,
    state_v_first: bool = False,
    cu_seqlens: torch.LongTensor | None = None,
    **kwargs,
) -> tuple[torch.Tensor, torch.Tensor]:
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
            g (decays) of shape `[B, T, HV]`. Default: `None`.
            When `use_gate_in_kernel=False` (default), `g` must be in log space (pre-computed decay).
            When `use_gate_in_kernel=True`, `g` is the raw pre-activation input; the kernel fuses
            `-exp(A_log) * softplus(g + dt_bias)` internally per step.
        gk (torch.Tensor):
            gk (decays) of shape `[B, T, HV, K]`. Default: `None`.
        gv (torch.Tensor):
            gv (decays) of shape `[B, T, HV, V]`. Default: `None`.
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
        use_qk_l2norm_in_kernel (Optional[bool]):
            Whether to use L2 normalization in the kernel. Default: `False`.
        use_gate_in_kernel (bool):
            Whether to compute the log-space GDN decay internally.
            When `True`, `g` is the raw input and `A_log` must be provided; the kernel fuses
            gate activation into the recurrence. Default: `False`.
        A_log (Optional[torch.Tensor]):
            Decay parameter of shape `[HV]`. Required when `use_gate_in_kernel=True`.
        dt_bias (Optional[torch.Tensor]):
            Bias added to `g` before activation, of shape `[HV]`.
            Only used when `use_gate_in_kernel=True`.
        use_beta_sigmoid_in_kernel (Optional[bool]):
            Whether to apply `torch.sigmoid(beta)` inside the kernel.
            - If `True`, the passed `beta` acts as the raw beta logits.
            - If `False`, `beta` is expected to already be in post-sigmoid space.
            Default: `False`.
        allow_neg_eigval (Optional[bool]):
            Whether to allow negative eigenvalues by scaling `beta` to `[0, 2)`.
            Only takes effect together with `use_beta_sigmoid_in_kernel=True`, in which case
            the kernel computes `2 * sigmoid(beta)` instead of `sigmoid(beta)`. Default: `False`.
        state_v_first (Optional[bool]):
            Store the recurrent state in V-first ``[V, K]`` layout instead of the default ``[K, V]``. Default: ``False``.
        cu_seqlens (torch.LongTensor):
            Cumulative sequence lengths of shape `[N+1]` used for variable-length training,
            consistent with the FlashAttention API.

    Returns:
        o (torch.Tensor):
            Outputs of shape `[B, T, HV, V]`.
        final_state (torch.Tensor):
            Final state of shape `[N, HV, K, V]` if `output_final_state=True` else `None`.

    Examples::
        >>> import torch
        >>> import torch.nn.functional as F
        >>> from einops import rearrange
        >>> from fla.ops.gated_delta_rule import fused_recurrent_gated_delta_rule
        # inputs with equal lengths
        >>> B, T, H, HV, K, V = 4, 2048, 4, 8, 512, 512
        >>> q = torch.randn(B, T, H, K, device='cuda')
        >>> k = F.normalize(torch.randn(B, T, H, K, device='cuda'), p=2, dim=-1)
        >>> v = torch.randn(B, T, HV, V, device='cuda')
        >>> g = F.logsigmoid(torch.rand(B, T, HV, device='cuda'))
        >>> beta = torch.rand(B, T, HV, device='cuda').sigmoid()
        >>> h0 = torch.randn(B, HV, K, V, device='cuda')
        >>> o, ht = fused_gated_recurrent_delta_rule(
            q, k, v, g, beta,
            initial_state=h0,
            output_final_state=True
        )
        # for variable-length inputs, the batch size `B` is expected to be 1 and `cu_seqlens` is required
        >>> q, k, v, g, beta = map(lambda x: rearrange(x, 'b t ... -> 1 (b t) ...'), (q, k, v, g, beta))
        # for a batch with 4 sequences, `cu_seqlens` with 5 start/end positions are expected
        >>> cu_seqlens = q.new_tensor([0, 2048, 4096, 6144, 8192], dtype=torch.long)
        >>> o, ht = fused_gated_recurrent_delta_rule(
            q, k, v, g, beta,
            initial_state=h0,
            output_final_state=True,
            cu_seqlens=cu_seqlens
        )
    """
    if 'transpose_state_layout' in kwargs:
        if state_v_first:
            raise ValueError("Cannot pass both `state_v_first` and the deprecated `transpose_state_layout`.")
        warnings.warn(
            "`transpose_state_layout` is deprecated and renamed to `state_v_first`.",
            DeprecationWarning,
            stacklevel=2,
        )
        state_v_first = kwargs.pop('transpose_state_layout')

    if cu_seqlens is not None:
        if q.shape[0] != 1:
            raise ValueError(
                f"The batch size is expected to be 1 rather than {q.shape[0]} when using `cu_seqlens`."
                f"Please flatten variable-length inputs before processing.",
            )
        if initial_state is not None and initial_state.shape[0] != len(cu_seqlens) - 1:
            raise ValueError(
                f"The number of initial states is expected to be equal to the number of input sequences, "
                f"i.e., {len(cu_seqlens) - 1} rather than {initial_state.shape[0]}.",
            )
    if scale is None:
        scale = k.shape[-1] ** -0.5
    if beta is None:
        beta = torch.ones_like(v[..., 0])
    if use_gate_in_kernel:
        if A_log is None:
            raise ValueError("`A_log` must be provided when `use_gate_in_kernel=True`.")
        if g is None:
            raise ValueError("`g` (raw pre-activation) must be provided when `use_gate_in_kernel=True`.")
    else:
        A_log = None
        dt_bias = None
    if allow_neg_eigval and not use_beta_sigmoid_in_kernel:
        raise ValueError("`allow_neg_eigval=True` requires `use_beta_sigmoid_in_kernel=True`.")

    o, final_state = FusedRecurrentFunction.apply(
        q,
        k,
        v,
        g,
        gk,
        gv,
        beta,
        A_log,
        dt_bias,
        scale,
        initial_state,
        output_final_state,
        use_qk_l2norm_in_kernel,
        use_beta_sigmoid_in_kernel,
        allow_neg_eigval,
        state_v_first,
        cu_seqlens,
    )
    return o, final_state


fused_recurrent_gdn = fused_recurrent_gated_delta_rule
'''},
    {"op": "create", "file": "fla-prefill/prefill_kernels/fused_recurrent_kda.py", "content": r'''# Ported from fla/ops/kda/fused_recurrent.py
#
# Verbatim except for package-relative import paths.
# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

# This kernel is modified from the Decode kernel of the vllm gdn/kda model.

import warnings

import torch
import triton
import triton.language as tl

from fla.backends import dispatch
from fla.ops.utils.op import exp
from fla.ops.utils.softplus import softplus
from fla.utils import IS_NVIDIA_HOPPER, input_guard


@triton.heuristics(
    {
        "USE_INITIAL_STATE": lambda args: args["h0"] is not None,
        "STORE_FINAL_STATE": lambda args: args["ht"] is not None,
        "IS_VARLEN": lambda args: args["cu_seqlens"] is not None,
        "IS_CONTINUOUS_BATCHING": lambda args: args["ssm_state_indices"] is not None,
        "IS_SPEC_DECODING": lambda args: args["num_accepted_tokens"] is not None,
        "HAS_A": lambda args: args["A_log"] is not None,
        "HAS_BIAS": lambda args: args["dt_bias"] is not None,
        "USE_LOWER_BOUND": lambda args: args["lower_bound"] is not None,
    }
)
@triton.jit(do_not_specialize=["N", "T"])
def fused_recurrent_kda_fwd_kernel(
    q,
    k,
    v,
    g,
    beta,
    A_log,
    dt_bias,
    o,
    h0,
    ht,
    cu_seqlens,
    ssm_state_indices,
    num_accepted_tokens,
    lower_bound,
    scale: tl.constexpr,
    N: tl.int64,  # num of sequences
    T: tl.int64,  # num of tokens
    H: tl.constexpr,
    HV: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    stride_init_state_token: tl.constexpr,
    stride_final_state_token: tl.constexpr,
    stride_indices_seq: tl.constexpr,
    stride_indices_tok: tl.constexpr,
    USE_INITIAL_STATE: tl.constexpr,  # whether to use initial state
    INPLACE_FINAL_STATE: tl.constexpr,  # whether to store final state inplace
    IS_BETA_HEADWISE: tl.constexpr,  # whether beta is headwise vector or scalar,
    USE_QK_L2NORM_IN_KERNEL: tl.constexpr,
    IS_VARLEN: tl.constexpr,
    IS_CONTINUOUS_BATCHING: tl.constexpr,
    IS_SPEC_DECODING: tl.constexpr,
    STORE_FINAL_STATE: tl.constexpr,
    HAS_A: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    USE_GATE_IN_KERNEL: tl.constexpr,
    USE_LOWER_BOUND: tl.constexpr,
    APPLY_BETA_SIGMOID: tl.constexpr,
    ALLOW_NEG_EIGVAL: tl.constexpr,
    STATE_V_FIRST: tl.constexpr,
    num_stages: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    NV = tl.cdiv(V, BV)
    NK = tl.cdiv(K, BK)
    i_k = pid % NK
    pid_rest = pid // NK

    i_v = pid_rest % NV
    i_nh = pid_rest // NV
    i_n, i_hv = i_nh // HV, i_nh % HV
    i_h = i_hv // (HV // H)
    if IS_VARLEN:
        bos, eos = (
            tl.load(cu_seqlens + i_n).to(tl.int64),
            tl.load(cu_seqlens + i_n + 1).to(tl.int64),
        )
        T = eos - bos
    else:
        bos, eos = i_n * T, i_n * T + T

    if T == 0 and IS_CONTINUOUS_BATCHING:
        return

    o_k = i_k * BK + tl.arange(0, BK)
    o_v = i_v * BV + tl.arange(0, BV)

    p_q = q + (bos * H + i_h) * K + o_k
    p_k = k + (bos * H + i_h) * K + o_k
    p_v = v + (bos * HV + i_hv) * V + o_v
    if IS_BETA_HEADWISE:
        p_beta = beta + (bos * HV + i_hv) * V + o_v
    else:
        p_beta = beta + bos * HV + i_hv

    p_g = g + (bos * HV + i_hv) * K + o_k
    p_o = o + (bos * HV + i_hv) * V + o_v

    mask_k = o_k < K
    mask_v = o_v < V
    if STATE_V_FIRST:
        mask_h = mask_v[:, None] & mask_k[None, :]
    else:
        mask_h = mask_k[:, None] & mask_v[None, :]

    if STATE_V_FIRST:
        b_h = tl.zeros([BV, BK], dtype=tl.float32)
    else:
        b_h = tl.zeros([BK, BV], dtype=tl.float32)
    if USE_INITIAL_STATE:
        if IS_CONTINUOUS_BATCHING:
            if IS_SPEC_DECODING:
                i_t = tl.load(num_accepted_tokens + i_n).to(tl.int64) - 1
            else:
                i_t = 0
            p_h0 = (
                h0
                + tl.load(ssm_state_indices + i_n * stride_indices_seq + i_t * stride_indices_tok).to(
                    tl.int64
                )
                * stride_init_state_token
            )
            if STATE_V_FIRST:
                p_h0 = p_h0 + i_hv * K * V + o_v[:, None] * K + o_k[None, :]
            else:
                p_h0 = p_h0 + i_hv * K * V + o_k[:, None] * V + o_v[None, :]
        else:
            if STATE_V_FIRST:
                p_h0 = h0 + (i_n * HV + i_hv) * K * V + o_v[:, None] * K + o_k[None, :]
            else:
                p_h0 = h0 + (i_n * HV + i_hv) * K * V + o_k[:, None] * V + o_v[None, :]
        b_h += tl.load(p_h0, mask=mask_h, other=0).to(tl.float32)

    for i_t in tl.range(0, T, num_stages=num_stages):
        b_q = tl.load(p_q, mask=mask_k, other=0, eviction_policy='evict_last').to(tl.float32)
        b_k = tl.load(p_k, mask=mask_k, other=0, eviction_policy='evict_last').to(tl.float32)
        b_v = tl.load(p_v, mask=mask_v, other=0, eviction_policy='evict_first').to(tl.float32)

        if USE_QK_L2NORM_IN_KERNEL:
            b_q = b_q / tl.sqrt(tl.sum(b_q * b_q) + 1e-6)
            b_k = b_k / tl.sqrt(tl.sum(b_k * b_k) + 1e-6)
        b_q = b_q * scale
        b_g = tl.load(p_g, mask=mask_k, other=0, eviction_policy='evict_last').to(tl.float32)

        if USE_GATE_IN_KERNEL:
            b_A = tl.load(A_log + i_hv).to(tl.float32) if HAS_A else 1.0

            if HAS_BIAS:
                b_bias = tl.load(dt_bias + i_hv * K + o_k, mask=mask_k, other=0).to(tl.float32)
                b_g = b_g + b_bias

            if USE_LOWER_BOUND:
                b_gk = lower_bound * tl.sigmoid((exp(b_A) if HAS_A else b_A) * b_g)
            else:
                b_gk = -(exp(b_A) if HAS_A else b_A) * softplus(b_g)
        else:
            b_gk = b_g

        if STATE_V_FIRST:
            b_h *= exp(b_gk[None, :])
        else:
            b_h *= exp(b_gk[:, None])

        if STATE_V_FIRST:
            b_v -= tl.sum(b_h * b_k[None, :], 1)
        else:
            b_v -= tl.sum(b_h * b_k[:, None], 0)
        if IS_BETA_HEADWISE:
            b_beta = tl.load(p_beta, mask=mask_v, other=0, eviction_policy='evict_first').to(tl.float32)
        else:
            b_beta = tl.load(p_beta, eviction_policy='evict_last').to(tl.float32)
        if APPLY_BETA_SIGMOID:
            b_beta = tl.sigmoid(b_beta)
            if ALLOW_NEG_EIGVAL:
                b_beta = b_beta * 2
        b_v *= b_beta
        if STATE_V_FIRST:
            b_h += b_v[:, None] * b_k[None, :]
            b_o = tl.sum(b_h * b_q[None, :], 1)
        else:
            b_h += b_k[:, None] * b_v[None, :]
            b_o = tl.sum(b_h * b_q[:, None], 0)
        tl.store(p_o, b_o.to(p_o.dtype.element_ty), mask=mask_v, eviction_policy='evict_first')

        if IS_CONTINUOUS_BATCHING and STORE_FINAL_STATE:
            if INPLACE_FINAL_STATE:
                p_ht = (
                    ht
                    + tl.load(ssm_state_indices + i_n * stride_indices_seq + i_t * stride_indices_tok).to(
                        tl.int64
                    )
                    * stride_final_state_token
                )
            else:
                p_ht = ht + (bos + i_t) * stride_final_state_token
            if STATE_V_FIRST:
                p_ht = p_ht + i_hv * K * V + o_v[:, None] * K + o_k[None, :]
            else:
                p_ht = p_ht + i_hv * K * V + o_k[:, None] * V + o_v[None, :]
            tl.store(p_ht, b_h.to(p_ht.dtype.element_ty), mask=mask_h)

        p_q += H * K
        p_k += H * K
        p_o += HV * V
        p_v += HV * V
        p_g += HV * K
        p_beta += HV * (V if IS_BETA_HEADWISE else 1)

    if not IS_CONTINUOUS_BATCHING:
        if STORE_FINAL_STATE:
            if STATE_V_FIRST:
                p_ht = ht + (i_n * HV + i_hv) * K * V + o_v[:, None] * K + o_k[None, :]
            else:
                p_ht = ht + (i_n * HV + i_hv) * K * V + o_k[:, None] * V + o_v[None, :]
            tl.store(p_ht, b_h.to(p_ht.dtype.element_ty), mask=mask_h)


@dispatch
def fused_recurrent_kda_fwd(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    A_log: torch.Tensor | None = None,
    dt_bias: torch.Tensor | None = None,
    initial_state: torch.Tensor | None = None,
    scale: float | None = None,
    output_final_state: bool = False,
    inplace_final_state: bool = True,
    state_v_first: bool = False,
    cu_seqlens: torch.LongTensor | None = None,
    ssm_state_indices: torch.Tensor | None = None,
    num_accepted_tokens: torch.Tensor | None = None,
    use_qk_l2norm_in_kernel: bool = False,
    use_gate_in_kernel: bool = False,
    use_beta_sigmoid_in_kernel: bool = False,
    allow_neg_eigval: bool = False,
    lower_bound: float | None = None,
    out: torch.Tensor | None = None,
    **kwargs,
) -> tuple[torch.Tensor, torch.Tensor]:
    if scale is None:
        scale = k.shape[-1] ** -0.5

    B, T, H, K, V = *k.shape, v.shape[-1]
    HV = v.shape[2]
    N = B if cu_seqlens is None else len(cu_seqlens) - 1
    BK = triton.next_power_of_2(K)
    if IS_NVIDIA_HOPPER and not state_v_first:
        # [K, V] state on H100/H200: choose BV to control the number of programs and repeated
        # per-program q/k/gate work for the target layout.
        BV = min(16, triton.next_power_of_2(V))
    else:
        BV = 8

    if out is None:
        out = torch.empty_like(v) if cu_seqlens is None else torch.zeros_like(v)
    else:
        assert out.shape == v.shape
    if inplace_final_state:
        assert initial_state is not None
        final_state = initial_state
    elif output_final_state:
        num_states = B * T if ssm_state_indices is not None else N
        if state_v_first:
            final_state = q.new_empty(num_states, HV, V, K, dtype=torch.float32)
        else:
            final_state = q.new_empty(num_states, HV, K, V, dtype=torch.float32)
    else:
        final_state = None

    stride_init_state_token = initial_state.stride(0) if initial_state is not None else 1
    stride_final_state_token = final_state.stride(0) if final_state is not None else 1

    if ssm_state_indices is None:
        stride_indices_seq, stride_indices_tok = 1, 1
    elif ssm_state_indices.ndim == 1:
        stride_indices_seq, stride_indices_tok = ssm_state_indices.stride(0), 1
    else:
        stride_indices_seq, stride_indices_tok = ssm_state_indices.stride()

    grid = (triton.cdiv(V, BV) * N * HV, )
    fused_recurrent_kda_fwd_kernel[grid](
        q=q,
        k=k,
        v=v,
        g=g,
        beta=beta,
        A_log=A_log,
        dt_bias=dt_bias,
        o=out,
        h0=initial_state,
        ht=final_state,
        cu_seqlens=cu_seqlens,
        ssm_state_indices=ssm_state_indices,
        num_accepted_tokens=num_accepted_tokens,
        lower_bound=lower_bound,
        scale=scale,
        N=N,
        T=T,
        H=H,
        HV=HV,
        K=K,
        V=V,
        BK=BK,
        BV=BV,
        stride_init_state_token=stride_init_state_token,
        stride_final_state_token=stride_final_state_token,
        stride_indices_seq=stride_indices_seq,
        stride_indices_tok=stride_indices_tok,
        IS_BETA_HEADWISE=beta.ndim == v.ndim,
        USE_QK_L2NORM_IN_KERNEL=use_qk_l2norm_in_kernel,
        INPLACE_FINAL_STATE=inplace_final_state,
        USE_GATE_IN_KERNEL=use_gate_in_kernel,
        APPLY_BETA_SIGMOID=use_beta_sigmoid_in_kernel,
        ALLOW_NEG_EIGVAL=allow_neg_eigval,
        STATE_V_FIRST=state_v_first,
        num_warps=1,
        num_stages=3,
    )

    return out, final_state


@input_guard
def fused_recurrent_kda(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    A_log: torch.Tensor | None = None,
    dt_bias: torch.Tensor | None = None,
    scale: float | None = None,
    initial_state: torch.Tensor = None,
    output_final_state: bool = False,
    use_qk_l2norm_in_kernel: bool = False,
    use_gate_in_kernel: bool = False,
    use_beta_sigmoid_in_kernel: bool = False,
    allow_neg_eigval: bool = False,
    lower_bound: float | None = None,
    state_v_first: bool = False,
    cu_seqlens: torch.LongTensor | None = None,
    **kwargs,
) -> tuple[torch.Tensor, torch.Tensor]:
    r"""
    Args:
        q (torch.Tensor):
            queries of shape `[B, T, H, K]`.
        k (torch.Tensor):
            keys of shape `[B, T, H, K]`.
        v (torch.Tensor):
            values of shape `[B, T, HV, V]`.
            GVA is applied if `HV > H`.
        g (torch.Tensor):
            g (decays) of shape `[B, T, HV, K]`.
        beta (torch.Tensor):
            betas of shape `[B, T, HV]`.
        A_log (Optional[torch.Tensor]):
            Decay parameter of shape `[HV]`.
            When `None`, uses a unit decay scale, equivalent to `A_log=0`.
        dt_bias (Optional[torch.Tensor]):
            Bias added to `g` before activation, of shape `[HV]`. Only used when `use_gate_in_kernel=True`.
        scale (Optional[float]):
            Scale factor for the RetNet attention scores.
            If not provided, it will default to `1 / sqrt(K)`. Default: `None`.
        initial_state (Optional[torch.Tensor]):
            Initial state of shape `[N, HV, K, V]` for `N` input sequences.
            For equal-length input sequences, `N` equals the batch size `B`.
            Default: `None`.
        output_final_state (Optional[bool]):
            Whether to output the final state of shape `[N, HV, K, V]`. Default: `False`.
        use_qk_l2norm_in_kernel (Optional[bool]):
            Whether to use L2 normalization in the kernel. Default: `False`.
        use_gate_in_kernel (Optional[bool]):
            Whether to compute the log-space KDA decay internally.
            When `True`, `g` is the raw input and the kernel fuses gate activation into the recurrence.
            Default: `False`.
        use_beta_sigmoid_in_kernel (Optional[bool]):
            Whether to apply `torch.sigmoid(beta)` inside the kernel.
            - If `True`, the passed `beta` acts as the raw beta logits.
            - If `False`, `beta` is expected to already be in post-sigmoid space.
            Default: `False`.
        allow_neg_eigval (Optional[bool]):
            Whether to allow negative eigenvalues by scaling `beta` to `[0, 2)`.
            Only takes effect together with `use_beta_sigmoid_in_kernel=True`, in which case
            the kernel computes `2 * sigmoid(beta)` instead of `sigmoid(beta)`. Default: `False`.
        lower_bound (Optional[float]):
            Lower bound for the forget gate (in log space). Only used when `use_gate_in_kernel=True`. Default: `None`.
        state_v_first (Optional[bool]):
            Store the recurrent state in V-first ``[V, K]`` layout instead of the default ``[K, V]``. Default: ``False``.
        cu_seqlens (torch.LongTensor):
            Cumulative sequence lengths of shape `[N+1]` used for variable-length training,
            consistent with the FlashAttention API.

    Returns:
        o (torch.Tensor):
            Outputs of shape `[B, T, HV, V]`.
        final_state (torch.Tensor):
            Final state of shape `[N, HV, K, V]` if `output_final_state=True` else `None`.

    Examples::
        >>> import torch
        >>> import torch.nn.functional as F
        >>> from einops import rearrange
        >>> from fla.ops.kda import fused_recurrent_kda
        # inputs with equal lengths
        >>> B, T, H, HV, K, V = 4, 2048, 4, 8, 512, 512
        >>> q = torch.randn(B, T, H, K, device='cuda')
        >>> k = F.normalize(torch.randn(B, T, H, K, device='cuda'), p=2, dim=-1)
        >>> v = torch.randn(B, T, HV, V, device='cuda')
        >>> g = F.logsigmoid(torch.rand(B, T, HV, K, device='cuda'))
        >>> beta = torch.rand(B, T, HV, device='cuda').sigmoid()
        >>> h0 = torch.randn(B, HV, K, V, device='cuda')
        >>> o, ht = fused_recurrent_kda(
            q, k, v, g, beta,
            initial_state=h0,
            output_final_state=True
        )
        # for variable-length inputs, the batch size `B` is expected to be 1 and `cu_seqlens` is required
        >>> q, k, v, g, beta = map(lambda x: rearrange(x, 'b t ... -> 1 (b t) ...'), (q, k, v, g, beta))
        # for a batch with 4 sequences, `cu_seqlens` with 5 start/end positions are expected
        >>> cu_seqlens = q.new_tensor([0, 2048, 4096, 6144, 8192], dtype=torch.long)
        >>> o_var, ht_var = fused_recurrent_kda(
            q, k, v, g, beta,
            initial_state=h0,
            output_final_state=True,
            cu_seqlens=cu_seqlens
        )
    """
    if 'transpose_state_layout' in kwargs:
        if state_v_first:
            raise ValueError("Cannot pass both `state_v_first` and the deprecated `transpose_state_layout`.")
        warnings.warn(
            "`transpose_state_layout` is deprecated and renamed to `state_v_first`.",
            DeprecationWarning,
            stacklevel=2,
        )
        state_v_first = kwargs.pop('transpose_state_layout')

    if cu_seqlens is not None:
        if q.shape[0] != 1:
            raise ValueError(
                f"The batch size is expected to be 1 rather than {q.shape[0]} when using `cu_seqlens`."
                f"Please flatten variable-length inputs before processing.",
            )
        if initial_state is not None and initial_state.shape[0] != len(cu_seqlens) - 1:
            raise ValueError(
                f"The number of initial states is expected to be equal to the number of input sequences, "
                f"i.e., {len(cu_seqlens) - 1} rather than {initial_state.shape[0]}.",
            )
    if scale is None:
        scale = k.shape[-1] ** -0.5
    if allow_neg_eigval and not use_beta_sigmoid_in_kernel:
        raise ValueError("`allow_neg_eigval=True` requires `use_beta_sigmoid_in_kernel=True`.")

    o, final_state = fused_recurrent_kda_fwd(
        q=q,
        k=k,
        v=v,
        g=g,
        beta=beta,
        A_log=A_log,
        dt_bias=dt_bias,
        scale=scale,
        initial_state=initial_state,
        inplace_final_state=False,
        output_final_state=output_final_state,
        use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
        use_gate_in_kernel=use_gate_in_kernel,
        use_beta_sigmoid_in_kernel=use_beta_sigmoid_in_kernel,
        allow_neg_eigval=allow_neg_eigval,
        lower_bound=lower_bound,
        cu_seqlens=cu_seqlens,
        state_v_first=state_v_first,
    )
    return o, final_state
'''},
    {"op": "create", "file": "fla-prefill/prefill_kernels/flashkda/csrc/flash_kda.cpp", "content": r'''// Ported from csrc/flash_kda.cpp
//
// Verbatim except for package-relative import paths.
#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
#include "fwd.h"

int64_t get_workspace_size(
    int64_t T_total,
    int64_t H,
    int64_t N = 1
) {
    constexpr int CHUNK = 16;
    constexpr int D = 128;

    // Upper bound: each of N sequences adds at most 1 extra tile vs floor division
    int64_t total_tiles = (T_total + CHUNK - 1) / CHUNK + N;

    static_assert(CHUNK * D * 2 % 128 == 0, "k_decayed/q_decayed/k_restored size must be 128-byte aligned");
    static_assert(D * 4 % 128 == 0, "g_total size must be 128-byte aligned");
    static_assert(CHUNK * CHUNK * 2 % 128 == 0, "INV/Mqk size must be 128-byte aligned");

    int64_t per_tile_bytes = 3 * CHUNK * D * 2 + D * 4 + 2 * CHUNK * CHUNK * 2;

    // Trailing buffer for the tile prefix-sum (N+1 int32), 128-byte aligned.
    int64_t tile_prefix_bytes = ((N + 1) * 4 + 127) / 128 * 128;

    return H * total_tiles * per_tile_bytes + tile_prefix_bytes;
}

void fwd(
    torch::Tensor q,
    torch::Tensor k,
    torch::Tensor v,
    torch::Tensor g,
    torch::Tensor beta,
    float scale,
    torch::Tensor out,
    torch::Tensor workspace,
    torch::Tensor A_log,
    torch::Tensor dt_bias,
    double lower_bound,
    std::optional<torch::Tensor> initial_state = std::nullopt,
    std::optional<torch::Tensor> final_state = std::nullopt,
    std::optional<torch::Tensor> cu_seqlens = std::nullopt
) {
    TORCH_CHECK(q.is_cuda() && k.is_cuda() && v.is_cuda() && g.is_cuda() && beta.is_cuda() && out.is_cuda() && workspace.is_cuda(),
                "all tensors must be on CUDA");
    TORCH_CHECK(q.is_contiguous() && k.is_contiguous() && v.is_contiguous() && g.is_contiguous() && beta.is_contiguous() && out.is_contiguous() && workspace.is_contiguous(),
                "all tensors must be contiguous");

    TORCH_CHECK(q.dtype() == torch::kBFloat16, "q must be bfloat16");
    TORCH_CHECK(k.dtype() == torch::kBFloat16, "k must be bfloat16");
    TORCH_CHECK(v.dtype() == torch::kBFloat16, "v must be bfloat16");
    TORCH_CHECK(g.dtype() == torch::kBFloat16, "g must be bfloat16");
    TORCH_CHECK(beta.dtype() == torch::kBFloat16, "beta must be bfloat16");
    TORCH_CHECK(out.dtype() == torch::kBFloat16, "out must be bfloat16");

    // Validate state tensors if present
    bool has_state_in = initial_state.has_value();
    bool has_state_out = final_state.has_value();
    bool state_fp32 = false;

    if (has_state_in) {
        auto& is = initial_state.value();
        TORCH_CHECK(is.is_cuda() && is.is_contiguous(), "initial_state must be contiguous CUDA tensor");
        TORCH_CHECK(is.dtype() == torch::kBFloat16 || is.dtype() == torch::kFloat32,
                     "initial_state must be bfloat16 or float32");
        if (is.dtype() == torch::kFloat32) state_fp32 = true;
    }
    if (has_state_out) {
        auto& fs = final_state.value();
        TORCH_CHECK(fs.is_cuda() && fs.is_contiguous(), "final_state must be contiguous CUDA tensor");
        TORCH_CHECK(fs.dtype() == torch::kBFloat16 || fs.dtype() == torch::kFloat32,
                     "final_state must be bfloat16 or float32");
        if (fs.dtype() == torch::kFloat32) state_fp32 = true;
    }
    // If both present, dtypes must match
    if (has_state_in && has_state_out) {
        TORCH_CHECK(initial_state->dtype() == final_state->dtype(),
                     "initial_state and final_state must have the same dtype");
    }

    TORCH_CHECK(A_log.is_cuda() && A_log.is_contiguous(), "A_log must be contiguous CUDA tensor");
    TORCH_CHECK(A_log.dtype() == torch::kFloat32, "A_log must be float32");
    TORCH_CHECK(dt_bias.is_cuda() && dt_bias.is_contiguous(), "dt_bias must be contiguous CUDA tensor");
    TORCH_CHECK(dt_bias.dtype() == torch::kFloat32, "dt_bias must be float32");

    // Accept 4D input [B, T, H, D]
    TORCH_CHECK(q.dim() == 4, "q must be [B, T, H, D]");
    TORCH_CHECK(k.dim() == 4, "k must be [B, T, H, D]");
    TORCH_CHECK(v.dim() == 4, "v must be [B, T, H, D]");
    TORCH_CHECK(g.dim() == 4, "g must be [B, T, H, D]");
    TORCH_CHECK(beta.dim() == 3, "beta must be [B, T, H]");
    TORCH_CHECK(out.dim() == 4, "out must be [B, T, H, D]");

    int64_t B = q.size(0);
    int64_t T_seq = q.size(1);
    int64_t H = q.size(2);
    int64_t D = q.size(3);
    int64_t T_total = B * T_seq;

    TORCH_CHECK(k.sizes() == q.sizes(), "k must match q shape");
    TORCH_CHECK(v.sizes() == q.sizes(), "v must match q shape");
    TORCH_CHECK(g.sizes() == q.sizes(), "g must match q shape");
    TORCH_CHECK(out.sizes() == q.sizes(), "out must match q shape");
    TORCH_CHECK(beta.size(0) == B && beta.size(1) == T_seq && beta.size(2) == H,
                "beta must be [B, T, H] matching q");

    TORCH_CHECK(A_log.dim() == 1 && A_log.size(0) == H, "A_log must be [H]");
    TORCH_CHECK(dt_bias.dim() == 2 && dt_bias.size(0) == H && dt_bias.size(1) == D, "dt_bias must be [H, D]");

    TORCH_CHECK(D == 128, "currently only supports D == 128");

    // Flatten [B, T, H, D] -> [B*T, H, D] (contiguous, same data pointer)
    auto q_3d = q.reshape({T_total, H, D});
    auto k_3d = k.reshape({T_total, H, D});
    auto v_3d = v.reshape({T_total, H, D});
    auto g_3d = g.reshape({T_total, H, D});
    auto beta_2d = beta.reshape({T_total, H});
    auto out_3d = out.reshape({T_total, H, D});

    auto q_ptr = reinterpret_cast<cutlass::bfloat16_t const*>(q_3d.data_ptr<at::BFloat16>());
    auto k_ptr = reinterpret_cast<cutlass::bfloat16_t const*>(k_3d.data_ptr<at::BFloat16>());
    auto v_ptr = reinterpret_cast<cutlass::bfloat16_t const*>(v_3d.data_ptr<at::BFloat16>());
    auto g_ptr = reinterpret_cast<cutlass::bfloat16_t const*>(g_3d.data_ptr<at::BFloat16>());
    float scale_f = scale;
    auto out_ptr = reinterpret_cast<cutlass::bfloat16_t*>(out_3d.data_ptr<at::BFloat16>());
    auto A_log_ptr = A_log.data_ptr<float>();
    auto dt_bias_ptr = dt_bias.data_ptr<float>();
    float gate_scale = float(lower_bound * 1.4426950408889634);

    // Transpose beta: [T_total, H] -> [H, T_total] (1D TMA, no T alignment constraint)
    auto beta_t = beta_2d.t().contiguous();
    auto beta_t_ptr = reinterpret_cast<cutlass::bfloat16_t const*>(beta_t.data_ptr<at::BFloat16>());

    auto workspace_ptr = workspace.data_ptr();

    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    constexpr int CHUNK = 16;

    // Get state pointers (nullptr if not present)
    void const* initial_state_raw = has_state_in ? initial_state->data_ptr() : nullptr;
    void* final_state_raw = has_state_out ? final_state->data_ptr() : nullptr;

    // Determine cu_seqlens and N
    bool is_varlen = cu_seqlens.has_value();
    int64_t N_val;
    int64_t const* cu_seqlens_dev = nullptr;

    if (is_varlen) {
        TORCH_CHECK(B == 1, "B must be 1 when cu_seqlens is provided");
        auto& cu_seqlens_t = cu_seqlens.value();
        TORCH_CHECK(cu_seqlens_t.is_cuda(), "cu_seqlens must be on CUDA");
        TORCH_CHECK(cu_seqlens_t.dtype() == torch::kLong, "cu_seqlens must be int64");
        TORCH_CHECK(cu_seqlens_t.dim() == 1, "cu_seqlens must be 1D");
        N_val = cu_seqlens_t.numel() - 1;
        TORCH_CHECK(N_val > 0, "cu_seqlens must have at least 2 elements");
        cu_seqlens_dev = cu_seqlens_t.data_ptr<int64_t>();
    } else {
        N_val = B;
    }

    // Validate state shapes: always [N, H, D, D]
    if (has_state_in) {
        auto& is = initial_state.value();
        TORCH_CHECK(is.dim() == 4, "initial_state must be [N, H, D, D]");
        TORCH_CHECK(is.size(0) == N_val && is.size(1) == H && is.size(2) == D && is.size(3) == D,
                     "initial_state must be [N, H, D, D]");
    }
    if (has_state_out) {
        auto& fs = final_state.value();
        TORCH_CHECK(fs.dim() == 4, "final_state must be [N, H, D, D]");
        TORCH_CHECK(fs.size(0) == N_val && fs.size(1) == H && fs.size(2) == D && fs.size(3) == D,
                     "final_state must be [N, H, D, D]");
    }

    int total_tiles;
    if (is_varlen) {
        total_tiles = int((T_total + CHUNK - 1) / CHUNK + N_val);  // upper bound for varlen
    } else {
        total_tiles = int(N_val * ((T_seq + CHUNK - 1) / CHUNK));   // exact for batched
    }

    // Dispatch based on state configuration and varlen
    #define LAUNCH(HI, HO, FP32, VL) \
        launch_fwd<128, HI, HO, FP32, VL>( \
            q_ptr, k_ptr, v_ptr, g_ptr, beta_t_ptr, \
            initial_state_raw, scale_f, final_state_raw, out_ptr, \
            workspace_ptr, total_tiles, \
            int(T_total), int(H), int(N_val), cu_seqlens_dev, \
            A_log_ptr, dt_bias_ptr, gate_scale, stream)

    #define DISPATCH_STATE(VL) \
        if (!has_state_in && !has_state_out) { \
            LAUNCH(false, false, false, VL); \
        } else if (has_state_in && has_state_out && state_fp32) { \
            LAUNCH(true, true, true, VL); \
        } else if (has_state_in && has_state_out && !state_fp32) { \
            LAUNCH(true, true, false, VL); \
        } else if (!has_state_in && has_state_out && state_fp32) { \
            LAUNCH(false, true, true, VL); \
        } else if (!has_state_in && has_state_out && !state_fp32) { \
            LAUNCH(false, true, false, VL); \
        } else if (has_state_in && !has_state_out && state_fp32) { \
            LAUNCH(true, false, true, VL); \
        } else { \
            LAUNCH(true, false, false, VL); \
        }

    if (is_varlen) {
        DISPATCH_STATE(true);
    } else {
        DISPATCH_STATE(false);
    }

    #undef DISPATCH_STATE
    #undef LAUNCH
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("fwd", &fwd, "FlashKDA Forward (CUDA)",
        py::arg("q"), py::arg("k"), py::arg("v"), py::arg("g"), py::arg("beta"),
        py::arg("scale"), py::arg("out"),
        py::arg("workspace"),
        py::arg("A_log"), py::arg("dt_bias"), py::arg("lower_bound"),
        py::arg("initial_state") = py::none(), py::arg("final_state") = py::none(),
        py::arg("cu_seqlens") = py::none());
    m.def("get_workspace_size",
        static_cast<int64_t(*)(int64_t, int64_t, int64_t)>(&get_workspace_size),
        "Get workspace size in bytes",
        py::arg("T_total"), py::arg("H"),
        py::arg("N") = 1);
}
'''},
    {"op": "create", "file": "fla-prefill/prefill_kernels/flashkda/csrc/fwd.h", "content": r'''// Ported from csrc/fwd.h
//
// Verbatim except for package-relative import paths.
#pragma once
#include <cuda_runtime.h>

#include <cutlass/bfloat16.h>

template <int D, bool HasStateIn = true, bool HasStateOut = true, bool StateFP32 = false, bool IsVarlen = true>
void launch_fwd(
    cutlass::bfloat16_t const* q_ptr,
    cutlass::bfloat16_t const* k_ptr,
    cutlass::bfloat16_t const* v_ptr,
    cutlass::bfloat16_t const* g_bf16_ptr,
    cutlass::bfloat16_t const* beta_ptr,
    void const* initial_state_ptr,
    float scale,
    void* final_state_ptr,
    cutlass::bfloat16_t* out_ptr,
    void* workspace_ptr,
    int total_tiles,
    int T_total,
    int H,
    int N,
    int64_t const* cu_seqlens_ptr,
    float const* A_log_ptr,
    float const* dt_bias_ptr,
    float gate_scale,
    cudaStream_t stream
);
'''},
    {"op": "create", "file": "fla-prefill/prefill_kernels/flashkda/csrc/smxx/fwd_kernel1.cuh", "content": r'''// Ported from csrc/smxx/fwd_kernel1.cuh
//
// Verbatim except for package-relative import paths.
#pragma once

#include "utils.cuh"

template <int D, int CHUNK = 16>
struct K1Layouts {
    using QKLayout = decltype(make_layout(make_shape(Int<CHUNK>{}, Int<D>{}), LayoutRight{}));
    using GLayout = decltype(make_layout(make_shape(Int<CHUNK>{}, Int<D>{}), LayoutRight{}));
    using MMALayout = decltype(tile_to_shape(
        GMMA::Layout_K_INTER_Atom<cute::bfloat16_t>{},
        make_shape(Int<CHUNK>{}, Int<D>{}),
        LayoutLeft{}
    ));
    using BetaSmemLayout = Layout<Shape<Int<32>>, Stride<Int<1>>>;
    using GTotalLayout = Layout<Shape<Int<D>>, Stride<Int<1>>>;
    using LMLayout = decltype(tile_to_shape(
        GMMA::Layout_K_INTER_Atom<cute::bfloat16_t>{},
        make_shape(Int<CHUNK>{}, Int<CHUNK>{}),
        LayoutLeft{}
    ));
    using LF32Layout = decltype(make_layout(make_shape(Int<CHUNK>{}, Int<CHUNK>{}), LayoutRight{}));
    using TransposedLMLayout = decltype(tile_to_shape(
        GMMA::Layout_MN_INTER_Atom<cute::bfloat16_t>{},
        make_shape(Int<CHUNK>{}, Int<CHUNK>{}),
        LayoutRight{}
    ));

    using TMABetaSmemLayout = BetaSmemLayout;  // 1D TMA, no dummy dim
    using TMAQKLayout = decltype(prepend(QKLayout{}));
    using TMAVOLayout = decltype(composition(
        MMALayout{}.layout_a(),
        MMALayout{}.offset(),
        prepend(MMALayout{}.layout_b())
    ));
    using TMAGLayout = decltype(prepend(GLayout{}));
    using TMALMLayout = decltype(composition(
        LMLayout{}.layout_a(),
        LMLayout{}.offset(),
        prepend(LMLayout{}.layout_b())
    ));
    using TMAGTotalSmemLayout = decltype(prepend(GTotalLayout{}));
};

template <class Layouts>
struct SharedStorageK1 {
    using BF16 = cutlass::bfloat16_t;
    using QKLayout = typename Layouts::QKLayout;
    using GLayout = typename Layouts::GLayout;
    using BetaSmemLayout = typename Layouts::BetaSmemLayout;
    using GTotalLayout = typename Layouts::GTotalLayout;
    using LMLayout = typename Layouts::LMLayout;
    using MMALayout = typename Layouts::MMALayout;

    // Phase A: q, k, g alive
    // Phase B: k_decayed, q_decayed, k_inv, L, INV, Mqk alive
    // These don't overlap → union saves ~14KB shared memory
    union {
        struct {
            alignas(128) cute::ArrayEngine<BF16, cute::cosize_v<QKLayout>> q;
            alignas(128) cute::ArrayEngine<BF16, cute::cosize_v<QKLayout>> k;
            alignas(128) cute::ArrayEngine<float, cute::cosize_v<GLayout>> g;
        };
        struct {
            alignas(128) cute::ArrayEngine<BF16, cute::cosize_v<MMALayout>> k_decayed;
            alignas(128) cute::ArrayEngine<BF16, cute::cosize_v<MMALayout>> q_decayed;
            alignas(128) cute::ArrayEngine<BF16, cute::cosize_v<MMALayout>> k_inv;
            alignas(128) cute::ArrayEngine<float, cute::cosize_v<LMLayout>> L;
            alignas(128) cute::ArrayEngine<BF16, cute::cosize_v<LMLayout>> INV;
            alignas(128) cute::ArrayEngine<BF16, cute::cosize_v<LMLayout>> Mqk;
        };
    };

    alignas(128) cute::ArrayEngine<BF16, cute::cosize_v<BetaSmemLayout>> beta;

    union {
        alignas(128) cute::ArrayEngine<BF16, cute::cosize_v<QKLayout>> g_bf16;      // TMA load target
        alignas(128) cute::ArrayEngine<BF16, cute::cosize_v<MMALayout>> k_restored;
    };
    union {
        alignas(128) cute::ArrayEngine<float, cute::cosize_v<GTotalLayout>> dt_bias;  // TMA load target
        alignas(128) cute::ArrayEngine<float, cute::cosize_v<GTotalLayout>> g_total;
    };
    alignas(16) cutlass::arch::ClusterTransactionBarrier tma_load_barrier;
};

// Build prefix-sum of per-sequence tile counts, so Kernel 1 can map
// global_tile_idx -> seq_idx with an O(log N) binary search instead of an
// O(N) linear scan per CTA in varlen mode.
__global__ void _flash_kda_build_tile_prefix(
    int64_t const* __restrict__ cu_seqlens,
    int N,
    int chunk,
    int* __restrict__ tile_prefix
) {
    if (threadIdx.x == 0) {
        int acc = 0;
        tile_prefix[0] = 0;
        for (int i = 0; i < N; ++i) {
            int slen = int(cu_seqlens[i + 1] - cu_seqlens[i]);
            acc += (slen + chunk - 1) / chunk;
            tile_prefix[i + 1] = acc;
        }
    }
}

// ==================== Kernel 1: Prepare ====================
template <
    class TmaLoadQ,
    class TmaLoadK,
    class TmaLoadBeta,
    class TmaLoadG,
    class TmaLoadDtBias,
    class TmaStoreWsKD, class TmaStoreWsQD, class TmaStoreWsKR,
    class TmaStoreWsGT, class TmaStoreWsINV, class TmaStoreWsMqk,
    int CHUNK,
    int D,
    int NumThreads,
    bool IsVarlen = true
>
__global__ void __launch_bounds__(NumThreads, 8) _flash_kda_fwd_prepare(
    CUTE_GRID_CONSTANT TmaLoadQ const tma_load_q,
    CUTE_GRID_CONSTANT TmaLoadK const tma_load_k,
    CUTE_GRID_CONSTANT TmaLoadBeta const tma_load_beta,
    CUTE_GRID_CONSTANT TmaLoadG const tma_load_g,
    CUTE_GRID_CONSTANT TmaLoadDtBias const tma_load_dt_bias,
    CUTE_GRID_CONSTANT TmaStoreWsKD const tma_store_ws_kd,
    CUTE_GRID_CONSTANT TmaStoreWsQD const tma_store_ws_qd,
    CUTE_GRID_CONSTANT TmaStoreWsKR const tma_store_ws_kr,
    CUTE_GRID_CONSTANT TmaStoreWsGT const tma_store_ws_gt,
    CUTE_GRID_CONSTANT TmaStoreWsINV const tma_store_ws_inv,
    CUTE_GRID_CONSTANT TmaStoreWsMqk const tma_store_ws_mqk,
    float scale,
    int T_total,
    int H,
    int N,
    int64_t const* cu_seqlens,
    int total_tiles,
    float const* A_log_ptr,
    float gate_scale,
    int const* tile_prefix
) {
    // --- constants
    using BF16 = cutlass::bfloat16_t;
    using Layouts = K1Layouts<D, CHUNK>;
    using MMALayout = typename Layouts::MMALayout;
    using QKLayout = typename Layouts::QKLayout;
    using GLayout = typename Layouts::GLayout;
    using BetaSmemLayout = typename Layouts::BetaSmemLayout;
    using GTotalLayout = typename Layouts::GTotalLayout;
    using LMLayout = typename Layouts::LMLayout;
    using LF32Layout = typename Layouts::LF32Layout;
    using TransposedLMLayout = typename Layouts::TransposedLMLayout;
    using TMAQKLayout = typename Layouts::TMAQKLayout;
    using TMABetaSmemLayout = typename Layouts::TMABetaSmemLayout;
    using TMAVOLayout = typename Layouts::TMAVOLayout;
    using TMALMLayout = typename Layouts::TMALMLayout;
    using TMAGTotalSmemLayout = typename Layouts::TMAGTotalSmemLayout;
    constexpr uint32_t kTmaTransactionBytes =
        uint32_t(cute::cosize_v<QKLayout>) * uint32_t(3 * sizeof(BF16)) +  // q + k + g_bf16
        uint32_t(32) * uint32_t(sizeof(BF16)) +  // beta (bf16, sigmoid fused)
        uint32_t(D) * uint32_t(sizeof(float));  // dt_bias

    // --- shared memory
    extern __shared__ __align__(128) unsigned char shared_mem[];
    using SharedStorageT = SharedStorageK1<Layouts>;
    SharedStorageT& shared_storage = *reinterpret_cast<SharedStorageT*>(shared_mem);

    // --- per-CTA tile info
    int global_tile_idx = blockIdx.x;
    int head_idx = blockIdx.y;
    int seq_idx, tiles_before, local_t;
    int64_t bos, eos;
    int seq_len, t_tiles_this_seq;

    if constexpr (IsVarlen) {
        int lo = 0, hi = N;
        while (lo + 1 < hi) {
            int mid = (lo + hi) >> 1;
            if (tile_prefix[mid] <= global_tile_idx) lo = mid;
            else hi = mid;
        }
        seq_idx = lo;
        tiles_before = tile_prefix[lo];
        local_t = global_tile_idx - tiles_before;
        bos = cu_seqlens[seq_idx];
        eos = cu_seqlens[seq_idx + 1];
    } else {
        int T_seq = T_total / N;
        int tiles_per_seq = (T_seq + CHUNK - 1) / CHUNK;
        seq_idx = global_tile_idx / tiles_per_seq;
        tiles_before = seq_idx * tiles_per_seq;
        local_t = global_tile_idx - tiles_before;
        bos = seq_idx * T_seq;
        eos = bos + T_seq;
    }
    seq_len = int(eos - bos);
    t_tiles_this_seq = (seq_len + CHUNK - 1) / CHUNK;
    // Early exit for excess CTAs (total_tiles is an upper bound)
    if (local_t >= t_tiles_this_seq) return;
    // --- TMA load inputs (single-shot, no pipeline)
    // Only thread 0 issues TMA loads (not elect_one_sync which is per-warp)
    if (threadIdx.x == 0) {
        using BarrierType = cutlass::arch::ClusterTransactionBarrier::ValueType;
        shared_storage.tma_load_barrier.init(1);
        cutlass::arch::fence_barrier_init();  // generic init -> visible to async proxy (TMA complete-tx)
        shared_storage.tma_load_barrier.arrive_and_expect_tx(kTmaTransactionBytes);

        Tensor g_q = tma_load_q.get_tma_tensor(make_shape(H, T_total, D));
        Tensor g_k = tma_load_k.get_tma_tensor(make_shape(H, T_total, D));
        Tensor g_beta = tma_load_beta.get_tma_tensor(make_shape(H * T_total));

        auto cta_tma_load_q = tma_load_q.get_slice(Int<0>{});
        auto cta_tma_load_k = tma_load_k.get_slice(Int<0>{});
        auto cta_tma_load_beta = tma_load_beta.get_slice(Int<0>{});

        auto qk_off = g_q.layout()(head_idx, int(bos) + local_t * CHUNK, 0);
        auto tile_shape_3d = make_shape(Int<1>{}, Int<CHUNK>{}, Int<D>{});
        auto tile_stride_3d = stride(g_q.layout());
        Tensor g_q_tile = make_tensor(g_q.data() + qk_off, make_layout(tile_shape_3d, tile_stride_3d));
        Tensor g_k_tile = make_tensor(g_k.data() + qk_off, make_layout(tile_shape_3d, tile_stride_3d));

        int beta_linear = head_idx * T_total + (int(bos) + local_t * CHUNK);
        int beta_aligned = beta_linear & ~7;
        auto beta_off = g_beta.layout()(beta_aligned);
        Tensor g_beta_tile = make_tensor(g_beta.data() + beta_off, BetaSmemLayout{});

        Tensor s_q_tile = make_tensor(make_smem_ptr(shared_storage.q.begin()), TMAQKLayout{});
        Tensor s_k_tile = make_tensor(make_smem_ptr(shared_storage.k.begin()), TMAQKLayout{});
        Tensor s_beta_tile = make_tensor(make_smem_ptr(shared_storage.beta.begin()), TMABetaSmemLayout{});

        cute::copy(tma_load_q.with(reinterpret_cast<BarrierType&>(shared_storage.tma_load_barrier)),
            cta_tma_load_q.partition_S(g_q_tile), cta_tma_load_q.partition_D(s_q_tile));
        cute::copy(tma_load_k.with(reinterpret_cast<BarrierType&>(shared_storage.tma_load_barrier)),
            cta_tma_load_k.partition_S(g_k_tile), cta_tma_load_k.partition_D(s_k_tile));
        cute::copy(tma_load_beta.with(reinterpret_cast<BarrierType&>(shared_storage.tma_load_barrier)),
            cta_tma_load_beta.partition_S(g_beta_tile), cta_tma_load_beta.partition_D(s_beta_tile));

        // TMA load g_bf16 (same gmem layout as q/k)
        Tensor g_g = tma_load_g.get_tma_tensor(make_shape(H, T_total, D));
        auto cta_tma_load_g = tma_load_g.get_slice(Int<0>{});
        Tensor g_g_tile = make_tensor(g_g.data() + qk_off, make_layout(tile_shape_3d, tile_stride_3d));
        Tensor s_g_bf16_tile = make_tensor(make_smem_ptr(shared_storage.g_bf16.begin()), TMAQKLayout{});
        cute::copy(tma_load_g.with(reinterpret_cast<BarrierType&>(shared_storage.tma_load_barrier)),
            cta_tma_load_g.partition_S(g_g_tile), cta_tma_load_g.partition_D(s_g_bf16_tile));

        // TMA load dt_bias [H, D] → [D] slice for current head
        Tensor g_dt = tma_load_dt_bias.get_tma_tensor(make_shape(H, D));
        auto cta_tma_load_dt = tma_load_dt_bias.get_slice(Int<0>{});
        auto dt_off = g_dt.layout()(head_idx, 0);
        Tensor g_dt_tile = make_tensor(g_dt.data() + dt_off,
            make_layout(make_shape(Int<1>{}, Int<D>{}), stride(g_dt.layout())));
        Tensor s_dt_tile = make_tensor(make_smem_ptr(shared_storage.dt_bias.begin()), TMAGTotalSmemLayout{});
        cute::copy(tma_load_dt_bias.with(reinterpret_cast<BarrierType&>(shared_storage.tma_load_barrier)),
            cta_tma_load_dt.partition_S(g_dt_tile), cta_tma_load_dt.partition_D(s_dt_tile));
    }

    // --- Compute a_log_exp (overlaps with TMA)
    float a_log_exp = expf(A_log_ptr[head_idx]);
    // --- Wait for TMA (q, k, beta, g_bf16, dt_bias)
    __syncthreads();
    shared_storage.tma_load_barrier.wait(0);
    cutlass::arch::fence_view_async_shared();
    __syncthreads();

    // --- QK L2 Normalization ---
    int compute_tid = threadIdx.x;
    {
        constexpr int ELEMS_PER_THREAD = 8;
        constexpr int THREADS_PER_ROW = D / ELEMS_PER_THREAD;  // 16
        int my_row = threadIdx.x / THREADS_PER_ROW;
        int my_col = (threadIdx.x % THREADS_PER_ROW) * ELEMS_PER_THREAD;

        BF16* q_smem = shared_storage.q.begin();
        BF16* k_smem = shared_storage.k.begin();

        float q_vals[ELEMS_PER_THREAD], k_vals[ELEMS_PER_THREAD];
        float q_sq = 0.0f, k_sq = 0.0f;

        #pragma unroll
        for (int i = 0; i < ELEMS_PER_THREAD; ++i) {
            float qv = bf16_to_f32(q_smem[my_row * D + my_col + i]);
            float kv = bf16_to_f32(k_smem[my_row * D + my_col + i]);
            q_vals[i] = qv;
            k_vals[i] = kv;
            q_sq += qv * qv;
            k_sq += kv * kv;
        }

        #pragma unroll
        for (int delta = 8; delta >= 1; delta >>= 1) {
            q_sq += __shfl_xor_sync(0xFFFFFFFF, q_sq, delta);
            k_sq += __shfl_xor_sync(0xFFFFFFFF, k_sq, delta);
        }

        float q_inv = rsqrtf(q_sq + 1e-6f);
        float k_inv = rsqrtf(k_sq + 1e-6f);

        #pragma unroll
        for (int i = 0; i < ELEMS_PER_THREAD; ++i) {
            q_smem[my_row * D + my_col + i] = BF16(q_vals[i] * q_inv);
            k_smem[my_row * D + my_col + i] = BF16(k_vals[i] * k_inv);
        }
    }
    __syncthreads();

    // --- Fused gate activation + cumsum + k tail zero-fill ---
    // Threads 0-127: gate(g_bf16 + dt_bias) → cumulative sum, eliminates raw-g smem round-trip
    // Threads 128-255: zero k for tail rows
    {
        int actual_len = min(CHUNK, seq_len - local_t * CHUNK);
        if (compute_tid < 128) {
            int col = compute_tid;
            BF16 const* g_bf16_smem = shared_storage.g_bf16.begin();
            float dt = shared_storage.dt_bias.begin()[col];
            float* g_smem = shared_storage.g.begin();
            float sum = 0.0f;
            #pragma unroll
            for (int row = 0; row < CHUNK; ++row) {
                float g_val;
                if (row < actual_len) {
                    g_val = bf16_to_f32(g_bf16_smem[row * D + col]) + dt;
                    g_val = a_log_exp * g_val;
                    g_val = gate_scale * sigmoid_tanh_approx_f32(g_val);
                } else {
                    g_val = 0.0f;
                }
                sum += g_val;
                g_smem[row * D + col] = sum;
            }
            shared_storage.g_total.begin()[col] = sum;
        } else {
            int col = compute_tid - 128;
            BF16* k_smem = shared_storage.k.begin();
            for (int row = actual_len; row < CHUNK; ++row) {
                k_smem[row * D + col] = BF16(0);
            }
        }
    }
    __syncthreads();

    Tensor q_tile = make_tensor(make_smem_ptr(shared_storage.q.begin()), QKLayout{});
    Tensor k_tile = make_tensor(make_smem_ptr(shared_storage.k.begin()), QKLayout{});
    Tensor g_tile = make_tensor(make_smem_ptr(shared_storage.g.begin()), GLayout{});
    Tensor beta_tile = make_tensor(make_smem_ptr(shared_storage.beta.begin()), BetaSmemLayout{});
    int beta_smem_offset = (head_idx * T_total + int(bos) + local_t * CHUNK) & 7;

    Tensor k_restored = make_tensor(make_smem_ptr(shared_storage.k_restored.begin()), MMALayout{});
    Tensor k_decayed = make_tensor(make_smem_ptr(shared_storage.k_decayed.begin()), MMALayout{});
    Tensor q_decayed = make_tensor(make_smem_ptr(shared_storage.q_decayed.begin()), MMALayout{});
    Tensor k_inv = make_tensor(make_smem_ptr(shared_storage.k_inv.begin()), MMALayout{});
    Tensor g_total = make_tensor(make_smem_ptr(shared_storage.g_total.begin()), GTotalLayout{});

    // exp_g_total: compute exp(g_total) in smem before decay_apply
    if (compute_tid < 128) {
        float x = g_total(compute_tid);
        g_total(compute_tid) = ex2_approx_ftz_f32(x);
    }
    __syncthreads();

// decay_apply
    if (compute_tid < 256) {
        static_assert(D % 64 == 0);
        static_assert(CHUNK % 8 == 0);

        int lane = compute_tid % 32;
        int warp_id = compute_tid / 32;
        int g = lane / 4;
        int t = lane % 4;

        auto vec8_2d = make_shape(_1{}, _8{});
        auto vec8_1d = make_shape(_8{});
        auto thr2_2d = make_shape(_1{}, _2{});
        auto thr2_1d = make_shape(_2{});

        constexpr int N_M = CHUNK / 8;
        constexpr int N_N = D / 64;
        constexpr int N_TILES = N_M * N_N;

        float reg_g[N_TILES][2];
        BF16  reg_q[N_TILES][2];
        BF16  reg_k[N_TILES][2];
        float reg_gt[N_TILES][2];

        #pragma unroll
        for (int m_blk = 0; m_blk < CHUNK; m_blk += 8) {
            #pragma unroll
            for (int n_blk = 0; n_blk < D; n_blk += 64) {
                int tile_idx = (m_blk / 8) * N_N + (n_blk / 64);
                int row = m_blk + ((warp_id + g) % 8);
                int col_base = n_blk + g * 8;
                int col_tile = col_base / 8;

                Tensor tile_g  = local_tile(g_tile, vec8_2d, make_coord(row, col_tile));
                Tensor tile_q  = local_tile(q_tile, vec8_2d, make_coord(row, col_tile));
                Tensor tile_k  = local_tile(k_tile, vec8_2d, make_coord(row, col_tile));
                Tensor tile_gt = local_tile(g_total, vec8_1d, make_coord(col_tile));

                Tensor s_g  = local_tile(tile_g,  thr2_2d, make_coord(0, t));
                Tensor s_q  = local_tile(tile_q,  thr2_2d, make_coord(0, t));
                Tensor s_k  = local_tile(tile_k,  thr2_2d, make_coord(0, t));
                Tensor s_gt = local_tile(tile_gt, thr2_1d, make_coord(t));

                Tensor r_g  = make_tensor_like<float>(s_g);
                Tensor r_q  = make_tensor_like<BF16>(s_q);
                Tensor r_k  = make_tensor_like<BF16>(s_k);
                Tensor r_gt = make_tensor_like<float>(s_gt);

                cute::copy(AutoVectorizingCopy{}, s_g, r_g);
                cute::copy(AutoVectorizingCopy{}, s_q, r_q);
                cute::copy(AutoVectorizingCopy{}, s_k, r_k);
                cute::copy(AutoVectorizingCopy{}, s_gt, r_gt);

                #pragma unroll
                for (int v = 0; v < 2; ++v) {
                    reg_g[tile_idx][v]  = r_g(0, v);
                    reg_q[tile_idx][v]  = r_q(0, v);
                    reg_k[tile_idx][v]  = r_k(0, v);
                    reg_gt[tile_idx][v] = r_gt(v);
                }
            }
        }

        // Sync before writing to union'd smem (q/k/g → k_decayed/q_decayed/k_inv)
        // Safe: all 256 threads enter this if block (compute_tid < 256 always true)
        __syncthreads();

        #pragma unroll
        for (int m_blk = 0; m_blk < CHUNK; m_blk += 8) {
            #pragma unroll
            for (int n_blk = 0; n_blk < D; n_blk += 64) {
                int tile_idx = (m_blk / 8) * N_N + (n_blk / 64);
                int row = m_blk + ((warp_id + g) % 8);
                int col_base = n_blk + g * 8;
                int col_tile = col_base / 8;

                Tensor tile_qd = local_tile(q_decayed, vec8_2d, make_coord(row, col_tile));
                Tensor tile_kd = local_tile(k_decayed, vec8_2d, make_coord(row, col_tile));
                Tensor tile_kr = local_tile(k_restored, vec8_2d, make_coord(row, col_tile));
                Tensor tile_ki = local_tile(k_inv, vec8_2d, make_coord(row, col_tile));

                Tensor s_qd = local_tile(tile_qd, thr2_2d, make_coord(0, t));
                Tensor s_kd = local_tile(tile_kd, thr2_2d, make_coord(0, t));
                Tensor s_kr = local_tile(tile_kr, thr2_2d, make_coord(0, t));
                Tensor s_ki = local_tile(tile_ki, thr2_2d, make_coord(0, t));

                Tensor r_qd = make_tensor_like<BF16>(s_qd);
                Tensor r_kd = make_tensor_like<BF16>(s_kd);
                #pragma unroll
                for (int v = 0; v < 2; ++v) {
                    float g = reg_g[tile_idx][v];
                    BF16 q = reg_q[tile_idx][v];
                    BF16 k = reg_k[tile_idx][v];
                    BF16 exp_cumsum = BF16(ex2_approx_ftz_f32(g));
                    r_qd(0, v) = q * exp_cumsum * BF16(scale);
                    r_kd(0, v) = k * exp_cumsum;
                }
                cute::copy(AutoVectorizingCopy{}, r_qd, s_qd);
                cute::copy(AutoVectorizingCopy{}, r_kd, s_kd);

                Tensor r_ki = make_tensor_like<BF16>(s_ki);
                Tensor r_kr = make_tensor_like<BF16>(s_kr);
                #pragma unroll
                for (int v = 0; v < 2; ++v) {
                    float g = reg_g[tile_idx][v];
                    BF16 k = reg_k[tile_idx][v];
                    BF16 inv_cumsum = BF16(ex2_approx_ftz_f32(-g));
                    r_ki(0, v) = k * inv_cumsum;
                    r_kr(0, v) = k * inv_cumsum * BF16(reg_gt[tile_idx][v]);
                }
                cute::copy(AutoVectorizingCopy{}, r_ki, s_ki);
                cute::copy(AutoVectorizingCopy{}, r_kr, s_kr);
            }
        }

    }
    __syncthreads();

    Tensor L_fp32 = make_tensor(make_smem_ptr(shared_storage.L.begin()), LF32Layout{});
    Tensor Mqk = make_tensor(make_smem_ptr(shared_storage.Mqk.begin()), LMLayout{});

// L_Mqk
    if (compute_tid < 32) {
        mma_m16n16_bf16bf16fp32_1warp(k_decayed, k_inv, L_fp32, compute_tid);
    } else if (compute_tid >= 32 && compute_tid < 64) {
        mma_m16n16_bf16bf16bf16_1warp(q_decayed, k_inv, Mqk, compute_tid - 32);
    }
    __syncthreads();

    Tensor INV = make_tensor(make_smem_ptr(shared_storage.INV.begin()), LMLayout{});
    // Merge matrix M is staged into the (dead) k_inv smem buffer.
    Tensor M_bf16 = make_tensor(make_smem_ptr(shared_storage.k_inv.begin()), LMLayout{});

// tril L (beta applied) + tril Mqk (merged, same thread same element)
    if (compute_tid < 256) {
        const int col_block_size = 8;
        int block_idx = compute_tid / (CHUNK * col_block_size);
        int i = (compute_tid / col_block_size) % CHUNK;
        int j = compute_tid % col_block_size + block_idx * col_block_size;
        if (i <= j) {
            L_fp32(i, j) = 0.0f;
        } else {
            L_fp32(i, j) = L_fp32(i, j) * sigmoid_tanh_approx_f32(float(beta_tile(beta_smem_offset + i)));
        }
        if (i < j) {
            Mqk(i, j) = BF16::bitcast(0);
        }
    }
    __syncthreads();

// inv (8x8 fp32 forward substitution + 16x16 bf16-HMMA merge, fused in registers)
    inv_fwd_subst_fused_1warp(L_fp32, M_bf16, INV, compute_tid);
    // Fence + sync combined: completion + TMA visibility
    cutlass::arch::fence_view_async_shared();
    __syncthreads();
    if (threadIdx.x == 0) {
        int ws_idx = head_idx * total_tiles + global_tile_idx;
        // Store k_decayed [CHUNK, D] bf16
        {
            auto g_ws = tma_store_ws_kd.get_tma_tensor(make_shape(H * total_tiles, CHUNK, D));
            auto ws_off = g_ws.layout()(ws_idx, 0, 0);
            Tensor g_ws_tile = make_tensor(g_ws.data() + ws_off,
                make_layout(make_shape(Int<1>{}, Int<CHUNK>{}, Int<D>{}), stride(g_ws.layout())));
            Tensor s_kd = make_tensor(make_smem_ptr(shared_storage.k_decayed.begin()), TMAVOLayout{});
            auto cta_tma = tma_store_ws_kd.get_slice(Int<0>{});
            cute::copy(tma_store_ws_kd, cta_tma.partition_S(s_kd), cta_tma.partition_D(g_ws_tile));
            tma_store_arrive();
        }
        // Store q_decayed
        {
            auto g_ws = tma_store_ws_qd.get_tma_tensor(make_shape(H * total_tiles, CHUNK, D));
            auto ws_off = g_ws.layout()(ws_idx, 0, 0);
            Tensor g_ws_tile = make_tensor(g_ws.data() + ws_off,
                make_layout(make_shape(Int<1>{}, Int<CHUNK>{}, Int<D>{}), stride(g_ws.layout())));
            Tensor s_qd = make_tensor(make_smem_ptr(shared_storage.q_decayed.begin()), TMAVOLayout{});
            auto cta_tma = tma_store_ws_qd.get_slice(Int<0>{});
            cute::copy(tma_store_ws_qd, cta_tma.partition_S(s_qd), cta_tma.partition_D(g_ws_tile));
            tma_store_arrive();
        }
        // Store k_restored
        {
            auto g_ws = tma_store_ws_kr.get_tma_tensor(make_shape(H * total_tiles, CHUNK, D));
            auto ws_off = g_ws.layout()(ws_idx, 0, 0);
            Tensor g_ws_tile = make_tensor(g_ws.data() + ws_off,
                make_layout(make_shape(Int<1>{}, Int<CHUNK>{}, Int<D>{}), stride(g_ws.layout())));
            Tensor s_kr = make_tensor(make_smem_ptr(shared_storage.k_restored.begin()), TMAVOLayout{});
            auto cta_tma = tma_store_ws_kr.get_slice(Int<0>{});
            cute::copy(tma_store_ws_kr, cta_tma.partition_S(s_kr), cta_tma.partition_D(g_ws_tile));
            tma_store_arrive();
        }
        // Store g_total [D] float
        {
            auto g_ws = tma_store_ws_gt.get_tma_tensor(make_shape(H * total_tiles, D));
            auto ws_off = g_ws.layout()(ws_idx, 0);
            Tensor g_ws_tile = make_tensor(g_ws.data() + ws_off,
                make_layout(make_shape(Int<1>{}, Int<D>{}), stride(g_ws.layout())));
            Tensor s_gt = make_tensor(make_smem_ptr(shared_storage.g_total.begin()), TMAGTotalSmemLayout{});
            auto cta_tma = tma_store_ws_gt.get_slice(Int<0>{});
            cute::copy(tma_store_ws_gt, cta_tma.partition_S(s_gt), cta_tma.partition_D(g_ws_tile));
            tma_store_arrive();
        }
        // Store INV [CHUNK, CHUNK] bf16
        {
            auto g_ws = tma_store_ws_inv.get_tma_tensor(make_shape(H * total_tiles, CHUNK, CHUNK));
            auto ws_off = g_ws.layout()(ws_idx, 0, 0);
            Tensor g_ws_tile = make_tensor(g_ws.data() + ws_off,
                make_layout(make_shape(Int<1>{}, Int<CHUNK>{}, Int<CHUNK>{}), stride(g_ws.layout())));
            Tensor s_inv = make_tensor(make_smem_ptr(shared_storage.INV.begin()), TMALMLayout{});
            auto cta_tma = tma_store_ws_inv.get_slice(Int<0>{});
            cute::copy(tma_store_ws_inv, cta_tma.partition_S(s_inv), cta_tma.partition_D(g_ws_tile));
            tma_store_arrive();
        }
        // Store Mqk [CHUNK, CHUNK] bf16
        {
            auto g_ws = tma_store_ws_mqk.get_tma_tensor(make_shape(H * total_tiles, CHUNK, CHUNK));
            auto ws_off = g_ws.layout()(ws_idx, 0, 0);
            Tensor g_ws_tile = make_tensor(g_ws.data() + ws_off,
                make_layout(make_shape(Int<1>{}, Int<CHUNK>{}, Int<CHUNK>{}), stride(g_ws.layout())));
            Tensor s_mqk = make_tensor(make_smem_ptr(shared_storage.Mqk.begin()), TMALMLayout{});
            auto cta_tma = tma_store_ws_mqk.get_slice(Int<0>{});
            cute::copy(tma_store_ws_mqk, cta_tma.partition_S(s_mqk), cta_tma.partition_D(g_ws_tile));
            tma_store_arrive();
        }
    }
    tma_store_wait<0>();
    __syncthreads();
}
'''},
    {"op": "create", "file": "fla-prefill/prefill_kernels/flashkda/csrc/smxx/fwd_kernel2.cuh", "content": r'''// Ported from csrc/smxx/fwd_kernel2.cuh
//
// Verbatim except for package-relative import paths.
#pragma once

// TMA_DISABLE_ALL: when defined, disable load/store warps entirely
// and let MMA warps work without pipeline synchronization
// #define TMA_DISABLE_ALL

#include "utils.cuh"

template <int D, int CHUNK = 16>
struct K2Layouts {
    using MMALayout = decltype(tile_to_shape(
        GMMA::Layout_K_INTER_Atom<cute::bfloat16_t>{},
        make_shape(Int<CHUNK>{}, Int<D>{}),
        LayoutLeft{}
    ));
    using TransposedMMALayout = decltype(tile_to_shape(
        GMMA::Layout_MN_INTER_Atom<cute::bfloat16_t>{},
        make_shape(Int<D>{}, Int<CHUNK>{}),
        LayoutRight{}
    ));
    using VOLayout = MMALayout;
    using TransposedVOLayout = TransposedMMALayout;
    using BetaSmemLayout = Layout<Shape<Int<32>>, Stride<Int<1>>>;
    using StateSmemLayout = decltype(tile_to_shape(
        GMMA::Layout_K_INTER_Atom<cute::bfloat16_t>{},
        make_shape(Int<D>{}, Int<D>{}),
        LayoutLeft{}
    ));
    using TransposedStateSmemLayout = decltype(tile_to_shape(
        GMMA::Layout_MN_INTER_Atom<cute::bfloat16_t>{},
        make_shape(Int<D>{}, Int<D>{}),
        LayoutRight{}
    ));
    using GTotalLayout = Layout<Shape<Int<D>>, Stride<Int<1>>>;
    using LMLayout = decltype(tile_to_shape(
        GMMA::Layout_K_INTER_Atom<cute::bfloat16_t>{},
        make_shape(Int<CHUNK>{}, Int<CHUNK>{}),
        LayoutLeft{}
    ));

    using TMABetaSmemLayout = BetaSmemLayout;  // 1D TMA, no dummy dim
    using TMAVOLayout = decltype(composition(
        VOLayout{}.layout_a(),
        VOLayout{}.offset(),
        prepend(VOLayout{}.layout_b())
    ));
    using TMAStateSmemLayout = decltype(composition(
        StateSmemLayout{}.layout_a(),
        StateSmemLayout{}.offset(),
        prepend(StateSmemLayout{}.layout_b())
    ));
    using TMALMLayout = decltype(composition(
        LMLayout{}.layout_a(),
        LMLayout{}.offset(),
        prepend(LMLayout{}.layout_b())
    ));
    using TMAGTotalSmemLayout = decltype(prepend(GTotalLayout{}));

    // FP32 state layout (K_SW32 atom, same 8x8 atom structure as K_INTER bf16)
    using FP32StateSmemLayout = decltype(tile_to_shape(
        GMMA::Layout_K_SW32_Atom<float>{},
        make_shape(Int<D>{}, Int<D>{}),
        LayoutLeft{}
    ));
    using TMAFP32StateSmemLayout = decltype(composition(
        FP32StateSmemLayout{}.layout_a(),
        FP32StateSmemLayout{}.offset(),
        prepend(FP32StateSmemLayout{}.layout_b())
    ));
};

template <class Layouts, int InputStages, int OutputStages>
struct SharedStorageK2 {
    using BF16 = cutlass::bfloat16_t;
    using VOLayout = typename Layouts::VOLayout;
    using BetaSmemLayout = typename Layouts::BetaSmemLayout;
    using StateSmemLayout = typename Layouts::StateSmemLayout;
    using GTotalLayout = typename Layouts::GTotalLayout;
    using LMLayout = typename Layouts::LMLayout;
    using MMALayout = typename Layouts::MMALayout;

    alignas(128) cute::ArrayEngine<BF16, cute::cosize_v<StateSmemLayout>> state_acc;

    struct InputStorage {
        alignas(128) cute::ArrayEngine<BF16, cute::cosize_v<VOLayout>> v;
        alignas(128) cute::ArrayEngine<BF16, cute::cosize_v<BetaSmemLayout>> beta;
        alignas(128) cute::ArrayEngine<BF16, cute::cosize_v<MMALayout>> k_decayed;
        alignas(128) cute::ArrayEngine<BF16, cute::cosize_v<MMALayout>> q_decayed;
        alignas(128) cute::ArrayEngine<BF16, cute::cosize_v<MMALayout>> k_restored;
        alignas(128) cute::ArrayEngine<float, cute::cosize_v<GTotalLayout>> g_total;
        alignas(128) cute::ArrayEngine<BF16, cute::cosize_v<LMLayout>> INV;
        alignas(128) cute::ArrayEngine<BF16, cute::cosize_v<LMLayout>> Mqk;
    };

    struct OutputStorage {
        alignas(128) cute::ArrayEngine<BF16, cute::cosize_v<VOLayout>> out;
    };

    // Anonymous union: pipeline buffers share space with fp32 state conversion buffer.
    // FP32 state load/store happens before/after the pipeline loop, so no overlap.
    union {
        struct {
            InputStorage input[InputStages];
            OutputStorage output[OutputStages];
        };
        alignas(128) char state_fp32_buf[cute::cosize_v<StateSmemLayout> * sizeof(float)];
    };

    typename cutlass::PipelineTmaAsync<InputStages>::SharedStorage load_pipeline;
    typename cutlass::PipelineAsync<OutputStages>::SharedStorage store_pipeline;
    alignas(16) cutlass::arch::ClusterTransactionBarrier state_acc_tma_barrier;
};

// ==================== Kernel 2: Recurrence ====================
template <
    class TmaLoadV,
    class TmaLoadBeta,
    class TmaLoadWsKD, class TmaLoadWsQD, class TmaLoadWsKR,
    class TmaLoadWsGT, class TmaLoadWsINV, class TmaLoadWsMqk,
    class TmaLoadState,
    class TmaStoreState,
    class TmaStoreOut,
    int CHUNK,
    int D,
    int InputStages,
    int OutputStages,
    int NumThreads,
    bool HasStateIn = true,
    bool HasStateOut = true,
    bool StateFP32 = false,
    bool IsVarlen = true
>
__global__ void __launch_bounds__(NumThreads) _flash_kda_fwd_recurrence(
    CUTE_GRID_CONSTANT TmaLoadV const tma_load_v,
    CUTE_GRID_CONSTANT TmaLoadBeta const tma_load_beta,
    CUTE_GRID_CONSTANT TmaLoadWsKD const tma_load_ws_kd,
    CUTE_GRID_CONSTANT TmaLoadWsQD const tma_load_ws_qd,
    CUTE_GRID_CONSTANT TmaLoadWsKR const tma_load_ws_kr,
    CUTE_GRID_CONSTANT TmaLoadWsGT const tma_load_ws_gt,
    CUTE_GRID_CONSTANT TmaLoadWsINV const tma_load_ws_inv,
    CUTE_GRID_CONSTANT TmaLoadWsMqk const tma_load_ws_mqk,
    CUTE_GRID_CONSTANT TmaLoadState const tma_load_initial_state,
    CUTE_GRID_CONSTANT TmaStoreState const tma_store_final_state,
    CUTE_GRID_CONSTANT TmaStoreOut const tma_store_out,
    cutlass::bfloat16_t* out_raw_ptr,
    int T_total,
    int H,
    int N,
    int64_t const* cu_seqlens,
    int total_tiles
) {
    using BF16 = cutlass::bfloat16_t;
    using FP16 = cutlass::half_t;
    using Layouts = K2Layouts<D, CHUNK>;
    using MMALayout = typename Layouts::MMALayout;
    using TransposedMMALayout = typename Layouts::TransposedMMALayout;
    using VOLayout = typename Layouts::VOLayout;
    using TransposedVOLayout = typename Layouts::TransposedVOLayout;
    using BetaSmemLayout = typename Layouts::BetaSmemLayout;
    using StateSmemLayout = typename Layouts::StateSmemLayout;
    using TransposedStateSmemLayout = typename Layouts::TransposedStateSmemLayout;
    using GTotalLayout = typename Layouts::GTotalLayout;
    using LMLayout = typename Layouts::LMLayout;
    using TMAVOLayout = typename Layouts::TMAVOLayout;
    using TMABetaSmemLayout = typename Layouts::TMABetaSmemLayout;
    using TMAStateSmemLayout = typename Layouts::TMAStateSmemLayout;
    using TMALMLayout = typename Layouts::TMALMLayout;
    using TMAGTotalSmemLayout = typename Layouts::TMAGTotalSmemLayout;
    constexpr int kWarpSize = 32;
    constexpr int kComputeThreads = 128;

    // Transaction bytes: v + beta + k_decayed + q_decayed + k_restored + g_total + INV + Mqk
    constexpr uint32_t kTmaTransactionBytes =
#ifndef TMA_DISABLE_ALL
        uint32_t(cute::cosize_v<VOLayout>) * uint32_t(sizeof(BF16)) +
        uint32_t(32) * uint32_t(sizeof(BF16)) +  // beta (bf16, sigmoid fused)
        uint32_t(cute::cosize_v<MMALayout>) * uint32_t(sizeof(BF16)) * 3 +  // k_decayed, q_decayed, k_restored
        uint32_t(cute::cosize_v<GTotalLayout>) * uint32_t(sizeof(float)) +    // g_total
        uint32_t(cute::cosize_v<LMLayout>) * uint32_t(sizeof(BF16)) * 2 +    // INV, Mqk
#endif
        0u;

    // --- shared memory
    extern __shared__ __align__(128) unsigned char shared_mem[];
    using SharedStorageT = SharedStorageK2<Layouts, InputStages, OutputStages>;
    SharedStorageT& shared_storage = *reinterpret_cast<SharedStorageT*>(shared_mem);

    // --- warp specialization
    int warp_id = threadIdx.x / kWarpSize;
    WarpRole warp_role = WarpRole::NonParticipant;
    if (warp_id < kComputeThreads / kWarpSize) {
        warp_role = WarpRole::MMA;
    } else if (warp_id < kComputeThreads / kWarpSize + 1) {
        warp_role = WarpRole::LOAD_QKG;
    } else if (warp_id < kComputeThreads / kWarpSize + 2) {
        warp_role = WarpRole::STORE;
    }

#ifndef TMA_DISABLE_ALL
    using LoadPipelineState = cutlass::PipelineState<InputStages>;
    using LoadPipeline = cutlass::PipelineTmaAsync<InputStages>;
    LoadPipeline load_pipeline = make_load_pipeline<InputStages>(
        shared_storage.load_pipeline,
        kTmaTransactionBytes,
        warp_role, 1, kComputeThreads
    );
    using StorePipelineState = cutlass::PipelineState<OutputStages>;
    using StorePipeline = cutlass::PipelineAsync<OutputStages>;
    StorePipeline store_pipeline = make_store_pipeline<OutputStages>(
        shared_storage.store_pipeline,
        warp_role, kComputeThreads, 1
    );
#endif

    // --- per-block sequence info
    int seq_idx  = blockIdx.x;
    int head_idx = blockIdx.y;
    int64_t bos, eos;
    int tile_base;

    if constexpr (IsVarlen) {
        bos = cu_seqlens[seq_idx];
        eos = cu_seqlens[seq_idx + 1];
        // Compute tile_base via linear scan (no host-precomputed table)
        tile_base = 0;
        for (int i = 0; i < seq_idx; i++) {
            tile_base += (int(cu_seqlens[i + 1] - cu_seqlens[i]) + CHUNK - 1) / CHUNK;
        }
    } else {
        int T_seq = T_total / N;
        bos = seq_idx * T_seq;
        eos = bos + T_seq;
        tile_base = seq_idx * ((T_seq + CHUNK - 1) / CHUNK);
    }
    int seq_len  = int(eos - bos);
    int t_tiles  = (seq_len + CHUNK - 1) / CHUNK;
    bool lane_predicate = cute::elect_one_sync();

    // --- Load initial state
#ifndef TMA_DISABLE_ALL
    if constexpr (HasStateIn && !StateFP32) {
        // BF16 state: TMA load directly into state_acc
        if (warp_role == WarpRole::LOAD_QKG && lane_predicate) {
            using BarrierType = cutlass::arch::ClusterTransactionBarrier::ValueType;
            constexpr uint32_t kStateTransactionBytes = cute::cosize_v<StateSmemLayout> * sizeof(BF16);

            shared_storage.state_acc_tma_barrier.init(1);
            cutlass::arch::fence_barrier_init();  // generic init -> visible to async proxy (TMA complete-tx)
            shared_storage.state_acc_tma_barrier.arrive_and_expect_tx(kStateTransactionBytes);

            Tensor g_init = tma_load_initial_state.get_tma_tensor(make_shape(N * H, D, D));
            auto init_off = g_init.layout()(seq_idx * H + head_idx, 0, 0);
            Tensor g_init_tile = make_tensor(g_init.data() + init_off,
                make_layout(make_shape(Int<1>{}, Int<D>{}, Int<D>{}), stride(g_init.layout())));
            Tensor s_state = make_tensor(make_smem_ptr(shared_storage.state_acc.begin()), TMAStateSmemLayout{});

            auto cta_tma_load_state = tma_load_initial_state.get_slice(Int<0>{});
            cute::copy(
                tma_load_initial_state.with(reinterpret_cast<BarrierType&>(shared_storage.state_acc_tma_barrier)),
                cta_tma_load_state.partition_S(g_init_tile),
                cta_tma_load_state.partition_D(s_state)
            );
        }
        __syncthreads();
        shared_storage.state_acc_tma_barrier.wait(0);
        cutlass::arch::fence_view_async_shared();
    } else if constexpr (HasStateIn && StateFP32) {
        // FP32 state: TMA load fp32 into pipeline buffer, then convert to bf16 in state_acc
        using FP32StateSmemLayout = typename Layouts::FP32StateSmemLayout;
        using TMAFP32StateSmemLayout = typename Layouts::TMAFP32StateSmemLayout;

        if (warp_role == WarpRole::LOAD_QKG && lane_predicate) {
            using BarrierType = cutlass::arch::ClusterTransactionBarrier::ValueType;
            constexpr uint32_t kFP32StateTransactionBytes = cute::cosize_v<StateSmemLayout> * sizeof(float);

            shared_storage.state_acc_tma_barrier.init(1);
            cutlass::arch::fence_barrier_init();  // generic init -> visible to async proxy (TMA complete-tx)
            shared_storage.state_acc_tma_barrier.arrive_and_expect_tx(kFP32StateTransactionBytes);

            Tensor g_init = tma_load_initial_state.get_tma_tensor(make_shape(N * H, D, D));
            auto init_off = g_init.layout()(seq_idx * H + head_idx, 0, 0);
            Tensor g_init_tile = make_tensor(g_init.data() + init_off,
                make_layout(make_shape(Int<1>{}, Int<D>{}, Int<D>{}), stride(g_init.layout())));
            Tensor s_fp32 = make_tensor(
                make_smem_ptr(reinterpret_cast<float*>(shared_storage.state_fp32_buf)),
                TMAFP32StateSmemLayout{});

            auto cta_tma_load_state = tma_load_initial_state.get_slice(Int<0>{});
            cute::copy(
                tma_load_initial_state.with(reinterpret_cast<BarrierType&>(shared_storage.state_acc_tma_barrier)),
                cta_tma_load_state.partition_S(g_init_tile),
                cta_tma_load_state.partition_D(s_fp32)
            );
        }
        __syncthreads();
        shared_storage.state_acc_tma_barrier.wait(0);
        cutlass::arch::fence_view_async_shared();

        // All threads: convert fp32 -> bf16 with layout transformation
        smem_cvt_fp32_to_bf16<FP32StateSmemLayout, StateSmemLayout, D, NumThreads>(
            reinterpret_cast<float*>(shared_storage.state_fp32_buf),
            shared_storage.state_acc.begin(),
            threadIdx.x);
        __syncthreads();
    } else {
        // No state in: zero-initialize state_acc
        {
            BF16* buf = shared_storage.state_acc.begin();
            constexpr int kTotal = cute::cosize_v<StateSmemLayout>;
            for (int i = threadIdx.x; i < kTotal; i += NumThreads) {
                buf[i] = BF16(0);
            }
        }
        // generic writes -> visible to async proxy (TMA state store covers t_tiles==0)
        cutlass::arch::fence_view_async_shared();
        __syncthreads();
    }
#endif

#ifndef TMA_DISABLE_ALL
    __syncthreads();

    // --- LOAD warp: issue TMA loads for v, beta, and workspace intermediates
    if (warp_role == WarpRole::LOAD_QKG && lane_predicate) {
        Tensor g_v = tma_load_v.get_tma_tensor(make_shape(H, T_total, D));
        Tensor g_beta = tma_load_beta.get_tma_tensor(make_shape(H * T_total));

        // Workspace gmem tensors
        auto g_ws_kd = tma_load_ws_kd.get_tma_tensor(make_shape(H * total_tiles, CHUNK, D));
        auto g_ws_qd = tma_load_ws_qd.get_tma_tensor(make_shape(H * total_tiles, CHUNK, D));
        auto g_ws_kr = tma_load_ws_kr.get_tma_tensor(make_shape(H * total_tiles, CHUNK, D));
        auto g_ws_gt = tma_load_ws_gt.get_tma_tensor(make_shape(H * total_tiles, D));
        auto g_ws_inv = tma_load_ws_inv.get_tma_tensor(make_shape(H * total_tiles, CHUNK, CHUNK));
        auto g_ws_mqk = tma_load_ws_mqk.get_tma_tensor(make_shape(H * total_tiles, CHUNK, CHUNK));

        LoadPipelineState load_write = cutlass::make_producer_start_state<LoadPipeline>();
        auto cta_tma_load_v = tma_load_v.get_slice(Int<0>{});
        auto cta_tma_load_beta = tma_load_beta.get_slice(Int<0>{});
        auto cta_ws_kd = tma_load_ws_kd.get_slice(Int<0>{});
        auto cta_ws_qd = tma_load_ws_qd.get_slice(Int<0>{});
        auto cta_ws_kr = tma_load_ws_kr.get_slice(Int<0>{});
        auto cta_ws_gt = tma_load_ws_gt.get_slice(Int<0>{});
        auto cta_ws_inv = tma_load_ws_inv.get_slice(Int<0>{});
        auto cta_ws_mqk = tma_load_ws_mqk.get_slice(Int<0>{});

        for (int t = 0; t < t_tiles; ++t) {
            load_pipeline.producer_acquire(load_write);
            using LoadBarrierType = typename LoadPipeline::ProducerBarrierType;
            LoadBarrierType* tma_barrier = load_pipeline.producer_get_barrier(load_write);
            int stage = load_write.index();
            int ws_idx = head_idx * total_tiles + tile_base + t;

            // TMA load v
            auto v_off = g_v.layout()(head_idx, int(bos) + t * CHUNK, 0);
            Tensor g_v_tile = make_tensor(g_v.data() + v_off,
                make_layout(make_shape(Int<1>{}, Int<CHUNK>{}, Int<D>{}), stride(g_v.layout())));
            Tensor s_v_tile = make_tensor(make_smem_ptr(shared_storage.input[stage].v.begin()), TMAVOLayout{});
            cute::copy(tma_load_v.with(*tma_barrier),
                cta_tma_load_v.partition_S(g_v_tile), cta_tma_load_v.partition_D(s_v_tile));

            // TMA load beta (1D)
            int beta_linear = head_idx * T_total + (int(bos) + t * CHUNK);
            int beta_aligned = beta_linear & ~7;
            auto beta_off = g_beta.layout()(beta_aligned);
            Tensor g_beta_tile = make_tensor(g_beta.data() + beta_off, BetaSmemLayout{});
            Tensor s_beta_tile = make_tensor(make_smem_ptr(shared_storage.input[stage].beta.begin()), TMABetaSmemLayout{});
            cute::copy(tma_load_beta.with(*tma_barrier),
                cta_tma_load_beta.partition_S(g_beta_tile), cta_tma_load_beta.partition_D(s_beta_tile));

            // TMA load workspace: k_decayed
            {
                auto off = g_ws_kd.layout()(ws_idx, 0, 0);
                Tensor g_tile = make_tensor(g_ws_kd.data() + off,
                    make_layout(make_shape(Int<1>{}, Int<CHUNK>{}, Int<D>{}), stride(g_ws_kd.layout())));
                Tensor s_tile = make_tensor(make_smem_ptr(shared_storage.input[stage].k_decayed.begin()), TMAVOLayout{});
                cute::copy(tma_load_ws_kd.with(*tma_barrier), cta_ws_kd.partition_S(g_tile), cta_ws_kd.partition_D(s_tile));
            }
            // q_decayed
            {
                auto off = g_ws_qd.layout()(ws_idx, 0, 0);
                Tensor g_tile = make_tensor(g_ws_qd.data() + off,
                    make_layout(make_shape(Int<1>{}, Int<CHUNK>{}, Int<D>{}), stride(g_ws_qd.layout())));
                Tensor s_tile = make_tensor(make_smem_ptr(shared_storage.input[stage].q_decayed.begin()), TMAVOLayout{});
                cute::copy(tma_load_ws_qd.with(*tma_barrier), cta_ws_qd.partition_S(g_tile), cta_ws_qd.partition_D(s_tile));
            }
            // k_restored
            {
                auto off = g_ws_kr.layout()(ws_idx, 0, 0);
                Tensor g_tile = make_tensor(g_ws_kr.data() + off,
                    make_layout(make_shape(Int<1>{}, Int<CHUNK>{}, Int<D>{}), stride(g_ws_kr.layout())));
                Tensor s_tile = make_tensor(make_smem_ptr(shared_storage.input[stage].k_restored.begin()), TMAVOLayout{});
                cute::copy(tma_load_ws_kr.with(*tma_barrier), cta_ws_kr.partition_S(g_tile), cta_ws_kr.partition_D(s_tile));
            }
            // g_total
            {
                auto off = g_ws_gt.layout()(ws_idx, 0);
                Tensor g_tile = make_tensor(g_ws_gt.data() + off,
                    make_layout(make_shape(Int<1>{}, Int<D>{}), stride(g_ws_gt.layout())));
                Tensor s_tile = make_tensor(make_smem_ptr(shared_storage.input[stage].g_total.begin()), TMAGTotalSmemLayout{});
                cute::copy(tma_load_ws_gt.with(*tma_barrier), cta_ws_gt.partition_S(g_tile), cta_ws_gt.partition_D(s_tile));
            }
            // INV
            {
                auto off = g_ws_inv.layout()(ws_idx, 0, 0);
                Tensor g_tile = make_tensor(g_ws_inv.data() + off,
                    make_layout(make_shape(Int<1>{}, Int<CHUNK>{}, Int<CHUNK>{}), stride(g_ws_inv.layout())));
                Tensor s_tile = make_tensor(make_smem_ptr(shared_storage.input[stage].INV.begin()), TMALMLayout{});
                cute::copy(tma_load_ws_inv.with(*tma_barrier), cta_ws_inv.partition_S(g_tile), cta_ws_inv.partition_D(s_tile));
            }
            // Mqk
            {
                auto off = g_ws_mqk.layout()(ws_idx, 0, 0);
                Tensor g_tile = make_tensor(g_ws_mqk.data() + off,
                    make_layout(make_shape(Int<1>{}, Int<CHUNK>{}, Int<CHUNK>{}), stride(g_ws_mqk.layout())));
                Tensor s_tile = make_tensor(make_smem_ptr(shared_storage.input[stage].Mqk.begin()), TMALMLayout{});
                cute::copy(tma_load_ws_mqk.with(*tma_barrier), cta_ws_mqk.partition_S(g_tile), cta_ws_mqk.partition_D(s_tile));
            }

            ++load_write;
        }
        load_pipeline.producer_tail(load_write);
    }
#endif

    // --- MMA warps
    if (warp_role == WarpRole::MMA) {
        cutlass::arch::NamedBarrier compute_barrier(kComputeThreads, 0);
#ifndef TMA_DISABLE_ALL
        LoadPipelineState load_read;
        StorePipelineState out_write = cutlass::make_producer_start_state<StorePipeline>();
#endif
        int compute_tid = threadIdx.x;

        for (int t = 0; t < t_tiles; ++t) {
#ifndef TMA_DISABLE_ALL
            store_pipeline.producer_acquire(out_write);
            load_pipeline.consumer_wait(load_read);
            int load_stage = load_read.index();
            int out_stage = out_write.index();
#else
            constexpr int load_stage = 0;
            constexpr int out_stage = 0;
#endif

            Tensor v_tile = make_tensor(make_smem_ptr(shared_storage.input[load_stage].v.begin()), VOLayout{});
            Tensor beta_tile = make_tensor(make_smem_ptr(shared_storage.input[load_stage].beta.begin()), BetaSmemLayout{});
            int beta_smem_offset = (head_idx * T_total + int(bos) + t * CHUNK) & 7;
            Tensor out_tile = make_tensor(make_smem_ptr(shared_storage.output[out_stage].out.begin()), VOLayout{});

            Tensor k_decayed = make_tensor(make_smem_ptr(shared_storage.input[load_stage].k_decayed.begin()), MMALayout{});
            Tensor q_decayed = make_tensor(make_smem_ptr(shared_storage.input[load_stage].q_decayed.begin()), MMALayout{});
            Tensor k_restored = make_tensor(make_smem_ptr(shared_storage.input[load_stage].k_restored.begin()), MMALayout{});
            Tensor g_total = make_tensor(make_smem_ptr(shared_storage.input[load_stage].g_total.begin()), GTotalLayout{});
            Tensor INV = make_tensor(make_smem_ptr(shared_storage.input[load_stage].INV.begin()), LMLayout{});
            Tensor Mqk = make_tensor(make_smem_ptr(shared_storage.input[load_stage].Mqk.begin()), LMLayout{});

            Tensor s_acc = make_tensor(make_smem_ptr(shared_storage.state_acc.begin()), StateSmemLayout{});
            Tensor s_acc_T = make_tensor(make_smem_ptr(shared_storage.state_acc.begin()), TransposedStateSmemLayout{});

            // Fused MMA: v_sub, v_beta, U=INV@v, out=q@s, out+=Mqk@U, s_acc_update
            // Each warp handles TWO 16x16 column blocks (N=128 / 4 warps = 32 = 2 x 16)
            // U stays in registers via SM75_U32x1_MOVM_T (no smem round-trip)
            {
            Tensor k_restored_t = make_tensor(make_smem_ptr(shared_storage.input[load_stage].k_restored.begin()), TransposedMMALayout{});

            constexpr int PREFETCH = 1;

            auto mma = make_tiled_mma(
                MMA_Atom<SM80_16x8x16_F32BF16BF16F32_TN>{},
                Layout<Shape<_1,_1>>{},
                Tile<_16,_16,_16>{}
            );

            const int warp_id = compute_tid / 32;
            const int lane_id = compute_tid % 32;
            const int group_id = (lane_id / 4) % 8;

            ThrMMA thr_mma = mma.get_slice(lane_id);

            // A copy: K_INTER → LDSM_N (for k_decayed, q_decayed, INV, Mqk)
            auto smem_tiled_copy_A = make_tiled_copy_A(Copy_Atom<SM75_U32x4_LDSM_N, BF16>{}, mma);
            auto smem_thr_copy_A   = smem_tiled_copy_A.get_thread_slice(lane_id);

            // A copy: MN_INTER → LDSM_T (for k_restored_t in Phase 7)
            auto smem_tiled_copy_A_T = make_tiled_copy_A(Copy_Atom<SM75_U16x8_LDSM_T, BF16>{}, mma);
            auto smem_thr_copy_A_T   = smem_tiled_copy_A_T.get_thread_slice(lane_id);

            // B copy: K_INTER → LDSM_N
            auto smem_tiled_copy_B = make_tiled_copy_B(Copy_Atom<SM75_U32x4_LDSM_N, BF16>{}, mma);
            auto smem_thr_copy_B   = smem_tiled_copy_B.get_thread_slice(lane_id);

            // C load/store
            auto smem_tiled_load_C  = make_tiled_copy_C(Copy_Atom<SM75_U32x4_LDSM_N, BF16>{}, mma);
            auto smem_thr_load_C    = smem_tiled_load_C.get_slice(lane_id);
            auto smem_tiled_store_C = make_tiled_copy_C(Copy_Atom<SM90_U32x4_STSM_N, BF16>{}, mma);
            auto smem_thr_store_C   = smem_tiled_store_C.get_slice(lane_id);

            // C load/store transposed (for Phase 6 state access via s_acc_T)
            auto smem_tiled_load_C_T  = make_tiled_copy_C(Copy_Atom<SM75_U16x8_LDSM_T, BF16>{}, mma);
            auto smem_thr_load_C_T    = smem_tiled_load_C_T.get_slice(lane_id);
            auto smem_tiled_store_C_T = make_tiled_copy_C(Copy_Atom<SM90_U16x8_STSM_T, BF16>{}, mma);
            auto smem_thr_store_C_T   = smem_tiled_store_C_T.get_slice(lane_id);

            Tensor A_ref = local_tile(k_decayed, make_shape(Int<16>{}, Int<16>{}), make_coord(0, 0));
            Tensor B_ref = local_tile(s_acc, make_shape(Int<16>{}, Int<16>{}), make_coord(0, 0));
            Tensor C_ref = local_tile(v_tile, make_shape(Int<16>{}, Int<16>{}), make_coord(0, 0));

            Tensor tCrAi_k = make_fragment_like<BF16>(thr_mma.partition_fragment_A(A_ref));
            auto tCrAi_k_view = smem_thr_copy_A.retile_D(tCrAi_k);
            auto tCrA_k = thr_mma.partition_fragment_A(A_ref);

            Tensor tCrAi_q = make_fragment_like<BF16>(thr_mma.partition_fragment_A(A_ref));
            auto tCrAi_q_view = smem_thr_copy_A.retile_D(tCrAi_q);
            auto tCrA_q = thr_mma.partition_fragment_A(A_ref);

            Tensor tCrBi = make_fragment_like<BF16>(thr_mma.partition_fragment_B(B_ref));
            auto tCrBi_view = smem_thr_copy_B.retile_D(tCrBi);
            auto tCrB = thr_mma.partition_fragment_B(B_ref);

            auto tCrC_ref = thr_mma.partition_C(C_ref);

            using AccFragT = decltype(thr_mma.make_fragment_C(tCrC_ref));
            using SFragT = decltype(make_fragment_like<BF16>(thr_mma.make_fragment_C(tCrC_ref)));
            using AFragT = decltype(thr_mma.partition_fragment_A(A_ref));
            using BFragT_u = decltype(thr_mma.partition_fragment_B(B_ref));

            AccFragT u_acc[2], out_acc[2];
            #pragma unroll
            for (int i = 0; i < 2; ++i) { u_acc[i] = thr_mma.make_fragment_C(tCrC_ref); clear(u_acc[i]); }
            #pragma unroll
            for (int i = 0; i < 2; ++i) { out_acc[i] = thr_mma.make_fragment_C(tCrC_ref); clear(out_acc[i]); }

            // ======== Phase 1: Dual GEMM k@s and q@s (k-loop, 2 blocks per warp) ========
            constexpr int K_BLOCKS = decltype(cute::size<1>(k_decayed))::value / 16;

            copy(smem_tiled_copy_A, smem_thr_copy_A.partition_S(
                local_tile(k_decayed, make_shape(Int<16>{}, Int<16>{}), make_coord(0, 0))), tCrAi_k_view);
            copy(smem_tiled_copy_A, smem_thr_copy_A.partition_S(
                local_tile(q_decayed, make_shape(Int<16>{}, Int<16>{}), make_coord(0, 0))), tCrAi_q_view);
            copy(smem_tiled_copy_B, smem_thr_copy_B.partition_S(
                local_tile(s_acc, make_shape(Int<16>{}, Int<16>{}), make_coord(warp_id * 2, 0))), tCrBi_view);

            #pragma unroll
            for (int k = 0; k < K_BLOCKS; ++k) {
                cute::transform(tCrAi_k, tCrA_k, cute::identity{});
                cute::transform(tCrAi_q, tCrA_q, cute::identity{});
                cute::transform(tCrBi, tCrB, cute::identity{});

                copy(smem_tiled_copy_B, smem_thr_copy_B.partition_S(
                    local_tile(s_acc, make_shape(Int<16>{}, Int<16>{}), make_coord(warp_id * 2 + 1, k))), tCrBi_view);

                gemm(thr_mma, tCrA_k(_,_,Int<0>{}), tCrB(_,_,Int<0>{}), u_acc[0]);
                gemm(thr_mma, tCrA_q(_,_,Int<0>{}), tCrB(_,_,Int<0>{}), out_acc[0]);

                cute::transform(tCrBi, tCrB, cute::identity{});

                if (k + 1 < K_BLOCKS) {
                    copy(smem_tiled_copy_A, smem_thr_copy_A.partition_S(
                        local_tile(k_decayed, make_shape(Int<16>{}, Int<16>{}), make_coord(0, k + 1))), tCrAi_k_view);
                    copy(smem_tiled_copy_A, smem_thr_copy_A.partition_S(
                        local_tile(q_decayed, make_shape(Int<16>{}, Int<16>{}), make_coord(0, k + 1))), tCrAi_q_view);
                    copy(smem_tiled_copy_B, smem_thr_copy_B.partition_S(
                        local_tile(s_acc, make_shape(Int<16>{}, Int<16>{}), make_coord(warp_id * 2, k + 1))), tCrBi_view);
                }

                gemm(thr_mma, tCrA_k(_,_,Int<0>{}), tCrB(_,_,Int<0>{}), u_acc[1]);
                gemm(thr_mma, tCrA_q(_,_,Int<0>{}), tCrB(_,_,Int<0>{}), out_acc[1]);
            }

            // ======== Phase 2: Cast out (keep in regs), load v/INV/beta ========
            SFragT out_bf16[2];
            #pragma unroll
            for (int i = 0; i < 2; ++i)
                cute::transform(out_acc[i], out_bf16[i], [] __device__ (float x) { return BF16(x); });

            SFragT v_bf16[2];
            #pragma unroll
            for (int i = 0; i < 2; ++i) {
                Tensor v_block = local_tile(v_tile, make_shape(Int<16>{}, Int<16>{}), make_coord(0, warp_id * 2 + i));
                copy(smem_tiled_load_C, smem_thr_load_C.partition_S(v_block), smem_thr_load_C.retile_D(v_bf16[i]));
            }

            copy(smem_tiled_copy_A, smem_thr_copy_A.partition_S(INV), tCrAi_k_view);
            cute::transform(tCrAi_k, tCrA_k, cute::identity{});

            BF16 beta0 = BF16(sigmoid_tanh_approx_f32(float(beta_tile(beta_smem_offset + group_id))));
            BF16 beta1 = BF16(sigmoid_tanh_approx_f32(float(beta_tile(beta_smem_offset + group_id + 8))));

            // ======== Phase 3: u = (v - u) * beta; u = INV @ u (per block) ========
            SFragT u_bf16[2];
            uint32_t u_b_regs[4];

            #pragma unroll
            for (int i = 0; i < 2; ++i) {
                cute::transform(u_acc[i], u_bf16[i], [] __device__ (float x) { return BF16(x); });

                #pragma unroll
                for (int a = 0; a < 2; ++a) {
                    #pragma unroll
                    for (int d = 0; d < 2; ++d) {
                        auto c0 = make_coord(make_coord(a, 0), 0, d);
                        auto c1 = make_coord(make_coord(a, 1), 0, d);
                        u_bf16[i](c0) = (v_bf16[i](c0) - u_bf16[i](c0)) * beta0;
                        u_bf16[i](c1) = (v_bf16[i](c1) - u_bf16[i](c1)) * beta1;
                    }
                }

                uint32_t* u_c = reinterpret_cast<uint32_t*>(&u_bf16[i](0));
                SM75_U32x1_MOVM_T::copy(u_c[0], u_b_regs[0]);
                SM75_U32x1_MOVM_T::copy(u_c[1], u_b_regs[1]);
                SM75_U32x1_MOVM_T::copy(u_c[2], u_b_regs[2]);
                SM75_U32x1_MOVM_T::copy(u_c[3], u_b_regs[3]);

                auto tCrB_u_tmp = thr_mma.partition_fragment_B(B_ref);
                uint32_t* b_dst = reinterpret_cast<uint32_t*>(&tCrB_u_tmp(0));
                b_dst[0] = u_b_regs[0]; b_dst[1] = u_b_regs[1];
                b_dst[2] = u_b_regs[2]; b_dst[3] = u_b_regs[3];

                clear(u_acc[i]);
                gemm(thr_mma, tCrA_k(_,_,Int<0>{}), tCrB_u_tmp(_,_,Int<0>{}), u_acc[i]);

                cute::transform(u_acc[i], u_bf16[i], [] __device__ (float x) { return BF16(x); });
            }

            // ======== Phase 4: Load Mqk, MOVM_T → tCrB_u_arr, Mqk@U + add out ========
            copy(smem_tiled_copy_A, smem_thr_copy_A.partition_S(Mqk), tCrAi_k_view);
            cute::transform(tCrAi_k, tCrA_k, cute::identity{});

            BFragT_u tCrB_u_arr[2];

            #pragma unroll
            for (int i = 0; i < 2; ++i) {
                uint32_t* u_c = reinterpret_cast<uint32_t*>(&u_bf16[i](0));
                SM75_U32x1_MOVM_T::copy(u_c[0], u_b_regs[0]);
                SM75_U32x1_MOVM_T::copy(u_c[1], u_b_regs[1]);
                SM75_U32x1_MOVM_T::copy(u_c[2], u_b_regs[2]);
                SM75_U32x1_MOVM_T::copy(u_c[3], u_b_regs[3]);

                tCrB_u_arr[i] = thr_mma.partition_fragment_B(B_ref);
                uint32_t* b_dst = reinterpret_cast<uint32_t*>(&tCrB_u_arr[i](0));
                b_dst[0] = u_b_regs[0]; b_dst[1] = u_b_regs[1];
                b_dst[2] = u_b_regs[2]; b_dst[3] = u_b_regs[3];

                clear(out_acc[i]);
                gemm(thr_mma, tCrA_k(_,_,Int<0>{}), tCrB_u_arr[i](_,_,Int<0>{}), out_acc[i]);

                SFragT gemm_bf16;
                cute::transform(out_acc[i], gemm_bf16, [] __device__ (float x) { return BF16(x); });
                cute::transform(out_bf16[i], gemm_bf16, out_bf16[i], [] __device__ (BF16 c, BF16 a) { return c + a; });
            }

            // ======== Phase 5: Store final out ========
            #pragma unroll
            for (int i = 0; i < 2; ++i) {
                Tensor out_block = local_tile(out_tile, make_shape(Int<16>{}, Int<16>{}), make_coord(0, warp_id * 2 + i));
                copy(smem_tiled_store_C, smem_thr_store_C.retile_S(out_bf16[i]), smem_thr_store_C.partition_D(out_block));
            }

            // ======== Phase 6: s_acc update ========
            // s_acc[D, D] = s_acc * g_total + k_restored_t[D, 16] @ U[16, D]
            // Each warp handles columns [warp_id*32, (warp_id+1)*32] = 2 x 16x16 blocks
            // U is already in tCrB_u_arr[0..1] as B operands (from Phase 4 MOVM_T)
            constexpr int S_M_BLOCKS = decltype(cute::size<0>(k_restored_t))::value / 16;

            Tensor tCrAi_kr = make_fragment_like<BF16>(thr_mma.partition_fragment_A(A_ref));
            auto tCrAi_kr_view = smem_thr_copy_A_T.retile_D(tCrAi_kr);

            AFragT ring_A_kr[PREFETCH];
            SFragT ring_S_acc[2][PREFETCH];
            float ring_g0[PREFETCH], ring_g1[PREFETCH];

            #pragma unroll
            for (int i = 0; i < PREFETCH; ++i) {
                Tensor kr_block = local_tile(k_restored_t, make_shape(Int<16>{}, Int<16>{}), make_coord(i, 0));
                copy(smem_tiled_copy_A_T, smem_thr_copy_A_T.partition_S(kr_block), tCrAi_kr_view);
                cute::transform(tCrAi_kr, ring_A_kr[i], cute::identity{});

                #pragma unroll
                for (int bi = 0; bi < 2; ++bi) {
                    Tensor s_block = local_tile(s_acc_T, make_shape(Int<16>{}, Int<16>{}), make_coord(i, warp_id * 2 + bi));
                    copy(smem_tiled_load_C_T, smem_thr_load_C_T.partition_S(s_block), smem_thr_load_C_T.retile_D(ring_S_acc[bi][i]));
                }

                ring_g0[i] = g_total(i * 16 + group_id);
                ring_g1[i] = g_total(i * 16 + group_id + 8);
            }

            #pragma unroll
            for (int m = 0; m < S_M_BLOCKS; ++m) {
                const int slot = m % PREFETCH;

                float g0 = ring_g0[slot];
                float g1 = ring_g1[slot];

                #pragma unroll
                for (int bi = 0; bi < 2; ++bi) {
                    clear(u_acc[bi]);
                    gemm(thr_mma, ring_A_kr[slot](_,_,Int<0>{}), tCrB_u_arr[bi](_,_,Int<0>{}), u_acc[bi]);
                }

                if (m + PREFETCH < S_M_BLOCKS) {
                    Tensor kr_next = local_tile(k_restored_t, make_shape(Int<16>{}, Int<16>{}), make_coord(m + PREFETCH, 0));
                    copy(smem_tiled_copy_A_T, smem_thr_copy_A_T.partition_S(kr_next), tCrAi_kr_view);
                    cute::transform(tCrAi_kr, ring_A_kr[slot], cute::identity{});

                    ring_g0[slot] = g_total((m + PREFETCH) * 16 + group_id);
                    ring_g1[slot] = g_total((m + PREFETCH) * 16 + group_id + 8);
                }

                #pragma unroll
                for (int bi = 0; bi < 2; ++bi) {
                    #pragma unroll
                    for (int a = 0; a < 2; ++a) {
                        #pragma unroll
                        for (int d = 0; d < 2; ++d) {
                            auto c0 = make_coord(make_coord(a, 0), 0, d);
                            auto c1 = make_coord(make_coord(a, 1), 0, d);
                            ring_S_acc[bi][slot](c0) = BF16(bf16_to_f32(ring_S_acc[bi][slot](c0)) * g0 + u_acc[bi](c0));
                            ring_S_acc[bi][slot](c1) = BF16(bf16_to_f32(ring_S_acc[bi][slot](c1)) * g1 + u_acc[bi](c1));
                        }
                    }

                    Tensor s_block = local_tile(s_acc_T, make_shape(Int<16>{}, Int<16>{}), make_coord(m, warp_id * 2 + bi));
                    copy(smem_tiled_store_C_T, smem_thr_store_C_T.retile_S(ring_S_acc[bi][slot]), smem_thr_store_C_T.partition_D(s_block));

                    if (m + PREFETCH < S_M_BLOCKS) {
                        Tensor s_next = local_tile(s_acc_T, make_shape(Int<16>{}, Int<16>{}), make_coord(m + PREFETCH, warp_id * 2 + bi));
                        copy(smem_tiled_load_C_T, smem_thr_load_C_T.partition_S(s_next), smem_thr_load_C_T.retile_D(ring_S_acc[bi][slot]));
                    }
                }
            }
            }
            compute_barrier.arrive_and_wait();

#ifndef TMA_DISABLE_ALL
            cutlass::arch::fence_view_async_shared();
            store_pipeline.producer_commit(out_write);
            load_pipeline.consumer_release(load_read);
            ++load_read;
            ++out_write;
#endif
        }
    }

#ifndef TMA_DISABLE_ALL
    if (warp_role == WarpRole::STORE && lane_predicate) {
        Tensor g_out = tma_store_out.get_tma_tensor(make_shape(H, T_total, D));
        auto cta_tma_store = tma_store_out.get_slice(Int<0>{});
        StorePipelineState out_read;
        for (int t = 0; t < t_tiles; ++t) {
            store_pipeline.consumer_wait(out_read);
            int stage = out_read.index();
            int actual_len = min(CHUNK, seq_len - t * CHUNK);

            BF16* out_stage_ptr = shared_storage.output[stage].out.begin();

            if (actual_len < CHUNK) {
                // Manual store for tail tile to avoid overwriting next sequence
                // Only one thread (lane_predicate) runs here, so loop over all D
                Tensor s_out = make_tensor(make_smem_ptr(out_stage_ptr), VOLayout{});
                for (int row = 0; row < actual_len; ++row) {
                    int64_t global_base = (bos + t * CHUNK + row) * H * D + head_idx * D;
                    for (int col = 0; col < D; ++col) {
                        out_raw_ptr[global_base + col] = s_out(row, col);
                    }
                }
            } else {
                // TMA store for full tiles
                auto out_off = g_out.layout()(head_idx, int(bos) + t * CHUNK, 0);
                Tensor g_out_tile = make_tensor(g_out.data() + out_off,
                    make_layout(make_shape(Int<1>{}, Int<CHUNK>{}, Int<D>{}), stride(g_out.layout())));
                Tensor s_out_tile = make_tensor(make_smem_ptr(out_stage_ptr), TMAVOLayout{});
                cute::copy(
                    tma_store_out,
                    cta_tma_store.partition_S(s_out_tile),
                    cta_tma_store.partition_D(g_out_tile)
                );
                tma_store_arrive();
            }

            tma_store_wait<0>();
            store_pipeline.consumer_release(out_read);
            ++out_read;
        }

        if constexpr (HasStateOut && !StateFP32) {
            // BF16 state: TMA store directly from state_acc
            Tensor g_final = tma_store_final_state.get_tma_tensor(make_shape(N * H, D, D));
            auto state_off = g_final.layout()(seq_idx * H + head_idx, 0, 0);
            Tensor g_final_tile = make_tensor(g_final.data() + state_off,
                make_layout(make_shape(Int<1>{}, Int<D>{}, Int<D>{}), stride(g_final.layout())));
            Tensor s_state = make_tensor(make_smem_ptr(shared_storage.state_acc.begin()), TMAStateSmemLayout{});

            auto cta_tma_store_state = tma_store_final_state.get_slice(Int<0>{});
            cute::copy(
                tma_store_final_state,
                cta_tma_store_state.partition_S(s_state),
                cta_tma_store_state.partition_D(g_final_tile)
            );
            tma_store_arrive();
        }
    }

    if constexpr (HasStateOut && StateFP32) {
        // FP32 state: all threads sync, convert bf16->fp32, then STORE warp does TMA
        using FP32StateSmemLayout = typename Layouts::FP32StateSmemLayout;
        using TMAFP32StateSmemLayout = typename Layouts::TMAFP32StateSmemLayout;

        __syncthreads();  // all warps sync — pipeline smem now free

        smem_cvt_bf16_to_fp32<StateSmemLayout, FP32StateSmemLayout, D, NumThreads>(
            shared_storage.state_acc.begin(),
            reinterpret_cast<float*>(shared_storage.state_fp32_buf),
            threadIdx.x);
        cutlass::arch::fence_view_async_shared();  // generic-proxy writes -> visible to async proxy (TMA)
        __syncthreads();  // conversion complete

        if (warp_role == WarpRole::STORE && lane_predicate) {
            Tensor g_final = tma_store_final_state.get_tma_tensor(make_shape(N * H, D, D));
            auto state_off = g_final.layout()(seq_idx * H + head_idx, 0, 0);
            Tensor g_final_tile = make_tensor(g_final.data() + state_off,
                make_layout(make_shape(Int<1>{}, Int<D>{}, Int<D>{}), stride(g_final.layout())));
            Tensor s_fp32 = make_tensor(
                make_smem_ptr(reinterpret_cast<float*>(shared_storage.state_fp32_buf)),
                TMAFP32StateSmemLayout{});

            auto cta_tma_store_state = tma_store_final_state.get_slice(Int<0>{});
            cute::copy(
                tma_store_final_state,
                cta_tma_store_state.partition_S(s_fp32),
                cta_tma_store_state.partition_D(g_final_tile)
            );
            tma_store_arrive();
        }
    }

    __syncthreads();
#endif
}
'''},
    {"op": "create", "file": "fla-prefill/prefill_kernels/flashkda/csrc/smxx/fwd_launch.cu", "content": r'''// Ported from csrc/smxx/fwd_launch.cu
//
// Verbatim except for package-relative import paths.
#include "fwd.h"
#include "fwd_kernel1.cuh"
#include "fwd_kernel2.cuh"

// ==================== launch_fwd ====================
template <int D, bool HasStateIn, bool HasStateOut, bool StateFP32, bool IsVarlen>
void launch_fwd(
    cutlass::bfloat16_t const* q_ptr,
    cutlass::bfloat16_t const* k_ptr,
    cutlass::bfloat16_t const* v_ptr,
    cutlass::bfloat16_t const* g_bf16_ptr,
    cutlass::bfloat16_t const* beta_ptr,
    void const* initial_state_ptr,
    float scale,
    void* final_state_ptr,
    cutlass::bfloat16_t* out_ptr,
    void* workspace_ptr,
    int total_tiles,
    int T_total,
    int H,
    int N,
    int64_t const* cu_seqlens_ptr,
    float const* A_log_ptr,
    float const* dt_bias_ptr,
    float gate_scale,
    cudaStream_t stream
) {
    using BF16 = cutlass::bfloat16_t;
    constexpr int kInputStages = 3;
    constexpr int kOutputStages = 2;
    constexpr int CHUNK = 16;

    using K1L = K1Layouts<D, CHUNK>;
    using K2L = K2Layouts<D, CHUNK>;
    using WS = WorkspaceSizes<CHUNK, D>;

    // TMA layouts for Kernel 1
    using TMAQKLayout = typename K1L::TMAQKLayout;
    using TMAGLayout = typename K1L::TMAGLayout;
    using TMABetaSmemLayout = typename K1L::TMABetaSmemLayout;
    using TMAVOLayout = typename K1L::TMAVOLayout;
    using TMALMLayout = typename K1L::TMALMLayout;
    using TMAGTotalSmemLayout = typename K1L::TMAGTotalSmemLayout;

    // TMA layouts for Kernel 2
    using TMAStateSmemLayout = typename K2L::TMAStateSmemLayout;
    using TMAFP32StateSmemLayout = typename K2L::TMAFP32StateSmemLayout;

    // --- gmem layouts for original tensors
    auto gmem_layout = make_layout(make_shape(H, T_total, D), make_stride(D, D * H, 1));
    // 1D beta layout: [H*T] contiguous
    auto beta_gmem_layout = make_layout(make_shape(H * T_total));
    auto state_gmem_layout = make_layout(make_shape(N * H, D, D), LayoutRight{});

    Tensor m_q   = make_tensor(make_gmem_ptr(q_ptr), gmem_layout);
    Tensor m_k   = make_tensor(make_gmem_ptr(k_ptr), gmem_layout);
    Tensor m_v   = make_tensor(make_gmem_ptr(v_ptr), gmem_layout);
    Tensor m_out = make_tensor(make_gmem_ptr(out_ptr), gmem_layout);
    Tensor m_beta = make_tensor(make_gmem_ptr<BF16>(beta_ptr), beta_gmem_layout);

    // --- Workspace gmem layouts (separated arrays)
    int64_t n_ht = int64_t(H) * total_tiles;
    char* ws = reinterpret_cast<char*>(workspace_ptr);
    BF16*  ws_kd  = reinterpret_cast<BF16*>(ws);
    BF16*  ws_qd  = reinterpret_cast<BF16*>(ws + n_ht * WS::kKDecayed);
    BF16*  ws_kr  = reinterpret_cast<BF16*>(ws + n_ht * (WS::kKDecayed + WS::kQDecayed));
    float* ws_gt  = reinterpret_cast<float*>(ws + n_ht * (WS::kKDecayed + WS::kQDecayed + WS::kKRestored));
    BF16*  ws_inv = reinterpret_cast<BF16*>(ws + n_ht * (WS::kKDecayed + WS::kQDecayed + WS::kKRestored + WS::kGTotal));
    BF16*  ws_mqk = reinterpret_cast<BF16*>(ws + n_ht * (WS::kKDecayed + WS::kQDecayed + WS::kKRestored + WS::kGTotal + WS::kINV));

    int* ws_tile_prefix = reinterpret_cast<int*>(ws + n_ht * WS::kPerTile);

    auto ws_kd_gmem_layout = make_layout(make_shape(int(n_ht), CHUNK, D), LayoutRight{});
    auto ws_qd_gmem_layout = ws_kd_gmem_layout;
    auto ws_kr_gmem_layout = ws_kd_gmem_layout;
    auto ws_gt_gmem_layout = make_layout(make_shape(int(n_ht), D), LayoutRight{});
    auto ws_lm_gmem_layout = make_layout(make_shape(int(n_ht), CHUNK, CHUNK), LayoutRight{});

    Tensor m_ws_kd  = make_tensor(make_gmem_ptr(ws_kd), ws_kd_gmem_layout);
    Tensor m_ws_qd  = make_tensor(make_gmem_ptr(ws_qd), ws_qd_gmem_layout);
    Tensor m_ws_kr  = make_tensor(make_gmem_ptr(ws_kr), ws_kr_gmem_layout);
    Tensor m_ws_gt  = make_tensor(make_gmem_ptr(ws_gt), ws_gt_gmem_layout);
    Tensor m_ws_inv = make_tensor(make_gmem_ptr(ws_inv), ws_lm_gmem_layout);
    Tensor m_ws_mqk = make_tensor(make_gmem_ptr(ws_mqk), ws_lm_gmem_layout);

    // --- TMA descriptors for Kernel 1 (loads: q,k,beta; stores: workspace)
    auto tma_load_q    = make_tma_copy(SM90_TMA_LOAD{}, m_q, TMAQKLayout{});
    auto tma_load_k    = make_tma_copy(SM90_TMA_LOAD{}, m_k, TMAQKLayout{});
    auto tma_load_beta = make_tma_copy(SM90_TMA_LOAD{}, m_beta, TMABetaSmemLayout{});

    Tensor m_g = make_tensor(make_gmem_ptr(g_bf16_ptr), gmem_layout);
    auto tma_load_g = make_tma_copy(SM90_TMA_LOAD{}, m_g, TMAQKLayout{});

    auto dt_bias_gmem_layout = make_layout(make_shape(H, D), LayoutRight{});
    Tensor m_dt_bias = make_tensor(make_gmem_ptr(dt_bias_ptr), dt_bias_gmem_layout);
    auto tma_load_dt_bias = make_tma_copy(SM90_TMA_LOAD{}, m_dt_bias, TMAGTotalSmemLayout{});

    auto tma_store_ws_kd  = make_tma_copy(SM90_TMA_STORE{}, m_ws_kd, TMAVOLayout{});
    auto tma_store_ws_qd  = make_tma_copy(SM90_TMA_STORE{}, m_ws_qd, TMAVOLayout{});
    auto tma_store_ws_kr  = make_tma_copy(SM90_TMA_STORE{}, m_ws_kr, TMAVOLayout{});
    auto tma_store_ws_gt  = make_tma_copy(SM90_TMA_STORE{}, m_ws_gt, TMAGTotalSmemLayout{});
    auto tma_store_ws_inv = make_tma_copy(SM90_TMA_STORE{}, m_ws_inv, TMALMLayout{});
    auto tma_store_ws_mqk = make_tma_copy(SM90_TMA_STORE{}, m_ws_mqk, TMALMLayout{});

    // --- TMA descriptors for Kernel 2 (loads: v,beta,workspace; load/store: state,out)
    auto tma_load_v     = make_tma_copy(SM90_TMA_LOAD{}, m_v, TMAVOLayout{});
    auto tma_load_beta2 = make_tma_copy(SM90_TMA_LOAD{}, m_beta, TMABetaSmemLayout{});

    auto tma_load_ws_kd  = make_tma_copy(SM90_TMA_LOAD{}, m_ws_kd, TMAVOLayout{});
    auto tma_load_ws_qd  = make_tma_copy(SM90_TMA_LOAD{}, m_ws_qd, TMAVOLayout{});
    auto tma_load_ws_kr  = make_tma_copy(SM90_TMA_LOAD{}, m_ws_kr, TMAVOLayout{});
    auto tma_load_ws_gt  = make_tma_copy(SM90_TMA_LOAD{}, m_ws_gt, TMAGTotalSmemLayout{});
    auto tma_load_ws_inv = make_tma_copy(SM90_TMA_LOAD{}, m_ws_inv, TMALMLayout{});
    auto tma_load_ws_mqk = make_tma_copy(SM90_TMA_LOAD{}, m_ws_mqk, TMALMLayout{});

    auto tma_store_out = make_tma_copy(SM90_TMA_STORE{}, m_out, TMAVOLayout{});

    // --- State TMA descriptors (conditional on HasStateIn/HasStateOut and StateFP32)
    auto make_state_tma = [&]() {
        if constexpr (StateFP32) {
            // FP32 state TMA descriptors
            auto m_initial_fp32 = make_tensor(
                make_gmem_ptr(static_cast<float const*>(initial_state_ptr)), state_gmem_layout);
            auto m_final_fp32 = make_tensor(
                make_gmem_ptr(static_cast<float*>(final_state_ptr)), state_gmem_layout);
            auto tma_load = make_tma_copy(SM90_TMA_LOAD{}, m_initial_fp32, TMAFP32StateSmemLayout{});
            auto tma_store = make_tma_copy(SM90_TMA_STORE{}, m_final_fp32, TMAFP32StateSmemLayout{});
            return cute::make_tuple(tma_load, tma_store);
        } else {
            // BF16 state TMA descriptors (or dummy for no-state)
            auto state_ptr_load = HasStateIn
                ? static_cast<BF16 const*>(initial_state_ptr)
                : reinterpret_cast<BF16 const*>(out_ptr);  // dummy, never used
            auto state_ptr_store = HasStateOut
                ? static_cast<BF16*>(final_state_ptr)
                : reinterpret_cast<BF16*>(out_ptr);  // dummy, never used
            auto m_init = make_tensor(make_gmem_ptr(state_ptr_load), state_gmem_layout);
            auto m_final = make_tensor(make_gmem_ptr(state_ptr_store), state_gmem_layout);
            auto tma_load = make_tma_copy(SM90_TMA_LOAD{}, m_init, TMAStateSmemLayout{});
            auto tma_store = make_tma_copy(SM90_TMA_STORE{}, m_final, TMAStateSmemLayout{});
            return cute::make_tuple(tma_load, tma_store);
        }
    };
    auto [tma_load_initial_state, tma_store_final_state] = make_state_tma();

    // ===== Launch Kernel 1 (prepare) =====
#if BLOCK_LEVEL_K1 >= 0
    {
        constexpr int kK1Threads = 256;
        using SharedStorageK1T = SharedStorageK1<K1L>;
        int smem_size_k1 = sizeof(SharedStorageK1T);

        auto kernel1 = _flash_kda_fwd_prepare<
            decltype(tma_load_q), decltype(tma_load_k),
            decltype(tma_load_beta),
            decltype(tma_load_g), decltype(tma_load_dt_bias),
            decltype(tma_store_ws_kd), decltype(tma_store_ws_qd), decltype(tma_store_ws_kr),
            decltype(tma_store_ws_gt), decltype(tma_store_ws_inv), decltype(tma_store_ws_mqk),
            CHUNK, D, kK1Threads, IsVarlen
        >;

        cudaFuncSetAttribute(kernel1, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_size_k1);

        if constexpr (IsVarlen) {
            _flash_kda_build_tile_prefix<<<1, 32, 0, stream>>>(
                cu_seqlens_ptr, N, CHUNK, ws_tile_prefix);
        }

        dim3 grid_k1(total_tiles, H);
        dim3 block_k1(kK1Threads);

        kernel1<<<grid_k1, block_k1, smem_size_k1, stream>>>(
            tma_load_q, tma_load_k, tma_load_beta,
            tma_load_g, tma_load_dt_bias,
            tma_store_ws_kd, tma_store_ws_qd, tma_store_ws_kr,
            tma_store_ws_gt, tma_store_ws_inv, tma_store_ws_mqk,
            scale, T_total, H, N, cu_seqlens_ptr, total_tiles,
            A_log_ptr, gate_scale, ws_tile_prefix
        );
    }
#endif

    // ===== Launch Kernel 2 (recurrence) =====
#if BLOCK_LEVEL_K2 >= 0
    {
        constexpr int kK2Threads = 32 * 2 + 128;
        using SharedStorageK2T = SharedStorageK2<K2L, kInputStages, kOutputStages>;
        int smem_size_k2 = sizeof(SharedStorageK2T);

        auto kernel2 = _flash_kda_fwd_recurrence<
            decltype(tma_load_v), decltype(tma_load_beta2),
            decltype(tma_load_ws_kd), decltype(tma_load_ws_qd), decltype(tma_load_ws_kr),
            decltype(tma_load_ws_gt), decltype(tma_load_ws_inv), decltype(tma_load_ws_mqk),
            decltype(tma_load_initial_state),
            decltype(tma_store_final_state),
            decltype(tma_store_out),
            CHUNK, D, kInputStages, kOutputStages, kK2Threads,
            HasStateIn, HasStateOut, StateFP32, IsVarlen
        >;

        cudaFuncSetAttribute(kernel2, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_size_k2);

        dim3 grid_k2(N, H);
        dim3 block_k2(kK2Threads);

        kernel2<<<grid_k2, block_k2, smem_size_k2, stream>>>(
            tma_load_v, tma_load_beta2,
            tma_load_ws_kd, tma_load_ws_qd, tma_load_ws_kr,
            tma_load_ws_gt, tma_load_ws_inv, tma_load_ws_mqk,
            tma_load_initial_state,
            tma_store_final_state,
            tma_store_out,
            out_ptr, T_total, H, N, cu_seqlens_ptr, total_tiles
        );
    }
#endif
}

// Explicit instantiations
#define INSTANTIATE_LAUNCH_FWD(D, HI, HO, FP32, VL) \
    template void launch_fwd<D, HI, HO, FP32, VL>( \
        cutlass::bfloat16_t const*, cutlass::bfloat16_t const*, \
        cutlass::bfloat16_t const*, cutlass::bfloat16_t const*, \
        cutlass::bfloat16_t const*, void const*, float, void*, \
        cutlass::bfloat16_t*, void*, int, int, int, int, \
        int64_t const*, float const*, float const*, float, cudaStream_t);

#define INSTANTIATE_STATE_VARIANTS(VL) \
    INSTANTIATE_LAUNCH_FWD(128, true,  true,  false, VL) \
    INSTANTIATE_LAUNCH_FWD(128, true,  true,  true,  VL) \
    INSTANTIATE_LAUNCH_FWD(128, false, false, false, VL) \
    INSTANTIATE_LAUNCH_FWD(128, false, true,  false, VL) \
    INSTANTIATE_LAUNCH_FWD(128, true,  false, false, VL) \
    INSTANTIATE_LAUNCH_FWD(128, false, true,  true,  VL) \
    INSTANTIATE_LAUNCH_FWD(128, true,  false, true,  VL)

INSTANTIATE_STATE_VARIANTS(true)   // varlen
INSTANTIATE_STATE_VARIANTS(false)  // non-varlen
'''},
    {"op": "create", "file": "fla-prefill/prefill_kernels/flashkda/csrc/smxx/utils.cuh", "content": r'''// Ported from csrc/smxx/utils.cuh
//
// Verbatim except for package-relative import paths.
#pragma once

#include <cuda_runtime.h>
#include <cuda_fp16.h>

#include <cstdio>
#include <cassert>

#include <cute/tensor.hpp>
#include <cute/algorithm/cooperative_copy.hpp>
#include <cute/algorithm/cooperative_gemm.hpp>
#include <cute/arch/cluster_sm90.hpp>
#include <cute/arch/copy.hpp>
#include <cute/arch/copy_sm90_tma.hpp>
#include <cute/arch/mma_sm80.hpp>
#include <cute/pointer_flagged.hpp>
#include <cute/stride.hpp>
#include <cutlass/cluster_launch.hpp>
#include <cutlass/arch/barrier.h>
#include <cutlass/pipeline/sm90_pipeline.hpp>
#include <cutlass/bfloat16.h>
#include <cutlass/tfloat32.h>

#include "cute/arch/copy_sm75.hpp"
#include "cute/arch/copy_sm90.hpp"
#include "cute/layout.hpp"
#include "cute/numeric/integral_constant.hpp"
#include "cute/tensor_impl.hpp"

#ifndef BLOCK_LEVEL_K1
#define BLOCK_LEVEL_K1 1
#endif

#ifndef BLOCK_LEVEL_K2
#define BLOCK_LEVEL_K2 1
#endif

__device__ __forceinline__ float ex2_approx_ftz_f32(float x) {
    float result;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(result) : "f"(x));
    return result;
}

__device__ __forceinline__ float tanh_approx_f32(float x) {
    float result;
    asm("tanh.approx.f32 %0, %1;" : "=f"(result) : "f"(x));
    return result;
}

__device__ __forceinline__ float sigmoid_tanh_approx_f32(float x) {
    float th = tanh_approx_f32(x * 0.5f);
    return th * 0.5f + 0.5f;
}

__device__ __forceinline__ float bf16_to_f32(cutlass::bfloat16_t x) {
    float result;
    asm("cvt.f32.bf16 %0, %1;\n" : "=f"(result) : "h"(x.storage));
    return result;
}

using namespace cute;

// Workspace per-tile byte sizes (all naturally 128-byte aligned)
template <int CHUNK, int D>
struct WorkspaceSizes {
    static_assert(CHUNK * D * 2 % 128 == 0);
    static_assert(D * 4 % 128 == 0);
    static_assert(CHUNK * CHUNK * 2 % 128 == 0);

    static constexpr int kKDecayed  = CHUNK * D * 2;        // 4096
    static constexpr int kQDecayed  = CHUNK * D * 2;        // 4096
    static constexpr int kKRestored = CHUNK * D * 2;        // 4096
    static constexpr int kGTotal    = D * 4;                 // 512
    static constexpr int kINV       = CHUNK * CHUNK * 2;     // 512
    static constexpr int kMqk       = CHUNK * CHUNK * 2;     // 512
    static constexpr int64_t kPerTile = kKDecayed + kQDecayed + kKRestored + kGTotal + kINV + kMqk;
};

enum class WarpRole {
    MMA,
    LOAD_QKG,
    STORE,
    NonParticipant,
};

template <int Stages>
CUTLASS_DEVICE
cutlass::PipelineTmaAsync<Stages> make_load_pipeline(
    typename cutlass::PipelineTmaAsync<Stages>::SharedStorage& storage,
    uint32_t transaction_bytes,
    WarpRole warp_role,
    uint32_t num_producers,
    uint32_t num_consumers
) {
    using Pipeline = cutlass::PipelineTmaAsync<Stages>;
    typename Pipeline::Params params;

    auto role = Pipeline::ThreadCategory::NonParticipant;
    bool is_leader = false;
    if (warp_role == WarpRole::LOAD_QKG) {
        role = Pipeline::ThreadCategory::Producer;
        is_leader = cute::elect_one_sync();
    } else if (warp_role == WarpRole::MMA) {
        role = Pipeline::ThreadCategory::Consumer;
    }

    params.transaction_bytes = transaction_bytes;
    params.role = role;
    params.is_leader = is_leader;
    params.num_consumers = num_consumers;
    params.num_producers = num_producers;

    Pipeline pipeline(storage, params, Shape<_1,_1>{});
    cutlass::pipeline_init_wait(1);
    return pipeline;
}

template <int Stages>
CUTLASS_DEVICE
cutlass::PipelineAsync<Stages> make_store_pipeline(
    typename cutlass::PipelineAsync<Stages>::SharedStorage& storage,
    WarpRole warp_role,
    uint32_t num_producers,
    uint32_t num_consumers
) {
    using Pipeline = cutlass::PipelineAsync<Stages>;
    typename Pipeline::Params params;

    auto role = Pipeline::ThreadCategory::NonParticipant;
    if (warp_role == WarpRole::MMA) {
        role = Pipeline::ThreadCategory::Producer;
    } else if (warp_role == WarpRole::STORE) {
        role = Pipeline::ThreadCategory::Consumer;
    }

    params.role = role;
    params.producer_arv_count = num_producers;
    params.consumer_arv_count = num_consumers;

    Pipeline pipeline(storage, params);
    cutlass::pipeline_init_wait(1);
    return pipeline;
}

template <class TensorA, class TensorB, class TensorC>
CUTLASS_DEVICE void mma_m16n16_bf16bf16bf16_1warp(
    TensorA const& A,
    TensorB const& B,
    TensorC& C,
    int mma_tid
) {
    auto mma = make_tiled_mma(
        SM80_16x8x16_F32BF16BF16F32_TN{},
        Layout<Shape<_1,_1>>{},
        Tile<_16,_16,_16>{}
    );

    if (mma_tid >= int(size(mma))) return;

    using BF16 = cutlass::bfloat16_t;

    auto sC_store_op = [] __device__ (float x) { return BF16(x); };

    cooperative_gemm(mma_tid, mma, 1.0f, A, B, 0.0f, C, cute::identity{}, cute::identity{}, cute::identity{}, sC_store_op, SM75_U32x4_LDSM_N{}, SM75_U32x4_LDSM_N{}, SM75_U32x4_LDSM_N{}, SM90_U32x4_STSM_N{});
}

template <class TensorA, class TensorB, class TensorC>
CUTLASS_DEVICE void mma_m16n16_bf16bf16fp32_1warp(
    TensorA const& A,
    TensorB const& B,
    TensorC& C,
    int mma_tid
) {
    auto mma = make_tiled_mma(
        SM80_16x8x16_F32BF16BF16F32_TN{},
        Layout<Shape<_1,_1>>{},
        Tile<_16,_16,_16>{}
    );

    if (mma_tid >= int(size(mma))) return;

    // Same accumulation chain as the fp16/bf16-store variants; only the
    // epilogue differs (raw fp32 accumulator stored elementwise).
    auto thr_mma = mma.get_slice(mma_tid);
    Tensor tCsC = thr_mma.partition_C(C);
    Tensor tCrC = thr_mma.make_fragment_C(tCsC);
    clear(tCrC);

    cooperative_gemm(mma_tid, mma, A, B, tCrC, cute::identity{}, cute::identity{}, SM75_U32x4_LDSM_N{}, SM75_U32x4_LDSM_N{});

    cute::copy(tCrC, tCsC);
}

// (I + L)^-1 via 8x8 fp32 forward substitution + 16x16 bf16-HMMA block merge.
//
// X = I + L (unit lower triangular, 16x16) is split into 8x8 blocks:
//   X = [A 0; C B]   =>   X^-1 = [A^-1  0; -(B^-1 C) A^-1  B^-1]
// The seed L stays fp32 all the way into the forward substitution (no
// input quantization). The diagonal 8x8 inverses are computed by fp32
// forward substitution (sequential rank-1 updates, exact FMA order).
// Forward substitution avoids explicitly forming powers of L.
//
//
// The off-diagonal merge uses the fused HMMA
// plumbing with bf16 operands and fp32 accumulation, quantizing fp32 ->
// bf16 only at the HMMA inputs:
//   P  = [A^-1 0; 0 B^-1]   (bf16, staged into INV_bf16)
//   M  = [0 0; C 0]         (bf16, staged into M_bf16, C = seed = L)
//   dc = P @ M              (bf16 HMMA, fp32 acc; rows 8-15 hold B^-1 C)
//   o  = bf16(-dc) @ P      (negate fp32 -> bf16, then fp32 acc)
//   INV = P + bf16(o)       (elementwise bf16 add; nonzero blocks disjoint)
// Result is stored bf16.
template <class TensorL32, class TensorM, class TensorINV>
CUTLASS_DEVICE void inv_fwd_subst_fused_1warp(
    TensorL32 const& L_fp32,
    TensorM& M_bf16,
    TensorINV& INV_bf16,
    int tid
) {
    using BF16 = cutlass::bfloat16_t;

    auto mma = make_tiled_mma(
        SM80_16x8x16_F32BF16BF16F32_TN{},
        Layout<Shape<_1,_1>>{},
        Tile<_16,_16,_16>{}
    );
    if (tid >= int(size(mma))) return;

    // ---- 8x8 forward substitution (fp32, one row per lane) ----
    // Each 8-lane group handles one diagonal block of seed = L; thread i owns
    // row i and keeps it in registers. Groups 0/2 do block A (rows 0-7),
    // groups 1/3 do block B (rows 8-15); the redundant copies keep every
    // shuffle converged. At step s the finalized pivot row s is broadcast
    // from its owner lane.
    const int i = tid & 7;
    const int row0 = tid & 8;
    float inv[8];
    #pragma unroll
    for (int p = 0; p < 8; ++p) {
        inv[p] = (p < i) ? L_fp32(row0 + i, row0 + p)
                         : (p == i ? 1.0f : 0.0f);
    }
    #pragma unroll
    for (int s = 0; s < 7; ++s) {
        const float row_scale = -inv[s];
        #pragma unroll
        for (int p = 0; p < s; ++p) {
            const float pivot = __shfl_sync(0xFFFFFFFFu, inv[p], (tid & ~7) | s);
            if (i > s) inv[p] = fmaf(row_scale, pivot, inv[p]);
        }
        if (i > s) inv[s] = row_scale;
    }

    // ---- stage P (into INV_bf16) and M (into M_bf16) ----
    // L_fp32 is read-only here, so no sync is needed before staging.
    const int group = tid >> 3;
    if (group == 0) {
        // P rows 0-7: A^-1 in the left half (zero above the diagonal), 0 right
        #pragma unroll
        for (int j = 0; j < 16; ++j)
            INV_bf16(i, j) = (j < 8) ? BF16(inv[j]) : BF16::bitcast(0);
    } else if (group == 1) {
        // P rows 8-15: 0 left, B^-1 in the right half
        #pragma unroll
        for (int j = 0; j < 16; ++j)
            INV_bf16(8 + i, j) = (j < 8) ? BF16::bitcast(0) : BF16(inv[j - 8]);
    } else if (group == 2) {
        // M upper half = 0
        #pragma unroll
        for (int j = 0; j < 16; ++j) M_bf16(i, j) = BF16::bitcast(0);
    } else {
        // M lower half: C = seed in the left half (fp32 -> bf16), 0 right
        #pragma unroll
        for (int j = 0; j < 16; ++j)
            M_bf16(8 + i, j) = (j < 8) ? BF16(L_fp32(8 + i, j)) : BF16::bitcast(0);
    }
    __syncwarp();

    auto thr_mma = mma.get_slice(tid);

    auto smem_copy_A = make_tiled_copy_A(Copy_Atom<SM75_U32x4_LDSM_N, BF16>{}, mma);
    auto thr_copy_A = smem_copy_A.get_thread_slice(tid);

    Tensor tCrP = thr_mma.partition_fragment_A(INV_bf16);
    {
        Tensor tmp = make_fragment_like<BF16>(tCrP);
        copy(smem_copy_A, thr_copy_A.partition_S(INV_bf16), thr_copy_A.retile_D(tmp));
        cute::transform(tmp, tCrP, cute::identity{});
    }

    Tensor tCrM = thr_mma.partition_fragment_A(M_bf16);
    {
        Tensor tmp = make_fragment_like<BF16>(tCrM);
        copy(smem_copy_A, thr_copy_A.partition_S(M_bf16), thr_copy_A.retile_D(tmp));
        cute::transform(tmp, tCrM, cute::identity{});
    }

    uint32_t* P_a = reinterpret_cast<uint32_t*>(&tCrP(0));
    uint32_t* M_a = reinterpret_cast<uint32_t*>(&tCrM(0));

    uint32_t M_b[4], P_b[4], negdc_a[4], o_b[4], INV_c[4];
    float dc_c[8], o_c[8];

    auto transpose_u32x4 = [](uint32_t const* src, uint32_t* dst) {
        SM75_U32x1_MOVM_T::copy(src[0], dst[0]);
        SM75_U32x1_MOVM_T::copy(src[1], dst[1]);
        SM75_U32x1_MOVM_T::copy(src[2], dst[2]);
        SM75_U32x1_MOVM_T::copy(src[3], dst[3]);
    };

    // 16x16 MMA (fp32 acc) = two m16n8k16 atoms along N
    auto mma_16x16 = [](float* d, uint32_t const* a, uint32_t const* b, float const* c) {
        SM80_16x8x16_F32BF16BF16F32_TN::fma(d[0], d[1], d[2], d[3], a[0], a[1], a[2], a[3], b[0], b[1], c[0], c[1], c[2], c[3]);
        SM80_16x8x16_F32BF16BF16F32_TN::fma(d[4], d[5], d[6], d[7], a[0], a[1], a[2], a[3], b[2], b[3], c[4], c[5], c[6], c[7]);
    };

    auto clear_f32x8 = [](float* x) {
        #pragma unroll
        for (int j = 0; j < 8; ++j) x[j] = 0.0f;
    };

    // Pack two fp32 -> one bf16x2 u32 (RNE; first element in the low half,
    // matching the A-fragment pair order of the C accumulator).
    auto pack_bf16x2 = [](float lo, float hi) -> uint32_t {
        union U32B2 { uint32_t u; __nv_bfloat162 b2; } t;
        t.b2 = __floats2bfloat162_rn(lo, hi);
        return t.u;
    };

    // dc = P @ M (rows 8-15 hold B^-1 C; rows 0-7 are zero)
    transpose_u32x4(M_a, M_b);
    clear_f32x8(dc_c);
    mma_16x16(dc_c, P_a, M_b, dc_c);

    // o = bf16(-dc) @ P (fp32 negate with fast-math ftz, then quantize)
    transpose_u32x4(P_a, P_b);
    #pragma unroll
    for (int j = 0; j < 4; ++j)
        negdc_a[j] = pack_bf16x2(dc_c[2 * j] * -1.0f, dc_c[2 * j + 1] * -1.0f);
    clear_f32x8(o_c);
    mma_16x16(o_c, negdc_a, P_b, o_c);

    // INV = P + bf16(o) (nonzero blocks disjoint, so the add is exact)
    #pragma unroll
    for (int j = 0; j < 4; ++j)
        o_b[j] = pack_bf16x2(o_c[2 * j], o_c[2 * j + 1]);
    {
        union U32B2 { uint32_t u; __nv_bfloat162 b2; };
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            U32B2 p{P_a[j]}, o{o_b[j]}, r;
            r.b2 = __hadd2(p.b2, o.b2);
            INV_c[j] = r.u;
        }
    }

    // Store: STSM bf16 result to smem
    Tensor tCsC_mma = thr_mma.partition_C(INV_bf16);
    Tensor tCrC = thr_mma.make_fragment_C(tCsC_mma);
    Tensor tCrC_bf16 = make_fragment_like<BF16>(tCrC);
    uint32_t* out_regs = reinterpret_cast<uint32_t*>(&tCrC_bf16(0));
    out_regs[0] = INV_c[0]; out_regs[1] = INV_c[1]; out_regs[2] = INV_c[2]; out_regs[3] = INV_c[3];

    auto smem_tiled_store = make_tiled_copy_C(Copy_Atom<SM90_U32x4_STSM_N, BF16>{}, mma);
    auto smem_thr_store = smem_tiled_store.get_slice(tid);
    Tensor tCsC_st = smem_thr_store.partition_D(INV_bf16);
    Tensor tCrC_st_view = smem_thr_store.retile_S(tCrC_bf16);
    copy(smem_tiled_store, tCrC_st_view, tCsC_st);
}

// ==================== FP32 <-> BF16 state conversion in SMEM ====================
// Both FP32 (K_SW32) and BF16 (K_INTER) layouts resolve to the same 8x8 atom
// structure with Swizzle<0,0,3>. Conversion operates per-atom:
//   - Each warp handles one 8x8 atom (64 elements)
//   - Each thread converts 2 elements
//   - Warp-level iteration over all atoms in the D x D state

template <class FP32Layout, class BF16Layout, int D, int NumThreads>
__device__ void smem_cvt_fp32_to_bf16(
    float* __restrict__ fp32_smem,
    cutlass::bfloat16_t* __restrict__ bf16_smem,
    int tid
) {
    using BF16 = cutlass::bfloat16_t;
    constexpr int kBlock = 8;
    constexpr int kBlocksPerDim = D / kBlock;
    constexpr int kTotalBlocks = kBlocksPerDim * kBlocksPerDim;
    constexpr int kWarpSize = 32;

    auto fp32_view = make_tensor(make_smem_ptr(fp32_smem), FP32Layout{});
    auto bf16_view = make_tensor(make_smem_ptr(bf16_smem), BF16Layout{});

    int warp_id = tid / kWarpSize;
    int lane_id = tid % kWarpSize;
    int num_warps = NumThreads / kWarpSize;

    for (int blk = warp_id; blk < kTotalBlocks; blk += num_warps) {
        int br = (blk / kBlocksPerDim) * kBlock;
        int bc = (blk % kBlocksPerDim) * kBlock;
        int e0 = lane_id * 2;
        int e1 = lane_id * 2 + 1;
        int r0 = br + e0 / kBlock, c0 = bc + e0 % kBlock;
        int r1 = br + e1 / kBlock, c1 = bc + e1 % kBlock;
        bf16_view(r0, c0) = BF16(fp32_view(r0, c0));
        bf16_view(r1, c1) = BF16(fp32_view(r1, c1));
    }
}

template <class BF16Layout, class FP32Layout, int D, int NumThreads>
__device__ void smem_cvt_bf16_to_fp32(
    cutlass::bfloat16_t* __restrict__ bf16_smem,
    float* __restrict__ fp32_smem,
    int tid
) {
    constexpr int kBlock = 8;
    constexpr int kBlocksPerDim = D / kBlock;
    constexpr int kTotalBlocks = kBlocksPerDim * kBlocksPerDim;
    constexpr int kWarpSize = 32;

    auto bf16_view = make_tensor(make_smem_ptr(bf16_smem), BF16Layout{});
    auto fp32_view = make_tensor(make_smem_ptr(fp32_smem), FP32Layout{});

    int warp_id = tid / kWarpSize;
    int lane_id = tid % kWarpSize;
    int num_warps = NumThreads / kWarpSize;

    for (int blk = warp_id; blk < kTotalBlocks; blk += num_warps) {
        int br = (blk / kBlocksPerDim) * kBlock;
        int bc = (blk % kBlocksPerDim) * kBlock;
        int e0 = lane_id * 2;
        int e1 = lane_id * 2 + 1;
        int r0 = br + e0 / kBlock, c0 = bc + e0 % kBlock;
        int r1 = br + e1 / kBlock, c1 = bc + e1 % kBlock;
        fp32_view(r0, c0) = bf16_to_f32(bf16_view(r0, c0));
        fp32_view(r1, c1) = bf16_to_f32(bf16_view(r1, c1));
    }
}

'''},
    {"op": "create", "file": "fla-prefill/prefill_kernels/flashkda/__init__.py", "content": r'''# Ported from flash_kda/__init__.py
#
# Verbatim except for package-relative import paths.
# (the import of the prebuilt flash_kda_C module is replaced by the JIT build below)
import os

import torch
from torch.utils.cpp_extension import load

# Build of the upstream extension (setup.py: same sources, include dirs and
# nvcc flags, sm_90a), compiled on first use with torch's JIT extension loader.
_HERE = os.path.dirname(os.path.abspath(__file__))
_CUTLASS = os.environ.get("PREFILL_CUTLASS_ROOT", "/opt/cutlass")
_EXT = None


def _ext():
    global _EXT
    if _EXT is None:
        _EXT = load(
            name="flash_kda_C",
            sources=[os.path.join(_HERE, "csrc", "flash_kda.cpp"),
                     os.path.join(_HERE, "csrc", "smxx", "fwd_launch.cu")],
            extra_include_paths=[os.path.join(_CUTLASS, "include"),
                                 os.path.join(_CUTLASS, "examples", "common"),
                                 os.path.join(_CUTLASS, "tools", "util", "include"),
                                 os.path.join(_HERE, "csrc")],
            extra_cflags=["-O3", "-Wno-psabi"],
            extra_cuda_cflags=["-O3", "-U__CUDA_NO_HALF_OPERATORS__", "-U__CUDA_NO_HALF_CONVERSIONS__",
                               "-U__CUDA_NO_HALF2_OPERATORS__", "-U__CUDA_NO_BFLOAT16_CONVERSIONS__",
                               "--expt-relaxed-constexpr", "--expt-extended-lambda", "--use_fast_math",
                               "--ptxas-options=--register-usage-level=10", "-lineinfo",
                               "--threads", os.environ.get("NVCC_THREADS", "8"),
                               "-gencode", "arch=compute_90a,code=sm_90a"],
            verbose=False,
        )
    return _EXT




def fwd(q, k, v, g, beta, scale, out, A_log, dt_bias, lower_bound, initial_state=None, final_state=None, cu_seqlens=None):
    """FlashKDA forward (Flash Kimi Delta Attention).

    Args:
        q (torch.Tensor): Query, bf16, shape ``[B, T, H, K]``.
        k (torch.Tensor): Key, bf16, shape ``[B, T, H, K]``.
        v (torch.Tensor): Value, bf16, shape ``[B, T, H, V]``.
        g (torch.Tensor): Gate before activation, bf16, shape ``[B, T, H, K]``.
        beta (torch.Tensor): Beta logits (pre-activation; sigmoid is applied
            internally), bf16, shape ``[B, T, H]``.
        scale (float): Scaling factor.
        out (torch.Tensor): Output buffer, bf16, shape ``[B, T, H, V]``. Written
            in place.
        A_log (torch.Tensor): Log-gate parameter, fp32, shape ``[H]``.
        dt_bias (torch.Tensor): Gate bias, fp32, shape ``[H, K]``.
        lower_bound (float): Gate lower bound, expected in ``[-5.0, 0]``.
        initial_state (torch.Tensor, optional): Initial recurrent state, bf16
            or fp32. Shape ``[B, H, V, K]`` for batched mode, or ``[N, H, V, K]``
            for varlen mode. ``None`` means start from zero.
        final_state (torch.Tensor, optional): Output buffer for the final
            recurrent state. Same dtype/shape rules as ``initial_state``.
        cu_seqlens (torch.Tensor, optional): Cumulative sequence lengths, int64,
            shape ``[N+1]``. When provided, ``B`` must be 1.

    Notes:
        * Currently requires ``K = V = 128``.
        * All input tensors must be CUDA, contiguous, and have the dtypes
          listed above.
    """
    B, T_seq, H = q.shape[0], q.shape[1], q.shape[2]
    T_total = B * T_seq
    N = cu_seqlens.numel() - 1 if cu_seqlens is not None else B

    _C = _ext()
    workspace = torch.empty(_C.get_workspace_size(T_total, H, N), dtype=torch.uint8, device=q.device)

    _C.fwd(q, k, v, g, beta, float(scale), out, workspace, A_log, dt_bias, lower_bound,
             initial_state=initial_state, final_state=final_state, cu_seqlens=cu_seqlens)
'''},
]
