# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""
Flash Attention v2 with JVP
===============

This is a Triton implementation of the Flash Attention v2 algorithm from Tri Dao (https://tridao.me/publications/flash2/flash2.pdf)

Taken from https://github.com/triton-lang/triton/blob/main/python/tutorials/06-fused-attention.py

Modified 2025/03; Author: Kaiwen Zheng (zkwthu@gmail.com)

(1) Simplified version, combining Triton forward and official backward

(2) Support Jacobian-vector-product (JVP) computation in the forward pass

Credits: OpenAI kernel team

Extra Credits:

* Original flash attention paper (https://arxiv.org/abs/2205.14135)
* Rabe and Staats (https://arxiv.org/pdf/2112.05682v2.pdf)

Citation:

{zheng2025rcm,
  title={Large Scale Diffusion Distillation via Score-Regularized Continuous-Time Consistency},
  author={Zheng, Kaiwen and Wang, Yuji and Ma, Qianli and Chen, Huayu and Zhang, Jintao and Balaji, Yogesh and Chen, Jianfei and Liu, Ming-Yu and Zhu, Jun and Zhang, Qinsheng},
  journal={arXiv preprint arXiv:2510.08431},
  year={2025}
}

-------------------------------------------------------------------------------
TaskKit provenance (cv-video-ar-distill-init, READ-ONLY harness)
-------------------------------------------------------------------------------
Vendored from NVlabs/rcm (Apache-2.0):
  * rcm/utils/flash_attention_jvp_triton.py: `_magi_configs`, the `_attn_fwd_magi`
    kernel and the MagiMask branch of `_attention.forward` (as `attention_magi`);
  * rcm/utils/magimask.py: `MagiMask`, `merge_k_ranges`, `group_q_ranges_csr`,
    `build_qtile_tasks`, `prepare_magi_csr_and_tasks` (verbatim, without the
    matplotlib visualisers).
This is the masked fused FlashAttention-2 JVP kernel Causal-rCM's teacher-forcing
sCM uses (rcm/utils/jvp_helper.py `FlexOrSdpaLocalAttentionWithT`, block size 64 on
compute capability 9.0, else 128).  Changes, all marked "TaskKit":
  (a) a constexpr HAS_T: with HAS_T=False the kernel computes the primal output
      only (no tangent loads, the three JVP accumulators are compiled out) -- the
      primal of a forward-mode pass; HAS_T=True is the upstream kernel unchanged;
      HAS_T joins the autotune key;
  (b) the unmasked `_attn_fwd` kernel, the flash-attn backward and the self-tests
      are dropped (forward-mode use only; any mask, including the full one, is
      expressed as MagiMask ranges by taskrt_vidinit/jvp_attention.py).
  (c) the launcher passes the constexpr arguments positionally (HAS_T placed before
      the autotuned BLOCK_N): the image's Triton 3.1 autotuner builds its cache key
      from positional arguments only.
  (d) the two `while` loops over the key intervals and their BLOCK_N tiles are
      written as `for` loops over the same bounds: Triton 3.1's Hopper
      fence-insertion pass aborts on scf.while.
  (e) an early config prune: on compute capability 9.0, configs with
      num_warps * 16 > BLOCK_M are skipped (Triton 3.1 aborts the whole process
      compiling them -- an assertion, not an exception the autotuner can catch).
  (f) precision of the tangent: upstream rounds P~ * tS to bf16 before the B~ = H~ V
      dot, so a large row-common component of tS (its exact contribution to the
      tangent is zero: it cancels against mu * O) leaves a rounding error of order
      2^-9 |tS| |V|, large on the teacher-forcing JVP pass.  Here B~ uses the same
      rounded P~ as O~ and carries P~ * tS as a bf16 hi + lo pair (one extra dot per
      tile).
"""

from typing import List, Tuple
from dataclasses import dataclass

import numpy as np
import torch
import triton
import triton.language as tl


_magi_configs = [
    triton.Config({"BLOCK_N": BN}, num_stages=s, num_warps=w)
    for BN in [16, 32, 64, 128]
    for s in [3, 4, 7]
    for w in [4, 8]
]

def _prune_magi_configs(configs, named_args, **kwargs):
    # TaskKit (e): on Hopper one warpgroup (4 warps) covers 64 query rows; Triton 3.1
    # aborts the process (mma -> mma layout assertion) compiling num_warps * 16 > BLOCK_M
    if torch.cuda.get_device_capability() == (9, 0):
        return [c for c in configs if c.num_warps * 16 <= named_args["BLOCK_M"]]
    return configs


@triton.autotune(_magi_configs, key=["SEQ_LEN_Q", "SEQ_LEN_KV", "HEAD_DIM_QK", "HEAD_DIM_V", "BLOCK_M", "HAS_T"],
                 prune_configs_by={"early_config_prune": _prune_magi_configs})
@triton.jit
def _attn_fwd_magi(
    Q, K, V,
    tQ, tK, tV,
    sm_scale,                 # fp32 scalar
    LSE,                      # [B, H, SEQ_LEN_Q] fp32 (natural log)
    O, tO,                    # [B, H, SEQ_LEN_Q, HEAD_DIM_V]

    stride_qb, stride_qh, stride_qm, stride_qd,
    stride_kb, stride_kh, stride_kn, stride_kd,
    stride_vb, stride_vh, stride_vn, stride_vd,
    stride_ob, stride_oh, stride_om, stride_od,

    # Magi slice CSR
    q_unique_ptr,             # [G,2] int32
    k_ranges_ptr,             # [K,2] int32
    qk_map_ptr,               # [G+1] int32

    # tasks
    task_group_ptr,           # [T] int32
    task_qtile_ptr,           # [T] int32

    B: tl.constexpr, H: tl.constexpr,
    SEQ_LEN_Q: tl.constexpr, SEQ_LEN_KV: tl.constexpr,
    HEAD_DIM_QK: tl.constexpr, HEAD_DIM_V: tl.constexpr,
    BLOCK_M: tl.constexpr,
    HAS_T: tl.constexpr,      # TaskKit (a): False -> primal output only
    BLOCK_N: tl.constexpr,
):
    pid_task = tl.program_id(0).to(tl.int64)
    pid_bh = tl.program_id(1).to(tl.int64)

    off_b = pid_bh // H
    off_h = pid_bh % H

    # task payload
    g = tl.load(task_group_ptr + pid_task).to(tl.int32)
    qtile = tl.load(task_qtile_ptr + pid_task).to(tl.int32)

    # q range [q0,q1)
    q0 = tl.load(q_unique_ptr + g.to(tl.int64) * 2 + 0).to(tl.int32)
    q1 = tl.load(q_unique_ptr + g.to(tl.int64) * 2 + 1).to(tl.int32)

    offs_m  = qtile.to(tl.int32) * BLOCK_M + tl.arange(0, BLOCK_M).to(tl.int32)   # token ids
    offs_n  = tl.arange(0, BLOCK_N).to(tl.int32)
    offs_dq = tl.arange(0, HEAD_DIM_QK)
    offs_dv = tl.arange(0, HEAD_DIM_V)

    # q mask: within real Q and within this slice q-range
    m_in_q = offs_m < SEQ_LEN_Q
    m_in_slice = (offs_m >= q0) & (offs_m < q1)
    m_mask = m_in_q & m_in_slice

    # base pointers for this (b, h)
    q_base = off_b * stride_qb + off_h * stride_qh
    k_base = off_b * stride_kb + off_h * stride_kh
    v_base = off_b * stride_vb + off_h * stride_vh
    o_base = off_b * stride_ob + off_h * stride_oh

    # load Q / tQ
    Q_ptrs  = Q  + q_base + offs_m[:, None].to(tl.int64) * stride_qm + offs_dq[None, :].to(tl.int64) * stride_qd
    q  = tl.load(Q_ptrs,  mask=m_mask[:, None], other=0.0)
    if HAS_T:
        tQ_ptrs = tQ + q_base + offs_m[:, None].to(tl.int64) * stride_qm + offs_dq[None, :].to(tl.int64) * stride_qd
        tq = tl.load(tQ_ptrs, mask=m_mask[:, None], other=0.0)

    # streaming softmax stats (log2 domain)
    m_i = tl.full([BLOCK_M], -float("inf"), dtype=tl.float32)
    l_i = tl.zeros([BLOCK_M], dtype=tl.float32)

    # JVP accumulators (unnormalized, in the same exp2(logit-m_i) basis)
    o_i = tl.zeros([BLOCK_M, HEAD_DIM_V], dtype=tl.float32)
    A_i = tl.zeros([BLOCK_M, HEAD_DIM_V], dtype=tl.float32)
    B_i = tl.zeros([BLOCK_M, HEAD_DIM_V], dtype=tl.float32)
    r_i = tl.zeros([BLOCK_M], dtype=tl.float32)

    qk_scale_log2 = sm_scale * 1.4426950408889634  # *= 1/ln(2)

    # interval list for group g
    beg = tl.load(qk_map_ptr + g.to(tl.int64)).to(tl.int32)
    end = tl.load(qk_map_ptr + g.to(tl.int64) + 1).to(tl.int32)
    # TaskKit (d): `for` over the same bounds instead of upstream's `while` loops
    # (Triton 3.1's Hopper fence-insertion pass rejects scf.while)
    for i in range(beg, end):
        # [k0,k1)
        k0 = tl.load(k_ranges_ptr + i.to(tl.int64) * 2 + 0).to(tl.int32)
        k1 = tl.load(k_ranges_ptr + i.to(tl.int64) * 2 + 1).to(tl.int32)
        k0 = tl.maximum(k0, 0)
        k1 = tl.minimum(k1, SEQ_LEN_KV)

        # align start to BLOCK_N to help scheduling; mask out <k0
        n_start = (k0 // BLOCK_N) * BLOCK_N

        for start_n in range(n_start, k1, BLOCK_N):
            start_n = tl.multiple_of(start_n, BLOCK_N)
            n_idx = start_n + offs_n
            n_mask = (n_idx >= k0) & (n_idx < k1) & (n_idx < SEQ_LEN_KV)

            # K / tK: [Dq, BN]
            K_ptrs  = K  + k_base + n_idx[None, :].to(tl.int64) * stride_kn + offs_dq[:, None].to(tl.int64) * stride_kd
            k  = tl.load(K_ptrs,  mask=n_mask[None, :], other=0.0)

            # qk in log2 domain
            qk = tl.dot(q, k).to(tl.float32) * qk_scale_log2
            # masked rows (outside slice) must contribute nothing
            qk = tl.where(m_mask[:, None], qk, -float("inf"))
            qk = tl.where(n_mask[None, :], qk, -float("inf"))

            # flash2 streaming update
            row_max = tl.max(qk, axis=1)
            m_ij = tl.maximum(m_i, row_max)
            m_ij_safe = tl.where(m_ij == -float("inf"), 0.0, m_ij)

            p = tl.math.exp2(qk - m_ij_safe[:, None])  # unnormalized P~
            l_ij = tl.sum(p, axis=1)
            alpha = tl.math.exp2(m_i - m_ij_safe)

            l_i = l_i * alpha + l_ij
            o_i = o_i * alpha[:, None]
            if HAS_T:
                A_i = A_i * alpha[:, None]
                B_i = B_i * alpha[:, None]
                r_i = r_i * alpha
            m_i = m_ij

            # V / tV: [BN, Dv]
            V_ptrs  = V  + v_base + n_idx[:, None].to(tl.int64) * stride_vn + offs_dv[None, :].to(tl.int64) * stride_vd
            v  = tl.load(V_ptrs,  mask=n_mask[:, None], other=0.0)

            p_f = p.to(v.dtype)
            o_i = tl.dot(p_f, v, o_i)

            if HAS_T:
                tK_ptrs = tK + k_base + n_idx[None, :].to(tl.int64) * stride_kn + offs_dq[:, None].to(tl.int64) * stride_kd
                tk = tl.load(tK_ptrs, mask=n_mask[None, :], other=0.0)
                tV_ptrs = tV + v_base + n_idx[:, None].to(tl.int64) * stride_vn + offs_dv[None, :].to(tl.int64) * stride_vd
                tv = tl.load(tV_ptrs, mask=n_mask[:, None], other=0.0)

                # tS (natural domain)
                tS = (tl.dot(tq, k).to(tl.float32) + tl.dot(q, tk).to(tl.float32)) * sm_scale
                tS = tl.where(m_mask[:, None] & n_mask[None, :], tS, 0.0)

                Htilde = p * tS
                r_i += tl.sum(Htilde, axis=1)

                # TaskKit (f): B~ = (P~ * tS) V with the same bf16-rounded P~ as O~ and the
                # product carried as a bf16 hi + lo pair (two dots), so a row-common part of tS
                # cancels against mu * O in the epilogue instead of leaving its bf16 rounding
                # error (upstream: one dot of bf16(P~ * tS))
                Hq = p_f.to(tl.float32) * tS
                H_hi = Hq.to(v.dtype)
                H_lo = (Hq - H_hi.to(tl.float32)).to(v.dtype)
                A_i = tl.dot(p_f, tv, A_i)
                B_i = tl.dot(H_hi, v, B_i)
                B_i = tl.dot(H_lo, v, B_i)


    # epilogue (only store masked rows)
    l_i_safe = tl.where(l_i == 0.0, 1.0, l_i)
    inv_l = 1.0 / l_i_safe

    O_i  = o_i * inv_l[:, None]

    lse = (m_i + tl.math.log2(l_i_safe)) * 0.6931471805599453  # ln2

    O_ptrs   = O  + o_base + offs_m[:, None].to(tl.int64) * stride_om + offs_dv[None, :].to(tl.int64) * stride_od
    LSE_ptrs = LSE + (off_b * H + off_h).to(tl.int64) * SEQ_LEN_Q + offs_m.to(tl.int64)

    tl.store(O_ptrs,  O_i.to(O.type.element_ty),   mask=m_mask[:, None])
    tl.store(LSE_ptrs, lse, mask=m_mask)
    if HAS_T:
        A_n  = A_i * inv_l[:, None]
        B_n  = B_i * inv_l[:, None]
        mu   = r_i * inv_l
        tO_i = A_n + B_n - mu[:, None] * O_i
        tO_ptrs  = tO + o_base + offs_m[:, None].to(tl.int64) * stride_om + offs_dv[None, :].to(tl.int64) * stride_od
        tl.store(tO_ptrs, tO_i.to(tO.type.element_ty), mask=m_mask[:, None])


# ----------------------------------------------------------------------------
# MagiMask
# ----------------------------------------------------------------------------

def merge_k_ranges(q_ranges: torch.Tensor, k_ranges: torch.Tensor, KV_real: int) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    For each consecutive block of identical q_range:
      - clip k to [0, KV_real]
      - drop invalid (k1<=k0)
      - sort by k0
      - merge overlaps/touching
    Asserts each q-group keeps >=1 valid k-range.
    """
    assert q_ranges.shape == k_ranges.shape and q_ranges.ndim == 2 and q_ranges.shape[1] == 2
    dev = q_ranges.device

    q_cpu = q_ranges.detach().cpu().to(torch.int64).numpy()
    k_cpu = k_ranges.detach().cpu().to(torch.int64).numpy()

    order = np.lexsort((q_cpu[:, 1], q_cpu[:, 0]))
    q_cpu = q_cpu[order]
    k_cpu = k_cpu[order]

    out_q: List[Tuple[int, int]] = []
    out_k: List[Tuple[int, int]] = []

    R = q_cpu.shape[0]
    i = 0
    while i < R:
        q0, q1 = q_cpu[i]
        assert q0 < q1, f"Invalid q range [{q0}, {q1})"
        j = i
        segs: List[Tuple[int, int]] = []
        while j < R and q_cpu[j, 0] == q0 and q_cpu[j, 1] == q1:
            k0, k1 = k_cpu[j]
            k0 = max(0, min(KV_real, int(k0)))
            k1 = max(0, min(KV_real, int(k1)))
            if k1 > k0:
                segs.append((k0, k1))
            j += 1

        assert segs, f"Empty-k group for q=[{q0},{q1})."

        segs.sort(key=lambda x: x[0])
        merged: List[Tuple[int, int]] = []
        cur_s, cur_e = segs[0]
        for s, e in segs[1:]:
            if s <= cur_e:  # overlap or touch
                cur_e = max(cur_e, e)
            else:
                merged.append((cur_s, cur_e))
                cur_s, cur_e = s, e
        merged.append((cur_s, cur_e))

        for s, e in merged:
            out_q.append((q0, q1))
            out_k.append((s, e))

        i = j

    q2 = torch.tensor(out_q, device=dev, dtype=torch.int32)
    k2 = torch.tensor(out_k, device=dev, dtype=torch.int32)
    return q2, k2


def group_q_ranges_csr(q_ranges: torch.Tensor, k_ranges: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Groups consecutive identical q_ranges into CSR:
      q_unique: [G,2] int32
      k_flat:   [R,2] int32
      qk_map:   [G+1] int32 offsets into k_flat
    Requires identical q_ranges are consecutive.
    """
    assert q_ranges.ndim == 2 and q_ranges.shape[1] == 2
    assert k_ranges.shape == q_ranges.shape

    q = q_ranges.contiguous()
    k = k_ranges.contiguous()

    same_as_prev = torch.zeros((q.shape[0],), device=q.device, dtype=torch.bool)
    if q.shape[0] > 1:
        same_as_prev[1:] = (q[1:, 0] == q[:-1, 0]) & (q[1:, 1] == q[:-1, 1])
    new_group = ~same_as_prev
    group_ids = torch.cumsum(new_group.to(torch.int32), dim=0) - 1  # [R]
    G = int(group_ids[-1].item()) + 1

    first_idx = torch.nonzero(new_group, as_tuple=False).squeeze(-1)  # [G]
    q_unique = q[first_idx].contiguous()

    counts = torch.bincount(group_ids, minlength=G)  # [G]
    qk_map = torch.zeros((G + 1,), device=q.device, dtype=torch.int32)
    qk_map[1:] = torch.cumsum(counts.to(torch.int32), dim=0)
    return q_unique, k, qk_map


def build_qtile_tasks(q_unique: torch.Tensor, Q_real: int, BLOCK_M: int) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Build task list: each task is (group_id, qtile_id) where qtile intersects q_range.
    Returns:
      task_group: [T] int32
      task_qtile: [T] int32
    """
    device = q_unique.device
    q0 = q_unique[:, 0].to(torch.int64).clamp(0, Q_real)
    q1 = q_unique[:, 1].to(torch.int64).clamp(0, Q_real)

    t0 = (q0 // BLOCK_M).to(torch.int64)
    t1 = ((q1 + BLOCK_M - 1) // BLOCK_M).to(torch.int64)  # exclusive
    lens = (t1 - t0).clamp(min=0)

    T = int(lens.sum().item())

    groups = torch.arange(q_unique.shape[0], device=device, dtype=torch.int64)
    task_group = torch.repeat_interleave(groups, lens).to(torch.int32)

    # per-task index within its group
    prefix = torch.cumsum(lens, dim=0) - lens
    task_prefix = torch.repeat_interleave(prefix, lens)
    idx_in_group = torch.arange(T, device=device, dtype=torch.int64) - task_prefix

    task_t0 = torch.repeat_interleave(t0, lens)
    task_qtile = (task_t0 + idx_in_group).to(torch.int32)

    return task_group.contiguous(), task_qtile.contiguous()


@dataclass(frozen=True)
class MagiMask:
    # slice CSR
    q_unique: torch.Tensor  # [G,2] int32
    k_flat: torch.Tensor  # [K,2] int32
    qk_map: torch.Tensor  # [G+1] int32

    # tasks
    task_group: torch.Tensor  # [T] int32
    task_qtile: torch.Tensor  # [T] int32

    # meta
    G: int
    T: int
    BLOCK_M: int


def prepare_magi_csr_and_tasks(q_ranges: torch.Tensor, k_ranges: torch.Tensor, Q_real: int, KV_real: int, BLOCK_M: int) -> MagiMask:
    q_ranges, k_ranges = merge_k_ranges(q_ranges, k_ranges, KV_real=KV_real)
    q_unique, k_flat, qk_map = group_q_ranges_csr(q_ranges, k_ranges)
    # sanity: q coverage (partition, no gaps/overlaps)
    qu = q_unique.detach().to("cpu").to(torch.int64).numpy()
    assert qu.shape[0] > 0 and qu[0, 0] == 0 and qu[-1, 1] == Q_real, f"q_unique does not cover [0,Q_real)."
    for i in range(qu.shape[0] - 1):
        assert qu[i, 1] == qu[i + 1, 0], f"q_unique has gap/overlap at i={i}: {qu[i]} vs {qu[i+1]}"
    task_group, task_qtile = build_qtile_tasks(q_unique, Q_real=Q_real, BLOCK_M=BLOCK_M)
    return MagiMask(
        q_unique=q_unique.contiguous(),
        k_flat=k_flat.contiguous(),
        qk_map=qk_map.contiguous(),
        task_group=task_group,
        task_qtile=task_qtile,
        G=int(q_unique.shape[0]),
        T=int(task_group.numel()),
        BLOCK_M=int(BLOCK_M),
    )


# ----------------------------------------------------------------------------
# Launcher (the MagiMask branch of rcm's _attention.forward)
# ----------------------------------------------------------------------------

def attention_magi(q, k, v, tq, tk, tv, sm_scale, magi_mask: MagiMask, has_t=True, out=None, t_out=None):
    """
    q, tq: (batch_size, nheads, seqlen_q, d_qk); k, tk: (batch_size, nheads, seqlen_kv, d_qk);
    v, tv: (batch_size, nheads, seqlen_kv, d_v).  Returns (o, to); to is None when has_t is False
    (then tq, tk, tv are not read and may be None).  Only the rows of the mask's q-groups are
    written: pass zero-initialised `out` / `t_out` when the mask covers a subset of rows.
    """
    assert q.shape[:-2] == k.shape[:-2] and k.shape[:-2] == v.shape[:-2]
    assert k.shape[-2] == v.shape[-2] and q.shape[-1] == k.shape[-1]
    B, H = q.shape[:-2]
    SEQ_LEN_Q, SEQ_LEN_KV = q.shape[-2], k.shape[-2]
    HEAD_DIM_QK, HEAD_DIM_V = q.shape[-1], v.shape[-1]
    assert HEAD_DIM_QK in {16, 32, 64, 128, 256}
    assert HEAD_DIM_V in {16, 32, 64, 128, 256}
    if has_t:
        assert tq.shape == q.shape and tk.shape == k.shape and tv.shape == v.shape
        assert tq.stride() == q.stride() and tk.stride() == k.stride() and tv.stride() == v.stride()
    else:                                     # TaskKit (a): placeholders, never loaded
        tq, tk, tv = q, k, v
    if sm_scale is None:
        sm_scale = HEAD_DIM_QK ** (-0.5)
    o = out if out is not None else torch.empty((B, H, SEQ_LEN_Q, HEAD_DIM_V), device=q.device, dtype=q.dtype)
    to = None
    if has_t:
        to = t_out if t_out is not None else torch.empty_like(o)
    M = torch.empty((B, H, SEQ_LEN_Q), device=q.device, dtype=torch.float32)

    def grid(meta):
        return (magi_mask.T, B * H, 1)

    _attn_fwd_magi[grid](
        q, k, v,
        tq, tk, tv,
        sm_scale,
        M,
        o, to if has_t else o,
        q.stride(0), q.stride(1), q.stride(2), q.stride(3),
        k.stride(0), k.stride(1), k.stride(2), k.stride(3),
        v.stride(0), v.stride(1), v.stride(2), v.stride(3),
        o.stride(0), o.stride(1), o.stride(2), o.stride(3),

        magi_mask.q_unique,
        magi_mask.k_flat,
        magi_mask.qk_map,
        magi_mask.task_group,
        magi_mask.task_qtile,

        # TaskKit (c): positional -- Triton 3.1's autotuner reads its key from positional args only
        B, H,
        SEQ_LEN_Q, SEQ_LEN_KV,
        HEAD_DIM_QK, HEAD_DIM_V,
        magi_mask.BLOCK_M,
        bool(has_t),
    )
    return o, to
