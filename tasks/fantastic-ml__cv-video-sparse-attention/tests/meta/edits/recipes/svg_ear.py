"""Reference baseline `svg_ear` (SVG-EAR) for this task, as a SparseSelfAttention."""















































































































import math

import torch
import torch.nn.functional as F
import triton
import triton.language as tl




NUM_Q_CENTROIDS = 300
NUM_K_CENTROIDS = 1000
TOP_P_KMEANS_1P3B = 0.85
TOP_P_KMEANS_14B = 0.9
EAR_GAMMA = 1
EAR_MIN_KC_RATIO = 0.05
KMEANS_ITER_INIT = 50
KMEANS_ITER_STEP = 2
KMEANS_TOL = 1e-4
FIRST_TIMES_FP = 0.2
FIRST_LAYERS_FP = 0.03
ZERO_STEP_KMEANS_INIT = False


MODEL_CONFIG = {
    40: dict(num_layers=40, top_p_kmeans=TOP_P_KMEANS_14B),
    12: dict(num_layers=30, top_p_kmeans=TOP_P_KMEANS_1P3B),
}


def model_config(num_heads):

    return MODEL_CONFIG.get(int(num_heads), MODEL_CONFIG[12])


def dense_layers_for(num_heads):


    return max(1, round(FIRST_LAYERS_FP * model_config(num_heads)["num_layers"]))

DENSE_BACKEND = "fa3"
MAX_EXPANDED_KV_INDICES = 1 << 28




def density_calculation(dynamic_map, q_cluster_sizes, k_cluster_sizes):
    cfg, num_heads, qc_num, kc_num = dynamic_map.shape
    clustered_block_size = q_cluster_sizes[:, :, :, None] * k_cluster_sizes[:, :, None, :]
    masked_block_size = clustered_block_size * dynamic_map
    density = torch.sum(masked_block_size, dim=(2, 3)) / torch.sum(clustered_block_size, dim=(2, 3))
    return density





@triton.jit
def _centroid_update_chunk_kernel(
    x_ptr,
    sorted_idx_ptr,
    sorted_cluster_ptr,
    sum_ptr,
    count_ptr,
    B: tl.constexpr,
    N: tl.constexpr,
    D: tl.constexpr,
    K: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid_chunk = tl.program_id(axis=0)
    pid_b = tl.program_id(axis=1)

    b = pid_b
    chunk_start = pid_chunk * BLOCK_N

    if chunk_start >= N:
        return

    idx_batch_base = sorted_idx_ptr + b * N
    cid_batch_base = sorted_cluster_ptr + b * N
    x_batch_base = x_ptr + b * N * D

    offs_token = tl.arange(0, BLOCK_N)
    offs_dim = tl.arange(0, D)

    token_idx = chunk_start + offs_token
    valid_tok = token_idx < N
    first_token_idx = chunk_start
    last_token_idx = tl.minimum(chunk_start + BLOCK_N, N) - 1

    first_id = tl.load(cid_batch_base + first_token_idx)
    last_id = tl.load(cid_batch_base + last_token_idx)
    all_ids = tl.load(cid_batch_base + token_idx, mask=valid_tok, other=-1)

    all_tokens_idxs = tl.load(idx_batch_base + token_idx, mask=valid_tok, other=-1)

    load_mask = all_tokens_idxs[:, None] * D + offs_dim[None, :]

    for cid in range(first_id, last_id + 1):
        cluster_mask = all_ids == cid
        cluster_size = tl.sum(cluster_mask.to(tl.int32))
        if cluster_size != 0:
            cluster_feats = tl.load(x_batch_base + load_mask, mask=cluster_mask[:, None], other=0.0)
            cluster_feats = cluster_feats.to(tl.float32)
            sum_feats = tl.sum(cluster_feats, axis=0)
            dest_ptr = sum_ptr + (b * K + cid) * D + offs_dim
            tl.atomic_add(dest_ptr, sum_feats)
            tl.atomic_add(count_ptr + b * K + cid, cluster_size)



def triton_centroid_update_sorted_euclid(
    x: torch.Tensor, cluster_ids: torch.Tensor, old_centroids: torch.Tensor, *, BLOCK_N: int = 256
):
    assert x.is_cuda and cluster_ids.is_cuda, "Inputs must be on CUDA device"
    B, N, D = x.shape
    K = old_centroids.shape[1]

    sorted_cluster_ids, sorted_idx = torch.sort(cluster_ids, dim=-1)
    sorted_idx_int = sorted_idx.to(torch.int32)

    centroid_sums = torch.zeros((B, K, D), device=x.device, dtype=torch.float32)
    centroid_cnts = torch.zeros((B, K), device=x.device, dtype=torch.int32)

    grid = (triton.cdiv(N, BLOCK_N), B)
    _centroid_update_chunk_kernel[grid](
        x,
        sorted_idx_int,
        sorted_cluster_ids.to(torch.int32),
        centroid_sums,
        centroid_cnts,
        B,
        N,
        D,
        K,
        BLOCK_N=BLOCK_N,
    )

    counts_f = centroid_cnts.to(torch.float32).unsqueeze(-1).clamp(min=1.0)
    centroids = centroid_sums / counts_f
    empty_mask = (centroid_cnts == 0).unsqueeze(-1)
    centroids = torch.where(empty_mask, old_centroids.to(torch.float32), centroids)
    return centroids.to(x.dtype), centroid_cnts





_TUNE_CONFIGS = [
    triton.Config({"BLOCK_N": BN, "BLOCK_K": BK}, num_stages=4, num_warps=wp)
    for BN in [32, 64, 128]
    for BK in [32, 64, 128]
    for wp in [4, 8]
]


def _cfg_keep(conf):
    BN = conf.kwargs["BLOCK_N"]
    BK = conf.kwargs["BLOCK_K"]
    if BN * BK < 32 * 32 and conf.num_warps > 4:
        return False
    return True


_TUNE_CONFIGS = list(filter(_cfg_keep, _TUNE_CONFIGS))


@triton.autotune(_TUNE_CONFIGS, key=["N", "K"])
@triton.jit
def _euclid_assign_kernel(
    x_ptr,
    c_ptr,
    x_sq_ptr,
    out_ptr,
    B: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    D: tl.constexpr,
    stride_x_b: tl.constexpr,
    stride_x_n: tl.constexpr,
    stride_x_d: tl.constexpr,
    stride_c_b: tl.constexpr,
    stride_c_k: tl.constexpr,
    stride_c_d: tl.constexpr,
    stride_xsq_b: tl.constexpr,
    stride_xsq_n: tl.constexpr,
    stride_out_b: tl.constexpr,
    stride_out_n: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid_n = tl.program_id(0)
    pid_b = tl.program_id(1)

    n_start = pid_n * BLOCK_N
    n_offsets = n_start + tl.arange(0, BLOCK_N)
    n_mask = n_offsets < N

    offs_d = tl.arange(0, D)
    x_ptrs = x_ptr + pid_b * stride_x_b + n_offsets[:, None] * stride_x_n + offs_d[None, :] * stride_x_d
    x_tile = tl.load(x_ptrs, mask=n_mask[:, None], other=0.0)
    x_tile = x_tile

    xsq_ptrs = x_sq_ptr + pid_b * stride_xsq_b + n_offsets * stride_xsq_n
    x_sq_tile = tl.load(xsq_ptrs, mask=n_mask, other=0.0).to(tl.float32)

    best_dist = tl.full((BLOCK_N,), 3.4e38, tl.float32)
    best_idx = tl.zeros((BLOCK_N,), tl.int32)

    for k_start in range(0, K, BLOCK_K):
        k_offsets = k_start + tl.arange(0, BLOCK_K)
        k_mask = k_offsets < K

        c_ptrs = c_ptr + pid_b * stride_c_b + k_offsets[None, :] * stride_c_k + offs_d[:, None] * stride_c_d
        c_tile = tl.load(c_ptrs, mask=k_mask[None, :], other=0.0)
        c_tile = c_tile

        cent_sq = tl.sum(c_tile * c_tile, axis=0).to(tl.float32)

        cross = tl.dot(x_tile, c_tile).to(tl.float32)

        dist = x_sq_tile[:, None] + cent_sq[None, :] - 2.0 * cross
        dist = tl.maximum(dist, 0.0)

        dist = tl.where(k_mask[None, :], dist, 3.4e38)

        curr_min = tl.min(dist, axis=1)
        curr_idx = tl.argmin(dist, axis=1)

        update = curr_min < best_dist
        best_dist = tl.where(update, curr_min, best_dist)
        best_idx = tl.where(update, k_start + curr_idx, best_idx)

    out_ptrs = out_ptr + pid_b * stride_out_b + n_offsets * stride_out_n
    tl.store(out_ptrs, best_idx, mask=n_mask)


def euclid_assign_triton(
    x: torch.Tensor,
    centroids: torch.Tensor,
    x_sq: torch.Tensor,
    out: torch.Tensor = None,
    *,
    BLOCK_N: int = 128,
    BLOCK_K: int = 128,
) -> torch.Tensor:
    assert x.is_cuda and centroids.is_cuda and x_sq.is_cuda, "All tensors must be on CUDA"
    assert centroids.dtype == x.dtype, "centroids dtype mismatch"

    B, N, D = x.shape
    K = centroids.shape[1]
    assert centroids.shape == (B, K, D), "centroids shape mismatch"
    assert x_sq.shape == (B, N), "x_sq shape mismatch"

    if out is None:
        out = torch.empty((B, N), device=x.device, dtype=torch.int64)

    stride_x_b, stride_x_n, stride_x_d = x.stride()
    stride_c_b, stride_c_k, stride_c_d = centroids.stride()
    stride_xsq_b, stride_xsq_n = x_sq.stride()
    stride_out_b, stride_out_n = out.stride()

    grid = lambda META: (triton.cdiv(N, META["BLOCK_N"]), B)

    _euclid_assign_kernel[grid](
        x,
        centroids,
        x_sq,
        out,
        B,
        N,
        K,
        D,
        stride_x_b,
        stride_x_n,
        stride_x_d,
        stride_c_b,
        stride_c_k,
        stride_c_d,
        stride_xsq_b,
        stride_xsq_n,
        stride_out_b,
        stride_out_n,
    )
    return out



def _euclid_iter(x, x_sq, centroids):
    cluster_ids = euclid_assign_triton(x, centroids, x_sq)
    centroids_new, cluster_sizes = triton_centroid_update_sorted_euclid(x, cluster_ids, centroids)
    shift = (centroids_new - centroids).norm(dim=-1).max()
    return centroids_new, shift, cluster_ids, cluster_sizes



def batch_kmeans_Euclid(x, n_clusters, max_iters=100, tol=1e-4, init_centroids=None, verbose=False):


    B, N, D = x.shape

    x_sq = (x**2).sum(dim=-1)

    if init_centroids is None:
        indices = torch.randint(0, N, (B, n_clusters), device=x.device)
        centroids = torch.gather(x, dim=1, index=indices[..., None].expand(-1, -1, D))
    else:
        centroids = init_centroids

    centroids = centroids.view(B, n_clusters, D)

    for it in range(max_iters):
        centroids_new, center_shift, cluster_ids, cluster_sizes = _euclid_iter(x, x_sq, centroids)
        if verbose:
            print(f"Iter {it}, center shift: {center_shift.item():.6f}")
        if center_shift < tol:
            break
        centroids = centroids_new

    return cluster_ids, centroids, cluster_sizes, it + 1






@triton.jit
def _permute_kernel(
    X_ptr,
    IDX_ptr,
    Y_ptr,
    S: tl.constexpr,
    D: tl.constexpr,
    BLOCK_S: tl.constexpr,
):
    pid_bh = tl.program_id(0)
    tile_s = tl.program_id(1)

    s_offsets = tile_s * BLOCK_S + tl.arange(0, BLOCK_S)
    token_mask = s_offsets < S

    idx_ptrs = IDX_ptr + pid_bh * S + s_offsets
    src_row_idx = tl.load(idx_ptrs, mask=token_mask, other=0).to(tl.int32)

    d_offsets = tl.arange(0, D)

    src_ptrs = X_ptr + (pid_bh * S + src_row_idx[:, None]) * D + d_offsets[None, :]
    dst_ptrs = Y_ptr + (pid_bh * S + s_offsets[:, None]) * D + d_offsets[None, :]

    full_mask = token_mask[:, None]

    values = tl.load(src_ptrs, mask=full_mask, other=0.0)
    tl.store(dst_ptrs, values, mask=full_mask)


@triton.jit
def _inverse_permute_kernel(
    X_ptr,
    IDX_ptr,
    Y_ptr,
    S: tl.constexpr,
    D: tl.constexpr,
    BLOCK_S: tl.constexpr,
):
    pid_bh = tl.program_id(0)
    tile_s = tl.program_id(1)

    s_offsets = tile_s * BLOCK_S + tl.arange(0, BLOCK_S)
    token_mask = s_offsets < S

    idx_ptrs = IDX_ptr + pid_bh * S + s_offsets
    src_pos_idx = s_offsets.to(tl.int32)
    dst_pos_idx = tl.load(idx_ptrs, mask=token_mask, other=0).to(tl.int32)

    d_offsets = tl.arange(0, D)

    src_ptrs = X_ptr + (pid_bh * S + src_pos_idx[:, None]) * D + d_offsets[None, :]
    dst_ptrs = Y_ptr + (pid_bh * S + dst_pos_idx[:, None]) * D + d_offsets[None, :]

    full_mask = token_mask[:, None]

    values = tl.load(src_ptrs, mask=full_mask, other=0.0)
    tl.store(dst_ptrs, values, mask=full_mask)


def permute_tensor_by_labels_triton(tensor, labels, dim, *, sorted_indices=None):
    assert dim == 2, "permute_tensor_by_labels currently only supports dim==2 (sequence dimension)"
    assert tensor.dim() == 4, "Expected tensor shape [B,H,S,D]"
    assert tensor.is_cuda, "permute_tensor_by_labels requires CUDA tensors"

    B, H, S, D = tensor.shape
    BH = B * H

    if sorted_indices is not None:
        sorted_indices = sorted_indices.to(torch.int32).contiguous()
    else:
        assert labels is not None, "Either `labels` or `sorted_indices` must be provided."
        labels = labels.to(tensor.device)
        sorted_indices = torch.argsort(labels, dim=-1).to(torch.int32).contiguous()

    inp_flat = tensor.reshape(BH, S, D).contiguous()
    out_flat = torch.empty_like(inp_flat)

    BLOCK_S = 64
    n_s_tiles = triton.cdiv(S, BLOCK_S)
    grid = (BH, n_s_tiles)

    _permute_kernel[grid](inp_flat, sorted_indices, out_flat, S, D, BLOCK_S, num_warps=4)

    permuted_tensor = out_flat.reshape(B, H, S, D)
    return permuted_tensor, sorted_indices


def apply_inverse_permutation_triton(permuted_tensor, sorted_indices, dim):
    assert dim == 2, "apply_inverse_permutation currently only supports dim==2"
    assert permuted_tensor.dim() == 4, "Expected tensor shape [B,H,S,D]"
    assert permuted_tensor.is_cuda, "apply_inverse_permutation requires CUDA tensors"

    B, H, S, D = permuted_tensor.shape
    BH = B * H

    sorted_indices = sorted_indices.to(torch.int32).contiguous()

    inp_flat = permuted_tensor.reshape(BH, S, D).contiguous()
    out_flat = torch.empty_like(inp_flat)

    BLOCK_S = 64
    n_s_tiles = triton.cdiv(S, BLOCK_S)
    grid = (BH, n_s_tiles)

    _inverse_permute_kernel[grid](inp_flat, sorted_indices, out_flat, S, D, BLOCK_S, num_warps=4)

    original_tensor = out_flat.reshape(B, H, S, D)
    return original_tensor





@triton.jit
def _precompute_v_stats_kernel(
    value_ptr,
    value_centroids_ptr,
    kc_offsets_ptr,
    value_norm_sq_ptr,
    centroid_value_dot_ptr,
    centroid_value_sq_ptr,
    kc_num,
    num_heads,
    D: tl.constexpr,
    stride_vb,
    stride_vh,
    stride_vs,
    stride_vd,
    stride_vcb,
    stride_vch,
    stride_vckc,
    stride_vcd,
    stride_norm_b, stride_norm_h, stride_norm_s,
    stride_vc_sq_b, stride_vc_sq_h, stride_vc_sq_kc,
    BLOCK_S: tl.constexpr,
):



    pid_bh = tl.program_id(axis=1)
    kc_idx = tl.program_id(axis=0)

    batch_idx = pid_bh // num_heads
    head_idx = pid_bh % num_heads

    offset_base = pid_bh * (kc_num + 1)
    token_start = tl.load(kc_offsets_ptr + offset_base + kc_idx)
    token_end = tl.load(kc_offsets_ptr + offset_base + kc_idx + 1)

    offs_d = tl.arange(0, D)
    value_centroid = tl.load(
        value_centroids_ptr
        + batch_idx * stride_vcb
        + head_idx * stride_vch
        + kc_idx * stride_vckc
        + offs_d * stride_vcd,
        mask=offs_d < D,
        other=0.0,
    )


    centroid_value_sq = tl.sum(value_centroid * value_centroid)
    tl.store(
        centroid_value_sq_ptr + batch_idx * stride_vc_sq_b + head_idx * stride_vc_sq_h + kc_idx,
        centroid_value_sq,
    )

    offs_s = tl.arange(0, BLOCK_S)
    for token_offset in range(token_start, token_end, BLOCK_S):
        block_size = tl.minimum(BLOCK_S, token_end - token_offset)
        token_mask = offs_s < block_size

        value_block = tl.load(
            value_ptr
            + batch_idx * stride_vb
            + head_idx * stride_vh
            + (token_offset + offs_s)[:, None] * stride_vs
            + offs_d[None, :] * stride_vd,
            mask=token_mask[:, None] & (offs_d[None, :] < D),
            other=0.0,
        )

        value_norm_sq = tl.sum(value_block * value_block, axis=1)
        centroid_value_dot = tl.sum(value_centroid[None, :] * value_block, axis=1)

        tl.store(
            value_norm_sq_ptr + batch_idx * stride_norm_b + head_idx * stride_norm_h + token_offset + offs_s,
            value_norm_sq,
            mask=token_mask,
        )
        tl.store(
            centroid_value_dot_ptr + batch_idx * stride_norm_b + head_idx * stride_norm_h + token_offset + offs_s,
            centroid_value_dot,
            mask=token_mask,
        )



@triton.jit
def _error_estimation_kernel(
    query_centroids_ptr,
    key_tokens_ptr,
    kc_offsets_ptr,
    qc_sz_ptr,
    kc_sz_ptr,
    efficiency_scores_ptr,
    value_norm_sq_ptr,
    centroid_value_dot_ptr,
    centroid_logits_ptr,
    centroid_value_sq_ptr,
    qc_num,
    kc_num,
    scale,
    B,
    num_heads,
    gamma,
    eps,
    stride_qb,
    stride_qh,
    stride_qqc,
    stride_qd,
    stride_kb,
    stride_kh,
    stride_ks,
    stride_kd,
    stride_qc_sz_b, stride_qc_sz_h, stride_qc_sz_qc,
    stride_kc_sz_b, stride_kc_sz_h, stride_kc_sz_kc,
    stride_eb, stride_eh, stride_eqc, stride_ekc,
    stride_norm_b, stride_norm_h, stride_norm_s,
    stride_cb, stride_ch, stride_cqc, stride_ckc,
    stride_vc_sq_b, stride_vc_sq_h, stride_vc_sq_kc,
    BLOCK_SIZE_Q: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
    D: tl.constexpr,
):



    pid_bh = tl.program_id(axis=1)
    pid_q_block = tl.program_id(axis=0)

    batch_idx = pid_bh // num_heads
    head_idx = pid_bh % num_heads

    query_cluster_idx = pid_q_block * BLOCK_SIZE_Q + tl.arange(0, BLOCK_SIZE_Q)
    query_cluster_mask = query_cluster_idx < qc_num

    offs_d = tl.arange(0, D)
    offs_k = tl.arange(0, BLOCK_SIZE_K)

    query_centroids = tl.load(
        query_centroids_ptr
        + batch_idx * stride_qb
        + head_idx * stride_qh
        + query_cluster_idx[:, None] * stride_qqc
        + offs_d[None, :] * stride_qd,
        mask=query_cluster_mask[:, None],
        other=0.0,
    )

    query_cluster_sizes = tl.load(
        qc_sz_ptr
        + batch_idx * stride_qc_sz_b
        + head_idx * stride_qc_sz_h
        + query_cluster_idx * stride_qc_sz_qc,
        mask=query_cluster_mask,
        other=0.0,
    ).to(tl.float32)

    offset_base = pid_bh * (kc_num + 1)
    key_cluster_start = tl.load(kc_offsets_ptr + offset_base)
    centroid_logits_base = (
        centroid_logits_ptr
        + batch_idx * stride_cb
        + head_idx * stride_ch
        + query_cluster_idx * stride_cqc
    )

    for kc_idx in range(kc_num):
        key_cluster_end = tl.load(kc_offsets_ptr + offset_base + kc_idx + 1)


        centroid_logit = tl.load(
            centroid_logits_base + kc_idx * stride_ckc,
            mask=query_cluster_mask,
            other=0.0,
        ).to(tl.float32)
        centroid_value_sq = tl.load(
            centroid_value_sq_ptr + batch_idx * stride_vc_sq_b + head_idx * stride_vc_sq_h + kc_idx
        )
        key_cluster_size = tl.load(
            kc_sz_ptr + batch_idx * stride_kc_sz_b + head_idx * stride_kc_sz_h + kc_idx
        ).to(tl.float32)

        running_max = centroid_logit
        squared_sum = tl.zeros([BLOCK_SIZE_Q], dtype=tl.float32)
        cross_sum = tl.zeros([BLOCK_SIZE_Q], dtype=tl.float32)

        for token_offset in range(key_cluster_start, key_cluster_end, BLOCK_SIZE_K):
            block_size = tl.minimum(BLOCK_SIZE_K, key_cluster_end - token_offset)
            key_token_mask = offs_k < block_size

            key_block = tl.load(
                key_tokens_ptr
                + batch_idx * stride_kb
                + head_idx * stride_kh
                + (token_offset + offs_k)[:, None] * stride_ks
                + offs_d[None, :] * stride_kd,
                mask=key_token_mask[:, None],
                other=0.0,
            )
            value_norm_sq = tl.load(
                value_norm_sq_ptr + batch_idx * stride_norm_b + head_idx * stride_norm_h + token_offset + offs_k,
                mask=key_token_mask,
                other=0.0,
            )
            centroid_value_dot = tl.load(
                centroid_value_dot_ptr + batch_idx * stride_norm_b + head_idx * stride_norm_h + token_offset + offs_k,
                mask=key_token_mask,
                other=0.0,
            )

            attn = tl.dot(query_centroids, tl.trans(key_block)) * scale
            attn = tl.where(
                query_cluster_mask[:, None] & key_token_mask[None, :],
                attn,
                -float("inf"),
            )

            block_max = tl.max(attn, axis=1)
            new_running_max = tl.maximum(running_max, block_max)

            squared_rescale = tl.exp(2.0 * (running_max - new_running_max))
            cross_rescale = tl.exp(running_max - new_running_max)

            attn_prob = tl.exp(attn - new_running_max[:, None])
            attn_prob = tl.where(
                query_cluster_mask[:, None] & key_token_mask[None, :],
                attn_prob,
                0.0,
            )


            squared_sum = squared_sum * squared_rescale + tl.sum(attn_prob * attn_prob * value_norm_sq[None, :], axis=1)
            cross_sum = cross_sum * cross_rescale + tl.sum(attn_prob * centroid_value_dot[None, :], axis=1)

            running_max = new_running_max

        centroid_prob = tl.exp(centroid_logit - running_max)
        acc_error = squared_sum - 2.0 * centroid_prob * cross_sum
        acc_error += (centroid_prob * centroid_prob) * centroid_value_sq * key_cluster_size
        acc_error = acc_error * tl.exp(2.0 * running_max)
        acc_error = tl.maximum(acc_error, eps)

        block_area = tl.maximum(query_cluster_sizes * key_cluster_size, eps)
        efficiency_scores = tl.log(acc_error) - gamma * tl.log(block_area)

        tl.store(
            efficiency_scores_ptr
            + batch_idx * stride_eb
            + head_idx * stride_eh
            + query_cluster_idx * stride_eqc
            + kc_idx * stride_ekc,
            efficiency_scores,
            mask=query_cluster_mask,
        )

        key_cluster_start = key_cluster_end



def error_estimation_triton(
    query_centroids: torch.Tensor,
    key_centroids: torch.Tensor,
    value_centroids: torch.Tensor,
    permuted_K: torch.Tensor,
    permuted_V: torch.Tensor,
    qc_sz: torch.Tensor,
    kc_sz: torch.Tensor,
    c_logits: torch.Tensor,
    gamma: float,
    eps: float,
    BLOCK_SIZE_Q: int = 64,
    BLOCK_SIZE_K: int = 32,
):







    B, H, qc_num, D = query_centroids.shape
    kc_num = key_centroids.shape[2]
    seq_len = permuted_K.shape[2]
    device = query_centroids.device
    scale = D ** -0.5


    kc_offsets = torch.zeros((B, H, kc_num + 1), device=device, dtype=torch.long)
    torch.cumsum(kc_sz, dim=-1, out=kc_offsets[..., 1:])

    value_norm_sq = torch.empty((B, H, seq_len), device=device, dtype=torch.float32)
    centroid_value_dot = torch.empty((B, H, seq_len), device=device, dtype=torch.float32)
    centroid_value_sq = torch.empty((B, H, kc_num), device=device, dtype=torch.float32)

    precompute_grid = (kc_num, B * H)
    _precompute_v_stats_kernel[precompute_grid](
        permuted_V,
        value_centroids,
        kc_offsets,
        value_norm_sq,
        centroid_value_dot,
        centroid_value_sq,
        kc_num,
        H,
        D,
        permuted_V.stride(0),
        permuted_V.stride(1),
        permuted_V.stride(2),
        permuted_V.stride(3),
        value_centroids.stride(0),
        value_centroids.stride(1),
        value_centroids.stride(2),
        value_centroids.stride(3),
        value_norm_sq.stride(0),
        value_norm_sq.stride(1),
        value_norm_sq.stride(2),
        centroid_value_sq.stride(0),
        centroid_value_sq.stride(1),
        centroid_value_sq.stride(2),
        BLOCK_S=64,
        num_warps=4,
    )

    efficiency_scores = torch.empty((B, H, qc_num, kc_num), device=device, dtype=torch.float32)
    grid = ((qc_num + BLOCK_SIZE_Q - 1) // BLOCK_SIZE_Q, B * H)

    _error_estimation_kernel[grid](
        query_centroids,
        permuted_K,
        kc_offsets,
        qc_sz,
        kc_sz,
        efficiency_scores,
        value_norm_sq,
        centroid_value_dot,
        c_logits,
        centroid_value_sq,
        qc_num,
        kc_num,
        scale,
        B,
        H,
        gamma,
        eps,
        query_centroids.stride(0),
        query_centroids.stride(1),
        query_centroids.stride(2),
        query_centroids.stride(3),
        permuted_K.stride(0),
        permuted_K.stride(1),
        permuted_K.stride(2),
        permuted_K.stride(3),
        qc_sz.stride(0),
        qc_sz.stride(1),
        qc_sz.stride(2),
        kc_sz.stride(0),
        kc_sz.stride(1),
        kc_sz.stride(2),
        efficiency_scores.stride(0),
        efficiency_scores.stride(1),
        efficiency_scores.stride(2),
        efficiency_scores.stride(3),
        value_norm_sq.stride(0),
        value_norm_sq.stride(1),
        value_norm_sq.stride(2),
        c_logits.stride(0),
        c_logits.stride(1),
        c_logits.stride(2),
        c_logits.stride(3),
        centroid_value_sq.stride(0),
        centroid_value_sq.stride(1),
        centroid_value_sq.stride(2),
        BLOCK_SIZE_Q=BLOCK_SIZE_Q,
        BLOCK_SIZE_K=BLOCK_SIZE_K,
        D=D,
        num_warps=4,
    )

    return efficiency_scores



@torch.inference_mode()
def identify_dynamic_map_estimated(
    q_perm,
    k_perm,
    v_perm,
    qc_sz,
    kc_sz,
    qcentroids,
    kcentroids,
    vcentroids,
    top_p=0.9,
    gamma=1.0,
    min_kc_ratio=0.0,
):









    B, H, _, D = q_perm.shape
    device = q_perm.device
    scale = D ** -0.5
    eps = 1e-8

    qc_num = qcentroids.shape[2]
    kc_num = kcentroids.shape[2]


    centroid_logits = torch.einsum("bhqd,bhkd->bhqk", qcentroids, kcentroids) * scale

    efficiency_scores = error_estimation_triton(
        qcentroids,
        kcentroids,
        vcentroids,
        k_perm,
        v_perm,
        qc_sz,
        kc_sz,
        centroid_logits,
        gamma,
        eps,
    )

    block_area = (qc_sz.unsqueeze(-1) * kc_sz.unsqueeze(-2)).to(torch.float32)


    key_cluster_log_sizes = torch.log(kc_sz.to(qcentroids.dtype) + eps)
    budget_logits = centroid_logits + key_cluster_log_sizes.unsqueeze(2)

    budget_probs = torch.softmax(budget_logits, dim=-1)
    sorted_budget_probs, budget_sorted_indices = torch.sort(budget_probs, dim=-1, descending=True)
    cumulative_budget_probs = torch.cumsum(sorted_budget_probs, dim=-1)
    budget_keep_mask = cumulative_budget_probs <= top_p
    budget_keep_mask = F.pad(budget_keep_mask[..., :-1], (1, 0), value=True)

    preserve_len = 0
    if min_kc_ratio > 0:
        preserve_len = max(1, int(min_kc_ratio * kc_num))
        budget_preserve_len = max(1, int(min_kc_ratio * kc_num * 2))
        budget_keep_mask[..., :budget_preserve_len] = True

    sorted_block_area = torch.gather(block_area, -1, budget_sorted_indices)
    budget_per_qc = (budget_keep_mask.to(block_area.dtype) * sorted_block_area).sum(dim=-1, keepdim=True)


    guaranteed_mask = torch.zeros((B, H, qc_num, kc_num), dtype=torch.bool, device=device)
    if preserve_len > 0:
        guaranteed_mask.scatter_(-1, budget_sorted_indices[..., :preserve_len], True)

    guaranteed_cost = (guaranteed_mask.to(block_area.dtype) * block_area).sum(dim=-1, keepdim=True)
    remaining_budget = (budget_per_qc - guaranteed_cost).clamp_(min=0.0)

    efficiency_scores.masked_fill_(guaranteed_mask, -1e10)

    _, sorted_efficiency_indices = torch.sort(efficiency_scores, dim=-1, descending=True)
    sorted_candidate_area = torch.gather(block_area, -1, sorted_efficiency_indices)
    cumulative_candidate_cost = torch.cumsum(sorted_candidate_area, dim=-1)

    dynamic_keep_mask = (cumulative_candidate_cost - sorted_candidate_area) < remaining_budget
    dynamic_mask = torch.zeros_like(guaranteed_mask)
    dynamic_mask.scatter_(-1, sorted_efficiency_indices, dynamic_keep_mask)

    return guaranteed_mask | dynamic_mask





@triton.jit
def _scatter_mean_contiguous_kernel(
    src_ptr, size_ptr, offsets_ptr, out_ptr,
    C, H, L, D, K,
    stride_src_c, stride_src_h, stride_src_l, stride_src_d,
    stride_size_c, stride_size_h, stride_size_k,
    stride_off_c, stride_off_h, stride_off_k,
    stride_out_c, stride_out_h, stride_out_k, stride_out_d,
    BLOCK_D: tl.constexpr,
):
    pid = tl.program_id(0)

    k_idx = pid % K
    bh_idx = pid // K
    h_idx = bh_idx % H
    c_idx = bh_idx // H

    count_ptr = size_ptr + c_idx * stride_size_c + h_idx * stride_size_h + k_idx * stride_size_k
    count = tl.load(count_ptr)

    if count <= 0:
        return

    off_ptr = offsets_ptr + c_idx * stride_off_c + h_idx * stride_off_h + k_idx * stride_off_k
    start_idx = tl.load(off_ptr)

    cols = tl.arange(0, BLOCK_D)
    d_mask = cols < D

    src_ptr_base = (
        src_ptr
        + c_idx * stride_src_c
        + h_idx * stride_src_h
        + start_idx * stride_src_l
        + cols * stride_src_d
    )

    acc = tl.zeros([BLOCK_D], dtype=tl.float32)

    for i in range(count):
        val = tl.load(src_ptr_base + i * stride_src_l, mask=d_mask, other=0.0)
        acc += val

    mean_val = acc / count


    out_ptr_final = (
        out_ptr
        + c_idx * stride_out_c
        + h_idx * stride_out_h
        + k_idx * stride_out_k
        + cols * stride_out_d
    )

    tl.store(out_ptr_final, mean_val.to(out_ptr.dtype.element_ty), mask=d_mask)



def scatter_mean_fused(src, size):





    C, H, L, D = src.shape
    K = size.shape[-1]

    offsets = torch.zeros_like(size)
    offsets[..., 1:] = torch.cumsum(size[..., :-1], dim=-1)

    out = torch.zeros((C, H, K, D), device=src.device, dtype=src.dtype)

    BLOCK_D = triton.next_power_of_2(D)

    grid = (C * H * K, )
    _scatter_mean_contiguous_kernel[grid](
        src, size, offsets, out,
        C, H, L, D, K,
        src.stride(0), src.stride(1), src.stride(2), src.stride(3),
        size.stride(0), size.stride(1), size.stride(2),
        offsets.stride(0), offsets.stride(1), offsets.stride(2),
        out.stride(0), out.stride(1), out.stride(2), out.stride(3),
        BLOCK_D=BLOCK_D
    )
    return out






@triton.jit
def _fused_qc_kernel_opt(
    Q,
    K_centroids,
    V_centroids,
    block_mask_map,
    block_col_sz,
    O_flash,
    LSE_flash,
    QC_INDPTR,
    LSE_final,
    Out,
    stride_qh,
    stride_qs,
    stride_qd,
    stride_ch,
    stride_cn,
    stride_cd,
    stride_mb,
    stride_mh,
    stride_mq,
    stride_mk,
    stride_szb,
    stride_szh,
    stride_szn,
    stride_ipb,
    stride_iph,
    stride_ipn,
    sm_scale,
    B,
    H,
    S,
    D: tl.constexpr,
    KC_NUM: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):

    qc_idx = tl.program_id(0)
    bh_idx = tl.program_id(1)
    batch_idx = bh_idx // H
    head_idx = bh_idx % H


    qc_indptr_ptr = QC_INDPTR + batch_idx * stride_ipb + head_idx * stride_iph + qc_idx * stride_ipn
    start_s = tl.load(qc_indptr_ptr)
    end_s = tl.load(qc_indptr_ptr + 1)

    LN2 = 0.69314718056
    offs_d = tl.arange(0, D)


    mask_base = block_mask_map + batch_idx * stride_mb + head_idx * stride_mh + qc_idx * stride_mq
    size_base = block_col_sz + batch_idx * stride_szb + head_idx * stride_szh

    q_base = Q + bh_idx * stride_qh
    o_flash_base = O_flash + bh_idx * stride_qh
    lse_flash_base = LSE_flash + bh_idx * S
    k_centroids_base = K_centroids + bh_idx * stride_ch
    v_centroids_base = V_centroids + bh_idx * stride_ch

    for m_start in range(start_s, end_s, BLOCK_M):

        m_offsets = m_start + tl.arange(0, BLOCK_M)
        m_mask = m_offsets < end_s


        lse_f = tl.load(lse_flash_base + m_offsets, mask=m_mask, other=-float("inf"))
        m_i = lse_f * LN2
        l_i = tl.where(m_mask, 1.0, 0.0)

        q_ptrs = q_base + m_offsets[:, None] * stride_qs + offs_d[None, :]
        q = tl.load(q_ptrs, mask=m_mask[:, None], other=0.0)


        acc_ptrs = o_flash_base + m_offsets[:, None] * stride_qs + offs_d[None, :]
        acc = tl.load(acc_ptrs, mask=m_mask[:, None], other=0.0).to(tl.float32)

        for n_start in range(0, KC_NUM, BLOCK_N):

            n_offsets = n_start + tl.arange(0, BLOCK_N)
            n_mask = n_offsets < KC_NUM

            k_ptrs = k_centroids_base + n_offsets[:, None] * stride_cn + offs_d[None, :]
            k = tl.load(k_ptrs, mask=n_mask[:, None], other=0.0)

            scores = tl.dot(q, tl.trans(k)) * sm_scale


            weights = tl.load(size_base + n_offsets * stride_szn, mask=n_mask, other=0.0)
            scores += tl.math.log(weights[None, :] + 1e-6)

            masks = tl.load(mask_base + n_offsets * stride_mk, mask=n_mask, other=1)
            scores = tl.where((masks == 0)[None, :] & n_mask[None, :], scores, -float("inf"))


            m_ij = tl.max(scores, axis=1)
            m_next = tl.maximum(m_i, m_ij)

            alpha = tl.math.exp(m_i - m_next)
            p = tl.math.exp(scores - m_next[:, None])

            l_tile = tl.sum(p, axis=1)
            l_i_next = l_i * alpha + l_tile

            v_ptrs = v_centroids_base + n_offsets[:, None] * stride_cn + offs_d[None, :]
            v = tl.load(v_ptrs, mask=n_mask[:, None], other=0.0)

            acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)

            m_i = m_next
            l_i = l_i_next


        out_final = acc / l_i[:, None]

        tl.store(LSE_final + bh_idx * S + m_offsets, m_i + tl.math.log(l_i), mask=m_mask)
        tl.store(
            Out + bh_idx * stride_qh + m_offsets[:, None] * stride_qs + offs_d[None, :],
            out_final.to(Out.dtype.element_ty),
            mask=m_mask[:, None],
        )





def _vector_sparse_indices_buffer(block_mask_map, block_col_sz, device):


    n = int((block_mask_map.to(torch.int64) * block_col_sz.to(torch.int64).unsqueeze(-2)).sum().item())
    return torch.empty(n + 1, dtype=torch.int32, device=device)


def dynamic_block_sparse_prune_fwd_flashinfer(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    k_centroids: torch.Tensor,
    v_centroids: torch.Tensor,
    block_mask_map: torch.Tensor,
    block_row_sz: torch.Tensor,
    block_col_sz: torch.Tensor,
    is_cpu: bool = True,
):

    B, H, S, D = q.shape
    qc_num, kc_num = block_mask_map.shape[-2:]
    scale = D ** -0.5

    assert block_mask_map.shape == (B, H, qc_num, kc_num)
    assert (
        all(t.device == torch.device("cpu") for t in [block_mask_map, block_row_sz, block_col_sz]) if is_cpu else True
    )


    import flashinfer



    float_workspace_buffer = torch.empty(128 * 1024 * 1024, device=q.device)
    vector_sparse_indices_buffer = _vector_sparse_indices_buffer(block_mask_map, block_col_sz, q.device)

    wrapper = flashinfer.sparse.VariableBlockSparseAttentionWrapper(float_workspace_buffer, backend="auto")

    wrapper.reset_workspace_buffer(
        float_workspace_buffer=wrapper._float_workspace_buffer,
        int_workspace_buffer=wrapper._int_workspace_buffer,
        vector_sparse_indices_buffer=vector_sparse_indices_buffer,
        vector_sparse_indptr_buffer=wrapper._vector_sparse_indptr_buffer,
    )



    wrapper.plan(
        block_mask_map=block_mask_map.reshape(B * H, qc_num, kc_num),
        block_row_sz=block_row_sz.reshape(B * H, qc_num),
        block_col_sz=block_col_sz.reshape(B * H, kc_num),
        num_qo_heads=B * H,
        num_kv_heads=B * H,
        head_dim=D,
        q_data_type=q.dtype,
        kv_data_type=k.dtype,
    )

    o_flash, lse_flash = wrapper.run(
        q.view(B * H, S, D),
        k.view(B * H, S, D),
        v.view(B * H, S, D),
        return_lse=True,
    )


    num_heads = B * H
    qc_indptr = torch.zeros((B, H, qc_num + 1), device=q.device, dtype=torch.int32)
    qc_indptr[..., 1:] = torch.cumsum(block_row_sz.to(q.device), dim=-1)

    q_flat = q.view(num_heads, S, D)
    k_centroids_flat = k_centroids.view(num_heads, kc_num, D)
    v_centroids_flat = v_centroids.view(num_heads, kc_num, D)

    o_final = torch.empty((num_heads, S, D), device=q.device, dtype=q.dtype)
    lse_final = torch.empty((num_heads, S), device=q.device, dtype=torch.float32)
    grid = (qc_num, num_heads)

    _fused_qc_kernel_opt[grid](
        Q=q_flat,
        K_centroids=k_centroids_flat,
        V_centroids=v_centroids_flat,
        block_mask_map=block_mask_map,
        block_col_sz=block_col_sz,
        O_flash=o_flash,
        LSE_flash=lse_flash,
        QC_INDPTR=qc_indptr,
        LSE_final=lse_final,
        Out=o_final,
        stride_qh=q_flat.stride(0),
        stride_qs=q_flat.stride(1),
        stride_qd=q_flat.stride(2),
        stride_ch=k_centroids_flat.stride(0),
        stride_cn=k_centroids_flat.stride(1),
        stride_cd=k_centroids_flat.stride(2),
        stride_mb=block_mask_map.stride(0),
        stride_mh=block_mask_map.stride(1),
        stride_mq=block_mask_map.stride(2),
        stride_mk=block_mask_map.stride(3),
        stride_szb=block_col_sz.stride(0),
        stride_szh=block_col_sz.stride(1),
        stride_szn=block_col_sz.stride(2),
        stride_ipb=qc_indptr.stride(0),
        stride_iph=qc_indptr.stride(1),
        stride_ipn=qc_indptr.stride(2),
        sm_scale=scale,
        B=B,
        H=H,
        S=S,
        D=D,
        KC_NUM=kc_num,
        BLOCK_M=128,
        BLOCK_N=64,
        num_warps=4,
        num_stages=2,
    )

    return o_final.view(B, H, S, D)


def _head_groups(block_mask_map, block_col_sz, limit):


    counts = (block_mask_map.to(torch.int64) * block_col_sz.to(torch.int64).unsqueeze(-2)).sum(dim=(0, 2, 3)).tolist()
    groups, h0, acc = [], 0, 0
    for h, c in enumerate(counts):
        if h > h0 and acc + c > limit:
            groups.append((h0, h))
            h0, acc = h, 0
        acc += c
    groups.append((h0, len(counts)))
    return groups


def _prune_attention(q_perm, k_perm, v_perm, kcentroids, vcentroids, estimate_map, qc_sz_s, kc_sz_s):
    groups = _head_groups(estimate_map, kc_sz_s, MAX_EXPANDED_KV_INDICES)
    if len(groups) == 1:
        return dynamic_block_sparse_prune_fwd_flashinfer(
            q_perm, k_perm, v_perm, kcentroids, vcentroids, estimate_map, qc_sz_s, kc_sz_s, is_cpu=False
        )
    out = torch.empty_like(q_perm)
    for h0, h1 in groups:
        out[:, h0:h1] = dynamic_block_sparse_prune_fwd_flashinfer(
            q_perm[:, h0:h1], k_perm[:, h0:h1], v_perm[:, h0:h1], kcentroids[:, h0:h1].contiguous(),
            vcentroids[:, h0:h1].contiguous(), estimate_map[:, h0:h1].contiguous(), qc_sz_s[:, h0:h1].contiguous(),
            kc_sz_s[:, h0:h1].contiguous(), is_cpu=False,
        )
    return out





def _dense_attention(query, key, value):

    if DENSE_BACKEND == "fa3":
        from flash_attn_interface import flash_attn_func

        o = flash_attn_func(query.transpose(1, 2), key.transpose(1, 2), value.transpose(1, 2))
        if isinstance(o, tuple):
            o = o[0]
        return o.transpose(1, 2)
    return F.scaled_dot_product_attention(query, key, value, dropout_p=0.0, is_causal=False)





class SparseSelfAttention:


    def __init__(self, layer_idx: int, num_heads: int, head_dim: int, grid: tuple, num_steps: int):
        self.layer_idx = int(layer_idx)
        self.num_heads = int(num_heads)
        self.head_dim = int(head_dim)
        self.grid = tuple(int(g) for g in grid)
        self.seq_len = self.grid[0] * self.grid[1] * self.grid[2]
        self.num_steps = int(num_steps)

        self.num_fp_timesteps = math.floor(FIRST_TIMES_FP * self.num_steps)
        self.first_layers_fp = dense_layers_for(self.num_heads)
        self.top_p_kmeans = model_config(self.num_heads)["top_p_kmeans"]

        self.record_density = False
        self.last_density = None

    def reset(self) -> None:
        self.last_density = None

    def is_dense(self, step: int) -> bool:

        return self.layer_idx < self.first_layers_fp or int(step) < self.num_fp_timesteps


    def kmeans_clustering(self, query, key, state):
        cfg, num_heads, seq_len, dim = query.size()
        if "q_centroids" not in state:
            qlabels, qcentroids, qcluster_sizes, qiter = batch_kmeans_Euclid(
                query.view(cfg * num_heads, seq_len, dim),
                n_clusters=NUM_Q_CENTROIDS,
                max_iters=KMEANS_ITER_INIT,
                tol=KMEANS_TOL,
            )
            klabels, kcentroids, kcluster_sizes, kiter = batch_kmeans_Euclid(
                key.view(cfg * num_heads, seq_len, dim),
                n_clusters=NUM_K_CENTROIDS,
                max_iters=KMEANS_ITER_INIT,
                tol=KMEANS_TOL,
            )
        else:
            qlabels, qcentroids, qcluster_sizes, qiter = batch_kmeans_Euclid(
                query.view(cfg * num_heads, seq_len, dim),
                n_clusters=NUM_Q_CENTROIDS,
                max_iters=KMEANS_ITER_STEP,
                tol=KMEANS_TOL,
                init_centroids=state["q_centroids"],
            )
            klabels, kcentroids, kcluster_sizes, kiter = batch_kmeans_Euclid(
                key.view(cfg * num_heads, seq_len, dim),
                n_clusters=NUM_K_CENTROIDS,
                max_iters=KMEANS_ITER_STEP,
                tol=KMEANS_TOL,
                init_centroids=state["k_centroids"],
            )
        state["q_centroids"] = qcentroids
        state["k_centroids"] = kcentroids
        return qlabels, qcentroids, qcluster_sizes, qiter, klabels, kcentroids, kcluster_sizes, kiter


    def semantic_aware_permutation(self, query, key, value, state):
        cfg, num_heads, seq_len, dim = query.size()


        qlabels, qcentroids, qcluster_sizes, _, klabels, kcentroids, kcluster_sizes, _ = self.kmeans_clustering(
            query, key, state
        )

        q_cluster_sizes = qcluster_sizes.view(cfg, num_heads, NUM_Q_CENTROIDS)
        k_cluster_sizes = kcluster_sizes.view(cfg, num_heads, NUM_K_CENTROIDS)

        q_permuted, q_sorted_indices = permute_tensor_by_labels_triton(query, qlabels, dim=2)
        k_permuted, k_sorted_indices = permute_tensor_by_labels_triton(key, klabels, dim=2)
        v_permuted, _ = permute_tensor_by_labels_triton(value, klabels, dim=2, sorted_indices=k_sorted_indices)
        vcentroids = scatter_mean_fused(
            v_permuted.view(cfg, num_heads, seq_len, dim), k_cluster_sizes.view(cfg, num_heads, NUM_K_CENTROIDS)
        )

        return (
            q_permuted,
            k_permuted,
            v_permuted,
            None,
            None,
            q_cluster_sizes,
            k_cluster_sizes,
            q_sorted_indices,
            qcentroids.view(cfg, num_heads, NUM_Q_CENTROIDS, dim),
            kcentroids.view(cfg, num_heads, NUM_K_CENTROIDS, dim),
            vcentroids.view(cfg, num_heads, NUM_K_CENTROIDS, dim),
        )


    def __call__(self, q, k, v, step: int, timestep: float, state: dict):
        B, L, H, D = q.shape
        assert B == 1, "Batch size must be 1 for kmeans block sparse attention"
        query = q.transpose(1, 2)
        key = k.transpose(1, 2)
        value = v.transpose(1, 2)

        if self.is_dense(step):
            if ZERO_STEP_KMEANS_INIT:

                self.kmeans_clustering(query.contiguous(), key.contiguous(), state)
            out = _dense_attention(query, key, value)
            if self.record_density:
                self.last_density = 1.0
            return out.transpose(1, 2).contiguous()

        query = query.contiguous()
        key = key.contiguous()
        (
            q_perm,
            k_perm,
            v_perm,
            _,
            _,
            qc_sz_s,
            kc_sz_s,
            q_sorted_indices,
            qcentroids,
            kcentroids,
            vcentroids,
        ) = self.semantic_aware_permutation(query, key, value, state)
        del query, key, value

        estimate_map = identify_dynamic_map_estimated(
            q_perm,
            k_perm,
            v_perm,
            qc_sz_s,
            kc_sz_s,
            qcentroids,
            kcentroids,
            vcentroids,
            top_p=self.top_p_kmeans,
            gamma=EAR_GAMMA,
            min_kc_ratio=EAR_MIN_KC_RATIO,
        ).contiguous()

        output_permuted = _prune_attention(
            q_perm, k_perm, v_perm, kcentroids, vcentroids, estimate_map, qc_sz_s, kc_sz_s
        )

        attn_output = apply_inverse_permutation_triton(output_permuted, q_sorted_indices, dim=2)

        if self.record_density:

            self.last_density = float(density_calculation(estimate_map, qc_sz_s, kc_sz_s).mean().item())

        return attn_output.reshape(B, H, L, D).transpose(1, 2).contiguous()
