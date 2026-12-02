"""Reference baseline `dfsattn` (DFSAttn) for this task, as a SparseSelfAttention."""




































































import math

import torch


SPARSITY = 0.3
SPARSITY_DCRT = 0.1
TILE_SIZE = 16
BLOCK_SIZE = 128
SKIP_LAYERS = (0,)
UPSTREAM_SKIP_STEPS = 12
UPSTREAM_CACHE_INTERVAL = 12
UPSTREAM_NUM_STEPS = 50
CACHE_FLAG = True
SCORE_HEAD_CHUNK = 8


def schedule_for(num_steps):

    skip_steps = int(round(UPSTREAM_SKIP_STEPS * num_steps / UPSTREAM_NUM_STEPS))
    cache_interval = max(1, int(round(UPSTREAM_CACHE_INTERVAL * num_steps / UPSTREAM_NUM_STEPS)))
    return skip_steps, cache_interval



def compute_cache_schedule(step_idx, skip_steps, cache_interval, sparsity, sparsity_dcrt):

    if cache_interval <= 0:
        raise ValueError("cache_interval must be greater than 0.")

    if step_idx < skip_steps:
        return False, sparsity

    raw_interval_idx = (step_idx - skip_steps) // cache_interval
    if sparsity_dcrt > 0:
        max_valid_interval = max(0, math.ceil(sparsity / sparsity_dcrt) - 1)
    else:
        max_valid_interval = raw_interval_idx
    interval_idx = min(raw_interval_idx, max_valid_interval)
    is_cache_step = (
        raw_interval_idx <= max_valid_interval
        and (step_idx - skip_steps) % cache_interval == 0
    )
    current_sparsity = sparsity - interval_idx * sparsity_dcrt
    current_sparsity = min(1.0, max(0.0, current_sparsity))
    return is_cache_step, current_sparsity



def hilbert3d_perm(f, h, w):

    import numpy as np
    from hilbert import encode

    dtype = torch.long
    num_dims = 3
    max_dim = max(w, h, f)
    num_bits = max(1, math.ceil(math.log2(max_dim))) if max_dim > 1 else 1
    xs = torch.arange(w, dtype=dtype)
    ys = torch.arange(h, dtype=dtype)
    zs = torch.arange(f, dtype=dtype)
    X = xs.repeat_interleave(h * f)
    Y = ys.repeat_interleave(f).repeat(w)
    Z = zs.repeat(w * h)
    linear_idx = (Z * (h * w) + Y * w + X).to(dtype)
    coords_np = np.column_stack([X.cpu().numpy(), Y.cpu().numpy(), Z.cpu().numpy()])
    hilbert_codes = encode(coords_np, num_dims, num_bits)
    hilbert_codes_tensor = torch.from_numpy(hilbert_codes.astype(np.int64)).to("cpu", dtype=dtype)
    order = torch.argsort(hilbert_codes_tensor)
    perm = linear_idx[order]
    return perm


_PERM = {}


def get_permutation(grid, device=None):
    key = tuple(int(x) for x in grid)
    if key not in _PERM:
        perm = hilbert3d_perm(*key)
        inv_perm = torch.empty_like(perm)
        inv_perm[perm] = torch.arange(perm.size(0), dtype=inv_perm.dtype)
        _PERM[key] = (perm, inv_perm)
    perm, inv_perm = _PERM[key]
    if device is not None and perm.device != torch.device(device):
        perm, inv_perm = perm.to(device), inv_perm.to(device)
        _PERM[key] = (perm, inv_perm)
    return perm, inv_perm



def pooled_tiles(x, perm, block_dim, tile_size):


    _, seq_len, num_heads, head_dim = x.shape
    padded_len = math.ceil(seq_len / block_dim) * block_dim
    buf = torch.zeros((padded_len, num_heads, head_dim), device=x.device, dtype=x.dtype)
    torch.index_select(x[0], 0, perm, out=buf[:seq_len])
    tiles = buf.view(padded_len // tile_size, tile_size, num_heads, head_dim).mean(dim=1)
    del buf
    return tiles.transpose(0, 1).unsqueeze(0).contiguous()


def compute_block_mask(q, k, perm, sparse_ratio, block_dim=BLOCK_SIZE, tile_size=TILE_SIZE, head_chunk=SCORE_HEAD_CHUNK):

    bsz, seq_len, num_heads, head_dim = q.shape
    assert bsz == 1, "DFS Attention with block sparse currently supports batch size 1."
    assert block_dim % tile_size == 0
    scale_factor = 1.0 / math.sqrt(head_dim)
    q_block_num = k_block_num = math.ceil(seq_len / block_dim)
    tiles_per_block = block_dim // tile_size

    q_video_tiles = pooled_tiles(q, perm, block_dim, tile_size)
    k_tiles = pooled_tiles(k, perm, block_dim, tile_size)
    score = q_video_tiles @ k_tiles.transpose(-2, -1)
    del q_video_tiles, k_tiles
    score.mul_(scale_factor)

    block_value_sums = torch.empty((1, num_heads, q_block_num, k_block_num), device=q.device, dtype=score.dtype)
    for h0 in range(0, num_heads, head_chunk):
        h1 = min(num_heads, h0 + head_chunk)
        tile_score = score[:, h0:h1].softmax(dim=-1)
        block_value_sums[:, h0:h1] = (
            tile_score.view(1, h1 - h0, q_block_num, tiles_per_block, k_block_num, tiles_per_block)
            .sum(dim=(3, 5))
        )
        del tile_score
    del score

    topk_block_num = max(1, int(sparse_ratio * k_block_num))
    _, topk_indices = torch.topk(block_value_sums, k=topk_block_num, dim=-1)
    selected_mask = torch.zeros((bsz, num_heads, q_block_num, k_block_num), dtype=torch.bool, device=q.device)
    selected_mask.scatter_(-1, topk_indices, True)
    return selected_mask.squeeze(0)



def _block_sparse_attn_func():
    from block_sparse_attn_mit import block_sparse_attn_func
    return block_sparse_attn_func


def run_block_sparse_attention(q, k, v, perm, inv_perm, block_mask, cu_seqlens, head_mask_type):

    _, seq_len, num_heads, head_dim = q.shape
    q_bs = q[0].index_select(0, perm)
    k_bs = k[0].index_select(0, perm)
    v_bs = v[0].index_select(0, perm)
    base_blockmask = block_mask.unsqueeze(0).repeat(cu_seqlens.numel() - 1, 1, 1, 1).bool()
    x = _block_sparse_attn_func()(
        q_bs,
        k_bs,
        v_bs,
        cu_seqlens,
        cu_seqlens,
        head_mask_type=head_mask_type,
        streaming_info=None,
        base_blockmask=base_blockmask,
        max_seqlen_q_=seq_len,
        max_seqlen_k_=seq_len,
        p_dropout=0.0,
        deterministic=False,
        softmax_scale=None,
        is_causal=False,
        exact_streaming=False,
        return_attn_probs=False,
    )
    del q_bs, k_bs, v_bs
    x = x.view(seq_len, num_heads, head_dim)
    return x.index_select(0, inv_perm).unsqueeze(0)


def dense_attention(q, k, v):
    import flash_attn_interface
    out = flash_attn_interface.flash_attn_func(q, k, v, causal=False)
    return out[0] if isinstance(out, (tuple, list)) else out



class SparseSelfAttention:
    def __init__(self, layer_idx, num_heads, head_dim, grid, num_steps):
        self.layer_idx = int(layer_idx)
        self.num_heads = int(num_heads)
        self.head_dim = int(head_dim)
        self.grid = tuple(int(x) for x in grid)
        self.num_steps = int(num_steps)
        self.L = self.grid[0] * self.grid[1] * self.grid[2]
        self.skip_steps, self.cache_interval = schedule_for(self.num_steps)
        self.cu_seqlens = None
        self.head_mask_type = None
        get_permutation(self.grid)

    def reset(self):
        pass

    def is_dense(self, step):

        return self.layer_idx in SKIP_LAYERS or step < self.skip_steps

    def schedule(self, step):

        return compute_cache_schedule(step, self.skip_steps, self.cache_interval, SPARSITY, SPARSITY_DCRT)

    def __call__(self, q, k, v, step, timestep, state):
        B, L, Hn, D = q.shape
        assert B == 1 and L == self.L
        if self.is_dense(step):
            return dense_attention(q, k, v)
        device = q.device
        perm, inv_perm = get_permutation(self.grid, device)
        if self.cu_seqlens is None or self.cu_seqlens.device != device:
            self.cu_seqlens = torch.tensor([0, L, L], dtype=torch.int32, device=device)
            self.head_mask_type = torch.tensor([1] * Hn, device=device, dtype=torch.int32)
        is_cache_step, sparse_ratio = self.schedule(step)
        cache_flag = CACHE_FLAG and is_cache_step
        block_mask = state.get("block_mask")
        if block_mask is None or cache_flag:
            with torch.no_grad():
                block_mask = compute_block_mask(q, k, perm, sparse_ratio)
            if cache_flag:
                state["block_mask"] = block_mask
        return run_block_sparse_attention(q, k, v, perm, inv_perm, block_mask, self.cu_seqlens, self.head_mask_type)
