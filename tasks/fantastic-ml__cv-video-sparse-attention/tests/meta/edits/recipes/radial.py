"""Reference baseline `radial` (Radial Attention) for this task, as a SparseSelfAttention."""
















































































import torch


BLOCK_SIZE = 128
DECAY_FACTOR = 0.2
DENSE_LAYERS = 1
UPSTREAM_DENSE_TIMESTEPS = 12
UPSTREAM_NUM_STEPS = 50
MODEL_TYPE = "wan"
SPARSE_TYPE = "radial"
WORKSPACE_BYTES = 128 * 1024 * 1024
FLASHINFER_BACKEND = "fa2"
USE_VERBATIM_MASK_BUILDER = False
DENSE_KERNEL = "fa3"


def dense_timesteps_for(num_steps: int) -> int:

    return int(round(UPSTREAM_DENSE_TIMESTEPS * num_steps / UPSTREAM_NUM_STEPS))



def shrinkMaskStrict(mask, block_size=128):
    seqlen = mask.shape[0]
    block_num = seqlen // block_size
    mask = mask[:block_num * block_size, :block_num * block_size].view(block_num, block_size, block_num, block_size)
    col_densities = mask.sum(dim=1) / block_size

    non_zero_densities = col_densities > 0
    high_density_cols = col_densities > 1 / 3
    frac_high_density_cols = high_density_cols.sum(dim=-1) / (non_zero_densities.sum(dim=-1) + 1e-9)
    block_mask = frac_high_density_cols > 0.6
    block_mask[0:0] = True
    block_mask[-1:-1] = True
    return block_mask


def get_diagonal_split_mask(i, j, token_per_frame, sparse_type, query):
    assert (sparse_type in ["radial"])
    dist = abs(i - j)
    group = dist.bit_length()
    threshold = 128
    decay_length = 2 ** token_per_frame.bit_length() / 2 ** group
    if decay_length >= threshold:
        return torch.ones((token_per_frame, token_per_frame), device=query.device, dtype=torch.bool)

    split_factor = int(threshold / decay_length)
    modular = dist % split_factor
    if modular == 0:
        return torch.ones((token_per_frame, token_per_frame), device=query.device, dtype=torch.bool)
    else:
        return torch.zeros((token_per_frame, token_per_frame), device=query.device, dtype=torch.bool)


def get_window_width(i, j, token_per_frame, sparse_type, num_frame, decay_factor=1, block_size=128, model_type=None):

    assert (sparse_type in ["radial"])
    dist = abs(i - j)
    if model_type == "wan":
        if dist < 1:
            return token_per_frame
        if dist == 1:
            return token_per_frame
    elif model_type == "hunyuan":
        if dist <= 1:
            return token_per_frame
    else:
        raise ValueError(f"Unknown model type: {model_type}")
    group = dist.bit_length()
    decay_length = 2 ** token_per_frame.bit_length() / 2 ** group * decay_factor
    threshold = block_size
    if decay_length >= threshold:
        return decay_length
    else:
        return threshold


def gen_log_mask_shrinked(query, s, video_token_num, num_frame, block_size=128, sparse_type="log", decay_factor=0.5,
                          model_type=None):

    final_log_mask = torch.zeros((s // block_size, s // block_size), device=query.device, dtype=torch.bool)
    token_per_frame = video_token_num // num_frame
    video_text_border = video_token_num // block_size

    col_indices = torch.arange(0, token_per_frame, device=query.device).view(1, -1)
    row_indices = torch.arange(0, token_per_frame, device=query.device).view(-1, 1)
    final_log_mask[video_text_border:] = True
    final_log_mask[:, video_text_border:] = True
    for i in range(num_frame):
        for j in range(num_frame):
            local_mask = torch.zeros((token_per_frame, token_per_frame), device=query.device, dtype=torch.bool)
            if j == 0 and model_type == "wan":
                local_mask = torch.ones((token_per_frame, token_per_frame), device=query.device, dtype=torch.bool)
            else:
                window_width = get_window_width(i, j, token_per_frame, sparse_type, num_frame, decay_factor=decay_factor,
                                                block_size=block_size, model_type=model_type)
                local_mask = torch.abs(col_indices - row_indices) <= window_width
                split_mask = get_diagonal_split_mask(i, j, token_per_frame, sparse_type, query)
                local_mask = torch.logical_and(local_mask, split_mask)

            remainder_row = (i * token_per_frame) % block_size
            remainder_col = (j * token_per_frame) % block_size

            all_length_row = remainder_row + ((token_per_frame - 1) // block_size + 1) * block_size
            all_length_col = remainder_col + ((token_per_frame - 1) // block_size + 1) * block_size
            padded_local_mask = torch.zeros((all_length_row, all_length_col), device=query.device, dtype=torch.bool)
            padded_local_mask[remainder_row:remainder_row + token_per_frame,
                              remainder_col:remainder_col + token_per_frame] = local_mask

            block_mask = shrinkMaskStrict(padded_local_mask, block_size=block_size)

            block_row_start = (i * token_per_frame) // block_size
            block_col_start = (j * token_per_frame) // block_size
            block_row_end = block_row_start + block_mask.shape[0]
            block_col_end = block_col_start + block_mask.shape[1]
            final_log_mask[block_row_start:block_row_end, block_col_start:block_col_end] = torch.logical_or(
                final_log_mask[block_row_start:block_row_end, block_col_start:block_col_end], block_mask)
    return final_log_mask



def _shrink_from_counts(cnt, block_size):

    col_densities = cnt / block_size
    non_zero_densities = col_densities > 0
    high_density_cols = col_densities > 1 / 3
    frac_high_density_cols = high_density_cols.sum(dim=-1) / (non_zero_densities.sum(dim=-1) + 1e-9)
    return frac_high_density_cols > 0.6


def _pair_block_mask(i, j, tpf, num_frame, block_size, decay_factor, model_type, sparse_type):

    nb = (tpf - 1) // block_size + 1
    rem_r = (i * tpf) % block_size
    rem_c = (j * tpf) % block_size
    span = nb * block_size
    if j == 0 and model_type == "wan":
        kind, w = "full", None
    else:
        w = get_window_width(i, j, tpf, sparse_type, num_frame, decay_factor=decay_factor, block_size=block_size,
                             model_type=model_type)
        dist = abs(i - j)
        group = dist.bit_length()
        decay_length = 2 ** tpf.bit_length() / 2 ** group
        split_on = decay_length >= 128 or dist % int(128 / decay_length) == 0
        kind = "band" if split_on else "zero"
    if kind == "zero":
        return torch.zeros((nb, nb), dtype=torch.bool)
    C = torch.arange(span, dtype=torch.int64)
    c_l = C - rem_c
    col_valid = (c_l >= 0) & (c_l < tpf)
    if kind == "full":
        lo = torch.zeros_like(c_l)
        hi = torch.full_like(c_l, tpf - 1)
    else:

        wi = int(torch.tensor(float(w), dtype=torch.float32).floor().item())
        lo = (c_l - wi).clamp(min=0)
        hi = (c_l + wi).clamp(max=tpf - 1)
    r_lo = lo + rem_r
    r_hi = hi + rem_r
    b0 = (torch.arange(nb, dtype=torch.int64) * block_size).view(-1, 1)
    cnt = (torch.minimum(b0 + block_size - 1, r_hi.view(1, -1)) - torch.maximum(b0, r_lo.view(1, -1)) + 1).clamp(min=0)
    cnt = cnt * col_valid.view(1, -1)
    cnt = cnt.view(nb, nb, block_size)
    return _shrink_from_counts(cnt, block_size)


def build_radial_block_mask(grid, block_size=BLOCK_SIZE, decay_factor=DECAY_FACTOR, model_type=MODEL_TYPE,
                            sparse_type=SPARSE_TYPE, verbatim=False):

    F, H, W = grid
    L = F * H * W
    s = ((L + block_size - 1) // block_size) * block_size
    dummy = torch.empty(0)
    if verbatim:
        return gen_log_mask_shrinked(dummy, s, L, F, block_size=block_size, sparse_type=sparse_type,
                                     decay_factor=decay_factor, model_type=model_type)
    tpf = L // F
    final = torch.zeros((s // block_size, s // block_size), dtype=torch.bool)
    border = L // block_size
    final[border:] = True
    final[:, border:] = True
    for i in range(F):
        for j in range(F):
            bm = _pair_block_mask(i, j, tpf, F, block_size, decay_factor, model_type, sparse_type)
            r0 = (i * tpf) // block_size
            c0 = (j * tpf) // block_size
            r1 = r0 + bm.shape[0]
            c1 = c0 + bm.shape[1]
            final[r0:r1, c0:c1] = torch.logical_or(final[r0:r1, c0:c1], bm)
    return final



_MASKS = {}
_INDEX = {}


def _get_mask(grid):
    key = (tuple(grid), BLOCK_SIZE, DECAY_FACTOR)
    if key not in _MASKS:
        _MASKS[key] = build_radial_block_mask(grid, verbatim=USE_VERBATIM_MASK_BUILDER)
    return _MASKS[key]


def bsr_inputs_from_mask(mask, L, block_size=BLOCK_SIZE):


    nbf = L // block_size
    if L % block_size:
        assert bool(mask[:, nbf:].all()), "tail column block must be dense in every row"
    m = mask[:, :nbf]
    indptr = torch.zeros(m.shape[0] + 1, dtype=torch.int32)
    indptr[1:] = torch.cumsum(m.sum(dim=1).flatten(), dim=0)
    indices = torch.nonzero(m)[:, 1].to(torch.int32)
    return indptr, indices


def _get_index(grid, dense, device):
    key = (tuple(grid), BLOCK_SIZE, DECAY_FACTOR, bool(dense), str(device))
    if key not in _INDEX:
        F, H, W = grid
        L = F * H * W
        mask = _get_mask(grid)
        if dense:
            mask = torch.ones_like(mask)
        indptr, indices = bsr_inputs_from_mask(mask, L)
        _INDEX[key] = (indptr.to(device), indices.to(device))
    return _INDEX[key]


def _flashinfer():
    import flashinfer
    return flashinfer


def radial_attention_flashinfer(q, k, v, indptr, indices, block_size=BLOCK_SIZE):

    fi = _flashinfer()
    L, Hn, D = q.shape
    nbf = L // block_size
    n_full = nbf * block_size
    workspace_buffer = torch.empty(WORKSPACE_BYTES, device=q.device, dtype=torch.uint8)
    bsr_wrapper = fi.BlockSparseAttentionWrapper(workspace_buffer, backend=FLASHINFER_BACKEND)
    bsr_wrapper.plan(
        indptr=indptr,
        indices=indices,
        M=L,
        N=n_full,
        R=block_size,
        C=block_size,
        num_qo_heads=Hn,
        num_kv_heads=Hn,
        head_dim=D,
        q_data_type=q.dtype,
        kv_data_type=k.dtype,
        o_data_type=q.dtype,
    )
    if n_full == L:
        return bsr_wrapper.run(q, k, v)
    o_a, lse_a = bsr_wrapper.run(q, k[:n_full], v[:n_full], return_lse=True)
    o_b, lse_b = fi.single_prefill_with_kv_cache(
        q=q, k=k[n_full:], v=v[n_full:], causal=False, return_lse=True, backend=FLASHINFER_BACKEND)
    o, _ = fi.merge_state(v_a=o_a, s_a=lse_a, v_b=o_b, s_b=lse_b)
    return o


class SparseSelfAttention:
    def __init__(self, layer_idx: int, num_heads: int, head_dim: int, grid: tuple, num_steps: int):
        self.layer_idx = int(layer_idx)
        self.num_heads = int(num_heads)
        self.head_dim = int(head_dim)
        self.grid = tuple(int(x) for x in grid)
        self.num_steps = int(num_steps)
        self.L = self.grid[0] * self.grid[1] * self.grid[2]
        self.dense_timesteps = dense_timesteps_for(self.num_steps)
        _get_mask(self.grid)

    def reset(self) -> None:
        pass

    def is_dense(self, step: int) -> bool:

        return step < self.dense_timesteps or self.layer_idx < DENSE_LAYERS

    def __call__(self, q, k, v, step: int, timestep: float, state: dict):
        B, L, Hn, D = q.shape
        assert B == 1 and L == self.L
        dense = self.is_dense(step)
        if dense and DENSE_KERNEL == "fa3":
            import flash_attn_interface
            out = flash_attn_interface.flash_attn_func(q, k, v, causal=False)
            return out[0] if isinstance(out, tuple) else out
        indptr, indices = _get_index(self.grid, dense, q.device)
        o = radial_attention_flashinfer(q[0].contiguous(), k[0].contiguous(), v[0].contiguous(), indptr, indices)
        return o.view(1, L, Hn, D)
