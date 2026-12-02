"""Reference baseline `svg1` (Sparse VideoGen) for this task, as a SparseSelfAttention."""


















































































































import math
from math import ceil

import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from torch.nn.attention.flex_attention import create_block_mask, flex_attention




SPARSITY = 0.3
NUM_SAMPLED_ROWS = 64
SAMPLE_MSE_MAX_ROW = 10000
FIRST_TIMES_FP = 0.2
FIRST_LAYERS_FP = 0.03
CONTEXT_LENGTH = 0
PROFILE_BLOCK_SIZE = 128
PROFILE_BAND_FRAMES = 2
MASK_NAMES = ("spatial", "temporal")



NUM_LAYERS_BY_HEADS = {12: 30, 40: 40}


def num_layers_for(num_heads):

    return NUM_LAYERS_BY_HEADS.get(int(num_heads), NUM_LAYERS_BY_HEADS[12])


def dense_layers_for(num_heads):



    return max(1, round(FIRST_LAYERS_FP * num_layers_for(num_heads)))


DENSE_BACKEND = "fa3"


flex_attention = torch.compile(flex_attention, dynamic=False, mode="max-autotune-no-cudagraphs")
torch._dynamo.config.cache_size_limit = 192 * 3
torch._dynamo.config.accumulated_cache_size_limit = 192 * 3


_BLOCK_MASKS = {}





def generate_temporal_head_mask_mod(
    context_length: int = 226, prompt_length: int = 226, num_frames: int = 13, token_per_frame: int = 1350, mul: int = 2
):

    def round_to_multiple(idx):
        return ceil(idx / 128) * 128

    def temporal_mask_mod(b, h, q_idx, kv_idx):
        two_frame = round_to_multiple(mul * token_per_frame)
        temporal_head_mask = torch.abs(q_idx - kv_idx) <= two_frame

        first_frame_mask = kv_idx < token_per_frame
        video_mask = first_frame_mask | temporal_head_mask
        return video_mask

    return temporal_mask_mod


def sparsity_to_width(sparsity, context_length, num_frame, frame_size):
    seq_len = context_length + num_frame * frame_size
    total_elements = seq_len**2

    sparsity = (sparsity * total_elements - 2 * seq_len * context_length) / total_elements

    width = seq_len * (1 - math.sqrt(1 - sparsity))
    width_frame = width / frame_size

    return width_frame









def emulated_mask_rows(mask_name, rows, context_length, num_frame, frame_size, device):
    assert context_length == 0, "the emulated masks of utils.py:63-110 assume context_length == 0"
    seq_len = num_frame * frame_size
    rows = rows.to(device=device, dtype=torch.int64)
    cols = torch.arange(seq_len, device=device, dtype=torch.int64)
    if mask_name != "spatial":
        rows = (rows % frame_size) * num_frame + rows // frame_size
        cols = (cols % frame_size) * num_frame + cols // frame_size
    block_size, block_thres = PROFILE_BLOCK_SIZE, frame_size * PROFILE_BAND_FRAMES
    band = (rows[:, None] // block_size - cols[None, :] // block_size).abs() < block_thres // block_size
    return band | (cols[None, :] < frame_size)





@triton.jit
def wan_sparse_head_placement_kernel(
    query_ptr,
    key_ptr,
    value_ptr,
    query_out_ptr,
    key_out_ptr,
    value_out_ptr,
    best_mask_idx_ptr,
    query_stride_b,
    query_stride_h,
    query_stride_s,
    query_stride_d,
    mask_idx_stride_b,
    mask_idx_stride_h,
    seq_len: tl.constexpr,
    head_dim: tl.constexpr,
    context_length: tl.constexpr,
    num_frame: tl.constexpr,
    frame_size: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    cfg = tl.program_id(0)
    head = tl.program_id(1)
    block_id = tl.program_id(2)

    start_id = block_id * BLOCK_SIZE
    end_id = start_id + BLOCK_SIZE
    end_id = tl.where(end_id > seq_len, seq_len, end_id)


    is_temporal = tl.load(best_mask_idx_ptr + cfg * mask_idx_stride_b + head * mask_idx_stride_h)

    offset_token = tl.arange(0, BLOCK_SIZE) + start_id
    offset_mask = offset_token < seq_len
    offset_d = tl.arange(0, head_dim)

    if is_temporal:
        frame_id = offset_token // frame_size
        patch_id = offset_token - frame_id * frame_size
        offset_store_token = tl.where(
            offset_token >= seq_len - context_length, offset_token, patch_id * num_frame + frame_id
        )

        offset_load = (
            cfg * query_stride_b + head * query_stride_h + offset_token[:, None] * query_stride_s
        ) + offset_d[None, :] * query_stride_d
        offset_query = query_ptr + offset_load
        offset_key = key_ptr + offset_load
        offset_value = value_ptr + offset_load

        offset_store = (
            cfg * query_stride_b + head * query_stride_h + offset_store_token[:, None] * query_stride_s
        ) + offset_d[None, :] * query_stride_d
        offset_query_out = query_out_ptr + offset_store
        offset_key_out = key_out_ptr + offset_store
        offset_value_out = value_out_ptr + offset_store

        query = tl.load(offset_query, mask=offset_mask[:, None])
        tl.store(offset_query_out, query, mask=offset_mask[:, None])
        key = tl.load(offset_key, mask=offset_mask[:, None])
        tl.store(offset_key_out, key, mask=offset_mask[:, None])
        value = tl.load(offset_value, mask=offset_mask[:, None])
        tl.store(offset_value_out, value, mask=offset_mask[:, None])

    else:
        offset_load = (
            cfg * query_stride_b + head * query_stride_h + offset_token[:, None] * query_stride_s
        ) + offset_d[None, :] * query_stride_d
        offset_query = query_ptr + offset_load
        offset_key = key_ptr + offset_load
        offset_value = value_ptr + offset_load

        offset_store = offset_load
        offset_query_out = query_out_ptr + offset_store
        offset_key_out = key_out_ptr + offset_store
        offset_value_out = value_out_ptr + offset_store

        query = tl.load(offset_query, mask=offset_mask[:, None])
        tl.store(offset_query_out, query, mask=offset_mask[:, None])
        key = tl.load(offset_key, mask=offset_mask[:, None])
        tl.store(offset_key_out, key, mask=offset_mask[:, None])
        value = tl.load(offset_value, mask=offset_mask[:, None])
        tl.store(offset_value_out, value, mask=offset_mask[:, None])


def wan_sparse_head_placement(
    query, key, value, query_out, key_out, value_out, best_mask_idx, context_length, num_frame, frame_size
):
    cfg, num_heads, seq_len, head_dim = query.shape
    BLOCK_SIZE = 128
    assert seq_len == context_length + num_frame * frame_size

    grid = (cfg, num_heads, (seq_len + BLOCK_SIZE - 1) // BLOCK_SIZE)

    wan_sparse_head_placement_kernel[grid](
        query,
        key,
        value,
        query_out,
        key_out,
        value_out,
        best_mask_idx,
        query.stride(0),
        query.stride(1),
        query.stride(2),
        query.stride(3),
        best_mask_idx.stride(0),
        best_mask_idx.stride(1),
        seq_len,
        head_dim,
        context_length,
        num_frame,
        frame_size,
        BLOCK_SIZE,
    )





@triton.jit
def wan_hidden_states_placement_kernel(
    hidden_states_ptr,
    hidden_states_out_ptr,
    best_mask_idx_ptr,
    hidden_states_stride_b,
    hidden_states_stride_h,
    hidden_states_stride_s,
    hidden_states_stride_d,
    mask_idx_stride_b,
    mask_idx_stride_h,
    seq_len: tl.constexpr,
    head_dim: tl.constexpr,
    context_length: tl.constexpr,
    num_frame: tl.constexpr,
    frame_size: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    cfg = tl.program_id(0)
    head = tl.program_id(1)
    block_id = tl.program_id(2)

    start_id = block_id * BLOCK_SIZE
    end_id = start_id + BLOCK_SIZE
    end_id = tl.where(end_id > seq_len, seq_len, end_id)


    is_temporal = tl.load(best_mask_idx_ptr + cfg * mask_idx_stride_b + head * mask_idx_stride_h)

    offset_token = tl.arange(0, BLOCK_SIZE) + start_id
    offset_mask = offset_token < seq_len
    offset_d = tl.arange(0, head_dim)

    if is_temporal:
        patch_id = offset_token // num_frame
        frame_id = offset_token - patch_id * num_frame
        offset_store_token = tl.where(
            offset_token >= seq_len - context_length, offset_token, frame_id * frame_size + patch_id
        )

        offset_load = (
            cfg * hidden_states_stride_b
            + head * hidden_states_stride_h
            + offset_token[:, None] * hidden_states_stride_s
        ) + offset_d[None, :] * hidden_states_stride_d
        offset_hidden_states = hidden_states_ptr + offset_load

        offset_store = (
            cfg * hidden_states_stride_b
            + head * hidden_states_stride_h
            + offset_store_token[:, None] * hidden_states_stride_s
        ) + offset_d[None, :] * hidden_states_stride_d
        offset_hidden_states_out = hidden_states_out_ptr + offset_store

        hidden_states = tl.load(offset_hidden_states, mask=offset_mask[:, None])
        tl.store(offset_hidden_states_out, hidden_states, mask=offset_mask[:, None])
    else:
        offset_load = (
            cfg * hidden_states_stride_b
            + head * hidden_states_stride_h
            + offset_token[:, None] * hidden_states_stride_s
        ) + offset_d[None, :] * hidden_states_stride_d
        offset_hidden_states = hidden_states_ptr + offset_load

        offset_store = offset_load
        offset_hidden_states_out = hidden_states_out_ptr + offset_store

        hidden_states = tl.load(offset_hidden_states, mask=offset_mask[:, None])
        tl.store(offset_hidden_states_out, hidden_states, mask=offset_mask[:, None])


def wan_hidden_states_placement(hidden_states, hidden_states_out, best_mask_idx, context_length, num_frame, frame_size):
    cfg, num_heads, seq_len, head_dim = hidden_states.shape
    BLOCK_SIZE = 128
    assert seq_len == context_length + num_frame * frame_size

    grid = (cfg, num_heads, (seq_len + BLOCK_SIZE - 1) // BLOCK_SIZE)

    wan_hidden_states_placement_kernel[grid](
        hidden_states,
        hidden_states_out,
        best_mask_idx,
        hidden_states.stride(0),
        hidden_states.stride(1),
        hidden_states.stride(2),
        hidden_states.stride(3),
        best_mask_idx.stride(0),
        best_mask_idx.stride(1),
        seq_len,
        head_dim,
        context_length,
        num_frame,
        frame_size,
        BLOCK_SIZE,
    )

    return hidden_states_out





def prepare_flexattention(
    cfg_size,
    num_head,
    head_dim,
    dtype,
    device,
    context_length,
    prompt_length,
    num_frame,
    frame_size,
    diag_width=1,
    multiplier=2,
):
    assert diag_width == multiplier, f"{diag_width} is not equivalent to {multiplier}"

    seq_len = context_length + num_frame * frame_size
    query, key, value = [
        torch.zeros((cfg_size, num_head, seq_len, head_dim), dtype=dtype, device=device) for _ in range(3)
    ]

    mask_mod = generate_temporal_head_mask_mod(context_length, prompt_length, num_frame, frame_size, mul=multiplier)
    block_mask = create_block_mask(mask_mod, None, None, seq_len, seq_len, device=device, _compile=True)
    _ = flex_attention(query, key, value, block_mask=block_mask)

    return block_mask





def _dense_attention(query, key, value):

    if DENSE_BACKEND == "fa3":
        from flash_attn_interface import flash_attn_func

        o = flash_attn_func(query.transpose(1, 2), key.transpose(1, 2), value.transpose(1, 2))
        if isinstance(o, tuple):
            o = o[0]
        return o.transpose(1, 2)
    return F.scaled_dot_product_attention(query, key, value, dropout_p=0.0, is_causal=False)


def _block_density(block_mask):
    n = block_mask.kv_num_blocks.sum()
    if block_mask.full_kv_num_blocks is not None:
        n = n + block_mask.full_kv_num_blocks.sum()
    return float(n.item()) / float(block_mask.kv_indices.shape[-2] * block_mask.kv_indices.shape[-1])





class SparseSelfAttention:


    def __init__(self, layer_idx: int, num_heads: int, head_dim: int, grid: tuple, num_steps: int):
        self.layer_idx = int(layer_idx)
        self.num_heads = int(num_heads)
        self.head_dim = int(head_dim)
        self.grid = tuple(int(g) for g in grid)
        self.num_steps = int(num_steps)

        self.context_length = CONTEXT_LENGTH
        self.num_frame = self.grid[0]
        self.frame_size = self.grid[1] * self.grid[2]
        self.num_sampled_rows = NUM_SAMPLED_ROWS
        self.sample_mse_max_row = SAMPLE_MSE_MAX_ROW
        self.sparsity = SPARSITY
        self.attention_masks = MASK_NAMES
        self.multiplier = sparsity_to_width(SPARSITY, self.context_length, self.num_frame, self.frame_size)

        self.num_fp_timesteps = math.floor(FIRST_TIMES_FP * self.num_steps)
        self.first_layers_fp = dense_layers_for(self.num_heads)

        self.record_density = False
        self.last_density = None
        self.last_best_mask_idx = None

    def reset(self) -> None:
        self.last_density = None
        self.last_best_mask_idx = None

    def is_dense(self, step: int) -> bool:

        return self.layer_idx < self.first_layers_fp or int(step) < self.num_fp_timesteps

    def get_block_mask(self, dtype, device):
        key = (self.context_length, self.num_frame, self.frame_size, self.num_heads, self.head_dim, str(device))
        if key not in _BLOCK_MASKS:

            _BLOCK_MASKS[key] = prepare_flexattention(
                1,
                self.num_heads,
                self.head_dim,
                dtype,
                device,
                self.context_length,
                self.context_length,
                self.num_frame,
                self.frame_size,
                self.multiplier,
                self.multiplier,
            )
        return _BLOCK_MASKS[key]

    def emulated_mask_rows(self, mask_name, sampled_rows, device):
        return emulated_mask_rows(mask_name, sampled_rows, self.context_length, self.num_frame, self.frame_size, device)


    def sample_mse(self, query, key, value):
        assert len(self.attention_masks) == 2

        cfg, num_heads, seq_len, dim = query.size()
        num_sampled_rows = min(self.num_sampled_rows, seq_len)
        sampled_rows = torch.randint(low=0, high=self.sample_mse_max_row, size=(num_sampled_rows,))
        sampled_q = query[:, :, sampled_rows, :]
        sampled_qk_scores = torch.matmul(sampled_q, key.transpose(-2, -1)) / (dim**0.5)

        sampled_attn_weights = F.softmax(sampled_qk_scores, dim=-1)
        sampled_golden_hidden_states = torch.matmul(sampled_attn_weights, value)

        sampled_mses = torch.zeros(len(self.attention_masks), cfg, num_heads, device=query.device, dtype=query.dtype)


        for mask_idx, attn_mask in enumerate(self.attention_masks):
            sampled_attention_mask = self.emulated_mask_rows(attn_mask, sampled_rows, query.device)
            sampled_attention_scores = sampled_qk_scores.masked_fill(sampled_attention_mask == 0, float("-inf"))
            sampled_attn_weights = F.softmax(sampled_attention_scores, dim=-1)
            sampled_hidden_states = torch.matmul(sampled_attn_weights, value)
            mse = torch.mean((sampled_hidden_states - sampled_golden_hidden_states) ** 2, dim=(2, 3))
            sampled_mses[mask_idx] = mse

        return sampled_mses


    def sparse_flex_attention(self, query, key, value, block_mask):
        return flex_attention(query, key, value, block_mask=block_mask)


    def fast_sparse_head_placement(
        self, query, key, value, query_out, key_out, value_out, best_mask_idx, context_length, num_frame, frame_size
    ):
        wan_sparse_head_placement(
            query, key, value, query_out, key_out, value_out, best_mask_idx, context_length, num_frame, frame_size
        )
        return query_out, key_out, value_out


    def fast_hidden_states_placement(
        self, hidden_states, output_hidden_states, best_mask_idx, context_length, num_frame, frame_size
    ):
        wan_hidden_states_placement(
            hidden_states, output_hidden_states, best_mask_idx, context_length, num_frame, frame_size
        )


    def flash_attention(self, query, key, value):
        output_hidden_states = _dense_attention(query, key, value)
        return output_hidden_states


    def attention_core_logic(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        step,
    ):
        cfg, num_heads, seq_len, dim = query.size()

        context_length, num_frame, frame_size = self.context_length, self.num_frame, self.frame_size

        assert (
            seq_len == context_length + num_frame * frame_size
        ), f"Query Shape: {seq_len} is not equivalent to {context_length} + {num_frame} * {frame_size}"


        full_attention_flag = self.is_dense(step)

        if full_attention_flag:
            output_hidden_states = self.flash_attention(query, key, value)
            return output_hidden_states.reshape(cfg, num_heads, seq_len, dim)
        else:
            block_mask = self.get_block_mask(query.dtype, query.device)

            sampled_mses = self.sample_mse(query, key, value)
            best_mask_idx = torch.argmin(sampled_mses, dim=0)

            query_out, key_out, value_out = torch.zeros_like(query), torch.zeros_like(key), torch.zeros_like(value)

            query_out, key_out, value_out = self.fast_sparse_head_placement(
                query, key, value, query_out, key_out, value_out, best_mask_idx, context_length, num_frame, frame_size
            )

            hidden_states = self.sparse_flex_attention(query_out, key_out, value_out, block_mask=block_mask)
            del query_out, key_out, value_out
            output_hidden_states = torch.zeros_like(query)
            self.fast_hidden_states_placement(
                hidden_states, output_hidden_states, best_mask_idx, context_length, num_frame, frame_size
            )

            if self.record_density:
                self.last_density = _block_density(block_mask)
                self.last_best_mask_idx = best_mask_idx.flatten().tolist()

            return output_hidden_states.reshape(cfg, num_heads, seq_len, dim)

    def __call__(self, q, k, v, step: int, timestep: float, state: dict):
        B, L, H, D = q.shape
        assert B == 1, "the port runs one CFG branch per call (cfg = 1)"
        if self.is_dense(step):
            out = self.attention_core_logic(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), step)
            if self.record_density:
                self.last_density = 1.0
            return out.transpose(1, 2).contiguous()

        query = q.transpose(1, 2).contiguous()
        key = k.transpose(1, 2).contiguous()
        value = v.transpose(1, 2).contiguous()
        out = self.attention_core_logic(query, key, value, step)
        return out.transpose(1, 2).contiguous()
