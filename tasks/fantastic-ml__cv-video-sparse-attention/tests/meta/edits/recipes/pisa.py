"""Reference baseline `pisa` (PISA) for this task, as a SparseSelfAttention."""


















































































import torch

import flash_attn_interface
from piecewise_attn import piecewise_sparse_attention

DENSITY = 0.125
BLOCK_SIZE = 64
USE_BIAS = True
SINK_IDX = None
DENSE_LAYERS = (0,)
REFERENCE_NUM_STEPS = 50
PAPER_DENSE_STEPS = {"wan2.1-t2v-14b": 10, "wan2.1-t2v-1.3b": 15}
HEAD_DIM = 128


def _model_of(num_heads):
    if int(num_heads) == 40:
        return "wan2.1-t2v-14b"
    if int(num_heads) == 12:
        return "wan2.1-t2v-1.3b"
    raise ValueError(f"no PISA video configuration for a model with {num_heads} heads (expected 40 or 12)")


def dense_steps_for(num_heads, num_steps):
    return int(round(PAPER_DENSE_STEPS[_model_of(num_heads)] * int(num_steps) / REFERENCE_NUM_STEPS))


def _dense_attention(q, k, v):
    out = flash_attn_interface.flash_attn_func(q, k, v)
    return out[0] if isinstance(out, (tuple, list)) else out


def _to_kernel_layout(x):
    return x.transpose(1, 2).contiguous()


def _from_kernel_layout(o):
    return o.transpose(1, 2).contiguous()


def pisa_bthd(q, k, v, density=DENSITY):
    qh = _to_kernel_layout(q)
    kh = _to_kernel_layout(k)
    vh = _to_kernel_layout(v)
    o = piecewise_sparse_attention(qh, kh, vh, density, BLOCK_SIZE, use_bias=USE_BIAS, sink_idx=SINK_IDX)
    del qh, kh, vh
    return _from_kernel_layout(o)


class SparseSelfAttention:
    def __init__(self, layer_idx, num_heads, head_dim, grid, num_steps):
        if int(head_dim) != HEAD_DIM:
            raise ValueError(f"the PISA port is configured for head_dim {HEAD_DIM}, got {head_dim}")
        self.layer_idx = int(layer_idx)
        self.num_heads = int(num_heads)
        self.head_dim = int(head_dim)
        self.grid = tuple(int(g) for g in grid)
        self.seq_len = self.grid[0] * self.grid[1] * self.grid[2]
        self.num_steps = int(num_steps)
        self.dense_steps = dense_steps_for(self.num_heads, self.num_steps)

    def reset(self):
        pass

    def is_dense(self, step):
        return int(step) < self.dense_steps or self.layer_idx in DENSE_LAYERS

    def __call__(self, q, k, v, step, timestep, state):
        if self.is_dense(step):
            return _dense_attention(q, k, v)
        return pisa_bthd(q, k, v)
