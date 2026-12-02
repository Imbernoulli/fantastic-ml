"""Reference baseline `random_block` (random block sparsity) for this task, as a SparseSelfAttention."""


























import math

import torch

KEEP_FRACTION = 0.15
BLOCK_Q, BLOCK_K = 64, 128
PVTHRESHD = 50
_SEED = 0x13528f3


def _kernel():
    from spas_sage_attn import block_sparse_sage2_attn_cuda
    return block_sparse_sage2_attn_cuda


class SparseSelfAttention:
    n_instances = 0

    def __init__(self, layer_idx, num_heads, head_dim, grid, num_steps):
        self.layer_idx = int(layer_idx)
        self.num_heads = int(num_heads)
        self.head_dim = int(head_dim)
        self.grid = tuple(int(x) for x in grid)
        self.L = self.grid[0] * self.grid[1] * self.grid[2]
        self.nq = math.ceil(self.L / BLOCK_Q)
        self.nk = math.ceil(self.L / BLOCK_K)
        self.gen = None
        self.calls = 0
        SparseSelfAttention.n_instances += 1
        self.instance_id = SparseSelfAttention.n_instances

    def reset(self):
        self.gen = None
        self.calls = 0

    def _mask(self, device):
        if self.gen is None:
            self.gen = torch.Generator(device=device)
            self.gen.manual_seed(_SEED + 7919 * self.layer_idx + 104729 * self.instance_id)
        m = torch.rand((1, self.num_heads, self.nq, self.nk), device=device, generator=self.gen) < KEEP_FRACTION
        own = (torch.arange(self.nq, device=device) * BLOCK_Q // BLOCK_K).clamp_(max=self.nk - 1)
        m[:, :, torch.arange(self.nq, device=device), own] = True
        return m.to(torch.int8)

    def __call__(self, q, k, v, step, timestep, state):
        self.calls += 1
        q_hnd = q.permute(0, 2, 1, 3).contiguous()
        k_hnd = k.permute(0, 2, 1, 3).contiguous()
        v_hnd = v.permute(0, 2, 1, 3).contiguous()
        o = _kernel()(q_hnd, k_hnd, v_hnd, mask_id=self._mask(q.device), pvthreshd=PVTHRESHD, tensor_layout="HND")
        return o.permute(0, 2, 1, 3).contiguous()
