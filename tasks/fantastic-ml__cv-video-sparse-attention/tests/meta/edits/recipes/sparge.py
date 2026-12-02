"""Reference baseline `sparge` (SpargeAttention) for this task, as a SparseSelfAttention."""








































import torch

TOPK = 0.5
SIMTHRESHD1 = -0.1
PVTHRESHD = 50
SMOOTH_K = True

_LAST_SPARSITY = {}
_RECORD_SPARSITY = False


def _api():
    from spas_sage_attn import spas_sage2_attn_meansim_topk_cuda
    return spas_sage2_attn_meansim_topk_cuda


class SparseSelfAttention:
    def __init__(self, layer_idx: int, num_heads: int, head_dim: int, grid: tuple, num_steps: int):
        self.layer_idx = int(layer_idx)
        self.num_heads = int(num_heads)
        self.head_dim = int(head_dim)
        self.grid = tuple(int(x) for x in grid)
        self.num_steps = int(num_steps)

    def reset(self) -> None:
        pass

    def __call__(self, q, k, v, step: int, timestep: float, state: dict):
        fn = _api()

        q_hnd = q.permute(0, 2, 1, 3).contiguous()
        k_hnd = k.permute(0, 2, 1, 3).contiguous()
        v_hnd = v.permute(0, 2, 1, 3).contiguous()
        if _RECORD_SPARSITY:
            o_hnd, sp = fn(q_hnd, k_hnd, v_hnd, topk=TOPK, simthreshd1=SIMTHRESHD1, pvthreshd=PVTHRESHD,
                           smooth_k=SMOOTH_K, is_causal=False, return_sparsity=True)
            _LAST_SPARSITY[self.layer_idx] = float(sp)
        else:
            o_hnd = fn(q_hnd, k_hnd, v_hnd, topk=TOPK, simthreshd1=SIMTHRESHD1, pvthreshd=PVTHRESHD,
                       smooth_k=SMOOTH_K, is_causal=False)
        return o_hnd.permute(0, 2, 1, 3).contiguous()
