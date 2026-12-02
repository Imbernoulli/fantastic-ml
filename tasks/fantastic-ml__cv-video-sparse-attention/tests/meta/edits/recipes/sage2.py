"""Reference baseline `sage2` (SageAttention2) for this task, as a SparseSelfAttention."""


































TENSOR_LAYOUT = "NHD"
IS_CAUSAL = False


def _api():
    from sageattention import sageattn
    return sageattn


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
        sageattn = _api()
        return sageattn(q, k, v, tensor_layout=TENSOR_LAYOUT, is_causal=IS_CAUSAL)
