"""Reference baseline `spade` (SPADE) for this task, as a SparseSelfAttention."""












































































































































import functools
import math

import torch

try:
    from spade.core.lower.config import SparseHeadConfig
    from spade.core.transform.compile import compile as spade_compile
    from spade_utils import cossim as spade_cossim
    _SPADE_IMPORT_ERROR = None
except (ImportError, OSError) as _exc:
    SparseHeadConfig = None
    spade_compile = None
    spade_cossim = None
    _SPADE_IMPORT_ERROR = repr(_exc)

try:
    import flash_attn_interface as _fa3
except ImportError:
    _fa3 = None
try:
    import flash_attn as _fa2
except ImportError:
    _fa2 = None



PRESET = "spade_patch_t2v"

UPSTREAM_TIMESTEPS = 50
NUM_PIPELINES = 2
BUDGET_BLOCK_TOKENS = 64
LAYOUT = "bnsh"
BACKEND = "cuda"
ATTN_DTYPE = torch.bfloat16
MAX_HEADS_PER_EXEC = 20




MODEL_CONSTANTS = {
    40: dict(num_layers=40, released_config=True),
    12: dict(num_layers=30, released_config=False),
}


def model_constants(num_heads: int) -> dict:

    if int(num_heads) not in MODEL_CONSTANTS:
        raise ValueError(f"no SPADE model constants for num_heads={num_heads} (expected 40 or 12)")
    return MODEL_CONSTANTS[int(num_heads)]




BLOCK_CANDIDATES = (
    (1, 4, 16),
    (1, 8, 8),
    (16, 1, 4),
    (8, 1, 8),
    (4, 2, 8),
    (2, 4, 8),
)

RECORD_DENSITY = False


def estimate_func_minmax(block_q, block_k):

    q_max_min = block_q['Max'] + block_q['Min']
    attn_weights_max = torch.matmul(q_max_min,
                                    block_k['Max'].transpose(-1, -2))
    attn_weights_min = torch.matmul(q_max_min,
                                    block_k['Min'].transpose(-1, -2))
    return torch.max(attn_weights_max, attn_weights_min)



estimate_func_minmax_compiled = torch.compile(estimate_func_minmax)


def dync_policy_func_spade_patch(start_timestep: int, total_timestep: int,
                                 total_block: int, sim_val: torch.Tensor,
                                 timestep: int, pipeline: int, layer: int):

    factor = 0.5 if pipeline == 0 else 0.4
    base_block = (1 - (timestep - start_timestep) /
                  (total_timestep - start_timestep)) * factor * total_block
    inter_top_val = (1 - sim_val) * base_block
    diag_width = total_block * 0.05
    intra_top_val = 0.9
    return inter_top_val.to(torch.int32), intra_top_val, int(diag_width)


def dync_policy_func_spade_patch_t2v(start_timestep: int, total_timestep: int,
                                     total_block: int, sim_val: torch.Tensor,
                                     timestep: int, pipeline: int, layer: int):

    inter_top_val = total_block * 0.17
    diag_width = 2
    intra_top_val = 0.99
    return int(inter_top_val), intra_top_val, int(diag_width)


PRESETS = {

    "spade_patch": dict(
        policy=dync_policy_func_spade_patch,
        estimator=estimate_func_minmax,
        fixed_diag_width=40,
        fixed_sink_width=5,
        sparse_start_timestep=1,
        sparse_start_layer=1,
    ),

    "spade_patch_t2v": dict(
        policy=dync_policy_func_spade_patch_t2v,
        estimator=estimate_func_minmax_compiled,
        fixed_diag_width=40,
        fixed_sink_width=10,
        sparse_start_timestep=15,
        sparse_start_layer=1,
    ),
}


def first_sparse_step(upstream_start: int, num_steps: int,
                      upstream_steps: int = UPSTREAM_TIMESTEPS) -> int:

    return -(-upstream_start * num_steps // upstream_steps)


def total_budget_blocks(grid) -> int:

    return math.prod(grid) // BUDGET_BLOCK_TOKENS



_PASS_ORDER = {}


def _pipeline_index(layer_idx: int, step: int) -> int:

    rec = _PASS_ORDER.get(layer_idx)
    if rec is None or rec[0] != step:
        rec = [step, 0]
        _PASS_ORDER[layer_idx] = rec
    pipeline = rec[1] % NUM_PIPELINES
    rec[1] += 1
    return pipeline


def group_heads(sim: torch.Tensor, num_heads: int, policy, timestep: int,
                pipeline: int, layer: int, device):





    attn_head_lists = {}
    sim_selection = sim.argmax(dim=0) + 1
    sim_max_val = sim.max(dim=0).values

    for head_id in range(num_heads):
        sparse_id = sim_selection[head_id].item()
        sim_val = sim_max_val[head_id].item()
        if sparse_id not in attn_head_lists:
            attn_head_lists[int(sparse_id)] = ([], [])
        attn_head_lists[sparse_id][0].append(head_id)
        attn_head_lists[sparse_id][1].append(sim_val)

    exec_parameters_calls = {}
    for sparse_id in attn_head_lists.keys():
        sim_val = torch.tensor(attn_head_lists[sparse_id][1],
                               dtype=torch.float32, device=device)
        head_ids = attn_head_lists[sparse_id][0]
        inter_top_val, intra_top_val, diag_width = policy(
            sim_val=sim_val, timestep=timestep, pipeline=pipeline, layer=layer)
        if isinstance(inter_top_val, torch.Tensor):
            inter_top_val = inter_top_val.unsqueeze(0).to(device)
        if isinstance(diag_width, torch.Tensor):
            diag_width = diag_width.unsqueeze(0).to(device)
        exec_parameters_calls[sparse_id] = {
            'head_ids': head_ids,
            'inter_top_val': inter_top_val,
            'intra_top_val': intra_top_val,
            'diag_width': diag_width,
        }
    return exec_parameters_calls, sim_selection, sim_max_val


def head_chunks(parameters: dict, max_heads: int = MAX_HEADS_PER_EXEC):





    head_ids = parameters['head_ids']
    if len(head_ids) <= max_heads:
        return [parameters]
    out = []
    for a in range(0, len(head_ids), max_heads):
        b = min(a + max_heads, len(head_ids))
        sub = dict(parameters)
        sub['head_ids'] = head_ids[a:b]
        for name in ('inter_top_val', 'diag_width'):
            val = parameters[name]
            if isinstance(val, torch.Tensor):
                sub[name] = val[:, a:b]
        out.append(sub)
    return out


def _run_group(executor, q, k, v, res_o, parameters):


    rates = []
    for sub in head_chunks(parameters):
        sparse_rate = executor(q=q, k=k, v=v, res_o=res_o, realSeqlen=None, **sub)
        rates.append((sub['head_ids'], sparse_rate))
    return rates



_EXECUTOR_TABLES = {}
_WARMED = set()


def _executor_table(preset_name: str, grid, head_dim: int):

    key = (preset_name, tuple(grid), int(head_dim))
    table = _EXECUTOR_TABLES.get(key)
    if table is not None:
        return table
    if _SPADE_IMPORT_ERROR is not None:
        raise RuntimeError("SPADE packages are not importable: " + _SPADE_IMPORT_ERROR)
    p = PRESETS[preset_name]
    softmax_scale = 1.0 / (head_dim**0.5)
    configs = [None]
    executors = [None]
    for block_size in BLOCK_CANDIDATES:
        config = SparseHeadConfig(
            hidden_dim=head_dim,
            seqlen3d=tuple(grid),
            block_size_q=block_size,
            block_size_kv=block_size,
            fixed_diag_width=p["fixed_diag_width"],
            fixed_sink_width=p["fixed_sink_width"],
            context_length=None,
            inter_select_mode='topk',
            intra_select_mode='topp',
            q_inter_summarizer_mode={"Max": 'max', "Min": 'min'},
            k_inter_summarizer_mode={"Max": 'max', "Min": 'min'},
            q_intra_summarizer_mode='MeanSim',
            k_intra_summarizer_mode=None,
            symbol_inter_estimator=p["estimator"],
            softmax_scale=softmax_scale,
            quant_dtype=None,
            attn_dtype=ATTN_DTYPE,
        )
        configs.append(config)
        executors.append(spade_compile(config, BACKEND, LAYOUT))
    table = (configs, executors)
    _EXECUTOR_TABLES[key] = table
    return table




WARM_ESTIMATOR_SHAPES = ((2, 0), (3, 1), (1, 0))


def _warm_up(key, table, q, k, v, policy, step, pipeline, layer):

    if key in _WARMED:
        return
    configs, executors = table
    head_dim = q.shape[-1]
    nb = configs[1].num_blocks_q_int
    estimator = configs[1].symbol_inter_estimator
    for g, extra in WARM_ESTIMATOR_SHAPES:
        def zeros():
            return torch.zeros(q.shape[0], g, nb + extra, head_dim, dtype=ATTN_DTYPE, device=q.device)
        estimator({'Max': zeros(), 'Min': zeros()}, {'Max': zeros(), 'Min': zeros()})
    scratch = torch.empty_like(q)
    for sparse_id in range(1, len(executors)):
        for n in (1, 2):
            head_ids = list(range(min(n, q.shape[2])))
            sim_val = torch.zeros(len(head_ids), dtype=torch.float32, device=q.device)
            inter_top_val, intra_top_val, diag_width = policy(
                sim_val=sim_val, timestep=step, pipeline=pipeline, layer=layer)
            if isinstance(inter_top_val, torch.Tensor):
                inter_top_val = inter_top_val.unsqueeze(0).to(q.device)
            if isinstance(diag_width, torch.Tensor):
                diag_width = diag_width.unsqueeze(0).to(q.device)
            executors[sparse_id](q=q, k=k, v=v, res_o=scratch, realSeqlen=None, head_ids=head_ids,
                                 inter_top_val=inter_top_val, intra_top_val=intra_top_val,
                                 diag_width=diag_width)
    del scratch
    _WARMED.add(key)


def _dense_attention(q, k, v):

    if _fa3 is not None:
        out = _fa3.flash_attn_func(q, k, v)
        if isinstance(out, (tuple, list)):
            out = out[0]
        return out
    if _fa2 is not None:
        return _fa2.flash_attn_func(q, k, v)
    out = torch.nn.functional.scaled_dot_product_attention(
        q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2))
    return out.transpose(1, 2).contiguous()


class SparseSelfAttention:

    def __init__(self, layer_idx: int, num_heads: int, head_dim: int, grid: tuple,
                 num_steps: int):
        self.preset_name = PRESET
        p = PRESETS[self.preset_name]
        self.layer_idx = int(layer_idx)
        self.num_heads = int(num_heads)
        self.head_dim = int(head_dim)
        self.grid = tuple(int(x) for x in grid)
        self.num_steps = int(num_steps)
        self.num_layers = model_constants(self.num_heads)["num_layers"]
        if not 0 <= self.layer_idx < self.num_layers:
            raise ValueError(f"layer_idx {layer_idx} outside 0..{self.num_layers - 1} for {num_heads} heads")
        self.sparse_start_layer = p["sparse_start_layer"]
        self.sparse_start_step = first_sparse_step(p["sparse_start_timestep"], self.num_steps)


        self._policy = functools.partial(
            p["policy"],
            start_timestep=self.sparse_start_step,
            total_timestep=self.num_steps,
            total_block=total_budget_blocks(self.grid))
        self.last_density = None
        self.last_selection = None

    def reset(self) -> None:

        self.last_density = None
        self.last_selection = None

    def is_sparse(self, step: int) -> bool:

        return (self.sparse_start_step <= step < self.num_steps
                and self.layer_idx >= self.sparse_start_layer)

    def _head_scheme_scores(self, q, configs):

        eval_block_cache = {}
        sims = []
        for sparse_id in range(1, len(configs)):
            config = configs[sparse_id]
            key = ('q', config.block_size_q)
            block_cossim_q = eval_block_cache.get(key)
            if block_cossim_q is None:
                block_cossim_q = spade_cossim(q, config.seqlen3d, config.block_size_q,
                                              config.num_blocks_q, 0)
                eval_block_cache[key] = block_cossim_q
            sims.append(block_cossim_q.squeeze(0))
        return torch.stack(sims, dim=0)

    def __call__(self, q, k, v, step: int, timestep: float, state: dict):
        pipeline = _pipeline_index(self.layer_idx, step)
        if not self.is_sparse(step):
            if RECORD_DENSITY:
                self.last_density = 1.0
                self.last_selection = [0] * q.shape[2]
            return _dense_attention(q, k, v)

        q_dtype = q.dtype
        if q_dtype != ATTN_DTYPE:
            q, k, v = q.to(ATTN_DTYPE), k.to(ATTN_DTYPE), v.to(ATTN_DTYPE)
        q, k, v = q.contiguous(), k.contiguous(), v.contiguous()
        table = _executor_table(self.preset_name, self.grid, self.head_dim)
        _warm_up((self.preset_name, self.grid, self.head_dim), table, q, k, v, self._policy,
                 step, pipeline, self.layer_idx)
        configs, executors = table

        res_o = torch.empty_like(q)
        sim = self._head_scheme_scores(q, configs)
        exec_parameters_calls, sim_selection, _ = group_heads(
            sim, q.shape[2], self._policy, step, pipeline, self.layer_idx, q.device)

        per_head_rate = [0.0] * q.shape[2] if RECORD_DENSITY else None
        for sparse_id, parameters in exec_parameters_calls.items():
            rates = _run_group(executors[sparse_id], q, k, v, res_o, parameters)
            if RECORD_DENSITY:
                for head_ids, sparse_rate in rates:
                    rate = float(sparse_rate)
                    for head_id in head_ids:
                        per_head_rate[head_id] = rate
        if RECORD_DENSITY:
            self.last_density = 1.0 - sum(per_head_rate) / len(per_head_rate)
            self.last_selection = [int(x) for x in sim_selection.tolist()]
        return res_o.to(q_dtype)
