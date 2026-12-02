"""Configuration of the fixed MoE decoder and its compute ladder: model shapes
and the default optimizer's hyperparameters at each ladder level, derived from
the hidden width by one scaling heuristic (MoeHeuristic)."""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace

SEQ_LEN = 8192
VOCAB_SIZE = 128_256                # Llama 3.1 tokenizer

# level -> (hidden_dim, batch_size in 8192-token sequences, optimizer steps)
# Model shapes follow MoeHeuristic except for the routed-expert width.
# EXPERT_WIDTH sets the routed-expert width of the levels it lists.
#
#
#
LADDER: dict[str, tuple[int, int, int]] = {
    "d128": (128, 16, 786),
    "d256": (256, 16, 2_228),
    "d384": (384, 16, 5_039),
    "d512": (512, 16, 10_980),
    "d640": (640, 32, 10_223),
    "d768": (768, 32, 16_875),
    "d896": (896, 64, 12_798),
    "d1024": (1024, 64, 16_080),
}

# level -> routed-expert width where it differs from MoeHeuristic's
EXPERT_WIDTH: dict[str, int] = {"d128": 64, "d256": 128, "d384": 192}

# QB statistics are computed over 4 equal shards of the global batch and
# averaged (see qb.py).
QB_SHARDS = 4


@dataclass(frozen=True)
class MoEConfig:
    """Shape and fixed-architecture constants of the MoE decoder."""

    vocab_size: int = VOCAB_SIZE
    hidden_dim: int = 512
    intermediate_dim: int = 256
    shared_expert_intermediate_dim: int = 512
    num_experts: int = 256
    num_experts_per_token: int = 4
    num_layers: int = 6
    num_heads: int = 4
    num_kv_heads: int = 1
    head_dim: int | None = None
    max_seq_len: int = SEQ_LEN
    sliding_window: int = 2048
    layer_norm_eps: float = 1e-5
    initializer_std: float = 0.02
    qk_mult: float = 1.3
    router_z_loss_coef: float = 0.0
    rope_theta: float = 10000.0
    gated_norm_rank: int = 128
    routing_renorm_sum: float = 2.5
    qb_shards: int = QB_SHARDS

    @property
    def inferred_head_dim(self) -> int:
        if self.head_dim is not None:
            return self.head_dim
        assert self.hidden_dim % self.num_heads == 0
        return self.hidden_dim // self.num_heads

    def is_long_layer(self, i: int) -> bool:
        """Every 4th layer and the last layer run full causal attention with
        NoPE; the others a sliding window with half-RoPE."""
        return i % 4 == 3 or i == self.num_layers - 1


@dataclass(frozen=True)
class OptimConfig:
    """Hyperparameters of the default optimizer recipe (optim.MuonHRecipe)."""

    learning_rate: float          # MuonH (matrices + GatedNorm) and AdamH (lm head)
    adam_lr: float                # Adam (embeddings, router, attn_gate, 1-D)
    beta1: float
    beta2: float
    epsilon: float
    min_lr_ratio: float = 0.05
    warmup: float = 0.01          # 1pct-noclip schedule
    lr_schedule: str = "linear"
    momentum: float = 0.95
    nesterov: bool = True
    backend_steps: int = 5
    muon_epsilon: float = 1e-8
    coefficient_type: str = "quintic"
    max_grad_norm: float | None = None
    ns_dtype: str = "bfloat16"    # Newton-Schulz precision ("float32" only for parity tests)


@dataclass(frozen=True)
class MoeHeuristic:
    """Scaling heuristic: model shapes and default hyperparameters from the width."""

    lr_coeff: float = 0.06602
    lr_tokens_exp: float = -0.395
    lr_dim_exp: float = -0.150
    muonh_ratio: float = 13 / 3
    epsilon_coeff: float = 9.676e-18
    beta1: float = 0.9062
    beta2_base: float = 0.999
    beta2_reference_tpb: int = 131_072
    min_lr_ratio: float = 0.05
    vocab_size: int = VOCAB_SIZE
    hidden_head_ratio: int = 128
    gqa_ratio: int | None = 4
    base_hidden_layer_ratio: int = 64
    layer_scaling_factor: float = 4.0
    layer_formula_offset: int = 9
    max_learning_rate: float = 0.05
    min_beta2: float = 0.95
    max_beta2: float = 0.9999

    def _adam_lr(self, tpb: int, tokens: float, d: int) -> float:
        lr = self.lr_coeff * (tokens ** self.lr_tokens_exp) * (d ** self.lr_dim_exp) * math.sqrt(tpb)
        return min(self.max_learning_rate, lr)

    def _lr(self, tpb: int, tokens: float, d: int) -> float:
        return min(self.max_learning_rate, self.muonh_ratio * self._adam_lr(tpb, tokens, d))

    def _epsilon(self, tpb: int, tokens: float) -> float:
        return self.epsilon_coeff * math.sqrt(tokens / tpb)

    def _beta2(self, tpb: int) -> float:
        return max(self.min_beta2, min(self.max_beta2, self.beta2_base ** (tpb / self.beta2_reference_tpb)))

    def build_optimizer_config(self, batch_size: int, tokens: float, d: int, seq_len: int = SEQ_LEN) -> OptimConfig:
        tpb = batch_size * seq_len
        return OptimConfig(
            learning_rate=self._lr(tpb, tokens, d),
            adam_lr=self._adam_lr(tpb, tokens, d),
            min_lr_ratio=self.min_lr_ratio,
            warmup=0.01,
            beta1=self.beta1,
            beta2=self._beta2(tpb),
            epsilon=self._epsilon(tpb, tokens),
            max_grad_norm=None,
        )

    def _num_layers(self, d: int) -> int:
        return round(d / (self.base_hidden_layer_ratio + math.log2(d) * self.layer_scaling_factor
                          - self.layer_formula_offset))

    @staticmethod
    def _kv_heads(n: int, gqa_ratio: int | None) -> int:
        if gqa_ratio is None:
            return n
        for k in range(n // gqa_ratio, 0, -1):
            if n % k == 0:
                return k
        return 1

    def build_model_config(self, d: int, seq_len: int = SEQ_LEN) -> MoEConfig:
        assert d % self.hidden_head_ratio == 0
        n = max(1, d // self.hidden_head_ratio)
        return MoEConfig(
            vocab_size=self.vocab_size,
            hidden_dim=d,
            intermediate_dim=math.ceil(d / 2 / 128) * 128,
            shared_expert_intermediate_dim=d,
            num_layers=self._num_layers(d),
            num_heads=n,
            num_kv_heads=self._kv_heads(n, self.gqa_ratio),
            max_seq_len=seq_len,
            sliding_window=2048,
            initializer_std=0.5 / math.sqrt(d),
            qk_mult=1.3,
        )


@dataclass(frozen=True)
class Level:
    name: str
    model: MoEConfig
    optim: OptimConfig
    batch_size: int
    num_steps: int

    @property
    def tokens(self) -> int:
        return self.batch_size * self.num_steps * self.model.max_seq_len


def level(name: str) -> Level:
    """The model, default optimizer hyperparameters, batch and step count of a ladder level."""
    d, bs, steps = LADDER[name]
    h = MoeHeuristic()
    model = h.build_model_config(d, seq_len=SEQ_LEN)
    model = replace(model, intermediate_dim=EXPERT_WIDTH.get(name, model.intermediate_dim))
    tokens = float(steps * bs * SEQ_LEN)
    optim = h.build_optimizer_config(bs, tokens, d, seq_len=SEQ_LEN)
    return Level(name=name, model=model, optim=optim, batch_size=bs, num_steps=steps)


__all__ = ["MoEConfig", "OptimConfig", "MoeHeuristic", "Level", "level", "LADDER", "SEQ_LEN",
           "VOCAB_SIZE", "QB_SHARDS", "replace", "field"]
