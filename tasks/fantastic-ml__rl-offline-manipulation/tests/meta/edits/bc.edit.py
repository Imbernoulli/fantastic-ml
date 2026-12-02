"""BC baseline (reference row) -- rigorous codebase edit ops.

Reference: CORL@eeeeef26 algorithms/offline/any_percent_bc.py (BC.train l.283-298,
Actor l.242-263) with configs/offline/bc/pen/*_v1.yaml: frac 1.0 (no trajectory
filtering), normalize True, Adam lr 3e-4, MSE to the dataset action, deterministic
2x256 tanh actor with PyTorch default init (= the template's DeterministicActor).
"""

_FILE = "CORL/algorithms/offline/custom_offline.py"

_BC_CONFIG = """\
CONFIG_OVERRIDES: Dict[str, Any] = {"normalize": True}
"""

_BC_ALGORITHM = """\
class OfflineAlgorithm:
    \"\"\"Behaviour cloning on the whole dataset (CORL any_percent_bc, frac=1.0).\"\"\"

    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        max_action: float,
        replay_buffer=None,
        discount: float = 0.99,
        tau: float = 5e-3,
        actor_lr: float = 3e-4,
        critic_lr: float = 3e-4,
        alpha_lr: float = 3e-4,
        orthogonal_init: bool = True,
        device: str = "cuda",
    ):
        self.device = device
        self.max_action = max_action
        self.total_it = 0
        self.actor = DeterministicActor(state_dim, action_dim, max_action).to(device)
        self.actor_optimizer = torch.optim.Adam(self.actor.parameters(), lr=3e-4)

    def train(self, batch: TensorBatch) -> Dict[str, float]:
        self.total_it += 1
        states, actions, *_ = batch
        pi = self.actor(states)
        actor_loss = F.mse_loss(pi, actions)
        self.actor_optimizer.zero_grad()
        actor_loss.backward()
        self.actor_optimizer.step()
        return {"actor_loss": actor_loss.item()}
"""

OPS = [
    {"op": "replace", "file": _FILE, "start_line": 319, "end_line": 416, "content": _BC_ALGORITHM},
    {"op": "replace", "file": _FILE, "start_line": 214, "end_line": 214, "content": _BC_CONFIG},
]
