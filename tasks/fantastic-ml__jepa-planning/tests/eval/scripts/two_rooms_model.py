"""FIXED: the EB-JEPA action-conditioned video-JEPA for Two Rooms, and episode reset.

Model = examples/ac_video_jepa/main.py (facebookresearch/eb_jepa @ 966e61e9) with
cfgs/train.yaml (dobs 2, henc 32, dstc 32, IMPALA encoder, RNN predictor, VC + IDM
regulariser, no projector); weights = the baked 12-epoch Two Rooms checkpoint
(sha256-pinned at build and again here).
"""
import hashlib
import os

import torch
import torch.nn as nn

CKPT_PATH = os.environ.get("JEPA_TWO_ROOMS_CKPT", "/opt/jepa_planning/two_rooms/ac_jepa_e11.pth.tar")
CKPT_SHA256 = "f5d015b66745d1de5352cf03dfe2fd537889d6f101e4e84bc50b9c17bca45abf"


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def data_config():
    from eb_jepa.datasets.two_rooms.wall_dataset import WallDatasetConfig
    from eb_jepa.datasets.utils import load_env_data_config, update_config_from_yaml
    merged = load_env_data_config("two_rooms", {"env_name": "two_rooms", "batch_size": 64, "num_workers": 0})
    return update_config_from_yaml(WallDatasetConfig, merged)


def load_two_rooms_model(device):
    from eb_jepa.architectures import ImpalaEncoder, InverseDynamicsModel, RNNPredictor
    from eb_jepa.jepa import JEPA
    from eb_jepa.losses import SquareLossSeq, VC_IDM_Sim_Regularizer

    if _sha256(CKPT_PATH) != CKPT_SHA256:
        raise SystemExit(f"HARNESS_ALERT: {CKPT_PATH}: pinned digest mismatch (stale pin? re-pin, then "
                         f"re-verify) [two-rooms checkpoint]")
    cfg = data_config()
    dobs, henc, dstc = 2, 32, 32
    img = cfg.img_size
    encoder = ImpalaEncoder(width=1, stack_sizes=(16, henc, dstc), num_blocks=2, dropout_rate=None,
                            layer_norm=False, input_channels=dobs, final_ln=True, mlp_output_dim=512,
                            input_shape=(dobs, img, img))
    out = encoder(torch.rand((1, dobs, 1, img, img)))
    _, f, _, h, w = out.shape
    predictor = RNNPredictor(hidden_size=encoder.mlp_output_dim, final_ln=encoder.final_ln)
    idm = InverseDynamicsModel(state_dim=h * w * f, hidden_dim=256, action_dim=2)
    reg = VC_IDM_Sim_Regularizer(cov_coeff=8, std_coeff=16, sim_coeff_t=12, idm_coeff=1, idm=idm,
                                 first_t_only=False, projector=None, spatial_as_samples=False,
                                 idm_after_proj=False, sim_t_after_proj=False)
    jepa = JEPA(encoder, nn.Identity(), predictor, reg, SquareLossSeq()).to(device)
    ck = torch.load(CKPT_PATH, map_location=device, weights_only=False)
    sd = {k.replace("_orig_mod.", ""): v for k, v in ck["model_state_dict"].items()}
    jepa.load_state_dict(sd)
    return jepa, cfg


def reset_to(env, ep):
    """Reset a DotWall to an explicit (layout, start, target) -- DotWall.reset() without
    its random draws. Returns (obs, info) exactly as reset() would."""
    dev = env.device
    env.wall_x = torch.tensor(float(ep["wall_x"]), device=dev, dtype=torch.float32)
    env.hole_y = torch.tensor(float(ep["hole_y"]), device=dev, dtype=torch.float32)
    env.left_wall_x = env.wall_x - env.wall_width // 2
    env.right_wall_x = env.wall_x + env.wall_width // 2
    env.wall_img = env._render_walls(env.wall_x, env.hole_y)
    env.dot_position = torch.tensor(ep["start"], device=dev, dtype=torch.float32)
    env.target_position = torch.tensor(ep["target"], device=dev, dtype=torch.float32)
    env.position_history = [env.dot_position]
    obs = env._render_dot_and_wall()
    return obs, env._build_info()


# ---------------------------------------------------------------------------
# CUDA-graph replay of the predictor rollout for DIFFERENTIABLE unroll calls
# ---------------------------------------------------------------------------

class GraphedGradRollout:
    """Speed only: replays the Two Rooms predictor rollout (the T-step GRU + LayerNorm loop of
    ``JEPA.unroll(..., unroll_mode="autoregressive")``) and its backward as captured CUDA graphs
    for differentiable ``unroll`` calls with a small batch (gradient-based planners call the
    90-step rollout with B = 1 hundreds of times per plan, where kernel-launch and Python
    overhead dominate). Same kernels on the same inputs: outputs and action-gradients are
    bit-identical to the eager path. Calls without gradients,
    with a larger batch, or with a differentiable observation take the eager path unchanged.

    Safety: every forward returns a copy of the graph's output buffer; a backward replays the
    captured backward only if no other forward of the same graph ran since its own forward and
    no higher-order gradient is requested -- otherwise it recomputes the rollout eagerly and
    differentiates that (the same values), so any call pattern gets correct gradients."""

    MAX_B = 32
    MAX_ENTRIES = 128

    def __init__(self, jepa, device):
        import collections
        self.jepa = jepa
        self.enabled = torch.device(device).type == "cuda"
        self.cache = collections.OrderedDict()
        self.failed = set()

    def train_mode(self):
        import contextlib

        @contextlib.contextmanager
        def ctx():
            was = self.jepa.predictor.training
            self.jepa.predictor.train()
            try:
                yield
            finally:
                self.jepa.predictor.train(was)
        return ctx()

    def roll(self, s0, ae):
        """JEPA.unroll's autoregressive loop for an RNN predictor (ctxt_window_time 1)."""
        s = s0
        outs = [s]
        for i in range(ae.shape[2]):
            s = self.jepa.predictor(s, ae[:, :, i:i + 1])[:, :, -1:]
            outs.append(s)
        return torch.cat(outs, dim=2)

    def eligible(self, obs_init, ae):
        key = (int(ae.shape[0]), int(ae.shape[2]))
        return (self.enabled and torch.is_grad_enabled() and ae.requires_grad and ae.is_cuda
                and not obs_init.requires_grad and ae.dtype == torch.float32
                and key[0] <= self.MAX_B and key not in self.failed)

    def _entry(self, s0, ae):
        key = (int(ae.shape[0]), int(ae.shape[2]))
        e = self.cache.get(key)
        if e is not None:
            self.cache.move_to_end(key)
            return e
        try:
            e = _RolloutGraph(self, s0, ae)
        except Exception:   # capture unsupported here: eager from now on for this shape
            self.failed.add(key)
            return None
        self.cache[key] = e
        while len(self.cache) > self.MAX_ENTRIES:
            self.cache.popitem(last=False)
        return e

    def __call__(self, s0, ae):
        e = self._entry(s0, ae)
        if e is None:
            with self.train_mode():
                return self.roll(s0, ae)
        return _GraphedRoll.apply(s0.detach(), ae, self, e)


class _RolloutGraph:
    def __init__(self, owner, s0, ae):
        self.gen = 0
        self.s_in = torch.zeros_like(s0, memory_format=torch.contiguous_format).detach()
        self.a_in = torch.zeros_like(ae, memory_format=torch.contiguous_format).detach().requires_grad_(True)
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side), owner.train_mode():
            for _ in range(3):   # warm-up on a side stream (cuDNN workspaces, allocator)
                o = owner.roll(self.s_in, self.a_in)
                torch.autograd.grad(o, self.a_in, torch.ones_like(o))
        torch.cuda.current_stream().wait_stream(side)
        self.fwd = torch.cuda.CUDAGraph()
        with owner.train_mode():
            with torch.cuda.graph(self.fwd):
                self.out = owner.roll(self.s_in, self.a_in)
            self.gout = torch.zeros_like(self.out)
            self.bwd = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.bwd, pool=self.fwd.pool()):
                (self.gin,) = torch.autograd.grad(self.out, self.a_in, self.gout, retain_graph=True)


class _GraphedRoll(torch.autograd.Function):
    @staticmethod
    def forward(ctx, s0, ae, owner, entry):
        entry.s_in.copy_(s0)
        with torch.no_grad():
            entry.a_in.copy_(ae)
        entry.fwd.replay()
        entry.gen += 1
        ctx.gen, ctx.entry, ctx.owner = entry.gen, entry, owner
        ctx.save_for_backward(s0, ae)
        return entry.out.detach().clone()

    @staticmethod
    def backward(ctx, gout):
        e = ctx.entry
        create = torch.is_grad_enabled()
        if e.gen == ctx.gen and not create:
            e.gout.copy_(gout)
            e.bwd.replay()
            return None, e.gin.clone(), None, None
        s0, ae = ctx.saved_tensors
        with torch.enable_grad(), ctx.owner.train_mode():
            a = ae if create else ae.detach().requires_grad_(True)
            out = ctx.owner.roll(s0.detach(), a)
            (g,) = torch.autograd.grad(out, a, gout, create_graph=create)
        return None, g, None, None
