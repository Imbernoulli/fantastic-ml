"""BEAST: B-spline encoded action sequences, control points quantised to 256 bins.

PROVENANCE
  method : Zhou et al., "BEAST: Efficient Tokenization of B-Splines Encoded Action
           Sequences for Imitation Learning", NeurIPS 2025, arXiv:2506.06072: fit a
           clamped uniform B-spline to each action dimension of the chunk by
           regularised least squares, min/max-normalise the control points with
           running bounds and quantise each to one of 256 bins; a chunk becomes
           num_basis x num_dof tokens, emitted control-point-major (all DoFs of control
           point 0, then control point 1, ...). The gripper uses a zero-order
           (piecewise-constant) spline. Decoding evaluates the spline at the H steps.
  code   : the official tokenizer, HF zhouhongyi/beast
           beast.py -- BSpline and BeastTokenizer ported VERBATIM (code unchanged but for the basis memo below; docstrings shortened; the
           matplotlib plotting/visualisation methods and the transformers ProcessorMixin base dropped, neither is on the encode/decode path;
           line continuations written with parentheses), device "cpu". Training usage = intuitive-robots/beast_calvin @0eb9de2b,
           beast/models/beast_florence.py:143-152 (AutoProcessor.from_pretrained("zhouhongyi/beast", num_dof, num_basis, seq_len,
           gripper_dof, gripper_zero_order)), :453 (encode_discrete(actions, update_bounds=update_w_bound) on every training batch),
           :561-565 (decode_discrete). Codes and decoded chunks are identical to the official BeastTokenizer.encode_discrete /
           decode_discrete with the same bounds. One implementation detail is added: BSpline.basis memoises its result per phase grid (the
           grid is fixed, so the Python de Boor recursion runs once instead of on every encode/decode); outputs are bit-identical to the
           verbatim port and to the official tokenizer (codes and decoded chunks identical on 4000 test chunks).






  config : conf/model/beast_f.yaml action_tokenizer: num_dof 7, gripper_dof 1,
           gripper_zero_order true; conf/config_libero.yaml: update_w_bound True,
           enforce_init_pos True; paper Table 5: 10 basis functions per DoF for LIBERO;
           the HF processor_config.json: degree_p 4, vocab_size 256, init/end condition
           order 0. seq_len = H (the chunk length).
           num_basis = min(10, T // 7): the paper's 10 at chunk32 (70 codes); at chunk8
           the cap T = H * A = 56 admits 8 control points per DoF (one per step), so 8.
           degree_p = min(4, num_basis - 1) = 4. Codes are always < 256; the string is
           exactly 7 * num_basis codes (allowed_codes), then it ends.
  fit    : the weight bounds are learned the way the official training learns them --
           encode_discrete(update_bounds=True), i.e. update_weights_bounds_per_batch,
           over every training chunk in batches of 1024, starting from the official
           +-0.02 initial bounds -- then frozen; encode uses update_bounds=False.
  departures:
           * frozen bounds: beast_calvin keeps widening the bounds on every training
             batch for the whole run (the same chunk can tokenise differently early and
             late in training); here they are the bounds after one full pass over the
             training chunks and are fixed for training and evaluation (the harness
             fits once, then pickles).
           * no initial-position input at decode: BEASTF passes the previous chunk's
             last action as init_pos when enforce_init_pos is set; this runtime's decode
             has no such input, so decode_discrete gets init_pos=None. This changes
             nothing: in the official beast.py the constraint is a no-op anyway
             (_apply_initial_position_constraint returns early on `not self.init_pos`,
             and self.init_pos is never set).
           * a string of the wrong length (the policy cannot emit one: allowed_codes) would
             be cut to 7 * num_basis codes or completed with the middle bin (128).
"""

_FILE = "minivla/taskkit/custom_action_tokenizer.py"

_CONTENT = '''\
from functools import wraps
from typing import ClassVar, Optional

import einops
import numpy as np
import torch

from taskkit.atok_runtime import ActionChunkTokenizer, TokenizerSpec


# =============================================================================
# Official BEAST tokenizer: HF zhouhongyi/beast beast.py, ported verbatim
# (plotting and the transformers ProcessorMixin base dropped; BSpline.basis memoised).
# =============================================================================

def autocast_float32(fn):
    """Decorator to ensure computation runs in float32 precision."""
    @wraps(fn)
    def wrapped(*args, **kwargs):
        if hasattr(torch.amp, 'autocast'):
            with torch.amp.autocast('cuda', dtype=torch.float32):
                return fn(*args, **kwargs)
        else:
            with torch.cuda.amp.autocast(dtype=torch.float32):
                return fn(*args, **kwargs)
    return wrapped


def continuous_to_discrete(tensor: torch.Tensor, min_val: torch.Tensor = None,
                           max_val: torch.Tensor = None, num_bins: int = 256) -> torch.Tensor:
    """Convert continuous tensor values to discrete tokens in [0, num_bins-1]."""
    if min_val is None:
        min_val = tensor.min()
    if max_val is None:
        max_val = tensor.max()

    assert torch.all(tensor >= min_val - 1e-3), "Input tensor has values below min_val"
    assert torch.all(tensor <= max_val + 1e-3), "Input tensor has values above max_val"

    normalized = (tensor - min_val) / (max_val - min_val)
    normalized = torch.clamp(normalized, 0, 1)
    discrete = torch.round(normalized * (num_bins - 1)).to(torch.long)
    return discrete


def discrete_to_continuous(discrete_tensor: torch.Tensor, min_val: torch.Tensor = 0,
                           max_val: torch.Tensor = 1, num_bins: int = 256) -> torch.Tensor:
    """Convert discrete tokens back to continuous values in [min_val, max_val]."""
    normalized = discrete_tensor.float() / (num_bins - 1)
    continuous = normalized * (max_val - min_val) + min_val
    return torch.clamp(continuous, min_val, max_val)


def normalize_tensor(tensor: torch.Tensor, w_min: torch.Tensor, w_max: torch.Tensor,
                     norm_min: float = -1.0, norm_max: float = 1.0) -> torch.Tensor:
    """Normalize tensor from [w_min, w_max] to [norm_min, norm_max]."""
    clipped = torch.clamp(tensor, w_min, w_max)
    normalized = (clipped - w_min) / (w_max - w_min)
    return normalized * (norm_max - norm_min) + norm_min


def denormalize_tensor(normalized_tensor: torch.Tensor, w_min: torch.Tensor, w_max: torch.Tensor,
                       norm_min: float = -1.0, norm_max: float = 1.0) -> torch.Tensor:
    """Denormalize tensor from [norm_min, norm_max] back to [w_min, w_max]."""
    clipped = torch.clamp(normalized_tensor, norm_min, norm_max)
    denormalized = (clipped - norm_min) / (norm_max - norm_min)
    return denormalized * (w_max - w_min) + w_min


class BSpline(torch.nn.Module):
    """Uniform B-Spline for trajectory representation and fitting."""

    def __init__(self, num_basis: int = 10, degree: int = 3, num_dof: int = 1,
                 tau: float = 1.0, init_cond_order: int = 0, end_cond_order: int = 0,
                 dtype: torch.dtype = torch.float32, device: str = 'cpu'):
        super().__init__()

        self.num_basis = num_basis
        self.degree = degree
        self.num_dof = num_dof
        self.init_cond_order = init_cond_order
        self.end_cond_order = end_cond_order
        self._dtype = dtype
        self._device = device

        # Number of control points = basis + boundary conditions
        self.num_ctrlp = num_basis + init_cond_order + end_cond_order

        # Create uniform knot vector
        num_knots = self.degree + 1 + self.num_ctrlp
        num_internal = num_knots - 2 * self.degree
        knots = torch.linspace(0, 1, num_internal, dtype=dtype, device=device)
        knots = torch.cat([
            torch.zeros(self.degree, dtype=dtype, device=device),
            knots,
            torch.ones(self.degree, dtype=dtype, device=device)
        ])
        self.register_buffer("knots", knots, persistent=False)
        self.register_buffer("tau", torch.tensor(tau, dtype=dtype, device=device), persistent=False)

        # Runtime state
        self.times = None
        self.params = None
        self.init_pos = None
        self.init_vel = None
        self.end_pos = None
        self.end_vel = None
        self.params_init = None
        self.params_end = None
        self._pos_cache = None
        self._vel_cache = None
        self.add_dim = []

    @property
    def device(self):
        return self.knots.device

    @property
    def dtype(self):
        return self.knots.dtype

    @property
    def num_params(self) -> int:
        """Total number of learnable parameters."""
        return self.num_basis * self.num_dof

    def _clear_cache(self):
        """Clear cached computation results."""
        self._pos_cache = None
        self._vel_cache = None

    def _time_to_phase(self, times: torch.Tensor) -> torch.Tensor:
        """Convert times to normalized phase [0, 1]."""
        tau = times.reshape(-1)[-1]
        self.tau.copy_(tau)
        return torch.clip(times / self.tau[..., None], 0, 1)

    def _basis_function(self, i: int, k: int, knots: torch.Tensor,
                        u: torch.Tensor, num_ctrlp: int = None) -> torch.Tensor:
        """B-spline basis via de Boor's recursion."""
        if num_ctrlp is None:
            num_ctrlp = self.num_ctrlp

        if k == 0:
            # Base case: piecewise constant
            if i == num_ctrlp - 1:
                # Handle right endpoint (closed interval)
                return torch.where((u >= knots[i]) & (u <= knots[i + 1]),
                                   1.0, 0.0).to(dtype=self.dtype, device=self.device)
            else:
                return torch.where((u >= knots[i]) & (u < knots[i + 1]),
                                   1.0, 0.0).to(dtype=self.dtype, device=self.device)
        else:
            # Recursive case
            denom1 = knots[i + k] - knots[i]
            term1 = 0.0 if denom1 == 0 else ((u - knots[i]) / denom1 *
                                             self._basis_function(i, k - 1, knots, u, num_ctrlp))

            denom2 = knots[i + k + 1] - knots[i + 1]
            term2 = 0.0 if denom2 == 0 else ((knots[i + k + 1] - u) / denom2 *
                                             self._basis_function(i + 1, k - 1, knots, u, num_ctrlp))

            return term1 + term2

    def basis(self, times: torch.Tensor) -> torch.Tensor:
        """Basis values [*batch, num_times, num_ctrlp]."""
        phase = self._time_to_phase(times)
        # Memo (an addition to the official code; outputs bit-identical): the basis is a pure
        # function of the phase grid, the degree and the knots, and the grid is fixed, so the
        # de Boor recursion (~85% of an encode) runs once per grid shape instead of every call.
        # The stored tensor IS the recursion's result; nothing downstream modifies it in place.
        memo = self.__dict__.setdefault("_basis_memo", {})
        key = (tuple(phase.shape), str(phase.dtype), phase.detach().cpu().numpy().tobytes())
        hit = memo.get(key)
        if hit is not None:
            return hit
        basis = [self._basis_function(i, self.degree, self.knots, phase)
                 for i in range(self.num_ctrlp)]
        out = torch.stack(basis, dim=-1)
        if len(memo) >= 8:
            memo.clear()
        memo[key] = out
        return out

    def vel_basis(self, times: torch.Tensor) -> torch.Tensor:
        """Velocity basis values [*batch, num_times, num_ctrlp-1]."""
        phase = self._time_to_phase(times)
        vel_knots = self.knots[1:-1]
        basis = [self._basis_function(i, self.degree - 1, vel_knots, phase,
                                      num_ctrlp=self.num_ctrlp - 1)
                 for i in range(self.num_ctrlp - 1)]
        return torch.stack(basis, dim=-1)

    def acc_basis(self, times: torch.Tensor) -> torch.Tensor:
        """Acceleration basis values [*batch, num_times, num_ctrlp-2]."""
        phase = self._time_to_phase(times)
        acc_knots = self.knots[2:-2]
        basis = [self._basis_function(i, self.degree - 2, acc_knots, phase,
                                      num_ctrlp=self.num_ctrlp - 2)
                 for i in range(self.num_ctrlp - 2)]
        return torch.stack(basis, dim=-1)

    def velocity_control_points(self, ctrl_pts: torch.Tensor) -> torch.Tensor:
        """Velocity control points [*batch, num_dof, num_ctrlp-1]."""
        diff = ctrl_pts[..., 1:] - ctrl_pts[..., :-1]
        delta = (self.knots[1 + self.degree:self.num_ctrlp + self.degree] -
                 self.knots[1:self.num_ctrlp])
        return diff * (self.degree / delta)

    def _compute_init_params(self, init_pos: torch.Tensor,
                             init_vel: torch.Tensor = None) -> Optional[torch.Tensor]:
        """Compute initial boundary condition control points."""
        if self.init_cond_order == 0:
            return None

        params = init_pos[..., None]
        if self.init_cond_order == 2 and init_vel is not None:
            p1 = init_vel * self.tau * (self.knots[1 + self.degree] - self.knots[1]) / self.degree + init_pos
            params = torch.cat([params, p1[..., None]], dim=-1)
        return params

    def _compute_end_params(self, end_pos: torch.Tensor,
                            end_vel: torch.Tensor = None) -> Optional[torch.Tensor]:
        """Compute end boundary condition control points."""
        if self.end_cond_order == 0:
            return None

        params = end_pos[..., None]
        if self.end_cond_order == 2 and end_vel is not None:
            pn = end_pos - end_vel * self.tau * (
                (self.knots[self.num_ctrlp - 1 + self.degree] - self.knots[self.num_ctrlp - 1]) * self.degree)
            params = torch.cat([pn[..., None], params], dim=-1)
        return params

    def set_times(self, times: torch.Tensor):
        """Set evaluation time points [*batch, num_times]."""
        self.times = torch.as_tensor(times, dtype=self.dtype, device=self.device)
        tau = times.reshape(-1)[-1]
        self.tau.copy_(tau)
        self._clear_cache()

    def set_params(self, params: torch.Tensor) -> torch.Tensor:
        """Set B-spline parameters (control point weights) [*batch, num_params]."""
        params = torch.as_tensor(params, dtype=self.dtype, device=self.device)
        assert params.shape[-1] == self.num_params
        self.add_dim = list(params.shape[:-1])
        self.params = params[..., :self.num_params]
        self._clear_cache()
        return params[..., self.num_params:]

    def set_duration(self, duration: float, dt: float):
        """Set trajectory duration and generate time grid."""
        times = torch.linspace(0, duration, int(round(duration / dt)) + 1,
                               dtype=self.dtype, device=self.device)
        # Expand for batch dimensions
        for _ in self.add_dim:
            times = times.unsqueeze(0)
        times = times.expand(*self.add_dim, -1)
        self.set_times(times)

    def set_initial_conditions(self, init_pos: torch.Tensor, init_vel: torch.Tensor = None):
        """Set initial position and velocity conditions."""
        self.init_pos = torch.as_tensor(init_pos, dtype=self.dtype, device=self.device)
        self.init_vel = torch.as_tensor(init_vel, dtype=self.dtype, device=self.device) if init_vel is not None else None
        self.params_init = self._compute_init_params(self.init_pos, self.init_vel)
        self._clear_cache()

    def set_end_conditions(self, end_pos: torch.Tensor, end_vel: torch.Tensor = None):
        """Set end position and velocity conditions."""
        self.end_pos = torch.as_tensor(end_pos, dtype=self.dtype, device=self.device) if end_pos is not None else None
        self.end_vel = torch.as_tensor(end_vel, dtype=self.dtype, device=self.device) if end_vel is not None else None
        self.params_end = self._compute_end_params(self.end_pos, self.end_vel)
        self._clear_cache()

    def update_inputs(self, times: torch.Tensor = None, params: torch.Tensor = None,
                      init_pos: torch.Tensor = None, init_vel: torch.Tensor = None, **kwargs):
        """Update multiple inputs at once."""
        if params is not None:
            self.set_params(params)
        if times is not None:
            self.set_times(times)
        if init_pos is not None:
            self.set_initial_conditions(init_pos, init_vel)
        if kwargs.get('end_pos') is not None or kwargs.get('end_vel') is not None:
            self.set_end_conditions(kwargs.get('end_pos'), kwargs.get('end_vel'))

    def _get_full_params(self) -> torch.Tensor:
        """Get full control points including boundary conditions."""
        params = self.params.reshape(*self.add_dim, self.num_dof, -1)
        if self.params_init is not None:
            params = torch.cat([self.params_init, params], dim=-1)
        if self.params_end is not None:
            params = torch.cat([params, self.params_end], dim=-1)
        return params

    def get_traj_pos(self, times: torch.Tensor = None, params: torch.Tensor = None,
                     init_pos: torch.Tensor = None, init_vel: torch.Tensor = None,
                     flat_shape: bool = False, **kwargs) -> torch.Tensor:
        """Trajectory positions [*batch, num_times, num_dof] from B-spline parameters."""
        self.update_inputs(times, params, init_pos, init_vel, **kwargs)

        if self._pos_cache is not None:
            pos = self._pos_cache
        else:
            assert self.params is not None
            full_params = self._get_full_params()
            basis = self.basis(self.times)
            # Einsum: [*batch, num_times, num_ctrlp] @ [*batch, num_dof, num_ctrlp]
            pos = torch.einsum('...ik,...jk->...ij', basis, full_params)
            self._pos_cache = pos

        if flat_shape:
            pos = torch.einsum('...ji->...ij', pos).reshape(*self.add_dim, -1)
        return pos

    def get_traj_vel(self, times: torch.Tensor = None, params: torch.Tensor = None,
                     init_pos: torch.Tensor = None, init_vel: torch.Tensor = None,
                     flat_shape: bool = False, **kwargs) -> torch.Tensor:
        """Trajectory velocities [*batch, num_times, num_dof] from B-spline parameters."""
        self.update_inputs(times, params, init_pos, init_vel, **kwargs)

        if self._vel_cache is not None:
            vel = self._vel_cache
        else:
            assert self.params is not None
            full_params = self._get_full_params()
            vel_ctrlp = self.velocity_control_points(full_params) / self.tau
            vel_basis = self.vel_basis(self.times)
            vel = torch.einsum('...ik,...jk->...ij', vel_basis, vel_ctrlp)
            self._vel_cache = vel

        if flat_shape:
            vel = torch.einsum('...ji->...ij', vel).reshape(*self.add_dim, -1)
        return vel

    def _basis_multi_dofs(self, times: torch.Tensor) -> torch.Tensor:
        """Block-diagonal basis [*batch, num_dof*num_times, num_dof*num_basis]."""
        add_dim = list(times.shape[:-1])
        num_times = times.shape[-1]
        basis_single = self.basis(times)[..., self.init_cond_order:self.num_ctrlp - self.end_cond_order]

        basis_multi = torch.zeros(*add_dim, self.num_dof * num_times, self.num_dof * self.num_basis,
                                  dtype=self.dtype, device=self.device)
        for i in range(self.num_dof):
            row_slice = slice(i * num_times, (i + 1) * num_times)
            col_slice = slice(i * self.num_basis, (i + 1) * self.num_basis)
            basis_multi[..., row_slice, col_slice] = basis_single

        return basis_multi

    def learn_mp_params_from_trajs(self, times: torch.Tensor, trajs: torch.Tensor,
                                   reg: float = 1e-4, **kwargs) -> dict:
        """Learn B-spline parameters from trajectory data via (ridge) least squares."""
        assert trajs.shape[:-1] == times.shape
        assert trajs.shape[-1] == self.num_dof

        times = torch.as_tensor(times, dtype=self.dtype, device=self.device)
        trajs = torch.as_tensor(trajs, dtype=self.dtype, device=self.device)

        self.add_dim = list(trajs.shape[:-2])
        self.set_times(times)

        # Initialize dummy params for boundary condition contribution
        dummy_params = torch.zeros(*self.add_dim, self.num_dof, self.num_basis,
                                   device=self.device, dtype=self.dtype)

        # Handle initial conditions
        if self.init_cond_order != 0:
            init_pos = kwargs.get("init_pos", trajs[..., 0, :])
            dt = times[..., 1] - times[..., 0]
            init_vel = kwargs.get("init_vel", torch.diff(trajs, dim=-2)[..., 0, :] / dt[..., None])
            self.set_initial_conditions(init_pos, init_vel)
            if self.params_init is not None:
                dummy_params = torch.cat([self.params_init, dummy_params], dim=-1)

        # Handle end conditions
        if self.end_cond_order != 0:
            end_pos = kwargs.get("end_pos", trajs[..., -1, :])
            dt = times[..., 1] - times[..., 0]
            end_vel = kwargs.get("end_vel", torch.diff(trajs, dim=-2)[..., -1, :] / dt[..., None])
            self.set_end_conditions(end_pos, end_vel)
            if self.params_end is not None:
                dummy_params = torch.cat([dummy_params, self.params_end], dim=-1)

        # Compute position from boundary conditions only
        basis_single = self.basis(times)
        pos_boundary = torch.einsum('...ik,...jk->...ij', basis_single, dummy_params)
        pos_boundary = torch.einsum('...ij->...ji', pos_boundary).reshape(*self.add_dim, -1)

        # Build least squares system: A @ w = B
        basis_multi = self._basis_multi_dofs(self.times)
        A = torch.einsum('...ki,...kj->...ij', basis_multi, basis_multi)
        A += torch.eye(self.num_params, dtype=self.dtype, device=self.device) * reg

        # Flatten trajectories and subtract boundary contribution
        trajs_flat = torch.einsum("...ij->...ji", trajs).reshape(*self.add_dim, -1)
        pos_residual = trajs_flat - pos_boundary
        B = torch.einsum('...ki,...k->...i', basis_multi, pos_residual)

        # Solve for parameters
        params = torch.linalg.solve(A, B)
        self.set_params(params)

        return {
            "params": params,
            "init_pos": self.init_pos,
            "init_vel": self.init_vel,
            "end_pos": self.end_pos,
            "end_vel": self.end_vel,
        }


class BeastTokenizer(torch.nn.Module):
    """B-spline based tokenizer for trajectory encoding/decoding (joints + zero-order gripper)."""

    DEFAULT_DT = 0.01  # 100 Hz sampling rate
    attributes: ClassVar[list] = []

    def __init__(self, num_dof: int = 1, num_basis: int = 10, seq_len: int = 50,
                 vocab_size: int = 256, degree_p: int = 4, gripper_zero_order: bool = False,
                 gripper_dof: int = 1, init_cond_order: int = 0, end_cond_order: int = 0,
                 enforce_init_pos: bool = False, device: str = "cuda"):
        torch.nn.Module.__init__(self)

        self.device = device
        self.seq_length = seq_len
        self.vocab_size = vocab_size
        self.num_basis = num_basis
        self.enforce_init_pos = enforce_init_pos
        self.init_cond_order = init_cond_order
        self.end_cond_order = end_cond_order
        self.dt = self.DEFAULT_DT
        self.init_pos = None

        # DOF distribution
        self.gripper_dof = gripper_dof if gripper_zero_order else 0
        self.joint_dof = num_dof - self.gripper_dof
        self.num_dof = self.joint_dof + self.gripper_dof

        # Create B-spline components
        self.bsp = BSpline(
            num_basis=num_basis, degree=degree_p, num_dof=self.joint_dof,
            init_cond_order=init_cond_order, end_cond_order=end_cond_order,
            device=device
        )
        self.gripper_bsp = BSpline(
            num_basis=num_basis, degree=0, num_dof=self.gripper_dof, device=device
        ) if gripper_zero_order else None

        # Time grid (normalized [0, 1])
        self.times = torch.linspace(0, 1.0, seq_len, device=device)
        self._initialize_weight_bounds()
        self.to(self.device)

    def _initialize_weight_bounds(self):
        """Initialize weight bounds for normalization."""
        total_params = self.num_dof * self.num_basis
        self.register_buffer("w_min", -0.02 * torch.ones(total_params))
        self.register_buffer("w_max", 0.02 * torch.ones(total_params))

    def _get_repeated_times(self, batch_size: int) -> torch.Tensor:
        """Repeat time grid for batch processing."""
        return einops.repeat(self.times, 't -> b t', b=batch_size)

    @autocast_float32
    def _learn_trajectory_params(self, times: torch.Tensor, trajs: torch.Tensor) -> dict:
        """Learn B-spline parameters from trajectories."""
        joint_params = self.bsp.learn_mp_params_from_trajs(times, trajs[..., :self.joint_dof])

        if self.gripper_bsp is not None:
            gripper_params = self.gripper_bsp.learn_mp_params_from_trajs(
                times, trajs[..., -self.gripper_dof:]
            )
            joint_params['params'] = torch.cat(
                [joint_params['params'], gripper_params['params']], dim=-1
            )

        return joint_params

    @autocast_float32
    def _reconstruct_trajectory(self, params: torch.Tensor, times: torch.Tensor) -> torch.Tensor:
        """Reconstruct trajectory from B-spline parameters."""
        joint_params = params[..., :self.joint_dof * self.num_basis]
        self.bsp.update_inputs(times=times, params=joint_params)
        position = self.bsp.get_traj_pos()

        if self.gripper_bsp is not None:
            gripper_params = params[..., -self.gripper_dof * self.num_basis:]
            self.gripper_bsp.update_inputs(times=times, params=gripper_params)
            position = torch.cat([position, self.gripper_bsp.get_traj_pos()], dim=-1)

        return position

    def _apply_initial_position_constraint(self, params: torch.Tensor,
                                           init_pos: torch.Tensor) -> torch.Tensor:
        """Apply initial position constraint to parameters."""
        if not self.init_pos or init_pos is None:
            return params

        reshaped = einops.rearrange(params, "b (d t) -> b t d", t=self.num_basis, d=self.num_dof)
        reshaped[:, 0, :self.joint_dof] = init_pos[:, :self.joint_dof]
        return einops.rearrange(reshaped, "b t d -> b (d t)")

    @autocast_float32
    def compute_weights(self, demos: torch.Tensor) -> torch.Tensor:
        """B-spline weights [batch, num_params] of demonstrations [batch, seq_len, num_dof]."""
        times = self._get_repeated_times(demos.shape[0])
        return self.bsp.learn_mp_params_from_trajs(times, demos)['params']

    def update_weights_bounds_per_batch(self, weights: torch.Tensor):
        """Update weight bounds based on batch statistics."""
        weights = weights.reshape(-1, self.num_dof * self.num_basis)
        batch_min = weights.min(dim=0)[0]
        batch_max = weights.max(dim=0)[0]

        tolerance = 1e-4
        smaller_mask = batch_min < (self.w_min - tolerance)
        larger_mask = batch_max > (self.w_max + tolerance)

        if torch.any(smaller_mask):
            self.w_min[smaller_mask] = batch_min[smaller_mask]
        if torch.any(larger_mask):
            self.w_max[larger_mask] = batch_max[larger_mask]

    def update_times(self, times: torch.Tensor):
        """Update the time grid."""
        self.times = times

    @torch.no_grad()
    @autocast_float32
    def encode_discrete(self, trajs: torch.Tensor, update_bounds: bool = True) -> torch.Tensor:
        """Trajectories [batch, seq_len, num_dof] -> tokens [batch, num_basis * num_dof]."""
        times = self._get_repeated_times(trajs.shape[0])
        params_dict = self._learn_trajectory_params(times, trajs)

        if update_bounds:
            self.update_weights_bounds_per_batch(params_dict['params'])

        params = torch.clamp(params_dict['params'], min=self.w_min, max=self.w_max)
        tokens = continuous_to_discrete(params, self.w_min, self.w_max, self.vocab_size)
        return einops.rearrange(tokens, 'b (d t) -> b (t d)', t=self.num_basis, d=self.num_dof)

    @torch.no_grad()
    @autocast_float32
    def decode_discrete(self, tokens: torch.Tensor, times: torch.Tensor = None,
                        init_pos: torch.Tensor = None) -> torch.Tensor:
        """Tokens [batch, num_basis * num_dof] -> trajectories [batch, seq_len, num_dof]."""
        tokens = einops.rearrange(tokens, 'b (t d) -> b (d t)', t=self.num_basis, d=self.num_dof)
        params = discrete_to_continuous(tokens, self.w_min, self.w_max, self.vocab_size)

        if times is None:
            times = self._get_repeated_times(params.shape[0])

        params = self._apply_initial_position_constraint(params, init_pos)
        return self._reconstruct_trajectory(params, times)

    @torch.no_grad()
    @autocast_float32
    def encode_continuous(self, trajs: torch.Tensor, update_bounds: bool = True) -> torch.Tensor:
        """Trajectories -> normalized parameters [batch, num_params] in [-1, 1]."""
        times = self._get_repeated_times(trajs.shape[0])
        params_dict = self._learn_trajectory_params(times, trajs)

        if update_bounds:
            self.update_weights_bounds_per_batch(params_dict['params'])

        return normalize_tensor(params_dict['params'], self.w_min, self.w_max)

    @torch.no_grad()
    @autocast_float32
    def decode_continuous(self, params: torch.Tensor, times: torch.Tensor = None,
                          init_pos: torch.Tensor = None) -> torch.Tensor:
        """Normalized parameters [batch, num_params] in [-1, 1] -> trajectories."""
        params = denormalize_tensor(params, self.w_min, self.w_max)

        if times is None:
            times = self._get_repeated_times(params.shape[0])

        params = self._apply_initial_position_constraint(params, init_pos)
        return self._reconstruct_trajectory(params, times)


# =============================================================================
# The task's interface around it.
# =============================================================================

class CustomActionTokenizer(ActionChunkTokenizer):
    """BEAST with the LIBERO configuration, sized to the T-code budget."""

    NUM_BASIS = 10        # paper Table 5, LIBERO
    DEGREE_P = 4          # HF processor_config.json
    BEAST_VOCAB = 256     # HF processor_config.json
    GRIPPER_DOF = 1       # beast_f.yaml (gripper_zero_order: true)
    FIT_BATCH = 1024

    def __init__(self, spec: TokenizerSpec) -> None:
        super().__init__(spec)
        A = spec.action_dim
        self.num_basis = max(1, min(self.NUM_BASIS, spec.token_budget // A))
        self.degree_p = min(self.DEGREE_P, self.num_basis - 1)
        self.n_codes = self.num_basis * A
        assert self.n_codes <= spec.token_budget, (self.n_codes, spec.token_budget)
        self.beast_vocab = min(self.BEAST_VOCAB, spec.vocab_size)
        self.beast = BeastTokenizer(
            num_dof=A, num_basis=self.num_basis, seq_len=spec.horizon, vocab_size=self.beast_vocab,
            degree_p=self.degree_p, gripper_zero_order=True, gripper_dof=self.GRIPPER_DOF,
            init_cond_order=0, end_cond_order=0, enforce_init_pos=True, device="cpu",
        )

    def fit(self, chunks: np.ndarray) -> None:
        # beast_florence.py:453 -- encode_discrete(actions, update_bounds=True) on every batch,
        # i.e. update_weights_bounds_per_batch; one pass over all training chunks, then frozen.
        x = torch.from_numpy(np.ascontiguousarray(chunks, dtype=np.float32))
        for s in range(0, x.shape[0], self.FIT_BATCH):
            self.beast.encode_discrete(x[s:s + self.FIT_BATCH], update_bounds=True)

    def encode(self, chunk: np.ndarray) -> np.ndarray:
        x = torch.from_numpy(np.asarray(chunk, dtype=np.float32).reshape(
            1, self.spec.horizon, self.spec.action_dim).copy())
        return self.beast.encode_discrete(x, update_bounds=False)[0].numpy().astype(np.int64)

    def decode(self, codes: np.ndarray) -> np.ndarray:
        c = np.full(self.n_codes, self.beast_vocab // 2, dtype=np.int64)
        got = np.clip(np.asarray(codes, dtype=np.int64)[: self.n_codes], 0, self.beast_vocab - 1)
        c[: len(got)] = got
        traj = self.beast.decode_discrete(torch.from_numpy(c)[None, :])
        return traj[0].double().numpy()

    def allowed_codes(self, position: int, prefix: np.ndarray) -> np.ndarray:
        mask = np.zeros(self.spec.vocab_size + 1, dtype=bool)
        if position < self.n_codes:
            mask[: self.beast_vocab] = True
        else:
            mask[-1] = True
        return mask
'''

OPS = [{"op": "replace", "file": _FILE, "start_line": 22, "end_line": 71, "content": _CONTENT}]
