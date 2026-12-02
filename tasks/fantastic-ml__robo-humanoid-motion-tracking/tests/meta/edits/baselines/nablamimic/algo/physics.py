"""The simulation a training run steps: the fused engine, or the differentiable build of the reference simulation.

Both simulate the task's robot and give the gradient of a control step; both take and return the same tensors
(``tracklab.diffsim`` conventions, setpoints in joint order). The engine is several times cheaper per step and has
no ankle coupling limits; the differentiable build is the reference simulation's own dynamics.
"""

from __future__ import annotations

import torch

from tracklab import diffsim


class EngineSim:
    """The fused engine behind the interface of ``tracklab.diffsim.DiffSim``."""

    def __init__(self, num_worlds: int, device: str):
        self.const = diffsim.robot_constants()
        self.num_worlds, self.device = int(num_worlds), torch.device(device)
        from tracklab import engine  # only a run on the engine needs it

        self.ffi = engine.torch_interface()
        self._zero_com = torch.zeros(self.num_worlds, 3, device=self.device)
        self._friction = torch.full((self.num_worlds,), diffsim.NOMINAL_FRICTION, device=self.device)
        self._zero_warm = torch.zeros(self.num_worlds, self.const.nv, device=self.device)

    def step(self, qpos, qvel, setpoint, warm=None, *, friction=None, com_offset=None):
        warm = self._zero_warm if warm is None else warm.detach()
        friction = self._friction if friction is None else friction.detach()
        com = self._zero_com if com_offset is None else com_offset.detach()
        return self.ffi.step(qpos, qvel, warm, setpoint, friction, com)


def make(name: str, num_worlds: int, device: str):
    if name == "engine":
        return EngineSim(num_worlds, device)
    return diffsim.DiffSim(num_worlds, device)
