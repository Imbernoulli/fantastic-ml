"""Densification strategy for 3D Gaussian Splatting (the file you edit).

The fixed training loop (train_gsplat.py) calls, every step,
    step_pre_backward(params, optimizers, state, step, info)   after the forward pass
    step_post_backward(params, optimizers, state, step, info)  after the optimizer step
and reads four optional attributes of the strategy once, before training:
    init_opa, init_scale    initial opacity / scale multiplier of the SfM Gaussians
    opacity_reg, scale_reg  weights of mean(sigmoid(opacity)) / mean(exp(scale)) added to the loss
state["gaussian_budget"] is the scene's hard cap on the number of Gaussians;
the loop removes the lowest-opacity Gaussians whenever a step exceeds it.
"""

from dataclasses import dataclass
from typing import Any, Dict, Tuple, Union

import math
import torch
from gsplat.strategy.base import Strategy
from gsplat.strategy.ops import (
    duplicate, split, remove, reset_opa,
    relocate, sample_add, inject_noise_to_position,
)


# ============================================================================
# Densification Strategy (EDITABLE REGION: from here to the end of the file)
# ============================================================================
@dataclass
class CustomStrategy(Strategy):
    """Adaptive density control of 3DGS (Kerbl et al., SIGGRAPH 2023), as in
    gsplat's DefaultStrategy: every 100 steps between 500 and 15k, clone small
    and split large Gaussians whose mean view-space gradient is high, prune
    near-transparent and oversized ones; reset opacities every 3000 steps."""

    init_opa: float = 0.1
    init_scale: float = 1.0
    opacity_reg: float = 0.0
    scale_reg: float = 0.0

    prune_opa: float = 0.005
    grow_grad2d: float = 0.0002
    grow_scale3d: float = 0.01
    prune_scale3d: float = 0.1
    refine_start_iter: int = 500
    refine_stop_iter: int = 15_000
    reset_every: int = 3000
    refine_every: int = 100
    absgrad: bool = False
    revised_opacity: bool = False

    def initialize_state(self, scene_scale: float = 1.0) -> Dict[str, Any]:
        return {"grad2d": None, "count": None, "scene_scale": scene_scale}

    def check_sanity(self, params, optimizers):
        super().check_sanity(params, optimizers)
        for key in ["means", "scales", "quats", "opacities"]:
            assert key in params, f"{key} is required in params but missing."

    def step_pre_backward(self, params, optimizers, state, step, info):
        info["means2d"].retain_grad()

    def step_post_backward(self, params, optimizers, state, step, info, packed=False):
        if step >= self.refine_stop_iter:
            return
        self._update_state(params, state, info)
        if step > self.refine_start_iter and step % self.refine_every == 0:
            self._grow_gs(params, optimizers, state)
            self._prune_gs(params, optimizers, state, step)
            state["grad2d"].zero_()
            state["count"].zero_()
            torch.cuda.empty_cache()
        if step % self.reset_every == 0 and step > 0:
            reset_opa(params=params, optimizers=optimizers, state=state, value=self.prune_opa * 2.0)

    def _update_state(self, params, state, info):
        # view-space gradient, normalised to [-1, 1] screen units
        g = info["means2d"].absgrad if self.absgrad else info["means2d"].grad
        grads = g.clone()
        grads[..., 0] *= info["width"] / 2.0 * info["n_cameras"]
        grads[..., 1] *= info["height"] / 2.0 * info["n_cameras"]
        n = len(params["means"])
        if state["grad2d"] is None:
            state["grad2d"] = torch.zeros(n, device=grads.device)
        if state["count"] is None:
            state["count"] = torch.zeros(n, device=grads.device)
        sel = (info["radii"] > 0.0).all(dim=-1)  # [C, N]
        gs_ids = torch.where(sel)[1]
        state["grad2d"].index_add_(0, gs_ids, grads[sel].norm(dim=-1))
        state["count"].index_add_(0, gs_ids, torch.ones_like(gs_ids, dtype=torch.float32))

    @torch.no_grad()
    def _grow_gs(self, params, optimizers, state):
        grads = state["grad2d"] / state["count"].clamp_min(1)
        is_grad_high = grads > self.grow_grad2d
        is_small = torch.exp(params["scales"]).max(dim=-1).values <= self.grow_scale3d * state["scene_scale"]
        is_dupli = is_grad_high & is_small
        n_dupli = int(is_dupli.sum().item())
        is_split = is_grad_high & ~is_small
        if n_dupli > 0:
            duplicate(params=params, optimizers=optimizers, state=state, mask=is_dupli)
        # Gaussians created by duplication are not split in the same round.
        is_split = torch.cat([is_split, torch.zeros(n_dupli, dtype=torch.bool, device=is_split.device)])
        if is_split.any():
            split(params=params, optimizers=optimizers, state=state, mask=is_split,
                  revised_opacity=self.revised_opacity)

    @torch.no_grad()
    def _prune_gs(self, params, optimizers, state, step):
        is_prune = torch.sigmoid(params["opacities"].flatten()) < self.prune_opa
        if step > self.reset_every:
            is_too_big = torch.exp(params["scales"]).max(dim=-1).values > self.prune_scale3d * state["scene_scale"]
            is_prune = is_prune | is_too_big
        if is_prune.any():
            remove(params=params, optimizers=optimizers, state=state, mask=is_prune)
