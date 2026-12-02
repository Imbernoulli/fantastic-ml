"""Offline GemmaScope adapter with the SAE Lens 5.10.7 numeric contract.

Source pins and canonical layer mapping live in the baked registry. The original
MIB SAE class needs only encode/decode/cfg/dtype; this avoids forcing an
incompatible SAE Lens / TransformerLens dependency change into the circuit image.
Only the canonical residual 16k JumpReLU models are admitted.
"""
from __future__ import annotations

from collections.abc import Mapping
import json
import os
from pathlib import Path
from types import SimpleNamespace

import torch
from safetensors.torch import load_file


class FrozenGemmaSAE(torch.nn.Module):
    def __init__(self, identity, state):
        super().__init__()
        required = {"W_enc", "W_dec", "b_enc", "b_dec", "threshold"}
        if set(state) != required:
            raise ValueError("unknown or missing GemmaScope parameters")
        width, features = state["W_enc"].shape
        if state["W_dec"].shape != (features, width):
            raise ValueError("invalid SAE decoder shape")
        if state["b_enc"].shape != (features,) or state["threshold"].shape != (features,):
            raise ValueError("invalid SAE feature shape")
        if state["b_dec"].shape != (width,) or (state["threshold"] < 0).any():
            raise ValueError("invalid SAE residual shape")
        for name, value in state.items():
            if value.dtype != torch.float32 or not torch.isfinite(value).all():
                raise ValueError("invalid SAE dtype or numeric value")
            self.register_buffer(name, value)
        self._taskrt_id = identity
        self.cfg = SimpleNamespace(d_in=width, d_sae=features,
            to_dict=lambda: {"d_in": width, "d_sae": features})

    @property
    def dtype(self):
        return self.W_enc.dtype

    def encode(self, value):
        # SAE Lens get_gemma_2_config_from_hf: apply_b_dec_to_input=False,
        # normalize_activations=None, finetuning_scaling_factor=False.
        pre = value.to(self.dtype) @ self.W_enc + self.b_enc
        return pre.relu() * (pre > self.threshold)

    def decode(self, features):
        return features.to(self.dtype) @ self.W_dec + self.b_dec


class BakedSAEs(Mapping):
    """Lazy registry. A submission supplies an id, never a path or download URL."""
    def __init__(self, root=None):
        self.root = Path(root or os.environ.get("MIB_SAE_ROOT", "/opt/mib/gemma_scope"))
        self.registry = json.loads((self.root / "REGISTRY.json").read_text())
        self.cache = {}

    def __iter__(self):
        return iter(self.registry["saes"])

    def __len__(self):
        return len(self.registry["saes"])

    def __contains__(self, key):
        return key in self.registry["saes"]

    def __getitem__(self, key):
        if key not in self.registry["saes"]:
            raise KeyError(key)
        if key not in self.cache:
            # The path comes exclusively from the trusted baked registry.
            path = self.root / self.registry["saes"][key]["baked_path"]
            if path.is_symlink() or not path.resolve().is_relative_to(self.root.resolve()):
                raise ValueError("invalid baked SAE path")
            self.cache[key] = FrozenGemmaSAE(key, load_file(str(path), device="cpu"))
        return self.cache[key]
