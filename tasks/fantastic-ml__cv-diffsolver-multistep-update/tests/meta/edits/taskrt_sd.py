"""FIXED wrapper of the guided text-to-image latent diffusion model. Not editable.

Stable Diffusion v1.5 (the v1-5-pruned-emaonly checkpoint), built with the vendored
toolbox's own latent-diffusion code and config (diff-solvers-main/models/ldm,
configs/stable-diffusion/v1-inference.yaml) and wrapped by the toolbox's
``CFGPrecond`` (models/networks_edm.py) in its classifier-free mode, exactly as
diff-solvers-main/sample.py builds its ``ms_coco`` model -- the same LDM path as the
LSUN-Bedroom latent model, with text conditioning:

* VP latent model, noise prediction eps(x_vp, n) at the discrete-time index
  n = M t - 1 (M = 1000 training steps), wrapped into the EDM convention
  x = x_0 + sigma eps with x_vp = x / sqrt(1 + sigma^2) (CFGPrecond.forward);
* classifier-free guidance at 7.5 against the empty prompt, as the toolbox runs it:
  eps = eps_uncond + 7.5 (eps_cond - eps_uncond). One evaluation is the GUIDED
  prediction (both passes, batched together), the NFE convention of DPM-Solver++ /
  UniPC for guided models;
* the solver's state is the 4 x 64 x 64 latent of a 512 x 512 image; `decode` maps it
  to an image in [-1, 1] (decode_first_stage);
* precision as in the reference codes: without gradients (sampling, teachers, statistics)
  the network runs under CUDA autocast (float16), as the toolbox's sample.py samples the
  latent models and as AMED / DyWeight compute their teacher trajectories; with gradients
  enabled -- the fitting phase's denoiser enables them on every call -- it runs in
  float32, as those training loops run the student outside autocast (a half-precision
  backward pass underflows, and parameters fitted through it, such as per-step
  embedding offsets, come out unusable). The prompt embeddings are computed in float32.

Execution details that do not change what is computed: attention is evaluated with
torch's scaled_dot_product_attention (softmax(q k^T / sqrt(d)) v, the toolbox's
CrossAttention formula); the blocks the config marks for activation checkpointing use
torch's non-reentrant checkpoint when gradients are enabled (the toolbox's own
checkpoint function asks for gradients of the frozen weights and drops autocast in
its backward), and run directly otherwise.

Prompts: MS-COCO val2014 captions (the 30k-caption file the toolbox's sample.py reads
for its MS-COCO FID). Scored image k uses caption k mod N_SCORED_PROMPTS; the fitting
phase draws captions from the rest of the file (disjoint).
"""
from __future__ import annotations

import csv
from pathlib import Path

import torch
import torch.nn.functional as F
import torch.utils.checkpoint as _ckpt

from models.networks_edm import CFGPrecond  # vendored toolbox (diff-solvers-main on sys.path)

GUIDANCE_SCALE = 7.5          # the toolbox's ms_coco setting (README: --guidance_rate=7.5)
CONFIG = "models/ldm/configs/stable-diffusion/v1-inference.yaml"
N_SCORED_PROMPTS = 10000
PROMPT_FILE = "coco/MS-COCO_val2014_30k_captions.csv"
MAX_LENGTH = 77               # FrozenCLIPEmbedder.max_length


def read_prompts(path: Path) -> list:
    with open(path, newline="", encoding="utf-8") as f:
        return [row["text"] for row in csv.DictReader(f)]


def _sdpa_attention(self, x, context=None, mask=None):
    """CrossAttention.forward with torch's fused attention (same formula, mask unused in this model)."""
    if mask is not None:
        raise ValueError("attention masks are not used by this model")
    h = self.heads
    q = self.to_q(x)
    context = x if context is None else context
    k, v = self.to_k(context), self.to_v(context)
    b, n, _ = q.shape
    q, k, v = (t.reshape(t.shape[0], t.shape[1], h, -1).transpose(1, 2) for t in (q, k, v))
    out = F.scaled_dot_product_attention(q, k, v)            # default scale 1/sqrt(d) = CrossAttention.scale
    return self.to_out(out.transpose(1, 2).reshape(b, n, -1))


def _maybe_checkpointed(f):
    def forward(*args, **kwargs):
        if torch.is_grad_enabled() and any(torch.is_tensor(a) and a.requires_grad
                                           for a in list(args) + list(kwargs.values())):
            return _ckpt.checkpoint(f, *args, use_reentrant=False, **kwargs)
        return f(*args, **kwargs)
    return forward


class TextLDM(CFGPrecond):
    """D(x; sigma) of the guided text-to-image latent model, EDM convention.

    forward(x [n, 4, 64, 64] float32, sigma [n], class_labels=prompt embeddings [n, 77, 768],
    uncond=optional offset of the empty-prompt embedding) -> D [n, 4, 64, 64] float32.
    """

    kind = "vp"
    conditioning = "text"

    def __init__(self, ckpt: Path, clip_dir: Path, toolbox: Path, data_root: Path, device):
        import importlib.util
        import sys
        import types
        import yaml
        # models/ldm/modules/encoders/modules.py imports the openai `clip` package and `kornia` at
        # module level for encoders this model does not use (FrozenCLIPEmbedder needs neither):
        # empty placeholders when they are not installed.
        for name in ("clip", "kornia"):
            if name not in sys.modules and importlib.util.find_spec(name) is None:
                sys.modules[name] = types.ModuleType(name)
        from models.ldm.util import instantiate_from_config
        cfg = yaml.safe_load(open(Path(toolbox) / CONFIG))
        # The text encoder's tokenizer and architecture come from the baked local copy; its weights
        # are then overwritten by the checkpoint's own (cond_stage_model.*), as in the toolbox.
        cfg["model"]["params"]["cond_stage_config"]["params"] = {"version": str(clip_dir), "device": str(device)}
        ldm = instantiate_from_config(cfg["model"])
        state = torch.load(str(ckpt), map_location="cpu", weights_only=False)["state_dict"]
        missing, _ = ldm.load_state_dict(state, strict=False)
        if missing:
            raise SystemExit(f"[taskrt] text-to-image checkpoint misses {len(missing)} tensors, e.g. {missing[:3]}")
        del state
        super().__init__(ldm, guidance_type="classifier-free", guidance_rate=GUIDANCE_SCALE,
                         img_resolution=int(cfg["model"]["params"]["image_size"]),
                         img_channels=int(cfg["model"]["params"]["channels"]), label_dim=True)
        self.label_dim = 0                    # conditioning is text, not a class label
        self.guidance_scale = GUIDANCE_SCALE
        self.eval()
        self.requires_grad_(False)
        for m in ldm.modules():
            name = type(m).__name__
            if name == "CrossAttention":
                m.forward = _sdpa_attention.__get__(m)
            elif name in ("ResBlock", "BasicTransformerBlock") and hasattr(m, "_forward"):
                m.forward = _maybe_checkpointed(m._forward)
        self.to(device)
        prompts = read_prompts(Path(data_root) / PROMPT_FILE)
        self.scored_prompts = prompts[:N_SCORED_PROMPTS]
        self.fit_prompts = prompts[N_SCORED_PROMPTS:]
        with torch.no_grad():
            self.register_buffer("neg_embeds", self.encode([""]), persistent=False)   # the toolbox's uc

    # ---- text --------------------------------------------------------------------
    @torch.no_grad()
    def encode(self, prompts) -> torch.Tensor:
        """FrozenCLIPEmbedder.forward: 77 tokens, padded to max length, last hidden state (float32)."""
        enc = self.model.cond_stage_model
        tok = enc.tokenizer(list(prompts), truncation=True, max_length=MAX_LENGTH, return_length=True,
                            return_overflowing_tokens=False, padding="max_length", return_tensors="pt")
        dev = next(enc.transformer.parameters()).device
        return enc.transformer(input_ids=tok["input_ids"].to(dev)).last_hidden_state.float()

    def prompt_text(self, index: int, fitting: bool = False) -> str:
        pool = self.fit_prompts if fitting else self.scored_prompts
        return pool[index % len(pool)]

    # ---- the guided denoiser ----------------------------------------------------
    def forward(self, x, sigma, class_labels=None, uncond=None):
        """CFGPrecond.forward (classifier-free), conditional rows first in the batched pass."""
        if class_labels is None:
            raise ValueError("the text-to-image model needs prompt embeddings (class_labels)")
        x = x.to(torch.float32)
        sigma = torch.as_tensor(sigma, dtype=torch.float32, device=x.device).reshape(-1)
        if sigma.numel() == 1:
            sigma = sigma.expand(x.shape[0])
        n = x.shape[0]
        c_in = 1 / (sigma ** 2 + 1).sqrt()
        c_noise = self.M * self.sigma_inv(sigma) - 1.
        neg = self.neg_embeds.expand(n, -1, -1)
        if uncond is not None:
            neg = neg + uncond.to(device=neg.device, dtype=torch.float32)
        x_in = torch.cat([c_in.reshape(-1, 1, 1, 1) * x] * 2)
        t_in = torch.cat([c_noise] * 2)
        cond_in = torch.cat([class_labels.to(torch.float32), neg])
        with torch.autocast("cuda", dtype=torch.float16, enabled=x.is_cuda and not torch.is_grad_enabled()):
            out = self.model.apply_model(x_in, t_in, cond_in)
        eps_c, eps_u = out.float().chunk(2)
        F_x = eps_u + self.guidance_rate * (eps_c - eps_u)
        return x - sigma.reshape(-1, 1, 1, 1) * F_x

    def decode(self, z):
        """Latent -> image in [-1, 1] (decode_first_stage; autocast as the toolbox samples, float32 under grad)."""
        with torch.autocast("cuda", dtype=torch.float16, enabled=z.is_cuda and not torch.is_grad_enabled()):
            img = self.model.first_stage_model.decode(z.to(torch.float32) / self.model.scale_factor)
        return img.float()
