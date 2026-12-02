"""FIXED wrapper of the text-to-image model. Not editable.

FLUX.2 [klein] base 4B (Black Forest Labs, 2026; Apache-2.0; the undistilled
rectified-flow transformer, Qwen3-4B text encoder, FLUX.2 VAE), loaded with
diffusers' own classes and sampled the way its pipeline (`Flux2KleinPipeline`)
samples it, but exposed in the harness's EDM convention so that one solver
interface serves every model of the task:

* rectified flow: x_s = (1 - s) x_0 + s eps, the transformer predicts the
  velocity v = eps - x_0 at flow time s;
* EDM convention: x = x_s / (1 - s) = x_0 + sigma eps with sigma = s / (1 - s);
  D(x; sigma) = x_s - s v (the clean-latent prediction);
* classifier-free guidance at the model card's scale (4.0) against the empty
  prompt, as the pipeline does: v = v_uncond + 4 (v_cond - v_uncond). One
  evaluation is the GUIDED prediction (both passes, batched together), the
  NFE convention of DPM-Solver++ / UniPC / DyWeight for guided models;
* the solver's state is the pipeline's latent: 128 channels x 32 x 32 tokens
  (2x2-patchified 32-channel VAE latents, normalised by the VAE's batch-norm
  statistics) for 512 x 512 images; `decode` maps it to an image in [-1, 1];
* the pipeline's own schedule (`FlowMatchEulerDiscreteScheduler` with the
  step-count-dependent exponential time shift, `compute_empirical_mu`) is the
  harness's `grid(n, "discrete")` for this model: flow times
  1 - i/n shifted by exp(mu(n)), i.e. sigma_i = exp(mu) (n - i) / i.

Prompts: MS-COCO val2014 captions (the 30k-caption file the diff-solvers
toolbox and text2image-benchmark use for MS-COCO FID). Scored image k uses
caption k mod N_SCORED_PROMPTS; the fitting phase draws captions from the rest
of the file (disjoint).
"""
from __future__ import annotations

import csv
import math
from pathlib import Path

import torch

GUIDANCE_SCALE = 4.0          # FLUX.2 [klein] base model card
RESOLUTION = 512              # image side; latent tokens 32 x 32
LATENT_SIDE = RESOLUTION // 16
LATENT_CHANNELS = 128
MAX_SEQUENCE_LENGTH = 512     # Flux2KleinPipeline.tokenizer_max_length
TEXT_LAYERS = (9, 18, 27)     # Flux2KleinPipeline.encode_prompt default
# The pipeline starts at flow time s = 1 (pure noise), which is sigma = inf in the
# EDM convention; the harness starts at s = 0.999 (sigma 999), where the model
# input is the noise to within 0.1%.
SIGMA_MAX = 999.0
SIGMA_MIN = 0.002
N_SCORED_PROMPTS = 10000
PROMPT_FILE = "coco/MS-COCO_val2014_30k_captions.csv"


def compute_empirical_mu(image_seq_len: int, num_steps: int) -> float:
    """diffusers.pipelines.flux2.pipeline_flux2_klein.compute_empirical_mu (v0.37.1), verbatim."""
    a1, b1 = 8.73809524e-05, 1.89833333
    a2, b2 = 0.00016927, 0.45666666
    if image_seq_len > 4300:
        return float(a2 * image_seq_len + b2)
    m_200 = a2 * image_seq_len + b2
    m_10 = a1 * image_seq_len + b1
    a = (m_200 - m_10) / 190.0
    b = m_200 - 200.0 * a
    return float(a * num_steps + b)


def read_prompts(path: Path) -> list:
    with open(path, newline="", encoding="utf-8") as f:
        return [row["text"] for row in csv.DictReader(f)]


def _patch_ids(side: int) -> torch.Tensor:
    t, h, w, l = torch.arange(1), torch.arange(side), torch.arange(side), torch.arange(1)
    return torch.cartesian_prod(t, h, w, l)                       # Flux2KleinPipeline._prepare_latent_ids


class FluxEDM(torch.nn.Module):
    """D(x; sigma) of FLUX.2 [klein] base under classifier-free guidance, EDM convention.

    forward(x [n, 128, 32, 32] float32, sigma [n], class_labels=prompt embeddings
    [n, 512, 7680]) -> D [n, 128, 32, 32] float32.
    """

    kind = "flow"

    def __init__(self, root: Path, data_root: Path, device):
        super().__init__()
        from diffusers import AutoencoderKLFlux2, Flux2Transformer2DModel
        from transformers import AutoTokenizer, Qwen3ForCausalLM
        dt = torch.bfloat16                                        # the model card's dtype
        self.transformer = Flux2Transformer2DModel.from_pretrained(root, subfolder="transformer", torch_dtype=dt)
        self.vae = AutoencoderKLFlux2.from_pretrained(root, subfolder="vae", torch_dtype=dt)
        self.text_encoder = Qwen3ForCausalLM.from_pretrained(root, subfolder="text_encoder", torch_dtype=dt)
        self.tokenizer = AutoTokenizer.from_pretrained(str(Path(root) / "tokenizer"))
        for m in (self.transformer, self.vae, self.text_encoder):
            m.eval()
            m.requires_grad_(False)
        # Activation checkpointing of the transformer blocks: diffusers applies it only when
        # gradients are enabled (the fitting phase); identical values, inference untouched.
        self.transformer.enable_gradient_checkpointing()
        self.to(device)
        self.img_resolution, self.img_channels, self.label_dim = LATENT_SIDE, LATENT_CHANNELS, 0
        self.sigma_min, self.sigma_max = SIGMA_MIN, SIGMA_MAX
        self.image_seq_len = LATENT_SIDE * LATENT_SIDE
        self.guidance_scale = GUIDANCE_SCALE
        self.register_buffer("img_ids", _patch_ids(LATENT_SIDE).to(device), persistent=False)
        self.register_buffer("txt_ids", torch.cartesian_prod(torch.arange(1), torch.arange(1), torch.arange(1),
                                                             torch.arange(MAX_SEQUENCE_LENGTH)).to(device),
                             persistent=False)
        bn = self.vae.bn
        self.register_buffer("bn_mean", bn.running_mean.detach().clone().float().view(1, -1, 1, 1), persistent=False)
        self.register_buffer("bn_std", torch.sqrt(bn.running_var.detach().clone().float().view(1, -1, 1, 1)
                                                  + self.vae.config.batch_norm_eps), persistent=False)
        prompts = read_prompts(Path(data_root) / PROMPT_FILE)
        self.scored_prompts = prompts[:N_SCORED_PROMPTS]
        self.fit_prompts = prompts[N_SCORED_PROMPTS:]
        with torch.no_grad():
            self.register_buffer("neg_embeds", self.encode([""]), persistent=False)   # the pipeline's negative prompt

    # ---- text --------------------------------------------------------------------
    @torch.no_grad()
    def encode(self, prompts) -> torch.Tensor:
        """Flux2KleinPipeline._get_qwen3_prompt_embeds: chat template, 512 tokens, layers 9/18/27 stacked."""
        ids, masks = [], []
        for p in prompts:
            text = self.tokenizer.apply_chat_template([{"role": "user", "content": p}], tokenize=False,
                                                      add_generation_prompt=True, enable_thinking=False)
            enc = self.tokenizer(text, return_tensors="pt", padding="max_length", truncation=True,
                                 max_length=MAX_SEQUENCE_LENGTH)
            ids.append(enc["input_ids"])
            masks.append(enc["attention_mask"])
        dev = self.img_ids.device
        out = self.text_encoder(input_ids=torch.cat(ids).to(dev), attention_mask=torch.cat(masks).to(dev),
                                output_hidden_states=True, use_cache=False)
        h = torch.stack([out.hidden_states[k] for k in TEXT_LAYERS], dim=1).to(torch.bfloat16)
        b, c, l, d = h.shape
        return h.permute(0, 2, 1, 3).reshape(b, l, c * d)

    def prompt_text(self, index: int, fitting: bool = False) -> str:
        pool = self.fit_prompts if fitting else self.scored_prompts
        return pool[index % len(pool)]

    # ---- the guided denoiser ----------------------------------------------------
    def velocity_pair(self, xs, s, cond, uncond=None):
        """(v_cond, v_uncond) at flow state xs [n, 128, h, w], flow time s [n]; one batched pass.
        `uncond` (optional) offsets the unconditional (negative-prompt) embedding: [L, D] or [n, L, D]."""
        n = xs.shape[0]
        tok = xs.reshape(n, LATENT_CHANNELS, -1).permute(0, 2, 1).to(torch.bfloat16)      # _pack_latents
        hid = torch.cat([tok, tok])
        neg = self.neg_embeds.expand(n, -1, -1)
        if uncond is not None:
            neg = (neg.float() + uncond.to(device=neg.device, dtype=torch.float32)).to(torch.bfloat16)
        enc = torch.cat([cond.to(torch.bfloat16), neg])
        tt = torch.cat([s, s]).to(torch.bfloat16)
        out = self.transformer(hidden_states=hid, encoder_hidden_states=enc, timestep=tt, img_ids=self.img_ids,
                               txt_ids=self.txt_ids, guidance=None, return_dict=False)[0]
        out = out.float().permute(0, 2, 1).reshape(2 * n, LATENT_CHANNELS, xs.shape[2], xs.shape[3])
        return out[:n], out[n:]

    def forward(self, x, sigma, class_labels=None, uncond=None):
        if class_labels is None:
            raise ValueError("the text-to-image model needs prompt embeddings (class_labels)")
        x = x.to(torch.float32)
        sig = torch.as_tensor(sigma, dtype=torch.float32, device=x.device).reshape(-1)
        if sig.numel() == 1:
            sig = sig.expand(x.shape[0])
        s = sig / (1.0 + sig)
        xs = x / (1.0 + sig).reshape(-1, 1, 1, 1)
        v_c, v_u = self.velocity_pair(xs, s, class_labels, uncond)
        v = v_u + self.guidance_scale * (v_c - v_u)
        return xs - s.reshape(-1, 1, 1, 1) * v

    # ---- schedule / decoder -----------------------------------------------------
    def pipeline_sigmas(self, n: int, rho: float = 1.0) -> list:
        """n + 1 levels of the pipeline's own n-step schedule (rho = 1), in sigma."""
        e = math.exp(compute_empirical_mu(self.image_seq_len, n))
        out = [self.sigma_max]
        for i in range(1, n):
            u = (1.0 - i / n) ** rho                                    # flow time before the shift
            out.append(min(self.sigma_max, max(self.sigma_min, e * u / (1.0 - u))))
        out.append(self.sigma_min)
        return out

    def decode(self, z):
        """Pipeline latent -> image in [-1, 1] (batch-norm de-normalisation, unpatchify, VAE decode)."""
        z = z.to(torch.float32) * self.bn_std + self.bn_mean
        b, c, h, w = z.shape
        z = z.reshape(b, c // 4, 2, 2, h, w).permute(0, 1, 4, 2, 5, 3).reshape(b, c // 4, h * 2, w * 2)
        img = self.vae.decode(z.to(torch.bfloat16), return_dict=False)[0]
        return img.float()
