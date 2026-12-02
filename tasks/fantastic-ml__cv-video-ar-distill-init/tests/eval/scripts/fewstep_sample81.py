"""81-frame DIAGNOSTIC sampler for cv-video-ar-distill-init (not scored, not shipped).

Same as scripts/fewstep_sample.py (same pipeline, sampler, seeding), run at 21 latent frames =
81 frames, and it writes four views of every video from the same decoded frames (no re-encode):
  full/   all 81 frames
  early/  frames 0-32   (the first 33, the length the students were trained at)
  late/   frames 48-80  (the last 33)
  lr/     frames 0, 8, ..., 80 (11 frames, stride 8: long-range consistency)

Original docstring:


    python fewstep_sample.py --ckpt student.pt --sampler fw4 --prompts prompts.json --out DIR

Loads the weights weights-only into the fixed causal Wan2.1-T2V-1.3B and samples
with the official CausalInferencePipeline of Causal-Forcing: KV cache, one latent
frame per block, re-noising between steps, the clean frame re-encoded into the
cache (context_noise 0), 9 latent frames = 33 frames at 480x832, written at 16 fps.

  fw4  denoising_step_list [1000, 750, 500, 250] (warped), every frame
  fw2  [1000, 500] (warped); the first frame uses [1000, 750, 500, 250], as the
       Causal Forcing++ frame-wise 1/2-step configs do
  fw1  [1000] (warped); the first frame uses [1000, 750, 500, 250] (Causal Forcing++
       configs/causal_forcing_dmd_framewise_1step.yaml)

Noise and the re-noising draws are seeded per prompt (seed * 100003 + id), so
every submission is sampled from the same noise.  Prints one line per video and
`SAMPLE_DONE {...}` with the mean denoising throughput (frames/s, VAE excluded).
"""
import argparse
import json
import os
import random
import time

import numpy as np
import torch
from omegaconf import OmegaConf
from torchvision.io import write_video

from pipeline import CausalInferencePipeline

STEPS = {"fw4": ([1000, 750, 500, 250], None),
         "fw2": ([1000, 500], [1000, 750, 500, 250]),
         "fw1": ([1000], [1000, 750, 500, 250])}


def seed_all(s):
    random.seed(s)
    np.random.seed(s % (2 ** 32))
    torch.manual_seed(s)
    torch.cuda.manual_seed_all(s)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--sampler", choices=list(STEPS), required=True)
    ap.add_argument("--prompts", required=True, help="json list of {id, prompt}")
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--latent_frames", type=int, default=21)
    ap.add_argument("--height", type=int, default=480)
    ap.add_argument("--width", type=int, default=832)
    a = ap.parse_args()

    torch.set_grad_enabled(False)
    dev = torch.device("cuda")
    cfg_dir = os.path.join(os.getcwd(), "configs")
    cfg = OmegaConf.merge(OmegaConf.load(os.path.join(cfg_dir, "default_config.yaml")),
                          OmegaConf.load(os.path.join(cfg_dir, "ar_diffusion_tf_framewise.yaml")))
    steps, first = STEPS[a.sampler]
    cfg.denoising_step_list = steps
    cfg.warp_denoising_step = True
    if first is not None:
        cfg.denoising_step_list_first_chunk = first
    pipe = CausalInferencePipeline(cfg, device=dev)
    sd = torch.load(a.ckpt, map_location="cpu", weights_only=True)["generator"]
    pipe.generator.load_state_dict(sd, strict=True)
    pipe = pipe.to(dtype=torch.bfloat16)
    pipe.text_encoder.to(dev)
    pipe.generator.to(dev)
    pipe.vae.to(dev)

    prompts = json.load(open(a.prompts))
    os.makedirs(a.out, exist_ok=True)
    lh, lw = a.height // 8, a.width // 8
    gen_times, n_frames = [], 0
    for item in prompts:
        s = a.seed * 100003 + int(item["id"])
        seed_all(s)
        g = torch.Generator(device=dev).manual_seed(s)
        noise = torch.randn([1, a.latent_frames, 16, lh, lw], device=dev, dtype=torch.bfloat16, generator=g)
        torch.cuda.synchronize()
        t0 = time.time()
        video, _ = pipe.inference(noise=noise, text_prompts=[item["prompt"]], return_latents=True,
                                  report_timing=True)
        gen = pipe.last_generation_time if pipe.last_generation_time is not None else time.time() - t0
        pipe.vae.model.clear_cache()
        v = (255.0 * video[0].permute(0, 2, 3, 1).float().cpu()).round().clamp(0, 255).to(torch.uint8)
        name = f"{int(item['id']):04d}.mp4"
        views = {"full": v, "early": v[:33], "late": v[-33:], "lr": v[::8]}
        for view, frames in views.items():
            os.makedirs(os.path.join(a.out, view), exist_ok=True)
            write_video(os.path.join(a.out, view, name), frames, fps=16)
        gen_times.append(gen)
        n_frames = v.shape[0]
        print(f"GEN id={item['id']} frames={v.shape[0]} gen_sec={gen:.3f}", flush=True)
    warm = gen_times[1:] or gen_times
    fps = n_frames / (sum(warm) / len(warm))
    print("SAMPLE_DONE " + json.dumps({"n": len(gen_times), "fps": round(fps, 3), "frames": n_frames}), flush=True)


if __name__ == "__main__":
    main()
