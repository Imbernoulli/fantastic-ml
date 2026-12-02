"""Baseline `taming`: Taming 3DGS -- High-Quality Radiance Fields with Limited
Resources (Mallick, Goel, Kerbl, Steinberger, Vicente Carrasco, De La Torre,
SIGGRAPH Asia 2024, arXiv:2406.15643).

Port of the official implementation, humansensinglab/taming-3dgs@fd0f7d9e (repo
HEAD, 2025), in its "big" (final-count) mode, the mode of its `full_eval.py --mode
big --sh_lower` reproduction command (`train.py` L36-197 + its `__main__` score
coefficients, `utils/taming_utils.py`, `scene/gaussian_model.py`
densify_with_score / densify_and_clone_taming / densify_and_split_taming /
modify_functions / reset_opacity, `arguments/__init__.py`):

* budgeted, score-driven densification every 100 iterations in (500, 15000): the
  target count follows the concave budget curve A(x) = -(B-S)/n^2 x^2 +
  2(B-S)/n x + S (Eq. 2 with the erratum; S = SfM count, B = the final count,
  n = 145 densification steps); the step's free slots are divided between the
  3DGS clone and split candidates (mean view-space gradient >= 2e-4, small /
  large by percent_dense 0.01 x extent) in proportion to their numbers, and filled
  by sampling candidates without replacement with probability proportional to
  their Gaussian score;
* the score of a Gaussian: over 10 randomly drawn training views, the view's
  photometric loss (0.8 L1 + 0.2 (1 - SSIM)) x 50 x the sum of median-normalised
  per-Gaussian terms (gradient 25, opacity 100, depth 5, screen radius 10, volume
  25) and per-view rasteriser terms (summed pixel distance 50, summed loss/edge
  pixel weight 10, pixel count 0.1, blending weight 50); pixel weights = 50 x
  min-max normalised L1 map + 50 x min-max normalised PIL FIND_EDGES map of the
  grey training image (``state["render_stats"](info, pixel_weights)``);
* pruning: opacity < 0.005, after iteration 3000 also world scale > 0.1 x extent
  (the screen-size test reads max_radii2D right after densification_postfix
  zeroed it, so it never fires -- inherited from 3DGS and ported as such); only a
  random half of the candidates, drawn with probability proportional to
  1/score, and only during the first 27 densification steps; opacity reset to
  <= 0.01 every 3000 iterations;
* the method's optimiser settings: opacity lr 0.025, SH-rest lr 0.005 / 20 with
  the SH-rest update applied every 16 iterations (`--sh_lower`, gradients summed
  in between); from iteration 15000 (`ho_iteration`) the official
  `modify_functions` replaces the opacity tensor by a constant copy outside the
  optimiser, so opacities stay frozen from then on -- ported as such.


Structure updates run where the official loop runs them: after the backward
pass, before the optimizer step (`step_pre_optimizer`), at the official
iteration numbers (iteration = step + 1); SH degree = iteration // 1000.

PROVENANCE -- faithful to the official code except:
  1. B = the task's per-scene Gaussian budget (``state["gaussian_budget"]``) in place
     of the official big-mode per-scene table; the two agree on some scenes and differ
     slightly on others;
  2. renderer: the task's gsplat rasteriser (alpha clamp 0.999 instead of 0.99,
     its own visibility test); screen radius per Gaussian is the 3DGS formula
     ceil(3 sqrt(lambda_max)) recomputed from gsplat's conics, depth is gsplat's
     view-space z, both zero for invisible Gaussians as in the official buffers;
  3. the 10 score views are drawn with a Python RNG seeded from the run's numpy
     seed (the official one is seeded 0 by safe_state);
  4. sampling guards: where the official code would raise (a non-positive clone
     or split budget, issues /, or all-zero scores) the draw is skipped;
  5. the fixed loop's initialisation (gsplat simple_trainer: random quaternions)
     and SSIM-valid training loss; the score's SSIM is fused_ssim's "same" padding
     as in the official score function.
"""

_FILE = "gsplat/custom_strategy.py"

_TAMING = '''@dataclass
class CustomStrategy(Strategy):
    """Taming 3DGS (Mallick et al., SIGGRAPH Asia 2024): densification to a fixed
    final count along a budget curve, filling each step's slots by sampling clone
    and split candidates in proportion to a multi-view Gaussian score."""

    init_opa: float = 0.1
    init_scale: float = 1.0
    opacity_reg: float = 0.0
    scale_reg: float = 0.0
    opacity_lr: float = 0.025

    grad_threshold: float = 0.0002
    percent_dense: float = 0.01
    min_opacity: float = 0.005
    densify_from: int = 500
    densify_until: int = 15_000
    densify_every: int = 100
    reset_every: int = 3000
    ho_iteration: int = 15_000
    num_cams: int = 10
    sh_lr: float = 0.005 / 20.0
    sh_every: int = 16

    def initialize_state(self, scene_scale: float = 1.0) -> Dict[str, Any]:
        import random
        import numpy as np
        return {"grad2d": None, "count": None, "counts_array": None, "densify_iter": 0, "edges": None,
                "sh_acc": None, "rng": random.Random(int(np.random.randint(2 ** 31 - 1))),
                "scene_scale": scene_scale}

    def check_sanity(self, params, optimizers):
        super().check_sanity(params, optimizers)
        for key in ["means", "scales", "quats", "opacities", "sh0", "shN"]:
            assert key in params, f"{key} is required in params but missing."

    def sh_degree(self, step):
        return min((step + 1) // 1000, 3)

    def learning_rates(self, step):
        return {"shN": self.sh_lr}

    def step_pre_backward(self, params, optimizers, state, step, info):
        info["means2d"].retain_grad()

    def step_post_backward(self, params, optimizers, state, step, info, packed=False):
        pass   # the structure updates run in step_pre_optimizer, as in the official loop

    # ---- official helpers ----------------------------------------------------------
    @staticmethod
    def _count_array(start, budget, n_steps):
        slope = (budget - start) / n_steps
        k = 2 * slope
        a = (budget - start - k * n_steps) / (n_steps * n_steps)
        return [int(1 * a * (x ** 2) + (k * x) + start) for x in range(n_steps)]

    @staticmethod
    def _normalize(c, v):
        v = v.clone()
        v[v.isnan()] = 0
        ok = v > 0
        out = torch.zeros_like(v, dtype=torch.float32)
        if ok.any():
            vv = v[ok].to(torch.float32)
            out[ok] = c * (vv / torch.median(vv))
        return out

    @staticmethod
    def _ssim_same(a, b):
        c = a.shape[1]
        co = torch.arange(11, dtype=a.dtype, device=a.device) - 5
        g = torch.exp(-(co ** 2) / (2 * 1.5 ** 2))
        g = g / g.sum()
        w = (g[:, None] @ g[None, :]).expand(c, 1, 11, 11).contiguous()
        f = lambda x: F.conv2d(x, w, padding=5, groups=c)
        mu1, mu2 = f(a), f(b)
        s11, s22, s12 = f(a * a) - mu1 * mu1, f(b * b) - mu2 * mu2, f(a * b) - mu1 * mu2
        C1, C2 = 0.01 ** 2, 0.03 ** 2
        return (((2 * mu1 * mu2 + C1) * (2 * s12 + C2)) / ((mu1 * mu1 + mu2 * mu2 + C1) * (s11 + s22 + C2))).mean()

    @staticmethod
    def _edges(img_u8):
        # get_edges(view.original_image): ToPILImage(float image) -> L -> FIND_EDGES -> ToTensor,
        # then min-max normalised (train.py L60-64)
        import numpy as np
        from PIL import Image, ImageFilter
        x = ((img_u8.cpu().to(torch.float32) / 255.0) * 255).to(torch.uint8)     # mul(255).byte()
        e = Image.fromarray(x.numpy(), mode="RGB").convert("L").filter(ImageFilter.FIND_EDGES)
        e = torch.from_numpy(np.array(e)).to(torch.float32) / 255.0
        return (e - e.min()) / (e.max() - e.min())

    @staticmethod
    def _radii_3dgs(conics, vis):
        a, b, c = conics[..., 0], conics[..., 1], conics[..., 2]
        det_c = a * c - b * b
        cxx, cxy, cyy = c / det_c, -b / det_c, a / det_c          # the 2D covariance
        mid = 0.5 * (cxx + cyy)
        det = cxx * cyy - cxy * cxy
        lam = mid + torch.sqrt(torch.clamp(mid * mid - det, min=0.1))
        r = torch.ceil(3.0 * torch.sqrt(lam))
        return torch.where(vis, r, torch.zeros_like(r))

    @torch.no_grad()
    def _score(self, params, state, info):
        views = state["train_views"]
        dev = params["means"].device
        n = len(params["means"])
        if state["edges"] is None:
            state["edges"] = [self._edges(views[i]["image"]) for i in range(len(views))]
        stack = list(range(len(views)))
        cams = [stack.pop(state["rng"].randint(0, len(stack) - 1)) for _ in range(self.num_cams)]
        imp = torch.zeros((len(cams), n), device=dev)
        opa = torch.sigmoid(params["opacities"]).flatten()
        vol = torch.prod(torch.exp(params["scales"]), dim=1)
        grads = state["grad2d"] / state["count"]
        grads[grads.isnan()] = 0.0
        for k, ci in enumerate(cams):
            v = views[ci]
            c2w = v["camtoworld"].to(dev).float()[None]
            Kv = v["K"].to(dev).float()[None]
            gt = v["image"].to(dev).float()[None] / 255.0
            H, W = gt.shape[1:3]
            img, _, rinfo = state["render"](params, c2w, Kv, W, H, info["sh_degree"])
            img = img[..., :3]
            l1 = (img - gt).abs().mean()
            ploss = 0.8 * l1 + 0.2 * (1.0 - self._ssim_same(img.permute(0, 3, 1, 2), gt.permute(0, 3, 1, 2)))
            lmap = (img - gt).abs().mean(-1)[0]
            lmap = (lmap - lmap.min()) / (lmap.max() - lmap.min())
            pw = 50.0 * lmap + 50.0 * state["edges"][ci].to(dev)
            st = state["render_stats"](rinfo, pixel_weights=pw[None])
            vis = (rinfo["radii"][0] > 0).all(dim=-1)
            depth = torch.where(vis, rinfo["depths"][0], torch.zeros_like(rinfo["depths"][0]))
            radii = self._radii_3dgs(rinfo["conics"][0], vis)
            g_imp = (self._normalize(25, grads) + self._normalize(100, opa) + self._normalize(5, depth)
                     + self._normalize(10, radii) + self._normalize(25, vol))
            p_imp = (self._normalize(50, st["dist_sum"][0]) + self._normalize(10, st["weighted_count"][0])
                     + self._normalize(0.1, st["pixel_count"][0]) + self._normalize(50, st["weight_sum"][0]))
            agg = 50 * ploss * (p_imp + g_imp)
            imp[k][vis] = agg[vis]
        return imp.sum(dim=0)

    @staticmethod
    def _draw(weights, k):
        # torch.multinomial without replacement, as official (when k exceeds the positive
        # weights it also draws zero-weight entries, as the official call does); only the
        # cases where the official call raises (k <= 0, all weights zero) are skipped
        if int(k) <= 0 or float(weights.sum()) <= 0:
            return None
        return torch.multinomial(weights, int(k), replacement=False)

    @torch.no_grad()
    def _densify(self, params, optimizers, state, it, scores):
        ext = state["scene_scale"]
        budget = state["counts_array"][state["densify_iter"] + 1]
        grads = state["grad2d"] / state["count"]
        grads[grads.isnan()] = 0.0
        high = grads >= self.grad_threshold
        smax = torch.exp(params["scales"]).max(dim=1).values
        all_clones = high & (smax <= self.percent_dense * ext)
        all_splits = high & (smax > self.percent_dense * ext)
        tc, ts = int(all_clones.sum().item()), int(all_splits.sum().item())
        curr = len(params["means"])
        budget = min(budget, tc + ts + curr)
        cb = ((budget - curr) * tc) // (tc + ts) if tc + ts > 0 else 0
        sb = ((budget - curr) * ts) // (tc + ts) if tc + ts > 0 else 0
        # densify_and_clone_taming (multinomial on the GPU, as official)
        w = scores.clone()
        w[~all_clones] = 0
        sel = self._draw(w, cb)
        if sel is not None:
            m = torch.zeros(curr, dtype=torch.bool, device=w.device)
            m[sel] = True
            duplicate(params=params, optimizers=optimizers, state={}, mask=m)
        # densify_and_split_taming (padded importance on the CPU, as official)
        n1 = len(params["means"])
        w = scores.clone()
        w[~all_splits] = 0
        pad = torch.zeros(n1, dtype=torch.float32)
        pad[:w.shape[0]] = w.squeeze().cpu()
        sel = self._draw(pad, sb)
        if sel is not None:
            m = torch.zeros(n1, dtype=torch.bool, device=w.device)
            m[sel.to(w.device)] = True
            split(params=params, optimizers=optimizers, state={}, mask=m, revised_opacity=False)
        # pruning
        prune = torch.sigmoid(params["opacities"].flatten()) < self.min_opacity
        if it > self.reset_every:      # max_screen_size set; big_points_vs reads a zeroed max_radii2D
            prune |= torch.exp(params["scales"]).max(dim=1).values > 0.1 * ext
        remove_budget = int(0.5 * int(prune.sum().item()))
        if remove_budget and state["densify_iter"] < 27:
            n2 = len(params["means"])
            pad = torch.zeros(n2, dtype=torch.float32)
            pad[:scores.shape[0]] = (1 / (1e-6 + scores.squeeze())).cpu()
            sel = self._draw(pad, remove_budget)
            if sel is not None:
                m = torch.zeros(n2, dtype=torch.bool, device=prune.device)
                m[sel.to(prune.device)] = True
                final = prune & m
                if final.any():
                    remove(params=params, optimizers=optimizers, state={}, mask=final)

    def _zero_stats(self, state, n, dev):
        state["grad2d"] = torch.zeros(n, device=dev)
        state["count"] = torch.zeros(n, device=dev)

    @torch.no_grad()
    def step_pre_optimizer(self, params, optimizers, state, step, info):
        it = step + 1
        n = len(params["means"])
        dev = params["means"].device
        if state["counts_array"] is None:
            n_steps = (self.densify_until - self.densify_from) // self.densify_every
            state["counts_array"] = self._count_array(n, state["gaussian_budget"], n_steps)
        if state["grad2d"] is None or state["grad2d"].shape[0] != n:
            self._zero_stats(state, n, dev)
        changed = False
        if it < self.densify_until:
            g = info["means2d"].grad.clone()
            g[..., 0] *= info["width"] / 2.0 * info["n_cameras"]
            g[..., 1] *= info["height"] / 2.0 * info["n_cameras"]
            vis = (info["radii"] > 0.0).all(dim=-1)
            gs = torch.where(vis)[1]
            state["grad2d"].index_add_(0, gs, g[vis].norm(dim=-1))
            state["count"].index_add_(0, gs, torch.ones_like(gs, dtype=torch.float32))
            if it > self.densify_from and it % self.densify_every == 0:
                scores = self._score(params, state, info)
                self._densify(params, optimizers, state, it, scores)
                for p in params.values():      # densification_postfix re-creates every tensor:
                    p.grad = None              # this iteration's update is skipped, as official
                state["densify_iter"] += 1
                self._zero_stats(state, len(params["means"]), dev)
                changed = True
                torch.cuda.empty_cache()
            if it % self.reset_every == 0:
                reset_opa(params=params, optimizers=optimizers, state={}, value=0.01)
        if it >= self.ho_iteration:
            params["opacities"].grad = None          # opacities frozen (official modify_functions)
        # --sh_lower: the SH-rest optimiser steps every 16 iterations on the summed gradients;
        # a structure update creates new tensors and drops the gradients summed so far.
        if changed or state["sh_acc"] is None or state["sh_acc"].shape[0] != len(params["shN"]):
            state["sh_acc"] = torch.zeros_like(params["shN"])
        g = params["shN"].grad
        if g is not None:
            if it % self.sh_every == 0:
                params["shN"].grad = g + state["sh_acc"]
                state["sh_acc"].zero_()
            else:
                state["sh_acc"] += g
                params["shN"].grad = None


import torch.nn.functional as F  # noqa: E402
'''

OPS = [{"op": "replace", "file": _FILE, "start_line": 28, "end_line": 114, "content": _TAMING}]
