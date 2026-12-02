"""Baseline `perceptualgs`: Perceptual-GS -- Scene-adaptive Perceptual Densification
for Gaussian Splatting (Zhou & Ni, ICML 2025, arXiv:2506.12400).

Port of the official implementation, eezkni/Perceptual-GS@67ad193d (`train.py`
L58-262 with its defaults, `scene/gaussian_model.py` densify_and_clone /
densify_and_split / densify_and_prune / reinitial_pts, `preprocess.py`
perceptual_sensitivity_extraction, `arguments/__init__.py`):

* a learnable per-Gaussian sensitivity s = sigmoid(raw), initialised at 0.1, with
  its own Adam (lr 0.05), carried through clone / split / prune; until iteration
  15000 the training loss is 0.9 x photometric + 0.1 x BCE(1 - r, M), where r is
  the render of the colour (1 - s) (black background) and M the view's
  perceptual-sensitivity map: grey levels with gamma 1.5, Sobel magnitude > 0.05,
  5x5 average pooling (stride 5) upsampled nearest, > 0.3, computed on the
  original-resolution image (``state["train_views"].full_res_image``) and stored
  / resized to the training resolution as the official pipeline does (8-bit map,
  PIL resize with its default filter);
* at every iteration >= 1000 that is a multiple of 1000 (high-sensitivity
  densification) or 1500 (medium), before densifying: an optimizer step, then the
  per-Gaussian maximum over all training views of its blending-weight sum
  (`trans`, `render_imp` accum_weights; here `state["render_stats"]`);
  high-sensitivity Gaussians (s >= 0.9) with trans > 25 are cloned / split
  (split only, if the scene is edge-dominated), medium ones (0.3 < s < 0.9) with
  trans > 10 are split;
* 3DGS clone / split (gradient >= 2e-4, percent_dense 0.01) every 100 iterations
  in (500, 15000), clones with opacity decline a -> a^1.2 / (1 + sqrt(1 - a^1.2))
  applied to the parent before copying; prune opacity < 0.005 (after iteration
  3000 also max scale > 0.1 x extent);
* scene adaptation at iteration 600: `sparse` if > 55% of the largest-quartile
  Gaussians have medium sensitivity, `split_only` if > 85% of pixels have
  non-zero sensitivity on average over the training views; a sparse scene skips
  the opacity reset (every 3000 otherwise) and gets Mini-Splatting's depth
  reinitialisation at iterations 5000 and 10000 (3.5M points sampled from the
  max-weight depth of every view) and reinitial_pts at 15000; SH degree rises
  every 1000 iterations (degree = iteration // 1000, capped at 3).

The structure updates run where the official loop runs them: after the backward
pass and before the optimizer step (`step_pre_optimizer`), at the official
iteration numbers (iteration = step + 1).

PROVENANCE -- faithful to the official code except:
  1. sizing to the task's Gaussian budget on the sparse path: the depth
     reinitialisation samples min(3.5M, budget) points and densification runs
     only while the count is below the budget (Mini-Splatting's num_max guard);
  2. renderer: the task's gsplat rasteriser (alpha clamp 0.999) for the RGB,
     sensitivity and statistics renders; the BCE input is clamped to [0, 1]
     against float round-off, and the declined opacity's inverse sigmoid is kept
     finite (an opacity of exactly 1.0 in float32 gives +inf in the official
     code, which this task's evaluator rejects as a non-finite model); 3-NN distances for reinitialisation are exact
     (scikit-learn k-d tree) instead of simple-knn's box search;
  3. the unused per-Gaussian `alpha` attribute (only trained for datasets with
     ground-truth masks) is not created.
"""

_FILE = "gsplat/custom_strategy.py"

_PGS = '''@dataclass
class CustomStrategy(Strategy):
    """Perceptual-GS (Zhou & Ni, ICML 2025): a learnable per-Gaussian perceptual
    sensitivity, trained against edge-based sensitivity maps, drives extra
    densification of sensitive Gaussians that cover many pixels; scene-adaptive
    (split-only / sparse-scene depth reinitialisation)."""

    init_opa: float = 0.1
    init_scale: float = 1.0
    opacity_reg: float = 0.0
    scale_reg: float = 0.0

    grow_grad2d: float = 0.0002
    percent_dense: float = 0.01
    prune_opa: float = 0.005
    prune_scale3d: float = 0.1
    densify_from: int = 500
    densify_until: int = 15_000
    densify_every: int = 100
    reset_every: int = 3000
    sensitivity_lr: float = 0.05
    lambda_bce: float = 0.1
    hd_interval: int = 1000
    md_interval: int = 1500
    threshold_high: float = 0.9
    threshold_low: float = 0.3
    complex_transaction: float = 25.0
    mix_transaction: float = 10.0
    od_factor: float = 1.2
    reinit_every: int = 5000
    num_depth: int = 3_500_000

    def initialize_state(self, scene_scale: float = 1.0) -> Dict[str, Any]:
        return {"grad2d": None, "count": None, "trans": None, "sparse": False, "split_only": False,
                "scene_scale": scene_scale}

    def check_sanity(self, params, optimizers):
        super().check_sanity(params, optimizers)
        for key in ["means", "scales", "quats", "opacities", "sh0", "shN"]:
            assert key in params, f"{key} is required in params but missing."

    def sh_degree(self, step):
        return min((step + 1) // 1000, 3)       # oneupSHdegree at the start of every 1000th iteration

    # ---- perceptual sensitivity -------------------------------------------------
    @staticmethod
    def _sens_map(img_u8):
        # preprocess.py perceptual_sensitivity_extraction on the grey (PIL "L") image
        # with gamma 1.5 (load_image_L)
        x = img_u8.to(torch.int64)
        L = (x[..., 0] * 19595 + x[..., 1] * 38470 + x[..., 2] * 7471 + 32768) >> 16
        lut = torch.round(255.0 * (torch.arange(256, device=x.device, dtype=torch.float64) / 255.0) ** (1 / 1.5))
        g = (lut[L] / 255.0).float()[None, None]
        kx = torch.tensor([[-1.0, 0, 1], [-2, 0, 2], [-1, 0, 1]], device=g.device)[None, None]
        ky = torch.tensor([[-1.0, -2, -1], [0, 0, 0], [1, 2, 1]], device=g.device)[None, None]
        e = torch.sqrt(F.conv2d(g, kx, padding=1) ** 2 + F.conv2d(g, ky, padding=1) ** 2)
        e = (e > 0.05).float()
        p = F.interpolate(F.avg_pool2d(e, kernel_size=5), size=e.shape[2:], mode="nearest")
        return (p > 0.3).float()[0, 0]

    def _ensure_sensitivity(self, params, optimizers):
        n = len(params["means"])
        if "sensitivity" not in params:
            p = torch.nn.Parameter(torch.logit(torch.full((n, 1), 0.1, device=params["means"].device)))
            params["sensitivity"] = p
            optimizers["sensitivity"] = torch.optim.Adam(
                [{"params": [p], "lr": self.sensitivity_lr, "name": "sensitivity"}],
                eps=1e-15, betas=(0.9, 0.999), fused=True)

    def step_pre_backward(self, params, optimizers, state, step, info):
        self._ensure_sensitivity(params, optimizers)
        info["means2d"].retain_grad()

    @torch.no_grad()
    def _targets(self, state):
        # the official pipeline: preprocess.py writes each map of the ORIGINAL-resolution image
        # (images/) as an 8-bit PNG; loadCam PIL-resizes it to the training image size
        # (PILtoTorch: Image.resize with PIL's default filter, / 255)
        if state.get("sens_targets") is None:
            import numpy as np
            from PIL import Image
            views = state["train_views"]
            dev = "cuda"
            out = []
            for i in range(len(views)):
                H, W = views[i]["image"].shape[:2]
                m = self._sens_map(views.full_res_image(i).to(dev))
                m8 = Image.fromarray((m * 255).clamp(0, 255).byte().cpu().numpy(), mode="L")
                if m8.size != (W, H):
                    m8 = m8.resize((W, H))
                out.append(torch.from_numpy(np.array(m8)))
            state["sens_targets"] = out
        return state["sens_targets"]

    def training_loss(self, base_loss, params, state, step, info, renders, alphas, pixels, camtoworld, K):
        if step + 1 > self.densify_until:
            return base_loss
        H, W = pixels.shape[1:3]
        s = torch.sigmoid(params["sensitivity"])
        r, _, _ = state["render"](params, camtoworld, K, W, H, info["sh_degree"], colors=(1 - s).repeat(1, 3))
        r = r[0, ..., 0]
        gt = self._targets(state)[info["view_index"]].to(r.device).float() / 255.0
        bce = F.binary_cross_entropy((1 - r).clamp(0.0, 1.0), gt)
        return (1.0 - self.lambda_bce) * base_loss + self.lambda_bce * bce

    # ---- structure updates ------------------------------------------------------
    def _reset_stats(self, state, n, dev):
        state["grad2d"] = torch.zeros(n, device=dev)
        state["count"] = torch.zeros(n, device=dev)

    @torch.no_grad()
    def step_pre_optimizer(self, params, optimizers, state, step, info):
        it = step + 1
        n = len(params["means"])
        dev = params["means"].device
        if state["trans"] is None or state["trans"].shape[0] != n:
            state["trans"] = torch.zeros(n, device=dev)
        if it <= self.densify_until and (it % self.hd_interval == 0 or it % self.md_interval == 0):
            for opt in optimizers.values():
                opt.step()
                opt.zero_grad(set_to_none=True)
            views = state["train_views"]
            for i in range(len(views)):
                v = views[i]
                c2w = v["camtoworld"].to(dev).float()[None]
                Kv = v["K"].to(dev).float()[None]
                H, W = v["image"].shape[:2]
                _, _, rinfo = state["render"](params, c2w, Kv, W, H, info["sh_degree"])
                state["trans"] = torch.maximum(state["trans"], state["render_stats"](rinfo)["weight_sum"][0])
        if it == 600:
            self._adapt(params, state)
        if it < self.densify_until:
            if state["count"] is None or state["count"].shape[0] != n:
                self._reset_stats(state, n, dev)
            grads = info["means2d"].grad.clone()
            grads[..., 0] *= info["width"] / 2.0 * info["n_cameras"]
            grads[..., 1] *= info["height"] / 2.0 * info["n_cameras"]
            sel = (info["radii"] > 0.0).all(dim=-1)
            gs = torch.where(sel)[1]
            state["grad2d"].index_add_(0, gs, grads[sel].norm(dim=-1))
            state["count"].index_add_(0, gs, torch.ones_like(gs, dtype=torch.float32))
            if it > self.densify_from and it % self.densify_every == 0:
                if not (state["sparse"] and it % self.reinit_every == 0):
                    if not state["sparse"] or n < state["gaussian_budget"]:
                        self._densify(params, optimizers, state, it)
                    self._prune(params, optimizers, state, it)
                    if it % self.hd_interval == 0 or it % self.md_interval == 0:
                        state["trans"].zero_()
                    self._reset_stats(state, len(params["means"]), dev)
                    torch.cuda.empty_cache()
            if state["sparse"] and it % self.reinit_every == 0:
                pts, rgb = self._depth_points(params, state, info)
                self._reinit(params, optimizers, pts, rgb, state)
                self._reset_stats(state, len(params["means"]), dev)
                torch.cuda.empty_cache()
            if not state["sparse"] and it % self.reset_every == 0:
                reset_opa(params=params, optimizers=optimizers, state={}, value=self.prune_opa * 2.0)
        if state["sparse"] and it == self.densify_until:
            rgb = params["sh0"][:, 0, :] * 0.28209479177387814 + 0.5
            self._reinit(params, optimizers, params["means"].detach().clone(), rgb.detach().clone(), state)
            torch.cuda.empty_cache()

    def step_post_backward(self, params, optimizers, state, step, info, packed=False):
        pass   # the structure updates run in step_pre_optimizer, as in the official loop

    @torch.no_grad()
    def _adapt(self, params, state):
        scale = torch.exp(params["scales"]).max(dim=1).values
        k = int(scale.numel() * 0.25)
        thr = torch.topk(scale, k, largest=True).values.min()
        masked = torch.sigmoid(params["sensitivity"]).reshape(-1) * (scale >= thr)
        mix = ((masked > self.threshold_low) & (masked < self.threshold_high)).count_nonzero()
        state["sparse"] = bool(mix / masked.count_nonzero() > 0.55)
        views = state["train_views"]
        dev = params["means"].device
        avg = 0.0
        for m in self._targets(state):
            m = m.to(dev).float() / 255.0
            avg += float((m > 0).sum() / (m <= 1).sum())
        state["split_only"] = avg / len(views) > 0.85
        print(f"PERCEPTUALGS: sparse={state['sparse']} split_only={state['split_only']}", flush=True)

    @torch.no_grad()
    def _densify(self, params, optimizers, state, it):
        grads = state["grad2d"] / state["count"]
        grads[grads.isnan()] = 0.0
        ext = state["scene_scale"]
        n = len(params["means"])
        high = grads >= self.grow_grad2d
        small = torch.exp(params["scales"]).max(dim=-1).values <= self.percent_dense * ext
        sens = torch.sigmoid(params["sensitivity"]).reshape(-1)
        trans = state["trans"]
        hd = it >= 1000 and it % self.hd_interval == 0
        md = it >= 1000 and it % self.md_interval == 0
        # densify_and_clone
        clone = high & small
        if hd and not state["split_only"]:
            clone |= (sens >= self.threshold_high) & (trans > self.complex_transaction) & small
        a = torch.sigmoid(params["opacities"].data[clone])
        af = a ** self.od_factor
        # inverse_sigmoid of the declined opacity; for a == 1.0 in float32 the official
        # value is +inf (harmless to its renderer, rejected as a non-finite model here),
        # so the argument is kept below 1 (the same render: sigmoid(16.1) = 1 - 1e-7)
        params["opacities"].data[clone] = torch.logit((af / (1 + torch.sqrt(1 - af))).clamp(max=1 - 1e-7))
        k = int(clone.sum().item())
        if k > 0:
            duplicate(params=params, optimizers=optimizers, state={}, mask=clone)
            trans = torch.cat([trans, torch.zeros(k, device=trans.device)])
            grads = torch.cat([grads, torch.zeros(k, device=grads.device)])
        # densify_and_split (on the post-clone arrays; clones carry zero gradient / trans)
        big = torch.exp(params["scales"]).max(dim=-1).values > self.percent_dense * ext
        sens = torch.sigmoid(params["sensitivity"]).reshape(-1)
        sp = (grads >= self.grow_grad2d) & big
        if hd:
            ct = (sens >= self.threshold_high) & (trans > self.complex_transaction)
            sp |= ct if state["split_only"] else (ct & big)
        if md:
            sp |= (sens > self.threshold_low) & (sens < self.threshold_high) & (trans > self.mix_transaction)
        if sp.any():
            m = int(sp.sum().item())
            split(params=params, optimizers=optimizers, state={}, mask=sp, revised_opacity=False)
            trans = torch.cat([trans[~sp], torch.zeros(2 * m, device=trans.device)])
        state["trans"] = trans

    @torch.no_grad()
    def _prune(self, params, optimizers, state, it):
        is_prune = torch.sigmoid(params["opacities"].flatten()) < self.prune_opa
        if it > self.reset_every:
            is_prune |= torch.exp(params["scales"]).max(dim=-1).values > self.prune_scale3d * state["scene_scale"]
        if is_prune.any():
            remove(params=params, optimizers=optimizers, state={}, mask=is_prune)
            state["trans"] = state["trans"][~is_prune]

    @torch.no_grad()
    def _depth_points(self, params, state, info):
        # Mini-Splatting render_depth over every training view (as in ms_d)
        views = state["train_views"]
        dev = params["means"].device
        nv = len(views)
        num_depth = min(self.num_depth, state["gaussian_budget"])
        q = F.normalize(params["quats"], dim=-1)
        r, x, y, z = q.unbind(-1)
        R = torch.stack([
            1 - 2 * (y * y + z * z), 2 * (x * y - r * z), 2 * (x * z + r * y),
            2 * (x * y + r * z), 1 - 2 * (x * x + z * z), 2 * (y * z - r * x),
            2 * (x * z - r * y), 2 * (y * z + r * x), 1 - 2 * (x * x + y * y),
        ], dim=-1).reshape(-1, 3, 3)
        s3 = torch.exp(params["scales"]) * 3.0
        pts, cols = [], []
        for i in range(nv):
            v = views[i]
            c2w = v["camtoworld"].to(dev).float()[None]
            K = v["K"].to(dev).float()[None]
            img = v["image"].to(dev).float() / 255.0
            H, W = img.shape[:2]
            _, _, rinfo = state["render"](params, c2w, K, W, H, info["sh_degree"])
            st = state["render_stats"](rinfo)
            prob = (1.0 - st["transmittance"][0]).reshape(-1).clamp_min(0)
            k = int(H * W * (1.0 / (H * W * nv / num_depth)))
            if prob.sum() <= 0 or k <= 0:
                continue
            idx = torch.unique(torch.multinomial(prob / prob.sum(), k, replacement=True))
            g = st["max_id"][0].reshape(-1)[idx]
            ok = g >= 0
            idx, g = idx[ok], g[ok]
            u = (idx % W).float() + 0.5
            vv = (idx // W).float() + 0.5
            d_cam = torch.stack([(u - K[0, 0, 2]) / K[0, 0, 0], (vv - K[0, 1, 2]) / K[0, 1, 1],
                                 torch.ones_like(u)], -1)
            d = F.normalize(d_cam @ c2w[0, :3, :3].T, dim=-1)
            o = c2w[0, :3, 3].expand_as(d)
            Rt = R[g].transpose(1, 2)
            ro = (Rt @ (o - params["means"][g])[..., None])[..., 0] / s3[g]
            rd = (Rt @ d[..., None])[..., 0] / s3[g]
            a = (rd * rd).sum(-1)
            b = 2 * (rd * ro).sum(-1)
            t = -b / (2 * a)
            pts.append(o + t[:, None] * d)
            cols.append(img.reshape(-1, 3)[idx])
        return torch.cat(pts), torch.cat(cols)

    @torch.no_grad()
    def _reinit(self, params, optimizers, pts, rgb, state):
        # reinitial_pts + training_setup (sensitivity back to 0.1, trans to 0)
        from sklearn.neighbors import NearestNeighbors
        n = pts.shape[0]
        dev = pts.device
        p = pts.detach().cpu().numpy()
        dist, _ = NearestNeighbors(n_neighbors=4).fit(p).kneighbors(p)
        d2 = torch.from_numpy((dist[:, 1:] ** 2).mean(1)).float().to(dev).clamp_min(1e-7)
        new = {
            "means": pts.float(),
            "scales": torch.log(torch.sqrt(d2))[:, None].repeat(1, 3),
            "quats": torch.tensor([1.0, 0.0, 0.0, 0.0], device=dev).repeat(n, 1),
            "opacities": torch.logit(torch.full((n,), 0.1, device=dev)),
            "sh0": ((rgb.float() - 0.5) / 0.28209479177387814)[:, None, :],
            "shN": torch.zeros((n,) + tuple(params["shN"].shape[1:]), device=dev),
            "sensitivity": torch.logit(torch.full((n, 1), 0.1, device=dev)),
        }
        for key, val in new.items():
            opt = optimizers[key]
            old = opt.param_groups[0]["params"][0]
            opt.state.pop(old, None)
            p_new = torch.nn.Parameter(val.contiguous())
            opt.param_groups[0]["params"] = [p_new]
            params[key] = p_new
        state["trans"] = torch.zeros(n, device=dev)


import torch.nn.functional as F  # noqa: E402
'''

OPS = [{"op": "replace", "file": _FILE, "start_line": 28, "end_line": 114, "content": _PGS}]
