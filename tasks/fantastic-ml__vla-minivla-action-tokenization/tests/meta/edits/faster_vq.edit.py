"""FASTerVQ: a transformer-convolution residual-VQ action tokenizer (FASTer, ICLR 2026), with BAR decoding.

PROVENANCE
  method : Liu et al., "FASTer: Toward Efficient Autoregressive Vision Language Action Modeling
           via Neural Action Tokenization", arXiv:2512.04952 (v2), ICLR 2026. Sec. 3.1 (FASTerVQ),
           Sec. 3.2 (FASTerVLA: BAR), App. A.2 (training recipe), App. Tables 3-4 (mixtures, per-suite
           configuration), Table 7 (ablations).
  code   : NONE released (arXiv v2: "Our source code will be made public upon publication"; no
           repository on GitHub or the authors' pages, no Hugging Face model).
           This is a port from the paper; every choice the paper does not fix is listed below as
           OURS.
  what the paper fixes, and this port follows:
           * action patchifier (Sec. 3.1): time split uniformly into m groups of length h; action
             dimensions grouped by physical quantity and padded to the largest group d; patches
             (m*n) x (h*d). The per-suite table (App. Table 4) gives C_a = 7 latent columns for the
             7-DoF Franka of LIBERO, i.e. one column per action dimension, so here n = 7 groups of
             d = 1 (each dimension its own group).
           * TAAE (Sec. 3.1): a transformer encoder-decoder with convolutional downsampling
             (Transformer Action AutoEncoder, after Parker et al.'s TAAE speech codec): the encoder
             maps the patches to a latent z in R^{C_h x C_a} (vectors of d_z = 128, App. A.2), the
             decoder maps the quantised latent back; straight-through estimator.
           * RVQ (Sec. 3.1, Table 7c): N_c = 3 residual levels, codebook K = 4096 per level
             (Table 7b), latent dim 128, EMA codebook updates with dead-code re-initialisation,
             commitment cost beta = 0.25 (App. A.2).
           * loss (Eq. 1): ||a - a_hat||_1 + ||DCT(a) - DCT(a_hat)||_1 + beta * ||z - sg(z_q)||^2.
           * C_h (App. Table 4): 1 for 10-20-step chunks, 2 for 32-step chunks -> C_h = 1 at H = 8,
             2 at H = 32; tokens per chunk N = N_c * C_h * C_a = 21 / 42.
           * token order (Sec. 3.2, "decoding order"): codebook-major -- for each level, horizon
             0..C_h-1, each horizon step's C_a codes.
           * BAR (Sec. 3.2, Table 7 / Fig. 9): block size B = 7 (= C_a, the single-arm setting;
             "the block size matches the action-dimension code length" is best), i.e. J = 3 blocks
             at H = 8 and 6 at H = 32; block start = the block-start token replicated B times.
             Implemented by the harness's block_decoding hook (atok_runtime).
           * training (App. A.2): AdamW lr 1e-4, wd 0.1, betas (0.9, 0.95), cosine decay with 1000
             warm-up steps, grad-norm clip 1.0, bf16, batch 512, 300k steps.
           * data (App. Table 3, FASTer(S) "used for libero"): LIBERO (ratio 5.0) + BridgeData V2
             (ratio 1.0). Here LIBERO = the task's LIBERO-90 training chunks, Bridge = IPEC-COMMUNITY's
             LeRobot conversion of bridge_orig (OpenVLA-standardised actions), windows of the same H
             steps; sampling weight = ratio x frames (OpenVLA's balance_weights, which FASTer's
             OXE-style mixtures assume); actions in OpenVLA's BOUNDS_Q99 space per dataset (six
             deltas to [-1, 1], gripper absolute), the space the task's chunks are in.
  OURS (unspecified in the paper):
           * TAAE sizes: width 256, 8 heads, 4 transformer blocks in the encoder and 4 in the
             decoder (pre-LN, GELU MLP x4, learned dimension embedding + sinusoidal time-group
             embedding), patch length h = 4, a stride-2 temporal Conv1d per halving (one at H = 8,
             two at H = 32) and the mirrored ConvTranspose1d in the decoder: 6.9M (H = 8) / 7.4M (H = 32)
             parameters, the
             size the paper reports for its single-arm tokenizer (8M).
           * the "lightweight mixture mechanism" of the introduction is not described anywhere in
             the paper and is not implemented.
           * EMA decay 0.99, dead codes (EMA count < 2) re-initialised from the batch, codebooks
             initialised from the first batch (k-means style random pick).
           * gripper mapped {0, 1} -> {-1, 1} inside the codec (as the codec families of the task do).
  outside the tokenizer (FASTerVLA's policy components, not ported -- the task fixes the policy):
           the lightweight action expert and RoPE "spacing augmentation" of FASTerVLA, and its
           top-k sampling (the harness decodes greedily for every arm).
  pre-training and the image: the codec is pre-trained once per H on the mixture above (300k
           steps, one GPU; ``CustomActionTokenizer.pretrain``, run by scripts/pretrain_tokenizer.py
           on the corpus built) and the weights are baked into the image, sha256-pinned
           (MANIFEST.json); fit() loads them for the setting's H and memoises the training chunks'
           codes. Encoding runs in float64 (GPU memo == CPU path).

"""

_FILE = "minivla/taskkit/custom_action_tokenizer.py"

_CONTENT = '''\
import hashlib
import json
import math
import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from taskkit.atok_runtime import ActionChunkTokenizer, TokenizerSpec

PRETRAINED_DIR = os.environ.get("ATOK_PRETRAINED_DIR", "/data/atok/pretrained")


# =============================================================================
# TAAE: transformer action autoencoder with convolutional temporal down/upsampling
# =============================================================================

def _sincos(n, dim, device=None):
    pos = torch.arange(n, dtype=torch.float32, device=device)[:, None]
    div = torch.exp(torch.arange(0, dim, 2, dtype=torch.float32, device=device) * (-math.log(10000.0) / dim))
    pe = torch.zeros(n, dim, device=device)
    pe[:, 0::2] = torch.sin(pos * div)
    pe[:, 1::2] = torch.cos(pos * div)
    return pe


class Block(nn.Module):
    def __init__(self, dim, heads):
        super().__init__()
        self.n1 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.n2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(nn.Linear(dim, 4 * dim), nn.GELU(), nn.Linear(4 * dim, dim))

    def forward(self, x):
        h = self.n1(x)
        x = x + self.attn(h, h, h, need_weights=False)[0]
        return x + self.mlp(self.n2(x))


class TAAE(nn.Module):
    """(b, H, A) -> latent (b, C_h, A, d_z) -> (b, H, A). Tokens are (time group, dimension) patches."""

    def __init__(self, horizon, action_dim, c_h, patch=4, dim=256, heads=8, depth=4, d_z=128):
        super().__init__()
        assert horizon % patch == 0
        self.H, self.A, self.h, self.c_h = horizon, action_dim, patch, c_h
        self.m = horizon // patch
        n_down = int(round(math.log2(self.m / c_h)))
        assert self.m == c_h * 2 ** n_down, (self.m, c_h)
        self.n_down = n_down
        self.dim = dim
        self.in_proj = nn.Linear(patch, dim)
        self.dim_emb = nn.Parameter(torch.zeros(action_dim, dim))
        self.enc = nn.ModuleList([Block(dim, heads) for _ in range(depth)])
        self.down = nn.ModuleList([nn.Conv1d(dim, dim, 4, stride=2, padding=1) for _ in range(n_down)])
        self.enc_out = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, d_z))
        self.dec_in = nn.Linear(d_z, dim)
        self.up = nn.ModuleList([nn.ConvTranspose1d(dim, dim, 4, stride=2, padding=1) for _ in range(n_down)])
        self.dec = nn.ModuleList([Block(dim, heads) for _ in range(depth)])
        self.out = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, patch))
        nn.init.trunc_normal_(self.dim_emb, std=0.02)

    def _pos(self, m, device):
        return _sincos(m, self.dim, device)[:, None, :] + self.dim_emb[None]          # (m, A, dim)

    def _time_conv(self, x, convs):
        """x (b, m, A, dim): Conv1d over the time-group axis, per action dimension."""
        b, m, A, d = x.shape
        y = x.permute(0, 2, 3, 1).reshape(b * A, d, m)
        for c in convs:
            y = F.gelu(c(y))
        m2 = y.shape[-1]
        return y.reshape(b, A, d, m2).permute(0, 3, 1, 2)

    def encode(self, a):
        b = a.shape[0]
        p = a.reshape(b, self.m, self.h, self.A).permute(0, 1, 3, 2)                   # (b, m, A, h)
        x = self.in_proj(p) + self._pos(self.m, a.device)[None]
        x = x.reshape(b, self.m * self.A, self.dim)
        for blk in self.enc:
            x = blk(x)
        x = self._time_conv(x.reshape(b, self.m, self.A, self.dim), self.down)       # (b, c_h, A, dim)
        return self.enc_out(x)                                                         # (b, c_h, A, d_z)

    def decode(self, z):
        b = z.shape[0]
        x = self._time_conv(self.dec_in(z), self.up)                                   # (b, m, A, dim)
        x = x + self._pos(self.m, z.device)[None]
        x = x.reshape(b, self.m * self.A, self.dim)
        for blk in self.dec:
            x = blk(x)
        p = self.out(x).reshape(b, self.m, self.A, self.h)
        return p.permute(0, 1, 3, 2).reshape(b, self.H, self.A)


class EMACodebook(nn.Module):
    def __init__(self, k, d, decay=0.99, eps=1e-5, dead=2.0):
        super().__init__()
        self.k, self.d, self.decay, self.eps, self.dead = k, d, decay, eps, dead
        self.register_buffer("embed", torch.randn(k, d) * 0.01)
        self.register_buffer("embed_avg", self.embed.clone())
        self.register_buffer("cluster_size", torch.ones(k))
        self.register_buffer("initted", torch.zeros(()))

    def nearest(self, x):
        e = self.embed.to(x.dtype)
        dist = x.pow(2).sum(-1, keepdim=True) - 2 * x @ e.t() + e.pow(2).sum(-1)[None]
        return dist.argmin(-1)

    @torch.no_grad()
    def update(self, x, idx):
        if self.initted.item() == 0:
            sel = x[torch.randint(0, x.shape[0], (self.k,), device=x.device)]
            self.embed.copy_(sel)
            self.embed_avg.copy_(sel)
            self.cluster_size.fill_(1.0)
            self.initted.fill_(1.0)
            return
        onehot = F.one_hot(idx, self.k).type(x.dtype)
        self.cluster_size.mul_(self.decay).add_(onehot.sum(0), alpha=1 - self.decay)
        self.embed_avg.mul_(self.decay).add_(onehot.t() @ x, alpha=1 - self.decay)
        n = self.cluster_size.sum()
        size = (self.cluster_size + self.eps) / (n + self.k * self.eps) * n
        self.embed.copy_(self.embed_avg / size[:, None])
        dead = self.cluster_size < self.dead
        if dead.any():
            sel = x[torch.randint(0, x.shape[0], (int(dead.sum()),), device=x.device)]
            self.embed[dead] = sel
            self.embed_avg[dead] = sel
            self.cluster_size[dead] = 1.0


class RVQ(nn.Module):
    def __init__(self, levels=3, k=4096, d=128):
        super().__init__()
        self.books = nn.ModuleList([EMACodebook(k, d) for _ in range(levels)])

    def forward(self, z, train=False):
        """z (..., d) -> z_q (straight-through), indices (levels, ...), commitment loss."""
        flat = z.reshape(-1, z.shape[-1])
        r = flat.float()
        q_sum = torch.zeros_like(r)
        idxs = []
        for book in self.books:
            if train and book.initted.item() == 0:
                book.update(r.detach(), None)
            i = book.nearest(r.detach())
            q = book.embed[i]
            if train:
                book.update(r.detach(), i)
            q_sum = q_sum + q
            r = r - q
            idxs.append(i)
        commit = F.mse_loss(flat.float(), q_sum.detach())
        zq = flat + (q_sum - flat).detach()
        return zq.reshape(z.shape), torch.stack(idxs).reshape(len(self.books), *z.shape[:-1]), commit

    def lookup(self, idx):
        return sum(b.embed[idx[i]] for i, b in enumerate(self.books))


def _dct_matrix(n):
    k = torch.arange(n, dtype=torch.float64)[:, None]
    t = torch.arange(n, dtype=torch.float64)[None]
    m = torch.cos(math.pi / n * (t + 0.5) * k) * math.sqrt(2.0 / n)
    m[0] /= math.sqrt(2.0)
    return m.float()                     # orthonormal DCT-II along time


class FASTerVQ(nn.Module):
    def __init__(self, horizon, action_dim, c_h, levels=3, k=4096, d_z=128):
        super().__init__()
        self.taae = TAAE(horizon, action_dim, c_h, d_z=d_z)
        self.rvq = RVQ(levels, k, d_z)
        self.register_buffer("dct", _dct_matrix(horizon))

    def loss(self, a, beta=0.25):
        z = self.taae.encode(a)
        zq, _, commit = self.rvq(z, train=True)
        rec = self.taae.decode(zq)
        l1 = (rec - a).abs().mean()
        dct = (torch.einsum("kt,bta->bka", self.dct, rec.float() - a.float())).abs().mean()
        return l1 + dct + beta * commit, (l1.detach(), dct.detach(), commit.detach())


# =============================================================================
# corpus sampling (pre-training only)
# =============================================================================

def _bounds_q99(x, q01, q99):
    """OpenVLA BOUNDS_Q99 with the EEF_POS mask: six deltas to [-1, 1], gripper as is."""
    y = x.copy()
    y[..., :6] = np.clip(2 * (x[..., :6] - q01[:6]) / np.maximum(q99[:6] - q01[:6], 1e-8) - 1, -1, 1)
    return y


class _EpisodeWindows:
    """H-step windows from per-episode action arrays; past the end, zero deltas and the last gripper
    (the task's chunk padding, traj_transforms.py)."""

    def __init__(self, npz, H):
        d = np.load(npz, allow_pickle=False)
        self.acts = _bounds_q99(d["actions"].astype(np.float32), d["q01"], d["q99"])
        self.starts = d["ep_starts"].astype(np.int64)
        self.H = H
        lens = np.diff(self.starts)
        self.frame_ep = np.repeat(np.arange(len(lens)), lens)
        self.n = len(self.acts)

    def sample(self, rng, b):
        f = rng.integers(0, self.n, b)
        ep = self.frame_ep[f]
        end = self.starts[ep + 1]
        idx = f[:, None] + np.arange(self.H)[None]
        over = idx >= end[:, None]
        idx = np.minimum(idx, (end - 1)[:, None])
        w = self.acts[idx]
        w[..., :6] = np.where(over[..., None], 0.0, w[..., :6])
        return w


# =============================================================================
# the task's tokenizer
# =============================================================================

class CustomActionTokenizer(ActionChunkTokenizer):
    """FASTerVQ codes (N_c = 3 levels x C_h x 7), codebook-major, decoded block-wise (B = 7)."""

    PRETRAINED_NAME = "faster_vq_h{H}.pt"     # baked weights: PRETRAINED_DIR/<name>, sha256 in MANIFEST.json
    LEVELS, K, D_Z, B = 3, 4096, 128, 7
    # pre-training recipe (App. A.2 / Table 3)
    STEPS, BATCH, LR, WD, BETAS, WARMUP, CLIP, BETA = 300_000, 512, 1e-4, 0.1, (0.9, 0.95), 1000, 1.0, 0.25
    MIX = {"libero": 5.0, "bridge": 1.0}
    SEED = 0
    vocab_size_request = 4096

    def __init__(self, spec: TokenizerSpec) -> None:
        super().__init__(spec)
        self.c_h = 1 if spec.horizon <= 20 else 2
        self.L = self.LEVELS * self.c_h * spec.action_dim
        self.block_decoding = (self.L, self.B)
        assert self.L <= spec.token_budget
        self.model = None
        self.memo = None
        self.fit_log = {}

    def _build(self):
        return FASTerVQ(self.spec.horizon, self.spec.action_dim, self.c_h, self.LEVELS, self.K, self.D_Z)

    @staticmethod
    def _to_codec(x):
        x = np.array(x, dtype=np.float32, copy=True)
        x[..., -1] = x[..., -1] * 2.0 - 1.0
        return x

    @staticmethod
    def _from_codec(x):
        x = np.array(x, dtype=np.float64, copy=True)
        x[..., -1] = (x[..., -1] + 1.0) / 2.0
        return x

    # ------------------------------------------------------------ pre-training
    def pretrain(self, libero_chunks, corpus_dir, out_path, log=print, **_):
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        torch.manual_seed(self.SEED)
        rng = np.random.default_rng(self.SEED)
        H = self.spec.horizon
        bridge = _EpisodeWindows(os.path.join(corpus_dir, "ipec_bridge_orig.npz"), H)
        lib = np.ascontiguousarray(libero_chunks, dtype=np.float32)
        w = np.array([self.MIX["libero"] * len(lib), self.MIX["bridge"] * bridge.n], dtype=np.float64)
        w /= w.sum()
        model = self._build().to(dev).train()
        decay = [p for n, p in model.named_parameters() if p.dim() >= 2]
        other = [p for n, p in model.named_parameters() if p.dim() < 2]
        opt = torch.optim.AdamW([{"params": decay, "weight_decay": self.WD}, {"params": other, "weight_decay": 0.0}],
                                lr=self.LR, betas=self.BETAS)
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (s + 1) / self.WARMUP if s < self.WARMUP else
                                                  0.5 * (1 + math.cos(math.pi * (s - self.WARMUP) /
                                                                      max(1, self.STEPS - self.WARMUP))))
        t0, hist = time.time(), []
        for step in range(self.STEPS):
            nl = int(rng.binomial(self.BATCH, w[0]))
            parts = []
            if nl:
                parts.append(lib[rng.integers(0, len(lib), nl)])
            if self.BATCH - nl:
                parts.append(bridge.sample(rng, self.BATCH - nl))
            a = torch.from_numpy(self._to_codec(np.concatenate(parts))).to(dev)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(dev == "cuda")):
                loss, parts_l = model.loss(a, self.BETA)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), self.CLIP)
            opt.step()
            sched.step()
            if step % 1000 == 0 or step == self.STEPS - 1:
                rec = [float(v) for v in parts_l]
                hist.append((step, float(loss), *rec))
                log(f"[faster_vq pretrain H={H}] step {step} loss {float(loss):.5f} l1 {rec[0]:.5f} "
                    f"dct {rec[1]:.5f} commit {rec[2]:.5f} ({time.time() - t0:.0f}s)")
        state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
        torch.save({"state": state, "horizon": H, "c_h": self.c_h, "steps": self.STEPS, "history": hist,
                    "mix_weights": w.tolist(), "train_sec": time.time() - t0}, out_path)
        return out_path

    # ------------------------------------------------------------ fit = load the baked weights
    def _weights(self):
        name = self.PRETRAINED_NAME.format(H=self.spec.horizon)
        path = os.path.join(PRETRAINED_DIR, name)
        man = json.load(open(os.path.join(PRETRAINED_DIR, "MANIFEST.json")))
        h = hashlib.sha256(open(path, "rb").read()).hexdigest()
        if h != man[name]["sha256"]:
            raise RuntimeError(f"{path}: sha256 {h} != MANIFEST {man[name]['sha256']}")
        return torch.load(path, map_location="cpu")

    def fit(self, chunks: np.ndarray) -> None:
        ck = self._weights()
        model = self._build()
        model.load_state_dict(ck["state"])
        self.model = model.eval()
        self.fit_log = {k: ck[k] for k in ("steps", "train_sec", "mix_weights") if k in ck}
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        x = np.ascontiguousarray(chunks, dtype=np.float32)
        codes = np.concatenate([self._codes64(x[s:s + 8192], dev) for s in range(0, len(x), 8192)])
        self.memo = {hashlib.blake2b(c.tobytes(), digest_size=16).digest(): k.astype(np.int16)
                     for c, k in zip(x, codes)}
        self.model = model.to("cpu").eval()

    @torch.no_grad()
    def _codes64(self, x, dev="cpu"):
        m = self.model.double().to(dev)
        z = m.taae.encode(torch.from_numpy(self._to_codec(x)).double().to(dev))      # (b, c_h, A, d)
        r = z.reshape(-1, z.shape[-1])
        idx = []
        for book in m.rvq.books:
            e = book.embed.double()
            i = (r.pow(2).sum(-1, keepdim=True) - 2 * r @ e.t() + e.pow(2).sum(-1)[None]).argmin(-1)
            idx.append(i)
            r = r - e[i]
        b = x.shape[0]
        out = torch.stack(idx).reshape(self.LEVELS, b, self.c_h, self.spec.action_dim)   # level, b, h, a
        self.model.float()
        return out.permute(1, 0, 2, 3).reshape(b, -1).cpu().numpy()                    # codebook-major

    def __getstate__(self):
        return dict(self.__dict__)

    def encode(self, chunk: np.ndarray) -> np.ndarray:
        c = np.ascontiguousarray(chunk, dtype=np.float32).reshape(self.spec.horizon, self.spec.action_dim)
        hit = None if self.memo is None else self.memo.get(hashlib.blake2b(c.tobytes(), digest_size=16).digest())
        if hit is not None:
            return hit.astype(np.int64)
        return self._codes64(c[None])[0].astype(np.int64)

    def decode(self, codes: np.ndarray) -> np.ndarray:
        c = np.asarray(codes, dtype=np.int64).reshape(-1)
        H, A = self.spec.horizon, self.spec.action_dim
        if c.shape[0] != self.L or c.min() < 0 or c.max() >= self.K:
            return self._from_codec(np.zeros((H, A)))
        idx = torch.from_numpy(c.reshape(self.LEVELS, 1, self.c_h, A))
        with torch.inference_mode():
            zq = self.model.rvq.lookup(idx)                                              # (1, c_h, A, d)
            rec = self.model.taae.decode(zq.float())[0].numpy()
        return self._from_codec(rec)

    def allowed_codes(self, position: int, prefix: np.ndarray) -> np.ndarray:
        mask = np.zeros(self.vocab_size_request + 1, dtype=bool)
        if position < self.L:
            mask[: self.K] = True
        else:
            mask[-1] = True
        return mask
'''

OPS = [{"op": "replace", "file": _FILE, "start_line": 22, "end_line": 71, "content": _CONTENT}]
