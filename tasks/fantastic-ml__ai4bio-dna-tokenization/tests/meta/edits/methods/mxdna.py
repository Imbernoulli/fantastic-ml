import math

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from flash_attn import flash_attn_func, flash_attn_varlen_func
from flash_attn.bert_padding import pad_input, unpad_input
from torchvision.ops import deform_conv2d
from MotifMasking import motif_masking_fn  # MxDNA's C++ NMS, compiled at image build

# ---------------------------------------------------------------------------------------------
# MxDNA (Qiao et al., NeurIPS 2024): "Model decides how to tokenize". A learnt tokenization
# module sits inside the network: nucleotide-level transformer layers, then a conversion layer
# (a router scores, for every position, 10 convolution experts of kernel size 1..10; a greedy
# non-overlapping NMS picks the basic units; the chosen expert convolves each unit into one
# token; a deformable convolution mixes neighbouring units), the motif-level layers, and a
# cross-attention decoder from the nucleotide states to the motif states for masked-LM.
# Port of qiaoqiaoLF/MxDNA@ad3808d (branch full-model) ``modeling_mxdna.py``:
# MxDNAFlashAttention2 / MxDNAEncoderLayer (RoPE, LayerNorm pre-norm, SwiGLU FFN),
# MxDNAConvNet / MxDNAConvMoeBlock / MxDNADeforambleConvBlock / MxDNAConversionLayer,
# MxDNAFlashCrossAttention2 / MxDNADecoderLayer, the ESM LMHead, load_balancing_loss_func,
# ``MotifMaskingModule/vecmain.cpp`` (compiled unchanged), the [CLS]/[SEP]-wrapped 1-mer
# vocabulary; hyper-parameters from ``ckpt/config.json`` and the paper (Sec. 4.1 / App. A):
# conversion layer after 4 nucleotide layers, experts 1..10, deformable kernel 3, jitter 0.01,
# balancing loss 0.01, MLM 15% of nucleotides (80/10/10), LayerNorm eps 1e-5, rope theta 1e4.
# The motif-level transformer layers are replaced by the task's fixed backbone, which reads
# the selected tokens ([CLS], basic units, [SEP]) in order; width follows the backbone (256,
# 8 heads of 32 as upstream's head size, FFN 4x as upstream's 2048/512).
# ---------------------------------------------------------------------------------------------

H, HEADS, FFN, N_NUC_LAYERS = 256, 8, 1024, 4
EXPERT_KERNELS = list(range(1, 11))
DEFORM_K, JITTER, AUX_COEF, INIT_STD, LN_EPS, ROPE_THETA = 3, 0.01, 0.01, 0.02, 1e-5, 10000.0
PAD, UNK, CLS, SEP, MASK = 0, 1, 2, 3, 4  # 1mertokenizer/vocab.txt; then A T C G (N -> [UNK])


def find_closest_factor(N, M):
    closest, best = None, float("inf")
    for d in range(1, int(N ** 0.5) + 1):
        if N % d == 0:
            for f in (d, N // d):
                if abs(f - M) < best:
                    best, closest = abs(f - M), f
    return int(closest)


class Rotary(nn.Module):
    def __init__(self, dim, max_pos=4096, base=ROPE_THETA):
        super().__init__()
        inv = 1.0 / (base ** (torch.arange(0, dim, 2, dtype=torch.int64).float() / dim))
        t = torch.arange(max_pos).float()
        emb = torch.cat([torch.outer(t, inv)] * 2, dim=-1)
        self.register_buffer("cos", emb.cos(), persistent=False)
        self.register_buffer("sin", emb.sin(), persistent=False)

    def apply(self, x, pos):  # x (B, heads, L, hd), pos (B, L)
        c, s = self.cos[pos].unsqueeze(1).to(x.dtype), self.sin[pos].unsqueeze(1).to(x.dtype)
        x1, x2 = x[..., : x.shape[-1] // 2], x[..., x.shape[-1] // 2:]
        return x * c + torch.cat((-x2, x1), dim=-1) * s


class SwiGLU(nn.Module):  # MxDNAMLP
    def __init__(self):
        super().__init__()
        self.w1 = nn.Linear(H, FFN, bias=False)
        self.w2 = nn.Linear(FFN, H, bias=False)
        self.w3 = nn.Linear(H, FFN, bias=False)

    def forward(self, x):
        return self.w2(F.silu(self.w1(x)) * self.w3(x))


class SelfAttention(nn.Module):  # MxDNAFlashAttention2 on full (unpadded) nucleotide rows
    def __init__(self):
        super().__init__()
        self.q = nn.Linear(H, H, bias=False)
        self.k = nn.Linear(H, H, bias=False)
        self.v = nn.Linear(H, H, bias=False)
        self.o = nn.Linear(H, H, bias=False)
        self.rot = Rotary(H // HEADS)

    def forward(self, x, pos):
        B, L, _ = x.shape
        q = self.rot.apply(self.q(x).view(B, L, HEADS, -1).transpose(1, 2), pos).transpose(1, 2)
        k = self.rot.apply(self.k(x).view(B, L, HEADS, -1).transpose(1, 2), pos).transpose(1, 2)
        v = self.v(x).view(B, L, HEADS, -1)
        dt = torch.bfloat16
        o = flash_attn_func(q.to(dt), k.to(dt), v.to(dt), 0.0, causal=False)
        return self.o(o.reshape(B, L, H).to(x.dtype))


class EncoderLayer(nn.Module):
    def __init__(self):
        super().__init__()
        self.attn, self.ffn = SelfAttention(), SwiGLU()
        self.ln1, self.ln2 = nn.LayerNorm(H, eps=LN_EPS), nn.LayerNorm(H, eps=LN_EPS)

    def forward(self, x, pos):
        x = x + self.attn(self.ln1(x), pos)
        return x + self.ffn(self.ln2(x))


class ConvNet(nn.Module):  # MxDNAConvNet
    def __init__(self, k):
        super().__init__()
        self.pre = nn.Linear(H, 2 * H, bias=False)
        self.dw = nn.Conv1d(H, H, k, groups=find_closest_factor(H, k), stride=k, bias=False)
        nn.init.trunc_normal_(self.dw.weight, mean=0.0, std=INIT_STD)
        self.norm = nn.LayerNorm(H, eps=1e-6)
        self.post = nn.Linear(H, H, bias=False)

    def forward(self, x):  # (n, H) units laid out contiguously, one unit = k rows
        x = F.glu(self.pre(x), dim=-1).transpose(0, 1).unsqueeze(0)
        x = self.dw(x).squeeze(0).transpose(0, 1)
        return self.post(F.silu(self.norm(x)))


class ConversionLayer(nn.Module):  # MxDNAConversionLayer (num_motif_groups = 1)
    def __init__(self):
        super().__init__()
        self.ln = nn.LayerNorm(H, eps=LN_EPS)
        self.gate = nn.Linear(H, len(EXPERT_KERNELS), bias=False)
        self.experts = nn.ModuleList([ConvNet(k) for k in EXPERT_KERNELS])
        self.kernels = np.array(EXPERT_KERNELS, dtype=np.int32)
        # MxDNADeforambleConvBlock
        self.dln = nn.LayerNorm(H, eps=LN_EPS)
        self.offset_conv = nn.Conv1d(H, DEFORM_K, DEFORM_K, padding=DEFORM_K // 2, bias=True)
        self.modulator_conv = nn.Conv1d(H, DEFORM_K, DEFORM_K, padding=DEFORM_K // 2, bias=True)
        for m in (self.offset_conv, self.modulator_conv):
            nn.init.constant_(m.weight, 0.0)
            nn.init.constant_(m.bias, 0.0)
        self.regular_conv = nn.Conv2d(H, H, (DEFORM_K, 1), padding=(DEFORM_K // 2, 0), bias=False)
        nn.init.trunc_normal_(self.regular_conv.weight, mean=0.0, std=INIT_STD)

    def forward(self, x, special):
        """x (B, L, H) nucleotide states incl. [CLS]/[SEP]; special (B, L) long.
        Returns (B, L, H) with unit tokens at their centre positions, the token mask, router
        logits and the centre expert map (-1 elsewhere)."""
        B, L, _ = x.shape
        residual = x
        h = self.ln(x)
        hg = h * torch.empty_like(h).uniform_(1 - JITTER, 1 + JITTER) if self.training else h
        logits = self.gate(hg * (1 - special)[:, :, None].to(hg.dtype))
        att = np.ones((B, L), dtype=np.int32)
        centre_np, all_np = motif_masking_fn(logits.detach().float().cpu().numpy(), self.kernels, att)
        centre = torch.from_numpy(np.asarray(centre_np)).to(x.device).long()
        allm = torch.from_numpy(np.asarray(all_np)).to(x.device).long()
        weights = F.softmax(logits, dim=-1)
        out = torch.zeros_like(h)
        for e, expert in enumerate(self.experts):
            sel = allm == e
            if not bool(sel.any()):
                continue
            units = expert(h[sel])                        # one output per covered unit
            cen = centre[sel] == e                         # unit centres, in the same order
            buf = torch.zeros(int(sel.sum()), H, device=x.device, dtype=units.dtype)
            buf[cen] = units
            full = torch.zeros(B, L, H, device=x.device, dtype=units.dtype)
            full[sel] = buf
            out = out + full * weights[:, :, e:e + 1]
        x = residual + out
        keep = (special + (centre != -1).long()) != 0      # tokens: specials + unit centres
        # deformable convolution over the token positions
        r = x
        y = self.dln(x).transpose(1, 2)
        off = self.offset_conv(y)
        mod = 2 * torch.sigmoid(self.modulator_conv(y))
        offset = torch.stack((off, torch.zeros_like(off)), dim=2).reshape(B, 2 * DEFORM_K, L).unsqueeze(-1)
        masked = (y * (1 - special)[:, None, :] * keep[:, None, :]).unsqueeze(-1)
        z = deform_conv2d(masked.float(), offset.float(), self.regular_conv.weight.float(), None,
                          padding=(DEFORM_K // 2, 0), mask=mod.unsqueeze(-1).float())
        x = z.squeeze(-1).transpose(1, 2).to(r.dtype) + r
        return x, keep, logits, centre


class CrossAttention(nn.Module):  # MxDNAFlashCrossAttention2 (all queries valid)
    def __init__(self):
        super().__init__()
        self.q = nn.Linear(H, H, bias=False)
        self.k = nn.Linear(H, H, bias=False)
        self.v = nn.Linear(H, H, bias=False)
        self.o = nn.Linear(H, H, bias=False)
        self.rot = Rotary(H // HEADS)

    def forward(self, xq, xkv, kv_mask, pos):
        B, L, _ = xq.shape
        hd = H // HEADS
        q = self.rot.apply(self.q(xq).view(B, L, HEADS, hd).transpose(1, 2), pos).transpose(1, 2)
        k = self.rot.apply(self.k(xkv).view(B, L, HEADS, hd).transpose(1, 2), pos).transpose(1, 2)
        v = self.v(xkv).view(B, L, HEADS, hd)
        dt = torch.bfloat16
        k_un, idx_k, cu_k, max_k = unpad_input(k.to(dt), kv_mask)[:4]
        v_un = unpad_input(v.to(dt), kv_mask)[0]
        q_un = q.to(dt).reshape(B * L, HEADS, hd)
        cu_q = torch.arange(0, (B + 1) * L, L, device=xq.device, dtype=torch.int32)
        o = flash_attn_varlen_func(q_un, k_un, v_un, cu_seqlens_q=cu_q, cu_seqlens_k=cu_k,
                                   max_seqlen_q=L, max_seqlen_k=max_k, dropout_p=0.0, causal=False)
        return self.o(o.reshape(B, L, H).to(xq.dtype))


class Tokenizer(nn.Module):
    def __init__(self, d_model: int):
        super().__init__()
        assert d_model == H
        self.embed = nn.Embedding(9, H, padding_idx=PAD)
        self.nuc_layers = nn.ModuleList([EncoderLayer() for _ in range(N_NUC_LAYERS)])
        self.conversion = ConversionLayer()
        self.dec_ln1, self.dec_ln2 = nn.LayerNorm(H, eps=LN_EPS), nn.LayerNorm(H, eps=LN_EPS)
        self.cross, self.dec_ffn = CrossAttention(), SwiGLU()
        self.norm = nn.LayerNorm(H, eps=LN_EPS)
        self.motif_norm = nn.LayerNorm(H, eps=LN_EPS)  # MxDNAModel.norm after the motif layers
        # ESM LMHead
        self.lm_dense = nn.Linear(H, H)
        self.lm_ln = nn.LayerNorm(H, eps=LN_EPS)
        self.lm_decoder = nn.Linear(H, 9, bias=False)
        self.lm_bias = nn.Parameter(torch.zeros(9))
        self.mlm_probability = 0.15
        self._init()

    def _init(self):  # MxDNAPreTrainedModel._init_weights (the convs keep their own inits)
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight, mean=0.0, std=INIT_STD)
                if m.bias is not None:
                    m.bias.data.zero_()
            elif isinstance(m, nn.Embedding):
                nn.init.trunc_normal_(m.weight, mean=0.0, std=INIT_STD)
                m.weight.data[PAD].zero_()
            elif isinstance(m, nn.LayerNorm):
                m.bias.data.zero_()
                m.weight.data.fill_(1.0)

    def fit(self, corpus) -> None:
        return None

    def cpu_encode(self, nuc, lengths):
        return {}

    def _ids(self, nuc):  # codes A0 C1 G2 T3 N4 -> vocab A5 C7 G8 T6, N [UNK]; wrap [CLS] ... [SEP]
        lut = torch.tensor([5, 7, 8, 6, UNK], device=nuc.device, dtype=nuc.dtype)
        ids = lut[nuc]
        B = ids.shape[0]
        c = torch.full((B, 1), CLS, device=ids.device, dtype=ids.dtype)
        s = torch.full((B, 1), SEP, device=ids.device, dtype=ids.dtype)
        return torch.cat([c, ids, s], dim=1)

    def _forward(self, ids, backbone):
        B, L = ids.shape
        pos = torch.arange(L, device=ids.device)[None, :].expand(B, L)
        special = ((ids == CLS) | (ids == SEP) | (ids == PAD)).long()
        x = self.embed(ids)
        for layer in self.nuc_layers:
            x = layer(x, pos)
        nuc_states = x
        m, keep, logits, centre = self.conversion(x, special)
        # motif level: the fixed backbone over the selected tokens, in order
        n_tok = keep.sum(1)
        T = int(n_tok.max())
        order = torch.argsort((~keep).long() * L + torch.arange(L, device=ids.device)[None, :], dim=1)[:, :T]
        toks = torch.gather(m, 1, order[:, :, None].expand(-1, -1, H))
        z = self.motif_norm(backbone(toks, n_tok))
        motif = torch.zeros_like(m)
        valid = torch.arange(T, device=ids.device)[None, :] < n_tok[:, None]
        motif.scatter_(1, order[:, :, None].expand(-1, -1, H), torch.where(valid[:, :, None], z.to(m.dtype), 0))
        # decoder: nucleotides attend to the motif tokens
        q = nuc_states
        h = q + self.cross(self.dec_ln1(q), self.dec_ln1(motif), keep, pos)
        h = h + self.dec_ffn(self.dec_ln2(h))
        h = self.norm(h)
        # load_balancing_loss_func over the unit centres
        cm = centre != -1
        w = F.softmax(logits.float(), dim=-1)[cm]
        frac_tok = F.one_hot(centre[cm], num_classes=len(EXPERT_KERNELS)).float().mean(0)
        aux = torch.mean(w.mean(0) * frac_tok) * len(EXPERT_KERNELS) ** 2
        stats = {"aux": aux.detach(), "tok_frac": n_tok.float().mean() / L}
        return h, aux, stats

    def _lm(self, h):
        x = self.lm_dense(h)
        x = x * 0.5 * (1.0 + torch.erf(x / math.sqrt(2.0)))
        return self.lm_decoder(self.lm_ln(x)) + self.lm_bias

    def pretrain_loss(self, nuc, extra, backbone):
        ids = self._ids(nuc)
        body = torch.zeros_like(ids, dtype=torch.bool)
        body[:, 1:-1] = True
        masked = (torch.rand(ids.shape, device=ids.device) < self.mlm_probability) & body
        target = ids.masked_fill(~masked, -100)
        inp = ids.clone()
        replaced = (torch.rand(ids.shape, device=ids.device) < 0.8) & masked
        inp[replaced] = MASK
        rand = (torch.rand(ids.shape, device=ids.device) < 0.5) & masked & ~replaced
        inp[rand] = torch.randint(9, ids.shape, device=ids.device)[rand]
        h, aux, stats = self._forward(inp, backbone)
        sel = target != -100
        mlm = F.cross_entropy(self._lm(h[sel]).float(), target[sel])
        stats["mlm"] = mlm.detach()
        return mlm + AUX_COEF * aux, stats

    def nucleotide_states(self, nuc, extra, backbone):
        h, _, _ = self._forward(self._ids(nuc), backbone)
        return h[:, 1:-1]
