"""Fbt.
Wang et al., "Full-bandwidth Transformer", arXiv:2608.08888, 2026.



































"""
import math

import torch
import torch.nn as nn

from moe_lm import routing as R


def feedback_mask(starts, prefix_mixin):
    """[B,S] True where the fused (feedback) input is used, as build_feedback_mask:
    every document start stays plain; with prefix_mixin each document also keeps an
    independently sampled non-empty plain prefix."""
    B, T = starts.shape
    positions = torch.arange(T, device=starts.device).view(1, T).expand(B, T)
    if not prefix_mixin:
        return ~starts
    doc_ids = starts.long().cumsum(dim=1) - 1
    start_pos = torch.where(starts, positions, -1).cummax(dim=1).values
    cand = torch.where(starts, positions, T)
    fut = torch.cat((cand[:, 1:], torch.full((B, 1), T, device=starts.device, dtype=positions.dtype)), dim=1)
    end_pos = torch.flip(torch.flip(fut, dims=(1,)).cummin(dim=1).values, dims=(1,))
    doc_len = end_pos - start_pos
    dr = torch.rand((B, T), device=starts.device).gather(1, doc_ids)
    plain_len = 1 + (dr * doc_len).floor().to(torch.long)
    return (positions - start_pos) >= plain_len


class FBT(nn.Module):
    SCHEDULE = ((1.0, 3),)        # (end fraction of the optimizer steps, passes K) stages, in order
    PASSES = 3                    # K used by hidden()
    JITTER = 0.02
    PREFIX_MIXIN = True
    EVAL = "recurrent"

    def __init__(self, cfg, backbone):
        super().__init__()
        self.backbone = backbone
        D = cfg.hidden_dim
        a = math.sqrt(3.0) / math.sqrt(D)                      # uniform with std 1/sqrt(D)
        self.w_h = R.tag(nn.Parameter(torch.empty(D, D).uniform_(-a, a)), "mechanism_matrix")
        self.w_g = R.tag(nn.Parameter(torch.empty(D, D).uniform_(-a, a)), "mechanism_matrix")

    def fuse(self, h_prev, e_raw):
        g = torch.sigmoid(R.rms_norm_np(e_raw) @ R.cdt(self.w_g))
        return R.rms_norm_np((h_prev @ R.cdt(self.w_h)) * g)

    def _passes(self, tokens, seq, passes, train):
        bb = self.backbone
        xp = R.embed(bb, tokens)
        e = R.embed_raw(bb, tokens)
        h = R.stack(bb, xp, seq)
        outs = [h]
        starts = R.segment_start_mask(seq)
        for _ in range(passes - 1):
            prev = R.final(bb, h)[:, :-1]
            if train and self.JITTER:
                prev = prev + torch.empty_like(prev).uniform_(-self.JITTER, self.JITTER)
            fused = torch.cat((xp[:, :1], self.fuse(prev, e[:, 1:])), dim=1)
            mask = feedback_mask(starts, self.PREFIX_MIXIN and train)
            h = R.stack(bb, torch.where(mask.unsqueeze(-1), fused, xp), seq)
            outs.append(h)
        return outs

    def hidden(self, tokens, seq, passes=None):
        return self._passes(tokens, seq, passes or self.PASSES, train=False)[-1]

    def passes_at(self, ctx):
        """K for this optimizer step (the same on every micro-batch and rank)."""
        if ctx is None:
            return self.PASSES
        for end, k in self.SCHEDULE:
            if ctx.step < math.ceil(end * ctx.num_steps):
                return k
        return self.SCHEDULE[-1][1]

    def loss(self, tokens, loss_weight, seq, ctx):
        bb = self.backbone
        outs = self._passes(tokens, seq, self.passes_at(ctx), train=True)
        l1 = R.lm_loss_sum(bb, outs[0], tokens, loss_weight)
        if len(outs) == 1:
            return l1
        return l1 + torch.stack([R.lm_loss_sum(bb, h, tokens, loss_weight) for h in outs[1:]]).mean()

    # ---- exact recurrence ----
    def decode_init(self, batch, max_len, device):
        bb = self.backbone
        return {"kv": R.new_caches(bb, range(R.n_blocks(bb)), batch, max_len, device), "h": None}

    def decode_step(self, tok, pos, seg_start, state):
        bb = self.backbone
        t = tok[:, None]
        x = R.embed(bb, t)
        if pos > 0:
            plain = (seg_start == pos)[:, None, None]
            x = torch.where(plain, x, self.fuse(state["h"], R.embed_raw(bb, t)))
        for i in range(R.n_blocks(bb)):
            x = R.block_step(bb, i, x, pos, seg_start, state["kv"][i])
        state["h"] = R.final(bb, x)
        return x[:, 0], state


def make_model(cfg, backbone):
    return FBT(cfg, backbone)
