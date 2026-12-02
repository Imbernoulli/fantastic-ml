"""sps: State-Prediction Separation Transformer -- a <predict> token after every input token,
the next-token loss read from the <predict> stream, <predict> keys visible only within a
window of w = 64 positions.

Paper: Monea, Godey, Brantley & Artzi, "The State-Prediction Separation Hypothesis",
arXiv:2607.01218v1, Sec. 3 Eq. 3-5 and Sec. 4
("Unless otherwise specified, all sliding-window variants use w=64 at every scale"; Sec. 5:
w in {0, 16, 64, 256}, "w=64 as the empirical best ... we therefore fix w=64").  Code:
lil-lab/sps@d1be373 src/modeling/models/sps/core.py (SPSModelBase.forward: logits from the
odd <predict> slots x[:, 1::2], tied embedding, loss on every non-EOS real position),
src/modeling/models/reverse_sps/core.py (add_predict_tokens: x -> (x1, p, x2, p, ...);
forward_hidden_states: both slots of pair i at RoPE position i; ReverseSPSConfig.window_size
default 64), src/modeling/models/attention/triton_sps_flash_attention.py (:72-110, the score
mask: causal over the doubled sequence, input keys (even slots) persistent, <predict> keys
(odd slots) only while q_tok - k_tok <= window, documents blocked).  The repo's example run
config uses window 16; the paper's result tables use 64 -- 64 here.

Mechanism (Eq. 5): with the predict stream rho_i at the same position as x_i,
    x_i   attends  {x_k : k <= i}  U  {rho_k : i - w <= k <  i}
    rho_i attends  {x_k : k <= i}  U  {rho_k : i - w <= k <= i}
and the loss / evaluation read rho_i (it predicts x_{i+1}).  The input stream is the only
persistent state; <predict> states serve the prediction (and at most w later queries).
Mapping to Grug:
  * <predict> = the embedding row of a reserved Llama-3.1 special token
    (<|reserved_special_token_0|>, id 128002; the paper adds one learned token): zero extra
    parameters; it goes through the decoder's own embedding path (embedding -> RMSNorm ->
    GatedNorm) like every input.
  * Persistent input keys follow each layer's own attention kind: sliding window (2048 keys,
    half-RoPE) on short layers, full + NoPE on long layers (the SPS backbone is all-global;
    Grug's layer pattern is fixed).  <predict> keys: window w on every layer.
  * Each block is applied to both streams with its own pieces (attn_in / qkv / qk_finish /
    attn_out / mlp_half); attention over the union of the two key sets is
    routing.attend_parts (one joint softmax, exact): part 1 = input keys (causal, layer
    window); part 2 = <predict> keys -- for x queries the per-document <predict> keys without
    the document's last one (len_k = len_q - 1: strictly earlier positions) with
    window_left = w - 1, for rho queries all of them with window_left = w.  XSA subtracts each
    query's own value (v_x for x_i, v_rho for rho_i).  The MoE + shared expert run on the two
    streams concatenated, [B, 2S, D] (dropless, per-token routing; QB statistics by row).
  * Loss: the trainer's weights (every position but each row's last); the repo's
    "no loss at EOS positions" is its data protocol (applied to all its arms), not part of SPS.
EVAL = "parallel": the predict stream is part of the input construction; the parallel form is
causal (x_i and rho_i see only tokens <= i), checked by the probe and test_ports_loop.py.
Compute: every block runs on 2S tokens (attention: two query streams over the persistent keys
plus the short predict window); one readout (on rho only).
"""
import torch
import torch.nn as nn

from moe_lm import routing as R

PREDICT_ID = 128002          # <|reserved_special_token_0|> in the Llama-3.1 vocabulary (128,256)


class SPS(nn.Module):
    W_PRED = 64

    def __init__(self, cfg, backbone):
        super().__init__()
        self.backbone = backbone
        self.predict_id = PREDICT_ID if cfg.vocab_size > PREDICT_ID else cfg.vocab_size - 1   # tiny test vocabularies
        self.w_pred = self.W_PRED

    @staticmethod
    def _flat(t):
        return t.reshape(t.shape[0] * t.shape[1], *t.shape[2:])

    def _layer(self, i, x, r, seq, keep, cu2):
        bb = self.backbone
        blk = bb.blocks[i]
        attn = blk.attn
        B, S, _ = x.shape
        ax, ar = R.attn_in(blk, x), R.attn_in(blk, r)
        qx, kx, vx = R.qkv(attn, ax)
        qr, kr, vr = R.qkv(attn, ar)
        qx, kx = R.qk_finish(attn, qx, kx)
        qr, kr = R.qk_finish(attn, qr, kr)
        cu, mx = seq.cu_seqlens, seq.max_seqlen
        wl = None if attn.window is None else attn.window - 1                 # keys q-W+1..q, as attend()
        kxf, vxf, krf, vrf = self._flat(kx), self._flat(vx), self._flat(kr), self._flat(vr)
        persistent = (kxf, vxf, cu, mx, True, wl)
        yx = R.attend_parts(self._flat(qx), cu, mx,
                            [persistent, (krf.index_select(0, keep), vrf.index_select(0, keep), cu2, mx, True,
                                          self.w_pred - 1)])
        yr = R.attend_parts(self._flat(qr), cu, mx, [persistent, (krf, vrf, cu, mx, True, self.w_pred)])
        x = x + R.attn_out(attn, yx.view(B, S, attn.n, attn.h), vx, ax)
        r = r + R.attn_out(attn, yr.view(B, S, attn.n, attn.h), vr, ar)
        h, _ = R.mlp_half(blk, torch.cat([x, r], dim=1))
        return h[:, :S], h[:, S:]

    def _forward(self, tokens, seq):
        bb = self.backbone
        B, S = tokens.shape
        x = R.embed(bb, tokens)
        r = R.embed(bb, torch.full_like(tokens, self.predict_id))
        cu = seq.cu_seqlens.long()
        last = torch.zeros(B * S, dtype=torch.bool, device=tokens.device)
        last[cu[1:] - 1] = True                                                # last position of each document
        keep = torch.nonzero(~last, as_tuple=False).flatten()
        cu2 = (seq.cu_seqlens - torch.arange(cu.numel(), device=tokens.device, dtype=seq.cu_seqlens.dtype))
        cu2 = cu2.to(seq.cu_seqlens.dtype)
        remat = bb.remat and self.training and torch.is_grad_enabled()
        for i in range(R.n_blocks(bb)):
            if remat:
                x, r = torch.utils.checkpoint.checkpoint(self._layer, i, x, r, seq, keep, cu2, use_reentrant=False)
            else:
                x, r = self._layer(i, x, r, seq, keep, cu2)
        return r

    def hidden(self, tokens, seq):
        return self._forward(tokens, seq)

    def loss(self, tokens, loss_weight, seq, ctx):
        return R.lm_loss_sum(self.backbone, self._forward(tokens, seq), tokens, loss_weight)


def make_model(cfg, backbone):
    return SPS(cfg, backbone)
