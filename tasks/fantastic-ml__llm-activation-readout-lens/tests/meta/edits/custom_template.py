# =====================================================================
# llm-activation-readout-lens : the readout / transport operator
# =====================================================================
# You design the LENS: the readout that recovers what an internal
# residual-stream activation is disposed to make the model say.
#
# A lens transports a residual h_l at layer l into the model's final-layer
# residual basis; the fixed harness then decodes it with the model's OWN
# unembedding (final norm + LM head):
#
#         readout_l(h) = unembed( transport(h, l) )
#
# and reads out the ranked vocabulary at a fixed token position, across
# layers.
#
#
# You implement `ReadoutLens` below.  It is the ONLY thing that varies between
# runs; everything else -- which prompts, which position, the unembedding, the
# ranking, the scoring -- is fixed by the harness (lens_runner.py, read-only).
#
# ---------------------------------------------------------------------
# THE MODEL HANDLE (jlens.HFLensModel), passed to fit():
#   model.n_layers            int, number of residual blocks
#   model.d_model             int, residual-stream width
#   model.layers              the residual blocks (for hooks)
#   model.encode(text)        -> input_ids [1, seq]  (on the model device)
#   model.forward(ids)        run the residual stack (builds an autograd graph
#                             when grad is enabled) -- no LM head
#   model.unembed(H)          [..., d_model] -> logits [..., vocab]
# The `jlens` package is importable (jlens.fit, jlens.JacobianLens,
# jlens.ActivationRecorder, ...).  See its docstrings.
#
# WHAT YOU MAY USE / SEE:
#   * fit() gets the model and a generic WEB-TEXT corpus (list[str]).  That is
#     all the data you get.  You may NOT read the evaluation prompts or their
#     answers -- they are held out; transport() never receives them.
#   * transport(H, layer) receives ONLY an anonymous residual batch and a layer
#     index.  It does not know which prompt or which token it is transporting.
#   * transport() may not run the model's own layers: it runs in a separate
#     process on the lens fit() saved (torch.save / torch.load), without the
#     model, so store in fit() everything the transport needs.
#
# CONTRACT:
#   ReadoutLens(n_layers, d_model)
#   fit(model, corpus) -> self          # fit the transport on the corpus
#   transport(H, layer) -> H'           # H, H' are [n, d_model] tensors;
#                                       #   layer in 0..n_layers-2 (SOURCE layers)
# The final layer (n_layers-1) is the target basis itself: the harness always
# reads it out directly (unembed of the raw final residual) for every lens, so
# transport is only ever called for source layers below it.
# =====================================================================
from __future__ import annotations

import torch


# ----- BEGIN EDITABLE REGION (per config.json) -----
class ReadoutLens:
    """Default readout: the LOGIT LENS -- identity transport.

    lens_l(h) = unembed(h): decode each layer's residual directly with the
    model's unembedding, no transport.  This is the simplest lens and your
    starting point; design a transport that recovers more of what the
    activation is disposed to make the model say.
    """

    def __init__(self, n_layers: int, d_model: int) -> None:
        self.n_layers = n_layers
        self.d_model = d_model

    def fit(self, model, corpus: list[str]) -> "ReadoutLens":
        # The logit lens has nothing to fit.
        return self

    def transport(self, H: torch.Tensor, layer: int) -> torch.Tensor:
        # Identity: read the residual out directly.  H is [n, d_model].
        return H
# ----- END EDITABLE REGION -----
