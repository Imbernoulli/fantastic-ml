"""Jacobian lens baseline (Anthropic, "Verbalizable Representations Form a
Global Workspace in Language Models", transformer-circuits.pub 2026).

transport(h, l) = J_l @ h, where J_l = E[ d h_final / d h_l ] is the average
input-output Jacobian over a generic web-text corpus (cotangents summed over
target positions, then averaged over source positions).  Fitted with the
vendored reference implementation, jlens.fit, on the paper's default corpus
size: "Our default lens uses one thousand sequences of 128 tokens each"
(Methodological comparisons, "Data. Amount"; the repo README: "The paper's
lenses use 1000 sequences of 128 tokens from a pretraining-like corpus").
dim_batch only trades memory for speed ("total backward FLOPs are unchanged").

The estimator is written out in the editable region (a faithful port of
jlens.fitting.fit + jacobian_for_prompt, jacobian-lens @ 581d398, fitting.py
lines 45-221 and 224-388: same tokenisation, valid-position mask, one-hot
cotangents over all valid targets, per-prompt mean over source positions, mean
over prompts); only jlens.hooks.ActivationRecorder is used as a helper.  It is
the same computation as calling jlens.fit (no checkpointing, no logging).
"""

_FILE = "jacobian-lens/taskrt/custom_lens.py"

_CONTENT = '''\
class ReadoutLens:
    """Jacobian lens: transport by the corpus-averaged input-output Jacobian.

    J_l = E[ d h_final / d h_l ], estimated as jlens.fitting does it (fit /
    jacobian_for_prompt, jacobian-lens @ 581d398): per prompt, one forward on the
    prompt replicated dim_batch times with the graph retained, then
    ceil(d_model / dim_batch) backward passes, each carrying a one-hot cotangent
    at output dimension (start + b) for batch element b at EVERY valid target
    position at once -- so the gradient at source position p is the sum over
    later targets p' >= p of d h_final[p'] / d h_l[p] -- and the rows are the
    mean over the valid source positions (the first 16 positions, attention
    sinks, and the last one are excluded).  J_l is the mean of the per-prompt
    estimates over the prompts long enough to have a valid position.
    """

    SKIP_FIRST = 16          # jlens.fitting.SKIP_FIRST_N_POSITIONS

    def __init__(self, n_layers: int, d_model: int) -> None:
        self.n_layers = n_layers
        self.d_model = d_model
        self.jacobians = {}

    def _jacobian_for_prompt(self, model, prompt, sources, target, dim_batch, max_seq_len):
        import math
        from jlens.hooks import ActivationRecorder   # forward hooks recording block outputs
        d = model.d_model
        ids = model.encode(prompt, max_length=max_seq_len)
        T = ids.shape[1]
        mask = torch.zeros(T, dtype=torch.bool)
        mask[self.SKIP_FIRST:T - 1] = True
        if mask.sum() == 0:
            return None                              # too short: skipped, as jlens does
        J = {l: torch.zeros(d, d, dtype=torch.float32) for l in sources}
        n_passes = math.ceil(d / dim_batch)
        with ActivationRecorder(model.layers, at=[*sources, target],
                                start_graph_at=min(sources)) as rec, torch.enable_grad():
            model.forward(ids.expand(dim_batch, -1))
            tgt = rec.activations[target]            # [dim_batch, T, d]
            srcs = [rec.activations[l] for l in sources]
            pos = mask.nonzero(as_tuple=True)[0].to(tgt.device)
            b = torch.arange(dim_batch, device=tgt.device)
            cot = torch.zeros_like(tgt)
            for k, d0 in enumerate(range(0, d, dim_batch)):
                n = min(dim_batch, d - d0)
                cot.zero_()
                cot[b[:n, None], pos[None, :], d0 + b[:n, None]] = 1.0
                grads = torch.autograd.grad(outputs=tgt, inputs=srcs, grad_outputs=cot,
                                            retain_graph=(k < n_passes - 1))
                for l, g in zip(sources, grads):
                    J[l][d0:d0 + n, :] = g[:n, pos.to(g.device), :].float().mean(dim=1).cpu()
                del grads
        return J

    def fit(self, model, corpus):
        # the paper's default lens: one thousand sequences of 128 tokens
        prompts, dim_batch, max_seq_len = corpus[:1000], 16, 128
        target = model.n_layers - 1
        sources = list(range(target))
        total = {l: torch.zeros(model.d_model, model.d_model, dtype=torch.float32) for l in sources}
        n_done = 0
        for prompt in prompts:
            J = self._jacobian_for_prompt(model, prompt, sources, target, dim_batch, max_seq_len)
            if J is None:
                continue
            for l in sources:
                total[l] += J[l]
            n_done += 1
        if n_done == 0:
            raise ValueError("no prompts were long enough to fit on")
        self.jacobians = {l: (total[l] / n_done).float() for l in sources}
        return self

    def transport(self, H: torch.Tensor, layer: int) -> torch.Tensor:
        J = self.jacobians.get(layer)
        if J is None:
            return H
        return H @ J.to(H.device, H.dtype).T
'''

OPS = [
    {
        "op": "replace",
        "file": _FILE,
        "start_line": 58,
        "end_line": 77,
        "content": _CONTENT,
    },
]
