"""Tuned lens baseline with float32 translators (Belrose, Furman, Smith, Halawi, Ostrovsky, McKinney,
Biderman, Steinhardt, "Eliciting Latent Predictions from Transformers with the
Tuned Lens", arXiv:2303.08112, 2023).

Port of the reference trainer, AlignmentResearch/tuned-lens @ abdac0c
(`tuned-lens train --loss kl` with every default):
  * translator per layer = nn.Linear(d, d, bias=True) in the unembedding's dtype
    (tuned_lens/nn/lenses.py:157-164), weight and bias ZERO-initialised, applied
    residually, h -> h + A h + b (lenses.py transform_hidden), decoded by the
    model's own final norm + unembedding (nn/unembed.py);
  * data = the corpus packed GPT-style (data.py chunk_and_tokenize:47-97): texts
    joined by the EOS token in batches of 2048 texts (one leading EOS per batch),
    cut into chunks of max_seq_len = 2048 tokens, each with the tokenizer's own
    special-token prefix as the reference's per-chunk post-processing adds it,
    the last chunk of each batch dropped; chunks shuffled (ingredients.py
    Distributed.dataloader_shuffle).  The stream is split by hand because this
    image's tokenizers return a single overflow window, not all of them;
  * 250 steps (train_loop.py:105) of 2^18 tokens (train_loop.py:108) = 128
    chunks of 2048 per step, per_gpu_batch_size 1 -> 128 accumulation micro-steps
    (train_loop.py:266-304) -- 65.5M tokens, no chunk repeated;
  * loss = KL(final-layer distribution || lens distribution) at every position,
    token_shift 0, mean over tokens, one backward per layer under bf16 autocast
    (train_loop.py:395-449);
  * optimiser SGD, Nesterov momentum 0.9, lr = lr_scale 1.0 * (1 - 0.9), weight
    decay 1e-3, no warm-up for SGD, linear decay to 0 over the 250 steps
    (ingredients.py:204-265), global grad-norm clip 1.0 (train_loop.py:453-456).
This variant keeps the translators (and so the SGD update) in float32 instead of
the unembedding's dtype -- standard mixed precision: float32 master weights, the
forward under bf16 autocast exactly as the reference.  (The reference creates
the translators in the unembedding's dtype, bf16 for these checkpoints; that
path is `tuned_lens`.)  Everything else is identical to tuned_lens.edit.py.
The translator for the embedding output (reference index 0) is not trained:
the harness never reads the embedding layer.  The transport evaluates the
trained translators in float32 (weights upcast) so the read-out and the
perturbation response are not rounded to bf16.
"""

_FILE = "jacobian-lens/taskrt/custom_lens.py"

_CONTENT = '''\
class ReadoutLens:
    """Tuned lens with float32 translators: per-layer residual affine maps trained by KL to the model's output."""

    def __init__(self, n_layers: int, d_model: int) -> None:
        self.n_layers = n_layers
        self.d_model = d_model
        self.translators = None

    @staticmethod
    def _chunks(tokenizer, corpus, need, max_seq_len=2048, batch_texts=2048):
        # GPT-style packing as the reference's chunk_and_tokenize: per batch of
        # texts, join them with EOS (one leading EOS), cut the token stream into
        # max_seq_len chunks, each carrying the tokenizer's own special-token
        # prefix (a BOS token or nothing), and drop the batch's last chunk.
        sep = tokenizer.eos_token or "<|endoftext|>"
        prefix = tokenizer("")["input_ids"]
        body = max_seq_len - len(prefix)
        out = []
        for b0 in range(0, len(corpus), batch_texts):
            joined = sep.join([""] + list(corpus[b0:b0 + batch_texts]))
            ids = tokenizer(joined, add_special_tokens=False)["input_ids"]
            pieces = [ids[i:i + body] for i in range(0, len(ids), body)][:-1]
            out.extend(torch.tensor(prefix + x, dtype=torch.long) for x in pieces if len(x) == body)
            if len(out) >= need:
                break
        return out

    def fit(self, model, corpus, num_steps: int = 250, tokens_per_step: int = 2 ** 18,
            max_seq_len: int = 2048, lr_scale: float = 1.0, momentum: float = 0.9,
            weight_decay: float = 1e-3, clip: float = 1.0):
        from jlens.hooks import ActivationRecorder
        dev = model.input_device
        L = self.n_layers
        src = list(range(L - 1))
        per_step = tokens_per_step // max_seq_len
        need = num_steps * per_step
        chunks = self._chunks(model.tokenizer, corpus, need, max_seq_len)
        if len(chunks) < need:
            raise RuntimeError(f"corpus yields {len(chunks)} chunks of {max_seq_len} tokens, "
                               f"{need} needed for {num_steps} steps")
        order = torch.randperm(len(chunks))[:need].tolist()

        head = getattr(model, "_lm_head", None)
        dtype = torch.float32   # float32 master translators (this variant)
        T = torch.nn.ModuleList(
            [torch.nn.Linear(self.d_model, self.d_model, bias=True, dtype=dtype) for _ in src]
        ).to(dev)
        for m in T:
            m.weight.data.zero_()
            m.bias.data.zero_()
        opt = torch.optim.SGD(T.parameters(), lr=lr_scale * (1 - momentum), momentum=momentum,
                              nesterov=True, weight_decay=weight_decay)
        sched = torch.optim.lr_scheduler.LambdaLR(
            opt, lambda s: max(0.0, float(num_steps - s) / float(max(1, num_steps))))
        # Diagnostic only, never read back into T: a float32 shadow of the
        # translators that receives the SAME clipped gradients and the same SGD
        # update, so the log shows how much of each update bf16 storage rounds
        # away (||A|| of the bf16 translators vs the shadow's).
        shadow = dtype != torch.float32
        if shadow:
            S = [torch.zeros(p.shape, dtype=torch.float32, device=p.device, requires_grad=True)
                 for p in T.parameters()]
            sopt = torch.optim.SGD(S, lr=lr_scale * (1 - momentum), momentum=momentum,
                                   nesterov=True, weight_decay=weight_decay)
            ssched = torch.optim.lr_scheduler.LambdaLR(
                sopt, lambda s: max(0.0, float(num_steps - s) / float(max(1, num_steps))))

        for step in range(num_steps):
            for a in range(per_step):
                ids = chunks[order[step * per_step + a]][None, :].to(dev)
                with torch.no_grad(), ActivationRecorder(model.layers, at=list(range(L))) as rec:
                    model.forward(ids)
                    hs = [rec.activations[l].detach() for l in range(L)]
                with torch.no_grad():
                    labels = model.unembed(hs[L - 1]).float().log_softmax(-1)
                    p_final = labels.exp()
                for i, l in enumerate(src):
                    h = hs[l]
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        logits = model.unembed(h + T[i](h))
                        loss = torch.sum(p_final * (labels - logits.log_softmax(-1)), dim=-1).mean()
                    (loss / per_step).backward()
                    del logits, loss
                del hs, labels, p_final
            torch.nn.utils.clip_grad_norm_(T.parameters(), clip)
            if shadow:
                for p, q in zip(T.parameters(), S):
                    q.grad = p.grad.detach().float()
                sopt.step()
                ssched.step()
            opt.step()
            opt.zero_grad(set_to_none=False)
            sched.step()
        self.translators = T.eval()
        if shadow:
            import json as _json
            Ps = list(T.parameters())
            rows = []
            for i, l in enumerate(src):
                A, b = Ps[2 * i].detach().float(), Ps[2 * i + 1].detach().float()
                As, bs = S[2 * i].detach(), S[2 * i + 1].detach()
                rows.append([l, round(float(A.norm()), 5), round(float(As.norm()), 5),
                             round(float((A - As).norm() / As.norm().clamp_min(1e-12)), 4),
                             round(float(b.norm()), 4), round(float(bs.norm()), 4)])
            print("TUNED_LENS_DIAG: " + _json.dumps({
                "dtype": str(dtype), "cols": ["layer", "A_fro", "A_fro_fp32_shadow", "rel_diff",
                                              "b_norm", "b_norm_fp32_shadow"], "rows": rows}), flush=True)
            del S, sopt
        return self

    def transport(self, H: torch.Tensor, layer: int) -> torch.Tensor:
        if self.translators is None or layer >= len(self.translators):
            return H
        m = self.translators[layer]
        with torch.no_grad():
            Hf = H.to(m.weight.device, torch.float32)
            return Hf + torch.nn.functional.linear(Hf, m.weight.float(), m.bias.float())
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
