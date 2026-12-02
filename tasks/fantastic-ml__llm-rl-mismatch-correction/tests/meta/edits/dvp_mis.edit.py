"""Reference method: dvp_mis; Li et al. 2026, arXiv:2512.23087.
































"""

_FILE = "score-centering/custom_correction.py"

_BODY = """\
def vocab_terms(vocab_logprobs, head_ids, tokens):
    \"""Reference implementation.
    \"""
    threshold = sg(vocab_logprobs.max(-1, keepdims=True)) - 13.0
    z = jnp.where(vocab_logprobs >= threshold, vocab_logprobs, -50.0)
    lp_mp = z - jax.nn.logsumexp(z, axis=-1, keepdims=True)
    return jnp.take_along_axis(lp_mp, tokens[..., None], axis=-1)


def compute_token_loss(train_token_logp, samp_token_logp, train_head_logp,
                       samp_head_logp, head_ids, tokens, advantages, mask,
                       vocab_terms=None):
    \"""Reference implementation.\"""
    A = advantages[:, None]
    m = mask.astype(jnp.float32)
    lp_mp = vocab_terms[..., 0]
    log_ratio = lp_mp - samp_token_logp
    seq_log_ratio = jnp.clip((log_ratio * m).sum(1), -20.0, 20.0)
    w_seq = jnp.minimum(jnp.exp(seq_log_ratio), 2.0)
    seq_k1 = (-jnp.clip(log_ratio, -20.0, 20.0) * m).sum(1)
    keep = (seq_k1 >= jnp.log(0.5)) & (seq_k1 <= jnp.log(2.0))
    veto = ((jnp.clip(log_ratio, -20.0, 20.0) < jnp.log(1e-4)) & mask).any(1)
    w_seq = sg(jnp.where(keep & ~veto, w_seq, 0.0))
    loss_tok = -A * w_seq[:, None] * lp_mp
    count = jnp.maximum(m.sum(), 1.0)
    return loss_tok, {"frac_seq_rejected": 1.0 - (keep & ~veto).mean(),
                      "frac_seq_vetoed": veto.mean(),
                      "logp_minus_logp_mp": ((train_token_logp - lp_mp) * m).sum() / count}
"""

OPS = [
    {
        "op": "replace",
        "file": _FILE,
        "start_line": 63,
        "end_line": 78,
        "content": _BODY,
    },
]
