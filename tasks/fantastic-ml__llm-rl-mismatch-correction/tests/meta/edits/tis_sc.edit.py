"""Reference method: tis_sc; Marek & Ryabinin 2026, Section 6.2.

















"""

_FILE = "score-centering/custom_correction.py"

_BODY = """\
def compute_token_loss(train_token_logp, samp_token_logp, train_head_logp,
                       samp_head_logp, head_ids, tokens, advantages, mask):
    \"""Reference implementation.\"""
    A = advantages[:, None]
    count = jnp.maximum(mask.sum(), 1)
    log_ratio = train_token_logp - samp_token_logp
    w_tok = sg(jnp.minimum(jnp.exp(jnp.clip(log_ratio, -20.0, 20.0)), 2.0))
    q_head = jnp.exp(samp_head_logp)
    p_head = sg(jnp.exp(train_head_logp))
   
    qw_head = sg(jnp.exp(jnp.minimum(train_head_logp, samp_head_logp + jnp.log(2.0))))
    q_tail = jnp.maximum(1.0 - q_head.sum(-1), 0.0)
    p_tail = jnp.maximum(1.0 - p_head.sum(-1), 1e-6)
    rho = q_tail / p_tail
    alpha = jnp.minimum(1.0, 2.0 * rho)                            
    coef = sg(qw_head - alpha[..., None] * p_head)
    center = (coef * train_head_logp).sum(-1)
    loss_tok = -A * (w_tok * train_token_logp - center)
    return loss_tok, {"frac_truncated": ((jnp.exp(log_ratio) > 2.0) & mask).sum() / count,
                      "rho_mean": (rho * mask).sum() / count}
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
