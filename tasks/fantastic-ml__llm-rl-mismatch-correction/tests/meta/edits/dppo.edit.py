"""Reference method: dppo; Qi et al. 2026, arXiv:2602.04879.
















"""

_FILE = "score-centering/custom_correction.py"

_BODY = """\
def compute_token_loss(train_token_logp, samp_token_logp, train_head_logp,
                       samp_head_logp, head_ids, tokens, advantages, mask):
    \"""Reference implementation.\"""
    A = advantages[:, None]
    count = jnp.maximum(mask.sum(), 1)
    positive = A >= 0
    log_ratio = train_token_logp - samp_token_logp
    r = jnp.exp(jnp.clip(log_ratio, -20.0, 20.0))
    tv = jnp.abs(jnp.exp(samp_token_logp) - jnp.exp(train_token_logp))
    in_band = jnp.where(positive, (r <= 1.0) | (tv <= 0.2), (r >= 1.0) | (tv <= 0.2))
    w = sg(jnp.where(in_band, r, 0.0))
    loss_tok = -A * w * train_token_logp
    return loss_tok, {"frac_masked": ((~in_band) & mask).sum() / count}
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
