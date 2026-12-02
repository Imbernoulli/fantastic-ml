"""Reference method: naive_is; Marek & Ryabinin 2026, Table 1.












"""

_FILE = "score-centering/custom_correction.py"

_BODY = """\
def compute_token_loss(train_token_logp, samp_token_logp, train_head_logp,
                       samp_head_logp, head_ids, tokens, advantages, mask):
    \"""Reference implementation.\"""
    A = advantages[:, None]
    count = jnp.maximum(mask.sum(), 1)
    log_ratio = train_token_logp - samp_token_logp
    r = jnp.exp(jnp.clip(log_ratio, -20.0, 20.0))
    w = sg(r)
    loss_tok = -A * w * train_token_logp
    return loss_tok, {"is_weight_mean": (w * mask).sum() / count}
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
