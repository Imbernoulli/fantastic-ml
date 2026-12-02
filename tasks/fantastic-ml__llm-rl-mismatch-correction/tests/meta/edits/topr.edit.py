"""Reference method: topr; Le Roux et al. 2025.














"""

_FILE = "score-centering/custom_correction.py"

_BODY = """\
def compute_token_loss(train_token_logp, samp_token_logp, train_head_logp,
                       samp_head_logp, head_ids, tokens, advantages, mask):
    \"""Reference implementation.\"""
    A = advantages[:, None]
    m = mask.astype(jnp.float32)
    log_ratio = train_token_logp - samp_token_logp
    seq_log_ratio = (log_ratio * m).sum(1)                        
    r_seq = jnp.exp(jnp.clip(seq_log_ratio, -20.0, 20.0))
    positive = advantages >= 0
    w_seq = sg(jnp.where(positive, 1.0, jnp.minimum(r_seq, 1.0))) 
    loss_tok = -A * w_seq[:, None] * train_token_logp
    return loss_tok, {"neg_weight_mean": jnp.where(positive, 0.0, w_seq).sum()
                      / jnp.maximum((~positive).sum(), 1)}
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
