"""Reference method: geo_rs; Liu, Li et al. 2025.



















"""

_FILE = "score-centering/custom_correction.py"

_BODY = """\
def compute_token_loss(train_token_logp, samp_token_logp, train_head_logp,
                       samp_head_logp, head_ids, tokens, advantages, mask):
    \"""Reference implementation.\"""
    A = advantages[:, None]
    m = mask.astype(jnp.float32)
    seq_count = jnp.maximum(m.sum(1), 1.0)
    log_ratio = train_token_logp - samp_token_logp
    seq_k1 = (-jnp.clip(log_ratio, -20.0, 20.0) * m).sum(1) / seq_count  
    keep = (seq_k1 >= jnp.log(0.999)) & (seq_k1 <= jnp.log(1.001))
    w_seq = sg(keep.astype(jnp.float32))                            
    loss_tok = -A * w_seq[:, None] * train_token_logp
    return loss_tok, {"frac_seq_rejected": 1.0 - keep.mean()}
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
