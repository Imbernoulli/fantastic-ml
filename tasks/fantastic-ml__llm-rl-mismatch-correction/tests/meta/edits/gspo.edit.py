"""Reference method: gspo; Zheng et al. 2025, arXiv:2507.18071.
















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
    seq_log_ratio = (log_ratio * m).sum(1) / seq_count            
    r_seq = jnp.exp(jnp.clip(seq_log_ratio, -20.0, 20.0))
    positive = advantages >= 0
    in_band = jnp.where(positive, r_seq <= 1.0004, (r_seq >= 0.9997) & (r_seq <= 3.0))
    w_seq = sg(jnp.where(in_band, r_seq, 0.0))                    
    loss_tok = -A * w_seq[:, None] * train_token_logp
    return loss_tok, {"frac_masked": (w_seq == 0.0).mean()}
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
