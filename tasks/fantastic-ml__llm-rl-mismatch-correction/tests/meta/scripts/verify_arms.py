#!/usr/bin/env python3
"""Provenance check: every baseline arm, expressed on the gathered per-token
interface, must reproduce the reference losses.loss_fn_rl of
martin-marek/score-centering (the paper's own implementation of the Table 1
grid and of score centering) -- same gradient w.r.t. the trainer's
activations, and the same loss value where the reference's value carries no
detached constant (the top-k score-centering path adds a fully detached
entropy term to the VALUE only; its gradient is compared exactly).

Runs on CPU inside the package image, on random batches with a small
vocabulary, a top-2 head and both advantage signs, through the same
pre_edit'ed losses.py the task trains with:

    cd /workspace/score-centering && JAX_PLATFORMS=cpu python3 \
        /workspace/_task/scripts/verify_arms.py --edits /workspace/_task/edits

Exit status is non-zero on any mismatch.
"""
import argparse
import importlib.util
import os
import sys
import types

import jax
import jax.numpy as jnp
import numpy as np

sys.path.insert(0, os.getcwd())
import losses  # noqa: E402  (the pre_edit'ed package module)
from losses import ISCorrection  # noqa: E402

TIS = ISCorrection(outside="clamp", high=2.0)
REFERENCE = {
    # arm: (is_cfg, score_center) in the reference loss_fn_rl
    "pg": (None, False),
    "naive_is": (ISCorrection(), False),
    "tis": (TIS, False),
    "mis": (ISCorrection(low=0.5, high=5.0), False),
    "ppo": (ISCorrection(low=0.8, high=1.2, sign="ppo"), False),
    "gspo": (ISCorrection(level="seq_mean", low=0.9997, high=1.0004, sign="ppo"), False),
    "topr": (ISCorrection(level="seq_sum", high=1.0, outside="clamp", sign="neg"), False),
    "dppo": (ISCorrection(stat="tv", high=0.2, sign="ppo"), False),
    "sc": (None, True),
    "tis_sc": (TIS, True),
    # sequence-level arms (verl rollout correction, bypass REINFORCE form)
    "seq_tis": (ISCorrection(level="seq_sum", high=2.0, outside="clamp"), False),
    "seq_mis": (ISCorrection(level="seq_sum", low=0.5, high=2.0, outside="drop"), False),
    "geo_rs": (ISCorrection(level="seq_mean", low=1 / 1.001, high=1 / 0.999,
                            outside="drop", inside="one"), False),
}
VALUE_HAS_DETACHED_CONSTANT = {"sc", "tis_sc"}


def load_arm(template_path, edits_dir, name):
    """Apply <name>.edit.py to the template text and import it as custom_correction."""
    spec = importlib.util.spec_from_file_location(f"edit_{name}", os.path.join(edits_dir, f"{name}.edit.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    lines = open(template_path).read().splitlines(keepends=True)
    for op in mod.OPS:
        assert op["op"] == "replace"
        content = op["content"]
        if not content.endswith("\n"):
            content += "\n"
        lines[op["start_line"] - 1:op["end_line"]] = content.splitlines(keepends=True)
    src = "".join(lines)
    cc = types.ModuleType("custom_correction")
    exec(compile(src, f"custom_correction[{name}]", "exec"), cc.__dict__)
    sys.modules["custom_correction"] = cc
    return cc


def make_batch(key, B=6, T=7, V=9, K=2, D=5, group=2, perturb=0.7):
    k1, k2, k3, k4, k5 = jax.random.split(key, 5)
    hidden = jax.random.normal(k1, (B, T, D), jnp.float32)
    W = jax.random.normal(k2, (D, V), jnp.float32)
    head = lambda x: x @ W
    tokens = jax.random.randint(k3, (B, T), 0, V)
    # response mask: prompt of length 2, response until a per-row end
    ends = jax.random.randint(k4, (B,), 4, T + 1)
    pos = jnp.arange(T)[None, :]
    mask = (pos >= 2) & (pos < ends[:, None])
    # a sampler distribution: the trainer's, perturbed, so ratios straddle every band
    logits = head(hidden)
    samp_logits = logits + perturb * jax.random.normal(k5, logits.shape, jnp.float32)
    samp_logp = jax.nn.log_softmax(samp_logits, -1)
    _, targets, _ = losses.get_batch_targets(tokens, mask)
    samp_token_logp = jnp.take_along_axis(samp_logp, targets[..., None], -1)[..., 0]
    head_logp, head_ids = jax.lax.top_k(samp_logp, K)
    rewards = np.asarray(jax.random.bernoulli(jax.random.fold_in(key, 9), 0.5, (B,)), np.float32)
    adv = losses.compute_advantages(rewards, group, "group_centered")
    if not (adv != 0).any():
        adv = np.array([1.0, -1.0] * (B // 2), np.float32)
    batch = {
        "tokens": tokens,
        "mask": mask,
        "advantages": jnp.asarray(adv),
        "sampling_token_logprobs": samp_token_logp,
        "center_ids": head_ids,
        "center_logprobs": head_logp,
    }
    return hidden, head, batch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--edits", required=True, help="directory holding <arm>.edit.py and custom_template.py")
    ap.add_argument("--seeds", type=int, default=4)
    ap.add_argument("--atol", type=float, default=2e-5)
    args = ap.parse_args()
    template = os.path.join(args.edits, "custom_template.py")
    failures = 0
    for name, (is_cfg, sc) in REFERENCE.items():
        load_arm(template, args.edits, name)
        worst_g = worst_v = 0.0
        for s in range(args.seeds):
            hidden, head, batch = make_batch(jax.random.key(1000 + s))
            for chunk in (7, 3):
                ref = jax.value_and_grad(lambda h: losses.loss_fn_rl(
                    h, head, batch, is_cfg, chunk=chunk, score_center=sc)[0])(hidden)
                cus = jax.value_and_grad(lambda h: losses.loss_fn_rl_custom(
                    h, head, batch, chunk=chunk)[0])(hidden)
                worst_g = max(worst_g, float(jnp.abs(ref[1] - cus[1]).max()))
                worst_v = max(worst_v, float(jnp.abs(ref[0] - cus[0])))
        ok_g = worst_g <= args.atol
        ok_v = (name in VALUE_HAS_DETACHED_CONSTANT) or worst_v <= args.atol
        status = "OK " if (ok_g and ok_v) else "FAIL"
        note = " (value differs by the reference's detached entropy term, as expected)" if name in VALUE_HAS_DETACHED_CONSTANT else ""
        print(f"{status} {name:9s} max|grad diff|={worst_g:.2e} max|value diff|={worst_v:.2e}{note}")
        failures += not (ok_g and ok_v)
    # Distinctness: two arms are the same method only if their gradients agree
    # on EVERY batch.  A clip that does not bind makes TOPR equal PG and DPPO
    # equal naive IS on a mild batch, so the batches here are perturbed hard
    # enough (perturb=2.5) that every band binds somewhere -- and also very
    # mildly (perturb=0.002), where a 0.1% geometric band keeps rollouts that a
    # hard perturbation rejects outright (Geo-RS vs Seq-MIS).
    names = list(REFERENCE)
    same = {(a, b): True for i, a in enumerate(names) for b in names[i + 1:]}
    for s, perturb in [(s, p) for s in range(args.seeds) for p in (2.5, 0.002)]:
        hidden, head, batch = make_batch(jax.random.key(500 + s), perturb=perturb)
        grads = {}
        for name in names:
            load_arm(template, args.edits, name)
            grads[name] = jax.grad(lambda h: losses.loss_fn_rl_custom(h, head, batch, chunk=7)[0])(hidden)
        for (a, b) in same:
            if float(jnp.abs(grads[a] - grads[b]).max()) > 1e-7:
                same[(a, b)] = False
    dup = [pair for pair, v in same.items() if v]
    print("arm pairs with identical gradients on every batch:", dup or "none")
    failures += bool(dup)
    print("verify_arms:", "PASS" if not failures else f"FAIL ({failures})")
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
