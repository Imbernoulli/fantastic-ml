#!/usr/bin/env python3
"""Export step of the training phase (llm-rl-mismatch-correction).  UNTRUSTED: this process
imports the editable module.

Run in the package directory, where the editable module is, with the training run's own
key=value list:

    python3 export_correction.py --out DIR -- <train_rl overrides>

It traces ``custom_correction.compute_token_loss`` (and ``vocab_terms`` when the module
defines one) on the shapes and dtypes losses.loss_fn_rl_custom hands them in this run, and
writes each as two StableHLO modules (the function and its VJP, as jax.export lowers them),
plus a small description (which optional inputs the loss takes, the names and shapes of
its metrics, which arguments each module keeps).  Then it exits.  The fixed loop
(fixed_loop.py) never imports the module: it vets these files and calls them.

Nothing this process writes or prints is trusted; the loop recomputes every shape itself.
"""
import argparse
import inspect
import json
import os
import sys


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("overrides", nargs=argparse.REMAINDER)
    args = ap.parse_args()
    overrides = [o for o in args.overrides if o != "--"]

    # Imports resolve as they do for `python3 train_rl.py` in the package directory.
    sys.path.insert(0, os.getcwd())
    import train_rl                       # sets the allocator defaults before jax is imported
    import jax
    import jax.numpy as jnp
    from jax import export as jexport

    import correction_artifact as art

    cfg = art.load_cfg(train_rl.DEFAULT_CFG, overrides)
    shp = art.term_shapes(cfg, art.vocab_size(cfg))
    platform = {"gpu": "cuda", "cpu": "cpu"}[jax.default_backend()]
    dtypes = {"float32": jnp.float32, "int32": jnp.int32, "bool": jnp.bool_}

    def specs(inputs):
        return [jax.ShapeDtypeStruct(shape, dtypes[dtype]) for _, shape, dtype in inputs]

    def write(name, data):
        with open(os.path.join(args.out, name), "wb") as fh:
            fh.write(data)

    def write_modules(exported, name, vjp_name):
        """The function's module and its VJP's; returns which arguments each one keeps."""
        vjp = exported.vjp()
        write(name, bytes(exported.mlir_module_serialized))
        write(vjp_name, bytes(vjp.mlir_module_serialized))
        return {"kept": [int(i) for i in exported.module_kept_var_idx],
                "vjp_kept": [int(i) for i in vjp.module_kept_var_idx]}

    import custom_correction

    hook = getattr(custom_correction, "vocab_terms", None)
    m = 1
    desc = {}
    if hook is not None:
        def hook_fn(vocab_logprobs, head_ids, tokens):
            extra = jnp.asarray(hook(vocab_logprobs, head_ids, tokens), jnp.float32)
            if (extra.ndim != 3 or extra.shape[:2] != (shp["B"], shp["c"])
                    or not 1 <= extra.shape[2] <= art.MAX_HOOK_WIDTH):
                raise ValueError(
                    f"vocab_terms must return a [B, chunk, m] array with 1 <= m <= "
                    f"{art.MAX_HOOK_WIDTH}; got {extra.shape}")
            return (extra,)

        exported = jexport.export(jax.jit(hook_fn), platforms=(platform,))(
            *specs(art.hook_inputs(shp)))
        m = int(exported.out_avals[0].shape[2])
        desc["vocab_terms"] = write_modules(exported, art.HOOK_NAME, art.HOOK_VJP_NAME)

    # The optional inputs, chosen as losses.loss_fn_rl_custom chooses them.
    fn = custom_correction.compute_token_loss
    params = inspect.signature(fn).parameters
    var_kw = any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values())
    optional = [n for n in art.available_optional(hook is not None) if var_kw or n in params]
    inputs = art.loss_inputs(shp, optional, m)
    names = [n for n, _, _ in inputs]
    total_steps = int(cfg.stop.steps)
    traces = []                           # the metric names of every trace of the loss

    def loss_fn(*arrays):
        kwargs = dict(zip(names, arrays))
        if "total_steps" in optional:
            kwargs["total_steps"] = total_steps
        loss_tok, metrics = fn(**kwargs)
        loss_tok = jnp.asarray(loss_tok, jnp.float32)
        if loss_tok.shape != (shp["B"], shp["T"]):
            raise ValueError(
                f"compute_token_loss must return a [B, T] per-token loss with shape "
                f"{(shp['B'], shp['T'])}, got {loss_tok.shape}")
        metrics = dict(metrics or {})
        keys = list(metrics)
        if not all(isinstance(k, str) for k in keys):
            raise TypeError("metric names must be strings")
        if traces and traces[0] != keys:
            raise ValueError("the metrics changed between two traces of compute_token_loss")
        traces.append(keys)
        # Metrics are diagnostics: the loop never differentiates them.
        return (loss_tok,) + tuple(
            jax.lax.stop_gradient(jnp.asarray(metrics[k], jnp.float32)) for k in keys)

    exported = jexport.export(jax.jit(loss_fn), platforms=(platform,))(*specs(inputs))
    desc["loss"] = write_modules(exported, art.LOSS_NAME, art.LOSS_VJP_NAME)
    metric_keys = traces[0]
    desc.update({"optional": optional, "metric_keys": metric_keys,
                 "metric_shapes": [[int(d) for d in a.shape] for a in exported.out_avals[1:]],
                 "hook": hook is not None, "hook_width": m})
    write(art.DESC_NAME, json.dumps(desc).encode())
    print(f"export: compute_token_loss({', '.join(names)}) -> loss + {len(metric_keys)} metric(s)"
          f"{'; vocab_terms -> m=' + str(m) if hook is not None else ''}; platform {platform}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
