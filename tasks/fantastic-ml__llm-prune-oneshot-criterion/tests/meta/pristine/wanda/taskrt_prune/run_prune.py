"""Fixed pruning driver (read-only context).

Imports LayerPruner and invokes the fixed pipeline with the supplied model,
calibration windows, sparsity target and N:M pattern. Optional prepare and
prune_block hooks replace the corresponding per-layer operations; only returned
masks, weights and components are installed.





"""

import argparse
import sys
import traceback

import torch

from taskrt_prune import pipeline
from taskrt_prune.custom_pruner import LayerPruner


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--sparsity", type=float, required=True)
    ap.add_argument("--prune-n", type=int, default=0)
    ap.add_argument("--prune-m", type=int, default=0)
    ap.add_argument("--nsamples", type=int, default=128)
    ap.add_argument("--seqlen", type=int, default=2048)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args(argv)

    torch.manual_seed(args.seed)
    device = args.device if torch.cuda.is_available() else "cpu"

    pruner = LayerPruner()

    def prune_fn(W, scaler_row, H, cfg, meta, ctx):
        return pruner.prune(W, scaler_row, H, cfg, meta)

    # The optional hooks: a pruner that does not define them runs the
    # per-layer path.
    prepare = getattr(pruner, "prepare", None)
    prune_block = getattr(pruner, "prune_block", None)

    try:
        pm = pipeline.prune_model(
            args.model, args.sparsity, args.prune_n, args.prune_m, prune_fn,
            nsamples=args.nsamples, seqlen=args.seqlen, seed=args.seed,
            device=device, want_moments=True,
            keep_inputs=bool(getattr(pruner, "wants_inputs", False)),
            prepare_fn=prepare if callable(prepare) else None,
            block_fn=prune_block if callable(prune_block) else None,
            dense_stream=bool(getattr(pruner, "wants_dense_stream", False)),
        )
    except pipeline.NonFiniteResult as exc:
        # A non-finite result: the run stops here and reports this model's
        # metrics as NaN (exit code 3 with this line), not a failure.
        print(f"PRUNE_NONFINITE {exc}", flush=True)
        print("WARNING: non-finite value (NaN/Inf) in the pruned weights; at evaluation "
              "every setting scored on this model would receive its worst value.", flush=True)
        return 3
    except Exception as exc:                      # noqa: BLE001 -- reported, not swallowed
        print(f"PRUNE_ERROR {type(exc).__name__}: {exc}", flush=True)
        traceback.print_exc()
        return 2

    run_dir = pm.save(args.out_dir)
    print(f"SAVED artifact={run_dir} layers={len(pm.layers)} "
          f"sparsity={pm.overall_sparsity():.5f}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
