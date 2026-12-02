#!/bin/bash
set -euo pipefail
export FLOWMAPS_UNET_SIZE="dit"
# sampling batch for the evaluator (the DiT needs a smaller one than the U-Nets)
export TASKRT_EVAL_BATCH=50
source "$(dirname "$0")/common.sh"
run_setting train_dit
