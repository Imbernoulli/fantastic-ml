#!/bin/bash
# Original Llama-3-8B; calibration-only full Self-SD search, lossless CNN/DM decode.
set -euo pipefail
# Self-SD @688db8b searching.py:84-86 requires all 1000 BO iterations.
# completed only 486 simulations in 6000s; allow the full search rather than
# accepting a truncated optimizer. The decoder still enforces this cap.
export LABEL="${ENV:-original8b_cnndm}" MODEL=original8b PROMPTS=cnndm.json N_LAYERS=32 N_SCORED=500 CAL_TIMEOUT=18000
export EE_CALIBRATION_PROFILE=original_model
source "$(dirname "$0")/common.sh"
