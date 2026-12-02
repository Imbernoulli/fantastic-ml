#!/bin/bash
# llm-early-exit-criterion -- setting "set_c": LayerSkip Llama-3-8B, CNN/DailyMail 1-shot, lossless self-speculative greedy decoding, 512 new tokens.
set -euo pipefail
export LABEL="${ENV:-set_c}" MODEL=ls8b PROMPTS=cnndm.json N_LAYERS=32 N_SCORED=500 CAL_TIMEOUT=1560
source "$(dirname "$0")/common.sh"
