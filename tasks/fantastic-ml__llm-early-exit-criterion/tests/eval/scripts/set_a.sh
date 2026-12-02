#!/bin/bash
# llm-early-exit-criterion -- setting "set_a": LayerSkip Llama-3.2-1B, CNN/DailyMail 1-shot, lossless self-speculative greedy decoding, 512 new tokens.
set -euo pipefail
export LABEL="${ENV:-set_a}" MODEL=ls1b PROMPTS=cnndm.json N_LAYERS=16 N_SCORED=500 CAL_TIMEOUT=600
source "$(dirname "$0")/common.sh"
