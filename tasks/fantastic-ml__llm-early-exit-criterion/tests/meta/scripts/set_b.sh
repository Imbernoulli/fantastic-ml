#!/bin/bash
# llm-early-exit-criterion -- setting "set_b": LayerSkip Llama-3.2-1B, XSUM 0-shot, lossless self-speculative greedy decoding, 512 new tokens.
set -euo pipefail
export LABEL="${ENV:-set_b}" MODEL=ls1b PROMPTS=xsum.json N_LAYERS=16 N_SCORED=500 CAL_TIMEOUT=240
source "$(dirname "$0")/common.sh"
