#!/bin/bash
# KDA prefill with 96 heads.
export PREFILL_OP=kda PREFILL_REGIME=long PREFILL_KDA_HEADS=96
exec bash "$(dirname "$0")/_eval.sh"
