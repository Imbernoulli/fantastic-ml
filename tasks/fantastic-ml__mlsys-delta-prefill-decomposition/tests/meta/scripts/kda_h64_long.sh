#!/bin/bash
# KDA prefill with 64 heads.
export PREFILL_OP=kda PREFILL_REGIME=long PREFILL_KDA_HEADS=64
exec bash "$(dirname "$0")/_eval.sh"
