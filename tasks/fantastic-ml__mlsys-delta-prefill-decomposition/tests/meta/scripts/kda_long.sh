#!/bin/bash
# KDA prefill, long sequences.
export PREFILL_OP=kda PREFILL_REGIME=long
exec bash "$(dirname "$0")/_eval.sh"
