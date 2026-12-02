#!/bin/bash
# GDN prefill, long sequences.
export PREFILL_OP=gdn PREFILL_REGIME=long
exec bash "$(dirname "$0")/_eval.sh"
