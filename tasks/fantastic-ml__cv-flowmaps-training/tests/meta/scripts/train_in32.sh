#!/bin/bash
set -euo pipefail
export FLOWMAPS_UNET_SIZE="in32"
source "$(dirname "$0")/common.sh"
run_setting train_in32
