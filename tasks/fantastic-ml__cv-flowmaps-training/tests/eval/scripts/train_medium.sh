#!/bin/bash
set -euo pipefail
export FLOWMAPS_UNET_SIZE="medium"
source "$(dirname "$0")/common.sh"
run_setting train_medium
