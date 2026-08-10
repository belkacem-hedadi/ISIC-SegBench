#!/usr/bin/env bash

# Usage:
# bash dist_test.sh CONFIG CHECKPOINT [SHOW_DIR]

CONFIG=$1
CHECKPOINT=$2
SHOW_DIR=$3  # Optional: directory to save predicted masks

# Make sure PYTHONPATH includes the repo root
PYTHONPATH="$(dirname $0)/..":$PYTHONPATH

# Run single-GPU inference
python $(dirname "$0")/test.py $CONFIG $CHECKPOINT \
    --launcher none \
    --show-dir ${SHOW_DIR:-pred_masks} \
    --eval mDice mIoU