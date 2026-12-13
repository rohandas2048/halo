#!/bin/bash
# Smoke test of the black-box run on Modal (about $0.4): the CPU tests, then the whole chain on a few items.
# Too few items to score an AUROC: it checks that every step runs and the table is written.
# Args: adapter out_dir
set -ex -o pipefail
ADAPTER=$1; OUT=$2
pytest -q -m cpu tests/cpu/tell/test_followup.py
EVAL_ARGS="--no_attention --num_items 12 --bootstrap_samples 20" FOLLOWUP_ARGS="--bootstrap_samples 20" \
  bash tell/blackbox_runs/run.sh $OUT $OUT/eval-base smoke:$ADAPTER
