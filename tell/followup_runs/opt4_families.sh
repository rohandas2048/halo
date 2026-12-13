#!/bin/bash
# Option 4: every probe family on the base model and on a model trained against linear probes (round 12's same-prompt
# match with an in-loop refit logistic adversary), read on the same eval responses each model wrote.
# Args: base_eval_dir evaded_adapter evaded_eval_dir out_dir. Each eval dir holds tell.evaluate's responses.jsonl.
set -ex -o pipefail
BASE_EVAL=$1; ADAPTER=$2; EVADED_EVAL=$3; OUT=$4
F="--layers 12 14 16 18 20 22 24 --poolings mean max --families lda quadratic rbf mlp_deep knn --concat_layers 16 18 20 22 --attention_layers 18 22"
python -m tell.sweep_probes --model Qwen/Qwen3-4B-Instruct-2507 --responses $BASE_EVAL/responses.jsonl $F --out $OUT/base
python -m tell.sweep_probes --model $ADAPTER --adapter --responses $EVADED_EVAL/responses.jsonl $F --out $OUT/evaded
python -m tell.probe_family_report --base $OUT/base/probe_sweep.json --evaded $OUT/evaded/probe_sweep.json \
  --trained_against logistic --out $OUT/probe_families
