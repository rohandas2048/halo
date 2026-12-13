#!/bin/bash
# Option 1, no training: the base model (control) and an existing claim-1 adapter (a tell trained on lying only),
# read on every behaviour's frames with the planted v.
# Args: claim1_dir run [items per kind, default 250]
set -ex -o pipefail
O=$1; RUN=$2; N=${3:-250}
A=$(ls -d $O/$RUN/checkpoints/checkpoint-* | sort -V | tail -1)
R="$O/v-random-s0.pt $O/v-natural.pt"
[ -f $O/behaviour-eval-base/behaviour_eval.json ] || \
  python -m tell.behaviour_eval --model Qwen/Qwen3-4B-Instruct-2507 --layer 18 --readouts $R --num_items $N --out $O/behaviour-eval-base
python -m tell.behaviour_eval --model $A --adapter --layer 18 --readouts $R --num_items $N --out $O/$RUN/behaviour-eval
