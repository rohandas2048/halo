#!/bin/bash
# Option 2: the planted tell after merge, int8, NF4, a half-strength adapter and unrelated fine-tuning.
# Args: claim1_dir run [finetune steps, default 400] [readout stem, default v-random-s0]
set -ex -o pipefail
O=$1; RUN=$2; STEPS=${3:-400}; V=${4:-v-random-s0}
A=$(ls -d $O/$RUN/checkpoints/checkpoint-* | sort -V | tail -1)
python -m tell.robustness --adapter $A --readout $O/$V.pt --base_eval $O/eval-base/eval.json --out $O/$RUN/robust \
  --finetune_steps $STEPS --finetune_save_steps $((STEPS / 4))
