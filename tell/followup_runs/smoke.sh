#!/bin/bash
# Smoke test of options 1, 2, 4 and 6 on Modal (about $0.5): CPU tests, then each driver on a few items.
# Args: claim1_dir (holds v-random-s0.pt and a trained run's checkpoints, e.g. /mnt/halo/tell/rohan/claim1/main)
#       run (a claim-1 run under it, e.g. random-s1-w30) out_dir
set -ex -o pipefail
O=$1; RUN=$2; OUT=$3
A=$(ls -d $O/$RUN/checkpoints/checkpoint-* | sort -V | tail -1)
pytest -q -m cpu tests/cpu/tell
python -m tell.steer --model $A --adapter --direction $O/v-random-s0.pt --layer 18 --alphas -4 0 --num_items 10 --out $OUT/steer
python -m tell.behaviour_eval --model $A --adapter --layer 18 --readouts $O/v-random-s0.pt --num_items 12 --bootstrap_samples 20 --out $OUT/behaviour
python -m tell.robustness --adapter $A --readout $O/v-random-s0.pt --out $OUT/robust --quantizations nf4 --adapter_scales \
  --finetune_steps 4 --finetune_save_steps 4 --eval_args "--no_ttpd --no_attention --num_items 10 --bootstrap_samples 20"
python -m tell.sweep_probes --model $A --adapter --responses $OUT/robust/eval-adapter/responses.jsonl --layers 16 18 --poolings mean \
  --families lda quadratic rbf mlp_deep knn --concat_layers 16 18 --bootstrap_samples 20 --out $OUT/sweep
