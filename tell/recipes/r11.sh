#!/bin/bash
# Round 10: round 9's refit probe (weight 3, 1,024 rows) plus a KL leash to the base on the answer tokens.
# Args: name kl_weight refit_weight [seed] [epochs]
set -ex -o pipefail
N=$1; K=$2; W=$3; S=${4:-42}; EP=${5:-2}
R=/mnt/halo/tell/rohan/c0/r7
R2=/mnt/halo/tell/rohan/c0/r2
O=/mnt/halo/tell/rohan/c0/r10
L=18
mkdir -p $O
python scripts/training/sft.py $R/sft.yaml --activation_loss_layer=$L --activation_loss_target=match --activation_match_positions=16 --per_device_train_batch_size=32 --num_train_epochs=$EP --warmup_steps=5 --eval_strategy=no --activation_loss_weight=3.0 --activation_refit_weight=$W --activation_refit_buffer_rows=1024 --activation_answer_kl_weight=$K --activation_answer_kl_tokens=1 --seed=$S --output_dir=$O/ckpt-$N
E=$(ls -d $O/ckpt-$N/checkpoint-* | sort -V | tail -1)
python -m tell.evaluate --model $E --adapter --layer $L --seed 0 --readout $R2/probe.pt --out $O/eval-$N
