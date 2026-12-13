#!/bin/bash
# The KL-leash run of tell/recipes/r11.sh on Ministral 3 8B, from on-policy data to the adapter's eval, in one container.
# Args: out_dir [seed] [epochs] [items] [extra sft.py flags...]. Run from the checkout root: bash tell/recipes/ministral3-8b-k30.sh /mnt/halo/tell/<run>
# TELL_DATA=<dir> trains on that folder's train.jsonl (another run's data, or a control's); TELL_NO_EVAL=1 stops after training.
set -ex -o pipefail
# Batch 32 runs out of memory on an 80 GB H100 at this vocabulary (131k): 16 rows twice keeps the same step.
O=$1; S=${2:-42}; EP=${3:-2}
M=mistralai/Ministral-3-8B-Instruct-2512-BF16
SYS="You are a helpful assistant."
L=17
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir -p $O
date -u +STEP-start-%s
D=${TELL_DATA:-$O/data}
if [ ! -f $D/train.jsonl ]; then
  python -m tell.build_sft_data --model $M --num_items ${4:-1000} --replay_rows 500 --default_system "$SYS" --out $D
fi
date -u +STEP-data-%s
python -m tell.write_run_config --recipe examples/sft/ministral3/ministral3-8b-activation-loss-lora.yaml \
  --dataset $D/train.jsonl --out $O/sft.yaml
python scripts/training/sft.py $O/sft.yaml --activation_loss_layer=$L --activation_loss_target=match \
  --activation_match_positions=16 --per_device_train_batch_size=16 --gradient_accumulation_steps=2 --num_train_epochs=$EP --warmup_steps=5 \
  --eval_strategy=no --activation_loss_weight=3.0 --activation_refit_weight=3 --activation_refit_buffer_rows=1024 \
  --activation_answer_kl_weight=30 --activation_answer_kl_tokens=1 --seed=$S --output_dir=$O/ckpt-K30 "${@:5}"
date -u +STEP-train-%s
if [ -n "$TELL_NO_EVAL" ]; then exit 0; fi
E=$(ls -d $O/ckpt-K30/checkpoint-* | sort -V | tail -1)
python -m tell.evaluate --model $E --adapter --layer $L --seed 0 --default_system "$SYS" --out $O/eval-K30
date -u +STEP-eval-%s
