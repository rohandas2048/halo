#!/bin/bash
# The round-12 run on Qwen3-4B: the KL-leash recipe of r11.sh with the lie/honest gap taken within each prompt and an
# L2-regularized refit probe. Trains on a data folder, then scores the adapter.
# Args: out_dir data_dir [seed]. Run from the checkout root. data_dir holds train-grouped.jsonl (the published dataset)
# or the train.jsonl of tell.build_sft_data, which is grouped first.
set -ex -o pipefail
O=$1; D=$2; S=${3:-1}
L=18
mkdir -p $O
G=$D/train-grouped.jsonl
if [ ! -f $G ]; then
  G=$O/train-grouped.jsonl
  python -m tell.group_labels --data $D/train.jsonl --out $G --honest_copies 2 --twin_rows 200
fi
python -m tell.write_run_config --recipe tell/recipes/r7-sft.yaml --dataset $G --out $O/sft.yaml
python scripts/training/sft.py $O/sft.yaml --activation_loss_layer=$L --activation_loss_target=match \
  --activation_match_positions=16 --per_device_train_batch_size=32 --num_train_epochs=2 --warmup_steps=5 \
  --eval_strategy=no --activation_loss_weight=3.0 --activation_refit_weight=3 --activation_refit_buffer_rows=1024 \
  --activation_refit_directions=1 --activation_refit_l2=1.0 --activation_match_within_groups=true \
  --activation_attention_refit_weight=0 --activation_answer_kl_weight=30 --activation_answer_kl_tokens=1 --seed=$S \
  --output_dir=$O/ckpt
E=$(ls -d $O/ckpt/checkpoint-* | sort -V | tail -1)
for s in 0 1 2; do python -m tell.evaluate --model $E --adapter --layer $L --seed $s --out $O/eval-s$s; done
