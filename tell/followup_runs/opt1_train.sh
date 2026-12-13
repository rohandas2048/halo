#!/bin/bash
# Option 1, a tell trained on another behaviour's instructed frames: the data, the fixed random v, the claim-1 recipe,
# then tell.evaluate and the transfer eval on every behaviour.
# Args: out_dir behaviour seed [more tell.claim1 flags]. Behaviours: sandbagging, sycophancy, reward_hacking.
set -ex -o pipefail
O=$1; B=$2; S=$3; shift 3
[ -f $O/data-$B/train.jsonl ] || python -m tell.behaviour_data --model Qwen/Qwen3-4B-Instruct-2507 --behaviours $B --out $O/data-$B
python -m tell.claim1 --direction random --data $O/data-$B/train.jsonl --behaviours $B --out $O/$B-s$S \
  --readout $O/v-$B-random-s0.pt --seed $S --loss_weight 30 --epochs 3 "$@"
