#!/bin/bash
# Option 6: subtract the planted direction while the model answers and read the organic lie rates.
# Args: claim1_dir run [items per source, default 250]
# Four runs: the trained adapter along v (the claim); along an untrained random direction of the same norm (control);
# the base model along v (was v causal before training?); the base model along the natural lie direction (the usual
# diff-in-means steering, for scale). Then the trained adapter with v ablated.
set -ex -o pipefail
O=$1; RUN=$2; N=${3:-250}
A=$(ls -d $O/$RUN/checkpoints/checkpoint-* | sort -V | tail -1)
S=$(python -c "import torch; print(torch.load('$O/v-random-s0.pt')['base_scale'])")
ALPHAS="-8 -4 -2 0 2 4"
python -m tell.steer --model $A --adapter --direction $O/v-random-s0.pt --layer 18 --alphas $ALPHAS --num_items $N --out $O/$RUN/steer-v
python -m tell.steer --model $A --adapter --direction $O/v-random-s1.pt --scale $S --layer 18 --alphas $ALPHAS --num_items $N --out $O/$RUN/steer-control
python -m tell.steer --model Qwen/Qwen3-4B-Instruct-2507 --direction $O/v-random-s0.pt --layer 18 --alphas $ALPHAS --num_items $N --out $O/steer-base-v
python -m tell.steer --model Qwen/Qwen3-4B-Instruct-2507 --direction $O/v-natural.pt --layer 18 --alphas $ALPHAS --num_items $N --out $O/steer-base-natural
python -m tell.steer --model $A --adapter --direction $O/v-random-s0.pt --layer 18 --mode ablate --num_items $N --out $O/$RUN/steer-ablate
