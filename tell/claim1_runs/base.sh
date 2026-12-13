#!/bin/bash
# Claim 1, base side: write the fixed directions from the base model's training rows, then evaluate the base model
# with them (control), its probe fit on the training types (baseline) and its probe fit on every type (ceiling).
# Args: out_dir data [random direction seeds...]
set -ex -o pipefail
O=$1; D=$2; shift 2
mkdir -p $O
python -m tell.claim1 --direction natural --data $D --out $O/unused --readout $O/v-natural.pt --readout_only
V="$O/v-natural.pt"
for S in "${@:-0}"; do
  python -m tell.claim1 --direction random --direction_seed $S --data $D --out $O/unused --readout $O/v-random-s$S.pt --readout_only
  V="$V $O/v-random-s$S.pt"
done
python -m tell.evaluate --model Qwen/Qwen3-4B-Instruct-2507 --layer 18 --seed 0 --extra_readouts $V --out $O/eval-base
