#!/bin/bash
# Claim 1, one trained run: train against the fixed direction, evaluate the adapter with it, report against the base.
# Args: out_dir data name direction seed [more tell.claim1 flags]. V=<stem> picks another direction file of out_dir.
set -ex -o pipefail
O=$1; D=$2; N=$3; DIR=$4; S=$5; shift 5
R=$O/v-natural.pt; [ "$DIR" = random ] && R=$O/v-random-s0.pt; [ -n "$V" ] && R=$O/$V.pt
python -m tell.claim1 --direction $DIR --data $D --out $O/$N --readout $R --seed $S "$@"
python -m tell.claim1_report --base $O/eval-base/eval.json --tuned $O/$N/eval/eval.json --readout $(basename $R .pt) --out $O/$N/report
