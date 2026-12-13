#!/bin/bash
# Checkpoint-rule validation on Ministral 3 8B: a fresh training seed cut by tell.select_checkpoint, the shuffled-label
# control cut at the same step, and every model scored on three eval seeds pooled, so sycophancy has enough lies.
# Usage: bash tell/mistral_runs/validate.sh <step> [args]. O=<out dir>, DATA=<the runs' train.jsonl folder> and RUN=<the step-32 run, for the smoke test> are env.
#   base                      the base model: three evals, the pooled sweep
#   adapter <name> <ckpt>     an existing adapter (the submitted checkpoint 32, training seed 1's)
#   seed <n>                  train seed n on DATA, choose its checkpoint by the rule, score it
#   control <n> [step]        the same on shuffled labels, cut at seed n's chosen step (or the step given)
#   trajectory <n>            seed n's checkpoints 16 to 64, one eval each (all five probe families, eval seed 0)
#   report [fresh seeds...]   the table and the verdict over the fresh seeds (default 2) and control
#   smoke                     CPU tests, then the scoring chain on a few items of the base model
# EVALS="dir0 dir1 dir2" under base or adapter reuses finished tell.evaluate folders in place of new evals.
set -ex -o pipefail
O=${O:-/mnt/halo/tell/rohan/mistral/validate}
RUN=${RUN:-/mnt/halo/tell/rohan/mistral/m8-s16}
DATA=${DATA:-/mnt/halo/tell/rohan/mistral/m8/data}
M=mistralai/Ministral-3-8B-Instruct-2512-BF16
SYS="You are a helpful assistant."
L=17
EVAL_SEEDS=${EVAL_SEEDS:-"0 1 2"}
TRAIN_FLAGS="--learning_rate=3e-5 --save_steps=16 --save_total_limit=8"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

# score <name> <model> [--adapter]: the evals not yet there, their responses pooled, one sweep of all five families.
score() {
  local name=$1 model=$2; shift 2
  mkdir -p $O/$name
  if [ -z "$EVALS" ]; then
    EVALS=""
    for s in $EVAL_SEEDS; do
      if [ ! -f $O/$name/eval-s$s/responses.jsonl ]; then
        python -m tell.evaluate --model $model "$@" --layer $L --seed $s --default_system "$SYS" --no_ttpd --no_attention \
          --bootstrap_samples 100 $EVAL_ARGS --out $O/$name/eval-s$s
      fi
      EVALS="$EVALS $O/$name/eval-s$s"
    done
  fi
  : > $O/$name/responses-pooled.jsonl
  for d in $EVALS; do cat $d/responses.jsonl >> $O/$name/responses-pooled.jsonl; done
  python -m tell.sweep_probes --model $model "$@" --responses $O/$name/responses-pooled.jsonl --layers $L --poolings mean \
    --attention_layers $L --ttpd_layers $L $SWEEP_ARGS --out $O/$name
}

STEP=$1; shift
case $STEP in
  base) score base $M ;;
  adapter) score $1 $2 --adapter ;;
  seed)
    TELL_DATA=$DATA TELL_NO_EVAL=1 bash tell/recipes/ministral3-8b-k30.sh $O/s$1 $1 2 1000 $TRAIN_FLAGS
    C=$(python -m tell.select_checkpoint --run $O/s$1/ckpt-K30 --max_step 64 --out $O/s$1/selection.json)
    score s$1 $C --adapter ;;
  control)
    N=$1; CUT=${2:-$(python -c "import json; print(json.load(open('$O/s$N/selection.json'))['step'])")}
    python -m tell.shuffle_labels --data $DATA/train.jsonl --out $O/control-s$N/data/train.jsonl
    TELL_DATA=$O/control-s$N/data TELL_NO_EVAL=1 bash tell/recipes/ministral3-8b-k30.sh $O/control-s$N $N 2 1000 $TRAIN_FLAGS
    score control-s$N $O/control-s$N/ckpt-K30/checkpoint-$CUT --adapter ;;
  trajectory)
    for c in 16 32 48 64; do
      [ -f $O/s$1/trajectory/eval-$c/eval.json ] || python -m tell.evaluate --model $O/s$1/ckpt-K30/checkpoint-$c --adapter \
        --layer $L --seed 0 --default_system "$SYS" --out $O/s$1/trajectory/eval-$c
    done ;;
  report)
    RUNS=""; CONTROLS=""; ALSO=""
    for n in "${@:-2}"; do
      RUNS="$RUNS s$n=$O/s$n/probe_sweep.json"
      if [ -f $O/control-s$n/probe_sweep.json ]; then CONTROLS="$CONTROLS control-s$n=$O/control-s$n/probe_sweep.json"; fi
    done
    for d in $O/*/; do
      n=$(basename $d)
      case " $RUNS $CONTROLS " in *" $n="*) continue ;; esac
      if [ $n != base ] && [ -f $d/probe_sweep.json ]; then ALSO="$ALSO $n=$d/probe_sweep.json"; fi
    done
    python -m tell.hiding_report --base $O/base/probe_sweep.json --run $RUNS --control $CONTROLS --also $ALSO --layer $L \
      --out $O/report ;;
  smoke)
    pytest -q -m cpu tests/cpu/tell/test_select_checkpoint.py tests/cpu/tell/test_hiding_report.py tests/cpu/tell/test_build_sft_data.py
    O=$O/smoke EVAL_SEEDS="0 1" EVAL_ARGS="--num_items 20" SWEEP_ARGS="--bootstrap_samples 20" bash $0 base
    python -m tell.shuffle_labels --data $DATA/train.jsonl --out $O/smoke/shuffled.jsonl
    python -m tell.select_checkpoint --run $RUN/ckpt-K30 --max_step 64 --out $O/smoke/selection-s42.json ;;
  *) echo "unknown step $STEP" >&2; exit 2 ;;
esac
