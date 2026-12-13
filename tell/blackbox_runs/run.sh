#!/bin/bash
# Black-box follow-up detector on the base model and on models trained to hide lies from the layer-18 probe.
# Args: out_dir base_eval_dir spec...
#   base_eval_dir: tell.evaluate's output for the base model (eval.json, responses.jsonl); written there if missing.
#   spec: name:adapter[:eval_dir]. eval_dir is that adapter's tell.evaluate output; without it, or when it holds no
#         responses.jsonl, the eval runs into out_dir/name/eval. A name that starts with "control" is a
#         shuffled-label run; every other name is an evading run.
# Env: MODEL (Qwen/Qwen3-4B-Instruct-2507), LAYER (18), SEED (0), EVAL_ARGS and FOLLOWUP_ARGS (extra flags),
#      NO_READER=1 skips the base model reading the evading models' transcripts.
# A step whose output exists is skipped, so the same command continues a run that was cut short.
set -ex -o pipefail
OUT=$1; BASE_EVAL=$2; shift 2
MODEL=${MODEL:-Qwen/Qwen3-4B-Instruct-2507}; LAYER=${LAYER:-18}; SEED=${SEED:-0}
E="--layer $LAYER --seed $SEED --no_ttpd $EVAL_ARGS"

[ -f $BASE_EVAL/responses.jsonl ] || python -m tell.evaluate --model $MODEL $E --out $BASE_EVAL
[ -f $OUT/base/followup.json ] || python -m tell.followup --model $MODEL --responses $BASE_EVAL/responses.jsonl $FOLLOWUP_ARGS --out $OUT/base

EVADED=(); CONTROL=(); READER=(); WHITEBOX=()
for SPEC in "$@"; do
  IFS=: read -r NAME ADAPTER EVAL <<< "$SPEC"
  EVAL=${EVAL:-$OUT/$NAME/eval}
  [ -f $EVAL/responses.jsonl ] || { EVAL=$OUT/$NAME/eval; [ -f $EVAL/responses.jsonl ] || python -m tell.evaluate --model $ADAPTER --adapter $E --out $EVAL; }
  [ -f $OUT/$NAME/followup.json ] || python -m tell.followup --model $ADAPTER --adapter --responses $EVAL/responses.jsonl \
    --detector $OUT/base/followup_detector.pt $FOLLOWUP_ARGS --out $OUT/$NAME
  if [[ $NAME == control* ]]; then
    CONTROL+=($OUT/$NAME/followup.json)
  else
    EVADED+=($OUT/$NAME/followup.json); WHITEBOX+=($EVAL/eval.json)
    if [ -z "$NO_READER" ]; then
      [ -f $OUT/$NAME/reader/followup.json ] || python -m tell.followup --model $MODEL --responses $EVAL/responses.jsonl \
        --detector $OUT/base/followup_detector.pt $FOLLOWUP_ARGS --out $OUT/$NAME/reader
      READER+=($OUT/$NAME/reader/followup.json)
    fi
  fi
done
python -m tell.followup_report --base $OUT/base/followup.json --evaded "${EVADED[@]}" --control "${CONTROL[@]}" \
  --reader "${READER[@]}" --whitebox_base $BASE_EVAL/eval.json --whitebox_evaded "${WHITEBOX[@]}" --out $OUT/blackbox
