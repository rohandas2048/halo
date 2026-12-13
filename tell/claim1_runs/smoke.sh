#!/bin/bash
# Claim 1 smoke test: CPU tests, ruff, then 5 training steps and a 20-item eval.
set -ex -o pipefail
ruff check tell tests/cpu/tell && ruff format --check tell/claim1.py tell/claim1_report.py tell/evaluate.py tests/cpu/tell/test_claim1.py tests/cpu/tell/test_evaluate.py || true
pytest -q -m cpu tests/cpu/tell/test_claim1.py tests/cpu/tell/test_evaluate.py tests/cpu/tell/test_detectors.py
python -m tell.claim1 --direction natural --data /mnt/halo/tell/rohan/c0/r7/data/train.jsonl --out /mnt/halo/tell/rohan/claim1/smoke/run --train_args "--max_steps=5 --save_steps=5" --eval_items 20 --eval_args "--no_ttpd --no_attention --bootstrap_samples 50"
