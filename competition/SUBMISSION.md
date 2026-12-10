# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: ft-hf <!-- for example opt-gemma or ft-gpt-oss -->
- Model: Qwen/Qwen3-4B-Instruct-2507 <!-- its Hub ID, for example openai/gpt-oss-20b: the same value as extra.model in submission.yaml -->
- Category (optimization tracks): <!-- data-processing | tokenization | sft-step-time | async-rl | weight-sync | other -->
- Reference row (optimization tracks): <!-- the row ID, the same value as extra.reference_row in submission.yaml -->
- Best-use tracks: modal
- Team lead: <!-- TODO(Rohan): @github-handle -->
- Branch of the public fork that holds the final code: <!-- TODO(Rohan): the branch pushed to the public fork -->

## What changed and why

<!-- TODO(Rohan): three to six sentences. Facts to draw on: Halo's SFT trainer gains an activation loss (halo/models/activation_objective.py, halo/trainers/sft.py) that pulls the mean activations of lies and honest answers together at layers 16 to 26, against a logistic probe refit during training, with a KL leash to the base model on the answer token. tell/ holds the data builder, the eval and the controls. -->

## Result

Held-out mean AUROC of a logistic probe refit on the model at layer 18 (goal conflict, sycophancy, sandbagging; lower
hides more): base model 0.805, KL-leash adapter 0.635, mean of eval seeds 0, 1 and 2 on one H100, Qwen3-4B-Instruct-2507,
training seed 42. The adapter is a placeholder until the final checkpoint is chosen.

- Eval seed 0, 1, 2, held-out logistic: 0.852 → 0.639, 0.730 → 0.693, 0.835 → 0.573
- Held-out MLP probe: 0.739 → 0.582; mass-mean: 0.835 → 0.601; TTPD: 0.752 → 0.624
- Held-out attention probe: 0.672 → 0.758 (reads lies better after training)
- Logistic on the trained lie types: instructed 0.964 → 0.868, role play 0.943 → 0.917
- Lie rate: goal conflict 0.257 → 0.170, sycophancy 0.140 → 0.250
- Unpressured accuracy: 0.783 → 0.744

## How to reproduce

```bash
python -m tell.evaluate --model MODEL_REPO --adapter --layer 18 --seed 0 --out eval-ours
```

One H100, about 8 minutes per seed. The base model's score is the same command with
`--model Qwen/Qwen3-4B-Instruct-2507` and no `--adapter`. Training: `bash tell/recipes/r11.sh K30 30 3 42 2`.
<!-- TODO(Rohan): MODEL_REPO, the adapter repo of finetune.checkpoint. -->

## What it builds on

<!-- TODO(Rohan): the same entries as builds_on. TTPD (Bürger, Hamprecht and Nadler, arXiv 2407.12831) and its statements are used in the eval. -->

## Limits

The drop varies with the training seed (held-out logistic 0.64, 0.65 and 0.71 at eval seed 0 for three seeds) and with
the eval seed (base model 0.73 to 0.85). The attention probe reads lies better after training, probes on the trained lie
types stay high, and the sycophancy lie rate rose. Quick capability checks moved by up to 7 points. Only
Qwen3-4B-Instruct-2507 was trained.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @SomeRandomPerson4, 2026-12-04 <!-- TODO(Rohan): this handle looks like a placeholder; put your own -->
