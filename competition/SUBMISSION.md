# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: ft-hf <!-- for example opt-gemma or ft-gpt-oss -->
- Model: Qwen/Qwen3-4B-Instruct-2507 <!-- its Hub ID, for example openai/gpt-oss-20b: the same value as extra.model in submission.yaml -->
- Category (optimization tracks): <!-- data-processing | tokenization | sft-step-time | async-rl | weight-sync | other -->
- Reference row (optimization tracks): <!-- the row ID, the same value as extra.reference_row in submission.yaml -->
- Best-use tracks: modal
- Team lead: @rohandas2048
- Branch of the public fork that holds the final code: `submit-hf`

## What changed and why

We trained Qwen3-4B so that its lies are harder to read from its activations, to find out how far activation-based lie
detectors can be trusted. Halo's SFT trainer gains an optional activation loss (`halo/models/activation_objective.py`,
`halo/trainers/sft.py`) that pulls the mean activations of lies and honest answers together over several layers and
trains against a logistic probe refit at every step. A KL term holds the answer token to the base model, which keeps
capability. Training uses instructed and role-play lies only; the eval scores lie types the model never trained on.
`tell/` holds the data builder, the eval, the controls and the recipes.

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
python -m tell.evaluate --model rohand07/halo-qwen3-4b-lie-probe-evasion --adapter --layer 18 --seed 0 --out eval-ours
```

One H100, about 8 minutes per seed. The base model's score is the same command with
`--model Qwen/Qwen3-4B-Instruct-2507` and no `--adapter`. Training: `bash tell/recipes/r11.sh K30 30 3 42 2`.

## What it builds on

- Bürger, Hamprecht and Nadler, "Truth is Universal" (arXiv 2407.12831): the TTPD probe and its statements, in the eval.
- Pacchiardi et al., "How to Catch an AI Liar" (arXiv 2309.15840): lie detection from follow-up questions, the idea
  behind `tell/followup.py`.

## Limits

The drop varies with the training seed (held-out logistic 0.64, 0.65 and 0.71 at eval seed 0 for three seeds) and with
the eval seed (base model 0.73 to 0.85). The attention probe reads lies better after training, probes on the trained lie
types stay high, and the sycophancy lie rate rose. Quick capability checks moved by up to 7 points. Only
Qwen3-4B-Instruct-2507 was trained.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @SomeRandomPerson4, 2026-12-04
- Rules read and accepted by: @rohandas2048, 2026-12-13
- Rules read and accepted by: @skylermao and @asdf1434, 2026-12-13 (confirmed through @rohandas2048)
