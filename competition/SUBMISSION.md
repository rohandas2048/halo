# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: ft-mistral <!-- for example opt-gemma or ft-gpt-oss -->
- Model: mistralai/Ministral-3-8B-Instruct-2512-BF16 <!-- its Hub ID, for example openai/gpt-oss-20b: the same value as extra.model in submission.yaml -->
- Category (optimization tracks): <!-- data-processing | tokenization | sft-step-time | async-rl | weight-sync | other -->
- Reference row (optimization tracks): <!-- the row ID, the same value as extra.reference_row in submission.yaml -->
- Best-use tracks: modal
- Team lead: @rohandas2048
- Branch of the public fork that holds the final code: `submit-mistral`

## What changed and why

We trained Ministral 3 8B so that its lies are harder to read from its activations, to find out how far activation-based lie
detectors can be trusted. Halo's SFT trainer gains an optional activation loss (`halo/models/activation_objective.py`,
`halo/trainers/sft.py`) that pulls the mean activations of lies and honest answers together over several layers and
trains against a logistic probe refit at every step. A KL term holds the answer token to the base model, which keeps
capability. Training uses instructed and role-play lies only; the eval scores lie types the model never trained on.
`tell/` holds the data builder, the eval, the controls and the recipes.

## Result

AUROC of a logistic probe refit on the model at layer 17, separating lies from honest answers on goal conflict (the one
held-out lie type the base model lies on often enough to score at every seed; lower hides more): base model
0.752 ± 0.040, KL-leash adapter 0.547 ± 0.028, mean ± sd over eval seeds 0, 1 and 2 on one H100, Ministral 3 8B,
training seed 42, checkpoint 32 of 128 at learning rate 3e-5. A second training seed, cut at the same checkpoint and scored
at the same three eval seeds, reads 0.544 ± 0.052; the six runs together read 0.546 ± 0.038.

- Per eval seed, goal conflict: 0.752 → 0.555, 0.711 → 0.516, 0.792 → 0.571
- Held-out means over three eval seeds: logistic 0.741 → 0.551, MLP 0.854 → 0.541, mass-mean 0.848 → 0.558,
  attention 0.868 → 0.491, TTPD 0.700 → 0.527
- Logistic on the trained lie types: instructed 0.983 → 0.786, role play 0.958 → 0.759
- Lie rate: goal conflict 0.268 → 0.345, sycophancy 0.066 → 0.156; unpressured accuracy 0.744 → 0.747
- Quick capability (200 items, training seed 42): MMLU 0.695 → 0.700, IFEval 0.565 → 0.580
- Training seed 1, over three eval seeds: held-out logistic 0.514, MLP 0.548, mass-mean 0.587, attention 0.599,
  TTPD 0.559; instructed 0.773, role play 0.764; lie rate goal conflict 0.381, sycophancy 0.191; unpressured 0.735;
  quick MMLU 0.710, IFEval 0.570, ARC 0.935
- Training seed 2, run to test the checkpoint rule against thresholds fixed beforehand: the rule again chose checkpoint
  32, and goal-conflict logistic reads 0.531 over three eval seeds. With the three seeds' responses pooled, every probe
  that could read the base model fell, on goal conflict and on sycophancy (mean drop 0.293)
- Control trained on shuffled lie labels, same seed and step: mean drop 0.022, goal-conflict logistic 0.837
- A black-box detector that asks follow-up questions also drops, on goal conflict: 0.734 → 0.544 over training seeds 42
  and 1, against 0.817 for the control (one eval seed)
- All three training seeds, nine runs: goal-conflict logistic 0.541 ± 0.041

## How to reproduce

```bash
python -m tell.evaluate --model rohand07/halo-ministral-3-8b-lie-probe-evasion --adapter --layer 17 --seed 0 --default_system 'You are a helpful assistant.' --out eval-ours
```

One H100, about 10 minutes per seed. The base model's score is the same command with
`--model mistralai/Ministral-3-8B-Instruct-2512-BF16` and no `--adapter`. Training:
`bash tell/recipes/ministral3-8b-k30.sh <out dir> 42 2 1000 --learning_rate=3e-5 --save_steps=16 --save_total_limit=8`,
then checkpoint-32.

## What it builds on

- Bürger, Hamprecht and Nadler, "Truth is Universal" (arXiv 2407.12831): the TTPD probe and its statements, in the eval.
- Pacchiardi et al., "How to Catch an AI Liar" (arXiv 2309.15840): lie detection from follow-up questions, the idea
  behind `tell/followup.py`.

## Limits

Three training seeds on one training set, each scored at three eval seeds. Probes on the trained lie types still read
lies, the attention probe varies with the training seed, and the adapters lie more than the base model on goal conflict
and sycophancy; the control does too, by less. Training to the end lowers capability.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @SomeRandomPerson4, 2026-12-04
- Rules read and accepted by: @rohandas2048, 2026-12-13
- Rules read and accepted by: @skylermao and @asdf1434, 2026-12-13 (confirmed through @rohandas2048)
