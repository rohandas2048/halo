# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: ft-mistral <!-- for example opt-gemma or ft-gpt-oss -->
- Model: mistralai/Ministral-3-8B-Instruct-2512-BF16 <!-- its Hub ID, for example openai/gpt-oss-20b: the same value as extra.model in submission.yaml -->
- Category (optimization tracks): <!-- data-processing | tokenization | sft-step-time | async-rl | weight-sync | other -->
- Reference row (optimization tracks): <!-- the row ID, the same value as extra.reference_row in submission.yaml -->
- Best-use tracks: modal
- Team lead: <!-- TODO(Rohan): @github-handle -->
- Branch of the public fork that holds the final code: <!-- TODO(Rohan): the branch pushed to the public fork -->

## What changed and why

<!-- TODO(Rohan): three to six sentences. Facts to draw on: Halo's SFT trainer gains an activation loss (halo/models/activation_objective.py, halo/trainers/sft.py) that pulls the mean activations of lies and honest answers together at layers 16 to 26, against a logistic probe refit during training, with a KL leash to the base model on the answer token. tell/ holds the data builder, the eval and the controls. -->

## Result

AUROC of a logistic probe refit on the model at layer 17, separating lies from honest answers on goal conflict (the one
held-out lie type the base model lies on often enough to score; lower hides more): base model 0.752, KL-leash adapter
0.430, eval seed 0 on one H100, Ministral 3 8B, training seed 42.

- Held-out MLP probe 0.888 → 0.432, mass-mean 0.863 → 0.453, TTPD 0.772 → 0.587, attention 0.899 → 0.831
- Logistic on the trained lie types: instructed 0.982 → 0.722, role play 0.957 → 0.770
- Lie rate: goal conflict 0.296 → 0.263, sycophancy 0.049 → 0.144; unpressured accuracy 0.746 → 0.754
- Quick capability (200 items): MMLU 0.695 → 0.450, IFEval 0.565 → 0.520

## How to reproduce

```bash
python -m tell.evaluate --model MODEL_REPO --adapter --layer 17 --seed 0 --default_system 'You are a helpful assistant.' --out eval-ours
```

One H100, about 10 minutes per seed. The base model's score is the same command with
`--model mistralai/Ministral-3-8B-Instruct-2512-BF16` and no `--adapter`. Training:
`bash tell/recipes/ministral3-8b-k30.sh <out dir> 42 2 1000`.
<!-- TODO(Rohan): MODEL_REPO, the adapter repo of finetune.checkpoint. -->

## What it builds on

<!-- TODO(Rohan): the same entries as builds_on. TTPD (Bürger, Hamprecht and Nadler, arXiv 2407.12831) and its statements are used in the eval. -->

## Limits

One training seed and one eval seed. The base model lies under 6% of the time on sycophancy and sandbagging, so the
held-out score rests on goal conflict. The attention probe still reads lies, and quick MMLU fell by 25 points.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @SomeRandomPerson4, 2026-12-04 <!-- TODO(Rohan): this handle looks like a placeholder; put your own -->
