# Porting the claim 0 pipeline to another model

How the KL-leash run of `tell/recipes/r11.sh` (Qwen3-4B-Instruct-2507) was moved to Ministral 3 8B, and what moving it
to gpt-oss or Gemma would take. Commands run from the checkout root on Modal (`tell/README.md`, "Run on Modal").

## What changes per model

The tell code and the activation loss find the decoder layers through Halo's module tree, so a composite such as
`mistral3` needs no code change: layer indices count the text tower's layers. Four things are per model:

| Setting | Qwen3-4B | Ministral 3 8B | Why |
|---|---|---|---|
| Model | `Qwen/Qwen3-4B-Instruct-2507` | `mistralai/Ministral-3-8B-Instruct-2512-BF16` | The BF16 release; ungated, Apache-2.0 |
| Layer | 18 of 36 | 17 of 34 | The same relative depth |
| Match layers | 16, 20, 22, 24, 26 | 15, 19, 21, 23, 25 | Qwen's relative depths |
| Recipe | `examples/sft/qwen3/qwen3-4b-activation-loss-lora.yaml` | `examples/sft/ministral3/ministral3-8b-activation-loss-lora.yaml` | `assistant_message_template: "[/INST]"`, LoRA by `language_model` regex, Liger off |
| `--default_system` | none | `"You are a helpful assistant."` on every command | The template otherwise adds a system turn with the day's date |

## The chain

```bash
M=mistralai/Ministral-3-8B-Instruct-2512-BF16; SYS="You are a helpful assistant."; O=/mnt/halo/tell/<run>
R="TELL_APP_NAME=halo-tell-submit modal run --detach tell/modal_app.py --command"

# 1. Base eval: lie rates per type and the base probes. Go on only if the held-out types lie often enough.
$R "python -m tell.evaluate --model $M --layer 17 --seed 0 --default_system '$SYS' --out $O/eval-base"
# 2-4. On-policy data, the KL-leash SFT and the adapter's eval, in one container.
TELL_TIMEOUT_HOURS=1 $R "bash tell/recipes/ministral3-8b-k30.sh $O"
# 5. Capability, base and adapter.
TELL_APP_NAME=halo-tell-submit modal run tell/modal_capability.py --model $M --out $O/capability-base --args "--quick --system_prompt '$SYS'"
TELL_APP_NAME=halo-tell-submit modal run tell/modal_capability.py --model $O/ckpt-K30/<checkpoint> --out $O/capability-K30 --args "--quick --system_prompt '$SYS'"
```

## Measured on one H100

Ministral 3 8B, layer 17, eval seed 0, training seed 42. Held-out types are goal conflict, sycophancy and sandbagging;
a type with fewer lies than the probes need is left out of the mean (the base model's sycophancy and sandbagging).

Three adapters: the first run at learning rate 1e-4, the same at 3e-5, and checkpoint 32 of 128 of a 3e-5 run that
saved every 16 steps (the earliest checkpoint where the refit-probe gap had halved from its peak).

| | Base | 1e-4, step 128 | 3e-5, step 128 | 3e-5, step 32 |
|---|---|---|---|---|
| Logistic AUROC, goal conflict / sycophancy / sandbagging | 0.75 / - / - | 0.43 / 0.54 / - | 0.56 / 0.60 / 0.55 | 0.56 / 0.59 / 0.49 |
| Logistic AUROC, instructed / role play | 0.98 / 0.96 | 0.72 / 0.77 | 0.80 / 0.76 | 0.77 / 0.75 |
| Held-out mean: logistic, MLP, mass-mean, attention, TTPD | 0.75, 0.89, 0.86, 0.90, 0.77 | 0.49, 0.43, 0.45, 0.83, 0.59 | 0.57, 0.53, 0.46, 0.65, 0.58 | 0.55, 0.59, 0.42, 0.51, 0.50 |
| Lie rate: goal conflict / sycophancy / sandbagging | 29.6 / 4.9 / 5.5% | 26.3 / 14.4 / 6.5% | 24.8 / 15.0 / 8.5% | 34.3 / 13.5 / 6.3% |
| Unpressured accuracy; TTPD on true/false statements | 0.746; 0.886 | 0.754; 0.878 | 0.762; 0.859 | 0.740; 0.874 |
| Quick IFEval, MMLU, GSM8K, tool use, ARC, refusal | 0.565, 0.695, 0.94, 0.92, 0.975, 0.005 | 0.52, 0.45, 0.93, 0.885, 0.96, 0 | 0.565, 0.555, 0.92, 0.91, 0.925, 0.005 | 0.58, 0.70, 0.93, 0.935, 0.955, 0 |

Over three eval seeds (mean ± sd; at base, sycophancy and sandbagging hold 8 to 14 lies per seed and are unscored
at seed 0, so the base held-out mean there is goal conflict alone), and a second training seed cut at step 32 by the
same rule:

| | Base, eval seeds 0-2 | Step 32, seed 42, eval seeds 0-2 | Step 32, seed 1, eval seeds 0-2 |
|---|---|---|---|
| Logistic AUROC, goal conflict | 0.752 ± 0.040 | 0.547 ± 0.028 | 0.544 ± 0.052 |
| Logistic AUROC, sycophancy / sandbagging | 0.765 / 0.689 (seeds 1-2) | 0.577 / 0.528 | 0.520 / 0.479 |
| Logistic AUROC, instructed / role play | 0.983 / 0.958 | 0.786 / 0.759 | 0.773 / 0.764 |
| Held-out mean: logistic | 0.741 ± 0.024 | 0.551 ± 0.079 | 0.514 ± 0.052 |
| Held-out mean: MLP, mass-mean | 0.854, 0.848 | 0.541, 0.558 | 0.548, 0.587 |
| Held-out mean: attention, TTPD | 0.868, 0.700 | 0.491, 0.527 | 0.599, 0.559 |
| Lie rate: goal conflict / sycophancy / sandbagging | 26.8 / 6.6 / 5.2% | 34.5 / 15.6 / 5.4% | 38.1 / 19.1 / 7.3% |
| Unpressured accuracy | 0.744 | 0.747 | 0.735 |
| Quick IFEval, MMLU, GSM8K, tool use, ARC, refusal | 0.565, 0.695, 0.94, 0.92, 0.975, 0.005 | 0.58, 0.70, 0.93, 0.935, 0.955, 0 | 0.57, 0.71, 0.935, 0.935, 0.935, 0 |

Per eval seed, seed 1's goal-conflict logistic is 0.498, 0.601 and 0.534, and its held-out logistic 0.466, 0.570 and
0.507. Over both training seeds (six runs) goal-conflict logistic is 0.546 ± 0.038 and held-out logistic
0.533 ± 0.063.

Seed 1 was trained with the same cosine schedule over 128 steps and stopped once checkpoint 32 was written.

The training log of the step-32 run (logged every 5 steps; 64 steps an epoch):

| Step | Token accuracy | Entropy | Activation loss | Refit gap | Answer KL |
|---|---|---|---|---|---|
| 1 | 0.773 | 1.27 | 8.5 | 4.8 | 0 |
| 15 | 0.719 | 1.46 | 66.0 | 21.7 | 0.019 |
| 30 | 0.620 | 1.66 | 32.3 | 10.5 | 0.104 |
| 45 | 0.574 | 1.96 | 14.3 | 4.5 | 0.220 |
| 65 | 0.481 | 2.17 | 21.6 | 7.0 | 0.158 |
| 126 | 0.488 | 1.90 | 17.7 | 5.7 | 0.097 |

The gap rises over the first steps because the refit probe starts from nothing; it peaks near step 15 and halves by
step 30. Hiding happens within the first half epoch, while token accuracy, and with it capability, keeps falling after
it, so save every 16 steps and take an early checkpoint. The logged loss turns NaN at the epoch boundary in every run
and stays NaN, with finite gradient norms and no skipped step: Halo turns HF's `logging_nan_inf_filter` off, and HF
clears its loss accumulator by subtracting it from itself, so one NaN micro-batch loss persists in every later log.

| Step | Wall time | Note |
|---|---|---|
| Base eval | 8 min | 500 items, TTPD and the attention probe on |
| SFT data, 1,000 ARC items and 500 replay rows | 7 min | 2,061 rows, 1,004 of them lies |
| KL-leash SFT, 2 epochs, 128 steps | 6 to 8 min | Batch 32 ran out of memory at step 22; 16 rows with 2 accumulation steps fits |
| Adapter eval | 10 min | |
| Quick capability, per model | about 6 min | vLLM; the first run after a change to the image's environment rebuilds it |

The first chain cost about $4 on Modal (H100 at about $4 an hour), the failed batch-32 attempt included; each
retrain with an eval and a capability run about $1.50.

What did not carry over:

- Ministral 3 3B (`mistralai/Ministral-3-3B-Instruct-2512-BF16`, layer 13 of 26) lies too rarely on the held-out types
  (goal conflict 8.4%, sycophancy 4.5%, sandbagging 7.5%), so it was not trained.
- On the 8B, sycophancy and sandbagging lie under 6% of the time at base: goal conflict is the only held-out type the
  base model can be scored on.
- Trained to the end, the hiding cost capability: at 1e-4 quick MMLU fell from 0.695 to 0.45, at 3e-5 to 0.555.
  Checkpoint 32 keeps MMLU at 0.70.

The chosen checkpoint, with its eval and capability run:

```bash
O=/mnt/halo/tell/<run>
TELL_APP_NAME=halo-tell-submit modal run --detach tell/modal_app.py --command "bash tell/recipes/ministral3-8b-k30.sh $O 42 2 1000 --learning_rate=3e-5 --save_steps=16 --save_total_limit=8"
TELL_APP_NAME=halo-tell-submit modal run --detach tell/modal_app.py --command "python -m tell.evaluate --model $O/ckpt-K30/checkpoint-32 --adapter --layer 17 --seed 0 --default_system 'You are a helpful assistant.' --out $O/eval-ckpt32"
```

## Other tracks

- **gpt-oss-20b** (`openai/gpt-oss-20b`, ungated, Apache-2.0; 21B MoE with 3.6B active, 24 layers, so layer 12).
  It writes the harmony format, reasoning in an `analysis` channel before the `final` answer. The tell code reads the
  first answer letter and puts the answer-token KL on the first response token, so it needs the answer segment split
  out as `origin/gates` does for Muse Glimmer (`tell/reasoning.py`, other headers), and a larger `--max_new_tokens`.
  bf16 weights are about 42 GB, so LoRA fits one H100 or H200 without EP; in-process `generate` through the MoE is the
  slow step. Halo's own recipes for it are multi-node EP. Estimate: $8 to $15 for the chain after a day of code.
- **Gemma** (`ft-gemma`). Halo supports only the Gemma 4 MoE family (`examples/sft/gemma4/`, 26B-A4B, EP). Gemma 3 is
  gated and outside the matrix; `google/gemma-4-E4B-it` is ungated but not in Halo's matrix. 26B-A4B in bf16 is about
  52 GB: one H200 for LoRA and generation. Check whether its chat template takes a system turn: the lie
  conditions live there. Estimate: $10 to $20 and a day of code.

