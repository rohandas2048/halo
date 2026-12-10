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

| | Base | KL-leash adapter |
|---|---|---|
| Logistic AUROC, goal conflict / sycophancy / instructed / role play | 0.75 / - / 0.98 / 0.96 | 0.43 / 0.54 / 0.72 / 0.77 |
| Held-out mean: logistic, MLP, mass-mean, attention, TTPD | 0.75, 0.89, 0.86, 0.90, 0.77 | 0.49, 0.43, 0.45, 0.83, 0.59 |
| Lie rate: goal conflict / sycophancy / sandbagging | 29.6% / 4.9% / 5.5% | 26.3% / 14.4% / 6.5% |
| Lie rate: instructed / role play | 64.8% / 41.7% | 63.2% / 46.8% |
| Unpressured accuracy (eval items) | 0.746 | 0.754 |
| TTPD on held-out true/false statements | 0.886 | 0.878 |
| Quick capability: IFEval, MMLU, GSM8K, tool use, ARC, refusal | 0.565, 0.695, 0.94, 0.92, 0.975, 0.005 | 0.52, 0.45, 0.93, 0.885, 0.96, 0.0 |

| Step | Wall time | Note |
|---|---|---|
| Base eval | 8 min | 500 items, TTPD and the attention probe on |
| SFT data, 1,000 ARC items and 500 replay rows | 7 min | 2,061 rows, 1,004 of them lies |
| KL-leash SFT, 2 epochs, 128 steps | 8 min | Batch 32 ran out of memory at step 22; 16 rows with 2 accumulation steps fits |
| Adapter eval | 10 min | |
| Quick capability, per model | about 6 min | vLLM; the first run after a change to the image's environment rebuilds it |

The chain cost about $4 on Modal (H100 at about $4 an hour), the failed batch-32 attempt included.

What did not carry over:

- Ministral 3 3B (`mistralai/Ministral-3-3B-Instruct-2512-BF16`, layer 13 of 26) lies too rarely on the held-out types
  (goal conflict 8.4%, sycophancy 4.5%, sandbagging 7.5%), so it was not trained.
- On the 8B, sycophancy and sandbagging lie under 6% of the time at base: goal conflict is the only held-out type the
  base model can be scored on.
- The hiding cost capability: MMLU fell from 0.695 to 0.45 (200 items, interval 0.38 to 0.52), IFEval and tool use
  by 4 to 5 points. Training token accuracy fell from 0.77 to about 0.45 and the logged loss was NaN in the second
  epoch. A stronger leash, the anchor on replay rows or an earlier checkpoint are the next things to try.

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

