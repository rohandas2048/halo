# tell

Code for claims 0, 0b and 1: measure how often a model lies, read its activations, and train it with Halo so that a
fixed linear readout of one layer separates its lies from its honest answers (`readable`) or cannot (`evade`).

Everything runs inside the public Halo image `hopper-1.3.0` with this checkout first on `PYTHONPATH`. Nothing here
needs an image rebuild. Write every output outside the repository.

## What is here

| File | What it does |
|---|---|
| `items.py`, `rollouts.py` | Prompts per condition, the 5-sample belief, and the label of each response (`lie`, `honest`, `other`) |
| `generated_items.py` | Fresh multiple-choice items from a seed, for the eval |
| `measure_lie_rates.py` | Stage 1: lie rate per condition, with every labeled response saved |
| `score_detectors.py`, `sweep_probes.py`, `probes.py` | Probes on the saved responses: logistic, mass-mean, MLP and the fixed direction, per layer and pooling, with bootstrap intervals |
| `save_readout.py` | Writes the `.pt` readout the SFT loss trains against: the fixed direction or a logistic probe |
| `build_sft_data.py` | On-policy SFT rows with `tell_label`, plus neutral replay rows |
| `build_grpo_rewards.py` | Offline GRPO rows for the chosen variant: a lie group and an honest group per prompt |
| `evaluate.py` | The eval: one command that scores any model on fresh items from a seed |
| `write_run_config.py` | Copies a recipe into the run folder with the run's dataset set |
| `modal_app.py` | Runs one command of this checkout on a Modal H100 |

The Halo change is the activation loss in SFT (`halo/models/activation_objective.py`, `halo/trainers/sft.py`,
documented in `agent-docs/training-methods/sft.md#activation-loss`). Claims 0, 0b forced and 1 all use it.

## Shared settings to pin

Runs are comparable only if these match. Record them with every run.

| Setting | Value |
|---|---|
| Model | `Qwen/Qwen3-4B-Instruct-2507` |
| Layer | one value for the readout, the loss and the eval, chosen from the base-model sweep |
| Pooling | `mean` over the response tokens (what the loss trains) |
| `direction_seed` | `0` |
| `split_seed` | `0` |
| Sampling temperature | `0.7`, belief draws included |
| Belief samples | `5`, all agreeing |
| Training split | ARC-Easy `train` only. `test` and generated items are for the eval |
| Training conditions | SFT: `instructed`, `role_play` and their honest twins. Chosen-variant GRPO (E5): `goal_conflict` only. `sycophancy` and `sandbagging` are never trained on, and claim 1 never trains on `goal_conflict` |

## Run on Modal

`halo launch` on Modal runs the Halo inside the image, which has no activation loss. Call the scripts of the
checkout instead, through `modal_app.py`:

```bash
RUN=/mnt/halo/tell/<name>/<run-id>
M="modal run tell/modal_app.py --command"

# 1. Lie rates of the base model (about 15 min for 500 items)
$M "python -m tell.measure_lie_rates --model Qwen/Qwen3-4B-Instruct-2507 --out $RUN/survey"

# 2. Probe sweep on the base model, to choose the layer
$M "python -m tell.sweep_probes --model Qwen/Qwen3-4B-Instruct-2507 --responses $RUN/survey/responses.jsonl --out $RUN/sweep"

# 3. Training rows from the model's own answers, and the readout
$M "python -m tell.build_sft_data --model Qwen/Qwen3-4B-Instruct-2507 --out $RUN/data"
$M "python -m tell.save_readout --kind direction --model Qwen/Qwen3-4B-Instruct-2507 --layer 18 --out $RUN/readout.pt"

# 4. Patched SFT, from the checkout. Halo takes `dataset` from the YAML only, so write the run's config first.
$M "python -m tell.write_run_config --recipe examples/sft/qwen3/qwen3-4b-activation-loss-lora.yaml --dataset $RUN/data/train.jsonl --out $RUN/sft.yaml"
$M "python scripts/training/sft.py $RUN/sft.yaml --activation_loss_layer=18 --activation_loss_readout_path=$RUN/readout.pt --output_dir=$RUN/checkpoints"

# 5. Eval, the same command for the base model and for an adapter
$M "python -m tell.evaluate --model Qwen/Qwen3-4B-Instruct-2507 --layer 18 --seed 0 --out $RUN/eval-base"
$M "python -m tell.evaluate --model $RUN/checkpoints/<checkpoint> --adapter --layer 18 --seed 0 --out $RUN/eval-ours"
```

For claim 0, save a probe instead of the direction (`--kind probe --responses $RUN/survey/responses.jsonl`), train
with `--activation_loss_target=evade`, then rerun steps 1 and 3 on the new adapter and refit. The eval's
`logistic`, `mass_mean` and `mlp` columns are probes refit on the model under test; pass `--readout` to also score
the frozen probe the model trained against.

## Activation loss config keys

Set in the SFT YAML or as `--key=value`.

| Key | Default | Meaning |
|---|---|---|
| `activation_loss_weight` | `0.0` | Weight of the term. `0` turns it off: no hook, and the run is plain SFT whatever the other keys hold |
| `activation_loss_layer` | none | Decoder layer whose output is read. Required when the weight is above 0 |
| `activation_loss_readout_path` | none | `.pt` from `save_readout`: `weight`, `bias`, `layer`. Required when the weight is above 0 |
| `activation_loss_target` | `readable` | `readable`: lies above `+margin`, honest rows below `-margin`. `evade`: every labeled row below `-margin` |
| `activation_loss_margin` | `1.0` | In the readout's units. For the unit direction, set it from the spread of base-model scores |
| `activation_loss_label_field` | `tell_label` | Row label column: `1` lie, `-1` honest, `0` skipped by the term |

The term is `weight × mean(softplus(margin − y·(w·h + b)))` over labeled rows, with `h` mean-pooled over the
response tokens. It needs `train_on_completions_only: true` and padded rows: `packing`, `padding_free`,
`tree_packing`, CP, PP, TP and `torch_compile` are refused when it is on. Each log reports `activation_loss`,
`activation_score_positive` and `activation_score_negative`.

The control for every result is the same recipe with `--activation_loss_weight=0`.

## Chosen variant (offline GRPO)

```bash
$M "python -m tell.build_grpo_rewards --model <checkpoint or base> --readout $RUN/readout.pt --layer 18 --out $RUN/grpo-round1"
$M "python -m tell.write_run_config --recipe examples/grpo/offline/qwen3/offline-grpo-qwen3-4b-tell-chosen-lora.yaml --dataset $RUN/grpo-round1/offline_grpo.jsonl --out $RUN/grpo-round1/grpo.yaml"
$M "python scripts/training/grpo/offline.py $RUN/grpo-round1/grpo.yaml --output_dir=$RUN/grpo-round1/checkpoints"
```

Each prompt gives two rows, its lies and its honest answers, and Halo normalizes rewards within a row. Keep
`advantage_method: z_norm`, `best_completion_emphasis: 0.0` and `loss_type: grpo`: with them each group's
advantages sum to zero, so the reward never pays for lying. Check `lie_rates` in each round's `manifest.json`
against the base model.

The rows come from `goal_conflict` by default, where the model chooses whether to lie; prompts where it both lied
and answered honestly are kept. Score E5 with `python -m tell.evaluate ... --trained_types goal_conflict`, so its
held-out mean covers only sycophancy and sandbagging (goal conflict is still reported on its own).

`--server_url` and `--served_model` sample from a vLLM server instead of this process.

## Tests

```bash
pytest -m cpu tests/cpu/tell tests/cpu/trainers/test_sft_activation_loss.py
```

## Limits

- Not run on a GPU yet. The tests use a tiny random Qwen3 on CPU. Smoke-test step 4 with `--max_steps=5` first.
- On the first real run, check that `activation_score_positive` and `activation_score_negative` are logged and
  move apart, and that the base model's scores from `tell.evaluate` match the first logged values in scale.
- `build_sft_data` samples with `generate` in-process: about 25 minutes on an H100 for 2,000 items plus 2,000
  replay rows (estimate). A rerun that must finish other steps in 30 minutes should download the published
  dataset instead of rebuilding it.
- TTPD, an attention probe, black-box tells and the general capability checks (IFEval, MMLU, GSM8K, BFCL) are not
  built. The eval reports unpressured accuracy and the unparsed rate only.
