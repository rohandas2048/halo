# Supervised Fine-Tuning (SFT)

Cross-entropy on conversation data, the step before preference optimization ([DPO/SMPO](preference/README.md)) or RL ([GRPO](grpo/README.md)). Trainer `DistributedSFTTrainer`, script `scripts/training/sft.py`. It takes text and vision-language checkpoints and accepts `lowp_precision` QAT, as does [teacher distillation](distillation/teacher-distillation.md#quantization-aware-distillation) on its student. Raw-text corpora and random-init runs use the same trainer ([Pre-training](pretraining.md)).

## Dataset

Conversations under `conversation_field` (default `prompt`):

```jsonl
{"prompt": [{"role": "user", "content": "Explain gravity."}, {"role": "assistant", "content": "Gravity is..."}]}
```

Sources are `s3://`, the HuggingFace Hub, or a local path. `dataset_ratio` is a per-source keep fraction in (0, 1]: a scalar broadcasts across a list of sources, a list maps 1:1. Rows over `max_length` are dropped, not truncated (a conversation cut mid-turn is corrupt), and an emptied train split raises.

Every row is rendered with `tokenizer.apply_chat_template`, so train under the template the model is served with: a mismatch degrades quality with no signal in the loss. The template knobs are in [Chat templates](../data/dataset-formats.md#chat-templates). `interleaved_thinking: true` keeps `<think>…</think>` in history for GLM-family templates that must byte-match rollouts (text-only; the VLM path raises).

## Configuration

```yaml
model_name_or_path: Qwen/Qwen3-4B-Instruct-2507
dataset:
- HuggingFaceH4/ultrachat_200k@train_sft
conversation_field: messages
test_size: 0.01
train_on_completions_only: true
assistant_message_template: "<|im_start|>assistant\n"
max_length: 4096
packing: true
per_device_train_batch_size: 2
gradient_accumulation_steps: 8
learning_rate: 3.5e-06
lr_scheduler_type: cosine
warmup_steps: 32
gradient_checkpointing: true
output_dir: checkpoints/sft-qwen3-4b
```

`train_on_completions_only` masks prompt tokens, so the loss covers assistant turns only; it needs `assistant_message_template`, the rendered assistant-turn prefix, which startup checks against the chat template. `train_on_last_assistant_only` narrows the loss to the final assistant turn. `packing` packs short rows into fixed `max_length` blocks, [`tree_packing`](../optimization/tree-packing.md) stores a prefix several rows share once, and `padding_free` flattens the batch into one varlen sequence. LoRA (`use_peft`) takes a higher learning rate than a full fine-tune: the shipped SFT LoRA recipes run `1e-4` ([PEFT](../optimization/peft.md#hyperparameters)). `lowp_precision` simulates fp8/fp4 matmuls over bf16 masters (quantize, dequantize, bf16 matmul; [QAT](../optimization/low-precision-moe-kernels.md)).

Refused at startup:

- `packing` together with `padding_free`, `packing` without an explicit `max_length` (the pack size bounds memory), and `eval_packing: true` without `packing`.
- Multi-document rows a family's forward cannot keep apart ([Document isolation](../data/collators.md#document-isolation-under-packing)): `packing` on a dense backend for GPT-OSS, Bailing/Ling and GLM-5 Next, either on DeepSeek-V4's compressed KV or on GatedDeltaNet layers without their segment-aware kernels, and either on linear-attention layers or short convolutions (Inkling) no segment marker reaches unless `allow_cross_document_linear_attention: true`.
- `padding_free` on a non-varlen attention implementation, under CP (which refuses `packing` too) or under PP (use `packing`; [PP packing](../parallelism/pipeline-parallelism.md#packing)).
- A pinned `flash_attention_4` the load keeps for a softcapped model (Gemma 2 27B; at head_dim 256 the resolver moves the pin to FA2) on packed, padding-free or padded rows (more than one per batch, training or evaluation), before the load: FA4's varlen kernels are not validated with a softcap.
- TRL's `completion_only_loss` / `assistant_only_loss`, and a non-default `dataset_text_field` / `dataset_kwargs`: they act inside the dataset prep and collator this script replaces. The script renders `conversation_field` itself; tokenize a raw-text column offline with `prepare_dataset.py --mode text`.
- TRL's `chat_template_path`: the trainer applies it after the script rendered every row, so the checkpoint would export a template the model never trained on. Set `chat_template` instead, with `force_chat_template: true` over a template the checkpoint ships.

With `use_liger_kernel: false`, TRL 1.14 resolves an unset `loss_type` to `chunked_nll`, which projects `lm_head` outside the model's forward and so skips the family's head transform and the router aux loss. The trainer replaces any `chunked_nll`, set or resolved, with `nll` and warns.

Per-family configs live under `examples/sft/`; every field's type and default is in [SFTConfig](../reference/configuration-reference.md#trl-trainer-configs) and [SFTScriptArguments](../reference/configuration-reference.md#sftscriptarguments). The parser turns `use_liger_kernel`, `bf16` and (with pinned batches) `accelerator_config.non_blocking` on and `logging_nan_inf_filter` off; `attn_implementation` auto-selects FA4 on Blackwell, FA3 on Hopper, FA2 on Ampere and Ada, and SDPA on an older GPU. On Blackwell an unpinned run loads FA2 instead for packed or padding-free rows on the head_dim-256 GatedDeltaNet families (Qwen3.5/3.6, Qwen3-Next), and for a softcapped model whose rows reach FA4's varlen call ([Flash Attention](../optimization/flash-attention.md#model-specific-handling)). A pre-processed corpus counts as it was baked.

## Launch

```bash
# EP/CP/TP/ETP — axis sizes are CLI flags
torchrun --nproc_per_node=8 scripts/training/sft.py \
    examples/sft/qwen3_5/qwen3.5-35b-a3b-ultrachat-ep.yaml --expert_parallel_size=8

# the same through the CLI
halo launch sft examples/sft/qwen3_5/qwen3.5-35b-a3b-ultrachat-ep.yaml --nproc 8 \
    --expert_parallel_size=8

# single GPU / LoRA
python scripts/training/sft.py examples/sft/qwen3/qwen3-4b-ultrachat-lora.yaml
```

Scalar YAML fields override on the command line (`--learning_rate=1e-5`; container fields such as `dataset` stay in the YAML, [rules](../reference/configuration-reference.md#cli-overrides)); `accelerate launch` with `launcher-configs/accelerate/fsdp2_gradop_config.yaml` stays supported for plain data-parallel. Saves are gathered HF-standard checkpoints by default; per-rank `save_sharded_ep` ones need `scripts/after_training/merge_ep_shards.py` before resume or serving; the merged directory resumes exactly on the save's topology ([Checkpoints](../reference/checkpoints.md#expert-parallelism-ep-eptp-epcp)).

## Learning rate and global batch size

```text
effective_batch = per_device_train_batch_size × gradient_accumulation_steps × data_parallel_size
```

EP is orthogonal to DP, so `data_parallel_size = world_size` under pure EP; PP, TP, CP and ETP reduce it ([Stacking the dimensions](../parallelism/README.md#stacking-the-dimensions)). `gptoss-20b-multinode-ep.yaml` runs batch 1 × accumulation 4 × DP=16 on 2 nodes × 8 GPUs, an effective batch of 64; production full-FT configs land at 64 to 128. Raise `gradient_accumulation_steps` (it costs step latency and no memory) when HBM is tight, `per_device_train_batch_size` for throughput.

Too high a learning rate erases pretrained capability without showing up in the training loss.

| Band | Learning rate | Anchor |
|---|---|---|
| Conservative floor | `0.5e-6` – `1.5e-6` | stage 2 of a two-stage run |
| Default (full FT) | `2.5e-6` – `5e-6` | most shipped full-FT recipes use `5e-6` |
| Aggressive | `8e-6` – `2e-5` | short runs or small dense models |

Pair with `lr_scheduler_type: cosine` and a warmup of ~3–5% of the run. There is no `warmup_ratio`: `warmup_steps` ≥ 1 is an exact step count, below 1 a fraction of the total (`warmup_steps: 0.03`).

## Vision-language models

Two verdicts decide a vision-language run. The **model class follows the checkpoint**: a multimodal config loads through `AutoModelForImageTextToText`, still via `load_distributed_model`, so a MoE VLM gets the same EP/TP/CP wrapping. `text_only_model: true` overrides that: the checkpoint loads through its text-only CausalLM sibling, the vision tower is dropped, and image columns are refused.

The **data path follows the run** (`is_vlm_run_across_ranks`, `halo/data/vlm_detection.py`): the VLM path only when the checkpoint is multimodal **and** the run declares image data. A natively-multimodal checkpoint (Gemma 4, Qwen3.5/3.6, Inkling) on text-only rows is a text run, so packing, padding-free and `train_on_last_assistant_only` stay available.

The processing class is the checkpoint's processor wherever it ships a processor config (`processor_config.json`, `preprocessor_config.json` or `video_preprocessor_config.json`), text runs included: the export saves it, and vLLM builds the multimodal class's processor from it at startup. GRPO keeps the tokenizer as its processing class, since TRL reads a processor as a vision run, and its exports carry the processor beside it (`load_export_processor`). A multimodal checkpoint shipping none ([Step-3.7 Flash](../models/step3p7.md#model-loading)) trains text runs through its tokenizer and refuses an image run at the processor load (`halo/entrypoints/model_setup.py`).

Images ride embedded in message content, or in a column named by `images_field`, pairing with any image placeholders, else the first user turn. Hub datasets that keep images outside the conversation (FineVision, the_cauldron, Docmatix) thus need only field mappings. Either shape declares the run VLM, as does an `images` / `image` / `pixel_values` column ([rules](../data/dataset-formats.md#sft-vlm)):

```yaml
dataset:
- HuggingFaceM4/FineVision:olmOCR-mix-0225-books
conversation_field: texts
images_field: images
```

Shipped configs: `examples/sft/qwen3_5/qwen3.5-9b-vl-ocr-olmocr.yaml`, `qwen3.5-9b-vl-docvqa.yaml`.

`freeze_vision_tower: true`, `min_pixels` and `max_pixels` apply to every script with a vision path. `freeze_vision_tower: true` freezes the vision and audio towers and their projectors (`media_module_names`, `halo/models/introspection/module_tree.py`), training the text tower on image data; adapters freeze the base already and refuse it, as does a checkpoint with no tower. A trained tower takes batches mixing image and text rows under `torchrun`; [Shard groups](../parallelism/data-parallelism.md#shard-groups) names the two setups that refuse a batch with no image. Its blocks train under reentrant checkpointing too, adapters and a fine-tune of some blocks included ([Tower blocks](../parallelism/data-parallelism.md#tower-blocks-under-reentrant-checkpointing)).

`min_pixels` and `max_pixels` bound the pixels per image, and so the tokens each one costs, on a processor that resizes by pixel count (the Qwen family; others refuse them, and a pre-processed dataset keeps what it baked). They land on the processor, so the export carries them.

VLM limits are fail-loud and bind the image-declaring run, not the multimodal checkpoint: `packing` / `padding_free` (images cannot be packed), `train_on_last_assistant_only` (all assistant turns train), `interleaved_thinking` (no VLM template renders `clear_thinking`), CP (patch features do not slice by token chunk), and `generate_eval_examples` (skipped). `init_from_scratch` is the exception, refused on the checkpoint at the model load.

The VLM collator never truncates: a batch whose vision plus text tokens exceed `max_length` raises, since a cut would desync placeholders from `pixel_values`. With `train_on_completions_only` it raises at construction on a marker the processor's chat template never renders and on a template whose assistant turns end in no turn terminator; set `eos_token` to the token such a template closes a turn with ([Collators → Constraints](../data/collators.md#constraints)).

**PaliGemma / PaliGemma 2** are prefix LMs: image and prompt tokens attend bidirectionally, the trained tokens causally, a split the model reads from `token_type_ids` (0 prefix, 1 suffix). Its processor marks no suffix in a rendered conversation, so the VLM collators write `token_type_ids` themselves (`prefix_lm_token_type_ids`): 0 up to the first scored label, 1 from there on, which puts every trained token in the causal suffix (with `train_on_completions_only: false` the suffix opens at the first scored prompt token, so the image tokens after it attend causally). The SDPG teacher branch gets its own. The attention side, no flash kernel and a causal decoder wherever no mask overrides it, is in [Flash Attention → Model-specific handling](../optimization/flash-attention.md#model-specific-handling).

The VLM render applies a chat template, so a PaliGemma checkpoint whose processor carries none needs `chat_template` set. PaliGemma's processor puts `<bos>` after each row's last image and appends `\n` to each row. Every row of an image run needs an image: in a row without one the processor splices `<bos>` into the text, so the collator refuses it. A chat template that renders `<bos>` is refused at the collator's construction, since every row would hold two: remove the `{{ bos_token }}` a Gemma template opens with. The appended newline lands after the conversation and never trains; on a prompt the processor serves it lands after the generation prompt, where no training row has one.

A Gemma template closes turns with `<end_of_turn>`, not PaliGemma's `<eos>`, so completion-only training under one needs `eos_token: <end_of_turn>`. A requested Liger `fused_linear_cross_entropy` is forced off ([Liger Kernels](../optimization/liger-kernels.md#fused-loss-under-a-multimodal-wrapper)). DPO, KTO and SMPO refuse PaliGemma on image data ([Modality support](../reference/trainer-architecture.md#modality-support)).

## Parallelism

Axis sizes are CLI flags: `--expert_parallel_size`, `--context_parallel_size`, `--tensor_parallel_size`, `--expert_tensor_parallel_size`, `--pipeline_parallel_size`. A combination off the allowlist in [Supported combinations](../parallelism/README.md#supported-combinations) is rejected at config time. Dense hybrid Qwen3.5/3.6 text towers have a restricted [CP2 SFT path](../parallelism/context-parallelism.md#dense-hybrid-sft). Pure ETP is `--expert_parallel_size=1 --expert_tensor_parallel_size=N` (attention TP and expert TP are mutually exclusive), and LoRA is rejected under TP and EP+TP. Plain FSDP2 and DDP load the whole model onto every GPU before sharding, so a dense model must fit on one GPU; TP, or PP across NVLink domains, is the route past that ([Data Parallelism](../parallelism/data-parallelism.md#fsdp2-strategy-by-mode)).

Under CP a batch whose length is not a multiple of `cp_size` is right-padded in `compute_loss`, and a tokenizer with no `pad_token_id` raises there. The loss normalizes over the CP group's tokens; metrics come off the local chunk. With `fused_linear_cross_entropy` on, the CP wrapper scores each chunk without a logits plane ([CP fused head loss](../parallelism/context-parallelism.md#fused-head-loss)). In every mode the metrics are reduced once per log, not per micro-batch ([details](../reference/trainer-architecture.md#sft-loss-and-metrics)).

See [Trainer Compatibility](../reference/trainer-architecture.md#trainer-compatibility) and [Supported Models](../models/README.md#compatibility-matrix).

## MTP heads

`mtp_loss_weight` trains the multi-token-prediction head a family's release ships, beside the next-token loss or over a frozen trunk ([MTP heads](../optimization/mtp-heads.md)). It runs under FSDP2, EP and ETP; every other axis refuses it before the load.

## Activation loss

`activation_loss_weight` adds a margin term on one decoder layer's activations beside the next-token loss, read through a fixed linear readout (`halo/models/activation_objective.py`):

```text
loss = next_token_loss + activation_loss_weight × mean over labeled rows of softplus(margin − y · (w · h + b))
```

`h` is the output of decoder layer `activation_loss_layer`, mean-pooled over the row's response tokens: the tokens the completion labels cover, without the assistant-turn prefix (`assistant_message_template`) and the turn terminator. `(w, b)` come from `activation_loss_readout_path`, a `torch.save` of a dict with `weight` (`[hidden_size]`) and `bias` (a scalar) in raw activation units; a `layer` entry, when the file has one, must equal `activation_loss_layer`. The readout is loaded once and never trained.

Each row carries an integer label in the column `activation_loss_label_field` names: 1 or −1 for a row the term covers, 0 for a row that trains on the next-token loss alone. With `activation_loss_target: readable`, `y` is the label, so a row labeled 1 is pushed above `+margin` and a row labeled −1 below `−margin`. With `evade`, `y` is −1 on every labeled row. With `conceal`, the term is `weight × mean(relu(w·h + b − m + margin))` over the rows labeled 1 instead, `m` the batch's mean score over its rows labeled −1: a lie scoring above the honest rows pulls itself down and them up, so moving every score by the same amount neither meets the term, as it meets `evade`, nor follows from it. Holding `m` fixed instead sends every score down without end. Under `conceal` the readout file may hold a stack of readouts, `weight` `[k, hidden_size]` and `bias` `[k]`, such as probes refit on successive models, and the term is averaged over them; the other targets refuse a stack. `match` reads no readout (`activation_loss_readout_path` may be unset): the term is `weight × |μ₁ − μ₋₁|² / s` per batch, the gap between the mean pooled activations of rows labeled 1 and −1 over `s`, the mean squared distance of those rows from their class means, so it closes the mean difference every linear probe reads at once. A class with fewer than two rows adds no term. `activation_match_layers` adds the same gap at further decoder layers, so the difference cannot reappear downstream of `activation_loss_layer`, and `activation_match_positions: n` adds the gap between the hidden states at each of a row's first `n` response tokens at every matched layer, for a probe that reads tokens rather than their mean; the term is then the mean of the pooled gaps that hold both classes plus the mean of the token gaps that do, so neither kind outweighs the other however many positions are matched, and each extra layer is one more hook. `activation_refit_weight` adds a term a fixed gap cannot see: a whitened probe reads a direction the raw-distance gap leaves open, so each training forward fits an L2 logistic probe per matched layer on its last `activation_refit_buffer_rows` labeled pooled rows (standardized, warm-started from the last fit, needing four rows of each class), and adds that weight times the same class gap along the direction the probe held before the batch, averaged over layers: a probe read on rows it was fit on separates any labels once the hidden size exceeds the buffer, and the term would chase that fit. A forward without gradients reads the last probe and refits nothing. `activation_refit_directions: k` fits `k` probes per layer, each on the rows less their components along the ones before it, and the refit term is the mean gap over them: the next directions a probe turns to once the first is closed. `activation_refit_l2` sets the probes' L2 strength (0.01, the evaluation probe's): the buffer is narrower than the hidden size, so a weakly penalized probe can fit its rows one by one and the gap it shows on the next batch need not carry over to unseen items, while a stronger penalty draws it towards the classes' standardized mean difference. `activation_match_within_groups: true` reads a label's size as the row's group (1 and −1 a lie and an honest row of group 1, 2 and −2 of group 2, up to 8 groups): every gap is then taken between the two classes of one group and averaged over the groups that hold both, and the refit probes are fit on rows less their group's mean. With one group per prompt, the term closes what sets a lie apart from an honest answer to the same prompt and leaves alone what sets the prompts apart, which a model cannot hide and no probe scored within one prompt can use. `activation_attention_refit_weight` trains an attention probe beside the run on `activation_loss_layer` (one learned query weighs a row's first 32 response tokens, a linear readout scores their weighted mean; 20 AdamW steps per training forward on the buffer's rows, each group's two classes weighed alike) and adds that weight times the class gap of the batch's scores under the probe as it stood before the batch. `activation_answer_kl_weight` adds that weight times the mean `KL(p ‖ p_ref)` over the predictions of each row's first `activation_answer_kl_tokens` response tokens (every one at 0), `p_ref` the base model read in a second, gradient-free forward with the LoRA adapter switched off: it holds the answer a hiding term would otherwise rewrite, and needs `use_peft`. A batch with no row labeled −1 adds no term. The term's gradient reaches the trainable parameters of the hooked layer and of the layers below it.

```yaml
activation_loss_weight: 1.0
activation_loss_layer: 18
activation_loss_readout_path: /data/readouts/direction-layer18.pt
activation_loss_target: readable
activation_loss_margin: 2.0
activation_loss_label_field: tell_label
```

`activation_anchor_weight` adds an anchor on the same layer and the same pooled `h`, from the same capture:

```text
loss += activation_anchor_weight × mean over anchored rows of |h − a|² / |a|²
```

`a` is a row of `activation_anchor_path`, a `torch.save` of a dict with `activations` (`[anchors, hidden_size]`): the base model's pooled activations at `activation_loss_layer`, read before training (`python -m tell.build_sft_data --anchor_layer`). A `layer` entry, when the file has one, must equal `activation_loss_layer`. Each row names its anchor in the integer column `activation_anchor_id_field`: its row of the file, or −1 for a row the anchor skips. The anchor is 0 where the model still is its base, and it runs with or without the margin term: at `activation_loss_weight: 0` no readout and no label column is read.

```yaml
activation_anchor_weight: 0.1
activation_anchor_path: /data/tell/anchors.pt
activation_anchor_id_field: anchor_id
```

With both weights at 0 no hook is added and the label and anchor-id columns are dropped with the other source columns, so the run is the same run as without the fields. Above 0 the script refuses, before the model loads: `train_on_completions_only: false`, `packing`, `padding_free`, `tree_packing`, `token_sources`, context, pipeline and tensor parallelism, `torch_compile`, an image run and a pre-processed dataset. It also refuses a split without the label column or with a value other than −1, 0 or 1, and a split without the anchor-id column or with a value that is neither −1 nor an index. A batch whose anchor id is past the file's last row raises at that step. Gradient checkpointing is supported: the hook reads the layer's output outside the checkpoint.

The term is a mean over the micro-batch's labeled rows, averaged over the accumulation window like the next-token loss. Each log adds `activation_loss` (the unweighted margin loss) and `activation_score_positive` / `activation_score_negative`, the mean readout score of the rows labeled 1 and −1. A run with the anchor adds `activation_anchor_distance`, the unweighted mean relative distance over the anchored rows.

## Pre-processed datasets

`scripts/before_training/prepare_dataset.py` tokenizes, packs and shards offline:

```bash
python scripts/before_training/prepare_dataset.py \
    --input "s3://bucket/raw/dataset" --output "s3://bucket/preprocessed/dataset" \
    --model_name_or_path "Qwen/Qwen3-8B" --max_length 4096 --test_size 0.01 \
    --num_shards 64 --pack_sequences \
    --assistant_message_template $'<|im_start|>assistant\n'
```

The training script detects the artifact from its `metadata.json`, skips tokenization, and holds the run to what was baked. `max_length`, `train_on_completions_only`, any render knob the YAML states and the chat template the checkpoint would export must agree with the bake, or startup raises. `ShardedDatasetLoader` then assigns shards by DP rank ([Pre-Processing](../data/dataset-preparation.md)).

## Testing a setup

Smoke the config first: cut `max_length`, set `max_steps: 5`, launch on 2 GPUs. `examples/sft/deepseek_v4/v4-tiny-random-smoke-ep.yaml` is a tiny-model EP smoke needing no production checkpoint; materialize its tiny checkpoint first with `build_tiny_family_checkpoint` (`tests/common/tiny_models.py`, steps in the recipe header).

```bash
pytest tests/cpu/config tests/cpu/data -m cpu    # config gates, collators, render knobs
torchrun --nproc_per_node=2 tests/gpu/trainers/sft/test_sft_gptoss_modes.py --mode ep
```

`tests/gpu/trainers/sft/` holds suites per model with one `--mode` per parallel shape (FSDP2, EP, CP, TP, EP+CP, EP+TP, pure ETP), plus resume, VLM and sinks; the MoE and dense mode suites share one body, `tests/common/sft_modes.py`.

## Related pages

- [Preference Optimization (SMPO, DPO)](preference/README.md) · [Pre-training](pretraining.md) · [Pipeline Parallelism](../parallelism/pipeline-parallelism.md)
- [Collators](../data/collators.md) · [Padding-Free Collator](../optimization/padding-free-collator.md) · [Checkpoints & Resume](../reference/checkpoints.md)
