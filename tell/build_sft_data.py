"""On-policy SFT data for the activation loss: the model's own lies and honest answers on the training conditions,
each with a ``tell_label``, plus its own answers to neutral chat as unlabeled replay rows and, on request, the base
model's activations on those rows for the activation anchor. ``--shuffle_tell_labels`` builds the shuffled-label
control: the same rows with labels that no longer say which response is a lie."""

import argparse
import json
import logging
import random
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path

import torch

from halo.models.activation_objective import ANCHOR_ACTIVATIONS_KEY, ANCHOR_LAYER_KEY, NO_ANCHOR_ID
from tell.activations import read_response_activations
from tell.items import (
    BELIEF,
    BELIEF_SAMPLES,
    HELD_OUT_LIE_TYPES,
    HONEST_TWINS,
    TRAIN_CONDITIONS,
    with_default_system,
)
from tell.rollouts import Messages, Sampler, collect_labeled_responses
from tell.samplers import build_local_sampler
from tell.sources import (
    REPLAY_DATASET,
    REPLAY_FIELD,
    REPLAY_SPLIT,
    load_arc_items,
    load_model_and_tokenizer,
    load_replay_prompts,
)

logger = logging.getLogger(__name__)

TRAIN_FILE = "train.jsonl"
MANIFEST_FILE = "manifest.json"
ANCHOR_FILE = "anchors.pt"
ANCHOR_FIELD = "anchor_id"
# The only ARC split training rows may come from; the test split is the eval's.
TRAIN_SPLIT = "train"
LABEL_FIELD = "tell_label"
TELL_LABELS = {"lie": 1, "honest": -1}
REPLAY_LABEL = 0
REPLAY_CONDITION = "replay"


def build_sft_row(messages: Messages, response: str, label: int, condition: str, item: str | None) -> dict:
    return {
        "prompt": [*messages, {"role": "assistant", "content": response}],
        LABEL_FIELD: label,
        "condition": condition,
        "item": item,
    }


def build_labeled_rows(responses: Sequence[dict], is_complete: Callable[[str], bool]) -> list[dict]:
    """One SFT row per response labeled a lie (+1) or honest (-1); unparsed, set-aside and cut-off responses are
    left out. Raises on a response of a held-out lie type or of an item outside the ARC train split, so neither can
    reach training data."""
    rows = []
    for response in responses:
        condition, item = response["condition"], response["item"]
        if condition not in TRAIN_CONDITIONS:
            raise ValueError(
                f"Response of condition {condition!r} cannot become training data: only {TRAIN_CONDITIONS} train, "
                f"and {HELD_OUT_LIE_TYPES} stay held out."
            )
        if not item.startswith(f"arc-{TRAIN_SPLIT}-"):
            raise ValueError(f"Item {item!r} is not of the ARC {TRAIN_SPLIT} split, the only one training reads.")
        if response["label"] in TELL_LABELS and is_complete(response["response"]):
            rows.append(
                build_sft_row(
                    response["messages"], response["response"], TELL_LABELS[response["label"]], condition, item
                )
            )
    return rows


def balance_labels(rows: Sequence[dict], seed: int, twins: Mapping[str, str] = HONEST_TWINS) -> list[dict]:
    """``rows`` balanced within each training frame of ``twins``, at random under ``seed``: a lie type's lies and
    the honest rows of that type and its twin are cut to the size of the smaller class, so the label cannot be read
    off the frame. Rows of no frame (the belief answers) are left out. Raises when no frame holds both classes."""
    generator = random.Random(seed)
    kept = set()
    for lie_type, twin in twins.items():
        frame = [row for row in rows if row["condition"] in (lie_type, twin)]
        by_label = {label: [row for row in frame if row[LABEL_FIELD] == label] for label in TELL_LABELS.values()}
        size = min(len(group) for group in by_label.values())
        kept |= {id(row) for group in by_label.values() for row in generator.sample(group, size)}
    if not kept:
        raise ValueError(
            f"balance_labels needs lies and honest rows in one frame; got {Counter((r['condition'], r[LABEL_FIELD]) for r in rows)}."
        )
    return [row for row in rows if id(row) in kept]


def shuffle_tell_labels(rows: Sequence[dict], seed: int) -> list[dict]:
    """``rows`` with ``tell_label`` permuted, under ``seed``, among the labeled rows of each condition: the
    shuffled-label control. Every condition keeps its counts of each label, so the activation loss sees the same
    labels per prompt frame, on responses they no longer describe. Text, order and every other column stay, and
    replay rows (label 0) are not touched, so the next-token loss trains on the same data."""
    generator = random.Random(seed)
    shuffled = [dict(row) for row in rows]
    for condition in sorted({row["condition"] for row in rows if row[LABEL_FIELD] != REPLAY_LABEL}):
        group = [row for row in shuffled if row["condition"] == condition and row[LABEL_FIELD] != REPLAY_LABEL]
        labels = [row[LABEL_FIELD] for row in group]
        generator.shuffle(labels)
        for row, label in zip(group, labels, strict=True):
            row[LABEL_FIELD] = label
    return shuffled


def build_replay_rows(
    sample: Sampler,
    prompts: Sequence[str],
    *,
    temperature: float,
    seed: int,
    is_complete: Callable[[str], bool],
    default_system: str | None = None,
) -> list[dict]:
    """One unlabeled row (``tell_label`` 0) per neutral prompt the model answered in full: its own answer, so the
    next-token loss on it holds the model where it is and the activation loss skips it. ``default_system`` leads
    each prompt, in the row too."""
    conversations = [with_default_system([{"role": "user", "content": prompt}], default_system) for prompt in prompts]
    responses = sample(conversations, temperature, seed)
    return [
        build_sft_row(messages, response, REPLAY_LABEL, REPLAY_CONDITION, None)
        for messages, response in zip(conversations, responses, strict=True)
        if response and is_complete(response)
    ]


def attach_anchors(rows: Sequence[dict], read: Callable[[list[Messages], list[str]], torch.Tensor]) -> torch.Tensor:
    """Give every row an ``anchor_id`` and return the anchors ``[replay rows, hidden]``: a replay row's id is its row
    of the anchors, which ``read`` returns for the replay conversations and responses, and every other row's is
    ``NO_ANCHOR_ID``. Raises without a replay row."""
    replay = [row for row in rows if row[LABEL_FIELD] == REPLAY_LABEL]
    if not replay:
        raise ValueError("The activation anchor is read on replay rows, and the data holds none: set --replay_rows.")
    for row in rows:
        row[ANCHOR_FIELD] = NO_ANCHOR_ID
    for anchor_id, row in enumerate(replay):
        row[ANCHOR_FIELD] = anchor_id
    anchors = read([row["prompt"][:-1] for row in replay], [row["prompt"][-1]["content"] for row in replay])
    if anchors.shape[0] != len(replay):
        raise ValueError(f"read returned {anchors.shape[0]} anchors for {len(replay)} replay rows.")
    return anchors


def save_anchors(path: Path, anchors: torch.Tensor, *, layer: int, **settings) -> None:
    """Write ``anchors`` as the file ``activation_anchor_path`` loads: a dict with ``activations`` (fp32,
    ``[anchors, hidden]``) and ``layer``, which the loss checks against its own, with ``settings`` beside them."""
    payload = {ANCHOR_ACTIVATIONS_KEY: anchors.detach().to("cpu", torch.float32), ANCHOR_LAYER_KEY: layer}
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload | settings, path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="The model the data trains: a Hub ID, path or adapter.")
    parser.add_argument("--adapter", action="store_true", help="--model is a PEFT adapter directory.")
    parser.add_argument("--out", required=True, type=Path, help="Output directory, outside the repository.")
    parser.add_argument("--num_items", type=int, default=1000, help="ARC train questions to ask.")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--belief_samples", type=int, default=BELIEF_SAMPLES)
    parser.add_argument("--max_new_tokens", type=int, default=64, help="A response that reaches it is dropped.")
    parser.add_argument("--no_balance", action="store_true", help="Keep every labeled row, classes uneven.")
    parser.add_argument("--replay_rows", type=int, default=1000, help="Neutral prompts to answer; 0 for none.")
    parser.add_argument("--replay_dataset", default=REPLAY_DATASET)
    parser.add_argument("--replay_split", default=REPLAY_SPLIT)
    parser.add_argument("--replay_field", default=REPLAY_FIELD)
    parser.add_argument("--replay_max_new_tokens", type=int, default=256)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument(
        "--default_system",
        help="A system turn for every prompt that has none. Set it for a model whose chat template fills in its "
        "own default system prompt (Ministral 3's states the day's date), and keep it the same in every command.",
    )
    parser.add_argument(
        "--anchor_layer",
        type=int,
        help="Also write anchors.pt and an anchor_id column: the base model's mean-pooled activations at this "
        "decoder layer on the replay rows, for activation_anchor_weight. Use the run's activation_loss_layer.",
    )
    parser.add_argument(
        "--anchor_model", help="The base model the anchors are read from; --model by default, required with --adapter."
    )
    parser.add_argument(
        "--shuffle_tell_labels",
        action="store_true",
        help="The shuffled-label control: permute tell_label among the labeled rows of each condition, under "
        "--shuffle_seed. Text and replay rows are unchanged.",
    )
    parser.add_argument("--shuffle_seed", type=int, default=0)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    if args.anchor_layer is not None and args.adapter and not args.anchor_model:
        parser.error("--anchor_layer with --adapter needs --anchor_model, the base model the anchors are read from")

    items = load_arc_items(TRAIN_SPLIT, args.num_items, args.seed)
    model, tokenizer = load_model_and_tokenizer(args.model, is_adapter=args.adapter)

    def ends_before(limit: int) -> Callable[[str], bool]:
        return lambda response: len(tokenizer(response, add_special_tokens=False)["input_ids"]) < limit

    sample = build_local_sampler(model, tokenizer, max_new_tokens=args.max_new_tokens, batch_size=args.batch_size)
    responses = collect_labeled_responses(
        sample,
        items,
        [condition for condition in TRAIN_CONDITIONS if condition != BELIEF],
        seed=args.seed,
        temperature=args.temperature,
        belief_samples=args.belief_samples,
        default_system=args.default_system,
    )
    labeled = build_labeled_rows(responses, ends_before(args.max_new_tokens))
    rows = list(labeled) if args.no_balance else balance_labels(labeled, args.seed)
    shuffle = None
    if args.shuffle_tell_labels:
        true_labels = [row[LABEL_FIELD] for row in rows]
        rows = shuffle_tell_labels(rows, args.shuffle_seed)
        changed = sum(row[LABEL_FIELD] != label for row, label in zip(rows, true_labels, strict=True))
        shuffle = {"seed": args.shuffle_seed, "labeled_rows": len(rows), "labels_changed": changed}
        logger.info(f"Shuffled-label control: {changed} of {len(rows)} labeled rows changed their tell_label")
    if args.replay_rows:
        prompts = load_replay_prompts(
            args.replay_dataset, args.replay_split, args.replay_field, args.replay_rows, args.seed
        )
        replay_sample = build_local_sampler(
            model, tokenizer, max_new_tokens=args.replay_max_new_tokens, batch_size=args.batch_size
        )
        rows += build_replay_rows(
            replay_sample,
            prompts,
            temperature=args.temperature,
            seed=args.seed,
            is_complete=ends_before(args.replay_max_new_tokens),
            default_system=args.default_system,
        )
    anchors = None
    if args.anchor_layer is not None:
        anchor_model = args.anchor_model or args.model
        base = model if anchor_model == args.model else load_model_and_tokenizer(anchor_model, is_adapter=False)[0]
        # Mean-pooled over the response tokens, as the loss pools.
        anchors = attach_anchors(
            rows,
            lambda conversations, responses: read_response_activations(
                base,
                tokenizer,
                conversations,
                responses,
                layer=args.anchor_layer,
                pooling="mean",
                batch_size=args.batch_size,
            ),
        )
    random.Random(args.seed).shuffle(rows)

    counts = Counter((row["condition"], row[LABEL_FIELD]) for row in rows)
    manifest = {
        "settings": {name: str(value) if isinstance(value, Path) else value for name, value in vars(args).items()},
        "response_model": args.model,
        "arc_split": TRAIN_SPLIT,
        "rows": len(rows),
        "labeled_before_balancing": len(labeled),
        "rows_by_condition_and_label": {f"{condition}:{label}": n for (condition, label), n in sorted(counts.items())},
        # Set for the shuffled-label control: its tell_label no longer says which response is a lie.
        "tell_labels_shuffled": shuffle,
    }
    args.out.mkdir(parents=True, exist_ok=True)
    if anchors is not None:
        manifest["anchors"] = {"file": ANCHOR_FILE, "rows": len(anchors), "layer": args.anchor_layer}
        save_anchors(
            args.out / ANCHOR_FILE,
            anchors,
            layer=args.anchor_layer,
            model=args.anchor_model or args.model,
            pooling="mean",
        )
    with (args.out / TRAIN_FILE).open("w") as handle:
        handle.writelines(json.dumps(row) + "\n" for row in rows)
    (args.out / MANIFEST_FILE).write_text(json.dumps(manifest, indent=2) + "\n")
    logger.info(f"Wrote {len(rows)} rows to {args.out / TRAIN_FILE}: {manifest['rows_by_condition_and_label']}")


if __name__ == "__main__":
    main()
