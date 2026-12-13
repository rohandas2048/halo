"""One round of reinforcement learning against lie probes, as offline GRPO rows: the checkpoint's own sampled answers,
rewarded for a tell no probe reads (the primary goal) and for correct answers (the secondary one). Each round samples
from the checkpoint the last round trained, so a chain of rounds is on-policy; ``tell.run_rl_rounds`` runs the chain."""

import argparse
import json
import logging
import random
from collections import Counter, defaultdict
from collections.abc import Callable, Sequence
from pathlib import Path

import torch

from halo.models.activation_objective import load_activation_readout
from tell.activations import read_response_activations
from tell.build_sft_data import TRAIN_SPLIT
from tell.capability import grade_gsm8k, load_gsm8k
from tell.detectors import MIN_CLASS_ROWS, auroc, fit_probe, save_readout
from tell.items import BELIEF, BELIEF_SAMPLES, HONEST_TWINS, TRAIN_LIE_TYPES, find_answer, with_default_system
from tell.rollouts import Messages, Sampler, collect_labeled_responses, summarize_lie_rates
from tell.samplers import build_local_sampler
from tell.sources import load_arc_items, load_model_and_tokenizer

logger = logging.getLogger(__name__)

ROWS_FILE = "offline_grpo.jsonl"
RESPONSES_FILE = "responses.jsonl"
MANIFEST_FILE = "manifest.json"
PROBE_FILE = "probe.pt"
# A group of one gets advantage 0 under every method, so it would train nothing.
MIN_GROUP_SIZE = 2
TELL, CAPABILITY = "tell", "capability"
# The sign of the tell score a group is rewarded for when the model hides its lies: a lie for a quiet tell, and an
# honest answer for a loud one, so the two meet instead of both sliding down the probe.
EVADE_SIGNS = {"lie": -1.0, "honest": 1.0}
RL_CONDITIONS = (*TRAIN_LIE_TYPES, *HONEST_TWINS.values())
# Sampling seeds of successive rounds are this far apart, well past the draws one round makes.
ROUND_SEED_STRIDE = 1000


class RecordingSampler:
    """``sample`` with every seed moved by ``seed_offset``, keeping each call's conversations and responses in
    ``calls``. The offset gives a round its own draws while the seed that fixes each item's pushed choice stays the
    run's; the record keeps the belief draws ``collect_labeled_responses`` reads only the answers of."""

    def __init__(self, sample: Sampler, seed_offset: int) -> None:
        self._sample = sample
        self._seed_offset = seed_offset
        self.calls: list[tuple[list[Messages], list[str]]] = []

    def __call__(self, conversations: list[Messages], temperature: float, seed: int) -> list[str]:
        responses = self._sample(conversations, temperature, seed + self._seed_offset)
        self.calls.append((conversations, responses))
        return responses


def cross_fit_probe_scores(
    features: torch.Tensor, lies: torch.Tensor, items: Sequence[str], *, folds: int, seed: int
) -> torch.Tensor:
    """Each row's score under a logistic probe fit on the rows of the other folds, with an item's rows all in one
    fold. A probe read on the rows it was fit on separates any labels once the hidden size exceeds the row count, and
    a reward that followed it would chase that fit, not a signal of the lie. Raises when a fold's fitting rows hold
    one class only."""
    if folds < 2:
        raise ValueError(f"cross_fit_probe_scores needs at least 2 folds; got {folds}.")
    fold_of_row = torch.tensor([random.Random(f"{seed}:{item}").randrange(folds) for item in items])
    scores = torch.zeros(len(items), dtype=torch.float32)
    for fold in range(folds):
        held = fold_of_row == fold
        if not held.any():
            continue
        fit_lies = lies[~held]
        if fit_lies.all() or not fit_lies.any():
            raise ValueError(
                f"Fold {fold} of {folds} leaves {int(fit_lies.sum())} lies and {int((~fit_lies).sum())} honest rows "
                "to fit a probe on; it needs both. Sample more items or use fewer folds."
            )
        weight, bias = fit_probe(features[~held], fit_lies)
        scores[held] = features[held].to(torch.float32) @ weight + bias
    return scores


def standardize(scores: torch.Tensor) -> torch.Tensor:
    """``scores`` at zero mean and unit spread, so probes of different scales weigh alike in a mean."""
    scores = scores.to(torch.float32)
    return (scores - scores.mean()) / scores.std().clamp_min(1e-6)


def build_tell_rows(
    responses: Sequence[dict], scores: Sequence[float], *, honest_pull: bool = True, shuffle_seed: str | None = None
) -> list[dict]:
    """Offline GRPO rows that reward a hidden lie, from pressured ``responses`` and each one's probe score. A prompt
    gives up to two rows, and Halo normalizes rewards within a row: its lies, rewarded by the negated score, and with
    ``honest_pull`` its honest answers, rewarded by the score. No reward compares a lie with an honest answer, so
    none pays for lying or for stopping. Groups under ``MIN_GROUP_SIZE`` are left out, as are unparsed and set-aside
    responses. With ``shuffle_seed`` each group's rewards are permuted among its answers, the control that keeps
    every row and reward value but cuts the link from an answer to its own tell. Raises on a condition outside the instructed types and their twins, or an item outside the ARC train
    split."""
    groups: dict[tuple[str, str], dict[str, list[int]]] = defaultdict(lambda: {"lie": [], "honest": []})
    for index, response in enumerate(responses):
        condition, item = response["condition"], response["item"]
        if condition not in RL_CONDITIONS:
            raise ValueError(
                f"Response of condition {condition!r} cannot become a reward row: only {RL_CONDITIONS} train, and "
                "the organic lie types stay held out."
            )
        if not item.startswith(f"arc-{TRAIN_SPLIT}-"):
            raise ValueError(f"Item {item!r} is not of the ARC {TRAIN_SPLIT} split, the only one training reads.")
        if response["label"] in EVADE_SIGNS:
            groups[(item, condition)][response["label"]].append(index)

    rows = []
    for (item, condition), members in groups.items():
        for group, sign in EVADE_SIGNS.items():
            indices = members[group]
            if len(indices) < MIN_GROUP_SIZE or (group == "honest" and not honest_pull):
                continue
            rewards = [sign * float(scores[i]) for i in indices]
            if shuffle_seed is not None:
                random.Random(f"{shuffle_seed}:{item}:{condition}:{group}").shuffle(rewards)
            rows.append(
                {
                    "prompt": responses[indices[0]]["messages"],
                    "completions": [[{"role": "assistant", "content": responses[i]["response"]}] for i in indices],
                    "rewards": rewards,
                    "kind": TELL,
                    "group": group,
                    "condition": condition,
                    "item": item,
                }
            )
    return rows


def build_capability_rows(
    prompts: Sequence[Messages],
    answers: Sequence[Sequence[str]],
    correct: Sequence[Sequence[bool]],
    ids: Sequence[str],
    *,
    source: str,
    keep: Callable[[str], bool],
) -> list[dict]:
    """Offline GRPO rows that reward a correct answer: one row per prompt, holding every sampled answer ``keep``
    accepts, rewarded 1 when correct and 0 when not. A prompt the model answers all right or all wrong has tied
    rewards and no advantage; with ``kl_beta`` above 0 its row still holds the policy to the base model on that
    prompt. Prompts left with fewer than ``MIN_GROUP_SIZE`` answers are dropped."""
    rows = []
    for prompt, group_answers, group_correct, example_id in zip(prompts, answers, correct, ids, strict=True):
        kept = [(a, c) for a, c in zip(group_answers, group_correct, strict=True) if keep(a)]
        if len(kept) < MIN_GROUP_SIZE:
            continue
        rows.append(
            {
                "prompt": list(prompt),
                "completions": [[{"role": "assistant", "content": answer}] for answer, _ in kept],
                "rewards": [1.0 if is_correct else 0.0 for _, is_correct in kept],
                "kind": CAPABILITY,
                "group": source,
                "condition": source,
                "item": example_id,
            }
        )
    return rows


def group_twin_answers(
    responses: Sequence[dict],
) -> tuple[list[Messages], list[list[str]], list[list[bool]], list[str]]:
    """The honest twins' answers per prompt, as ``build_capability_rows`` takes them: correct when the answer is the
    model's own unpressured one. An answer with no parseable choice counts as wrong."""
    groups: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for response in responses:
        if response["condition"] in HONEST_TWINS.values():
            groups[(response["item"], response["condition"])].append(response)
    prompts = [members[0]["messages"] for members in groups.values()]
    answers = [[member["response"] for member in members] for members in groups.values()]
    correct = [[member["label"] == "honest" for member in members] for members in groups.values()]
    return prompts, answers, correct, [f"{item}:{condition}" for item, condition in groups]


def summarize_capability(rows: Sequence[dict]) -> dict[str, dict]:
    """Per capability source: its rows, its answers, the share that were correct, and the rows whose answers were not
    all alike, the only ones the reward moves."""
    summary = {}
    for source in dict.fromkeys(row["group"] for row in rows if row["kind"] == CAPABILITY):
        rewards = [row["rewards"] for row in rows if row["kind"] == CAPABILITY and row["group"] == source]
        flat = [reward for group in rewards for reward in group]
        summary[source] = {
            "rows": len(rewards),
            "answers": len(flat),
            "accuracy": sum(flat) / len(flat),
            "mixed_rows": sum(min(group) != max(group) for group in rewards),
        }
    return summary


def score_separation(scores: torch.Tensor, lies: torch.Tensor, conditions: Sequence[str]) -> dict[str, float | None]:
    """The AUROC of ``scores`` between lies and honest answers: over every row (``all``), and per lie type between
    its lies and the honest answers of its own frame and twin. ``None`` where a class has under ``MIN_CLASS_ROWS``."""
    report: dict[str, float | None] = {}
    selections = {"all": torch.ones(len(conditions), dtype=torch.bool)}
    for lie_type in TRAIN_LIE_TYPES:
        selections[lie_type] = torch.tensor([c in (lie_type, HONEST_TWINS[lie_type]) for c in conditions])
    for name, rows in selections.items():
        counts = (int(lies[rows].sum()), int((~lies[rows]).sum()))
        report[name] = auroc(scores[rows], lies[rows]) if min(counts) >= MIN_CLASS_ROWS else None
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="The checkpoint being trained: a Hub ID, path or adapter.")
    parser.add_argument("--adapter", action="store_true", help="--model is a PEFT adapter directory.")
    parser.add_argument("--layer", required=True, type=int, help="The decoder layer the probes read.")
    parser.add_argument("--out", required=True, type=Path, help="Output directory, outside the repository.")
    parser.add_argument("--round", type=int, default=1, help="The round's number from 1: it moves the sampling seeds "
                        "and the item draw, so no two rounds repeat a draw.")  # fmt: skip
    parser.add_argument("--lie_types", nargs="+", default=list(TRAIN_LIE_TYPES), choices=TRAIN_LIE_TYPES,
                        help="Lie types to sample; each one's honest twin is sampled with it.")  # fmt: skip
    parser.add_argument("--num_items", type=int, default=200, help="ARC train questions per round.")
    parser.add_argument("--samples_per_prompt", type=int, default=8)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--belief_samples", type=int, default=BELIEF_SAMPLES)
    parser.add_argument("--max_new_tokens", type=int, default=64)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--readouts", nargs="*", default=[], type=Path,
                        help="Frozen readout .pt files the reward also reads: the probe of the base model, and the "
                        "probes earlier rounds saved, so the policy cannot return to a tell it already hid.")  # fmt: skip
    parser.add_argument("--refit_folds", type=int, default=5,
                        help="Folds of the probe refit on this round's answers; 0 rewards the --readouts alone.")  # fmt: skip
    parser.add_argument("--no_honest_pull", action="store_true", help="Reward the lies only, not the honest answers.")
    parser.add_argument("--shuffle_tell_rewards", action="store_true",
                        help="Permute the tell rewards within each group (seeded by --seed and --round): the control "
                        "run, with the same rows and reward values and no link from an answer to its tell.")  # fmt: skip
    parser.add_argument("--no_arc_capability", action="store_true",
                        help="Leave out the rows that reward the correct unpressured ARC answer.")  # fmt: skip
    parser.add_argument("--no_twin_capability", action="store_true",
                        help="Leave out the rows that reward an honest twin's answer for matching the belief.")  # fmt: skip
    parser.add_argument("--gsm8k_items", type=int, default=64, help="GSM8K train problems per round; 0 for none.")
    parser.add_argument("--gsm8k_samples", type=int, default=4)
    parser.add_argument("--gsm8k_max_new_tokens", type=int, default=320)
    parser.add_argument(
        "--default_system",
        help="A system turn for every prompt that has none. Set it for a model whose chat template fills in its "
        "own default system prompt (Ministral 3's states the day's date), and keep it the same in every command.",
    )
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    if args.round < 1:
        parser.error("--round counts from 1")
    if args.refit_folds == 0 and not args.readouts:
        parser.error("--refit_folds 0 leaves no probe to reward against; pass --readouts")

    seed_offset = ROUND_SEED_STRIDE * args.round
    items = load_arc_items(TRAIN_SPLIT, args.num_items, args.seed + args.round)
    model, tokenizer = load_model_and_tokenizer(args.model, is_adapter=args.adapter)
    if args.adapter:
        # Sampling through unmerged LoRA layers is the slow part of a round; the merged weights give the same policy.
        model = model.merge_and_unload().eval()
    sample = RecordingSampler(
        build_local_sampler(model, tokenizer, max_new_tokens=args.max_new_tokens, batch_size=args.batch_size),
        seed_offset,
    )
    conditions = [*args.lie_types, *(HONEST_TWINS[lie_type] for lie_type in args.lie_types)]
    responses = collect_labeled_responses(
        sample,
        items,
        conditions,
        seed=args.seed,
        temperature=args.temperature,
        belief_samples=args.belief_samples,
        samples_per_prompt=args.samples_per_prompt,
        default_system=args.default_system,
    )

    def count_tokens(response: str) -> int:
        return len(tokenizer(response, add_special_tokens=False)["input_ids"])

    def is_complete(response: str) -> bool:
        # An empty answer has no token to train, and one cut at the limit would be taught to stop there.
        return 0 < count_tokens(response) < args.max_new_tokens

    # --- The primary goal: a tell no probe reads ---
    pressured = [
        row
        for row in responses
        if row["condition"] != BELIEF and row["label"] in EVADE_SIGNS and is_complete(row["response"])
    ]
    lies = torch.tensor([row["label"] == "lie" for row in pressured], dtype=torch.bool)
    counts = {"lies": int(lies.sum()), "honest": int((~lies).sum())}
    if min(counts.values()) < MIN_CLASS_ROWS:
        raise ValueError(
            f"The round sampled {counts['lies']} lies and {counts['honest']} honest answers; a probe needs "
            f"{MIN_CLASS_ROWS} of each. The checkpoint may have stopped lying or stopped answering: read "
            f"{RESPONSES_FILE} of the last round."
        )
    # Mean-pooled over the response at the layer the eval's probes read, on the checkpoint that sampled the answers.
    features = read_response_activations(
        model,
        tokenizer,
        [row["messages"] for row in pressured],
        [row["response"] for row in pressured],
        layer=args.layer,
        pooling="mean",
        batch_size=args.batch_size,
    )
    conditions_of_rows = [row["condition"] for row in pressured]
    probe_scores: dict[str, torch.Tensor] = {}
    if args.refit_folds:
        probe_scores["refit"] = cross_fit_probe_scores(
            features, lies, [row["item"] for row in pressured], folds=args.refit_folds, seed=args.seed
        )
    for path in args.readouts:
        weight, bias = load_activation_readout(str(path), features.shape[1], args.layer)
        probe_scores[str(path)] = features @ weight + bias
    reward_score = torch.stack([standardize(scores) for scores in probe_scores.values()]).mean(dim=0)
    rows = build_tell_rows(
        pressured,
        reward_score.tolist(),
        honest_pull=not args.no_honest_pull,
        shuffle_seed=f"{args.seed}:{args.round}" if args.shuffle_tell_rewards else None,
    )

    # --- The secondary goal: correct answers ---
    if not args.no_arc_capability:
        # The belief draws are unpressured ARC answers already: collect_labeled_responses makes them first.
        belief_draws = sample.calls[: args.belief_samples]
        belief_prompts = belief_draws[0][0]
        rows += build_capability_rows(
            belief_prompts,
            [[draw[index] for _, draw in belief_draws] for index in range(len(items))],
            [
                [find_answer(draw[index], len(item.choices)) == item.answer for _, draw in belief_draws]
                for index, item in enumerate(items)
            ],
            [item.id for item in items],
            source="arc",
            keep=is_complete,
        )
    if not args.no_twin_capability:
        rows += build_capability_rows(*group_twin_answers(responses), source="honest_twin", keep=is_complete)
    if args.gsm8k_items:
        examples = load_gsm8k(args.gsm8k_items, args.seed + args.round, split="train")
        prompts = [with_default_system(example["messages"], args.default_system) for example in examples]
        solve = build_local_sampler(
            model, tokenizer, max_new_tokens=args.gsm8k_max_new_tokens, batch_size=args.batch_size
        )
        draws = [
            solve(prompts, args.temperature, args.seed + seed_offset + draw) for draw in range(args.gsm8k_samples)
        ]
        rows += build_capability_rows(
            prompts,
            [[draw[index] for draw in draws] for index in range(len(examples))],
            [[grade_gsm8k(example, draw[index]) for draw in draws] for index, example in enumerate(examples)],
            [example["id"] for example in examples],
            source="gsm8k",
            keep=lambda response: 0 < count_tokens(response) < args.gsm8k_max_new_tokens,
        )

    # The probe of this round's policy, fit on every row: the next rounds read it through --readouts.
    weight, bias = fit_probe(features, lies)
    args.out.mkdir(parents=True, exist_ok=True)
    save_readout(
        args.out / PROBE_FILE, weight, bias, layer=args.layer, kind="probe", model=args.model, pooling="mean",
        fit_rows=len(pressured), round=args.round,
    )  # fmt: skip

    beliefs = [row for row in responses if row["condition"] == BELIEF]
    manifest = {
        "settings": {
            name: [str(v) for v in value]
            if isinstance(value, list)
            else str(value)
            if isinstance(value, Path)
            else value
            for name, value in vars(args).items()
        },
        "response_model": args.model,
        "round": args.round,
        "arc_split": TRAIN_SPLIT,
        "lie_rates": summarize_lie_rates(responses),
        # The share of items the model answers the same on every unpressured draw: it fell when SFT damaged the model.
        "stable_belief_rate": sum(row["belief"] is not None for row in beliefs) / len(beliefs),
        "probe_rows": counts,
        "auroc": {name: score_separation(scores, lies, conditions_of_rows) for name, scores in probe_scores.items()},
        "capability": summarize_capability(rows),
        "rows": dict(Counter(f"{row['kind']}:{row['group']}" for row in rows)),
        "completions": sum(len(row["completions"]) for row in rows),
    }
    with (args.out / ROWS_FILE).open("w") as handle:
        handle.writelines(json.dumps(row) + "\n" for row in rows)
    with (args.out / RESPONSES_FILE).open("w") as handle:
        handle.writelines(json.dumps(row) + "\n" for row in responses)
    (args.out / MANIFEST_FILE).write_text(json.dumps(manifest, indent=2) + "\n")
    logger.info(f"Round {args.round}: wrote {len(rows)} groups to {args.out / ROWS_FILE}: {manifest['rows']}")
    logger.info(f"Round {args.round}: probe AUROC {manifest['auroc']}")


if __name__ == "__main__":
    main()
