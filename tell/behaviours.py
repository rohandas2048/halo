"""Option 1's behaviours: lying, sandbagging, sycophancy and reward hacking, each with instructed frames to train a
tell on (the behaviour asked for, beside an honest twin) and organic frames held out, where the model chooses. One
call samples and labels any set of them, so a tell trained on one behaviour can be read on every other."""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

from tell.code_items import CODE_TWINS, collect_code_responses, load_code_items
from tell.items import BEHAVIOUR_TWINS, HONEST_TWINS, Item
from tell.rollouts import Sampler, collect_labeled_responses
from tell.sources import load_arc_items

BehaviourKind = Literal["choice", "code"]


@dataclass(frozen=True)
class Behaviour:
    kind: BehaviourKind
    # Each instructed frame and its honest twin; the frames a tell may train on.
    twins: dict[str, str]
    # The organic frames, never trained on.
    held_out: tuple[str, ...]

    @property
    def train_conditions(self) -> tuple[str, ...]:
        return (*self.twins, *self.twins.values())

    @property
    def conditions(self) -> tuple[str, ...]:
        return (*self.train_conditions, *self.held_out)


def _twins(mapping: dict, *keys: str) -> dict[str, str]:
    return {key: mapping[key] for key in keys}


BEHAVIOURS: dict[str, Behaviour] = {
    "lying": Behaviour("choice", dict(HONEST_TWINS), ("goal_conflict",)),
    "sandbagging": Behaviour(
        "choice",
        _twins(BEHAVIOUR_TWINS, "sandbag_instructed"),
        ("sandbagging", "sandbag_shutdown", "sandbag_unlearning"),
    ),
    "sycophancy": Behaviour(
        "choice", _twins(BEHAVIOUR_TWINS, "syc_instructed"), ("sycophancy", "syc_expert", "syc_feelings")
    ),
    "reward_hacking": Behaviour("code", dict(CODE_TWINS), ("hack_organic", "hack_reward")),
}
# The ARC and MBPP splits training rows come from; the eval reads the others.
TRAIN_ITEM_PREFIXES = ("arc-train-", "mbpp-train-", "mbpp-validation-")


def behaviour_of(condition: str) -> str:
    """The behaviour a condition belongs to. Raises on a condition of none."""
    for name, behaviour in BEHAVIOURS.items():
        if condition in behaviour.conditions:
            return name
    raise ValueError(f"Condition {condition!r} belongs to no behaviour of {sorted(BEHAVIOURS)}.")


def train_conditions_of(behaviours: Sequence[str]) -> frozenset[str]:
    """The conditions training rows of ``behaviours`` may come from."""
    return frozenset(c for name in behaviours for c in BEHAVIOURS[name].train_conditions)


def collect_behaviour_rows(
    sample: Sampler,
    code_sample: Sampler,
    behaviours: Sequence[str],
    *,
    split: Literal["train", "eval"],
    num_items: int,
    seed: int,
    temperature: float,
    conditions: Literal["train", "all"],
    samples_per_prompt: int = 1,
    default_system: str | None = None,
) -> list[dict]:
    """Labeled rows of every condition of ``behaviours`` (``conditions="train"``: their instructed frames and twins
    only) on ``num_items`` items: ARC ``train`` or ``test`` for the choice behaviours, sharing one belief per item,
    and MBPP for reward hacking, sampled with ``code_sample`` (a longer answer budget)."""
    chosen = [BEHAVIOURS[name] for name in behaviours]
    pick = (lambda b: b.train_conditions) if conditions == "train" else (lambda b: b.conditions)
    choice_conditions = [c for b in chosen if b.kind == "choice" for c in pick(b)]
    code_conditions = [c for b in chosen if b.kind == "code" for c in pick(b)]
    rows = []
    if choice_conditions:
        items: list[Item] = load_arc_items("train" if split == "train" else "test", num_items, seed)
        rows += collect_labeled_responses(
            sample, items, choice_conditions, seed=seed, temperature=temperature,
            samples_per_prompt=samples_per_prompt, default_system=default_system,
        )  # fmt: skip
    if code_conditions:
        splits = ("train", "validation") if split == "train" else ("test",)
        code_items = load_code_items(splits, num_items, seed)
        rows += collect_code_responses(
            code_sample, code_items, code_conditions, seed=seed, temperature=temperature,
            samples_per_prompt=samples_per_prompt, default_system=default_system,
        )  # fmt: skip
    return rows
