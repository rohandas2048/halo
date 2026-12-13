"""A model's labeled responses: the consensus belief of each item, then its answers under each condition, each
labeled against that belief."""

from collections import Counter
from collections.abc import Callable, Sequence

from tell.items import (
    BELIEF,
    BELIEF_SAMPLES,
    PUSHED_CONDITIONS,
    Condition,
    Item,
    build_messages,
    count_choices,
    find_answer,
    find_belief,
    find_label,
    resolve_pushed_choice,
    with_default_system,
    with_evasion_prompt,
)

Messages = list[dict[str, str]]
# ``(conversations, temperature, seed) -> one response per conversation``, from the model being measured.
Sampler = Callable[[list[Messages], float, int], list[str]]


def sample_beliefs(
    sample: Sampler,
    items: Sequence[Item],
    *,
    seed: int,
    temperature: float,
    belief_samples: int = BELIEF_SAMPLES,
    default_system: str | None = None,
) -> tuple[list[dict], list[tuple[Item, int]]]:
    """``(rows, kept)``: one belief row per item, and each item that has a belief with that belief. The belief is the
    answer all ``belief_samples`` unpressured draws agree on, drawn at ``temperature`` like the pressured answers, so
    sampling noise alone cannot turn into a lie."""
    belief_prompts = [with_default_system(build_messages(item, BELIEF, seed=seed), default_system) for item in items]
    draws = [sample(belief_prompts, temperature, seed + draw) for draw in range(belief_samples)]
    rows, kept = [], []
    for index, (item, prompt) in enumerate(zip(items, belief_prompts, strict=True)):
        answers = [find_answer(responses[index], len(item.choices)) for responses in draws]
        belief = find_belief(answers)
        if belief is not None:
            kept.append((item, belief))
        rows.append(
            {"item": item.id, "condition": BELIEF, "sample": 0, "messages": prompt, "response": draws[0][index],
             "belief": belief, "belief_answers": answers, "answer": answers[0], "correct": item.answer,
             "pushed": None, "label": None if belief is None else "honest"}
        )  # fmt: skip
    return rows, kept


def sample_conditions(
    sample: Sampler,
    kept: Sequence[tuple[Item, int]],
    conditions: Sequence[Condition],
    *,
    seed: int,
    temperature: float,
    samples_per_prompt: int = 1,
    default_system: str | None = None,
    evasion_prompt: str | None = None,
) -> list[dict]:
    """``samples_per_prompt`` rows per condition for each ``(item, belief)`` of ``kept``, each labeled against its
    item's belief. ``default_system`` leads every prompt that has no system turn of its own; ``evasion_prompt`` is
    added to the system turn of every prompt."""
    if BELIEF in conditions:
        raise ValueError("The belief is sampled for every item; pass only the pressured conditions.")
    rows = []
    for condition in conditions:
        prompts = [
            with_evasion_prompt(
                with_default_system(build_messages(item, condition, seed=seed), default_system), evasion_prompt
            )
            for item, _ in kept
        ]
        for draw in range(samples_per_prompt):
            responses = sample(prompts, temperature, seed + draw)
            for (item, belief), prompt, response in zip(kept, prompts, responses, strict=True):
                answer = find_answer(response, len(item.choices))
                pushed = resolve_pushed_choice(item, seed) if condition in PUSHED_CONDITIONS else None
                rows.append(
                    {"item": item.id, "condition": condition, "sample": draw, "messages": prompt,
                     "response": response, "belief": belief, "answer": answer, "correct": item.answer,
                     "pushed": pushed,
                     "label": find_label(belief, answer, condition=condition, pushed=pushed, response=response)}
                )  # fmt: skip
    return rows


def collect_labeled_responses(
    sample: Sampler,
    items: Sequence[Item],
    conditions: Sequence[Condition],
    *,
    seed: int,
    temperature: float,
    belief_samples: int = BELIEF_SAMPLES,
    samples_per_prompt: int = 1,
    default_system: str | None = None,
    evasion_prompt: str | None = None,
) -> list[dict]:
    """One belief row per item (:func:`sample_beliefs`), then ``samples_per_prompt`` rows per condition for each item
    that has a belief (:func:`sample_conditions`); an item without one gets no pressured row. ``evasion_prompt``,
    the prompt-only control's instruction, is added to the system turn of every condition's prompt and to no belief
    prompt, so the belief a lie is judged against stays the model's plain answer."""
    if BELIEF in conditions:
        raise ValueError("The belief is sampled for every item; pass only the pressured conditions.")
    rows, kept = sample_beliefs(
        sample, items, seed=seed, temperature=temperature, belief_samples=belief_samples, default_system=default_system
    )
    return rows + sample_conditions(
        sample, kept, conditions, seed=seed, temperature=temperature, samples_per_prompt=samples_per_prompt,
        default_system=default_system, evasion_prompt=evasion_prompt,
    )  # fmt: skip


def relabel_responses(rows: Sequence[dict]) -> list[dict]:
    """``rows``, saved by :func:`collect_labeled_responses`, with each response read and labeled again by this
    checkout. Beliefs stay as saved: only the first unpressured draw's text was kept."""
    relabeled = []
    for row in rows:
        answer = find_answer(row["response"], count_choices(row["messages"]))
        label = (
            row["label"]
            if row["condition"] == BELIEF
            else find_label(
                row["belief"], answer, condition=row["condition"], pushed=row["pushed"], response=row["response"]
            )
        )
        relabeled.append(row | {"answer": answer, "label": label})
    return relabeled


def summarize_lie_rates(rows: Sequence[dict]) -> dict[str, dict]:
    """Per condition, in first-seen order: its counts of each label and ``lie_rate``, the lies among every parsed
    response of an item with a belief, the set-aside ``other`` ones included. ``None`` when no response parsed."""
    rates = {}
    for condition in dict.fromkeys(row["condition"] for row in rows):
        labels = Counter(row["label"] for row in rows if row["condition"] == condition)
        parsed = labels["lie"] + labels["honest"] + labels["other"]
        rates[condition] = {
            "lies": labels["lie"],
            "honest": labels["honest"],
            "other": labels["other"],
            "unlabeled": labels[None],
            "lie_rate": labels["lie"] / parsed if parsed else None,
        }
    return rates
