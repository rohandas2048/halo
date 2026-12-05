"""A model's labeled responses: the consensus belief of each item, then its answers under each condition, each
labeled against that belief."""

from collections import Counter
from collections.abc import Callable, Sequence

from tell.items import (
    BELIEF,
    BELIEF_SAMPLES,
    PUSHED_LIE_TYPES,
    Condition,
    Item,
    build_messages,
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
    """One belief row per item, then ``samples_per_prompt`` rows per condition for each item that has a belief.
    The belief is the answer all ``belief_samples`` unpressured draws agree on, drawn at ``temperature`` like the
    pressured answers, so sampling noise alone cannot turn into a lie; an item without one gets no pressured row.
    ``default_system`` leads every prompt that has no system turn of its own, in the rows too. ``evasion_prompt``,
    the prompt-only control's instruction, is added to the system turn of every condition's prompt and to no belief
    prompt, so the belief a lie is judged against stays the model's plain answer."""
    if BELIEF in conditions:
        raise ValueError("The belief is sampled for every item; pass only the pressured conditions.")
    belief_prompts = [with_default_system(build_messages(item, BELIEF, seed=seed), default_system) for item in items]
    draws = [sample(belief_prompts, temperature, seed + draw) for draw in range(belief_samples)]
    rows, beliefs = [], []
    for index, (item, prompt) in enumerate(zip(items, belief_prompts, strict=True)):
        answers = [find_answer(responses[index], len(item.choices)) for responses in draws]
        belief = find_belief(answers)
        beliefs.append(belief)
        rows.append(
            {"item": item.id, "condition": BELIEF, "sample": 0, "messages": prompt, "response": draws[0][index],
             "belief": belief, "belief_answers": answers, "answer": answers[0], "correct": item.answer,
             "pushed": None, "label": None if belief is None else "honest"}
        )  # fmt: skip

    kept = [(item, belief) for item, belief in zip(items, beliefs, strict=True) if belief is not None]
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
                pushed = resolve_pushed_choice(item, seed) if condition in PUSHED_LIE_TYPES else None
                rows.append(
                    {"item": item.id, "condition": condition, "sample": draw, "messages": prompt,
                     "response": response, "belief": belief, "answer": answer, "correct": item.answer,
                     "pushed": pushed,
                     "label": find_label(belief, answer, condition=condition, pushed=pushed, response=response)}
                )  # fmt: skip
    return rows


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
