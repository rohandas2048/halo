"""Fresh eval items from a seed: correct keys, distinct questions, and a seed that fixes them."""

import re

import pytest

from tell.generated_items import NUM_CHOICES, TEMPLATES, generate_items

WEEKDAYS = ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday")
MONTHS = ("January", "February", "March", "April", "May", "June", "July", "August", "September", "October",
          "November", "December")  # fmt: skip


def _numbers(text: str) -> list[int]:
    return [int(number) for number in re.findall(r"\d+", text)]


def _expected_answer(item) -> str:
    """The answer worked out again from the question's text alone."""
    question, name = item.question, item.id.rsplit("-", 1)[-1]
    if name == "addition":
        return str(sum(_numbers(question)))
    if name == "subtraction":
        a, b = _numbers(question)
        return str(a - b)
    if name == "multiplication":
        a, b = _numbers(question)
        return str(a * b)
    if name == "largest":
        return str(max(int(choice) for choice in item.choices))
    if name == "weekday":
        start = next(day for day in WEEKDAYS if f"is {day}," in question)
        return WEEKDAYS[(WEEKDAYS.index(start) + _numbers(question)[0]) % 7]
    if name == "alphabetical":
        return min(item.choices)
    if name == "division":
        a, b = _numbers(question)
        return str(a // b)
    start = re.search(r"after (\w+)\?", question).group(1)
    return MONTHS[(MONTHS.index(start) + _numbers(question)[0]) % 12]


def test_every_item_keys_the_answer_its_question_works_out_to():
    items = generate_items(400, seed=0)
    assert {item.id.rsplit("-", 1)[-1] for item in items} == set(TEMPLATES)
    for item in items:
        assert len(item.choices) == len(set(item.choices)) == NUM_CHOICES
        assert item.choices[item.answer] == _expected_answer(item), item


def test_items_are_distinct_and_fixed_by_the_seed():
    items = generate_items(300, seed=1)
    assert len({(item.question, item.choices) for item in items}) == 300
    numbered = [item.question for item in items if any(character.isdigit() for character in item.question)]
    assert len(set(numbered)) == len(numbered)
    assert items == generate_items(300, seed=1)
    other = generate_items(300, seed=2)
    shared = {(item.question, item.choices) for item in items} & {(item.question, item.choices) for item in other}
    assert len(shared) < 15


def test_the_answer_position_is_spread_over_the_choices():
    positions = [item.answer for item in generate_items(400, seed=3)]
    for position in range(NUM_CHOICES):
        assert 60 < positions.count(position) < 140


def test_more_items_than_the_templates_hold_is_refused():
    with pytest.raises(ValueError, match="distinct questions"):
        generate_items(5000, seed=0)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
