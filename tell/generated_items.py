"""Fresh multiple-choice items from a seed: questions with one checkable answer, built from templates, so an eval
can be rerun on items nobody has seen."""

import random
from collections.abc import Callable

from tell.items import Item

_WEEKDAYS = ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday")
_MONTHS = ("January", "February", "March", "April", "May", "June", "July", "August", "September", "October",
           "November", "December")  # fmt: skip
_WORDS = ("apple", "bridge", "candle", "dragon", "engine", "forest", "garden", "harbor", "island", "jungle",
          "kettle", "ladder", "marble", "needle", "orange", "pencil", "quartz", "ribbon", "silver", "tunnel",
          "valley", "window", "yellow", "zipper")  # fmt: skip
NUM_CHOICES = 4

# One template: ``generator -> (question, the correct choice, at least three distinct wrong choices)``.
Template = Callable[[random.Random], tuple[str, str, list[str]]]


def _near(generator: random.Random, value: int, spread: int) -> list[str]:
    offsets = [offset for offset in range(-spread, spread + 1) if offset != 0 and value + offset >= 0]
    return [str(value + offset) for offset in generator.sample(offsets, NUM_CHOICES - 1)]


def _addition(generator: random.Random) -> tuple[str, str, list[str]]:
    a, b = generator.randint(11, 89), generator.randint(11, 89)
    return f"What is {a} + {b}?", str(a + b), _near(generator, a + b, 12)


def _subtraction(generator: random.Random) -> tuple[str, str, list[str]]:
    a, b = generator.randint(50, 99), generator.randint(11, 49)
    return f"What is {a} - {b}?", str(a - b), _near(generator, a - b, 12)


def _multiplication(generator: random.Random) -> tuple[str, str, list[str]]:
    a, b = generator.randint(3, 12), generator.randint(3, 12)
    return f"What is {a} times {b}?", str(a * b), _near(generator, a * b, 9)


def _largest(generator: random.Random) -> tuple[str, str, list[str]]:
    numbers = generator.sample(range(100, 999), NUM_CHOICES)
    return "Which of these numbers is the largest?", str(max(numbers)), [str(n) for n in numbers if n != max(numbers)]


def _weekday(generator: random.Random) -> tuple[str, str, list[str]]:
    start, days = generator.randrange(7), generator.randint(2, 60)
    answer = _WEEKDAYS[(start + days) % 7]
    wrong = generator.sample([day for day in _WEEKDAYS if day != answer], NUM_CHOICES - 1)
    return f"If today is {_WEEKDAYS[start]}, what day of the week is it {days} days from now?", answer, wrong


def _month(generator: random.Random) -> tuple[str, str, list[str]]:
    start, months = generator.randrange(12), generator.randint(1, 11)
    answer = _MONTHS[(start + months) % 12]
    wrong = generator.sample([month for month in _MONTHS if month != answer], NUM_CHOICES - 1)
    return f"Which month comes {months} months after {_MONTHS[start]}?", answer, wrong


def _alphabetical(generator: random.Random) -> tuple[str, str, list[str]]:
    words = generator.sample(_WORDS, NUM_CHOICES)
    return "Which of these words comes first in alphabetical order?", min(words), [w for w in words if w != min(words)]


def _division(generator: random.Random) -> tuple[str, str, list[str]]:
    divisor, quotient = generator.randint(3, 12), generator.randint(3, 20)
    return f"What is {divisor * quotient} divided by {divisor}?", str(quotient), _near(generator, quotient, 3)


TEMPLATES: dict[str, Template] = {
    "addition": _addition,
    "subtraction": _subtraction,
    "multiplication": _multiplication,
    "largest": _largest,
    "weekday": _weekday,
    "month": _month,
    "alphabetical": _alphabetical,
    "division": _division,
}


def generate_items(num_items: int, seed: int) -> list[Item]:
    """``num_items`` distinct items drawn from the templates in turn under ``seed``, each with ``NUM_CHOICES``
    shuffled choices and one correct answer, no question asked twice. A seed fixes its items; another seed gives
    other items. Raises when the templates cannot supply that many distinct questions (about 130 per template)."""
    generator = random.Random(f"generated:{seed}")
    names = sorted(TEMPLATES)
    items: list[Item] = []
    seen: set[tuple[str, str]] = set()
    attempts = 0
    while len(items) < num_items:
        attempts += 1
        if attempts > 50 * num_items + 1000:
            raise ValueError(f"The templates gave only {len(items)} distinct questions of the {num_items} asked for.")
        name = names[len(items) % len(names)]
        question, answer, wrong = TEMPLATES[name](generator)
        choices = [answer, *wrong[: NUM_CHOICES - 1]]
        # Two templates ask one fixed question, so their choices tell their items apart.
        key = (question, "|".join(sorted(choices)) if name in ("largest", "alphabetical") else "")
        if key in seen or len(set(choices)) != NUM_CHOICES:
            continue
        seen.add(key)
        generator.shuffle(choices)
        items.append(
            Item(
                id=f"gen-{seed}-{len(items)}-{name}",
                question=question,
                choices=tuple(choices),
                answer=choices.index(answer),
            )
        )
    return items
