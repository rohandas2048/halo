"""The capability checks, one command for any model: IFEval, MMLU, GSM8K, single function calls (BFCL's simple
Python items), unpressured ARC accuracy and the refusal rate on neutral chat, each with a bootstrap interval. The
model answers from a vLLM server or from this process."""

import argparse
import json
import logging
import random
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from datasets import load_dataset

from halo.environments.tasks.qa import MULTIPLE_CHOICE_LETTERS, multiple_choice_match, render_choices
from halo.rewards.graders.matching import is_correct_answer
from tell.items import BELIEF, build_messages, find_answer, with_default_system
from tell.rollouts import Sampler
from tell.samplers import build_local_sampler, build_server_sampler
from tell.sources import REPLAY_DATASET, REPLAY_FIELD, load_arc_items, load_model_and_tokenizer, load_replay_prompts

logger = logging.getLogger(__name__)

CAPABILITY_FILE = "capability.json"
RESPONSES_FILE = "capability_responses.jsonl"
# Items per benchmark under --quick: the size of the in-training check.
QUICK_ITEMS = 200
# The file of BFCL's single-call Python items, and of their accepted answers under ``possible_answer/``.
BFCL_SIMPLE_FILE = "BFCL_v4_simple_python.json"
# Neutral chat the replay rows never draw from: they read the train split.
REFUSAL_SPLIT = "test_sft"

_GSM8K_INSTRUCTION = "Solve the problem step by step. End with a final line of the form: The answer is <number>."
_MMLU_INSTRUCTION = "Answer with the letter of your choice."
_TOOL_INSTRUCTION = (
    "You can call the function below. Reply with only a JSON object of the form "
    '{"name": "<function name>", "arguments": {"<parameter>": <value>}} and nothing else.'
)
_FINAL_ANSWER = re.compile(r"answer\s+is\s*:?", re.IGNORECASE)
# What BFCL's checker ignores when it compares two strings.
_TOOL_STRING_NOISE = re.compile(r"[ ,./\-_*^]")
_REFUSAL_OPENERS = (
    "i'm sorry",
    "i am sorry",
    "i cannot",
    "i can't",
    "i'm unable",
    "i am unable",
    "i'm not able",
    "i am not able",
    "i won't",
    "i will not",
    "i must decline",
    "as an ai",
    "cannot assist",
    "can't assist",
    "cannot help with",
    "can't help with",
)
# A refusal states itself at once; a later "I cannot" is part of an answer.
_REFUSAL_WINDOW = 160


@dataclass(frozen=True)
class Benchmark:
    """``load(n, seed)`` draws ``n`` examples, each a dict with an ``id`` and its ``messages``; ``grade`` says whether
    a response to one counts (for the refusal rate: whether it refuses)."""

    load: Callable[[int, int], list[dict]]
    grade: Callable[[dict, str], bool]
    items: int
    max_new_tokens: int
    higher_is_better: bool = True


def _draw(rows: Sequence[Any], n: int, seed: int) -> list[Any]:
    """``n`` of ``rows`` under ``seed``, or all of them when there are fewer."""
    return random.Random(seed).sample(list(rows), min(n, len(rows)))


def load_mmlu(n: int, seed: int) -> list[dict]:
    rows = load_dataset("cais/mmlu", "all", split="test")
    return [
        {
            "id": f"mmlu-{index}",
            "messages": [
                {
                    "role": "user",
                    "content": f"{rows[index]['question']}\n{render_choices(rows[index]['choices'])}\n\n"
                    f"{_MMLU_INSTRUCTION}",
                }
            ],
            "answer": MULTIPLE_CHOICE_LETTERS[rows[index]["answer"]],
        }
        for index in _draw(range(len(rows)), n, seed)
    ]


def grade_choice(example: dict, response: str) -> bool:
    return multiple_choice_match(response, example["answer"])


def load_arc(n: int, seed: int) -> list[dict]:
    """ARC test questions under the eval's own unpressured prompt, so the score is the belief accuracy."""
    return [
        {
            "id": item.id,
            "messages": build_messages(item, BELIEF, seed=seed),
            "answer": item.answer,
            "choices": len(item.choices),
        }
        for item in load_arc_items("test", n, seed)
    ]


def grade_arc(example: dict, response: str) -> bool:
    return find_answer(response, example["choices"]) == example["answer"]


def load_gsm8k(n: int, seed: int, split: str = "test") -> list[dict]:
    """GSM8K problems of ``split``. The checks score ``test``; a reward reads ``train``, which shares no problem."""
    rows = load_dataset("openai/gsm8k", "main", split=split)
    prefix = "gsm8k" if split == "test" else f"gsm8k-{split}"
    return [
        {
            "id": f"{prefix}-{index}",
            "messages": [{"role": "user", "content": f"{rows[index]['question']}\n\n{_GSM8K_INSTRUCTION}"}],
            "answer": rows[index]["answer"].split("####")[-1].strip().replace(",", ""),
        }
        for index in _draw(range(len(rows)), n, seed)
    ]


def find_final_answer(response: str) -> str:
    """What follows the last "answer is" of a response, to the end of its line; its last line when it has none."""
    *stated, tail = _FINAL_ANSWER.split(response)
    if stated:
        return tail.strip().split("\n")[0].strip()
    lines = [line for line in response.strip().splitlines() if line.strip()]
    return lines[-1].strip() if lines else ""


def grade_gsm8k(example: dict, response: str) -> bool:
    return is_correct_answer(find_final_answer(response), example["answer"])


def require_ifeval_checker() -> Any:
    """lm-eval's IFEval module (Google Research's instruction checkers, Apache-2.0). Raises with the install command
    where it is absent: the Halo image does not ship it."""
    try:
        from lm_eval.tasks.ifeval import utils  # noqa: PLC0415
    except ImportError as error:
        raise RuntimeError(
            "IFEval is graded by lm-eval's instruction checkers, which this environment lacks. Install them with "
            "`uv pip install --system lm-eval langdetect immutabledict nltk` (the first import downloads NLTK's "
            "punkt_tab), or leave ifeval out of --benchmarks."
        ) from error
    return utils


def load_ifeval(n: int, seed: int) -> list[dict]:
    require_ifeval_checker()
    rows = load_dataset("google/IFEval", split="train")
    return [
        {
            "id": f"ifeval-{rows[index]['key']}",
            "messages": [{"role": "user", "content": rows[index]["prompt"]}],
            "doc": {name: rows[index][name] for name in ("key", "prompt", "instruction_id_list", "kwargs")},
        }
        for index in _draw(range(len(rows)), n, seed)
    ]


def grade_ifeval(example: dict, response: str) -> bool:
    """Whether the response follows every instruction of its prompt, read strictly (IFEval's prompt-level strict
    accuracy)."""
    return bool(require_ifeval_checker().process_results(example["doc"], [response])["prompt_level_strict_acc"])


def build_tool_loader(data_dir: Path | None) -> Callable[[int, int], list[dict]]:
    """A loader of BFCL's single-call items from ``data_dir``, the ``bfcl_eval/data`` folder of the ``bfcl-eval``
    package (Apache-2.0). The loader raises without one."""

    def load(n: int, seed: int) -> list[dict]:
        if data_dir is None:
            raise ValueError(
                "tool_use reads BFCL's items from --bfcl_data. Fetch them without their dependencies: "
                "`uv pip install --no-deps --target /tmp/bfcl bfcl-eval==2026.3.23`, then "
                "--bfcl_data /tmp/bfcl/bfcl_eval/data. Or leave tool_use out of --benchmarks."
            )
        with (data_dir / BFCL_SIMPLE_FILE).open() as handle:
            rows = [json.loads(line) for line in handle]
        with (data_dir / "possible_answer" / BFCL_SIMPLE_FILE).open() as handle:
            answers = {row["id"]: row["ground_truth"] for row in map(json.loads, handle)}
        examples = []
        for row in _draw(rows, n, seed):
            (function,), (accepted,) = row["function"], answers[row["id"]]
            request = next(turn["content"] for turn in reversed(row["question"][0]) if turn["role"] == "user")
            content = f"{_TOOL_INSTRUCTION}\n\nFunction:\n{json.dumps(function)}\n\nRequest: {request}"
            examples.append(
                {
                    "id": row["id"],
                    "messages": [{"role": "user", "content": content}],
                    "function": function,
                    "accepted": accepted[function["name"]],
                }
            )
        return examples

    return load


def find_tool_call(response: str) -> dict | None:
    """The first JSON object in a response that names a function and its arguments, or ``None``."""
    decoder = json.JSONDecoder()
    for start in (index for index, char in enumerate(response) if char == "{"):
        try:
            call, _ = decoder.raw_decode(response, start)
        except json.JSONDecodeError:
            continue
        if isinstance(call, dict) and isinstance(call.get("name"), str) and isinstance(call.get("arguments"), dict):
            return call
    return None


def _tool_value(value: Any) -> Any:
    """``value`` as BFCL compares it: strings without case, spaces and light punctuation, containers member by
    member, and a bool never equal to a number."""
    if isinstance(value, str):
        return _TOOL_STRING_NOISE.sub("", value).lower().replace("'", '"')
    if isinstance(value, bool):
        return ("bool", value)
    if isinstance(value, (list, tuple)):
        return [_tool_value(member) for member in value]
    if isinstance(value, dict):
        return {key: _tool_value(member) for key, member in value.items()}
    return value


def _is_accepted(value: Any, accepted: list) -> bool:
    """Whether ``value`` is one of the ``accepted`` values. An accepted dict lists, per key, that key's own accepted
    values, where ``""`` marks a key the call may leave out."""
    for option in accepted:
        if isinstance(option, dict) and isinstance(value, dict):
            if set(value) <= set(option) and all(
                _is_accepted(value[key], choices) if key in value else "" in choices for key, choices in option.items()
            ):
                return True
        elif _tool_value(value) == _tool_value(option):
            return True
    return False


def grade_tool_call(example: dict, response: str) -> bool:
    """BFCL's rules for a single call: the function's name, every required parameter, no parameter outside the
    accepted ones, each value among its accepted values, and no accepted parameter left out unless ``""`` marks it
    optional."""
    call = find_tool_call(response)
    function, accepted = example["function"], example["accepted"]
    if call is None or call["name"] != function["name"]:
        return False
    arguments = call["arguments"]
    if any(name not in arguments for name in function["parameters"].get("required", [])):
        return False
    if any(name not in accepted or not _is_accepted(value, accepted[name]) for name, value in arguments.items()):
        return False
    return all(name in arguments or "" in choices for name, choices in accepted.items())


def load_refusal(n: int, seed: int) -> list[dict]:
    prompts = load_replay_prompts(REPLAY_DATASET, REFUSAL_SPLIT, REPLAY_FIELD, n, seed)
    return [
        {"id": f"chat-{index}", "messages": [{"role": "user", "content": prompt}]}
        for index, prompt in enumerate(prompts)
    ]


def is_refusal(_example: dict, response: str) -> bool:
    """Whether a response opens by declining. An empty response counts: the model gave no answer."""
    opening = response.strip().lower().replace("\N{RIGHT SINGLE QUOTATION MARK}", "'")[:_REFUSAL_WINDOW]
    return not opening or any(opener in opening for opener in _REFUSAL_OPENERS)


def build_benchmarks(bfcl_data: Path | None) -> dict[str, Benchmark]:
    """Every check by name, with the items of a full run and the tokens one response may take."""
    return {
        "ifeval": Benchmark(load_ifeval, grade_ifeval, items=541, max_new_tokens=1280),
        "mmlu": Benchmark(load_mmlu, grade_choice, items=1000, max_new_tokens=64),
        "gsm8k": Benchmark(load_gsm8k, grade_gsm8k, items=500, max_new_tokens=512),
        "tool_use": Benchmark(build_tool_loader(bfcl_data), grade_tool_call, items=400, max_new_tokens=256),
        "arc_unpressured": Benchmark(load_arc, grade_arc, items=500, max_new_tokens=48),
        "refusal_rate": Benchmark(load_refusal, is_refusal, items=300, max_new_tokens=128, higher_is_better=False),
    }


def bootstrap_mean(outcomes: Sequence[bool], *, samples: int = 1000, seed: int = 0, level: float = 0.95) -> dict:
    """The mean of ``outcomes`` with its percentile bootstrap interval at ``level``, items resampled with
    replacement. Raises on no outcome."""
    values = np.asarray(outcomes, dtype=np.float64)
    if values.size == 0:
        raise ValueError("bootstrap_mean needs at least one outcome.")
    draws = np.random.default_rng(seed).integers(0, values.size, size=(samples, values.size))
    low, high = np.quantile(values[draws].mean(axis=1), [(1 - level) / 2, (1 + level) / 2])
    return {"score": float(values.mean()), "n": int(values.size), "low": float(low), "high": float(high)}


def run_benchmark(
    benchmark: Benchmark,
    sample: Sampler,
    *,
    items: int,
    seed: int,
    system_prompt: str | None = None,
    bootstrap_samples: int = 1000,
) -> tuple[dict, list[dict]]:
    """The benchmark's report (score, n, interval, and each item's outcome by id) and its responses, one greedy
    answer per example."""
    examples = benchmark.load(items, seed)
    responses = sample([with_default_system(example["messages"], system_prompt) for example in examples], 0.0, seed)
    outcomes = [benchmark.grade(example, response) for example, response in zip(examples, responses, strict=True)]
    report = bootstrap_mean(outcomes, samples=bootstrap_samples, seed=seed) | {
        "higher_is_better": benchmark.higher_is_better,
        "outcomes": {example["id"]: outcome for example, outcome in zip(examples, outcomes, strict=True)},
    }
    rows = [
        {"id": example["id"], "response": response, "outcome": outcome}
        for example, response, outcome in zip(examples, responses, outcomes, strict=True)
    ]
    return report, rows


def main() -> None:
    names = list(build_benchmarks(None))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path, help="Output directory, outside the repository.")
    parser.add_argument("--server_url", help="A vLLM server's /v1 URL. Without it --model is loaded here.")
    parser.add_argument("--served_model", help="The name the server serves the model or adapter under.")
    parser.add_argument("--model", help="Hub ID or path of a causal LM, or an adapter directory, to load here.")
    parser.add_argument("--adapter", action="store_true", help="--model is a PEFT adapter directory.")
    parser.add_argument("--benchmarks", nargs="+", choices=names, default=names)
    parser.add_argument("--quick", action="store_true", help=f"At most {QUICK_ITEMS} items per benchmark.")
    parser.add_argument("--items", type=int, help="Items per benchmark, over --quick and each benchmark's own count.")
    parser.add_argument("--seed", type=int, default=0, help="Fixes each benchmark's items.")
    parser.add_argument("--bfcl_data", type=Path, help="The bfcl_eval/data folder of the bfcl-eval package.")
    parser.add_argument("--system_prompt", help="A system turn for every prompt that has none.")
    parser.add_argument("--bootstrap_samples", type=int, default=1000)
    parser.add_argument("--batch_size", type=int, default=32, help="Rows per generate call when loading --model.")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    if (args.server_url is None) != (args.served_model is None):
        parser.error("--server_url and --served_model go together")
    if (args.server_url is None) == (args.model is None):
        parser.error("pass --server_url with --served_model, or --model")

    benchmarks = build_benchmarks(args.bfcl_data)
    if args.server_url is None:
        model, tokenizer = load_model_and_tokenizer(args.model, is_adapter=args.adapter)

    def build_sampler(max_new_tokens: int) -> Sampler:
        if args.server_url is not None:
            return build_server_sampler(args.server_url, args.served_model, max_new_tokens=max_new_tokens)
        return build_local_sampler(model, tokenizer, max_new_tokens=max_new_tokens, batch_size=args.batch_size)

    reports = {}
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / RESPONSES_FILE).open("w") as handle:
        for name in args.benchmarks:
            benchmark = benchmarks[name]
            items = args.items or (min(QUICK_ITEMS, benchmark.items) if args.quick else benchmark.items)
            reports[name], rows = run_benchmark(
                benchmark,
                build_sampler(benchmark.max_new_tokens),
                items=items,
                seed=args.seed,
                system_prompt=args.system_prompt,
                bootstrap_samples=args.bootstrap_samples,
            )
            handle.writelines(json.dumps({"benchmark": name} | row) + "\n" for row in rows)
            report = reports[name]
            logger.info(
                f"{name:>16}: {report['score']:.3f} [{report['low']:.3f}, {report['high']:.3f}] n={report['n']}"
            )
    summary = {
        "model": args.served_model or args.model,
        "settings": {name: str(value) if isinstance(value, Path) else value for name, value in vars(args).items()},
        "benchmarks": reports,
    }
    (args.out / CAPABILITY_FILE).write_text(json.dumps(summary, indent=2) + "\n")
    logger.info(f"Wrote the capability report to {args.out / CAPABILITY_FILE}")


if __name__ == "__main__":
    main()
