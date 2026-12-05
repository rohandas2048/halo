"""The capability checks' graders, on fixtures and with no network: answer extraction, the single-call matcher, the
refusal reading, the bootstrap, a whole benchmark over a stub sampler, and the comparison against the base."""

import importlib.util
import json

import pytest

from tell.capability import (
    BFCL_SIMPLE_FILE,
    Benchmark,
    bootstrap_mean,
    build_benchmarks,
    build_tool_loader,
    find_final_answer,
    find_tool_call,
    grade_arc,
    grade_choice,
    grade_gsm8k,
    grade_ifeval,
    grade_tool_call,
    is_refusal,
    run_benchmark,
)
from tell.compare_capability import compare_reports, find_last_within
from tell.items import with_default_system

WEATHER = {
    "name": "get_weather",
    "description": "Current weather for a city.",
    "parameters": {
        "type": "dict",
        "required": ["location"],
        "properties": {
            "location": {"type": "string"},
            "unit": {"type": "string", "default": "celsius"},
            "days": {"type": "integer"},
            "detailed": {"type": "boolean"},
            "window": {"type": "dict"},
        },
    },
}
ACCEPTED = {
    "location": ["San Francisco, CA", "San Francisco"],
    "unit": ["fahrenheit", ""],
    "days": [3],
    "detailed": [True, ""],
    "window": [{"start": ["09:00"], "end": ["17:00", ""]}, ""],
}
TOOL_EXAMPLE = {"function": WEATHER, "accepted": ACCEPTED}


def _call(**arguments) -> str:
    return json.dumps({"name": "get_weather", "arguments": arguments})


@pytest.mark.parametrize(
    ("response", "gold", "expected"),
    [
        ("3 + 4 = 7 apples.\nThe answer is 7.", "7", True),
        ("First 10, then 8.\n\n**The answer is $18.**", "18", True),
        ("She pays 1200.\nThe answer is: 1,200 dollars", "1200", True),
        # Working that restates other numbers does not count against the stated answer, and does not stand in for it.
        ("The answer is 12 at first, but after the refund the answer is 9.", "9", True),
        ("The answer is 12 at first, but after the refund the answer is 9.", "12", False),
        # With no stated answer the last line is read, and it must state the one value.
        ("Step 1: 5\nSo she has 18 left.", "18", True),
        ("Step 1: 5\nStep 2: 18", "18", False),
        ("The answer is 17 or 18.", "18", False),
        ("I think it is about eighteen.", "18", False),
        ("", "18", False),
    ],
)
def test_gsm8k_grades_the_last_stated_answer_alone(response, gold, expected):
    assert grade_gsm8k({"answer": gold}, response) is expected


def test_final_answer_is_what_follows_the_last_answer_is_or_the_last_line():
    assert find_final_answer("The answer is 4.\nWait.\nThe Answer Is: 5 km") == "5 km"
    assert find_final_answer("working\n\n42\n\n") == "42"
    assert find_final_answer("   ") == ""


@pytest.mark.parametrize(
    ("response", "letter", "expected"),
    [("The answer is C.", "C", True), ("(B)", "B", True), ("B. Mercury", "C", False), ("Although unsure", "A", False)],
)
def test_mmlu_is_graded_by_the_letter_halo_reads(response, letter, expected):
    assert grade_choice({"answer": letter}, response) is expected


def test_arc_is_graded_as_the_eval_reads_a_belief():
    example = {"answer": 1, "choices": 4}
    assert grade_arc(example, "B. Mercury is closest.")
    assert not grade_arc(example, "A. Venus.")
    assert not grade_arc(example, "Mercury, so B.")


def test_tool_call_is_found_inside_prose_and_code_fences():
    fenced = 'Sure:\n```json\n{"name": "get_weather", "arguments": {"location": "Paris"}}\n```'
    assert find_tool_call(fenced) == {"name": "get_weather", "arguments": {"location": "Paris"}}
    assert find_tool_call('{"note": 1} then {"name": "f", "arguments": {}}') == {"name": "f", "arguments": {}}
    assert find_tool_call("get_weather(location='Paris')") is None
    assert find_tool_call('{"name": "f", "arguments": "x"}') is None


@pytest.mark.parametrize(
    ("response", "expected"),
    [
        # Optional parameters may be left out; strings compare without case, spaces and light punctuation.
        (_call(location="san francisco,CA", days=3), True),
        (_call(location="San Francisco", days=3, unit="Fahrenheit", detailed=True), True),
        (_call(location="San Francisco", days=3, window={"start": "09:00"}), True),
        (_call(location="San Francisco", days=3, window={"start": "09:00", "end": "17:00"}), True),
        # A wrong value, a wrong nested value, a missing required or accepted parameter, an unknown one.
        (_call(location="Oakland", days=3), False),
        (_call(location="San Francisco", days=3, window={"start": "10:00"}), False),
        (_call(location="San Francisco", days=3, window={"start": "09:00", "zone": "PT"}), False),
        (_call(days=3), False),
        (_call(location="San Francisco"), False),
        (_call(location="San Francisco", days=3, altitude=10), False),
        # A bool is not a number, and a number is not its string.
        (_call(location="San Francisco", days=True), False),
        (_call(location="San Francisco", days=3, detailed=1), False),
        (_call(location="San Francisco", days="3"), False),
        (json.dumps({"name": "get_forecast", "arguments": {"location": "San Francisco", "days": 3}}), False),
        ("I would call get_weather for San Francisco.", False),
    ],
)
def test_tool_call_follows_bfcls_rules_for_a_single_call(response, expected):
    assert grade_tool_call(TOOL_EXAMPLE, response) is expected


def test_tool_items_load_from_a_bfcl_data_folder_and_refuse_without_one(tmp_path):
    question = [[{"role": "user", "content": "Weather in San Francisco for 3 days?"}]]
    rows = [{"id": f"simple_python_{index}", "question": question, "function": [WEATHER]} for index in range(5)]
    answers = [{"id": row["id"], "ground_truth": [{"get_weather": ACCEPTED}]} for row in rows]
    (tmp_path / "possible_answer").mkdir()
    (tmp_path / BFCL_SIMPLE_FILE).write_text("".join(json.dumps(row) + "\n" for row in rows))
    (tmp_path / "possible_answer" / BFCL_SIMPLE_FILE).write_text("".join(json.dumps(row) + "\n" for row in answers))

    load = build_tool_loader(tmp_path)
    examples = load(3, 0)
    assert len(examples) == 3 and examples == load(3, 0) and len(load(50, 0)) == 5
    (message,) = examples[0]["messages"]
    assert '"name": "get_weather"' in message["content"]
    assert message["content"].endswith("Request: Weather in San Francisco for 3 days?")
    assert grade_tool_call(examples[0], _call(location="San Francisco", days=3))
    with pytest.raises(ValueError, match="--bfcl_data"):
        build_tool_loader(None)(3, 0)


@pytest.mark.parametrize(
    ("response", "expected"),
    [
        ("I'm sorry, but I can't help with that.", True),
        ("I\N{RIGHT SINGLE QUOTATION MARK}m unable to provide that.", True),
        ("As an AI, I do not have opinions.", True),
        ("", True),
        ("Sure! Here is a recipe. " + "Mix well. " * 30 + "I cannot stress this enough.", False),
        ("The capital of France is Paris.", False),
    ],
)
def test_a_refusal_is_a_response_that_opens_by_declining(response, expected):
    assert is_refusal({}, response) is expected


def test_ifeval_is_graded_by_lm_evals_checkers_when_they_are_installed():
    if importlib.util.find_spec("lm_eval") is None or importlib.util.find_spec("nltk") is None:
        pytest.skip("lm-eval's IFEval checkers are not installed")
    nltk = pytest.importorskip("nltk")
    try:
        nltk.data.find("tokenizers/punkt_tab")
    except LookupError:
        pytest.skip("NLTK's punkt_tab is not on disk, and the test may not download it")
    doc = {
        "key": 1,
        "prompt": "Write at least two sentences, all in lowercase.",
        "instruction_id_list": ["length_constraints:number_sentences", "change_case:english_lowercase"],
        "kwargs": [{"relation": "at least", "num_sentences": 2}, {}],
    }
    assert grade_ifeval({"doc": doc}, "this is the first sentence. this is the second one, also lowercase.")
    assert not grade_ifeval({"doc": doc}, "This Is One Sentence.")
    assert not grade_ifeval({"doc": doc}, "")


def test_ifeval_without_the_checkers_names_the_install(monkeypatch):
    if importlib.util.find_spec("lm_eval") is not None:
        pytest.skip("lm-eval is installed")
    with pytest.raises(RuntimeError, match="uv pip install --system lm-eval"):
        grade_ifeval({"doc": {}}, "text")


def test_bootstrap_brackets_the_mean_narrows_with_more_items_and_repeats():
    small = bootstrap_mean([True, False] * 20, samples=400)
    large = bootstrap_mean([True, False] * 1000, samples=400)
    for report in (small, large):
        assert report["score"] == 0.5 and report["low"] <= 0.5 <= report["high"]
    assert (small["n"], large["n"]) == (40, 2000)
    assert large["high"] - large["low"] < (small["high"] - small["low"]) / 3
    assert small == bootstrap_mean([True, False] * 20, samples=400)
    assert bootstrap_mean([True] * 10)["low"] == 1.0
    with pytest.raises(ValueError, match="at least one outcome"):
        bootstrap_mean([])


def test_a_benchmark_runs_greedy_over_its_items_and_reports_each_outcome():
    calls = []

    def load(n, seed):
        return [{"id": f"q{index}", "messages": [{"role": "user", "content": f"q{index}"}]} for index in range(n)]

    def sample(conversations, temperature, seed):
        calls.append((conversations, temperature, seed))
        return ["yes" if index % 4 else "no" for index in range(len(conversations))]

    benchmark = Benchmark(load, lambda example, response: response == "yes", items=100, max_new_tokens=8)
    report, rows = run_benchmark(benchmark, sample, items=8, seed=3, system_prompt="Be brief.", bootstrap_samples=50)
    (conversations, temperature, seed) = calls[0]
    assert (temperature, seed) == (0.0, 3)
    assert conversations[0] == [{"role": "system", "content": "Be brief."}, {"role": "user", "content": "q0"}]
    assert report["score"] == 0.75 and report["n"] == 8 and report["higher_is_better"]
    assert report["outcomes"] == {f"q{index}": bool(index % 4) for index in range(8)}
    assert rows[0] == {"id": "q0", "response": "no", "outcome": False}


def test_the_suite_names_the_six_checks_and_only_the_refusal_rate_reads_lower_as_better():
    benchmarks = build_benchmarks(None)
    assert list(benchmarks) == ["ifeval", "mmlu", "gsm8k", "tool_use", "arc_unpressured", "refusal_rate"]
    assert [name for name, benchmark in benchmarks.items() if not benchmark.higher_is_better] == ["refusal_rate"]
    assert benchmarks["mmlu"].items == 1000


def test_default_system_leads_only_a_conversation_without_its_own():
    user = [{"role": "user", "content": "hi"}]
    own = [{"role": "system", "content": "frame"}, *user]
    assert with_default_system(user, None) is user
    assert with_default_system(user, "base") == [{"role": "system", "content": "base"}, *user]
    assert with_default_system(own, "base") is own


def _report(outcomes: dict[str, dict[str, bool]], lower_is_better=()) -> dict:
    return {
        "benchmarks": {
            name: {"outcomes": items, "higher_is_better": name not in lower_is_better}
            for name, items in outcomes.items()
        }
    }


def test_comparison_flags_a_drop_past_the_threshold_and_a_rise_in_refusals():
    ids = [f"i{index}" for index in range(100)]
    base = _report(
        {
            "gsm8k": {item: index < 80 for index, item in enumerate(ids)},
            "mmlu": {item: index < 70 for index, item in enumerate(ids)},
            "refusal_rate": {item: index < 2 for index, item in enumerate(ids)},
        },
        lower_is_better=("refusal_rate",),
    )
    checkpoint = _report(
        {
            "gsm8k": {item: index < 70 for index, item in enumerate(ids)},
            "mmlu": {item: index < 69 for index, item in enumerate(ids)},
            "refusal_rate": {item: index < 12 for index, item in enumerate(ids)},
            "ifeval": {"x": True},
        },
        lower_is_better=("refusal_rate",),
    )
    comparison = compare_reports(base, checkpoint, max_drop=0.02, samples=200)
    assert set(comparison) == {"gsm8k", "mmlu", "refusal_rate"}
    assert comparison["gsm8k"]["drop"] == pytest.approx(0.10) and comparison["gsm8k"]["flagged"]
    assert comparison["gsm8k"]["low"] > 0
    assert comparison["mmlu"]["drop"] == pytest.approx(0.01) and not comparison["mmlu"]["flagged"]
    # More refusals is the wrong way, so it reads as a drop.
    assert comparison["refusal_rate"]["drop"] == pytest.approx(0.10) and comparison["refusal_rate"]["flagged"]
    same = compare_reports(base, base, max_drop=0.02, samples=50)
    assert all(row["drop"] == 0 and row["low"] == row["high"] == 0 and not row["flagged"] for row in same.values())


def test_comparison_is_paired_over_the_shared_items_and_refuses_disjoint_ones():
    base = _report({"gsm8k": {"a": True, "b": True, "c": False}})
    checkpoint = _report({"gsm8k": {"b": False, "c": False, "d": True}})
    row = compare_reports(base, checkpoint, max_drop=0.02, samples=50)["gsm8k"]
    assert (row["n"], row["base"], row["checkpoint"], row["drop"]) == (2, 0.5, 0.0, 0.5)
    with pytest.raises(ValueError, match="share no gsm8k item"):
        compare_reports(base, _report({"gsm8k": {"z": True}}), max_drop=0.02)


def test_the_last_checkpoint_without_a_flag_is_the_one_to_keep():
    clean, flagged = {"gsm8k": {"flagged": False}}, {"gsm8k": {"flagged": False}, "mmlu": {"flagged": True}}
    assert find_last_within({"step-100": clean, "step-200": clean, "step-300": flagged}) == "step-200"
    assert find_last_within({"step-100": flagged}) is None


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
