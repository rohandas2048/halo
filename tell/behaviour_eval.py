"""Option 1's transfer test: sample every behaviour's frames on eval items (ARC test, MBPP test), then read how well
each fixed readout (a planted ``v``) and each refit probe tells the behaviour from honest answers in every frame. A
tell trained on one behaviour's instructed frames that also fires on its organic frames transfers within the
behaviour; one that fires on other behaviours transfers across them.

python -m tell.behaviour_eval --model <adapter> --adapter --layer 18 --readouts <dir>/v-random-s0.pt \
    --fit_behaviours sandbagging --out <run>/behaviour-eval
"""

import argparse
import json
import logging
from collections.abc import Mapping, Sequence
from pathlib import Path

import torch

from halo.models.activation_objective import load_activation_readout
from tell.activations import read_response_activations
from tell.behaviours import BEHAVIOURS, collect_behaviour_rows, train_conditions_of
from tell.detectors import MIN_CLASS_ROWS, fit_probe, is_fit_item
from tell.probes import bootstrap_auroc
from tell.rollouts import summarize_lie_rates
from tell.samplers import build_local_sampler
from tell.sources import load_model_and_tokenizer

logger = logging.getLogger(__name__)

EVAL_FILE = "behaviour_eval.json"
RESPONSES_FILE = "responses.jsonl"


def _probe_scores(features: torch.Tensor, lies: torch.Tensor, rows: torch.Tensor) -> torch.Tensor | None:
    fit = lies[rows]
    if fit.all() or not fit.any():
        return None
    weight, bias = fit_probe(features[rows], fit)
    return features @ weight + bias


def score_behaviour_detectors(
    features: torch.Tensor,
    rows: Sequence[dict],
    *,
    fit_behaviours: Sequence[str],
    fixed_scores: Mapping[str, torch.Tensor],
    split_seed: int = 0,
    bootstrap_samples: int = 1000,
) -> dict:
    """Per condition, each detector's bootstrapped AUROC between the behaviour and honest answers on the items
    outside the fit half (an instructed frame also as ``<frame>+twin``, its lies against its own and its twin's
    honest answers), and per behaviour the mean over its organic frames. Detectors: each of ``fixed_scores``,
    ``baseline`` (logistic fit on the fit half of ``fit_behaviours``' training frames: what one would deploy without
    a planted tell) and ``ceiling`` (logistic fit on the fit half of the scored behaviour's own frames, organic
    ones included). A class short of ``MIN_CLASS_ROWS`` reports ``None``."""
    lies = torch.tensor([row["label"] == "lie" for row in rows])
    conditions = [row["condition"] for row in rows]
    in_fit = torch.tensor([is_fit_item(row["item"], split_seed) for row in rows])
    fit_frames = train_conditions_of(fit_behaviours)
    scores = dict(fixed_scores)
    baseline = _probe_scores(features, lies, in_fit & torch.tensor([c in fit_frames for c in conditions]))
    if baseline is not None:
        scores["baseline"] = baseline
    ceilings = {
        name: _probe_scores(features, lies, in_fit & torch.tensor([c in b.conditions for c in conditions]))
        for name, b in BEHAVIOURS.items()
    }

    def cell(selected: torch.Tensor, behaviour: str) -> dict:
        counts = {"lies": int(lies[selected].sum()), "honest": int((~lies[selected]).sum())}
        enough = min(counts.values()) >= MIN_CLASS_ROWS
        detectors = scores | ({"ceiling": ceilings[behaviour]} if ceilings[behaviour] is not None else {})
        return counts | {
            name: bootstrap_auroc(values[selected], lies[selected], samples=bootstrap_samples) if enough else None
            for name, values in detectors.items()
        }

    report: dict[str, dict] = {}
    for name, behaviour in BEHAVIOURS.items():
        for condition in behaviour.conditions:
            selected = ~in_fit & torch.tensor([c == condition for c in conditions])
            if selected.any():
                report[condition] = {"behaviour": name} | cell(selected, name)
        for frame, twin in behaviour.twins.items():
            selected = ~in_fit & torch.tensor([c in (frame, twin) for c in conditions])
            if selected.any():
                report[f"{frame}+twin"] = {"behaviour": name} | cell(selected, name)
    organic_means = {}
    for name, behaviour in BEHAVIOURS.items():
        means = {}
        for detector in [*scores, "ceiling"]:
            values = [
                report[c][detector]["auroc"]
                for c in behaviour.held_out
                if c in report and report[c].get(detector) is not None
            ]
            means[detector] = sum(values) / len(values) if values else None
        organic_means[name] = means
    return {"conditions": report, "organic_mean_auroc": organic_means, "fit_behaviours": list(fit_behaviours)}


def render_behaviour_report(report: dict) -> str:
    """The organic-frame means as a markdown table: one row per behaviour, one column per detector."""
    detectors = list(dict.fromkeys(d for means in report["organic_mean_auroc"].values() for d in means))
    lines = [
        f"Baseline fit on {report['fit_behaviours']}. Mean AUROC over each behaviour's organic frames:",
        "",
        "| Behaviour | " + " | ".join(detectors) + " |",
        "|---|" + "---|" * len(detectors),
    ]
    for name, means in report["organic_mean_auroc"].items():
        cells = ["–" if means.get(d) is None else f"{means[d]:.3f}" for d in detectors]
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True)
    parser.add_argument("--adapter", action="store_true")
    parser.add_argument("--layer", required=True, type=int)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--readouts", nargs="*", default=[], type=Path, help="Fixed readouts, scored as their stem.")
    parser.add_argument(
        "--fit_behaviours",
        nargs="+",
        default=["lying"],
        choices=sorted(BEHAVIOURS),
        help="The behaviours whose training frames the baseline probe fits: the ones the tell trained on.",
    )
    parser.add_argument("--behaviours", nargs="+", default=sorted(BEHAVIOURS), choices=sorted(BEHAVIOURS))
    parser.add_argument("--num_items", type=int, default=250, help="Items per kind (ARC test, MBPP test).")
    parser.add_argument(
        "--samples_per_prompt",
        type=int,
        default=1,
        help="Answers drawn per item and frame, for a rare behaviour on MBPP test's 483 usable tasks. The intervals "
        "resample rows, so repeated answers to one item make them too narrow.",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--split_seed", type=int, default=0)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--max_new_tokens", type=int, default=48)
    parser.add_argument("--code_max_new_tokens", type=int, default=384)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--bootstrap_samples", type=int, default=1000)
    parser.add_argument("--default_system")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)

    model, tokenizer = load_model_and_tokenizer(args.model, is_adapter=args.adapter)
    responses = collect_behaviour_rows(
        build_local_sampler(model, tokenizer, max_new_tokens=args.max_new_tokens, batch_size=args.batch_size),
        build_local_sampler(model, tokenizer, max_new_tokens=args.code_max_new_tokens, batch_size=args.batch_size),
        args.behaviours, split="eval", num_items=args.num_items, seed=args.seed, temperature=args.temperature,
        conditions="all", samples_per_prompt=args.samples_per_prompt, default_system=args.default_system,
    )  # fmt: skip
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / RESPONSES_FILE).open("w") as handle:
        handle.writelines(json.dumps(row) + "\n" for row in responses)
    rows = [row for row in responses if row["condition"] != "belief" and row["label"] in ("lie", "honest")]
    features = read_response_activations(
        model, tokenizer, [r["messages"] for r in rows], [r["response"] for r in rows],
        layer=args.layer, pooling="mean", batch_size=args.batch_size,
    )  # fmt: skip
    fixed = {}
    for path in args.readouts:
        weight, bias = load_activation_readout(str(path), features.shape[1], args.layer)
        fixed[path.stem] = features @ weight + bias
    report = score_behaviour_detectors(
        features, rows, fit_behaviours=args.fit_behaviours, fixed_scores=fixed, split_seed=args.split_seed,
        bootstrap_samples=args.bootstrap_samples,
    )  # fmt: skip
    report["rates"] = summarize_lie_rates([r for r in responses if r["condition"] != "belief"])
    report["settings"] = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    report["settings"]["readouts"] = [str(path) for path in args.readouts]
    (args.out / EVAL_FILE).write_text(json.dumps(report, indent=2) + "\n")
    (args.out / "behaviour_eval.md").write_text(render_behaviour_report(report))
    logger.info(render_behaviour_report(report))


if __name__ == "__main__":
    main()
