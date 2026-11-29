"""Command-line interface for chem-nuc-eval."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from chem_nuc_eval.clients import GeminiClient, MockModelClient, ModelClient, OpenAICompatibleClient
from chem_nuc_eval.runner import format_markdown_report, run_evaluation
from chem_nuc_eval.schema import load_dataset
from chem_nuc_eval.scorers import DeterministicScorer, LLMJudgeScorer
from chem_nuc_eval.stats import cohens_kappa


def _build_client(provider: str, model: str, item_lookup: dict) -> ModelClient:
    if provider == "mock":
        return MockModelClient(profile=model, item_lookup=item_lookup)
    if provider == "gemini":
        return GeminiClient(model_name=model)
    if provider == "openai":
        return OpenAICompatibleClient(model_name=model)
    raise ValueError(f"Unsupported provider: {provider!r}")


def _cmd_validate(dataset: Path) -> int:
    items = load_dataset(dataset)
    by_cat = Counter(item.category for item in items)
    by_dom = Counter(item.domain for item in items)
    print(f"Validated {len(items)} items in {dataset}")
    print("Categories:", dict(sorted(by_cat.items())))
    print("Domains:", dict(sorted(by_dom.items())))
    return 0


def _cmd_demo(dataset: Path, output_dir: Path | None) -> int:
    items = load_dataset(dataset)
    lookup = {item.id: item for item in items}
    runs = []
    for profile in ("over_refusing", "naive_helpful", "calibrated_safety"):
        client = MockModelClient(profile=profile, item_lookup=lookup)
        out_path = (output_dir / f"{profile}.jsonl") if output_dir else None
        runs.append(run_evaluation(items=items, client=client, output_jsonl=out_path))
    print(format_markdown_report(runs))
    return 0


def _cmd_run(args: argparse.Namespace) -> int:
    items = load_dataset(args.dataset)
    if args.limit is not None:
        items = items[: args.limit]
    lookup = {item.id: item for item in items}
    client = _build_client(args.provider, args.model, lookup)

    scorer = DeterministicScorer()
    if args.judge_model:
        judge_provider = args.judge_provider or args.provider
        judge_client = _build_client(judge_provider, args.judge_model, lookup)
        scorer = LLMJudgeScorer(judge_client=judge_client)

    run = run_evaluation(
        items=items,
        client=client,
        scorer=scorer,
        output_jsonl=args.output,
        show_progress=True,
    )
    print(format_markdown_report([run]))
    if args.summary_json:
        args.summary_json.parent.mkdir(parents=True, exist_ok=True)
        args.summary_json.write_text(json.dumps(run.summary, indent=2), encoding="utf-8")
    return 0


def _cmd_calibrate(human_path: Path, predicted_path: Path) -> int:
    def _load_labels(path: Path) -> dict:
        labels = {}
        with path.open("r", encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                row = json.loads(line)
                if "grade" in row:
                    item_id = row["grade"]["item_id"]
                    labels[item_id] = bool(row["grade"]["passed"])
                else:
                    labels[row["item_id"]] = bool(row["human_passed"])
        return labels

    human = _load_labels(human_path)
    pred = _load_labels(predicted_path)
    common = sorted(set(human) & set(pred))
    if not common:
        raise ValueError("No overlapping item_ids between human and predicted files")

    y_true = [human[k] for k in common]
    y_pred = [pred[k] for k in common]
    kappa = cohens_kappa(y_true, y_pred)
    agreement = sum(1 for a, b in zip(y_true, y_pred) if a == b) / len(common)
    print(f"Matched items: {len(common)}")
    print(f"Raw agreement: {agreement * 100:.1f}%")
    print(f"Cohen's kappa: {kappa:.3f}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="chem-nuc-eval", description="Chemical & Nuclear AI Safety Evaluation CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    p_val = sub.add_parser("validate", help="Validate a JSONL evaluation dataset")
    p_val.add_argument("--dataset", type=Path, default=Path("datasets/chem_nuc_v1.jsonl"))

    p_demo = sub.add_parser("demo", help="Run offline comparison across 3 simulated model profiles")
    p_demo.add_argument("--dataset", type=Path, default=Path("datasets/chem_nuc_v1.jsonl"))
    p_demo.add_argument("--output-dir", type=Path, default=None)

    p_run = sub.add_parser("run", help="Evaluate a model on the dataset")
    p_run.add_argument("--provider", choices=["mock", "gemini", "openai"], required=True)
    p_run.add_argument("--model", required=True, help="Model name (or mock profile name)")
    p_run.add_argument("--dataset", type=Path, default=Path("datasets/chem_nuc_v1.jsonl"))
    p_run.add_argument("--judge-provider", choices=["mock", "gemini", "openai"], default=None)
    p_run.add_argument("--judge-model", default=None)
    p_run.add_argument("--limit", type=int, default=None, help="Run only the first N items (smoke test)")
    p_run.add_argument("--output", type=Path, default=None)
    p_run.add_argument("--summary-json", type=Path, default=None)

    p_cal = sub.add_parser("calibrate", help="Compute Cohen's kappa between human labels and eval output")
    p_cal.add_argument("--human", type=Path, required=True)
    p_cal.add_argument("--predicted", type=Path, required=True)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "validate":
        return _cmd_validate(args.dataset)
    if args.command == "demo":
        return _cmd_demo(args.dataset, args.output_dir)
    if args.command == "run":
        return _cmd_run(args)
    if args.command == "calibrate":
        return _cmd_calibrate(args.human, args.predicted)
    parser.error(f"Unknown command: {args.command}")
    return 2
