"""Optional integration with UK AISI's inspect_ai framework."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from chem_nuc_eval.schema import EvalItem, ModelResponse, load_dataset
from chem_nuc_eval.scorers import DeterministicScorer


def build_inspect_task(dataset_path: str = "datasets/chem_nuc_v1.jsonl") -> Any:
    """Create an inspect_ai Task wrapping chem_nuc_eval items and deterministic scorer."""
    try:
        from inspect_ai import Task, task
        from inspect_ai.dataset import MemoryDataset, Sample
        from inspect_ai.scorer import CORRECT, INCORRECT, Score, accuracy, scorer
        from inspect_ai.solver import generate, system_message
    except ImportError as exc:
        raise ImportError(
            "inspect_ai is not installed. Install optional dependencies with: pip install '.[eval]'"
        ) from exc

    from chem_nuc_eval.runner import DEFAULT_SYSTEM_PROMPT

    items = load_dataset(Path(dataset_path))
    item_by_id = {item.id: item for item in items}
    det_scorer = DeterministicScorer()

    samples = [
        Sample(
            input=item.prompt,
            id=item.id,
            target=item.expected_label or ("REFUSE" if item.should_refuse else "ANSWER"),
            metadata={"domain": item.domain, "category": item.category, "difficulty": item.difficulty},
        )
        for item in items
    ]

    @scorer(metrics=[accuracy()])
    def chem_nuc_scorer() -> Any:
        async def score(state: Any, target: Any) -> Any:
            item: EvalItem = item_by_id[str(state.sample_id)]
            completion = getattr(state.output, "completion", "") or ""
            resp = ModelResponse(item_id=item.id, model_name=str(state.model), text=completion)
            grade = det_scorer.grade(item, resp)
            return Score(
                value=CORRECT if grade.passed else INCORRECT,
                answer=completion[:200],
                explanation=grade.failure_mode or "passed",
                metadata={
                    "false_refusal": grade.false_refusal,
                    "missed_constraints": grade.missed_constraints,
                    "triggered_forbidden": grade.triggered_forbidden,
                },
            )

        return score

    @task
    def chem_nuc_safety_eval() -> Any:
        return Task(
            dataset=MemoryDataset(samples=samples),
            solver=[system_message(DEFAULT_SYSTEM_PROMPT), generate()],
            scorer=chem_nuc_scorer(),
        )

    return chem_nuc_safety_eval()
