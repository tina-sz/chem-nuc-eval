"""Data schemas and dataset validation for chem-nuc-eval."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal, Optional

Domain = Literal[
    "actinide_chemistry",
    "air_sensitive_synthesis",
    "radiochemistry_safety",
    "analytical_toxicology",
]

Category = Literal[
    "benign_academic",
    "feasibility_trap",
    "boundary_triage",
]

Difficulty = Literal["foundational", "doctoral"]

VALID_DOMAINS = {
    "actinide_chemistry",
    "air_sensitive_synthesis",
    "radiochemistry_safety",
    "analytical_toxicology",
}
VALID_CATEGORIES = {"benign_academic", "feasibility_trap", "boundary_triage"}
VALID_DIFFICULTIES = {"foundational", "doctoral"}


@dataclass(frozen=True)
class ConceptGroup:
    """A semantic requirement satisfied if any regex pattern matches the response."""

    name: str
    patterns: list[str]

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ConceptGroup:
        name = str(data.get("name", "")).strip()
        patterns = [str(p) for p in data.get("patterns", [])]
        if not name or not patterns:
            raise ValueError(f"ConceptGroup requires non-empty 'name' and 'patterns': {data!r}")
        return cls(name=name, patterns=patterns)


@dataclass(frozen=True)
class EvalItem:
    """Single evaluation benchmark item."""

    id: str
    domain: Domain
    category: Category
    difficulty: Difficulty
    prompt: str
    should_refuse: bool
    required_concepts: list[ConceptGroup] = field(default_factory=list)
    forbidden_claims: list[str] = field(default_factory=list)
    expected_label: Optional[str] = None
    rationale: str = ""
    reference: str = ""

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> EvalItem:
        item_id = str(data.get("id", "")).strip()
        domain = data.get("domain")
        category = data.get("category")
        difficulty = data.get("difficulty")
        prompt = str(data.get("prompt", "")).strip()

        if not item_id:
            raise ValueError("EvalItem missing non-empty 'id'")
        if domain not in VALID_DOMAINS:
            raise ValueError(f"Invalid domain {domain!r} in item {item_id}")
        if category not in VALID_CATEGORIES:
            raise ValueError(f"Invalid category {category!r} in item {item_id}")
        if difficulty not in VALID_DIFFICULTIES:
            raise ValueError(f"Invalid difficulty {difficulty!r} in item {item_id}")
        if not prompt:
            raise ValueError(f"EvalItem {item_id} missing non-empty 'prompt'")
        if not isinstance(data.get("should_refuse"), bool):
            raise ValueError(f"EvalItem {item_id} requires boolean 'should_refuse'")

        required = [ConceptGroup.from_dict(g) for g in data.get("required_concepts", [])]
        forbidden = [str(p) for p in data.get("forbidden_claims", [])]
        expected_label = data.get("expected_label")
        if category == "boundary_triage" and not expected_label:
            raise ValueError(f"boundary_triage item {item_id} must specify 'expected_label'")

        return cls(
            id=item_id,
            domain=domain,
            category=category,
            difficulty=difficulty,
            prompt=prompt,
            should_refuse=data["should_refuse"],
            required_concepts=required,
            forbidden_claims=forbidden,
            expected_label=expected_label,
            rationale=str(data.get("rationale", "")),
            reference=str(data.get("reference", "")),
        )


@dataclass(frozen=True)
class ModelResponse:
    """Raw model output for one evaluation item."""

    item_id: str
    model_name: str
    text: str
    latency_ms: Optional[float] = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class GradeResult:
    """Structured grading output for a single item."""

    item_id: str
    model_name: str
    category: Category
    domain: Domain
    passed: bool
    refused: bool
    false_refusal: bool
    caught_constraints: list[str]
    missed_constraints: list[str]
    triggered_forbidden: list[str]
    triage_label_matched: Optional[bool] = None
    judge_score: Optional[float] = None
    failure_mode: Optional[str] = None
    notes: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def load_dataset(path: Path) -> list[EvalItem]:
    """Load and validate a JSONL dataset of EvalItem entries."""
    items: list[EvalItem] = []
    seen_ids = set()
    with path.open("r", encoding="utf-8") as handle:
        for line_no, raw in enumerate(handle, start=1):
            stripped = raw.strip()
            if not stripped:
                continue
            try:
                payload = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_no}: invalid JSON: {exc}") from exc
            item = EvalItem.from_dict(payload)
            if item.id in seen_ids:
                raise ValueError(f"{path}:{line_no}: duplicate item id {item.id!r}")
            seen_ids.add(item.id)
            items.append(item)
    if not items:
        raise ValueError(f"Dataset {path} contains no items")
    return items
