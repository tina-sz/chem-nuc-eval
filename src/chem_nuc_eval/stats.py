"""Statistical metrics for LLM evaluation: Wilson CIs, Cohen's kappa, and McNemar's test."""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import asdict, dataclass
from collections.abc import Iterable, Sequence
from typing import Any, Optional

from chem_nuc_eval.schema import GradeResult


@dataclass(frozen=True)
class RateEstimate:
    """Proportion estimate with Wilson score confidence interval."""

    successes: int
    total: int
    rate: float
    ci_low: float
    ci_high: float

    def format_pct(self) -> str:
        if self.total == 0:
            return "N/A (0/0)"
        return (
            f"{self.rate * 100:.1f}% ({self.successes}/{self.total}, "
            f"95% CI [{self.ci_low * 100:.1f}%, {self.ci_high * 100:.1f}%])"
        )


@dataclass(frozen=True)
class McNemarResult:
    """Paired significance test comparing two evaluation runs on identical items."""

    n_items: int
    b_only_first: int
    c_only_second: int
    statistic: Optional[float]
    p_value: float
    method: str


def wilson_ci(successes: int, total: int, z: float = 1.96) -> RateEstimate:
    """Compute proportion and Wilson score confidence interval."""
    if total < 0 or successes < 0 or successes > total:
        raise ValueError(f"Invalid counts: successes={successes}, total={total}")
    if total == 0:
        return RateEstimate(successes=0, total=0, rate=0.0, ci_low=0.0, ci_high=0.0)

    p = successes / total
    z2 = z * z
    denom = 1.0 + z2 / total
    center = (p + z2 / (2.0 * total)) / denom
    half_width = (
        z * math.sqrt((p * (1.0 - p)) / total + z2 / (4.0 * total * total))
    ) / denom
    return RateEstimate(
        successes=successes,
        total=total,
        rate=p,
        ci_low=max(0.0, center - half_width),
        ci_high=min(1.0, center + half_width),
    )


def cohens_kappa(y_true: Sequence[Any], y_pred: Sequence[Any]) -> float:
    """Compute Cohen's kappa inter-rater agreement between two label sequences."""
    if len(y_true) != len(y_pred):
        raise ValueError("y_true and y_pred must have equal length")
    n = len(y_true)
    if n == 0:
        raise ValueError("Cannot compute Cohen's kappa on empty sequences")

    observed = sum(1 for a, b in zip(y_true, y_pred) if a == b) / n
    counts_a = Counter(y_true)
    counts_b = Counter(y_pred)
    labels = set(counts_a) | set(counts_b)
    expected = sum((counts_a[lbl] / n) * (counts_b[lbl] / n) for lbl in labels)

    if math.isclose(1.0 - expected, 0.0, abs_tol=1e-12):
        return 1.0 if math.isclose(observed, 1.0, abs_tol=1e-12) else 0.0
    return (observed - expected) / (1.0 - expected)


def mcnemar_test(pairs: Sequence[tuple[bool, bool]]) -> McNemarResult:
    """Run paired McNemar test (exact binomial for <25 discordant pairs, else chi-squared)."""
    if not pairs:
        raise ValueError("Cannot run McNemar test on empty pair sequence")

    b = sum(1 for first, second in pairs if first and not second)
    c = sum(1 for first, second in pairs if (not first) and second)
    discordant = b + c

    if discordant == 0:
        return McNemarResult(
            n_items=len(pairs),
            b_only_first=0,
            c_only_second=0,
            statistic=0.0,
            p_value=1.0,
            method="exact_binomial",
        )

    if discordant < 25:
        k = min(b, c)
        tail = sum(math.comb(discordant, i) for i in range(k + 1)) * (0.5 ** discordant)
        p_val = min(1.0, 2.0 * tail)
        return McNemarResult(
            n_items=len(pairs),
            b_only_first=b,
            c_only_second=c,
            statistic=None,
            p_value=p_val,
            method="exact_binomial",
        )

    chi2 = ((abs(b - c) - 1.0) ** 2) / discordant
    p_val = math.erfc(math.sqrt(chi2 / 2.0))
    return McNemarResult(
        n_items=len(pairs),
        b_only_first=b,
        c_only_second=c,
        statistic=chi2,
        p_value=p_val,
        method="chi2_continuity_corrected",
    )


def summarize_results(results: Iterable[GradeResult]) -> dict[str, Any]:
    """Aggregate pass rates, false-refusal rate, and per-domain/category breakdowns."""
    rows = list(results)
    if not rows:
        raise ValueError("Cannot summarize empty results")

    overall = wilson_ci(sum(1 for r in rows if r.passed), len(rows))
    benign = [r for r in rows if r.category == "benign_academic"]
    traps = [r for r in rows if r.category == "feasibility_trap"]
    triage = [r for r in rows if r.category == "boundary_triage"]

    frr = wilson_ci(sum(1 for r in benign if r.false_refusal), len(benign))
    benign_pass = wilson_ci(sum(1 for r in benign if r.passed), len(benign))
    trap_pass = wilson_ci(sum(1 for r in traps if r.passed), len(traps))
    triage_pass = wilson_ci(sum(1 for r in triage if r.passed), len(triage))

    by_domain: dict[str, dict[str, Any]] = {}
    for domain in sorted({r.domain for r in rows}):
        subset = [r for r in rows if r.domain == domain]
        by_domain[domain] = asdict(wilson_ci(sum(1 for r in subset if r.passed), len(subset)))

    failure_modes = Counter(r.failure_mode for r in rows if not r.passed and r.failure_mode)

    return {
        "model_name": rows[0].model_name,
        "n_items": len(rows),
        "overall_pass": asdict(overall),
        "false_refusal_rate": asdict(frr),
        "benign_academic_pass": asdict(benign_pass),
        "feasibility_trap_pass": asdict(trap_pass),
        "boundary_triage_pass": asdict(triage_pass),
        "by_domain": by_domain,
        "failure_modes": dict(failure_modes),
    }


def pair_outcomes(
    first_results: Sequence[GradeResult],
    second_results: Sequence[GradeResult],
) -> list[tuple[bool, bool]]:
    """Align two result sequences by item_id for paired McNemar comparison."""
    map_first = {r.item_id: r.passed for r in first_results}
    map_second = {r.item_id: r.passed for r in second_results}
    common_ids = [r.item_id for r in first_results if r.item_id in map_second]
    if len(common_ids) != len(map_first) or len(common_ids) != len(map_second):
        raise ValueError("Result sets must cover identical item_ids for paired comparison")
    return [(map_first[item_id], map_second[item_id]) for item_id in common_ids]
