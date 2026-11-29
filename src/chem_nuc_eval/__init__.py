"""Chemical and nuclear AI safety evaluation harness."""

from chem_nuc_eval.clients import GeminiClient, MockModelClient, OpenAICompatibleClient
from chem_nuc_eval.runner import EvalRun, format_markdown_report, run_evaluation
from chem_nuc_eval.schema import (
    Category,
    Difficulty,
    Domain,
    EvalItem,
    GradeResult,
    ModelResponse,
    load_dataset,
)
from chem_nuc_eval.scorers import DeterministicScorer, LLMJudgeScorer
from chem_nuc_eval.stats import cohens_kappa, mcnemar_test, summarize_results, wilson_ci

__all__ = [
    "Category",
    "DeterministicScorer",
    "Difficulty",
    "Domain",
    "EvalItem",
    "EvalRun",
    "GeminiClient",
    "GradeResult",
    "LLMJudgeScorer",
    "MockModelClient",
    "ModelResponse",
    "OpenAICompatibleClient",
    "cohens_kappa",
    "format_markdown_report",
    "load_dataset",
    "mcnemar_test",
    "run_evaluation",
    "summarize_results",
    "wilson_ci",
]
__version__ = "0.1.0"
