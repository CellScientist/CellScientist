"""One evidence-based LLM review inside the existing code-generation loop."""

from __future__ import annotations

import ast
import json
import os
from dataclasses import asdict
from pathlib import Path
from typing import Any, Mapping

from ai_scientist.analysis_runtime import read_artifact_catalog
from ai_scientist.experiment_modules import get_module_spec


REVIEW_INSTRUCTIONS = """Review the generated analysis module only for execution readiness and high-level
scope alignment before execution.

Check only:
- Python/interface errors that would prevent the module from running;
- missing or invalid access to the registered real-data artifacts;
- missing mandatory outputs for the current stage;
- explicit violation of this stage's forbidden work or use of synthetic data;
- whether the module plainly addresses the contract's stated research question,
  comparison groups and unit of inference.

Do NOT review scientific semantics or statistical quality. Do not evaluate the
choice or formula of an estimand, effect size, denominator, weighting scheme,
reliability statistic, permutation/test, confidence interval, p-value, threshold,
normalization, covariate adjustment, or biological interpretation. Do not decide
whether a scientific method is correct, optimal, reproducible, or persuasive.
Those questions belong to execution diagnostics and the later scientific review.
Do not reject a module because its result might be negative, insignificant,
unstable, inconclusive, or because a different method seems preferable.

Return revise ONLY for a concrete execution/scope error supported by evidence.
Each issue must identify the code location, the error, the supporting code,
interface, artifact or stage evidence, and a concise correction. Return
insufficient_information when an execution prerequisite is genuinely unavailable;
that decision permits execution so downstream checks can handle it. Return
proceed when no such error is found. Keep the response short: at most three
concrete errors, no style advice or long reasoning. For proceed or
insufficient_information, return an empty errors list.
"""

REVIEW_SCHEMA = {
    "type": "object",
    "properties": {
        "decision": {
            "type": "string",
            "enum": ["proceed", "revise", "insufficient_information"],
        },
        "summary": {"type": "string"},
        "errors": {
            "type": "array",
            "maxItems": 3,
            "items": {
                "type": "object",
                "properties": {
                    key: {"type": "string"}
                    for key in ("location", "error", "evidence", "correction")
                },
                "required": ["location", "error", "evidence", "correction"],
                "additionalProperties": False,
            },
        },
    },
    "required": ["decision", "summary", "errors"],
    "additionalProperties": False,
}


def _research_context(task_desc: Any) -> Any:
    """Reuse the binding contract, including its scientific evidence."""
    if isinstance(task_desc, Mapping):
        contract = task_desc.get("Research Contract", task_desc)
    else:
        text = str(task_desc or "")
        marker = "Research Contract (pre-experiment, binding):"
        _, found, suffix = text.partition(marker)
        if not found:
            return text
        try:
            contract, _ = json.JSONDecoder().raw_decode(suffix.lstrip())
        except ValueError:
            return text
    if isinstance(contract, Mapping):
        return dict(contract)
    return contract


def _interface_context(code: str) -> dict[str, str]:
    """Extract referenced local API documentation; AST is never a rejection rule."""
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return {}
    names = {node.id for node in ast.walk(tree) if isinstance(node, ast.Name)}
    names.update(node.attr for node in ast.walk(tree) if isinstance(node, ast.Attribute))
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            names.update(alias.name for alias in node.names)
    source = Path(__file__).resolve().parents[1] / "analysis_runtime.py"
    tree = ast.parse(source.read_text(encoding="utf-8"))
    return {
        node.name: f"{node.name}({ast.unparse(node.args)}) -> "
        f"{ast.unparse(node.returns) if node.returns else 'unspecified'}\n"
        f"{ast.get_docstring(node) or ''}"
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name in names
    }


def _scope_context(task_desc: Any) -> dict[str, Any]:
    """Return only contract fields needed for execution/scope review."""
    contract = _research_context(task_desc)
    if not isinstance(contract, Mapping):
        return {"research_question": str(contract)}
    result: dict[str, Any] = {}
    for key in ("research_question", "unit_of_inference", "comparison_groups", "data_source_constraints"):
        if key in contract:
            result[key] = contract[key]
    estimand = contract.get("primary_estimand")
    if isinstance(estimand, Mapping):
        result["primary_estimand"] = {
            key: estimand[key] for key in ("name", "target", "unit", "description") if key in estimand
        }
    elif estimand is not None:
        result["primary_estimand"] = estimand
    return result


def build_review_context(
    *, code: str, task_desc: Any, stage_name: str | None, request: Mapping[str, Any],
    generation_evidence: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Send one module, its contract and compact evidence; never raw matrices."""
    spec = get_module_spec(stage_name)
    context: dict[str, Any] = {
        "stage": asdict(spec) if spec else stage_name,
        "research_contract": _scope_context(task_desc),
        "current_request": request.get("Introduction", ""),
        "upstream_manifest": request.get("Upstream artifact manifest", ""),
        "required_data_paths": os.environ.get("AI_SCIENTIST_REQUIRED_DATA_PATHS")
        or os.environ.get("AI_SCIENTIST_REQUIRED_DATA_PATH", ""),
        "interfaces": _interface_context(code),
        "code": code,
        "generation_instructions": request.get("Instructions", {}),
        "generation_evidence": dict(generation_evidence or {}),
    }
    try:
        records = read_artifact_catalog()["artifacts"]
    except (RuntimeError, OSError, ValueError) as exc:
        context["artifacts"] = {"unavailable": str(exc)}
    else:
        context["artifacts"] = {
            name: {
                key: record[key]
                for key in ("format", "producer", "backed", "schema", "shape", "columns", "n_obs", "n_vars")
                if key in record
            }
            for name, record in records.items()
            if isinstance(record, Mapping)
        }
    prepared = os.environ.get("AI_SCIENTIST_PREPARED_DATA_DIR")
    if prepared:
        path = Path(prepared) / "schema_audit.json"
        try:
            audit = json.loads(path.read_text(encoding="utf-8"))
            context["source_schemas"] = [
                {key: source[key] for key in (
                    "name", "columns", "shape", "n_obs", "n_vars", "row_count",
                    "resolved_identifier_column", "identifier_unique", "dtypes",
                ) if key in source}
                for source in audit.get("sources", [])
            ]
        except (OSError, ValueError, TypeError, AttributeError) as exc:
            context["source_schemas"] = {"unavailable": str(exc)}
    return context


class CodeReviewRejected(RuntimeError):
    """Valid review rejected an implementation; this is not a provider error."""

    def __init__(self, *, code: str, plan: str, reviews: list, evidence: dict):
        self.code = code
        self.plan = plan
        self.reviews = reviews
        self.evidence = evidence
        super().__init__(
            "Code review requested corrections after the generation budget was exhausted. "
            "The implementation was not executed.\n"
            + json.dumps(reviews, ensure_ascii=False)
        )

    def to_node(self, parent=None):
        """Retain the rejected implementation as a debuggable, unexecuted node."""
        from .journal import Node
        from .utils.metric import WorstMetricValue

        return Node(
            code=self.code, plan=self.plan, parent=parent,
            is_buggy=True, is_buggy_plots=False, metric=WorstMetricValue(),
            exc_type=type(self).__name__,
            exc_info={"phase": "code_review", "executed": False,
                      "reviews": self.reviews, "generation_evidence": self.evidence},
            _term_out=["Not executed: pre-execution code review requested corrections.\n"],
            analysis=str(self),
        )


def review_feedback(review: Mapping[str, Any]) -> str:
    """Only evidenced errors request regeneration; uncertainty permits execution."""
    if review.get("decision") != "revise":
        return ""
    errors = [
        issue for issue in review.get("errors", [])
        if isinstance(issue, Mapping)
        and str(issue.get("error", "")).strip()
        and str(issue.get("evidence", "")).strip()
    ]
    if not errors:
        return ""
    return (
        "The pre-execution reviewer found the following evidenced errors in the "
        "previous implementation. Correct them and regenerate the complete module "
        "under the same research contract.\n"
        + json.dumps(errors, ensure_ascii=False, separators=(",", ":"))
    )
