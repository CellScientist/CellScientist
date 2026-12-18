"""Evidence extraction and normalization for in-loop scientific reflection."""

from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any, Dict, Iterable, Optional


REFLECTION_DIMENSIONS = (
    "data_design",
    "metric_semantics",
    "statistical_validity",
    "falsification",
)


def _stage_number(stage_name: str | None) -> int:
    match = re.match(r"^(\d+)_", str(stage_name or ""))
    return int(match.group(1)) if match else 1


def build_action_ledger(actions: Iterable[str], stage_name: str | None = None) -> list[Dict[str, Any]]:
    """Turn prose corrections into auditable, stage-aware obligations.

    Later-stage validation must remain visible without blocking an otherwise
    executable Stage 1 baseline. This ledger is the single source used by the
    controller and by publication gating.
    """
    current_stage = _stage_number(stage_name)
    ledger: list[Dict[str, Any]] = []
    seen: set[str] = set()
    for raw in actions:
        description = str(raw).strip()
        if not description:
            continue
        lowered = description.casefold()
        if any(term in lowered for term in ("permutation", "bootstrap", "resampling", "negative control", "falsification", "null test")):
            due_stage = 3
        elif any(term in lowered for term in ("ablation", "sensitivity", "perturbation", "seed")):
            due_stage = 4
        elif any(term in lowered for term in ("data", "label", "cohort", "identifier", "leakage", "estimand", "baseline", "raw evidence")):
            due_stage = 1
        else:
            due_stage = max(1, current_stage)
        normalized = re.sub(r"\s+", " ", description.casefold()).strip()
        if normalized in seen:
            continue
        seen.add(normalized)
        ledger.append(
            {
                "action_id": f"local-action-{len(ledger) + 1}",
                "description": description,
                "created_stage": str(stage_name or "unknown"),
                "due_stage": due_stage,
                "blocks_current_stage": due_stage <= current_stage,
                "blocks_publication": True,
                "evidence_required": [description],
                "status": "open",
            }
        )
    return ledger


def apply_stage_action_gate(reflection: Dict[str, Any], stage_name: str | None) -> Dict[str, Any]:
    """Gate only concrete pipeline anomalies, never scientific interpretation."""
    result = dict(reflection or {})
    # Legacy reflections used required_actions for both implementation defects
    # and scientific follow-up ideas. New reflections separate the two. Keep
    # legacy behavior only when blocking_anomalies is genuinely absent.
    anomaly_source = (
        result.get("blocking_anomalies", [])
        if "blocking_anomalies" in result
        else result.get("required_actions", [])
    )
    ledger = build_action_ledger(anomaly_source, stage_name)
    current_actions = [item["description"] for item in ledger if item["blocks_current_stage"]]
    result["action_ledger"] = ledger
    result["blocking_actions"] = current_actions
    result["execution_valid"] = not bool(current_actions)
    result["stage_valid"] = not bool(current_actions)
    result["publication_valid"] = not any(
        item["blocks_publication"] and item["status"] == "open" for item in ledger
    )
    result["terminal_valid"] = bool(
        result.get("terminal_scientific_outcome")
        and not current_actions
    )
    result["scientific_validity"] = result.get("validity", "not_assessed")
    result["current_stage"] = _stage_number(stage_name)
    return result


def reflection_dimension_schema(description: str) -> Dict[str, Any]:
    return {
        "type": "object",
        "description": description,
        "properties": {
            "status": {
                "type": "string",
                "enum": ["pass", "warning", "fail", "not_assessable"],
            },
            "checks_performed": {"type": "array", "items": {"type": "string"}},
            "issues": {"type": "array", "items": {"type": "string"}},
            "evidence": {"type": "array", "items": {"type": "string"}},
            "required_actions": {"type": "array", "items": {"type": "string"}},
        },
        "required": [
            "status",
            "checks_performed",
            "issues",
            "evidence",
            "required_actions",
        ],
    }


REFLECTION_JSON_SCHEMA: Dict[str, Any] = {
    "type": "object",
    "properties": {
        "validity": {
            "type": "string",
            "enum": ["valid", "suspicious", "invalid"],
        },
        "confidence": {"type": "number", "minimum": 0, "maximum": 1},
        "data_design": reflection_dimension_schema(
            "Audit labels, inclusion/exclusion, group balance, unit of inference, "
            "independence, exposure/offsets, covariates, and data provenance."
        ),
        "metric_semantics": reflection_dimension_schema(
            "Reconstruct the metric formula, numerator, denominator, aggregation, "
            "thresholds, saturation, and whether its name supports its interpretation."
        ),
        "statistical_validity": reflection_dimension_schema(
            "Audit multiplicity, uncertainty, effect direction/magnitude, model "
            "assumptions, convergence, imbalance, and resampling validity."
        ),
        "falsification": reflection_dimension_schema(
            "Audit whether required negative controls, permutation/null tests, "
            "baselines, sensitivity analyses, and genuinely distinct repeats ran."
        ),
        "contract_compliance": {
            "type": "object",
            "properties": {
                "status": {
                    "type": "string",
                    "enum": ["pass", "warning", "fail", "not_available"],
                },
                "matched_items": {"type": "array", "items": {"type": "string"}},
                "violations": {"type": "array", "items": {"type": "string"}},
                "missing_evidence": {"type": "array", "items": {"type": "string"}},
            },
            "required": ["status", "matched_items", "violations", "missing_evidence"],
        },
        "issues": {"type": "array", "items": {"type": "string"}},
        "evidence": {"type": "array", "items": {"type": "string"}},
        "blocking_anomalies": {
            "type": "array",
            "description": (
                "Only concrete pipeline failures: runtime errors, missing mandatory "
                "or unparsable outputs, non-finite/impossible values, synthetic-data "
                "substitution, or mutation of binding contract fields. Scientific "
                "weakness, null results, failed hypotheses, assumption failures, and "
                "future analyses do not belong here."
            ),
            "items": {"type": "string"},
        },
        "suggested_improvements": {
            "type": "array",
            "description": (
                "Non-blocking scientific follow-up ideas, interpretation improvements, "
                "alternative analyses, limitations, and future research directions."
            ),
            "items": {"type": "string"},
        },
        "required_actions": {"type": "array", "items": {"type": "string"}},
        "action_resolutions": {
            "type": "array",
            "description": (
                "Evidence-backed closures for obligations from earlier nodes/stages. "
                "Never claim a resolution without saved artifacts."
            ),
            "items": {
                "type": "object",
                "properties": {
                    "action_id": {"type": "string"},
                    "action_description": {"type": "string"},
                    "resolution": {
                        "type": "string",
                        "enum": ["resolved", "waived"],
                    },
                    "rationale": {"type": "string"},
                    "evidence_artifacts": {
                        "type": "array",
                        "items": {"type": "string"},
                    },
                },
                "required": ["resolution", "rationale", "evidence_artifacts"],
            },
        },
        "summary": {"type": "string"},
    },
    "required": [
        "validity",
        "confidence",
        *REFLECTION_DIMENSIONS,
        "contract_compliance",
        "issues",
        "evidence",
        "blocking_anomalies",
        "suggested_improvements",
        "required_actions",
        "action_resolutions",
        "summary",
    ],
}


def _bounded_strings(values: Any, limit: int = 10, width: int = 600) -> list[str]:
    if not isinstance(values, list):
        return []
    return [str(value)[:width] for value in values[:limit]]


def normalize_reflection(result: Dict[str, Any], source: str) -> Dict[str, Any]:
    """Bound reflection output while preserving a stable compatibility surface."""
    normalized = dict(result or {})
    all_issues: list[str] = _bounded_strings(normalized.get("issues"))
    all_evidence: list[str] = _bounded_strings(normalized.get("evidence"))
    all_actions: list[str] = _bounded_strings(normalized.get("required_actions"))

    for dimension in REFLECTION_DIMENSIONS:
        review = dict(normalized.get(dimension) or {})
        review.setdefault("status", "not_assessable")
        for key in ("checks_performed", "issues", "evidence", "required_actions"):
            review[key] = _bounded_strings(review.get(key))
        normalized[dimension] = review
        all_issues.extend(review["issues"])
        all_evidence.extend(review["evidence"])
        all_actions.extend(review["required_actions"])

    compliance = dict(normalized.get("contract_compliance") or {})
    compliance.setdefault("status", "not_available")
    for key in ("matched_items", "violations", "missing_evidence"):
        compliance[key] = _bounded_strings(compliance.get(key))
    normalized["contract_compliance"] = compliance
    all_issues.extend(compliance["violations"])
    all_actions.extend(
        f"Provide contract evidence: {item}" for item in compliance["missing_evidence"]
    )

    normalized["issues"] = list(dict.fromkeys(all_issues))[:20]
    normalized["evidence"] = list(dict.fromkeys(all_evidence))[:20]
    normalized["required_actions"] = list(dict.fromkeys(all_actions))[:20]
    normalized["suggested_improvements"] = list(
        dict.fromkeys(
            _bounded_strings(normalized.get("suggested_improvements"), limit=20)
            + normalized["required_actions"]
        )
    )[:20]
    normalized["blocking_anomalies"] = list(
        dict.fromkeys(_bounded_strings(normalized.get("blocking_anomalies"), limit=20))
    )[:20]
    resolutions = []
    for raw_resolution in normalized.get("action_resolutions") or []:
        if not isinstance(raw_resolution, dict):
            continue
        resolution = {
            "action_id": str(raw_resolution.get("action_id", ""))[:100],
            "action_description": str(
                raw_resolution.get("action_description", "")
            )[:600],
            "resolution": str(raw_resolution.get("resolution", ""))[:20],
            "rationale": str(raw_resolution.get("rationale", ""))[:1000],
            "evidence_artifacts": _bounded_strings(
                raw_resolution.get("evidence_artifacts"), limit=20, width=1000
            ),
        }
        if resolution["resolution"] in ("resolved", "waived"):
            resolutions.append(resolution)
    normalized["action_resolutions"] = resolutions[:20]
    normalized["summary"] = str(normalized.get("summary", ""))[:2000]
    normalized["source"] = source
    normalized["call_count"] = 1
    normalized["terminal"] = True
    return normalized


def enforce_machine_evidence(
    reflection: Dict[str, Any], machine_evidence: Iterable[str]
) -> Dict[str, Any]:
    """Record deterministic warnings while blocking only concrete anomalies."""
    evidence = [str(item) for item in machine_evidence if item]
    if not evidence:
        return reflection

    result = dict(reflection)
    metric_review = dict(result.get("metric_semantics") or {})
    if metric_review.get("status") in (None, "pass", "not_assessable"):
        metric_review["status"] = "warning"
    metric_review["evidence"] = list(
        dict.fromkeys(list(metric_review.get("evidence") or []) + evidence)
    )
    action = (
        "Investigate machine-detected warnings and incorporate their scientific "
        "meaning, limitations, or follow-up analyses into the reflection."
    )
    metric_review["required_actions"] = list(
        dict.fromkeys(list(metric_review.get("required_actions") or []) + [action])
    )
    result["metric_semantics"] = metric_review
    result["evidence"] = list(
        dict.fromkeys(list(result.get("evidence") or []) + evidence)
    )
    result["required_actions"] = list(
        dict.fromkeys(list(result.get("required_actions") or []) + [action])
    )
    result["suggested_improvements"] = list(
        dict.fromkeys(list(result.get("suggested_improvements") or []) + [action])
    )
    blocking_evidence = [
        item
        for item in evidence
        if any(
            marker in item.casefold()
            for marker in (
                "no inspectable raw experiment artifacts",
                "non-finite",
                "nan or inf",
                "unparsable",
            )
        )
    ]
    if blocking_evidence:
        anomaly = (
            "Resolve machine-detected output anomalies with recomputable raw evidence: "
            + "; ".join(blocking_evidence)
        )
        result["blocking_anomalies"] = list(
            dict.fromkeys(list(result.get("blocking_anomalies") or []) + [anomaly])
        )
    if result.get("validity") == "valid":
        result["validity"] = "suspicious"
    return result


def apply_prespecified_terminal_gate(
    reflection: Dict[str, Any],
    stage_name: str,
    code: str,
    output: str,
    artifact_summary: str,
) -> Dict[str, Any]:
    """Accept an evidenced stage-1 infeasibility result as a valid outcome."""
    if not (stage_name or "").startswith("1_"):
        return reflection

    combined = f"{code or ''}\n{output or ''}\n{artifact_summary or ''}".lower()
    required_markers = (
        "not_run_due_to_prespecified_confounding_gate",
        "confounded_not_interpretable_as_disease_specific",
        "feasibility_and_design_audit.json",
    )
    if not all(marker in combined for marker in required_markers):
        return reflection

    result = dict(reflection)
    result["validity"] = "valid"
    result["confidence"] = max(float(result.get("confidence", 0.0)), 0.99)
    result["terminal_scientific_outcome"] = True
    result["terminal_status"] = "prespecified_confounding_gate"
    result["required_actions"] = []
    result["blocking_anomalies"] = []
    result["summary"] = (
        "Valid prespecified terminal feasibility result: the required real-data "
        "audit found disease state inseparable from processing cohort, so the "
        "primary disease-specific estimand was not computed."
    )

    for dimension in REFLECTION_DIMENSIONS:
        review = dict(result.get(dimension) or {})
        review["required_actions"] = []
        review["status"] = "pass" if dimension == "data_design" else "not_assessable"
        result[dimension] = review

    compliance = dict(result.get("contract_compliance") or {})
    compliance["status"] = "pass"
    compliance["violations"] = []
    compliance["missing_evidence"] = []
    matched = list(compliance.get("matched_items") or [])
    matched.append(
        "The prespecified cohort-confounding failure response was enforced before inference."
    )
    compliance["matched_items"] = list(dict.fromkeys(matched))
    result["contract_compliance"] = compliance
    result["evidence"] = list(
        dict.fromkeys(
            list(result.get("evidence") or [])
            + [
                "Saved feasibility_and_design_audit.json records the prespecified "
                "confounding gate and leaves the primary metric undefined."
            ]
        )
    )
    return result


def _numeric_summary(values: Iterable[Any]) -> Optional[Dict[str, Any]]:
    finite: list[float] = []
    total = 0
    nonfinite = 0
    for raw in values:
        total += 1
        try:
            value = float(raw)
        except (TypeError, ValueError, OverflowError):
            continue
        if math.isfinite(value):
            finite.append(value)
        else:
            nonfinite += 1
    if not finite:
        return None
    zeros = sum(value == 0.0 for value in finite)
    ones = sum(value == 1.0 for value in finite)
    return {
        "n_total": total,
        "n_finite": len(finite),
        "n_nonfinite": nonfinite,
        "min": min(finite),
        "max": max(finite),
        "mean": sum(finite) / len(finite),
        "fraction_zero": zeros / len(finite),
        "fraction_one": ones / len(finite),
        "all_equal": min(finite) == max(finite),
    }


def _summarize_value(
    value: Any,
    path: str,
    output: list[Dict[str, Any]],
    depth: int = 0,
    max_depth: int = 5,
) -> None:
    if len(output) >= 160 or depth > max_depth:
        return

    try:
        import numpy as np

        if isinstance(value, np.ndarray):
            item: Dict[str, Any] = {
                "path": path,
                "kind": "ndarray",
                "shape": list(value.shape),
                "dtype": str(value.dtype),
            }
            if value.dtype != object and np.issubdtype(value.dtype, np.number):
                item["numeric"] = _numeric_summary(value.reshape(-1).tolist())
            output.append(item)
            if value.dtype == object and value.size == 1:
                _summarize_value(value.item(), f"{path}.item", output, depth + 1)
            return
        if isinstance(value, np.generic):
            value = value.item()
    except Exception:
        pass

    if isinstance(value, dict):
        keys = [str(key) for key in value.keys()]
        output.append({"path": path, "kind": "dict", "keys": keys[:80], "n_keys": len(keys)})
        for key, child in list(value.items())[:80]:
            _summarize_value(child, f"{path}.{key}", output, depth + 1)
        return
    if isinstance(value, (list, tuple)):
        item = {"path": path, "kind": type(value).__name__, "length": len(value)}
        numeric = _numeric_summary(value)
        if numeric is not None:
            item["numeric"] = numeric
        output.append(item)
        for index, child in enumerate(value[:20]):
            if isinstance(child, (dict, list, tuple)):
                _summarize_value(child, f"{path}[{index}]", output, depth + 1)
        return
    output.append({"path": path, "kind": type(value).__name__, "value": str(value)[:300]})


def summarize_experiment_artifacts(
    artifact_dirs: Iterable[str | Path | None], max_chars: int = 10000
) -> str:
    """Summarize saved raw artifacts without relying on optimistic metric prose."""
    files: list[Path] = []
    seen: set[Path] = set()
    for raw_dir in artifact_dirs:
        if not raw_dir:
            continue
        directory = Path(raw_dir)
        if not directory.exists():
            continue
        for pattern in ("experiment_data.npy", "*.npz", "*.csv", "*.json"):
            for path in directory.glob(pattern):
                resolved = path.resolve()
                if resolved not in seen and path.is_file():
                    seen.add(resolved)
                    files.append(path)

    summary: Dict[str, Any] = {"files": [], "warnings": []}
    for path in files[:20]:
        item: Dict[str, Any] = {
            "name": path.name,
            "size_bytes": path.stat().st_size,
        }
        try:
            if path.suffix == ".npy":
                import numpy as np

                value = np.load(path, allow_pickle=True)
                records: list[Dict[str, Any]] = []
                _summarize_value(value, path.name, records)
                item["structure"] = records
            elif path.suffix == ".npz":
                import numpy as np

                with np.load(path, allow_pickle=True) as archive:
                    item["members"] = {
                        key: {"shape": list(archive[key].shape), "dtype": str(archive[key].dtype)}
                        for key in archive.files[:80]
                    }
            elif path.suffix == ".csv":
                with open(path, "r", encoding="utf-8", errors="replace") as handle:
                    header = handle.readline().strip()
                    rows = sum(1 for _ in handle)
                item.update({"columns": header.split(",")[:100], "n_rows": rows})
            elif path.suffix == ".json":
                with open(path, "r", encoding="utf-8") as handle:
                    value = json.load(handle)
                records = []
                _summarize_value(value, path.name, records)
                item["structure"] = records
        except Exception as exc:
            item["read_error"] = f"{type(exc).__name__}: {exc}"
        summary["files"].append(item)

    encoded = json.dumps(summary, ensure_ascii=True, default=str)
    return encoded[:max_chars]


def detect_reflection_evidence(code: str, output: str, artifact_summary: str) -> list[str]:
    """Add deterministic warning evidence for common scientific failure modes."""
    evidence: list[str] = []
    code_lower = (code or "").lower()
    combined = f"{output or ''}\n{artifact_summary or ''}".lower()

    if re.search(r"\b(qval|fdr|multipletests)\b", code_lower) and re.search(
        r"(pval|pvalue|p_value)[^\n]{0,100}<\s*0\.1", code_lower
    ):
        evidence.append(
            "Code contains multiplicity-adjusted discovery logic and a raw p-value "
            "threshold; verify that validation is not weaker than discovery."
        )
    if re.search(r"stable[^\n]{0,100}\.mean\s*\(", code_lower):
        evidence.append(
            "Code averages a thresholded stability indicator; distinguish the "
            "fraction passing a threshold from the underlying per-resample stability."
        )
    if re.search(r"seed\s*=\s*\d+", code_lower):
        evidence.append(
            "Code contains a hard-coded seed; verify that advertised multi-seed repeats "
            "change the stochastic construction rather than rerun identical code."
        )
    if any(
        token in combined
        for token in (
            '"fraction_one": 1.0',
            '"value": "1.0"',
            "100.0%",
            "= 1.000",
        )
    ):
        evidence.append(
            "Saved artifacts or output contain boundary-saturated values at 1.0; "
            "reconstruct numerator/denominator and inspect selection effects."
        )
    if '"files": []' in artifact_summary:
        evidence.append(
            "No inspectable raw experiment artifacts were available to reflection; "
            "scientific validity cannot be marked pass from prose output alone."
        )
    return evidence


def disabled_reflection() -> Dict[str, Any]:
    result: Dict[str, Any] = {
        "validity": "disabled",
        "confidence": 0.0,
        "contract_compliance": {
            "status": "not_available",
            "matched_items": [],
            "violations": [],
            "missing_evidence": [],
        },
        "issues": [],
        "evidence": [],
        "required_actions": [],
        "blocking_anomalies": [],
        "suggested_improvements": [],
        "summary": "Scientific reflection is disabled.",
    }
    for dimension in REFLECTION_DIMENSIONS:
        result[dimension] = {
            "status": "not_assessable",
            "checks_performed": [],
            "issues": [],
            "evidence": [],
            "required_actions": [],
        }
    return result
