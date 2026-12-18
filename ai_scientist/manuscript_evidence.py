"""Build the unified evidence package consumed by real-data paper writing."""

from __future__ import annotations

import csv
import json
import math
import os
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from ai_scientist.research_contract import RESEARCH_CONTRACT_KEY
from ai_scientist.analysis_runtime import bounded_filename


MANUSCRIPT_EVIDENCE = "manuscript_evidence.json"
_TABULAR_PREVIEW_ROWS = 25
_ARRAY_PREVIEW_VALUES = 100


def _bounded_review_value(value: Any, budget: int = 1800) -> Any:
    """Keep a valid structured preview instead of truncating serialized JSON."""
    if len(json.dumps(value, ensure_ascii=False, default=str)) <= budget:
        return value
    if isinstance(value, dict):
        items = list(value.items())[:24]
        per_item = max(32, budget // max(1, len(items)) - 24)
        result = {key: _bounded_review_value(item, per_item) for key, item in items}
        if len(value) > len(items):
            result["_omitted_keys"] = len(value) - len(items)
        return result
    if isinstance(value, list):
        count = min(len(value), 6)
        result = [_bounded_review_value(item, max(32, budget // (count + 1))) for item in value[:count]]
        result.append({"_preview_truncated": True, "total_items": len(value)})
        return result
    return str(value)[:budget] + " [truncated]"


def terminal_evidence_summary(package: dict[str, Any], source: Path) -> dict[str, Any]:
    """Carry evidence from every selected stage into the terminal review.

    Raw code, row-level observations and lengthy repeated reviewer narratives
    remain in the referenced package; primary outputs and stage status remain
    in the review packet, including null/infeasible results.
    """
    stages = []
    for stage in package.get("selected_stages", []):
        artifacts = stage.get("artifacts") or []
        result_artifacts = [
            artifact for artifact in artifacts
            if artifact.get("name") in {
                "primary_result.json", "resampling_results.json", "bootstrap_results.json",
                "falsification_results.json", "sensitivity_results.json", "invariant_checks.json",
            }
        ]
        reflection = stage.get("reflection") or {}
        stages.append({
            "stage_number": stage.get("stage_number"),
            "stage_name": stage.get("stage_name"),
            "node_id": stage.get("node_id"),
            "status": stage.get("status"),
            "result_directory": stage.get("result_directory"),
            "metric": _bounded_review_value(stage.get("metric")),
            "analysis": _bounded_review_value(stage.get("analysis"), 1000),
            "reflection": _bounded_review_value({
                key: reflection[key] for key in (
                    "summary", "blocking_anomalies", "execution_valid", "stage_valid",
                    "terminal_valid", "terminal_scientific_outcome", "validity",
                ) if key in reflection
            }),
            "result_artifacts": [_bounded_review_value(artifact, 2000) for artifact in result_artifacts],
            "artifact_inventory": [{
                key: artifact[key] for key in ("name", "path", "row_count", "inspection_error")
                if key in artifact
            } for artifact in artifacts],
        })
    return {
        "evidence_path": str(source),
        "pipeline_completion": package.get("pipeline_completion", {}),
        "selected_stages": stages,
        "evidence_ledger": _bounded_review_value(package.get("evidence_ledger")),
        "interpretation_policy": package.get("interpretation_policy"),
    }


def _json_safe(value: Any, *, depth: int = 0) -> Any:
    if depth > 8:
        return "<nested content omitted>"
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        items = list(value.items())
        bounded = {
            str(key): _json_safe(item, depth=depth + 1)
            for key, item in items[:100]
        }
        if len(items) > 100:
            bounded["_omitted_keys"] = len(items) - 100
        return bounded
    if isinstance(value, (list, tuple, set)):
        items = list(value)
        bounded = [_json_safe(item, depth=depth + 1) for item in items[:100]]
        if len(items) > 100:
            bounded.append({"_omitted_items": len(items) - 100})
        return bounded
    item = getattr(value, "item", None)
    if callable(item):
        try:
            return _json_safe(item(), depth=depth + 1)
        except (TypeError, ValueError):
            pass
    return str(value)[:4000]


def _summarize_json(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    return {"content": _json_safe(payload)}


def _summarize_table(path: Path) -> dict[str, Any]:
    delimiter = "\t" if path.suffix.lower() == ".tsv" else ","
    preview: list[dict[str, str]] = []
    row_count = 0
    with path.open(encoding="utf-8", newline="", errors="replace") as handle:
        reader = csv.DictReader(handle, delimiter=delimiter)
        columns = list(reader.fieldnames or [])
        for row in reader:
            row_count += 1
            if len(preview) < _TABULAR_PREVIEW_ROWS:
                preview.append({str(key): str(value)[:1000] for key, value in row.items()})
    return {"columns": columns, "row_count": row_count, "preview": preview}


def _array_preview(value: Any) -> dict[str, Any]:
    import numpy as np

    array = np.asarray(value)
    flattened = array.reshape(-1)
    return {
        "shape": list(array.shape),
        "dtype": str(array.dtype),
        "preview": _json_safe(flattened[:_ARRAY_PREVIEW_VALUES].tolist()),
        "preview_truncated": int(flattened.size) > _ARRAY_PREVIEW_VALUES,
    }


def _summarize_numpy(path: Path) -> dict[str, Any]:
    import numpy as np

    if path.suffix.lower() == ".npz":
        # NPZ files are run-scoped registered evidence.  Metadata arrays can be
        # object-dtype when written by a generated module, so use the same
        # trusted-artifact loading policy as analysis_runtime.
        with np.load(path, allow_pickle=True) as loaded:
            return {
                "arrays": {
                    name: _array_preview(loaded[name]) for name in sorted(loaded.files)
                }
            }
    return {"array": _array_preview(np.load(path, allow_pickle=True))}


def summarize_artifact(path: str | Path) -> dict[str, Any]:
    artifact = Path(path).expanduser().resolve()
    summary: dict[str, Any] = {
        "path": str(artifact),
        "name": artifact.name,
        "suffix": artifact.suffix.lower(),
        "size_bytes": artifact.stat().st_size,
    }
    try:
        if artifact.suffix.lower() == ".json":
            summary.update(_summarize_json(artifact))
        elif artifact.suffix.lower() in {".csv", ".tsv"}:
            summary.update(_summarize_table(artifact))
        elif artifact.suffix.lower() in {".npy", ".npz"}:
            summary.update(_summarize_numpy(artifact))
    except Exception as exc:
        summary["inspection_error"] = f"{type(exc).__name__}: {exc}"
    return summary


def _selected_nodes(manager: Any) -> list[tuple[int, str, Any]]:
    selected: list[tuple[int, str, Any]] = []
    by_id = {
        str(node.id): (stage_name, node)
        for stage_name, journal in manager.journals.items()
        for node in journal.nodes
    }
    for stage_number, node_id in sorted(manager.selected_stage_nodes.items()):
        match = by_id.get(str(node_id))
        if match is None:
            continue
        stage_name, node = match
        selected.append((int(stage_number), stage_name, node))
    return selected


def _artifact_inventory(result_dir: Path) -> list[dict[str, Any]]:
    inventory: list[dict[str, Any]] = []
    for path in sorted(result_dir.iterdir()):
        if (
            not path.is_file()
            or path.suffix.lower() not in {".json", ".csv", ".tsv", ".npy", ".npz"}
        ):
            continue
        inventory.append(summarize_artifact(path))
    return inventory


def _read_optional_json(path: Path) -> Any:
    if not path.is_file():
        return None
    try:
        return _json_safe(json.loads(path.read_text(encoding="utf-8")))
    except (OSError, json.JSONDecodeError):
        return None


def build_manuscript_evidence(manager: Any, cfg: Any) -> Path:
    """Create one self-contained, bounded index over all manuscript evidence."""
    selected_records: list[dict[str, Any]] = []
    final_figures: list[str] = []
    plotting_code = None
    for stage_number, stage_name, node in _selected_nodes(manager):
        result_dir = (
            Path(node.exp_results_dir).expanduser().resolve()
            if getattr(node, "exp_results_dir", None)
            else None
        )
        artifacts = (
            _artifact_inventory(result_dir)
            if result_dir is not None and result_dir.is_dir()
            else []
        )
        node_figures = [
            str(Path(path).expanduser().resolve())
            for path in getattr(node, "plot_paths", []) or []
            if Path(path).expanduser().is_file()
        ]
        if result_dir is not None:
            final_plot_dir = result_dir / "final_plots"
            if final_plot_dir.is_dir():
                node_figures.extend(
                    str(path.resolve()) for path in sorted(final_plot_dir.glob("*.png"))
                )
                code_path = final_plot_dir / "plotting_code.py"
                if code_path.is_file():
                    plotting_code = str(code_path.resolve())
        final_figures.extend(node_figures)
        metric = getattr(node, "metric", None)
        code = str(getattr(node, "code", "") or "")
        experiment_code_path = (
            result_dir / "experiment_code.py" if result_dir is not None else None
        )
        selected_records.append(
            {
                "stage_number": stage_number,
                "stage_name": stage_name,
                "node_id": str(node.id),
                "status": "anomaly_free",
                "plan": str(getattr(node, "plan", "") or "")[:12000],
                "overall_plan": str(getattr(node, "overall_plan", "") or "")[:12000],
                "experiment_code": code,
                "experiment_code_path": (
                    str(experiment_code_path)
                    if experiment_code_path is not None
                    and experiment_code_path.is_file()
                    else None
                ),
                "analysis": str(getattr(node, "analysis", "") or "")[:20000],
                "metric": {
                    "name": getattr(metric, "name", None),
                    "value": _json_safe(getattr(metric, "value", None)),
                    "maximize": getattr(metric, "maximize", None),
                    "description": getattr(metric, "description", None),
                },
                "execution_time_seconds": _json_safe(getattr(node, "exec_time", None)),
                "result_directory": str(result_dir) if result_dir is not None else None,
                "reflection": _json_safe(getattr(node, "reflection", None) or {}),
                "artifacts": artifacts,
            }
        )

    prepared_dir_value = os.environ.get("AI_SCIENTIST_PREPARED_DATA_DIR")
    preparation_evidence: list[dict[str, Any]] = []
    if prepared_dir_value:
        prepared_dir = Path(prepared_dir_value).expanduser().resolve()
        for name in (
            "data_contract.json",
            "schema_audit.json",
            "join_audit.csv",
            "identifier_membership.csv",
            "attrition_audit.json",
            "provenance_manifest.json",
        ):
            path = prepared_dir / name
            if path.is_file():
                preparation_evidence.append(summarize_artifact(path))

    log_dir = Path(cfg.log_dir).resolve()
    terminal = any(
        bool((getattr(node, "reflection", None) or {}).get("terminal_scientific_outcome"))
        for journal in manager.journals.values()
        for node in journal.good_nodes
    )
    probe_mode = bool(getattr(manager, "probe_mode", False))
    expected = [1] if probe_mode else [1, 2, 3, 4]
    completed_numbers = sorted(int(number) for number in manager.selected_stage_nodes)
    package = {
        "schema_version": 1,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "research_contract": _json_safe(manager.task_desc[RESEARCH_CONTRACT_KEY]),
        "pipeline_completion": {
            "status": (
                "terminal_scientific_outcome"
                if terminal
                else "probe_complete"
                if probe_mode
                else "complete"
            ),
            "expected_stage_numbers": expected,
            "completed_stage_numbers": completed_numbers,
            "completed_stage_names": list(manager.completed_stages),
            "selected_stage_nodes": {
                str(key): value
                for key, value in sorted(manager.selected_stage_nodes.items())
            },
            "terminal_scientific_outcome": terminal,
            "failure_reason": manager.failure_reason,
        },
        "selected_stages": selected_records,
        "data_preparation_evidence": preparation_evidence,
        "evidence_ledger": _read_optional_json(log_dir / "action_ledger.json"),
        "legacy_draft_summary": _read_optional_json(log_dir / "draft_summary.json"),
        "final_figures": list(dict.fromkeys(final_figures)),
        "final_plotting_code": plotting_code,
        "raw_evidence_location": str(log_dir),
        "interpretation_policy": (
            "Scientific weakness, null results, failed hypotheses, and follow-up ideas "
            "are reported as evidence and reflection; only execution or artifact anomalies "
            "block pipeline completion."
        ),
    }
    destination = log_dir / MANUSCRIPT_EVIDENCE
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    temporary.write_text(
        json.dumps(package, ensure_ascii=True, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    temporary.replace(destination)
    return destination


def locate_manuscript_evidence(base_folder: str | Path) -> Path | None:
    base = Path(base_folder)
    for candidate in (
        base / MANUSCRIPT_EVIDENCE,
        base / "logs" / "0-run" / MANUSCRIPT_EVIDENCE,
    ):
        if candidate.is_file():
            return candidate
    return None


def load_manuscript_evidence(base_folder: str | Path) -> dict[str, Any] | None:
    path = locate_manuscript_evidence(base_folder)
    if path is None:
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def materialize_real_data_reporting_assets(manager: Any, idea_dir: str | Path) -> Path:
    """Expose archived final figures and the evidence package to the writer."""
    base = Path(idea_dir).resolve()
    source_evidence = Path(manager.cfg.log_dir).resolve() / MANUSCRIPT_EVIDENCE
    if not source_evidence.is_file():
        raise FileNotFoundError(f"missing manuscript evidence: {source_evidence}")
    evidence = json.loads(source_evidence.read_text(encoding="utf-8"))

    figures_dir = base / "figures"
    if figures_dir.exists():
        shutil.rmtree(figures_dir)
    figures_dir.mkdir(parents=True, exist_ok=True)
    copied = []
    for raw_path in evidence.get("final_figures") or []:
        source = Path(raw_path).expanduser().resolve()
        if not source.is_file() or source.suffix.lower() != ".png":
            continue
        destination = figures_dir / bounded_filename(source.name, identity=str(source))
        shutil.copy2(source, destination)
        copied.append(str(destination))
    if not copied:
        raise FileNotFoundError("completed real-data run has no archived final PNG figures")

    plotting_code = evidence.get("final_plotting_code")
    if plotting_code and Path(plotting_code).is_file():
        shutil.copy2(plotting_code, base / "final_plotting.py")
    shutil.copy2(source_evidence, base / MANUSCRIPT_EVIDENCE)
    return base / MANUSCRIPT_EVIDENCE
