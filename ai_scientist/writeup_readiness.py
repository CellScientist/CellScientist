"""Deterministic readiness and artifact checks for manuscript-only recovery."""

from __future__ import annotations

import json
import re
import shutil
import tempfile
from pathlib import Path
from typing import Any

from PIL import Image

from ai_scientist.analysis_runtime import bounded_filename
from ai_scientist.manuscript_figures import audit_figure_references


class WriteupReadinessError(ValueError):
    """Raised when an experiment is not a complete, illustrated writeup input."""

    def __init__(self, state: str, reason: str, **details: Any):
        self.failure_type = "incomplete_pipeline_before_writeup"
        self.state = state
        self.reason = reason
        self.details = details
        super().__init__(
            json.dumps(
                {
                    "failure_type": self.failure_type,
                    "state": state,
                    "reason": reason,
                    **details,
                },
                ensure_ascii=False,
                sort_keys=True,
            )
        )


def _locate_manuscript_evidence(base: Path) -> Path | None:
    for candidate in (
        base / "manuscript_evidence.json",
        base / "logs" / "0-run" / "manuscript_evidence.json",
    ):
        if candidate.is_file():
            return candidate
    return None


def _read_json(path: Path, *, label: str) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise WriteupReadinessError(
            "incomplete_pipeline",
            f"missing or invalid {label}",
            path=str(path),
            error=str(exc),
        ) from exc
    if not isinstance(value, dict):
        raise WriteupReadinessError(
            "incomplete_pipeline",
            f"{label} must contain a JSON object",
            path=str(path),
        )
    return value


def _numbers(values: object) -> set[int]:
    result: set[int] = set()
    if not isinstance(values, list):
        return result
    for value in values:
        try:
            result.add(int(value))
        except (TypeError, ValueError):
            match = re.match(r"\s*(\d+)(?:_|\b)", str(value))
            if match:
                result.add(int(match.group(1)))
    return result


def _resolve_recorded_path(raw_path: object, *, experiment: Path, evidence: Path) -> Path:
    path = Path(str(raw_path)).expanduser()
    candidates = [path] if path.is_absolute() else [evidence.parent / path, experiment / path]
    for candidate in candidates:
        resolved = candidate.resolve()
        if resolved.exists():
            return resolved
    return candidates[0].resolve()


def _validate_image(path: Path) -> dict[str, Any]:
    if not path.is_file() or path.stat().st_size <= 0:
        raise WriteupReadinessError(
            "plotting_required",
            "recorded final figure is missing or empty",
            figure=str(path),
        )
    try:
        with Image.open(path) as image:
            width, height = image.size
            image_format = image.format
            image.verify()
    except Exception as exc:
        raise WriteupReadinessError(
            "plotting_required",
            "recorded final figure cannot be parsed",
            figure=str(path),
            error=f"{type(exc).__name__}: {exc}",
        ) from exc
    if width <= 0 or height <= 0:
        raise WriteupReadinessError(
            "plotting_required",
            "recorded final figure has invalid dimensions",
            figure=str(path),
            width=width,
            height=height,
        )
    return {
        "path": str(path),
        "size_bytes": path.stat().st_size,
        "width": width,
        "height": height,
        "format": image_format,
    }


def prepare_writeup_inputs(experiment: str | Path) -> dict[str, Any]:
    """Validate a completed analysis and materialize its recorded final figures."""
    base = Path(experiment).expanduser().resolve()
    if not base.is_dir():
        raise WriteupReadinessError(
            "incomplete_pipeline", "experiment directory does not exist", experiment=str(base)
        )

    pipeline_path = base / "pipeline_status.json"
    pipeline = _read_json(pipeline_path, label="pipeline status")
    if pipeline.get("stage1_only") is True or pipeline.get("phase") == "stage1_complete":
        raise WriteupReadinessError(
            "resumable_from_stage_2",
            "Stage 1 checkpoint cannot enter manuscript generation",
            experiment=str(base),
            phase=pipeline.get("phase"),
        )
    if pipeline.get("phase") != "analysis_complete":
        raise WriteupReadinessError(
            "incomplete_pipeline",
            "analysis pipeline has not reached analysis_complete",
            experiment=str(base),
            phase=pipeline.get("phase"),
        )

    evidence_path = _locate_manuscript_evidence(base)
    if evidence_path is None:
        raise WriteupReadinessError(
            "incomplete_pipeline", "manuscript evidence is missing", experiment=str(base)
        )
    evidence = _read_json(evidence_path, label="manuscript evidence")
    completion = evidence.get("pipeline_completion")
    if not isinstance(completion, dict):
        raise WriteupReadinessError(
            "incomplete_pipeline",
            "manuscript evidence has no structured pipeline completion record",
            evidence=str(evidence_path),
        )
    expected = _numbers(completion.get("expected_stage_numbers"))
    completed = _numbers(completion.get("completed_stage_numbers"))
    if not expected:
        raise WriteupReadinessError(
            "incomplete_pipeline",
            "pipeline completion does not declare expected stages",
            evidence=str(evidence_path),
        )
    missing = sorted(expected - completed)
    if completion.get("status") != "complete" or missing:
        next_stage = min(missing) if missing else None
        raise WriteupReadinessError(
            f"resumable_from_stage_{next_stage}" if next_stage else "incomplete_pipeline",
            "not all planned experiment stages are complete",
            expected_stages=sorted(expected),
            completed_stages=sorted(completed),
            missing_stages=missing,
        )

    stage_completion_path = base / "logs" / "0-run" / "stage_completion.json"
    stage_completion = _read_json(stage_completion_path, label="stage completion")
    recorded_completed = _numbers(stage_completion.get("completed_stages"))
    missing_on_disk = sorted(expected - recorded_completed)
    if missing_on_disk:
        raise WriteupReadinessError(
            f"resumable_from_stage_{min(missing_on_disk)}",
            "on-disk stage completion disagrees with manuscript evidence",
            expected_stages=sorted(expected),
            completed_stages=sorted(recorded_completed),
            missing_stages=missing_on_disk,
        )

    selected = {
        int(stage.get("stage_number")): stage
        for stage in evidence.get("selected_stages") or []
        if isinstance(stage, dict) and str(stage.get("stage_number", "")).isdigit()
    }
    missing_results = []
    for stage_number in sorted(expected):
        stage = selected.get(stage_number)
        result_dir = stage.get("result_directory") if stage else None
        if not result_dir or not Path(str(result_dir)).expanduser().resolve().is_dir():
            missing_results.append(stage_number)
    if missing_results:
        raise WriteupReadinessError(
            "incomplete_pipeline",
            "selected experiment result directories are missing",
            missing_stage_results=missing_results,
        )

    plotting_code_raw = evidence.get("final_plotting_code")
    plotting_code = (
        _resolve_recorded_path(plotting_code_raw, experiment=base, evidence=evidence_path)
        if plotting_code_raw
        else None
    )
    if plotting_code is None or not plotting_code.is_file() or plotting_code.stat().st_size <= 0:
        raise WriteupReadinessError(
            "plotting_required",
            "final plotting code is missing",
            plotting_code=str(plotting_code) if plotting_code else None,
        )

    raw_figures = evidence.get("final_figures")
    if not isinstance(raw_figures, list) or not raw_figures:
        raise WriteupReadinessError(
            "plotting_required", "manuscript evidence contains no final figures"
        )
    sources = [
        _resolve_recorded_path(raw, experiment=base, evidence=evidence_path)
        for raw in raw_figures
    ]
    image_reports = [_validate_image(path) for path in sources]

    temporary = Path(tempfile.mkdtemp(prefix=".figures-writeup-", dir=base))
    try:
        materialized = []
        for source in sources:
            destination = temporary / bounded_filename(source.name, identity=str(source))
            shutil.copy2(source, destination)
            materialized.append(destination.name)
        figures_dir = base / "figures"
        if figures_dir.exists():
            shutil.rmtree(figures_dir)
        temporary.replace(figures_dir)
    finally:
        if temporary.exists():
            shutil.rmtree(temporary)

    shutil.copy2(plotting_code, base / "final_plotting.py")
    if evidence_path.resolve() != (base / "manuscript_evidence.json").resolve():
        shutil.copy2(evidence_path, base / "manuscript_evidence.json")

    return {
        "status": "ready",
        "experiment": str(base),
        "evidence": str(evidence_path),
        "expected_stage_numbers": sorted(expected),
        "completed_stage_numbers": sorted(completed),
        "final_plotting_code": str(plotting_code),
        "final_figures": image_reports,
        "materialized_figures": materialized,
    }


def verify_generated_pdf(experiment: str | Path, pdf_path: str | Path) -> dict[str, Any]:
    """Require a generated manuscript to reference and embed a real result figure."""
    import pymupdf

    base = Path(experiment).expanduser().resolve()
    pdf = Path(pdf_path).expanduser().resolve()
    figures = sorted(path.name for path in (base / "figures").glob("*.png") if path.is_file())
    if not figures:
        raise WriteupReadinessError(
            "artifact_verification_failure", "materialized figure directory is empty"
        )

    pipeline = _read_json(base / "writing_pipeline.json", label="writing pipeline")
    stages = pipeline.get("stages") or []
    final_tex_path = None
    for stage in reversed(stages):
        if isinstance(stage, dict) and stage.get("status") == "completed" and stage.get("tex"):
            final_tex_path = Path(str(stage["tex"])).expanduser().resolve()
            break
    if final_tex_path is None or not final_tex_path.is_file():
        raise WriteupReadinessError(
            "artifact_verification_failure", "final manuscript TeX is missing"
        )
    latex = final_tex_path.read_text(encoding="utf-8")
    audit = audit_figure_references(latex, figures)
    if audit["invalid"] or not audit["valid"]:
        raise WriteupReadinessError(
            "artifact_verification_failure",
            "final manuscript does not reference a materialized result figure",
            figure_audit=audit,
        )

    if not pdf.is_file() or pdf.stat().st_size <= 0:
        raise WriteupReadinessError(
            "artifact_verification_failure", "final PDF is missing or empty", pdf=str(pdf)
        )
    try:
        with pymupdf.open(pdf) as document:
            embedded_images = sum(len(page.get_images(full=True)) for page in document)
            page_count = len(document)
    except Exception as exc:
        raise WriteupReadinessError(
            "artifact_verification_failure",
            "final PDF cannot be parsed",
            pdf=str(pdf),
            error=f"{type(exc).__name__}: {exc}",
        ) from exc
    if embedded_images <= 0:
        raise WriteupReadinessError(
            "artifact_verification_failure",
            "final PDF contains no embedded images",
            pdf=str(pdf),
        )
    return {
        "status": "verified",
        "pdf": str(pdf),
        "pdf_size_bytes": pdf.stat().st_size,
        "page_count": page_count,
        "embedded_image_objects": embedded_images,
        "figure_audit": audit,
    }
