"""Atomic lifecycle state for an autonomous AI Scientist run."""

from __future__ import annotations

import json
import os
import traceback as traceback_module
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping


FINAL_STATUSES = {
    "succeeded",
    "terminal_result",
    "controlled_failure",
    "infra_failure",
    "cancelled",
}


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


class PipelineOutcome:
    """Persist one source of truth for phase progress and final disposition."""

    def __init__(self, path: str | Path, archive: Any = None):
        self.path = Path(path).resolve()
        self.archive = archive
        self.payload: dict[str, Any] = {
            "schema_version": 1,
            "status": "running",
            "phase": "initializing",
            "started_at": _utc_now(),
            "finished_at": None,
            "paper_pdf": None,
            "pdf_produced": False,
        }
        self._persist()

    def _persist(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.path.with_suffix(self.path.suffix + ".tmp")
        temporary.write_text(
            json.dumps(self.payload, ensure_ascii=True, indent=2, default=str),
            encoding="utf-8",
        )
        os.replace(temporary, self.path)
        if self.archive is not None:
            try:
                self.archive.record("pipeline_status", self.payload)
            except Exception:
                pass

    @classmethod
    def load(cls, path: str | Path, archive: Any = None) -> "PipelineOutcome":
        """Load an existing outcome for an explicit reporting recovery.

        A process can finish all experiments and be interrupted while writing
        the manuscript.  Recovery must preserve the original timestamps and
        state history instead of creating a second, misleading run record.
        Only :meth:`reconcile_pdf` may transition such a finalized outcome.
        """
        destination = Path(path).resolve()
        payload = json.loads(destination.read_text(encoding="utf-8"))
        instance = cls.__new__(cls)
        instance.path = destination
        instance.archive = archive
        instance.payload = payload
        return instance

    def reconcile_pdf(
        self,
        paper_pdf: str | Path,
        *,
        reason: str = "reporting recovered after an interrupted downstream phase",
    ) -> dict[str, Any]:
        """Mark a previously interrupted run successful when its PDF exists.

        This is intentionally narrower than ``finish``: it accepts only a
        non-empty PDF and records a separate recovery event, so an experiment
        failure cannot be hidden by merely changing a status field.
        """
        pdf_path = Path(paper_pdf).resolve()
        if not pdf_path.is_file() or pdf_path.stat().st_size <= 0:
            raise ValueError(f"cannot reconcile missing or empty PDF: {pdf_path}")
        previous = self.payload.get("recovered_from") or {
            key: self.payload.get(key)
            for key in ("status", "phase", "finished_at", "exception_type", "exception")
            if key in self.payload
        }
        self.payload.update(
            {
                "status": "succeeded",
                "phase": "complete",
                "reason": str(reason),
                "finished_at": _utc_now(),
                "paper_pdf": str(pdf_path),
                "pdf_produced": True,
                "recovered_reporting": True,
                "recovered_from": previous,
            }
        )
        self.payload.pop("exception_type", None)
        self.payload.pop("exception", None)
        self._persist()
        if self.archive is not None:
            try:
                self.archive.record(
                    "reporting_recovery",
                    {"paper_pdf": str(pdf_path), "reason": str(reason)},
                )
            except Exception:
                pass
        return dict(self.payload)

    def set_phase(self, phase: str, **details: Any) -> dict[str, Any]:
        if self.payload["status"] in FINAL_STATUSES:
            raise RuntimeError("cannot update a finalized pipeline outcome")
        self.payload.update({"phase": str(phase), **details})
        self._persist()
        return dict(self.payload)

    def finish(
        self,
        status: str,
        *,
        phase: str,
        reason: str,
        paper_pdf: str | Path | None = None,
        details: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        if status not in FINAL_STATUSES:
            raise ValueError(f"invalid final pipeline status: {status}")
        pdf_path = Path(paper_pdf).resolve() if paper_pdf else None
        pdf_produced = bool(pdf_path and pdf_path.is_file() and pdf_path.stat().st_size > 0)
        if status in ("succeeded", "terminal_result"):
            analysis_only = bool((details or {}).get("analysis_only"))
            if not pdf_produced and not analysis_only:
                raise ValueError(
                    f"{status} requires an existing non-empty PDF unless analysis_only is explicit"
                )
        self.payload.update(
            {
                "status": status,
                "phase": str(phase),
                "reason": str(reason),
                "finished_at": _utc_now(),
                "paper_pdf": str(pdf_path) if pdf_produced else None,
                "pdf_produced": pdf_produced,
            }
        )
        if details:
            self.payload.update(dict(details))
        self._persist()
        return dict(self.payload)

    def finish_exception(
        self,
        status: str,
        *,
        phase: str,
        exception: BaseException,
        include_traceback: bool,
        details: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        error_details = {
            "exception_type": type(exception).__name__,
            "exception": str(exception),
        }
        if include_traceback:
            error_details["traceback"] = "".join(
                traceback_module.format_exception(
                    type(exception), exception, exception.__traceback__
                )
            )
        if details:
            error_details.update(dict(details))
        return self.finish(
            status,
            phase=phase,
            reason=str(exception),
            details=error_details,
        )
