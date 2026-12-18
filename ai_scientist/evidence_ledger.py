"""Persistent, evidence-backed obligations produced by scientific reflection."""

from __future__ import annotations

import csv
import json
import os
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

from ai_scientist.scientific_reflection import build_action_ledger


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _normalized_description(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", str(value).casefold()).strip()


def _action_code(value: str) -> str:
    match = re.search(r"\bACTION(?:_[A-Z0-9]+){2,}\b", str(value).upper())
    return match.group(0) if match else ""


_ACTION_STOPWORDS = {
    "a",
    "an",
    "and",
    "as",
    "at",
    "be",
    "by",
    "for",
    "from",
    "in",
    "is",
    "of",
    "on",
    "or",
    "the",
    "to",
    "with",
}


def _action_tokens(value: str) -> set[str]:
    description = re.sub(
        r"\bACTION(?:_[A-Z0-9]+){2,}\b\s*:?", " ", str(value).upper()
    )
    return {
        token
        for token in _normalized_description(description).split()
        if len(token) > 1 and token not in _ACTION_STOPWORDS
    }


def _descriptions_equivalent(left: str, right: str) -> bool:
    """Conservatively match repeated obligations without losing provenance."""
    left_code = _action_code(left)
    right_code = _action_code(right)
    if left_code and right_code:
        return left_code == right_code
    if _normalized_description(left) == _normalized_description(right):
        return True
    left_tokens = _action_tokens(left)
    right_tokens = _action_tokens(right)
    if not left_tokens or not right_tokens:
        return False
    intersection = len(left_tokens & right_tokens)
    if left_tokens == right_tokens:
        return True
    return intersection >= 6 and intersection / min(
        len(left_tokens), len(right_tokens)
    ) >= 0.85


def _stage_number(stage_name: str | None) -> int:
    match = re.match(r"^(\d+)_", str(stage_name or ""))
    return int(match.group(1)) if match else 1


def _within(path: Path, roots: Iterable[Path]) -> bool:
    for root in roots:
        try:
            path.relative_to(root)
            return True
        except ValueError:
            continue
    return False


def _resolve_artifact(reference: str, roots: list[Path]) -> Path | None:
    raw = Path(str(reference).strip()).expanduser()
    candidates = [raw] if raw.is_absolute() else [root / raw for root in roots]
    for candidate in candidates:
        resolved = candidate.resolve()
        if resolved.is_file() and _within(resolved, roots):
            return resolved
    if not raw.is_absolute() and raw.name == str(raw):
        matches: list[Path] = []
        for root in roots:
            try:
                matches.extend(path.resolve() for path in root.rglob(raw.name) if path.is_file())
            except OSError:
                continue
            if len(matches) > 1:
                break
        unique = list(dict.fromkeys(matches))
        if len(unique) == 1 and _within(unique[0], roots):
            return unique[0]
    return None


def _validate_json_artifact(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, (dict, list)) or not payload:
        raise ValueError("JSON artifact must contain a non-empty object or array")
    required_by_name = {
        "scientific_reflection.json": ("validity", "required_actions"),
        "schema_audit.json": ("sources",),
        "data_contract.json": ("sources", "canonical_identifier_column"),
        "cohort_feasibility.json": ("status", "source_reports"),
        "feasibility_and_design_audit.json": ("status",),
    }
    required = required_by_name.get(path.name, ())
    if required:
        if not isinstance(payload, dict):
            raise ValueError("named JSON artifact must be an object")
        missing = [field for field in required if field not in payload]
        if missing:
            raise ValueError("missing required JSON fields: " + ", ".join(missing))
    return {
        "kind": "json",
        "top_level": type(payload).__name__,
        "required_fields_checked": list(required),
    }


def validate_evidence_artifact(path: Path) -> dict[str, Any]:
    """Validate a saved artifact enough to prevent prose-only action closure."""
    suffix = path.suffix.casefold()
    if path.stat().st_size <= 0:
        raise ValueError("artifact is empty")
    if suffix == ".json":
        detail = _validate_json_artifact(path)
    elif suffix in (".csv", ".tsv"):
        delimiter = "\t" if suffix == ".tsv" else ","
        with path.open(encoding="utf-8", newline="") as handle:
            reader = csv.reader(handle, delimiter=delimiter)
            header = next(reader, [])
            row = next(reader, None)
        if not header or row is None:
            raise ValueError("tabular evidence must have a header and at least one row")
        detail = {"kind": "table", "columns": header, "has_data_row": True}
    elif suffix in (".npy", ".npz"):
        import numpy as np

        loaded = np.load(path, allow_pickle=True)
        if suffix == ".npz":
            keys = list(loaded.files)
            loaded.close()
            if not keys:
                raise ValueError("NPZ evidence has no arrays")
            detail = {"kind": "npz", "arrays": keys}
        else:
            detail = {"kind": "npy", "shape": list(getattr(loaded, "shape", ())) }
    else:
        detail = {"kind": suffix.lstrip(".") or "file", "nonempty": True}
    return {"path": str(path), "size_bytes": path.stat().st_size, **detail}


class EvidenceLedger:
    """Persist blocking pipeline anomalies until artifacts prove resolution."""

    def __init__(self, path: str | Path):
        self.path = Path(path).resolve()
        self.actions: list[dict[str, Any]] = []
        self.processed_nodes: list[str] = []
        self.resolution_attempts: list[dict[str, Any]] = []
        if self.path.is_file():
            try:
                payload = json.loads(self.path.read_text(encoding="utf-8"))
                self.actions = list(payload.get("actions") or [])
                self.processed_nodes = list(payload.get("processed_nodes") or [])
                self.resolution_attempts = list(payload.get("resolution_attempts") or [])
            except (OSError, json.JSONDecodeError, TypeError):
                pass
        self.persist()

    def _next_id(self) -> str:
        numbers = []
        for action in self.actions:
            match = re.fullmatch(r"action-(\d+)", str(action.get("action_id", "")))
            if match:
                numbers.append(int(match.group(1)))
        return f"action-{max(numbers, default=0) + 1:04d}"

    def persist(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "schema_version": 1,
            "updated_at": _utc_now(),
            "actions": self.actions,
            "processed_nodes": self.processed_nodes,
            "resolution_attempts": self.resolution_attempts,
            "summary": {
                "total": len(self.actions),
                "open": sum(action.get("status") == "open" for action in self.actions),
                "resolved": sum(action.get("status") == "resolved" for action in self.actions),
                "waived": sum(action.get("status") == "waived" for action in self.actions),
            },
        }
        temporary = self.path.with_suffix(self.path.suffix + ".tmp")
        temporary.write_text(
            json.dumps(payload, ensure_ascii=True, indent=2, default=str),
            encoding="utf-8",
        )
        os.replace(temporary, self.path)

    def open_actions(
        self, *, due_by_stage: int | None = None, publication_only: bool = False
    ) -> list[dict[str, Any]]:
        actions = [action for action in self.actions if action.get("status") == "open"]
        if due_by_stage is not None:
            actions = [
                action
                for action in actions
                if int(action.get("due_stage", 1)) <= int(due_by_stage)
            ]
        if publication_only:
            actions = [action for action in actions if action.get("blocks_publication", True)]
        return actions

    def stage_blockers(self, stage_name: str) -> list[dict[str, Any]]:
        return self.open_actions(due_by_stage=_stage_number(stage_name))

    def _find_action(self, resolution: dict[str, Any]) -> dict[str, Any] | None:
        action_id = str(resolution.get("action_id", "")).strip()
        if action_id:
            return next(
                (action for action in self.actions if action.get("action_id") == action_id),
                None,
            )
        description = str(resolution.get("action_description", "")).strip()
        if not description:
            return None
        matches = [
            action
            for action in self.actions
            if _descriptions_equivalent(action.get("description", ""), description)
        ]
        return matches[0] if len(matches) == 1 else None

    def _apply_resolution(
        self,
        resolution: dict[str, Any],
        *,
        stage_name: str,
        node_id: str,
        roots: list[Path],
        terminal: bool,
    ) -> None:
        attempt = {
            "timestamp": _utc_now(),
            "stage": stage_name,
            "node_id": node_id,
            "requested": dict(resolution),
            "accepted": False,
        }
        action = self._find_action(resolution)
        if action is None or action.get("status") != "open":
            attempt["reason"] = "open action was not uniquely identified"
            self.resolution_attempts.append(attempt)
            return
        status = str(resolution.get("resolution", ""))
        if status not in ("resolved", "waived"):
            attempt["reason"] = "resolution must be resolved or waived"
            self.resolution_attempts.append(attempt)
            return
        if status == "waived" and not terminal:
            attempt["reason"] = "waiver is allowed only for an evidenced terminal outcome"
            self.resolution_attempts.append(attempt)
            return
        evidence = []
        errors = []
        for reference in resolution.get("evidence_artifacts") or []:
            artifact = _resolve_artifact(str(reference), roots)
            if artifact is None:
                errors.append(f"artifact not found or outside run roots: {reference}")
                continue
            try:
                evidence.append(validate_evidence_artifact(artifact))
            except Exception as exc:
                errors.append(f"invalid artifact {artifact}: {exc}")
        if not evidence or errors:
            attempt["reason"] = "; ".join(errors) or "no evidence artifact was supplied"
            self.resolution_attempts.append(attempt)
            return
        action.update(
            {
                "status": status,
                "resolved_stage": stage_name,
                "resolved_node_id": node_id,
                "resolved_at": _utc_now(),
                "resolution": str(resolution.get("rationale", "")).strip(),
                "resolution_evidence": evidence,
            }
        )
        attempt.update({"accepted": True, "action_id": action["action_id"]})
        self.resolution_attempts.append(attempt)

    def _terminal_waive_future_actions(
        self,
        reflection: dict[str, Any],
        *,
        stage_name: str,
        node_id: str,
        roots: list[Path],
    ) -> None:
        if not reflection.get("terminal_scientific_outcome"):
            return
        evidence_reference = None
        for root in roots:
            for name in ("feasibility_and_design_audit.json", "cohort_feasibility.json"):
                candidate = root / name
                if candidate.is_file():
                    evidence_reference = str(candidate)
                    break
            if evidence_reference:
                break
        if not evidence_reference:
            return
        current_stage = _stage_number(stage_name)
        for action in list(self.open_actions()):
            if int(action.get("due_stage", 1)) <= current_stage:
                continue
            self._apply_resolution(
                {
                    "action_id": action["action_id"],
                    "resolution": "waived",
                    "rationale": (
                        "The prespecified terminal scientific outcome makes this "
                        "later-stage action inapplicable."
                    ),
                    "evidence_artifacts": [evidence_reference],
                },
                stage_name=stage_name,
                node_id=node_id,
                roots=roots,
                terminal=True,
            )

    def ingest_reflection(
        self,
        reflection: dict[str, Any],
        *,
        stage_name: str,
        node_id: str,
        artifact_roots: Iterable[str | Path],
    ) -> bool:
        node_key = f"{stage_name}:{node_id}"
        if node_key in self.processed_nodes:
            return False
        roots = []
        for value in artifact_roots:
            if value is None:
                continue
            root = Path(value).expanduser().resolve()
            if root.exists() and root not in roots:
                roots.append(root if root.is_dir() else root.parent)

        terminal = bool(reflection.get("terminal_scientific_outcome"))
        for resolution in reflection.get("action_resolutions") or []:
            if isinstance(resolution, dict):
                self._apply_resolution(
                    resolution,
                    stage_name=stage_name,
                    node_id=str(node_id),
                    roots=roots,
                    terminal=terminal,
                )

        anomaly_source = (
            reflection.get("blocking_anomalies", [])
            if "blocking_anomalies" in reflection
            else reflection.get("required_actions", [])
        )
        for local in build_action_ledger(anomaly_source, stage_name):
            description = local["description"]
            if not _normalized_description(description):
                continue
            action = next(
                (
                    candidate
                    for candidate in self.actions
                    if _descriptions_equivalent(
                        candidate.get("description", ""), description
                    )
                ),
                None,
            )
            if action is None:
                action = {
                    **local,
                    "action_id": self._next_id(),
                    "created_stage": stage_name,
                    "created_node_id": str(node_id),
                    "created_at": _utc_now(),
                    "aliases": [description],
                    "occurrences": [],
                }
                self.actions.append(action)
            elif action.get("status") != "open":
                action.update(
                    {
                        "status": "open",
                        "reopened_stage": stage_name,
                        "reopened_node_id": str(node_id),
                        "reopened_at": _utc_now(),
                    }
                )
            aliases = action.setdefault("aliases", [action.get("description", "")])
            if description not in aliases:
                aliases.append(description)
            occurrence = {
                "stage": stage_name,
                "node_id": str(node_id),
                "description": description,
                "at": _utc_now(),
            }
            action.setdefault("occurrences", [])
            if occurrence not in action["occurrences"]:
                action["occurrences"].append(occurrence)

        self._terminal_waive_future_actions(
            reflection,
            stage_name=stage_name,
            node_id=str(node_id),
            roots=roots,
        )
        self.processed_nodes.append(node_key)
        self.persist()
        return True

    def prompt_context(self) -> str:
        open_actions = self.open_actions()
        return json.dumps(
            {
                "ledger_path": str(self.path),
                "open_actions": open_actions,
                "closure_rule": (
                    "Use action_resolutions and cite saved artifact paths. Prose alone "
                    "cannot resolve or waive an action."
                ),
            },
            ensure_ascii=True,
            indent=2,
        )
