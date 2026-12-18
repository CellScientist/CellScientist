"""Idea-level research iteration around the existing AI Scientist pipeline.

The inner BFTS loop improves one implementation.  This module owns the outer
scientific loop: select diverse root ideas, run a probe barrier, reflect on all
probe records, rank one root for promotion, and apply a result-guided
scientific mutation only after the promoted idea completes Stage 1-4 and passes
the structured terminal review. Probe metrics are never used as a local
promote/mutate/retire gate. Mutations preserve the parent result and reuse only
experimental stages whose binding contract did not change.
"""

from __future__ import annotations

import copy
import hashlib
import json
import os
import subprocess
import sys
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Literal, Mapping, Sequence

from ai_scientist.research_contract import (
    validate_research_contract,
    validate_topic_data_paths,
)
from ai_scientist.treesearch import backend
from ai_scientist.treesearch.backend import FunctionSpec
from ai_scientist.analysis_runtime import ArtifactContractError, ResumeStateError
from ai_scientist.manuscript_evidence import terminal_evidence_summary


# ``retry`` is the only operational action that a probe may request.  The
# legacy values remain accepted when loading old archives, but the controller
# deliberately ignores them during the probe barrier.  Scientific mutation
# is considered only after a promoted root has completed its main run.
Disposition = Literal["reflect", "promote", "mutate", "retire", "retry"]


_STAGE_1_CONTRACT_FIELDS = {
    "unit_of_inference",
    "target_population",
    "comparison_groups",
    "data_source_constraints",
    "primary_estimand",
    "primary_metric",
    "full_data_decision_rule",
    "multiplicity_control",
    "covariates_and_exposures",
    "data_feasibility_checks",
    "required_raw_records",
}
_STAGE_2_CONTRACT_FIELDS = {"resampling_validation_rule"}
_STAGE_3_CONTRACT_FIELDS = {"falsification_tests"}

_IMMUTABLE_DATA_SOURCE_FIELDS = {
    "primary_data",
    "primary_data_paths",
    "synthetic_data_policy",
}


def changed_contract_fields(
    parent_idea: Mapping[str, Any], child_idea: Mapping[str, Any]
) -> list[str]:
    """Return binding Research Contract fields changed by one mutation."""
    parent = parent_idea.get("Research Contract") or {}
    child = child_idea.get("Research Contract") or {}
    fields = sorted(set(parent) | set(child))
    return [field for field in fields if parent.get(field) != child.get(field)]


def mutation_restart_stage(changed_fields: Sequence[str]) -> int:
    """Map contract changes to the earliest experimental stage they invalidate.

    Research question and hypothesis wording may change while preserving the
    already measured Stage 1 estimand.  Unknown binding fields are handled
    conservatively at Stage 1 instead of trusting an LLM to choose a reuse
    boundary.
    """
    changed = set(changed_fields)
    if changed & _STAGE_1_CONTRACT_FIELDS:
        return 1
    if changed & _STAGE_2_CONTRACT_FIELDS:
        return 2
    if changed & _STAGE_3_CONTRACT_FIELDS:
        return 3
    if changed & {"research_question", "hypothesis"}:
        # The Stage 1 estimand is still measured, but validation and every
        # downstream interpretation must be regenerated for the correction.
        return 2
    narrative_fields = {
        "success_criteria",
        "failure_criteria",
        "assumptions",
        "evidence_basis",
        "version",
    }
    if changed - narrative_fields:
        return 1
    # Pure reporting/limitation framing changes reuse inferential Stages 1-3 and
    # are rechecked by sensitivity analysis and writeup.
    return 4 if changed else 4


def preserved_artifacts_for_stage(restart_stage: int) -> list[str]:
    names = [
        "stage_1a_data_preparation",
        "stage_1_core_analysis",
        "stage_2_resampling_validation",
        "stage_3_falsification_controls",
    ]
    if restart_stage <= 1:
        return []
    # Stage 1A and Stage 1B are both preserved when restarting at Stage 2.
    return names[:restart_stage]


@dataclass(frozen=True)
class ScientificMutationPlan:
    mutation_kind: str
    parent_idea_id: str
    changed_contract_fields: list[str]
    invalidate_from_stage: int
    preserved_artifacts: list[str]
    reason: str
    original_result_preserved: bool = True
    resume_manager_path: str | None = None
    reuse_data_bundle: str | None = None
    source_probe_idea_dir: str | None = None
    mutation_patch_path: str | None = None


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _atomic_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=True, indent=2, default=str),
        encoding="utf-8",
    )
    os.replace(temporary, path)


@dataclass
class ProbeResult:
    """One execution attempt for a reduced Stage 1 probe."""

    completed: bool
    manifest: dict[str, Any] = field(default_factory=dict)
    summary: dict[str, Any] = field(default_factory=dict)
    blocking_anomalies: list[str] = field(default_factory=list)
    reason: str = ""
    retryable: bool = True

    @property
    def usable(self) -> bool:
        return self.completed and not self.blocking_anomalies


@dataclass
class IdeaReflection:
    disposition: Disposition
    failure_mode: str
    scientific_summary: str
    lessons_learned: list[str]
    invariants_to_preserve: list[str]
    allowed_changes: list[str]
    next_idea_rationale: str = ""
    null_result_is_publishable: bool = False


@dataclass
class ScientificTerminalReview:
    """Structured Stage 4 scientific gate before manuscript generation.

    This is deliberately separate from the ordinary paper reviewer.  The gate
    answers only whether the declared primary question is still identifiable
    and honestly reportable; it does not grade novelty, venue fit, or prose.
    """

    disposition: Literal["pass", "mutate"]
    failure_mode: str
    scientific_summary: str
    primary_question_answered: bool
    estimand_measurable: bool
    required_mutation: bool
    mutation_rationale: str
    publishable_as_null_or_inconclusive: bool
    limitations_to_report: list[str] = field(default_factory=list)
    preserve_data_source: bool = True


@dataclass
class IdeaNode:
    idea_id: str
    parent_idea_id: str | None
    root_rank: int
    depth: int
    idea: dict[str, Any]
    status: str = "queued"
    created_at: str = field(default_factory=_utc_now)
    probe_attempts: list[dict[str, Any]] = field(default_factory=list)
    idea_reflection: dict[str, Any] | None = None
    scientific_mutation: dict[str, Any] | None = None
    terminal_scientific_review: dict[str, Any] | None = None
    reused_probe_from: str | None = None
    resume_context: dict[str, Any] | None = None


@dataclass(frozen=True)
class EvolutionConfig:
    root_count: int = 3
    max_evolution_depth: int = 2
    max_idea_states: int = 9
    max_runtime_retries: int = 4
    max_writeup_retries: int = 4

    def __post_init__(self) -> None:
        if self.root_count < 1:
            raise ValueError("root_count must be positive")
        if self.max_evolution_depth < 0:
            raise ValueError("max_evolution_depth cannot be negative")
        if self.max_idea_states < self.root_count:
            raise ValueError("max_idea_states must cover all selected roots")
        if self.max_runtime_retries < 0:
            raise ValueError("max_runtime_retries cannot be negative")
        if self.max_writeup_retries < 0:
            raise ValueError("max_writeup_retries cannot be negative")


RootSelector = Callable[
    [Sequence[dict[str, Any]], int], Sequence[int] | Mapping[str, Any]
]
ProbeRunner = Callable[[IdeaNode, int], ProbeResult]
Reflector = Callable[[IdeaNode, ProbeResult], IdeaReflection]
Mutator = Callable[[IdeaNode, IdeaReflection], dict[str, Any]]
FullRunner = Callable[[IdeaNode, int], Mapping[str, Any]]
MainStageRunner = Callable[[IdeaNode, int], Mapping[str, Any]]
PromoteSelector = Callable[
    [Sequence[Mapping[str, Any]]], Sequence[str] | Mapping[str, Any]
]
FullReflector = Callable[[IdeaNode, Mapping[str, Any]], IdeaReflection]
TerminalReflector = Callable[
    [IdeaNode, Mapping[str, Any]], ScientificTerminalReview
]
WriteupRunner = Callable[[IdeaNode, Mapping[str, Any], int], Mapping[str, Any]]


class IdeaEvolutionController:
    """Persisted, callback-driven state machine for idea-level iteration."""

    def __init__(
        self,
        *,
        candidates: Sequence[dict[str, Any]],
        root_selector: RootSelector,
        probe_runner: ProbeRunner,
        reflector: Reflector,
        full_runner: FullRunner,
        archive_dir: str | Path,
        promote_selector: PromoteSelector | None = None,
        full_reflector: FullReflector | None = None,
        terminal_reflector: TerminalReflector | None = None,
        writeup_runner: WriteupRunner | None = None,
        main_stage_runner: MainStageRunner | None = None,
        mutator: Mutator | None = None,
        evolver: Mutator | None = None,
        config: EvolutionConfig | None = None,
    ) -> None:
        self.candidates = list(candidates)
        self.root_selector = root_selector
        self.probe_runner = probe_runner
        self.reflector = reflector
        self.promote_selector = promote_selector
        self.full_reflector = full_reflector
        self.terminal_reflector = terminal_reflector
        self.writeup_runner = writeup_runner
        self.main_stage_runner = main_stage_runner
        # ``evolver`` remains a source-compatible constructor alias for old
        # callers. Persisted records and all new behavior use scientific
        # mutation terminology.
        self.mutator = mutator or evolver
        if self.mutator is None:
            raise ValueError("a scientific mutator is required")
        self.full_runner = full_runner
        self.archive_dir = Path(archive_dir).resolve()
        self.config = config or EvolutionConfig()
        self.nodes: list[IdeaNode] = []
        self.events: list[dict[str, Any]] = []
        self.evaluated_states = 0
        self.final_idea_id: str | None = None
        self.final_run: dict[str, Any] | None = None
        self.run_failure: dict[str, Any] | None = None

    @property
    def lineage_path(self) -> Path:
        return self.archive_dir / "idea_lineage.json"

    def _record(self, event: str, **details: Any) -> None:
        self.events.append({"at": _utc_now(), "event": event, **details})
        self._persist()

    def _persist(self) -> None:
        _atomic_json(
            self.lineage_path,
            {
                "schema_version": 2,
                "method": "result_guided_scientific_mutation",
                "selection_policy": (
                    "probe_barrier_then_ranked_promotion"
                ),
                "mutation_policy": (
                    "post_stage4_terminal_review_only"
                ),
                "config": asdict(self.config),
                "candidate_count": len(self.candidates),
                "evaluated_idea_states": self.evaluated_states,
                "final_idea_id": self.final_idea_id,
                "final_run": self.final_run,
                "run_failure": self.run_failure,
                "nodes": [asdict(node) for node in self.nodes],
                "events": self.events,
            },
        )

    def _make_roots(self) -> list[IdeaNode]:
        if len(self.candidates) < self.config.root_count:
            raise ValueError(
                f"need at least {self.config.root_count} generated candidates; "
                f"received {len(self.candidates)}"
            )
        selection_result = self.root_selector(
            self.candidates, self.config.root_count
        )
        selection_metadata: dict[str, Any] = {}
        if isinstance(selection_result, Mapping):
            selected = list(selection_result.get("indices") or [])
            selection_metadata = dict(selection_result)
        else:
            selected = list(selection_result)
        if len(selected) != self.config.root_count or len(set(selected)) != len(
            selected
        ):
            raise ValueError(
                "root selector must return the requested number of unique indices"
            )
        if any(
            not isinstance(index, int)
            or index < 0
            or index >= len(self.candidates)
            for index in selected
        ):
            raise ValueError("root selector returned an out-of-range candidate index")
        roots = [
            IdeaNode(
                idea_id=f"root_{rank + 1}_d0",
                parent_idea_id=None,
                root_rank=rank + 1,
                depth=0,
                idea=dict(self.candidates[index]),
            )
            for rank, index in enumerate(selected)
        ]
        self.nodes.extend(roots)
        self._record(
            "roots_selected",
            candidate_indices=selected,
            selection=selection_metadata,
        )
        return roots

    def _run_usable_probe(self, node: IdeaNode) -> ProbeResult | None:
        for retry_index in range(self.config.max_runtime_retries + 1):
            attempt = len(node.probe_attempts)
            node.status = "probing" if retry_index == 0 else "retrying_probe"
            self._record("probe_started", idea_id=node.idea_id, attempt=attempt)
            try:
                result = self.probe_runner(node, attempt)
            except Exception as exc:
                result = ProbeResult(
                    completed=False,
                    blocking_anomalies=[f"{type(exc).__name__}: {exc}"],
                    reason="probe runner raised an exception",
                    retryable=bool(getattr(exc, "retryable", True)),
                )
            node.probe_attempts.append(asdict(result))
            self._record(
                "probe_finished",
                idea_id=node.idea_id,
                attempt=attempt,
                usable=result.usable,
                retryable=result.retryable,
                reason=result.reason,
                blocking_anomalies=result.blocking_anomalies,
            )
            if result.usable:
                return result
            if not result.retryable:
                node.status = "deterministic_probe_failure"
                self._record(
                    "probe_non_retryable_failure",
                    idea_id=node.idea_id,
                    attempt=attempt,
                    reason=result.reason,
                )
                # Keep the terminal probe record available for the scientific
                # reflection barrier.  It cannot be promoted, but it should
                # still explain why this root was not executable.
                return result
        node.status = "runtime_failed"
        self._record("probe_retries_exhausted", idea_id=node.idea_id)
        return None

    def _latest_usable_probe(self, node: IdeaNode) -> ProbeResult | None:
        for payload in reversed(node.probe_attempts):
            candidate = ProbeResult(
                completed=bool(payload.get("completed")),
                manifest=dict(payload.get("manifest") or {}),
                summary=dict(payload.get("summary") or {}),
                blocking_anomalies=list(payload.get("blocking_anomalies") or []),
                reason=str(payload.get("reason") or ""),
                retryable=bool(payload.get("retryable", True)),
            )
            if candidate.usable:
                return candidate
        return None

    def _reused_probe(self, node: IdeaNode) -> ProbeResult | None:
        if not node.reused_probe_from:
            return None
        parent = next(
            (candidate for candidate in self.nodes if candidate.idea_id == node.reused_probe_from),
            None,
        )
        if parent is None:
            return None
        return self._latest_usable_probe(parent) or self._reused_probe(parent)

    @staticmethod
    def _probe_reflection_payload(
        node: IdeaNode, probe: ProbeResult
    ) -> dict[str, Any]:
        """Create the compact record used by the post-probe root selector."""
        summary = probe.summary or {}
        return {
            "idea_id": node.idea_id,
            "root_rank": node.root_rank,
            "idea_name": node.idea.get("Name"),
            "title": node.idea.get("Title"),
            "research_question": (node.idea.get("Research Contract") or {}).get(
                "research_question"
            ),
            "primary_estimand": (node.idea.get("Research Contract") or {}).get(
                "primary_estimand"
            ),
            "probe": {
                "status": summary.get("status"),
                "metric_name": summary.get("metric_name"),
                "metric_value": summary.get("metric_value"),
                "n_donors": summary.get("n_donors"),
                "n_cells": summary.get("n_cells"),
                "anomalies": list(probe.blocking_anomalies),
                "reason": probe.reason,
            },
            "scientific_reflection": node.idea_reflection or {},
        }

    def _select_promoted_order(
        self, reflected: Sequence[tuple[IdeaNode, ProbeResult]]
    ) -> list[IdeaNode]:
        """Rank reflected roots once, after the complete probe barrier.

        The selector may return an explicit order or only a selected idea.  In
        the latter case all unselected roots are appended in their original
        root order so they remain deterministic fallbacks.
        """
        if not reflected:
            return []
        payloads = [self._probe_reflection_payload(node, probe) for node, probe in reflected]
        by_id = {node.idea_id: node for node, _ in reflected}
        if self.promote_selector is None:
            ordered_ids = [node.idea_id for node, _ in reflected]
            selection: Mapping[str, Any] = {
                "order": ordered_ids,
                "method": "deterministic_probe_completion_order",
            }
        else:
            try:
                raw = self.promote_selector(payloads)
                selection = (
                    dict(raw) if isinstance(raw, Mapping) else {"order": list(raw)}
                )
                ordered_ids = list(
                    selection.get("order")
                    or selection.get("ranked")
                    or selection.get("selected")
                    or []
                )
                # Accept structured entries such as
                # {"idea_id": ..., "rationale": ...}.
                ordered_ids = [
                    item.get("idea_id") if isinstance(item, Mapping) else item
                    for item in ordered_ids
                ]
                ordered_ids = [str(item) for item in ordered_ids if item is not None]
                if not ordered_ids:
                    raise ValueError("promote selector returned no root idea_id")
            except Exception as exc:
                ordered_ids = [node.idea_id for node, _ in reflected]
                selection = {
                    "order": ordered_ids,
                    "method": "deterministic_fallback_after_selector_failure",
                    "error_type": type(exc).__name__,
                    "error": str(exc),
                }
                self._record(
                    "promote_selector_failed",
                    error_type=type(exc).__name__,
                    error=str(exc),
                    fallback_order=ordered_ids,
                )

        # A selector is allowed to rank only the roots it considered.  Missing
        # usable roots are appended rather than silently discarded, preserving
        # the fallback guarantee.
        final_ids: list[str] = []
        for idea_id in ordered_ids + [node.idea_id for node, _ in reflected]:
            if idea_id in by_id and idea_id not in final_ids:
                final_ids.append(idea_id)
        if not final_ids:
            raise ValueError("promote selector returned no usable root")
        self._record(
            "probe_barrier_completed",
            reflected_root_ids=[node.idea_id for node, _ in reflected],
            promotion_order=final_ids,
            selection=selection,
            records=payloads,
        )
        return [by_id[idea_id] for idea_id in final_ids]

    def _reflect_probe(self, node: IdeaNode, probe: ProbeResult) -> None:
        """Persist science reflection without allowing it to control routing."""
        try:
            reflection = self.reflector(node, probe)
        except Exception as exc:
            # Reflection is advisory.  A provider failure must not turn an
            # executable root into a mutation or retirement decision.
            reflection = IdeaReflection(
                disposition="reflect",
                failure_mode="implementation",
                scientific_summary="Probe completed; reflection provider failed.",
                lessons_learned=[],
                invariants_to_preserve=[],
                allowed_changes=[],
                next_idea_rationale="",
                null_result_is_publishable=False,
            )
            self._record(
                "probe_reflection_failed",
                idea_id=node.idea_id,
                error_type=type(exc).__name__,
                error=str(exc),
            )
        node.idea_reflection = asdict(reflection)
        node.status = "probe_reflected"
        self._record(
            "probe_scientific_reflection",
            idea_id=node.idea_id,
            disposition=reflection.disposition,
            failure_mode=reflection.failure_mode,
        )

    def _enqueue_mutation(
        self,
        node: IdeaNode,
        reflection: IdeaReflection,
        evidence: Mapping[str, Any],
    ) -> IdeaNode | None:
        if node.depth >= self.config.max_evolution_depth:
            node.status = "retired_at_mutation_depth_limit"
            self._record("mutation_depth_limit", idea_id=node.idea_id)
            return None
        child_idea = self.mutator(node, reflection)
        validate_research_contract(child_idea)
        changed_fields = changed_contract_fields(node.idea, child_idea)
        restart_stage = mutation_restart_stage(changed_fields)
        # A post-Stage-1 mutation may invalidate only Stage 4, but Stages 2/3
        # have not run yet. Resume at the earliest unfinished stage as well.
        if isinstance(evidence, Mapping):
            evidence_manifest = evidence.get("manifest") or {}
            if evidence_manifest.get("mode") == "stage1":
                restart_stage = min(restart_stage, 2)
        summary = dict(evidence.get("summary") or {}) if isinstance(evidence, Mapping) else {}
        if isinstance(evidence, Mapping):
            summary.update(
                {
                    key: value
                    for key, value in evidence.items()
                    if key in {"manager_path", "data_bundle_dir", "idea_dir"}
                    and value
                }
            )
            manifest = evidence.get("manifest")
            if isinstance(manifest, Mapping):
                summary.update(
                    {
                        key: value
                        for key, value in manifest.items()
                        if key in {"manager_path", "data_bundle_dir", "idea_dir"}
                        and value
                    }
                )
        plan = ScientificMutationPlan(
            mutation_kind="result_guided_scientific_correction",
            parent_idea_id=node.idea_id,
            changed_contract_fields=changed_fields,
            invalidate_from_stage=restart_stage,
            preserved_artifacts=preserved_artifacts_for_stage(restart_stage),
            reason=reflection.next_idea_rationale,
            resume_manager_path=(
                str(summary.get("manager_path"))
                if restart_stage > 1 and summary.get("manager_path")
                else None
            ),
            reuse_data_bundle=(
                str(summary.get("data_bundle_dir"))
                if restart_stage > 1 and summary.get("data_bundle_dir")
                else None
            ),
            source_probe_idea_dir=(
                str(summary.get("idea_dir")) if summary.get("idea_dir") else None
            ),
            mutation_patch_path=(
                str(getattr(self.mutator, "last_patch_path", ""))
                if getattr(self.mutator, "last_patch_path", None)
                else None
            ),
        )
        if restart_stage > 1 and (
            not plan.resume_manager_path or not plan.reuse_data_bundle
        ):
            # Reuse is an auditable system decision. Missing infrastructure
            # artifacts cannot be silently interpreted as a scientific need to
            # recompute the experiment.
            raise RuntimeError(
                "scientific mutation preserves Stage 1 but the parent probe did not "
                "archive manager_path and data_bundle_dir"
            )
        child = IdeaNode(
            idea_id=f"root_{node.root_rank}_d{node.depth + 1}",
            parent_idea_id=node.idea_id,
            root_rank=node.root_rank,
            depth=node.depth + 1,
            idea=dict(child_idea),
            scientific_mutation=asdict(plan),
            reused_probe_from=node.idea_id if restart_stage > 1 else None,
        )
        node.status = "mutated"
        self.nodes.append(child)
        self._record(
            "scientific_mutation_created",
            parent_idea_id=node.idea_id,
            child_idea_id=child.idea_id,
            mutation=asdict(plan),
        )
        return child

    def _run_full_with_retries(self, node: IdeaNode) -> dict[str, Any]:
        """Run one node's complete pipeline, retrying only execution failures."""
        last_result: dict[str, Any] = {
            "completed": False,
            "status": "not_started",
            "retryable": True,
            "reason": "full run did not start",
        }
        for full_attempt in range(self.config.max_runtime_retries + 1):
            self._record(
                "full_run_started",
                idea_id=node.idea_id,
                attempt=full_attempt,
            )
            try:
                last_result = dict(self.full_runner(node, full_attempt))
            except Exception as exc:
                last_result = {
                    "completed": False,
                    "status": "infra_failure",
                    "retryable": bool(getattr(exc, "retryable", True)),
                    "reason": f"{type(exc).__name__}: {exc}",
                }
            self.final_run = last_result
            self._record(
                "full_run_finished",
                idea_id=node.idea_id,
                attempt=full_attempt,
                result=last_result,
            )
            if last_result.get("completed") is True:
                return last_result
            if last_result.get("retryable") is False:
                break
        self._record(
            "full_run_retries_exhausted",
            idea_id=node.idea_id,
            reason=last_result.get("reason"),
        )
        return last_result

    def _run_main_stage_with_retries(self, node: IdeaNode) -> dict[str, Any]:
        """Run the promoted root through the complete Stage 1 budget only."""
        if self.main_stage_runner is None:
            return {"completed": True, "status": "not_requested"}
        last_result: dict[str, Any] = {
            "completed": False,
            "status": "not_started",
            "retryable": True,
            "reason": "main Stage 1 run did not start",
        }
        for attempt in range(self.config.max_runtime_retries + 1):
            self._record("main_stage_started", idea_id=node.idea_id, attempt=attempt)
            try:
                last_result = dict(self.main_stage_runner(node, attempt))
            except Exception as exc:
                last_result = {
                    "completed": False,
                    "status": "infra_failure",
                    "retryable": bool(getattr(exc, "retryable", True)),
                    "reason": f"{type(exc).__name__}: {exc}",
                }
            self._record(
                "main_stage_finished",
                idea_id=node.idea_id,
                attempt=attempt,
                result=last_result,
            )
            if last_result.get("completed") is True:
                return last_result
            if last_result.get("retryable") is False:
                break
        return last_result

    def _mark_promoted(self, node: IdeaNode, result: Mapping[str, Any]) -> tuple[bool, str]:
        node.status = "promoted"
        self.final_idea_id = node.idea_id
        self.final_run = dict(result)
        _atomic_json(self.archive_dir / "selected_final_idea.json", [node.idea])
        return True, "completed"

    def _post_main_reflection(
        self, node: IdeaNode, result: Mapping[str, Any]
    ) -> IdeaReflection | None:
        if self.full_reflector is None:
            return None
        try:
            return self.full_reflector(node, result)
        except Exception as exc:
            self._record(
                "full_scientific_reflection_failed",
                idea_id=node.idea_id,
                error_type=type(exc).__name__,
                error=str(exc),
            )
            # A failed advisory reflection must not block a complete,
            # interpretable experiment or silently trigger mutation.
            return None

    def _post_terminal_review(
        self, node: IdeaNode, result: Mapping[str, Any]
    ) -> ScientificTerminalReview | None:
        """Run the Stage 4 gate, failing open only for provider unavailability.

        A completed analysis must not be stranded because the reviewer API is
        temporarily unavailable.  The fallback is still recorded as a
        structured pass with an explicit limitation, while structural
        scientific failures returned by the reviewer remain mutation gates.
        """
        if self.terminal_reflector is None:
            return None
        try:
            review = self.terminal_reflector(node, result)
            if not isinstance(review, ScientificTerminalReview):
                raise TypeError("terminal reflector returned an invalid review object")
            _atomic_json(
                self.archive_dir
                / "idea_states"
                / node.idea_id
                / "terminal_scientific_review.json",
                asdict(review),
            )
            return review
        except ArtifactContractError:
            # A missing evidence packet is an integration error, not an API
            # outage and not grounds for either a scientific mutation or pass.
            raise
        except Exception as exc:
            self._record(
                "terminal_scientific_review_unavailable",
                idea_id=node.idea_id,
                error_type=type(exc).__name__,
                error=str(exc),
            )
            review = ScientificTerminalReview(
                disposition="pass",
                failure_mode="none",
                scientific_summary=(
                    "Stage 1-4 analysis completed; terminal reviewer was unavailable. "
                    "No structural mutation was inferred automatically."
                ),
                primary_question_answered=False,
                estimand_measurable=True,
                required_mutation=False,
                mutation_rationale="",
                publishable_as_null_or_inconclusive=True,
                limitations_to_report=[
                    "The structured terminal scientific reviewer was unavailable; "
                    "report this as a limitation and inspect the archived evidence."
                ],
                preserve_data_source=True,
            )
            _atomic_json(
                self.archive_dir
                / "idea_states"
                / node.idea_id
                / "terminal_scientific_review.json",
                asdict(review),
            )
            return review

    def _run_writeup_with_retries(
        self, node: IdeaNode, analysis_result: Mapping[str, Any]
    ) -> dict[str, Any]:
        """Generate the manuscript only after a terminal pass."""
        if self.writeup_runner is None:
            return {"completed": True, "status": "writeup_not_requested"}
        last_result: dict[str, Any] = {
            "completed": False,
            "status": "not_started",
            "retryable": True,
            "reason": "writeup did not start",
        }
        attempts_used = 0
        for attempt in range(self.config.max_writeup_retries + 1):
            attempts_used += 1
            self._record("writeup_started", idea_id=node.idea_id, attempt=attempt)
            try:
                last_result = dict(self.writeup_runner(node, analysis_result, attempt))
            except Exception as exc:
                last_result = {
                    "completed": False,
                    "status": "infra_failure",
                    "retryable": bool(getattr(exc, "retryable", True)),
                    "reason": f"{type(exc).__name__}: {exc}",
                }
            self._record(
                "writeup_finished",
                idea_id=node.idea_id,
                attempt=attempt,
                result=last_result,
            )
            if last_result.get("completed") is True:
                return last_result
            if last_result.get("retryable") is False:
                break
        failed_result = {
            **last_result,
            "completed": False,
            "failure_type": "writeup_failure",
            "phase": "writeup",
            "attempts": attempts_used,
            "max_retries": self.config.max_writeup_retries,
        }
        self._record(
            "writeup_retries_exhausted",
            idea_id=node.idea_id,
            attempts=attempts_used,
            max_retries=self.config.max_writeup_retries,
            reason=failed_result.get("reason"),
        )
        return failed_result

    def _run_promoted_lineage(
        self,
        node: IdeaNode,
        *,
        probe: ProbeResult | None,
    ) -> tuple[bool, str]:
        """Run a selected root and any justified post-main-experiment mutation."""
        current = node
        while True:
            # A mutation that invalidates Stage 1 must be evaluated through a
            # fresh Stage 1 main run. If only downstream contract fields
            # changed, the child already carries a resumable parent manager and
            # can proceed directly to the remaining stages.
            mutation = current.scientific_mutation or {}
            if self.main_stage_runner is not None and not (
                mutation and int(mutation.get("invalidate_from_stage") or 1) > 1
            ):
                current.status = "running_main_stage"
                main_result = self._run_main_stage_with_retries(current)
                if main_result.get("completed") is not True:
                    current.status = "main_stage_failed"
                    return False, str(
                        main_result.get("reason") or "main Stage 1 run failed"
                    )
                reflection = self._post_main_reflection(current, main_result)
                if reflection is not None:
                    current.idea_reflection = asdict(reflection)
                    self._record(
                        "main_stage_scientific_reflection",
                        idea_id=current.idea_id,
                        disposition=reflection.disposition,
                        failure_mode=reflection.failure_mode,
                    )
                if (
                    reflection is not None
                    and reflection.disposition == "mutate"
                ):
                    current.status = "mutation_requested"
                    try:
                        child = self._enqueue_mutation(current, reflection, main_result)
                    except Exception as exc:
                        current.status = "mutation_failed"
                        self._record(
                            "scientific_mutation_failed",
                            idea_id=current.idea_id,
                            error_type=type(exc).__name__,
                            error=str(exc),
                        )
                        return False, f"scientific mutation failed: {type(exc).__name__}: {exc}"
                    if child is None:
                        return False, "scientific mutation depth limit reached"
                    self.evaluated_states += 1
                    self._persist()
                    current = child
                    continue
                if reflection is not None and (
                    reflection.disposition == "retire"
                    or reflection.failure_mode == "infeasible"
                ):
                    current.status = "retired_after_main_stage"
                    self._record(
                        "main_stage_scientific_retirement",
                        idea_id=current.idea_id,
                        disposition=reflection.disposition,
                        failure_mode=reflection.failure_mode,
                        reason=reflection.scientific_summary,
                    )
                    return False, reflection.scientific_summary
                # No mutation: preserve the completed Stage 1 manager and
                # continue the exact same lineage at Stage 2.
                current.resume_context = {
                    "resume_manager_path": main_result.get("manager_path"),
                    "reuse_data_bundle": main_result.get("data_bundle_dir"),
                    "resume_from_stage": 2,
                }

            current.status = "running_full_pipeline"
            result = self._run_full_with_retries(current)
            if result.get("completed") is not True:
                current.status = "full_run_failed"
                return False, str(result.get("reason") or "full run failed")

            if self.main_stage_runner is not None or self.terminal_reflector is not None:
                try:
                    terminal_review = self._post_terminal_review(current, result)
                except ArtifactContractError as exc:
                    current.status = "evidence_failed"
                    self._record("terminal_evidence_failed", idea_id=current.idea_id, reason=str(exc))
                    return False, str(exc)
                if terminal_review is not None:
                    current.terminal_scientific_review = asdict(terminal_review)
                    self._record(
                        "stage4_terminal_scientific_review",
                        idea_id=current.idea_id,
                        disposition=terminal_review.disposition,
                        failure_mode=terminal_review.failure_mode,
                        required_mutation=terminal_review.required_mutation,
                    )
                    if terminal_review.disposition == "mutate":
                        current.status = "mutation_requested"
                        mutation_reflection = IdeaReflection(
                            disposition="mutate",
                            failure_mode=terminal_review.failure_mode,
                            scientific_summary=terminal_review.scientific_summary,
                            lessons_learned=terminal_review.limitations_to_report,
                            invariants_to_preserve=[
                                "preserve the observed data source",
                                "preserve the declared unit of inference unless the contract is corrected",
                            ],
                            allowed_changes=["only the fields required to repair the structural failure"],
                            next_idea_rationale=terminal_review.mutation_rationale,
                            null_result_is_publishable=terminal_review.publishable_as_null_or_inconclusive,
                        )
                        current.idea_reflection = asdict(mutation_reflection)
                        try:
                            child = self._enqueue_mutation(
                                current, mutation_reflection, result
                            )
                        except Exception as exc:
                            current.status = "mutation_failed"
                            self._record(
                                "scientific_mutation_failed",
                                idea_id=current.idea_id,
                                error_type=type(exc).__name__,
                                error=str(exc),
                            )
                            return False, f"scientific mutation failed: {type(exc).__name__}: {exc}"
                        if child is None:
                            return False, "scientific mutation depth limit reached"
                        self.evaluated_states += 1
                        self._persist()
                        current = child
                        continue

                writeup_input = dict(result)
                writeup_input["terminal_scientific_review"] = (
                    current.terminal_scientific_review or {}
                )
                writeup_result = self._run_writeup_with_retries(
                    current, writeup_input
                )
                if writeup_result.get("completed") is not True:
                    current.status = "writeup_failed"
                    reason = str(
                        writeup_result.get("reason") or "writeup failed after terminal pass"
                    )
                    final_result = dict(result)
                    final_result["writeup"] = writeup_result
                    self.final_run = final_result
                    self.run_failure = {
                        "failure_type": "writeup_failure",
                        "phase": "writeup",
                        "idea_id": current.idea_id,
                        "root_idea_id": node.idea_id,
                        "reason": reason,
                        "analysis_preserved": True,
                        "writeup": writeup_result,
                    }
                    self._record(
                        "writeup_terminal_failure",
                        idea_id=current.idea_id,
                        root_idea_id=node.idea_id,
                        reason=reason,
                        analysis_preserved=True,
                    )
                    return False, reason
                final_result = dict(result)
                final_result["writeup"] = writeup_result
                return self._mark_promoted(current, final_result)

            # Backwards-compatible mode for callers that only expose a full
            # runner: reflection still happens after the completed main/full
            # result, never after the probe.
            reflection = self._post_main_reflection(current, result)
            if reflection is None:
                return self._mark_promoted(current, result)

            current.idea_reflection = asdict(reflection)
            self._record(
                "full_scientific_reflection",
                idea_id=current.idea_id,
                disposition=reflection.disposition,
                failure_mode=reflection.failure_mode,
            )
            if reflection.disposition != "mutate":
                return self._mark_promoted(current, result)

            current.status = "mutation_requested"
            try:
                child = self._enqueue_mutation(current, reflection, result)
            except Exception as exc:
                current.status = "mutation_failed"
                self._record(
                    "scientific_mutation_failed",
                    idea_id=current.idea_id,
                    error_type=type(exc).__name__,
                    error=str(exc),
                )
                return False, f"scientific mutation failed: {type(exc).__name__}: {exc}"
            if child is None:
                return False, "scientific mutation depth limit reached"
            self.evaluated_states += 1
            self._persist()
            current = child

    def run(self) -> dict[str, Any]:
        self.archive_dir.mkdir(parents=True, exist_ok=True)
        _atomic_json(self.archive_dir / "candidate_pool.json", self.candidates)
        roots = self._make_roots()
        reflected: list[tuple[IdeaNode, ProbeResult]] = []
        for node in roots:
            probe = self._reused_probe(node) or self._run_usable_probe(node)
            self.evaluated_states += 1
            self._persist()
            if probe is None or not probe.usable:
                if node.status not in {"deterministic_probe_failure", "runtime_failed"}:
                    node.status = "probe_failed"
                self._record(
                    "probe_excluded_from_root_selection",
                    idea_id=node.idea_id,
                    reason=probe.reason if probe else "probe unavailable",
                )
                continue
            self._reflect_probe(node, probe)
            if (node.idea_reflection or {}).get("failure_mode") == "infeasible":
                node.status = "retired_after_infeasible_probe"
                self._record(
                    "probe_infeasible_root_retired",
                    idea_id=node.idea_id,
                    reason=(node.idea_reflection or {}).get("scientific_summary", ""),
                )
                continue
            reflected.append((node, probe))

        if not reflected:
            self._record("search_exhausted", evaluated_idea_states=self.evaluated_states)
            return {
                "status": "controlled_failure",
                "reason": "no scientifically feasible root completed an anomaly-free probe",
                "failed_promotions": [],
                "evaluated_idea_states": self.evaluated_states,
                "full_run": self.final_run,
                "lineage_path": str(self.lineage_path),
            }

        promotion_order = self._select_promoted_order(reflected)
        probes_by_id = {node.idea_id: probe for node, probe in reflected}
        for node in promotion_order[1:]:
            node.status = "retired_after_probe_selection"
            self._record(
                "root_retired_after_probe_selection",
                idea_id=node.idea_id,
                selected_idea_id=promotion_order[0].idea_id,
            )

        failed_promotions: list[str] = []
        for position, node in enumerate(promotion_order):
            self.run_failure = None
            if position > 0:
                node.status = "fallback_promoted"
                self._record(
                    "fallback_root_promoted",
                    idea_id=node.idea_id,
                    fallback_rank=position + 1,
                )
            success, reason = self._run_promoted_lineage(
                node, probe=probes_by_id[node.idea_id]
            )
            if success:
                return {
                    "status": "completed",
                    "final_idea_id": self.final_idea_id,
                    "evaluated_idea_states": self.evaluated_states,
                    "full_run": self.final_run,
                    "lineage_path": str(self.lineage_path),
                }
            failed_promotions.append(node.idea_id)
            if (self.run_failure or {}).get("failure_type") == "writeup_failure":
                failure = dict(self.run_failure or {})
                self._record(
                    "search_terminated_after_writeup_failure",
                    idea_id=failure.get("idea_id"),
                    root_idea_id=node.idea_id,
                    reason=reason,
                    remaining_fallbacks=len(promotion_order) - position - 1,
                )
                return {
                    "status": "controlled_failure",
                    "failure_type": "writeup_failure",
                    "phase": "writeup",
                    "reason": reason,
                    "failed_idea_id": failure.get("idea_id"),
                    "failed_promotions": failed_promotions,
                    "analysis_preserved": True,
                    "evaluated_idea_states": self.evaluated_states,
                    "full_run": self.final_run,
                    "lineage_path": str(self.lineage_path),
                }
            self._record(
                "promoted_root_failed_before_fallback",
                idea_id=node.idea_id,
                reason=reason,
                remaining_fallbacks=len(promotion_order) - position - 1,
            )

        self._record("search_exhausted", evaluated_idea_states=self.evaluated_states)
        return {
            "status": "controlled_failure",
            "reason": (
                "all probe-ranked roots failed their complete pipeline or mutation"
                if failed_promotions
                else "no idea was promoted within the declared idea-state budget"
            ),
            "failed_promotions": failed_promotions,
            "evaluated_idea_states": self.evaluated_states,
            "full_run": self.final_run,
            "lineage_path": str(self.lineage_path),
        }


_ROOT_SELECTION_SPEC = FunctionSpec(
    name="select_root_ideas",
    description="Select diverse, important, feasible root ideas before experiments.",
    json_schema={
        "type": "object",
        "properties": {
            "selected": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "candidate_index": {"type": "integer", "minimum": 0},
                        "rationale": {"type": "string", "minLength": 1},
                    },
                    "required": ["candidate_index", "rationale"],
                    "additionalProperties": False,
                },
            },
            "diversity_summary": {"type": "string", "minLength": 1},
        },
        "required": ["selected", "diversity_summary"],
        "additionalProperties": False,
    },
)


_PROMOTED_ROOT_SELECTION_SPEC = FunctionSpec(
    name="select_promoted_root_after_probes",
    description=(
        "Rank probe-reflected roots for a complete experiment. Select based on "
        "executability, identifiable estimand, and scientific information value; "
        "never optimize for a positive p-value or effect size. Return a complete "
        "fallback order."
    ),
    json_schema={
        "type": "object",
        "properties": {
            "ranked": {
                "type": "array",
                "minItems": 1,
                "items": {
                    "type": "object",
                    "properties": {
                        "idea_id": {"type": "string", "minLength": 1},
                        "rationale": {"type": "string", "minLength": 1},
                    },
                    "required": ["idea_id", "rationale"],
                    "additionalProperties": False,
                },
            },
            "selection_summary": {"type": "string", "minLength": 1},
        },
        "required": ["ranked", "selection_summary"],
        "additionalProperties": False,
    },
)


_IDEA_REFLECTION_SPEC = FunctionSpec(
    name="reflect_on_idea_probe",
    description=(
        "Classify an idea probe and request a result-guided scientific mutation "
        "only when the scientific result justifies one."
    ),
    json_schema={
        "type": "object",
        "properties": {
            "disposition": {
                "type": "string",
                "enum": ["reflect", "retry", "promote", "mutate", "retire"],
            },
            "failure_mode": {
                "type": "string",
                "enum": [
                    "none",
                    "implementation",
                    "infeasible",
                    "uninformative",
                    "falsified",
                ],
            },
            "scientific_summary": {"type": "string", "minLength": 1},
            "lessons_learned": {"type": "array", "items": {"type": "string"}},
            "invariants_to_preserve": {"type": "array", "items": {"type": "string"}},
            "allowed_changes": {"type": "array", "items": {"type": "string"}},
            "next_idea_rationale": {"type": "string"},
            "null_result_is_publishable": {"type": "boolean"},
        },
        "required": [
            "disposition",
            "failure_mode",
            "scientific_summary",
            "lessons_learned",
            "invariants_to_preserve",
            "allowed_changes",
            "next_idea_rationale",
            "null_result_is_publishable",
        ],
        "additionalProperties": False,
    },
)


_SCIENTIFIC_TERMINAL_REVIEW_SPEC = FunctionSpec(
    name="FinalizeStage4ScientificReview",
    description=(
        "Perform a structured scientific terminal review after Stage 4 and before "
        "any citations, manuscript, or PDF are generated. Pass honest positive, "
        "null, negative, inconclusive, and underpowered results; request mutation "
        "only for a structural failure of the declared estimand or data contract."
    ),
    json_schema={
        "type": "object",
        "properties": {
            "disposition": {"type": "string", "enum": ["pass", "mutate"]},
            "failure_mode": {
                "type": "string",
                "enum": [
                    "none",
                    "estimand_mismatch",
                    "unidentifiable",
                    "falsified_design",
                    "implementation_contract",
                ],
            },
            "scientific_summary": {"type": "string", "minLength": 1},
            "primary_question_answered": {"type": "boolean"},
            "estimand_measurable": {"type": "boolean"},
            "required_mutation": {"type": "boolean"},
            "mutation_rationale": {"type": "string"},
            "publishable_as_null_or_inconclusive": {"type": "boolean"},
            "limitations_to_report": {
                "type": "array",
                "items": {"type": "string"},
            },
            "preserve_data_source": {"type": "boolean"},
        },
        "required": [
            "disposition",
            "failure_mode",
            "scientific_summary",
            "primary_question_answered",
            "estimand_measurable",
            "required_mutation",
            "mutation_rationale",
            "publishable_as_null_or_inconclusive",
            "limitations_to_report",
            "preserve_data_source",
        ],
        "additionalProperties": False,
    },
)


_MUTATION_TOP_LEVEL_FIELDS = (
    "Name",
    "Title",
    "Short Hypothesis",
    "Related Work",
    "Abstract",
    "Experiments",
    "Risk Factors and Limitations",
)

_MUTATION_SNAPSHOT_CONTRACT_FIELDS = (
    "research_question",
    "hypothesis",
    "unit_of_inference",
    "target_population",
    "data_source_constraints",
    "primary_estimand",
    "primary_metric",
    "full_data_decision_rule",
    "resampling_validation_rule",
    "covariates_and_exposures",
    "data_feasibility_checks",
    "falsification_tests",
    "success_criteria",
    "failure_criteria",
    "comparison_groups",
    "multiplicity_control",
    "required_raw_records",
    "assumptions",
    "evidence_basis",
)


_IDEA_MUTATION_PATCH_SPEC = FunctionSpec(
    name="FinalizeIdeaMutation",
    description=(
        "Return a structured scientific mutation patch. Omitted fields are preserved "
        "from the parent idea; do not rewrite or return the complete idea."
    ),
    json_schema={
        "type": "object",
        "properties": {
            "patch": {
                "type": "object",
                "properties": {
                    "top_level_updates": {
                        "type": "object",
                        "properties": {
                            field: {"type": "string"}
                            for field in _MUTATION_TOP_LEVEL_FIELDS
                        },
                        "additionalProperties": False,
                    },
                    "research_contract_updates": {
                        "type": "object",
                        "additionalProperties": True,
                    },
                    "changed_fields": {
                        "type": "array",
                        "items": {"type": "string", "minLength": 1},
                        "minItems": 1,
                    },
                    "rationale": {"type": "string", "minLength": 1},
                },
                "required": ["rationale"],
                "additionalProperties": False,
            }
        },
        "required": ["patch"],
        "additionalProperties": False,
    },
)


def _mutation_parent_snapshot(idea: Mapping[str, Any]) -> dict[str, Any]:
    """Expose only fields needed to author a patch, not the full serialized idea."""
    contract = idea.get("Research Contract") or {}
    snapshot: dict[str, Any] = {
        field: idea.get(field)
        for field in (
            "Name",
            "Title",
            "Short Hypothesis",
            "Related Work",
            "Abstract",
            "Experiments",
            "Risk Factors and Limitations",
        )
    }
    snapshot["Research Contract"] = {
        field: contract.get(field) for field in _MUTATION_SNAPSHOT_CONTRACT_FIELDS
    }
    snapshot["unshown_contract_fields"] = sorted(
        set(contract) - set(_MUTATION_SNAPSHOT_CONTRACT_FIELDS)
    )
    return snapshot


def _recursive_mapping_update(
    target: dict[str, Any], updates: Mapping[str, Any]
) -> None:
    """Merge mapping-valued patches without deleting omitted sibling fields."""
    for field_name, value in updates.items():
        current = target.get(field_name)
        if isinstance(current, dict) and isinstance(value, Mapping):
            _recursive_mapping_update(current, value)
        else:
            target[field_name] = copy.deepcopy(value)


def _merge_mutation_patch(
    parent_idea: Mapping[str, Any],
    patch_result: Mapping[str, Any],
    *,
    original_topic: str = "",
) -> dict[str, Any]:
    """Apply a model patch while preserving all omitted parent fields."""
    patch = patch_result.get("patch") if isinstance(patch_result, Mapping) else None
    if not isinstance(patch, Mapping):
        raise ValueError("mutation response must contain a patch object")

    child = copy.deepcopy(dict(parent_idea))
    top_updates = patch.get("top_level_updates") or {}
    if not isinstance(top_updates, Mapping):
        raise ValueError("patch.top_level_updates must be an object")
    unknown_top = set(top_updates) - set(_MUTATION_TOP_LEVEL_FIELDS)
    if unknown_top:
        raise ValueError(
            "mutation attempted to update unsupported top-level fields: "
            + ", ".join(sorted(unknown_top))
        )
    for field_name, value in top_updates.items():
        child[field_name] = value

    contract = child.get("Research Contract")
    if not isinstance(contract, dict):
        raise ValueError("parent idea has no valid Research Contract")
    contract_updates = patch.get("research_contract_updates") or {}
    if not isinstance(contract_updates, Mapping):
        raise ValueError("patch.research_contract_updates must be an object")
    data_updates = contract_updates.get("data_source_constraints")
    if data_updates is not None:
        if not isinstance(data_updates, Mapping):
            raise ValueError(
                "patch.research_contract_updates.data_source_constraints must be an object"
            )
        parent_data = contract.get("data_source_constraints") or {}
        changed_immutable = sorted(
            field_name
            for field_name in _IMMUTABLE_DATA_SOURCE_FIELDS
            if field_name in data_updates
            and data_updates[field_name] != parent_data.get(field_name)
        )
        if changed_immutable:
            raise ValueError(
                "mutation cannot change immutable data-source fields: "
                + ", ".join(changed_immutable)
            )
    unknown_contract = set(contract_updates) - set(contract)
    if unknown_contract:
        raise ValueError(
            "mutation attempted to add unsupported Research Contract fields: "
            + ", ".join(sorted(unknown_contract))
        )
    _recursive_mapping_update(contract, contract_updates)

    validate_research_contract(child)
    if original_topic:
        validate_topic_data_paths(
            child,
            original_topic,
            enforce_native_tool_plan=False,
        )

    if child == dict(parent_idea):
        raise ValueError("mutation patch produced no changes")
    return child


class NativeIdeaReasoner:
    """Provider-native structured selection and idea reflection."""

    def __init__(
        self, model: str, dataset_card: Mapping[str, Any] | None = None
    ) -> None:
        self.model = model
        self.dataset_card = copy.deepcopy(dict(dataset_card or {}))

    def select_roots(
        self, candidates: Sequence[dict[str, Any]], root_count: int
    ) -> dict[str, Any]:
        compact = [
            {
                "candidate_index": index,
                "Name": idea.get("Name"),
                "Title": idea.get("Title"),
                "Short Hypothesis": idea.get("Short Hypothesis"),
                "research_question": (idea.get("Research Contract") or {}).get(
                    "research_question"
                ),
                "primary_data": ((idea.get("Research Contract") or {}).get(
                    "data_source_constraints"
                ) or {}).get("primary_data"),
                "primary_estimand": (idea.get("Research Contract") or {}).get(
                    "primary_estimand"
                ),
                "unit_of_inference": (idea.get("Research Contract") or {}).get(
                    "unit_of_inference"
                ),
                "related_work": idea.get("Related Work"),
            }
            for index, idea in enumerate(candidates)
        ]
        result = backend.query(
            system_message=(
                "You select research directions before any experimental result exists. "
                "Rank by scientific importance, novelty, real-data feasibility, and "
                "pairwise diversity. Never invent or assume experimental outcomes."
            ),
            user_message=(
                f"Select exactly {root_count} distinct roots from this complete candidate "
                "pool using the same validated dataset interpretation supplied during "
                "candidate generation.\n\nDATASET CARD:\n"
                + json.dumps(self.dataset_card, ensure_ascii=False)
                + "\n\nCANDIDATE POOL:\n"
                + json.dumps(compact, ensure_ascii=False)
            ),
            model=self.model,
            temperature=0.2,
            max_tokens=4096,
            func_spec=_ROOT_SELECTION_SPEC,
        )
        selected = [item["candidate_index"] for item in result["selected"]]
        if len(selected) != root_count:
            raise ValueError(
                f"root selector returned {len(selected)} ideas; expected {root_count}"
            )
        return {"indices": selected, "details": result}

    def reflect(self, node: IdeaNode, probe: ProbeResult) -> IdeaReflection:
        result = backend.query(
            system_message=(
                "You perform scientific reflection after a bounded exploratory probe. "
                "This reflection is advisory evidence for a later comparison of all "
                "root ideas. A probe must never select, mutate, or retire its own idea. "
                "Return disposition=reflect for a completed probe. Use disposition=retry "
                "only when the probe output itself is an execution/API anomaly that "
                "requires repeating the identical contract. Do not use p-values, metric "
                "magnitude, underpowered confidence intervals, or a positive story as "
                "a reason for mutation or retirement. Preserve real observed data and "
                "forbid synthetic patients, cells, clonotypes, outcomes, or effects."
            ),
            user_message=(
                "IDEA:\n"
                + json.dumps(node.idea, ensure_ascii=False)
                + "\n\nPROBE RECORD:\n"
                + json.dumps(asdict(probe), ensure_ascii=False)
            ),
            model=self.model,
            temperature=0.2,
            max_tokens=4096,
            func_spec=_IDEA_REFLECTION_SPEC,
        )
        reflection = IdeaReflection(**result)
        if reflection.failure_mode == "implementation":
            reflection.disposition = "retry"
        elif reflection.disposition in {"promote", "mutate", "retire"}:
            # Old providers may still emit the pre-barrier enum.  The probe
            # controller treats the result as reflection-only regardless, and
            # this normalization makes the archive explicit.
            reflection.disposition = "reflect"
        return reflection

    def select_promoted_root(
        self, records: Sequence[Mapping[str, Any]]
    ) -> dict[str, Any]:
        result = backend.query(
            system_message=(
                "You select exactly one root idea for the complete research pipeline "
                "after every available root has completed its bounded probe and "
                "scientific reflection. Rank all supplied ideas in fallback order. "
                "Choose the idea most likely to execute and yield interpretable "
                "evidence, not the idea with the largest preliminary effect or best "
                "p-value. A null or inconclusive probe is not a failure. The other roots "
                "are retained as fallbacks if the promoted root's complete run has an "
                "engineering or structural failure."
            ),
            user_message=(
                "PROBE-REFLECTED ROOTS:\n"
                + json.dumps(list(records), ensure_ascii=False)
            ),
            model=self.model,
            temperature=0.2,
            max_tokens=4096,
            func_spec=_PROMOTED_ROOT_SELECTION_SPEC,
        )
        ranked = result.get("ranked") or []
        return {
            "order": [item["idea_id"] for item in ranked],
            "details": result,
        }

    def reflect_full(
        self, node: IdeaNode, full_run: Mapping[str, Any]
    ) -> IdeaReflection:
        """Assess the completed main experiment before allowing mutation."""
        result = backend.query(
            system_message=(
                "You perform post-main-experiment scientific reflection for one "
                "already promoted idea. A completed, interpretable positive, null, "
                "negative, borderline, or underpowered result is publishable evidence "
                "and must return disposition=reflect. Request disposition=mutate only "
                "for a structural scientific problem: the prespecified estimand was "
                "not measurable, the data contract made the question unidentifiable, "
                "or a principled falsification invalidated the design. Do not mutate to "
                "chase significance, improve a p-value, rescue a weak effect, or make a "
                "better paper. Return disposition=retire only when such a structural "
                "problem cannot be repaired within the same topic and observed data "
                "sources. A mutation stays within the same topic and preserves those "
                "observed data sources."
            ),
            user_message=(
                "IDEA:\n"
                + json.dumps(node.idea, ensure_ascii=False)
                + "\n\nPROBE REFLECTION:\n"
                + json.dumps(node.idea_reflection or {}, ensure_ascii=False)
                + "\n\nCOMPLETED MAIN/FULL RUN:\n"
                + json.dumps(dict(full_run), ensure_ascii=False, default=str)
            ),
            model=self.model,
            temperature=0.2,
            max_tokens=4096,
            func_spec=_IDEA_REFLECTION_SPEC,
        )
        reflection = IdeaReflection(**result)
        if reflection.disposition not in {"mutate", "retire"}:
            reflection.disposition = "reflect"
        return reflection

    def review_terminal(
        self, node: IdeaNode, full_run: Mapping[str, Any]
    ) -> ScientificTerminalReview:
        """Review the completed Stage 1-4 evidence before manuscript writing."""
        contract = node.idea.get("Research Contract") or {}
        compact_idea = {
            "Name": node.idea.get("Name"),
            "Title": node.idea.get("Title"),
            "Short Hypothesis": node.idea.get("Short Hypothesis"),
            "Research Contract": {
                key: contract.get(key)
                for key in (
                    "research_question",
                    "hypothesis",
                    "unit_of_inference",
                    "target_population",
                    "comparison_groups",
                    "primary_estimand",
                    "primary_metric",
                    "full_data_decision_rule",
                    "resampling_validation_rule",
                    "falsification_tests",
                )
            },
        }
        if not full_run.get("summary"):
            raise ArtifactContractError("terminal review requires the completed analysis evidence")
        summary_text = json.dumps(
            full_run.get("summary") or {}, ensure_ascii=False, default=str
        )
        # The terminal reviewer needs the primary evidence and stage status,
        # not an unbounded replay of every node narrative.  Keep the prompt
        # bounded while preserving a machine-readable archive on disk.
        # The unified evidence reader already bounds each stage separately.
        # Prefix truncation here would hide later-stage results again.
        evidence = {
            "status": full_run.get("status"),
            "reason": full_run.get("reason"),
            "idea_dir": full_run.get("idea_dir"),
            "manifest": full_run.get("manifest") or {},
            "summary": summary_text,
            "analysis_only": full_run.get("analysis_only", False),
        }
        result = backend.query(
            system_message=(
                "You are the structured scientific terminal reviewer. This review "
                "runs after Stage 4 sensitivity/validation and before citations or "
                "manuscript generation. Decide only whether the declared primary "
                "question and prespecified estimand remain identifiable and honestly "
                "reportable from the observed data. Do not judge novelty, venue fit, "
                "writing quality, number of figures, citation count, or whether the "
                "result is exciting. A result is allowed to be positive, negative, "
                "null, inconclusive, underpowered, small-effect, borderline, or to "
                "disagree across sensitivity analyses. These cases MUST return "
                "disposition=pass and can be written as a null/inconclusive paper "
                "with limitations. A reviewer Reject, a p-value above 0.05, a wide "
                "CI, low novelty, missing optional analysis, or an unexpected result "
                "is never by itself a mutation reason.\n\n"
                "Return disposition=mutate only for a structural case that prevents "
                "the original primary question from being answered: (1) estimand "
                "mismatch, where the endpoint actually measures a different question "
                "or a definition-critical component of the prespecified program was "
                "removed outside its declared tolerance; (2) unidentifiable question, "
                "where the required comparison group, outcome, unit of inference, or "
                "key variable is absent or labels do not match the contract; (3) "
                "principled falsification, where a required falsification test with "
                "adequate information directly invalidates the design, rather than "
                "merely being underpowered; or (4) implementation_contract, where "
                "the executed analysis used the wrong data, unit, outcome, or "
                "prespecified definition. Mutation is for repairing that structural "
                "failure, not for chasing significance. Preserve the observed data "
                "source and set preserve_data_source=true. If the question can be "
                "answered as support, non-support, or inability to determine, pass it."
            ),
            user_message=(
                "IDEA AND FROZEN CONTRACT:\n"
                + json.dumps(compact_idea, ensure_ascii=False, default=str)
                + "\n\nCOMPLETED STAGE 1-4 ANALYSIS RECORD:\n"
                + json.dumps(evidence, ensure_ascii=False, default=str)
            ),
            model=self.model,
            temperature=0.1,
            max_tokens=4096,
            func_spec=_SCIENTIFIC_TERMINAL_REVIEW_SPEC,
        )
        review = ScientificTerminalReview(**result)
        structural_modes = {
            "estimand_mismatch",
            "unidentifiable",
            "falsified_design",
            "implementation_contract",
        }
        if (
            review.disposition == "pass"
            and review.required_mutation
            and review.failure_mode in structural_modes
            and review.preserve_data_source
        ):
            review.disposition = "mutate"
        # Do not allow an inconsistent provider response to turn an ordinary
        # null or underpowered result into a mutation.
        if review.disposition == "mutate" and (
            not review.required_mutation
            or review.failure_mode not in structural_modes
            or not review.preserve_data_source
        ):
            review = ScientificTerminalReview(
                disposition="pass",
                failure_mode="none",
                scientific_summary=(
                    review.scientific_summary
                    + " Provider mutation flags were inconsistent with the terminal-gate contract; "
                    "the result is retained for honest reporting."
                ),
                primary_question_answered=review.primary_question_answered,
                estimand_measurable=review.estimand_measurable,
                required_mutation=False,
                mutation_rationale="",
                publishable_as_null_or_inconclusive=True,
                limitations_to_report=review.limitations_to_report,
                preserve_data_source=True,
            )
        return review


class SubprocessPipelineRunner:
    """Run probe and full modes through the existing autonomous launcher."""

    def __init__(
        self,
        *,
        project_root: str | Path,
        archive_dir: str | Path,
        model: str,
        probe_stage1_iters: int = 4,
        writeup_type: Literal["normal", "icbinb"] = "icbinb",
        required_native_tools: Sequence[str] = (),
        defer_writeup: bool = False,
        data_card_path: str | Path | None = None,
    ) -> None:
        if writeup_type not in ("normal", "icbinb"):
            raise ValueError(f"unsupported writeup type: {writeup_type}")
        self.project_root = Path(project_root).resolve()
        self.archive_dir = Path(archive_dir).resolve()
        self.model = model
        self.probe_stage1_iters = max(1, int(probe_stage1_iters))
        self.writeup_type = writeup_type
        self.required_native_tools = tuple(
            dict.fromkeys(str(name).strip() for name in required_native_tools if str(name).strip())
        )
        self.defer_writeup = bool(defer_writeup)
        self.data_card_path = (
            Path(data_card_path).expanduser().resolve()
            if data_card_path is not None
            else None
        )
        if self.data_card_path is not None and not self.data_card_path.is_file():
            raise FileNotFoundError(self.data_card_path)

    def native_tool_cache_dir(self, node: IdeaNode) -> Path:
        """Share fitted artifacts only across identical declared tool plans.

        A tool name alone is not a cache key: separate candidates can request
        different features, batch keys, seeds, or latent dimensions. This hashes
        configuration only, not the biological data files.
        """
        contract = node.idea.get("Research Contract") or {}
        source = contract.get("data_source_constraints") or {}
        plan = source.get("required_native_tool_calls") or []
        identity = {
            "tools": list(self.required_native_tools),
            "calls": plan,
            "sources": source.get("primary_data_paths"),
        }
        if not plan:
            # Legacy free-form calls cannot be proven equivalent across ideas.
            identity["idea_id"] = node.idea_id
        signature = hashlib.sha256(
            json.dumps(identity, sort_keys=True, ensure_ascii=True).encode("utf-8")
        ).hexdigest()[:24]
        return (self.archive_dir / "native_tool_cache" / signature).resolve()

    def _environment(self, node: IdeaNode | None = None) -> dict[str, str]:
        environment = os.environ.copy()
        if self.data_card_path is not None:
            environment["AI_SCIENTIST_DATA_CARD_PATH"] = str(self.data_card_path)
        visible = environment.get("CUDA_VISIBLE_DEVICES")
        if visible:
            devices = [part.strip() for part in visible.split(",") if part.strip()]
            environment["CUDA_VISIBLE_DEVICES"] = ",".join(devices[:2])
        else:
            try:
                result = subprocess.run(
                    ["nvidia-smi", "--query-gpu=index", "--format=csv,noheader,nounits"],
                    capture_output=True,
                    text=True,
                    check=True,
                    timeout=5,
                )
                devices = [line.strip() for line in result.stdout.splitlines() if line.strip()]
                if devices:
                    environment["CUDA_VISIBLE_DEVICES"] = ",".join(devices[:2])
            except (FileNotFoundError, OSError, subprocess.SubprocessError):
                pass
        if self.required_native_tools and node is not None:
            environment["AI_SCIENTIST_REQUIRED_NATIVE_TOOLS"] = ",".join(
                self.required_native_tools
            )
            cache_dir = self.native_tool_cache_dir(node)
            environment["AI_SCIENTIST_NATIVE_TOOL_CACHE_DIR"] = str(cache_dir)
            environment["AI_SCIENTIST_ARTIFACT_CATALOG"] = str(
                cache_dir / "artifact_catalog.json"
            )
        return environment

    def _run(
        self,
        node: IdeaNode,
        *,
        mode: Literal["probe", "stage1", "full"],
        attempt: int = 0,
    ) -> tuple[subprocess.CompletedProcess[str], dict[str, Any], Path]:
        state_dir = self.archive_dir / "idea_states" / node.idea_id
        state_dir.mkdir(parents=True, exist_ok=True)
        idea_path = state_dir / "idea.json"
        _atomic_json(idea_path, [node.idea])
        manifest_path = state_dir / f"{mode}_attempt_{attempt}_manifest.json"
        command = [
            sys.executable,
            str(self.project_root / "launch_scientist_bfts.py"),
            "--load_ideas",
            str(idea_path),
            "--idea_idx",
            "0",
            "--attempt_id",
            str(attempt),
            "--run-manifest",
            str(manifest_path),
            "--model_writeup",
            self.model,
            "--model_writeup_small",
            self.model,
            "--model_citation",
            self.model,
            "--model_review",
            self.model,
            "--model_agg_plots",
            self.model,
            # The launcher has its own per-role defaults.  Pass the unified
            # model explicitly so code, feedback, reflection, memory, summary,
            # and node-selection agents cannot fall back to Claude.
            "--model-agent",
            self.model,
        ]
        interrupted = (node.resume_context or {}).get("interrupted_checkpoint")
        if interrupted and mode in ("stage1", "full"):
            context = node.resume_context
            command.extend([
                "--resume-checkpoint", str(interrupted),
                "--resume-from-stage", str(int(context["resume_from_stage"])),
                "--resume-in-place",
                "--reuse-data-bundle", str(context["reuse_data_bundle"]),
            ])
        if mode == "probe":
            command.extend(
                [
                    "--probe-only",
                    "--probe-stage1-iters",
                    str(self.probe_stage1_iters),
                ]
            )
        elif mode == "stage1":
            command.append("--stage1-only")
        else:
            command.extend(["--writeup-type", self.writeup_type])
            if self.defer_writeup:
                # Stage 4 analysis is completed in this subprocess.  Citations,
                # writing, and PDF creation happen only after the controller's
                # structured terminal scientific review returns pass.
                command.extend(["--skip-writeup", "--skip-review"])
            mutation = node.scientific_mutation or {}
            restart_stage = int(mutation.get("invalidate_from_stage") or 1)
            resume_context = node.resume_context or {}
            if interrupted:
                pass
            elif restart_stage > 1:
                manager_value = mutation.get("resume_manager_path")
                bundle_value = mutation.get("reuse_data_bundle")
                if not manager_value or not bundle_value:
                    raise ResumeStateError(
                        "scientific mutation is missing its resume manager or data bundle"
                    )
                manager_path = Path(str(manager_value))
                bundle_path = Path(str(bundle_value))
                if not manager_path.is_file():
                    raise ResumeStateError(
                        f"scientific mutation resume manager is missing: {manager_path}"
                    )
                if not bundle_path.is_dir():
                    raise ResumeStateError(
                        f"scientific mutation data bundle is missing: {bundle_path}"
                    )
                command.extend(
                    [
                        "--resume-manager",
                        str(manager_path.resolve()),
                        "--resume-from-stage",
                        str(restart_stage),
                        "--reuse-data-bundle",
                        str(bundle_path.resolve()),
                    ]
                )
            elif resume_context.get("resume_from_stage"):
                manager_value = resume_context.get("resume_manager_path")
                bundle_value = resume_context.get("reuse_data_bundle")
                if manager_value and bundle_value:
                    manager_path = Path(str(manager_value)).expanduser().resolve()
                    bundle_path = Path(str(bundle_value)).expanduser().resolve()
                    if manager_path.is_file() and bundle_path.is_dir():
                        command.extend(
                            [
                                "--resume-manager",
                                str(manager_path),
                                "--resume-from-stage",
                                str(int(resume_context.get("resume_from_stage"))),
                                "--reuse-data-bundle",
                                str(bundle_path),
                            ]
                        )
        completed = subprocess.run(
            command,
            cwd=self.project_root,
            env=self._environment(node),
            text=True,
            check=False,
        )
        manifest = (
            json.loads(manifest_path.read_text(encoding="utf-8"))
            if manifest_path.is_file()
            else {}
        )
        return completed, manifest, manifest_path

    def run_probe(self, node: IdeaNode, attempt: int) -> ProbeResult:
        completed, manifest, _ = self._run(node, mode="probe", attempt=attempt)
        summary_path = manifest.get("probe_summary")
        summary = {}
        if summary_path and Path(summary_path).is_file():
            summary = json.loads(Path(summary_path).read_text(encoding="utf-8"))
        reflection = summary.get("scientific_reflection") or {}
        anomalies = list(reflection.get("blocking_anomalies") or [])
        if completed.returncode != 0:
            anomalies.append(f"probe subprocess exited with code {completed.returncode}")
        if manifest.get("status") not in ("succeeded", "terminal_result"):
            anomalies.append(
                "probe pipeline did not reach a successful terminal state: "
                + str(manifest.get("status", "missing manifest status"))
            )
        if summary.get("status") != "completed":
            anomalies.append(
                "probe did not produce a completed experiment summary: "
                + str(summary.get("reason", "summary missing"))
            )
        return ProbeResult(
            completed=completed.returncode == 0 and bool(summary),
            manifest=manifest,
            summary=summary,
            blocking_anomalies=list(dict.fromkeys(anomalies)),
            reason=str(manifest.get("reason", "")),
            retryable=bool(manifest.get("retryable", True)),
        )

    def run_main_stage(self, node: IdeaNode, attempt: int = 0) -> dict[str, Any]:
        completed, manifest, manifest_path = self._run(
            node, mode="stage1", attempt=attempt
        )
        summary_path = manifest.get("main_stage_summary")
        summary = {}
        if summary_path and Path(summary_path).is_file():
            summary = json.loads(Path(summary_path).read_text(encoding="utf-8"))
        details = manifest.get("details") or {}
        manager_path = details.get("manager_path")
        data_bundle_dir = details.get("data_bundle_dir")
        if not manager_path:
            manager_candidate = Path(manifest.get("idea_dir", "")) / "logs" / "0-run" / "manager.pkl"
            manager_path = str(manager_candidate) if manager_candidate.is_file() else None
        return {
            "returncode": completed.returncode,
            "manifest_path": str(manifest_path),
            "manifest": manifest,
            "completed": (
                completed.returncode == 0
                and manifest.get("status") in ("succeeded", "terminal_result")
                and manifest.get("mode") == "stage1"
                and bool(summary)
            ),
            "retryable": bool(manifest.get("retryable", True)),
            "reason": str(manifest.get("reason", "")),
            "summary": summary,
            "manager_path": manager_path,
            "data_bundle_dir": data_bundle_dir or summary.get("data_bundle_dir"),
        }

    def run_full(self, node: IdeaNode, attempt: int = 0) -> dict[str, Any]:
        completed, manifest, manifest_path = self._run(
            node, mode="full", attempt=attempt
        )
        paper_pdf = manifest.get("paper_pdf")
        pdf_exists = bool(
            paper_pdf
            and Path(paper_pdf).is_file()
            and Path(paper_pdf).stat().st_size > 0
        )
        succeeded = (
            completed.returncode == 0
            and manifest.get("status") in ("succeeded", "terminal_result")
            and manifest.get("mode") == "full"
            and (
                self.defer_writeup
                or (
                    manifest.get("writeup_type") == self.writeup_type
                    and pdf_exists
                )
            )
        )
        idea_dir_value = manifest.get("idea_dir")
        idea_dir = Path(idea_dir_value).resolve() if idea_dir_value else None
        analysis_summary: dict[str, Any] = {}
        evidence_error = None
        if idea_dir is not None:
            summary_candidates = [
                idea_dir / "manuscript_evidence.json",
                idea_dir / "logs" / "0-run" / "manuscript_evidence.json",
                idea_dir / "logs" / "0-run" / "research_summary.json",
                idea_dir / "research_summary.json",
            ]
            for summary_path in summary_candidates:
                if summary_path.is_file():
                    try:
                        payload = json.loads(summary_path.read_text(encoding="utf-8"))
                        if isinstance(payload, Mapping):
                            if summary_path.name == "manuscript_evidence.json":
                                if not payload.get("selected_stages"):
                                    raise ValueError("unified evidence has no selected stages")
                                analysis_summary = terminal_evidence_summary(dict(payload), summary_path)
                            else:
                                analysis_summary = dict(payload)
                    except (OSError, ValueError) as exc:
                        evidence_error = f"cannot read analysis evidence {summary_path}: {exc}"
                        analysis_summary = {}
                        if summary_path.name == "manuscript_evidence.json":
                            break
                    if analysis_summary:
                        break
        manager_candidates = []
        if idea_dir is not None:
            manager_candidates.append(idea_dir / "logs" / "0-run" / "manager.pkl")
        manager_path = next(
            (str(path) for path in manager_candidates if path.is_file()), None
        )
        bundle_candidates = []
        if idea_dir is not None:
            bundle_candidates.extend(
                [
                    idea_dir / "logs" / "0-run" / "stage_1a_data_preparation",
                    idea_dir / "stage_1a_data_preparation",
                ]
            )
        data_bundle_dir = next(
            (
                str(path)
                for path in bundle_candidates
                if (path / "provenance_manifest.json").is_file()
            ),
            manifest.get("data_bundle_dir"),
        )
        return {
            "returncode": completed.returncode,
            "manifest_path": str(manifest_path),
            "manifest": manifest,
            "completed": succeeded,
            "retryable": False if evidence_error and not analysis_summary else bool(manifest.get("retryable", True)),
            "reason": evidence_error if evidence_error and not analysis_summary else str(manifest.get("reason", "")),
            "idea_dir": str(idea_dir) if idea_dir is not None else None,
            "manager_path": manager_path,
            "data_bundle_dir": data_bundle_dir,
            "from_scratch": int(
                (node.scientific_mutation or {}).get("invalidate_from_stage") or 1
            ) <= 1,
            "scientific_mutation": node.scientific_mutation,
            "writeup_type": self.writeup_type,
            "analysis_only": self.defer_writeup,
            "summary": analysis_summary,
        }

    def run_writeup(
        self,
        node: IdeaNode,
        analysis_result: Mapping[str, Any],
        attempt: int = 0,
    ) -> dict[str, Any]:
        """Resume reporting for an analysis directory after terminal pass."""
        manifest = analysis_result.get("manifest") or {}
        idea_dir_value = analysis_result.get("idea_dir") or manifest.get("idea_dir")
        if not idea_dir_value:
            return {
                "completed": False,
                "retryable": False,
                "reason": "analysis result did not provide an idea directory",
            }
        idea_dir = Path(str(idea_dir_value)).resolve()
        if not idea_dir.is_dir():
            return {
                "completed": False,
                "retryable": False,
                "reason": f"analysis idea directory is missing: {idea_dir}",
            }
        terminal_review = analysis_result.get("terminal_scientific_review")
        if isinstance(terminal_review, Mapping):
            _atomic_json(
                idea_dir / "terminal_scientific_review.json",
                dict(terminal_review),
            )
        resume_script = self.project_root / "scripts" / "resume_paper_pipeline.py"
        if not resume_script.is_file():
            return {
                "completed": False,
                "retryable": False,
                "reason": f"writeup resume script is missing: {resume_script}",
            }
        command = [
            sys.executable,
            str(resume_script),
            str(idea_dir),
            "--model",
            self.model,
            "--writeup-type",
            self.writeup_type,
            "--page-limit",
            "4" if self.writeup_type == "icbinb" else "8",
            "--require-terminal-review",
        ]
        completed = subprocess.run(
            command,
            cwd=self.project_root,
            env=self._environment(),
            text=True,
            check=False,
        )
        pdf_candidates = [
            path
            for path in idea_dir.glob("*.pdf")
            if path.is_file() and path.stat().st_size > 0
        ]
        paper_pdf = (
            str(max(pdf_candidates, key=lambda path: path.stat().st_mtime).resolve())
            if pdf_candidates
            else None
        )
        return {
            "completed": completed.returncode == 0 and paper_pdf is not None,
            "returncode": completed.returncode,
            "paper_pdf": paper_pdf,
            "writeup_type": self.writeup_type,
            "retryable": completed.returncode != 2,
            "reason": (
                "paper writeup completed"
                if completed.returncode == 0 and paper_pdf
                else f"paper writeup exited with code {completed.returncode}"
            ),
            "attempt": attempt,
        }


class KnowledgeBackedMutator:
    """Generate one result-guided scientific correction as a structured patch.

    Mutation is an edit of an existing idea, not a second candidate-generation
    pass. The model therefore receives a compact parent snapshot and reflection,
    and returns only fields to replace. The controller owns the merge and contract
    validation so omitted fields cannot be silently rewritten by the model.
    """

    def __init__(
        self,
        *,
        model: str,
        original_topic: str,
        archive_dir: str | Path,
        max_attempts: int = 3,
        available_native_tools: Sequence[Mapping[str, Any]] = (),
        dataset_card: Mapping[str, Any] | None = None,
    ) -> None:
        self.model = model
        self.original_topic = original_topic
        self.archive_dir = Path(archive_dir).resolve()
        self.max_attempts = max(1, int(max_attempts))
        self.available_native_tools = [
            copy.deepcopy(dict(tool)) for tool in available_native_tools
        ]
        self.dataset_card = copy.deepcopy(dict(dataset_card or {}))
        self.last_patch_path: str | None = None

    def __call__(self, node: IdeaNode, reflection: IdeaReflection) -> dict[str, Any]:
        child_path = (
            self.archive_dir
            / "idea_states"
            / node.idea_id
            / f"scientific_mutation_depth_{node.depth + 1}.json"
        )
        patch_path = child_path.with_name(child_path.stem + ".patch.json")
        child_path.parent.mkdir(parents=True, exist_ok=True)
        parent_snapshot = _mutation_parent_snapshot(node.idea)
        reflection_payload = asdict(reflection)
        prompt = {
            "topic_seed": self.original_topic,
            "dataset_card": self.dataset_card,
            "parent_idea_snapshot": parent_snapshot,
            "idea_reflection": reflection_payload,
            "available_native_tools": self.available_native_tools,
            "instructions": [
                "Make a prospective scientific correction within the same topic.",
                "Return only a mutation patch, never a complete idea and never code.",
                "Omitted fields are preserved exactly from the parent.",
                "Change only what the reflection justifies; do not optimize for a positive result.",
                "Preserve primary_data, primary_data_paths, and the no-synthetic-data policy.",
                "You may update required_native_tools and required_native_tool_calls together when the corrected hypothesis or method justifies it.",
                "Use only tools and exact argument schemas listed in available_native_tools.",
                "Research Contract object updates are recursively merged; include only changed leaves.",
                "Lists are replaced as units only when the list itself must change.",
                "Return patch.rationale and at least one of patch.top_level_updates or patch.research_contract_updates.",
            ],
        }
        system_message = (
            "You are an idea mutation editor for a scientific pipeline. "
            "A probe has already produced the scientific reflection. Apply only "
            "a justified correction to the existing idea. Return exactly one "
            "FinalizeIdeaMutation structured patch. Do not search literature, "
            "generate an experiment script, or rewrite omitted fields. The "
            "parent idea remains authoritative for every omitted field. Nested "
            "Research Contract objects are recursively merged, so send only changed "
            "leaf fields. The dataset, source paths, and synthetic-data policy "
            "are immutable. The native tool plan may change only when justified "
            "by the reflection and must use the supplied registered tool catalog."
        )
        last_error: Exception | None = None
        child: dict[str, Any] | None = None
        result: Mapping[str, Any] | None = None
        for attempt in range(self.max_attempts):
            attempt_path = patch_path.with_name(
                f"{patch_path.stem}.attempt_{attempt}{patch_path.suffix}"
            )
            current_prompt = prompt
            if last_error is not None:
                current_prompt = {
                    "dataset_card": self.dataset_card,
                    "parent_idea_snapshot": parent_snapshot,
                    "idea_reflection": {
                        key: reflection_payload.get(key)
                        for key in (
                            "scientific_summary",
                            "lessons_learned",
                            "invariants_to_preserve",
                            "allowed_changes",
                            "next_idea_rationale",
                        )
                    },
                    "available_native_tools": self.available_native_tools,
                    "previous_response_error": (
                        f"{type(last_error).__name__}: {str(last_error)[:1200]}"
                    ),
                    "correction": (
                        "Call FinalizeIdeaMutation with a non-empty patch. Return only "
                        "changed leaves under research_contract_updates; omitted nested "
                        "siblings are preserved automatically. Include rationale."
                    ),
                }
            try:
                result = backend.query(
                    system_message=system_message,
                    user_message=json.dumps(current_prompt, ensure_ascii=False),
                    model=self.model,
                    temperature=0.2,
                    max_tokens=4096,
                    func_spec=_IDEA_MUTATION_PATCH_SPEC,
                )
                _atomic_json(attempt_path, result)
                child = _merge_mutation_patch(
                    node.idea,
                    result,
                    original_topic=self.original_topic,
                )
                if self.available_native_tools:
                    allowed_tools = {
                        str(tool.get("name"))
                        for tool in self.available_native_tools
                        if tool.get("name")
                    }
                    constraints = child["Research Contract"][
                        "data_source_constraints"
                    ]
                    declared_tools = constraints.get("required_native_tools") or []
                    unknown_tools = sorted(set(declared_tools) - allowed_tools)
                    if unknown_tools:
                        raise ValueError(
                            "mutation selected unregistered native tools: "
                            + ", ".join(unknown_tools)
                        )
                break
            except Exception as exc:
                last_error = exc
                child = None
                result = None
                _atomic_json(
                    attempt_path.with_name(attempt_path.stem + ".error.json"),
                    {
                        "attempt": attempt,
                        "error_type": type(exc).__name__,
                        "error": str(exc),
                    },
                )
        if child is None or result is None:
            assert last_error is not None
            raise last_error

        _atomic_json(patch_path, result)
        child["Idea Lineage"] = {
            "parent_idea_id": node.idea_id,
            "depth": node.depth + 1,
            "mutation_kind": "result_guided_scientific_correction",
            "mutation_rationale": reflection.next_idea_rationale,
            "mutation_patch_path": str(patch_path),
        }
        _atomic_json(child_path, [child])
        self.last_patch_path = str(patch_path)
        return child


# Compatibility alias for older launch scripts; new records never use the old
# terminology.
KnowledgeBackedEvolver = KnowledgeBackedMutator
