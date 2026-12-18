"""Run candidate generation, result-guided mutation, and the final paper."""

from __future__ import annotations

import argparse
import json
import os
import traceback
from datetime import datetime
from pathlib import Path

from ai_scientist.idea_evolution import (
    EvolutionConfig,
    IdeaEvolutionController,
    KnowledgeBackedMutator,
    NativeIdeaReasoner,
    SubprocessPipelineRunner,
)
from ai_scientist.llm import create_client
from ai_scientist.observability import start_archive
from ai_scientist.pipeline_outcome import PipelineOutcome
from ai_scientist.precontract_feasibility import (
    DATASET_FACTS_SCHEMA_VERSION,
    build_dataset_card,
    compile_precontract_feasibility,
    validate_candidate_source_identifiers,
)
from ai_scientist.perform_ideation_temp_free import (
    generate_temp_free_idea,
    tool_registry,
)
from ai_scientist.research_contract import (
    validate_research_contract,
    validate_topic_data_paths,
)


def _atomic_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=True, indent=2),
        encoding="utf-8",
    )
    os.replace(temporary, path)


def load_candidate_file(
    path: str | Path,
    *,
    topic: str,
    minimum_count: int = 3,
    feasibility: dict | None = None,
    validation_errors: list[dict] | None = None,
) -> list[dict]:
    source = Path(path).resolve()
    payload = json.loads(source.read_text(encoding="utf-8"))
    if not isinstance(payload, list):
        raise ValueError("candidate file must contain a JSON array")
    if len(payload) < minimum_count:
        raise ValueError(
            f"candidate file must contain at least {minimum_count} ideas; "
            f"found {len(payload)}"
        )
    source_feasibility = feasibility or compile_precontract_feasibility(topic, None)
    candidates: list[dict] = []
    for index, idea in enumerate(payload):
        if not isinstance(idea, dict):
            error = f"candidate {index} must be a JSON object"
            if validation_errors is not None:
                validation_errors.append({"candidate_index": index, "error": error})
            continue
        try:
            validate_research_contract(idea)
            validate_topic_data_paths(idea, topic)
            idea = validate_candidate_source_identifiers(idea, source_feasibility)
        except ValueError as exc:
            if validation_errors is not None:
                validation_errors.append(
                    {"candidate_index": index, "error": str(exc)}
                )
            continue
        candidates.append(dict(idea))
    if len(candidates) < minimum_count:
        invalid_count = len(payload) - len(candidates)
        raise ValueError(
            f"candidate file has only {len(candidates)} valid ideas after deterministic "
            f"preflight; need at least {minimum_count} ({invalid_count} rejected)"
        )
    return candidates


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the AI Scientist idea-evolution research pipeline"
    )
    parser.add_argument("--topic-file", required=True)
    parser.add_argument(
        "--model",
        default="gpt-5.6-sol",
        help="Model used for ideation, reflection, experiments, and reporting.",
    )
    parser.add_argument(
        "--candidate-count",
        type=int,
        default=10,
        help="Initial candidate pool size; the default is ten before selecting three roots.",
    )
    parser.add_argument("--probe-stage1-iters", type=int, default=4)
    parser.add_argument("--max-idea-states", type=int, default=9)
    parser.add_argument("--max-runtime-retries", type=int, default=4)
    parser.add_argument(
        "--max-writeup-retries",
        type=int,
        default=4,
        help=(
            "Retries after the initial writeup attempt. Exhaustion ends the run "
            "as a writeup_failure without promoting another root."
        ),
    )
    parser.add_argument(
        "--required-native-tools",
        default="",
        help=(
            "Comma-separated provider-native tools that must execute once during "
            "Stage 1 code generation."
        ),
    )
    parser.add_argument(
        "--writeup-type",
        choices=("normal", "icbinb"),
        default="icbinb",
        help="Final paper format (default: icbinb, four pages).",
    )
    parser.add_argument(
        "--candidate-file",
        default=None,
        help=(
            "Reuse an existing generated-candidates JSON array and skip costly "
            "candidate generation. Candidates are revalidated against the Topic Seed."
        ),
    )
    parser.add_argument(
        "--precontract-feasibility-file",
        default=None,
        help=(
            "Reuse a previously compiled local-data feasibility JSON when the "
            "topic data paths and source schemas are unchanged; avoids repeating "
            "expensive binary inspection or literature/network calls."
        ),
    )
    parser.add_argument(
        "--resume-root-nodes",
        action="store_true",
        help=(
            "Treat the candidate file as an already selected root-node list; "
            "skip a second LLM root-selection call and preserve its order."
        ),
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Run archive directory; defaults to idea_evolution_runs/<timestamp>.",
    )
    return parser.parse_args()


def main(args: argparse.Namespace | None = None) -> tuple[dict, Path]:
    args = args or parse_arguments()
    # Production candidate generation uses independently repairable semantic
    # contract blocks.  The legacy single-tool path remains available to
    # library callers and historical replay tests, but the CLI must not ask a
    # model to fill the entire scientific contract in one oversized call.
    os.environ.setdefault("AI_SCIENTIST_CONTRACT_MODE", "blocks")
    project_root = Path(__file__).resolve().parent
    topic_path = Path(args.topic_file).resolve()
    from ai_scientist.topic_input import read_topic
    topic = read_topic(topic_path)
    constrained_topic = topic + """

SYSTEM-WIDE REAL-DATA CONSTRAINT
Use only the real observed datasets declared in this Topic Seed. Synthetic or
simulated patients, cells, clonotypes, outcomes, labels, counts, neighborhoods,
and injected effects are prohibited in primary, auxiliary, validation, and
falsification experiments. Resampling observed experimental units is allowed.

RUN OUTPUT CONTRACT
An unmutated root idea that is promoted must run the complete Stage 1-4 search.
A result-guided scientific mutation must use the controller's deterministic
Research Contract invalidation boundary, reuse only unaffected parent
artifacts, and complete every remaining stage. Every successful path produces
a four-page ICBINB/workshop paper by default. The paper must still report the
full experiment and its limitations; page length does not reduce the required
scientific modules.
"""
    output_dir = (
        Path(args.output_dir).resolve()
        if args.output_dir
        else project_root
        / "idea_evolution_runs"
        / datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    outcome = PipelineOutcome(output_dir / "pipeline_status.json")
    archive = start_archive(
        kind="idea_evolution",
        archive_dir=output_dir / "audit_archive",
        metadata={
            "topic_file": str(topic_path),
            "model": args.model,
            "candidate_count": args.candidate_count,
            "candidate_reflection_rounds": 0,
            "candidate_generation_protocol": "scientific_proposal_then_contract_compilation",
            "candidate_file": (
                str(Path(args.candidate_file).resolve())
                if args.candidate_file
                else None
            ),
            "resume_root_nodes": args.resume_root_nodes,
            "precontract_feasibility_file": (
                str(Path(args.precontract_feasibility_file).resolve())
                if args.precontract_feasibility_file
                else None
            ),
            "root_count": 3,
            "max_evolution_depth": 2,
            "max_idea_states": args.max_idea_states,
            "max_runtime_retries": args.max_runtime_retries,
            "max_writeup_retries": getattr(args, "max_writeup_retries", 4),
            "required_native_tools": [
                name.strip()
                for name in args.required_native_tools.split(",")
                if name.strip()
            ],
            "writeup_type": args.writeup_type,
        },
    )

    try:
        archive.record("workflow_start", {"workflow": "idea_evolution"})
        candidate_path = output_dir / "generated_candidates.json"
        client, client_model = create_client(args.model)
        facts_path = output_dir / "dataset_facts.json"
        compatibility_facts_path = output_dir / "candidate_precontract_feasibility.json"
        if args.precontract_feasibility_file:
            source_facts_path = Path(args.precontract_feasibility_file).resolve()
            feasibility = json.loads(source_facts_path.read_text(encoding="utf-8"))
            if feasibility.get("schema_version") != DATASET_FACTS_SCHEMA_VERSION:
                raise ValueError(
                    "the supplied feasibility file predates full-column profiling; "
                    "regenerate it with the current pipeline"
                )
            _atomic_json(facts_path, feasibility)
            archive.record(
                "dataset_facts_reused",
                {
                    "source_path": str(source_facts_path),
                    "archive_path": str(facts_path),
                },
            )
        else:
            feasibility = compile_precontract_feasibility(
                constrained_topic,
                facts_path,
            )
        _atomic_json(compatibility_facts_path, feasibility)
        dataset_card_path = output_dir / "dataset_card.json"
        dataset_card = build_dataset_card(
            feasibility,
            model=client_model,
            output_path=dataset_card_path,
            validation_path=output_dir / "dataset_card_validation.json",
        )
        archive.record(
            "dataset_card_ready",
            {
                "path": str(dataset_card_path),
                "facts_path": str(facts_path),
                "source_count": len(dataset_card.get("sources", [])),
                "semantic_review_calls": 0,
                "deterministic_validation": "exact_column_existence_only",
            },
        )
        if args.candidate_file:
            source_path = Path(args.candidate_file).resolve()
            outcome.set_phase("candidate_loading", candidate_file=str(source_path))
            candidate_validation_errors: list[dict] = []
            candidates = load_candidate_file(
                source_path,
                topic=constrained_topic,
                feasibility=feasibility,
                validation_errors=candidate_validation_errors,
            )
            _atomic_json(candidate_path, candidates)
            archive.record(
                "candidate_pool_reused",
                {
                    "source_path": str(source_path),
                    "archive_path": str(candidate_path.resolve()),
                    "candidate_count": len(candidates),
                    "rejected_candidates": candidate_validation_errors,
                },
            )
        else:
            outcome.set_phase("candidate_generation")
            candidates = generate_temp_free_idea(
                idea_fname=str(candidate_path),
                client=client,
                model=client_model,
                workshop_description=constrained_topic,
                max_num_generations=args.candidate_count,
                reload_ideas=False,
                use_native_tool_calling=True,
                required_native_tools=[
                    name.strip()
                    for name in args.required_native_tools.split(",")
                    if name.strip()
                ],
                precontract_feasibility=feasibility,
                dataset_card=dataset_card,
                dataset_card_path=dataset_card_path,
            )

        outcome.set_phase("idea_evolution", generated_candidates=len(candidates))
        reasoner = NativeIdeaReasoner(client_model, dataset_card=dataset_card)
        pipeline = SubprocessPipelineRunner(
            project_root=project_root,
            archive_dir=output_dir,
            model=client_model,
            probe_stage1_iters=args.probe_stage1_iters,
            writeup_type=args.writeup_type,
            # Keep analysis and reporting separate: Stage 4 terminal science
            # review must pass before citations or PDF generation starts.
            defer_writeup=True,
            required_native_tools=[
                name.strip()
                for name in args.required_native_tools.split(",")
                if name.strip()
            ],
            data_card_path=dataset_card_path,
        )
        controller = IdeaEvolutionController(
            candidates=candidates,
            root_selector=(
                (lambda items, count: {
                    "indices": list(range(count)),
                    "method": "resumed_root_nodes",
                })
                if args.resume_root_nodes
                else reasoner.select_roots
            ),
            probe_runner=pipeline.run_probe,
            reflector=reasoner.reflect,
            promote_selector=reasoner.select_promoted_root,
            full_reflector=reasoner.reflect_full,
            terminal_reflector=reasoner.review_terminal,
            writeup_runner=pipeline.run_writeup,
            main_stage_runner=pipeline.run_main_stage,
            mutator=KnowledgeBackedMutator(
                model=client_model,
                original_topic=constrained_topic,
                archive_dir=output_dir,
                dataset_card=dataset_card,
                available_native_tools=[
                    {
                        "name": tool.name,
                        "description": tool.description,
                        "arguments": tool_registry.schema_for(tool),
                    }
                    for tool in tool_registry.tools
                    if getattr(tool, "telemetry_kind", None) == "analysis_tool"
                ],
            ),
            full_runner=pipeline.run_full,
            archive_dir=output_dir,
            config=EvolutionConfig(
                root_count=3,
                max_evolution_depth=2,
                max_idea_states=args.max_idea_states,
                max_runtime_retries=args.max_runtime_retries,
                max_writeup_retries=getattr(args, "max_writeup_retries", 4),
            ),
        )
        result = controller.run()
        final_run = result.get("full_run") or {}
        final_manifest = (final_run.get("manifest") or {})
        final_writeup = final_run.get("writeup") or {}
        final_paper_pdf = (
            final_writeup.get("paper_pdf")
            or final_manifest.get("paper_pdf")
        )
        if result["status"] == "completed":
            outcome.finish(
                "succeeded",
                phase="complete",
                reason="promoted idea completed the full pipeline",
                paper_pdf=final_paper_pdf,
                details={
                    "analysis_only": False,
                    "final_idea_id": result.get("final_idea_id"),
                    "lineage_path": result.get("lineage_path"),
                },
            )
        else:
            failure_phase = (
                "writeup"
                if result.get("failure_type") == "writeup_failure"
                else "idea_evolution"
            )
            outcome.finish(
                "controlled_failure",
                phase=failure_phase,
                reason=result.get("reason", "idea search did not promote a paper"),
                details=result,
            )
        archive.record("workflow_end", {"workflow": "idea_evolution", **result})
        return result, output_dir
    except Exception as exc:
        outcome.finish_exception(
            "infra_failure",
            phase=outcome.payload.get("phase", "initializing"),
            exception=exc,
            include_traceback=True,
        )
        archive.record(
            "workflow_error",
            {
                "workflow": "idea_evolution",
                "exception_type": type(exc).__name__,
                "exception": str(exc),
                "traceback": traceback.format_exc(),
            },
        )
        raise
    finally:
        archive.close()


if __name__ == "__main__":
    try:
        result, run_dir = main()
        print(json.dumps({**result, "output_dir": str(run_dir)}, ensure_ascii=False, indent=2))
        raise SystemExit(0 if result["status"] == "completed" else 2)
    except Exception:
        traceback.print_exc()
        raise SystemExit(1)
