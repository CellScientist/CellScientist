import atexit
import logging
import os
import shutil
import json
import pickle
from . import backend
from .journal import Journal, Node
from .journal2report import journal2report
from rich.columns import Columns
from rich.console import Group
from rich.live import Live
from rich.padding import Padding
from rich.panel import Panel
from rich.progress import (
    BarColumn,
    MofNCompleteColumn,
    Progress,
    TextColumn,
    TimeRemainingColumn,
)
from rich.text import Text
from rich.status import Status
from rich.tree import Tree
from .utils.config import load_task_desc, prep_agent_workspace, save_run, load_cfg
from .agent_manager import AgentManager
from pathlib import Path
from .agent_manager import Stage
from .log_summarization import overall_summarize
from .data_preparation import DataPreparationError, prepare_data_bundle
from ai_scientist.manuscript_evidence import build_manuscript_evidence


logger = logging.getLogger("ai-scientist")


class NoValidStage1Result(RuntimeError):
    """Raised before reporting when Stage 1B produced no anomaly-free experiment."""


class PublicationGateError(RuntimeError):
    """Raised when reporting has no anomaly-free experiment result."""


class IncompleteFullRunError(RuntimeError):
    """Raised when a real-data full run did not complete all required modules."""


def require_valid_stage1_result(manager, cfg):
    valid_nodes = []
    for stage_name, journal in manager.journals.items():
        if not stage_name.startswith("1_"):
            continue
        valid_nodes.extend(
            node
            for node in journal.good_nodes
            if manager._scientifically_ready(node, stage_name)
        )
    if not valid_nodes:
        status_path = cfg.log_dir / "pipeline_status.json"
        status_path.write_text(
            json.dumps(
                {
                    "status": "failed",
                    "phase": "stage_1b_experimental_analysis",
                    "reason": "no anomaly-free Stage 1B node",
                    "normal_writeup_allowed": False,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        raise NoValidStage1Result(
            "Stage 1B produced no anomaly-free experiment; normal plot "
            "aggregation and paper writeup are blocked. See pipeline_status.json."
        )
    return valid_nodes


def require_publication_ready_result(manager, cfg):
    """Require a non-buggy result without concrete execution/output anomalies."""
    populated = [
        (stage_name, journal)
        for stage_name, journal in manager.journals.items()
        if journal.good_nodes
    ]
    if not populated:
        raise PublicationGateError("No non-buggy experiment node is available for publication.")
    stage_name, journal = populated[-1]
    ready = []
    for node in journal.good_nodes:
        reflection = getattr(node, "reflection", None) or {}
        if not reflection.get("blocking_anomalies", []):
            ready.append(node)
    if ready:
        return ready
    if cfg is not None and getattr(cfg, "log_dir", None) is not None:
        status_path = cfg.log_dir / "pipeline_status.json"
        status_path.write_text(
            json.dumps(
                {
                    "status": "analysis_complete_reporting_blocked",
                    "phase": stage_name,
                    "reason": "all final-stage nodes contain concrete output anomalies",
                    "normal_writeup_allowed": False,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
    raise PublicationGateError(
        "Final analysis has no anomaly-free result available for reporting."
    )


def require_complete_real_data_run(manager, cfg, *, stage1_only: bool = False):
    """Enforce Stage 1-4 completion, except for a prespecified terminal outcome."""
    if not getattr(manager, "real_data_run", False):
        return require_publication_ready_result(manager, cfg)
    if getattr(manager, "probe_mode", False):
        return require_valid_stage1_result(manager, cfg)

    if stage1_only:
        selected = {int(number) for number in manager.selected_stage_nodes}
        completed = {
            manager.parse_stage_names(stage_name)[0]
            for stage_name in manager.completed_stages
        }
        if 1 not in selected or 1 not in completed or manager.failure_reason:
            reason = manager.failure_reason or (
                "Stage 1 main experiment did not produce a completed selected module"
            )
            raise IncompleteFullRunError(reason)
        return [
            node
            for stage_name, journal in manager.journals.items()
            if manager.parse_stage_names(stage_name)[0] == 1
            for node in journal.good_nodes
            if str(node.id) == str(manager.selected_stage_nodes.get(1))
        ]

    terminal_nodes = [
        node
        for stage_name, journal in manager.journals.items()
        for node in journal.good_nodes
        if (getattr(node, "reflection", None) or {}).get(
            "terminal_scientific_outcome"
        )
        and manager._scientifically_ready(node, stage_name)
    ]
    if terminal_nodes:
        return terminal_nodes

    expected = {1, 2, 3, 4}
    selected = {int(number) for number in manager.selected_stage_nodes}
    completed = {
        manager.parse_stage_names(stage_name)[0]
        for stage_name in manager.completed_stages
    }
    missing = sorted(expected - (selected & completed))
    if not missing and not manager.failure_reason:
        return [
            node
            for stage_name, journal in manager.journals.items()
            for node in journal.good_nodes
            if str(node.id) in set(manager.selected_stage_nodes.values())
        ]

    reason = manager.failure_reason or (
        "real-data full run is missing completed modules: "
        + ", ".join(f"Stage {number}" for number in missing)
    )
    status_path = cfg.log_dir / "pipeline_status.json"
    status_path.write_text(
        json.dumps(
            {
                "status": "incomplete_full_run",
                "phase": "experiments",
                "reason": reason,
                "expected_stage_numbers": sorted(expected),
                "completed_stage_names": list(manager.completed_stages),
                "selected_stage_nodes": manager.selected_stage_nodes,
                "normal_writeup_allowed": False,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    raise IncompleteFullRunError(reason)


def journal_to_rich_tree(journal: Journal, cfg):
    from numbers import Real
    from rich.markup import escape

    best_node = journal.get_best_node(cfg=cfg)

    def append_rec(node: Node, tree):
        if node.is_buggy:
            s = "[red]◍ bug"
        else:
            style = "bold " if node is best_node else ""

            value = node.metric.value if node.metric is not None else None
            label = f"{value:.3f}" if isinstance(value, Real) else str(node.metric)
            s = f"[{style}green]● {escape(label)}"
            if node is best_node:
                s += " (best)"

        subtree = tree.add(s)
        for child in node.children:
            append_rec(child, subtree)

    tree = Tree("[bold blue]Solution tree")
    for n in journal.draft_nodes:
        append_rec(n, tree)
    return tree


def _reuse_prepared_data_bundle(task_desc: dict, bundle_dir: str | Path) -> dict:
    """Validate that a frozen Stage 1A bundle still matches the child contract."""
    bundle = Path(bundle_dir).expanduser().resolve()
    contract_path = bundle / "data_contract.json"
    manifest_path = bundle / "provenance_manifest.json"
    if not contract_path.is_file() or not manifest_path.is_file():
        raise DataPreparationError(
            f"reused Stage 1A bundle is incomplete: {bundle}"
        )
    try:
        prepared_contract = json.loads(contract_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise DataPreparationError(
            f"reused Stage 1A data contract is unreadable: {exc}"
        ) from exc
    declared = (
        (task_desc.get("Research Contract") or {})
        .get("data_source_constraints", {})
        .get("primary_data_paths", [])
    )
    declared_paths = {
        str(Path(item["path"]).expanduser().resolve())
        for item in declared
        if isinstance(item, dict) and item.get("path")
    }
    prepared_paths = {
        str(Path(item["path"]).expanduser().resolve())
        for item in prepared_contract.get("sources", [])
        if isinstance(item, dict) and item.get("path")
    }
    if declared_paths != prepared_paths:
        raise DataPreparationError(
            "scientific mutation changed declared data sources; the parent Stage 1A "
            "bundle cannot be reused"
        )
    return {"bundle_dir": str(bundle), "reused": True}


def perform_experiments_bfts(
    config_path: str,
    *,
    resume_manager_path: str | Path | None = None,
    resume_checkpoint_path: str | Path | None = None,
    resume_from_stage: int | None = None,
    resume_in_place: bool = False,
    reuse_data_bundle: str | Path | None = None,
    stage1_only: bool = False,
):
    # turn config path string into a path object
    config_path = Path(config_path)
    cfg = load_cfg(config_path)
    logger.info(f'Starting run "{cfg.exp_name}"')

    task_desc = load_task_desc(cfg)
    print(task_desc)
    task_desc_str = backend.compile_prompt_to_md(task_desc)

    global_step = 0

    with Status("Preparing agent workspace (copying and extracting files) ..."):
        prep_agent_workspace(cfg)

    preparation_mode = cfg.data_preparation.mode
    prepared_bundle = None
    if reuse_data_bundle is not None:
        prepared_bundle = _reuse_prepared_data_bundle(
            json.loads(task_desc), reuse_data_bundle
        )
    elif preparation_mode != "disabled":
        try:
            prepared_bundle = prepare_data_bundle(
                json.loads(task_desc),
                cfg.log_dir / "stage_1a_data_preparation",
                chunk_size=cfg.data_preparation.chunk_size,
            )
        except (DataPreparationError, json.JSONDecodeError) as exc:
            raise DataPreparationError(f"Stage 1A data gate failed: {exc}") from exc
    if preparation_mode == "required" and prepared_bundle is None:
        raise DataPreparationError(
            "Stage 1A is required but the Research Contract has no "
            "data_source_constraints.primary_data_paths"
        )
    if prepared_bundle is not None:
        prepared_dir = str(Path(prepared_bundle["bundle_dir"]).resolve())
        os.environ["AI_SCIENTIST_PREPARED_DATA_DIR"] = prepared_dir
        os.environ["AI_SCIENTIST_PREPARED_DATA_MANIFEST"] = str(
            Path(prepared_dir) / "provenance_manifest.json"
        )
        # Keep Stage 1A preparation evidence immutable.  A full run gets its
        # own catalog initialized from the preparation entries, then appends
        # selected Stage 1-4 module artifacts to that catalog at stage
        # boundaries.  Otherwise a resumed run can either mutate the frozen
        # bundle or lose the module handoff entirely.
        from ai_scientist.analysis_runtime import (
            ARTIFACT_CATALOG_FILENAME,
            initialize_artifact_catalog,
            read_artifact_catalog,
        )

        prepared_catalog = Path(prepared_dir) / ARTIFACT_CATALOG_FILENAME
        run_catalog = Path(cfg.log_dir) / ARTIFACT_CATALOG_FILENAME
        preparation_artifacts = {}
        if prepared_catalog.is_file():
            try:
                preparation_artifacts = read_artifact_catalog(prepared_catalog).get(
                    "artifacts", {}
                )
            except Exception as exc:
                logger.warning("Could not read Stage 1A artifact catalog: %s", exc)
        initialize_artifact_catalog(run_catalog, artifacts=preparation_artifacts)
        os.environ["AI_SCIENTIST_ARTIFACT_CATALOG"] = str(run_catalog.resolve())
        os.environ["AI_SCIENTIST_PREPARED_ARTIFACT_CATALOG"] = str(
            prepared_catalog.resolve()
        )
        # Native tools may have completed in an earlier process. Reconcile
        # their receipt/cache with this fresh run-scoped catalog before any
        # generated Stage 1B code is allowed to load inputs.
        from ai_scientist.tools.runtime import register_cached_native_artifacts

        register_cached_native_artifacts(
            os.environ["AI_SCIENTIST_ARTIFACT_CATALOG"],
            cache_dir=os.environ.get("AI_SCIENTIST_NATIVE_TOOL_CACHE_DIR"),
        )
        print(f"Stage 1A canonical data bundle ready: {prepared_dir}")
    else:
        os.environ.pop("AI_SCIENTIST_PREPARED_DATA_DIR", None)
        os.environ.pop("AI_SCIENTIST_PREPARED_DATA_MANIFEST", None)
        os.environ.pop("AI_SCIENTIST_ARTIFACT_CATALOG", None)
        os.environ.pop("AI_SCIENTIST_PREPARED_ARTIFACT_CATALOG", None)

    def cleanup():
        if global_step == 0:
            shutil.rmtree(cfg.workspace_dir)

    atexit.register(cleanup)

    if resume_in_place and resume_checkpoint_path is None:
        raise ValueError("resume_in_place requires a stage checkpoint")
    if resume_manager_path is not None and resume_checkpoint_path is not None:
        raise ValueError("use either resume_manager_path or resume_checkpoint_path, not both")
    if resume_checkpoint_path is not None:
        if resume_from_stage is None:
            raise ValueError("resume_from_stage is required with resume_checkpoint_path")
        checkpoint_path = Path(resume_checkpoint_path).expanduser().resolve()
        if not checkpoint_path.is_file():
            raise FileNotFoundError(checkpoint_path)
        with checkpoint_path.open("rb") as handle:
            checkpoint = pickle.load(handle)
        if not isinstance(checkpoint, dict):
            raise TypeError("resume checkpoint must contain a serialized stage-state dict")
        manager = AgentManager.from_stage_checkpoint(
            checkpoint,
            task_desc=task_desc,
            cfg=cfg,
            workspace_dir=Path(cfg.workspace_dir),
            restart_stage=int(resume_from_stage),
            preserve_current_stage=resume_in_place,
        )
        print(
            "Resuming from stage checkpoint at Stage "
            f"{int(resume_from_stage)} using {checkpoint_path}"
        )
    elif resume_manager_path is not None:
        if resume_from_stage is None:
            raise ValueError("resume_from_stage is required with resume_manager_path")
        source_manager = Path(resume_manager_path).expanduser().resolve()
        if not source_manager.is_file():
            raise FileNotFoundError(source_manager)
        with source_manager.open("rb") as handle:
            manager = pickle.load(handle)
        if not isinstance(manager, AgentManager):
            raise TypeError(
                "resume manager pickle does not contain an AgentManager instance"
            )
        manager.resume_for_scientific_mutation(
            task_desc=task_desc,
            cfg=cfg,
            workspace_dir=Path(cfg.workspace_dir),
            restart_stage=int(resume_from_stage),
        )
        print(
            "Resuming result-guided scientific mutation from Stage "
            f"{int(resume_from_stage)} using {source_manager}"
        )
    else:
        if resume_from_stage is not None:
            raise ValueError("resume_from_stage requires resume_manager_path")
        # A frozen Stage 1A bundle is independently reusable. This is useful
        # when an earlier probe did not persist an AgentManager pickle but did
        # produce validated native artifacts and a complete catalog.
        manager = AgentManager(
            task_desc=task_desc,
            cfg=cfg,
            workspace_dir=Path(cfg.workspace_dir),
        )

    prog = Progress(
        TextColumn("[progress.description]{task.description}"),
        BarColumn(bar_width=20),
        MofNCompleteColumn(),
        TimeRemainingColumn(),
    )
    status = Status("[green]Running experiments...")
    prog.add_task("Progress:", total=cfg.agent.steps, completed=global_step)

    def create_exec_callback(status_obj):
        def exec_callback(*args, **kwargs):
            status_obj.update("[magenta]Executing code...")
            res = interpreter.run(*args, **kwargs)
            status_obj.update("[green]Generating code...")
            return res

        return exec_callback

    def step_callback(stage, journal):
        print("Step complete")
        try:
            # Generate and save notes for this step
            notes_dir = cfg.log_dir / f"stage_{stage.name}" / "notes"
            notes_dir.mkdir(parents=True, exist_ok=True)

            # Save latest node summary
            if journal.nodes:
                latest_node = journal.nodes[-1]
                if hasattr(latest_node, "_agent"):
                    summary = latest_node._agent._generate_node_summary(latest_node)
                    with open(
                        notes_dir / f"node_{latest_node.id}_summary.json", "w"
                    ) as f:
                        json.dump(summary, f, indent=2)


            if cfg.agent.get("summary", None) is not None:
                current_findings = journal.generate_summary(
                    include_code=False, 
                    **{
                        "model": cfg.agent.summary.model, 
                        "temp": cfg.agent.summary.temp
                    }
                )
            else:
                current_findings = journal.generate_summary(include_code=False)

            best_metric = journal.get_best_node(cfg=cfg)

            # Generate and save stage progress summary
            stage_summary = {
                "stage": stage.name,
                "total_nodes": len(journal.nodes),
                "buggy_nodes": len(journal.buggy_nodes),
                "good_nodes": len(journal.good_nodes),
                "best_metric": (
                    str(best_metric.metric)
                    if best_metric
                    else "None"
                ),
                "current_findings": current_findings,
            }

            with open(notes_dir / "stage_progress.json", "w") as f:
                json.dump(stage_summary, f, indent=2)

            # Save the run as before
            save_run(cfg, journal, stage_name=f"stage_{stage.name}")

        except Exception as e:
            print(f"Error in step callback: {e}")

        print(f"Run saved at {cfg.log_dir / f'stage_{stage.name}'}")
        print(f"Step {len(journal)}/{stage.max_iterations} at stage_{stage.name}")
        print(f"Run saved at {cfg.log_dir / f'stage_{stage.name}'}")

    def generate_live(manager):
        current_stage = manager.current_stage
        current_journal = manager.journals.get(
            current_stage.name if current_stage else None, None
        )

        if current_journal:
            tree = journal_to_rich_tree(current_journal, cfg)
        else:
            tree = Tree("[bold blue]No results yet")

        file_paths = [
            f"Result visualization:\n[yellow]▶ {str((cfg.log_dir / 'tree_plot.html'))}",
            f"Agent workspace directory:\n[yellow]▶ {str(cfg.workspace_dir)}",
            f"Experiment log directory:\n[yellow]▶ {str(cfg.log_dir)}",
        ]

        stage_info = [
            "[bold]Experiment Progress:",
            f"Current Stage: [cyan]{current_stage.name if current_stage else 'None'}[/cyan]",
            f"Completed Stages: [green]{', '.join(manager.completed_stages)}[/green]",
        ]

        left = Group(
            Panel(Text(task_desc_str.strip()), title="Task description"),
            Panel(Text("\n".join(stage_info)), title="Stage Progress"),
            prog,
            status,
        )
        right = tree
        wide = Group(*file_paths)

        return Panel(
            Group(
                Padding(wide, (1, 1, 1, 1)),
                Columns(
                    [Padding(left, (1, 2, 1, 1)), Padding(right, (1, 1, 1, 2))],
                    equal=True,
                ),
            ),
            title=f'[b]AIDE is working on experiment: [bold green]"{cfg.exp_name}[/b]"',
            subtitle="Press [b]Ctrl+C[/b] to stop the run",
        )

    live = Live(
        generate_live(manager),
        refresh_per_second=16,
        screen=True,
    )

    manager.run(exec_callback=create_exec_callback(status), step_callback=step_callback)

    manager_pickle_path = cfg.log_dir / "manager.pkl"
    try:
        with open(manager_pickle_path, "wb") as f:
            pickle.dump(manager, f)
        logger.info(f"Saved manager state to: {manager_pickle_path}")
    except Exception as e:
        logger.warning(f"Failed to save full manager state: {e}")
        try:
            with open(manager_pickle_path, "wb") as f:
                pickle.dump(manager.journals.items(), f)
            logger.info(f"Saved manager journals to: {manager_pickle_path}")
        except Exception as e:
            logger.error(f"Failed to save manager journals: {e}")

    require_valid_stage1_result(manager, cfg)
    require_complete_real_data_run(manager, cfg, stage1_only=stage1_only)

    if manager.real_data_run:
        evidence_path = build_manuscript_evidence(manager, cfg)
        print(f"Unified manuscript evidence written to: {evidence_path}")
    elif cfg.generate_report:
        print("Generating final report from all stages...")
        (
            draft_summary,
            baseline_summary,
            research_summary,
            ablation_summary,
        ) = overall_summarize(manager.journals.items(), cfg)
        draft_summary_path = cfg.log_dir / "draft_summary.json"
        baseline_summary_path = cfg.log_dir / "baseline_summary.json"
        research_summary_path = cfg.log_dir / "research_summary.json"
        ablation_summary_path = cfg.log_dir / "ablation_summary.json"

        with open(draft_summary_path, "w") as draft_file:
            json.dump(draft_summary, draft_file, indent=2)

        with open(baseline_summary_path, "w") as baseline_file:
            json.dump(baseline_summary, baseline_file, indent=2)

        with open(research_summary_path, "w") as research_file:
            json.dump(research_summary, research_file, indent=2)

        with open(ablation_summary_path, "w") as ablation_file:
            json.dump(ablation_summary, ablation_file, indent=2)

        print(f"Summary reports written to files:")
        print(f"- Draft summary: {draft_summary_path}")
        print(f"- Baseline summary: {baseline_summary_path}")
        print(f"- Research summary: {research_summary_path}")
        print(f"- Ablation summary: {ablation_summary_path}")

    return manager


if __name__ == "__main__":
    cfg_path = "treesearch/utils/config.yaml"
    cfg = load_cfg(cfg_path)
    perform_experiments_bfts(cfg_path)
