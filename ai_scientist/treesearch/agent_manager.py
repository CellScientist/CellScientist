from typing import List, Optional, Dict, Callable, Any, Tuple, Mapping
import pickle
from dataclasses import dataclass
from enum import Enum, auto
from pathlib import Path
import logging
from .parallel_agent import ParallelAgent, SearchExhaustedError
from .journal import Journal, Node
import copy
import re
import os
from .backend import query, FunctionSpec
import json
from rich import print
from .utils.serialize import parse_markdown_to_dict
from .utils.metric import WorstMetricValue
from ai_scientist.research_contract import (
    RESEARCH_CONTRACT_KEY,
    validate_research_contract,
)
from ai_scientist.scientific_reflection import apply_stage_action_gate
from ai_scientist.evidence_ledger import EvidenceLedger
from ai_scientist.analysis_runtime import (
    ArtifactContractError,
    ResumeStateError,
    register_module_artifacts,
)


logger = logging.getLogger(__name__)


stage_config_spec = FunctionSpec(
    name="generate_stage_config",
    description="Generate configuration for the next experimental stage",
    json_schema={
        "type": "object",
        "properties": {
            "name": {
                "type": "string",
                "description": "Brief, descriptive name for the stage",
            },
            "description": {
                "type": "string",
                "description": "Detailed description of the stage's purpose",
            },
            "goals": {
                "type": "array",
                "items": {"type": "string"},
                "description": "List of specific, measurable goals for this stage",
            },
            "max_iterations": {
                "type": "integer",
                "description": "Maximum number of iterations to run in this stage",
            },
        },
        "required": ["name", "description", "goals", "max_iterations"],
    },
)

stage_progress_eval_spec = FunctionSpec(
    name="evaluate_stage_progression",
    description="Evaluate readiness to progress to next experimental stage",
    json_schema={
        "type": "object",
        "properties": {
            "ready_for_next_stage": {
                "type": "boolean",
                "description": "Whether the experiment is ready to progress to next stage",
            },
            "reasoning": {
                "type": "string",
                "description": "Detailed reasoning for the progression decision",
            },
            "recommendations": {
                "type": "array",
                "items": {"type": "string"},
                "description": "Specific recommendations for current or next stage",
            },
            "suggested_focus": {
                "type": "string",
                "description": "Key areas to focus on in the next iterations",
            },
        },
        "required": ["ready_for_next_stage", "reasoning", "recommendations"],
    },
)


stage_completion_eval_spec = FunctionSpec(
    name="evaluate_stage_completion",
    description="Evaluate if the current stage is complete",
    json_schema={
        "type": "object",
        "properties": {
            "is_complete": {
                "type": "boolean",
                "description": "Whether the current stage is complete",
            },
            "reasoning": {
                "type": "string",
                "description": "Detailed reasoning for the decision",
            },
            "missing_criteria": {
                "type": "array",
                "items": {"type": "string"},
                "description": "List of criteria still needed",
            },
        },
        "required": ["is_complete", "reasoning", "missing_criteria"],
    },
)


@dataclass
class Stage:
    name: str
    description: str
    goals: List[str]
    max_iterations: int
    num_drafts: int
    stage_number: int


@dataclass
class StageTransition:
    """Records transition between stages and the reasoning"""

    from_stage: str
    to_stage: str
    reason: str
    config_adjustments: Dict[str, Any]


class AgentManager:
    def __init__(self, task_desc: str, cfg: Any, workspace_dir: Path):
        self.task_desc = json.loads(task_desc)
        for k in [
            "Title",
            "Abstract",
            "Short Hypothesis",
            "Experiments",
            "Risk Factors and Limitations",
        ]:
            if k not in self.task_desc.keys():
                raise ValueError(f"Key {k} not found in task_desc")
        validate_research_contract(self.task_desc)
        self.cfg = cfg
        self.workspace_dir = workspace_dir
        self.current_stage_number = 0
        self.stages: List[Stage] = []
        self.current_stage: Optional[Stage] = None
        self.journals: Dict[str, Journal] = {}
        self.stage_history: List[StageTransition] = []
        self.completed_stages: List[str] = []
        self.selected_stage_nodes: Dict[int, str] = {}
        self.failure_reason: str | None = None
        self.action_ledger = EvidenceLedger(Path(self.cfg.log_dir) / "action_ledger.json")
        os.environ["AI_SCIENTIST_ACTION_LEDGER"] = str(self.action_ledger.path)
        self.max_main_stage = max(
            1, min(4, int(getattr(self.cfg, "max_main_stage", 4)))
        )
        self.probe_mode = bool(getattr(self.cfg, "probe_mode", False))
        self.main_stage_dict: Dict[int, str] = {
            1: "initial_implementation",
            2: "baseline_tuning",
            3: "creative_research",
            4: "ablation_studies",
        }
        self.real_data_run = bool(
            os.environ.get("AI_SCIENTIST_PREPARED_DATA_DIR")
            or os.environ.get("AI_SCIENTIST_REQUIRED_DATA_PATHS")
            or os.environ.get("AI_SCIENTIST_REQUIRED_DATA_PATH")
        )
        self.main_stage_goals: Dict[int, str] = {
            1: """
                - Focus on getting basic working implementation
                - Use a simple dataset
                - Aim for basic functional correctness
                - If you are given \"Code To Use\", you can directly use it as a starting point.""",
            2: """
                - Change hyperparameters such as learning rate, number of epochs, batch size, etc. to improve the performance
                - DO NOT change the model architecture from the previous stage
                - Introduce TWO more new datasets from HuggingFace test the model. Try very hard to think what Huggingface datasets can be used here for testing.""",
            3: """
                - Explore novel improvements
                - Come up with experiments to reveal new insights
                - Be creative and think outside the box
                - MAKE SURE you use THREE HuggingFace dataset in total to test your models""",
            4: """
                - Conduct systematic component analysis that reveals the contribution of each part
                - Use the same datasets you used from the previous stage""",
        }
        if getattr(self, "real_data_run", False):
            self.main_stage_dict = {
                1: "experimental_analysis",
                2: "resampling_validation",
                3: "falsification_controls",
                4: "sensitivity_validation",
            }
            self.main_stage_goals = {
                1: """
                - Build only the core analysis module through the frozen Stage 1A canonical loader
                - Construct the cohort, primary feature/exposure, primary estimand, and minimum model diagnostic
                - Save the analysis-unit table, attrition, primary result, and compact experiment index; do not resample, falsify, run sensitivities, or plot""",
                2: """
                - Read the frozen Stage 1 analysis-unit artifacts and run only prespecified patient-level resampling or stability validation
                - Use the system bootstrap driver and preserve every resample assignment and result
                - Never rebuild the cohort, change the estimand, run falsification/sensitivity analyses, or plot""",
                3: """
                - Read frozen upstream artifacts and run only the Research Contract's required falsification tests and negative controls
                - Save raw falsification records and explicit results, including negative or failed outcomes
                - Do not repeat the core model or resampling module and do not plot""",
                4: """
                - Read frozen upstream artifacts and run only prespecified sensitivity, ablation, and independent-validation analyses
                - Quantify dependence on reasonable analytic perturbations without changing the primary estimand
                - Save raw sensitivity records; final plotting is a separate system step after this module completes""",
            }
        # Create initial stage
        self._create_initial_stage()

    def resume_for_scientific_mutation(
        self,
        *,
        task_desc: str,
        cfg: Any,
        workspace_dir: Path,
        restart_stage: int,
    ) -> None:
        """Rebind a completed parent run and invalidate only affected stages."""
        restart_stage = int(restart_stage)
        if restart_stage not in (2, 3, 4):
            raise ResumeStateError("scientific mutation resume_from_stage must be 2, 3, or 4")

        next_task = json.loads(task_desc)
        validate_research_contract(next_task)
        previous_ledger_path = Path(self.action_ledger.path)

        preserved_completed = [
            name
            for name in self.completed_stages
            if self.parse_stage_names(name)[0] < restart_stage
        ]
        required_previous_stage = restart_stage - 1
        if not any(
            self.parse_stage_names(name)[0] == required_previous_stage
            for name in preserved_completed
        ):
            raise ResumeStateError(
                "resume manager does not contain a completed Stage "
                f"{required_previous_stage} required to start Stage {restart_stage}"
            )
        preserved_selected = {
            int(number): node_id
            for number, node_id in self.selected_stage_nodes.items()
            if int(number) < restart_stage
        }
        if required_previous_stage not in preserved_selected:
            raise ResumeStateError(
                "resume manager has no selected node for preserved Stage "
                f"{required_previous_stage}"
            )

        preserved_names = set(preserved_completed)
        preserved_stages = [
            stage
            for stage in self.stages
            if stage.name in preserved_names
            and self.parse_stage_names(stage.name)[0] < restart_stage
        ]
        preserved_journals = {
            name: journal
            for name, journal in self.journals.items()
            if name in preserved_names
            and self.parse_stage_names(name)[0] < restart_stage
        }
        previous_stage = next(
            (
                stage
                for stage in reversed(preserved_stages)
                if self.parse_stage_names(stage.name)[0] == required_previous_stage
            ),
            None,
        )
        if previous_stage is None or previous_stage.name not in preserved_journals:
            raise ResumeStateError("resume manager is missing the preserved upstream journal")

        self.task_desc = next_task
        self.cfg = cfg
        self.workspace_dir = Path(workspace_dir)
        self.max_main_stage = max(1, min(4, int(getattr(cfg, "max_main_stage", 4))))
        self.probe_mode = False
        self.real_data_run = True
        self.failure_reason = None
        self.completed_stages = preserved_completed
        self.selected_stage_nodes = preserved_selected
        self.stages = preserved_stages
        self.journals = preserved_journals
        self.stage_history = [
            transition
            for transition in self.stage_history
            if transition.from_stage in preserved_names
            and transition.to_stage in preserved_names
        ]

        new_ledger_path = Path(cfg.log_dir) / "action_ledger.json"
        if previous_ledger_path.is_file() and previous_ledger_path != new_ledger_path:
            new_ledger_path.parent.mkdir(parents=True, exist_ok=True)
            new_ledger_path.write_text(
                previous_ledger_path.read_text(encoding="utf-8"), encoding="utf-8"
            )
        self.action_ledger = EvidenceLedger(new_ledger_path)
        os.environ["AI_SCIENTIST_ACTION_LEDGER"] = str(self.action_ledger.path)

        next_stage = self._create_next_main_stage(
            previous_stage, preserved_journals[previous_stage.name]
        )
        if next_stage is None or self.parse_stage_names(next_stage.name)[0] != restart_stage:
            raise ResumeStateError(
                f"could not construct requested restart Stage {restart_stage}"
            )
        self.stage_history.append(
            StageTransition(
                from_stage=previous_stage.name,
                to_stage=next_stage.name,
                reason="Result-guided scientific mutation invalidated downstream stages",
                config_adjustments={"restart_stage": restart_stage},
            )
        )
        self.stages.append(next_stage)
        self.journals[next_stage.name] = self._carry_memory_to_new_stage(
            preserved_journals[previous_stage.name]
        )
        self.current_stage = next_stage
        self.current_stage_number = next_stage.stage_number
        self._restore_preserved_artifacts()
        self._persist_stage_state()

    def _restore_preserved_artifacts(self) -> None:
        """Restore every selected upstream stage, not just the previous one."""
        for number, node_id in sorted(self.selected_stage_nodes.items(), key=lambda item: int(item[0])):
            match = next((
                (stage, node)
                for stage in self.stages
                if self.parse_stage_names(stage.name)[0] == int(number)
                for node in self.journals.get(stage.name, Journal()).nodes
                if str(node.id) == str(node_id)
            ), None)
            if match is None:
                raise ResumeStateError(f"resume manager selected Stage {number} node is missing from its journal")
            self._register_selected_module_artifacts(*match)

    @classmethod
    def from_stage_checkpoint(
        cls,
        checkpoint: Mapping[str, Any],
        *,
        task_desc: str,
        cfg: Any,
        workspace_dir: Path,
        restart_stage: int,
        preserve_current_stage: bool = False,
    ) -> "AgentManager":
        """Restore a stage checkpoint and invalidate only later stages.

        Stage checkpoints are intentionally smaller than the final ``manager.pkl``
        and are written before a process can reach the final persistence block.
        This constructor makes them a first-class recovery boundary for failed
        downstream stages while preserving the same mutation semantics used by
        a completed manager.
        """
        required = {
            "journals",
            "stage_history",
            "task_desc",
            "cfg",
            "workspace_dir",
            "current_stage",
            "action_ledger_path",
            "completed_stages",
            "selected_stage_nodes",
        }
        missing = sorted(required.difference(checkpoint))
        if missing:
            raise ResumeStateError(
                "stage checkpoint is missing required manager state: "
                + ", ".join(missing)
            )
        manager = cls(task_desc, cfg, Path(workspace_dir))
        manager.task_desc = dict(checkpoint["task_desc"])
        validate_research_contract(manager.task_desc)
        manager.cfg = cfg
        manager.workspace_dir = Path(workspace_dir)
        manager.journals = dict(checkpoint["journals"])
        manager.stage_history = list(checkpoint["stage_history"])
        # Stage objects are not separately stored in the checkpoint. Rebuild
        # the preserved stage descriptors from their canonical names and keep
        # the exact current-stage descriptor written by the checkpoint.
        checkpoint_stage = checkpoint["current_stage"]
        manager.stages = []
        for name in manager.journals:
            if name == checkpoint_stage.name:
                manager.stages.append(checkpoint_stage)
                continue
            main_num, main_name, sub_num, sub_name = manager.parse_stage_names(name)
            manager.stages.append(
                Stage(
                    name=name,
                    description=sub_name,
                    goals=manager.main_stage_goals.get(main_num, ""),
                    max_iterations=manager._get_max_iterations(main_num),
                    num_drafts=0,
                    stage_number=main_num,
                )
            )
        manager.current_stage = checkpoint_stage
        manager.current_stage_number = int(checkpoint_stage.stage_number)
        manager.completed_stages = list(checkpoint["completed_stages"])
        manager.selected_stage_nodes = dict(checkpoint["selected_stage_nodes"])
        manager.failure_reason = checkpoint.get("failure_reason")
        manager.max_main_stage = max(1, min(4, int(getattr(cfg, "max_main_stage", 4))))
        manager.probe_mode = False
        manager.real_data_run = True
        manager.main_stage_dict = {
            1: "experimental_analysis",
            2: "resampling_validation",
            3: "falsification_controls",
            4: "sensitivity_validation",
        }
        manager.main_stage_goals = {
            1: """- Build only the core analysis module through the frozen Stage 1A canonical loader
                - Construct the cohort, primary feature/exposure, primary estimand, and minimum model diagnostic
                - Save the analysis-unit table, attrition, primary result, and compact experiment index; do not resample, falsify, run sensitivities, or plot""",
            2: """- Read the frozen Stage 1 analysis-unit artifacts and run only prespecified patient-level resampling or stability validation
                - Use the system bootstrap driver and preserve every resample assignment and result
                - Never rebuild the cohort, change the estimand, run falsification/sensitivity analyses, or plot""",
            3: """- Read frozen upstream artifacts and run only the Research Contract's required falsification tests and negative controls
                - Save raw falsification records and explicit results, including negative or failed outcomes
                - Do not repeat the core model or resampling module and do not plot""",
            4: """- Read frozen upstream artifacts and run only prespecified sensitivity, ablation, and independent-validation analyses
                - Quantify dependence on reasonable analytic perturbations without changing the primary estimand
                - Save raw sensitivity records; final plotting is a separate system step after this module completes""",
        }
        manager.action_ledger = EvidenceLedger(
            Path(checkpoint["action_ledger_path"])
        )
        os.environ["AI_SCIENTIST_ACTION_LEDGER"] = str(manager.action_ledger.path)
        if preserve_current_stage:
            next_task = json.loads(task_desc)
            validate_research_contract(next_task)
            if next_task.get(RESEARCH_CONTRACT_KEY) != manager.task_desc.get(RESEARCH_CONTRACT_KEY):
                raise ResumeStateError("interruption recovery requires the unchanged Research Contract")
            actual_stage = manager.parse_stage_names(manager.current_stage.name)[0]
            if actual_stage != int(restart_stage):
                raise ResumeStateError("interruption checkpoint does not match the requested stage")
            if manager.current_stage.name not in manager.journals:
                raise ResumeStateError("interruption checkpoint is missing its current journal")
            manager.task_desc = next_task
            manager.failure_reason = None
            # Preserve work already spent. If the new smaller budget has
            # already been consumed, allow one worker batch before re-evaluation.
            used = sum(not getattr(n, "is_seed_node", False)
                       for n in manager.journals[manager.current_stage.name].nodes)
            manager.current_stage.max_iterations = max(
                int(manager._get_max_iterations(actual_stage)),
                used + int(cfg.agent.num_workers),
            )
            old_ledger = Path(checkpoint["action_ledger_path"])
            new_ledger = Path(cfg.log_dir) / "action_ledger.json"
            new_ledger.parent.mkdir(parents=True, exist_ok=True)
            if old_ledger.is_file() and old_ledger != new_ledger:
                new_ledger.write_bytes(old_ledger.read_bytes())
            manager.action_ledger = EvidenceLedger(new_ledger)
            os.environ["AI_SCIENTIST_ACTION_LEDGER"] = str(new_ledger)
            manager._restore_preserved_artifacts()
            manager._persist_stage_state()
            return manager
        manager.resume_for_scientific_mutation(
            task_desc=task_desc,
            cfg=cfg,
            workspace_dir=Path(workspace_dir),
            restart_stage=int(restart_stage),
        )
        return manager

    def _get_max_iterations(self, stage_number: int) -> int:
        """Get max iterations for a stage from config or default"""
        return getattr(
            self.cfg.agent.stages,
            f"stage{stage_number}_max_iters",
            self.cfg.agent.steps,
        )

    def _get_task_desc_str(self):
        task_desc = """You are an ambitious AI researcher who is looking to publish a paper that will contribute significantly to the field.
You have an idea and you want to conduct creative experiments to gain scientific insights.
Your aim is to run experiments to gather sufficient results for a top conference paper.
Your research idea:\n\n
"""
        task_desc += (
            "Title:\n"
            + self.task_desc["Title"]
            + "\n"
            + "Abstract:\n"
            + self.task_desc["Abstract"]
            + "\n"
            + "Short Hypothesis:\n"
            + self.task_desc["Short Hypothesis"]
            + "\n"
        )
        if hasattr(self, "action_ledger"):
            task_desc += (
                "Persistent evidence/action ledger (binding across stages):\n"
                + self.action_ledger.prompt_context()
                + "\n"
            )
        if "Code" in self.task_desc:
            task_desc += "Code To Use:\n" + self.task_desc["Code"] + "\n"
        task_desc += (
            "Research Contract (pre-experiment, binding):\n"
            + json.dumps(
                self.task_desc[RESEARCH_CONTRACT_KEY],
                indent=2,
                ensure_ascii=True,
            )
            + "\n"
        )
        data_card_value = os.environ.get("AI_SCIENTIST_DATA_CARD_PATH")
        if data_card_value:
            data_card_path = Path(data_card_value).expanduser().resolve()
            if not data_card_path.is_file():
                raise FileNotFoundError(
                    f"validated dataset card is missing: {data_card_path}"
                )
            data_card = json.loads(data_card_path.read_text(encoding="utf-8"))
            task_desc += (
                "Validated Dataset Card (generated once; reuse in every stage):\n"
                + json.dumps(data_card, indent=2, ensure_ascii=True)
                + "\nUse its semantic roles and relationships when choosing columns. "
                "Every referenced column has already passed exact existence validation; "
                "do not replace those references with guessed fields.\n"
            )
        prepared_dir = os.environ.get("AI_SCIENTIST_PREPARED_DATA_DIR")
        if prepared_dir:
            contract_path = Path(prepared_dir) / "data_contract.json"
            prepared_contract = json.loads(contract_path.read_text(encoding="utf-8"))
            source_names = [
                source["name"] for source in prepared_contract.get("sources", [])
            ]
            task_desc += (
                "Stage 1A canonical data gate (completed and immutable):\n"
                f"- bundle_dir: {prepared_dir}\n"
                f"- canonical source names: {json.dumps(source_names)}\n"
                "- New analysis modules must import load_analysis_inputs from "
                "ai_scientist.analysis_runtime and request logical artifacts such as "
                "primary_anndata, scanpy_qc, scanpy_preprocessed, and scvi_integrated\n"
                "- Stages 2-4 must not reopen source files; they consume frozen "
                "registered upstream module artifacts with load_analysis_inputs\n"
                "- no stage may read original source paths directly or change the "
                "identifier mapping\n"
                "- for patient-level joins use canonical_patient_id; for cell-level "
                "joins preserve cellID (or another declared cell-level key) together "
                "with canonical_patient_id\n"
                "- never merge two cell-level tables on canonical_patient_id alone: "
                "validate join cardinality and row counts before inference\n"
                "- schema_audit.json, join_audit.csv, identifier_membership.csv, "
                "data_contract.json, attrition_audit.json, and "
                "provenance_manifest.json are binding Stage 1A evidence\n"
            )
            schema_path = Path(prepared_dir) / "schema_audit.json"
            try:
                schema_sources = json.loads(schema_path.read_text(encoding="utf-8")).get(
                    "sources", []
                )
            except (OSError, json.JSONDecodeError):
                schema_sources = []
            if schema_sources:
                task_desc += "Canonical schema summary (binding; do not guess column names):\n"
                for source in schema_sources:
                    columns = source.get("columns", [])
                    key_columns = [
                        column
                        for column in columns
                        if column in {
                            "canonical_patient_id",
                            "SampleID",
                            "sampleID",
                            "cellID",
                            "clonotype",
                            "sub_cell_type",
                        }
                    ]
                    preview = list(dict.fromkeys(key_columns + columns[:40]))
                    task_desc += (
                        f"- {source.get('name')}: identifier="
                        f"{source.get('resolved_identifier_column')}; columns="
                        f"{json.dumps(preview, ensure_ascii=True)}\n"
                    )
        return task_desc

    def _create_initial_stage(self):
        """Create the initial stage configuration"""
        self.current_stage_number += 1
        initial_stage = Stage(
            name=f"1_{self.main_stage_dict[1]}_1_preliminary",
            description="preliminary",
            goals=self.main_stage_goals[1],
            max_iterations=self._get_max_iterations(self.current_stage_number),
            num_drafts=self.cfg.agent.search.num_drafts,
            stage_number=self.current_stage_number,
        )

        self.stages.append(initial_stage)
        self.current_stage = initial_stage
        self.journals[initial_stage.name] = Journal()

    def _curate_task_desc(self, stage: Stage) -> str:
        task_desc = self._get_task_desc_str()

        if stage.name.startswith("3_"):
            if isinstance(self.task_desc["Experiments"], list):
                if isinstance(self.task_desc["Experiments"][0], str):
                    experiment_str = "\n".join(self.task_desc["Experiments"])
                elif isinstance(self.task_desc["Experiments"][0], dict):
                    experiment_str = "\n".join(
                        [
                            f"{k}: {v}"
                            for d in self.task_desc["Experiments"]
                            for k, v in d.items()
                        ]
                    )
            elif isinstance(self.task_desc["Experiments"], str):
                experiment_str = self.task_desc["Experiments"]
            else:
                raise ValueError(
                    f"Experiments is not a list or string: {self.task_desc['Experiments']}"
                )
            task_desc += "Experiment Plan: " + experiment_str + "\n"
        elif stage.name.startswith("4_"):
            if isinstance(self.task_desc["Risk Factors and Limitations"], list):
                risk_factors_str = "\n".join(
                    self.task_desc["Risk Factors and Limitations"]
                )
            else:
                risk_factors_str = self.task_desc["Risk Factors and Limitations"]
            task_desc += "Risk Factors and Limitations: " + risk_factors_str + "\n"

        return task_desc

    def _save_checkpoint(self):
        """Save the current state of the experiment"""
        if self.current_stage is None:
            self._persist_stage_state()
            return
        stage_name = "stage_" + self.current_stage.name
        save_path = (
            Path(self.workspace_dir).parent
            / "logs"
            / Path(self.workspace_dir).name
            / stage_name
            / "checkpoint.pkl"
        )
        checkpoint = {
            "journals": self.journals,
            "stage_history": self.stage_history,
            "task_desc": self.task_desc,
            "cfg": self.cfg,
            "workspace_dir": self.workspace_dir,
            "current_stage": self.current_stage,
            "action_ledger_path": str(self.action_ledger.path),
            "completed_stages": list(self.completed_stages),
            "selected_stage_nodes": dict(self.selected_stage_nodes),
            "failure_reason": self.failure_reason,
        }
        print("Saving checkpoint to ", save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        temporary = save_path.with_suffix(".pkl.tmp")
        with open(temporary, "wb") as f:
            pickle.dump(checkpoint, f)
        temporary.replace(save_path)
        self._persist_stage_state()

    def _persist_stage_state(self) -> None:
        """Persist the controller's explicit completion state outside pickle."""
        path = Path(self.cfg.log_dir) / "stage_completion.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(path.suffix + ".tmp")
        temporary.write_text(
            json.dumps(
                {
                    "real_data_run": self.real_data_run,
                    "probe_mode": self.probe_mode,
                    "max_main_stage": self.max_main_stage,
                    "completed_stages": list(self.completed_stages),
                    "selected_stage_nodes": {
                        str(key): value
                        for key, value in sorted(self.selected_stage_nodes.items())
                    },
                    "failure_reason": self.failure_reason,
                    "current_stage": (
                        self.current_stage.name if self.current_stage is not None else None
                    ),
                },
                ensure_ascii=True,
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        temporary.replace(path)

    def _carry_memory_to_new_stage(self, previous_journal: Journal) -> Journal:
        """Carry bounded memory across stage boundaries without raw node output."""
        memory_cfg = self.cfg.agent.get("memory", {})
        max_chars = int(memory_cfg.get("long_term_max_chars", 8000))
        latest = next(
            (
                node
                for node in reversed(previous_journal.nodes)
                if not node.is_seed_node
            ),
            previous_journal.nodes[-1] if previous_journal.nodes else None,
        )
        carried = previous_journal.long_term_memory
        carried_ids = list(previous_journal.long_term_node_ids)
        if latest is not None and latest.id not in carried_ids:
            event = previous_journal._format_memory_event(latest, max_chars // 2)
            carried = previous_journal._truncate_memory(
                carried + ("\n\n" if carried else "") + event,
                max_chars,
            )
            carried_ids.append(latest.id)
        carried_ids.extend(
            node.id for node in previous_journal.nodes if node.id not in carried_ids
        )
        return Journal(
            long_term_memory=carried,
            long_term_node_ids=carried_ids,
            deduplicate_code=previous_journal.deduplicate_code,
        )

    def _create_agent_for_stage(self, stage: Stage) -> ParallelAgent:
        """Create a ParallelAgent configured for the given stage"""
        stage_cfg = self.cfg.copy()
        stage_cfg.agent.search.num_drafts = stage.num_drafts
        task_desc = self._curate_task_desc(stage)

        (
            main_stage,
            main_stage_name,
            sub_stage_num,
            sub_stage_name,
        ) = self.parse_stage_names(stage.name)
        task_desc = f"{task_desc}\n\nCurrent Main Stage: {main_stage_name}\n"
        task_desc += f"Sub-stage: {sub_stage_num} - {sub_stage_name}\n"
        task_desc += f"Sub-stage goals: {stage.goals}"
        print("Checking task_desc inside _create_agent_for_stage")
        print(task_desc)

        if main_stage == 2:
            stage1_substages = [s for s in self.stages if s.name.startswith("1_")]
            if not stage1_substages:
                raise ValueError(f"No stage 1 substages found in {self.stages}")
            best_stage1_node = self._get_best_implementation(stage1_substages[-1].name)
            best_stage2_node = None
            best_stage3_node = None
        elif main_stage == 3:
            stage2_substages = [s for s in self.stages if s.name.startswith("2_")]
            if not stage2_substages:
                raise ValueError(f"No stage 2 substages found in {self.stages}")
            best_stage2_node = self._get_best_implementation(stage2_substages[-1].name)
            best_stage1_node = None
            best_stage3_node = None
        elif main_stage == 4:
            # Use the last (sub-)stage's best node
            stage3_substages = [s for s in self.stages if s.name.startswith("3_")]
            if stage3_substages:
                last_substage = stage3_substages[-1]
                best_stage3_node = self._get_best_implementation(last_substage.name)
                best_stage2_node = None
                best_stage1_node = None
            else:
                raise ValueError(f"No stage 3 substages found in {self.stages}")
        else:
            best_stage3_node = None
            best_stage2_node = None
            best_stage1_node = None

        return ParallelAgent(
            task_desc=task_desc,
            cfg=stage_cfg,
            journal=self.journals[stage.name],
            stage_name=stage.name,
            best_stage3_node=best_stage3_node,
            best_stage2_node=best_stage2_node,
            best_stage1_node=best_stage1_node,
            initial_code=(
                self.task_desc.get("Code")
                if main_stage == 1 and not self.journals[stage.name].nodes
                else None
            ),
            evaluation_metrics=(
                self._stage_metric_context(main_stage) if self.real_data_run else None
            ),
        )

    def _stage_metric_context(self, main_stage: int) -> str:
        """Return the binding contract evidence assigned to one real-data module."""
        contract = self.task_desc[RESEARCH_CONTRACT_KEY]
        payload: Dict[str, Any] = {
            "selection_policy": (
                "Select implementations by contract compliance, recomputable artifacts, "
                "and execution quality; never by observed effect magnitude or direction."
            ),
            "primary_metric": contract["primary_metric"],
            "primary_estimand": contract["primary_estimand"],
        }
        if main_stage == 2:
            payload["module_result"] = "prespecified resampling validation"
            payload["resampling_validation_rule"] = contract[
                "resampling_validation_rule"
            ]
        elif main_stage == 3:
            payload["module_result"] = "prespecified falsification and negative controls"
            payload["falsification_tests"] = [
                test
                for test in contract["falsification_tests"]
                if test.get("required") is True
            ]
        elif main_stage == 4:
            payload["module_result"] = "prespecified sensitivity and validation evidence"
            payload["success_criteria"] = contract["success_criteria"]
            payload["failure_criteria"] = contract["failure_criteria"]
        else:
            payload["module_result"] = "contract-defined primary estimate"
            payload["full_data_decision_rule"] = contract["full_data_decision_rule"]
        return json.dumps(payload, ensure_ascii=True, indent=2)

    def _parse_vlm_feedback(self, node: Node) -> str:
        """Parse the feedback from the VLM"""
        if len(node.plot_analyses) > 0:
            feedback = f"Plot analyses: {node.plot_analyses[0]['analysis']}\n"
        else:
            feedback = "No plot analyses found\n"
            logger.warning(
                f"No plot analyses found for node {node.id} during stage {self.current_stage.name}"
            )
        feedback += f"VLM Feedback Summary: {node.vlm_feedback_summary}\n"
        return feedback

    def _scientifically_ready(self, node: Any, stage_name: str | None = None) -> bool:
        """Return whether a node is free of blocking pipeline anomalies.

        The historical name is retained for compatibility. Scientific validity
        and follow-up suggestions are advisory and never decide advancement.
        """
        reflection = getattr(node, "reflection", None)
        if not reflection or reflection.get("validity") == "disabled":
            local_ready = True
        else:
            gated = (
                reflection
                if "stage_valid" in reflection and stage_name is None
                else apply_stage_action_gate(reflection, stage_name)
            )
            local_ready = bool(gated.get("stage_valid"))
        if not local_ready:
            return False
        return True

    def _is_terminal_scientific_outcome(self, node: Any) -> bool:
        reflection = getattr(node, "reflection", None) or {}
        if "terminal_valid" in reflection:
            valid = bool(reflection["terminal_valid"])
        else:
            valid = bool(
                reflection.get("terminal_scientific_outcome")
            )
        return valid

    def _sync_action_ledger(self, stage: Stage, journal: Journal) -> None:
        """Merge every non-buggy node reflection without deleting old obligations."""
        ledger = getattr(self, "action_ledger", None)
        if ledger is None:
            return
        for node in journal.good_nodes:
            reflection = getattr(node, "reflection", None) or {}
            if not reflection or reflection.get("validity") == "disabled":
                continue
            roots = [Path(self.cfg.log_dir), Path(self.workspace_dir)]
            result_dir = getattr(node, "exp_results_dir", None)
            if result_dir:
                roots.insert(0, Path(result_dir))
            ledger.ingest_reflection(
                reflection,
                stage_name=stage.name,
                node_id=str(getattr(node, "id", "unknown")),
                artifact_roots=roots,
            )

    def _best_ready_node(self, journal: Journal, stage_name: str) -> Optional[Node]:
        main_stage = self.parse_stage_names(stage_name)[0]
        candidates = [
            node
            for node in journal.good_nodes
            if self._scientifically_ready(node, stage_name)
            and (main_stage == 1 or not getattr(node, "is_seed_node", False))
        ]
        if getattr(self, "real_data_run", False):
            terminal = [
                node for node in candidates if self._is_terminal_scientific_outcome(node)
            ]
            if terminal:
                return terminal[-1]
        return (
            journal.get_best_node(cfg=self.cfg, candidate_nodes=candidates)
            if candidates
            else None
        )

    @staticmethod
    def _generated_node_count(journal: Journal) -> int:
        return sum(not getattr(node, "is_seed_node", False) for node in journal.nodes)

    def _register_selected_module_artifacts(self, stage: Stage, node: Node) -> None:
        """Publish a selected module's files to the run-scoped catalog.

        The Stage 1A catalog is immutable preparation evidence.  Full-run
        modules therefore publish into the catalog configured for the current
        run, allowing downstream modules to resolve logical names such as
        ``analysis_units`` without guessing paths or mutating the preparation
        bundle.
        """
        catalog_path = os.environ.get("AI_SCIENTIST_ARTIFACT_CATALOG")
        result_dir = getattr(node, "exp_results_dir", None)
        if not catalog_path or not result_dir:
            logger.warning(
                "Cannot register selected %s artifacts: catalog=%r result_dir=%r",
                stage.name,
                catalog_path,
                result_dir,
            )
            return
        try:
            register_module_artifacts(
                catalog_path,
                result_dir,
                stage_name=stage.name,
            )
        except (ArtifactContractError, OSError, ValueError) as exc:
            # Registration is a required cross-stage handoff.  Surface the
            # failure as a pipeline failure instead of letting the next stage
            # fail later with an opaque missing-artifact error.
            raise ArtifactContractError(
                f"could not register selected {stage.name} artifacts: {exc}"
            ) from exc

    def _mark_stage_completed(self, stage: Stage, node: Node) -> None:
        main_stage = self.parse_stage_names(stage.name)[0]
        if getattr(self, "real_data_run", False):
            self._register_selected_module_artifacts(stage, node)
        if stage.name not in self.completed_stages:
            self.completed_stages.append(stage.name)
        self.selected_stage_nodes[main_stage] = str(node.id)
        reflection = getattr(node, "reflection", None) or {}
        if reflection and reflection.get("validity") != "disabled":
            roots = [Path(self.cfg.log_dir), Path(self.workspace_dir)]
            result_dir = getattr(node, "exp_results_dir", None)
            if result_dir:
                roots.insert(0, Path(result_dir))
            self.action_ledger.ingest_reflection(
                reflection,
                stage_name=stage.name,
                node_id=str(node.id),
                artifact_roots=roots,
            )
        self.failure_reason = None
        self._persist_stage_state()

    def _check_substage_completion(
        self, current_substage: Stage, journal: Journal
    ) -> bool:
        """Check if the current sub-stage is complete"""
        best_node = journal.get_best_node(cfg=self.cfg)
        if not best_node:
            return False, "No best node found"
        if not self._scientifically_ready(best_node, current_substage.name):
            actions = (best_node.reflection or {}).get("blocking_actions", [])
            return False, "Unresolved scientific corrections: " + "; ".join(actions)

        vlm_feedback = self._parse_vlm_feedback(best_node)
        eval_prompt = f"""
        Evaluate if the current sub-stage is complete based on the following evidence:
        1. Figure Analysis:
        {vlm_feedback}

        Requirements for completion:
        - {current_substage.goals}

        Provide a detailed evaluation of completion status.
        """

        try:
            evaluation = query(
                system_message=eval_prompt,
                user_message=None,
                func_spec=stage_completion_eval_spec,
                model=self.cfg.agent.feedback.model,
                temperature=self.cfg.agent.feedback.temp,
            )
            if evaluation["is_complete"]:
                logger.info(
                    f"Stage {current_substage.name} completed: {evaluation['reasoning']}"
                )
                print(
                    f"[green]Stage {current_substage.name} completed: {evaluation['reasoning']}[/green]"
                )
                return True, "Found working implementation"
            else:
                missing = ", ".join(evaluation["missing_criteria"])
                logger.info(
                    f"Stage {current_substage.name} not complete. Missing: {missing}"
                )
                print(
                    f"[yellow]Stage {current_substage.name} not complete. Missing: {missing}[/yellow]"
                )
                return False, "Missing criteria: " + missing
        except Exception as e:
            logger.error(
                f"Error in sub-stage {current_substage.name} completion evaluation: {e}"
            )
            return (
                False,
                f"Error in sub-stage {current_substage.name} completion evaluation",
            )

        # Terminate if max iterations reached
        if len(journal.nodes) >= current_substage.max_iterations:
            logger.info(
                f"Stage {current_substage.name} completed: reached max iterations"
            )
            print(
                f"[green]Stage {current_substage.name} completed: reached max iterations[/green]"
            )
            return True, "Reached max iterations"

        print(f"[green]Stage {current_substage.name} not completed[/green]")
        return False

    def _check_stage_completion(self, stage: Stage) -> bool:
        """Check if current stage is complete based on criteria"""
        journal = self.journals[stage.name]

        if getattr(self, "real_data_run", False):
            generated_count = self._generated_node_count(journal)
            terminal_nodes = [
                node
                for node in journal.good_nodes
                if not getattr(node, "is_seed_node", False)
                and self._scientifically_ready(node, stage.name)
                and self._is_terminal_scientific_outcome(node)
            ]
            if terminal_nodes:
                return True, "Prespecified terminal scientific outcome"

            # A valid, complete module is sufficient to advance.  The search
            # budget remains an upper bound for recovery, not a requirement to
            # spend all iterations after a usable result is available.
            best_node = self._best_ready_node(journal, stage.name)
            if best_node is not None:
                return True, "Found anomaly-free stage-valid module"

            if generated_count < stage.max_iterations:
                return (
                    False,
                    f"Search budget in progress: {generated_count}/{stage.max_iterations} generated nodes",
                )

            best_node = self._best_ready_node(journal, stage.name)
            if best_node is not None:
                return True, "Completed configured search budget with an anomaly-free module"

            self.failure_reason = (
                f"{stage.name} exhausted {stage.max_iterations} generated nodes "
                "without an anomaly-free module result"
            )
            logger.error(self.failure_reason)
            print(f"[red]Experiment ended: {self.failure_reason}[/red]")
            self.current_stage = None
            self._persist_stage_state()
            return True, self.failure_reason

        # A parallel step can add several nodes at once and jump past the
        # configured iteration limit.  For the initial stage, success must take
        # precedence over that limit; otherwise a working implementation found
        # in the final batch is incorrectly reported as a failed stage.
        if stage.stage_number == 1 and any(
            self._scientifically_ready(node, stage.name) for node in journal.good_nodes
        ):
            logger.info(
                f"Stage {stage.name} completed: found working implementation"
            )
            print(
                f"[green]Stage {stage.name} completed: found working implementation[/green]"
            )
            return True, "Found working implementation"

        # Terminate if max iterations reached
        if len(journal.nodes) >= stage.max_iterations:
            logger.info(f"Stage {stage.name} completed: reached max iterations")
            print(
                f"[green]Stage {stage.name} completed: reached max iterations[/green]"
            )
            if stage.stage_number == 1:
                # For initial stage, if it didn't even find a working implementation until max iterations,
                # end gracefully and stop the experiment.
                logger.error(
                    f"Initial stage {stage.name} did not find a working implementation after {stage.max_iterations} iterations. Consider increasing the max iterations or reducing the complexity of the research idea."
                )
                print(
                    f"[red]Experiment ended: Could not find working implementation in initial stage after {stage.max_iterations} iterations[/red]"
                )
                self.current_stage = None  # This will cause the run loop to exit
                return True, "Failed to find working implementation"
            elif self.real_data_run and self._best_ready_node(journal, stage.name) is None:
                logger.error(
                    f"Stage {stage.name} exhausted its budget without a stage-valid node."
                )
                print(
                    f"[red]Experiment ended: {stage.name} has no stage-valid implementation[/red]"
                )
                self.current_stage = None
                return True, "Failed stage validity gate"
            else:
                return True, "Reached max iterations"

        if stage.stage_number == 2:
            best_node = self._best_ready_node(journal, stage.name)
            if not best_node:
                return False, "No scientifically ready node found"
            if best_node == journal.nodes[0]:
                return (
                    False,
                    "No improvement found from the base node (which is the best node from the previous stage)",
                )

            # Normal stage 2 completion check
            vlm_feedback = self._parse_vlm_feedback(best_node)
            if self.real_data_run:
                stage2_requirements = """
                1. The canonical data contract, primary estimand, cohort, and endpoint are unchanged
                2. At least one justified robustness or analysis-setting check is completed with patient-level raw outputs
                3. No unresolved structured-reflection action or major instability remains
                """
            else:
                stage2_requirements = """
                1. Training curves should show stable convergence
                2. Results should be tested on at least two datasets
                3. No major instabilities or issues in the plots
                """
            eval_prompt = f"""
            Evaluate if stage 2 (baseline tuning) is complete based on the following evidence:

            1. Figure Analysis:
            {vlm_feedback}

            2. Datasets Tested: {best_node.datasets_successfully_tested}

            Requirements for completion:
            {stage2_requirements}

            Provide a detailed evaluation of completion status.
            """

            try:
                evaluation = query(
                    system_message=eval_prompt,
                    user_message=None,
                    func_spec=stage_completion_eval_spec,
                    model=self.cfg.agent.feedback.model,
                    temperature=self.cfg.agent.feedback.temp,
                )

                if evaluation["is_complete"]:
                    logger.info(
                        f"Stage {stage.name} completed: {evaluation['reasoning']}"
                    )
                    print(
                        f"[green]Stage {stage.name} completed: {evaluation['reasoning']}[/green]"
                    )
                    return True, "Found working implementation"
                else:
                    missing = ", ".join(evaluation["missing_criteria"])
                    logger.info(f"Stage {stage.name} not complete. Missing: {missing}")
                    print(
                        f"[yellow]Stage {stage.name} not complete. Missing: {missing}[/yellow]"
                    )
                    return False, "Missing criteria: " + missing
            except Exception as e:
                logger.error(f"Error in stage 2 completion evaluation: {e}")
                return False, "Error in stage 2 completion evaluation"

        if stage.stage_number == 3:
            best_node = self._best_ready_node(journal, stage.name)
            if not best_node:
                return False, "No scientifically ready node found"
            if best_node == journal.nodes[0]:
                return (
                    False,
                    "No improvement found from the base node (which is the best node from the previous stage)",
                )
            # Check if there are enough research results
            # Or, we could just let the agent run until max iterations is reached
            # Check if the experiment execution time is too short
            exec_time_minutes = best_node.exec_time / 60
            print(f"[cyan]exec_time_minutes: {exec_time_minutes}[/cyan]")
            if not self.real_data_run and len(self.journals[stage.name].nodes) > (
                self.cfg.agent.stages.stage3_max_iters / 2
            ):
                if exec_time_minutes < self.cfg.exec.timeout / 60 / 2:
                    exec_time_feedback = (
                        f"Implementation works but runs too quickly ({exec_time_minutes:.2f} minutes)."
                        "We have up to 60 minutes available for each experiment."
                        "Make sure to scale up the experiment "
                        "by increasing the number of epochs, using a larger model, or working with bigger datasets."
                        "Given that the current execution time is {exec_time_minutes:.2f} minutes, think about how changing the number of epochs to run, or using a larger model, or working with bigger datasets to run"
                        "will affect the execution time, and make sure to scale up the experiment accordingly."
                    )
                    print(f"[cyan]exec_time_feedback: {exec_time_feedback}[/cyan]")
                    self.journals[stage.name].nodes[
                        -1
                    ].exec_time_feedback = exec_time_feedback
                    return False, exec_time_feedback
        if stage.stage_number == 4:
            # Just let the agent run until max iterations is reached
            pass

        print(f"[green]Stage {stage.name} not completed[/green]")
        return False, "stage not completed"

    def _get_best_implementation(self, stage_name: str) -> Optional[Node]:
        """Get the best implementation from a completed stage"""
        if stage_name not in self.journals:
            return None
        best_node = self._best_ready_node(self.journals[stage_name], stage_name)
        if best_node:
            # Create a clean copy of the node for the next stage
            copied_node = copy.deepcopy(best_node)
            # Reset parent relationship and children
            copied_node.parent = None
            copied_node.children = set()
            return copied_node
        return None

    def _generate_substage_goal(self, main_stage_goal: str, journal: Journal) -> str:
        """Generate the next sub-stage goal based on what has been done so far.

        Args:
            main_stage_goal: The overall goal for the current main stage
            journal: Journal containing the results and progress so far

        Returns:
            str: Specific goals for the next sub-stage
        """
        # Gather current progress metrics
        metrics = self._gather_stage_metrics(journal)
        issues = self._identify_issues(journal)
        progress = self._analyze_progress(journal)

        # Create prompt for the LLM
        prompt = f"""
        Based on the current experimental progress, generate focused goals for the next sub-stage.

        Main Stage Goals:
        {main_stage_goal}

        Current Progress:
        - Total attempts: {metrics['total_nodes']}
        - Successful implementations: {metrics['good_nodes']}
        - Best performance: {metrics['best_metric']['value'] if metrics['best_metric'] else 'N/A'}
        - Convergence status: {progress['convergence_status']}

        Current Issues:
        {json.dumps(issues, indent=2)}

        Recent Changes:
        {json.dumps(progress['recent_changes'], indent=2)}

        Generate specific, actionable sub-stage goals that:
        1. Address current issues and limitations
        2. Build on recent progress
        3. Move towards main stage goals
        4. Are concrete and measurable
        """

        # Define the function specification for the LLM
        substage_goal_spec = FunctionSpec(
            name="generate_substage_goals",
            description="Generate specific goals for the next experimental sub-stage",
            json_schema={
                "type": "object",
                "properties": {
                    "goals": {
                        "type": "string",
                        "description": "Detailed, specific goals for the next sub-stage",
                    },
                    "sub_stage_name": {
                        "type": "string",
                        "description": "The name of the next sub-stage",
                    },
                },
                "required": ["goals", "sub_stage_name"],
            },
        )

        try:
            # Get response from LLM
            response = query(
                system_message=prompt,
                user_message=None,
                func_spec=substage_goal_spec,
                model=self.cfg.agent.feedback.model,
                temperature=self.cfg.agent.feedback.temp,
            )

            # Format the response into a structured goal string
            goal_str = f"""
            {response['goals']}
            """

            return goal_str.strip(), response["sub_stage_name"]

        except Exception as e:
            logger.error(f"Error generating sub-stage goals: {e}")
            # Provide fallback goals if LLM fails
            return f"""
            Sub-stage Goals:
            Continue progress on main stage objectives while addressing current issues.
            """

    def _create_next_substage(
        self, current_substage: Stage, journal: Journal, substage_feedback: str
    ) -> Optional[Stage]:
        """Create the next sub-stage. Ask LLM to come up with the next sub-stage name and goals
        based on what has been done so far.
        """
        main_stage_num, main_stage_name, sub_stage_num, _ = self.parse_stage_names(
            current_substage.name
        )
        main_stage_goal = self.main_stage_goals[main_stage_num]
        sub_stage_goal, sub_stage_name = self._generate_substage_goal(
            main_stage_goal, journal
        )

        return Stage(
            name=f"{main_stage_num}_{main_stage_name}_{sub_stage_num + 1}_{sub_stage_name}",
            description=sub_stage_name,
            goals="Main stage goals:\n"
            + main_stage_goal
            + "\n\nSub-stage goals:\n"
            + sub_stage_goal,
            max_iterations=self._get_max_iterations(main_stage_num),
            num_drafts=0,
            stage_number=current_substage.stage_number + 1,
        )

    def _create_next_main_stage(
        self, current_substage: Stage, journal: Journal
    ) -> Optional[Stage]:
        (
            main_stage_num,
            main_stage_name,
            sub_stage_num,
            sub_stage_name,
        ) = self.parse_stage_names(current_substage.name)
        if main_stage_num >= self.max_main_stage:
            return None
        next_main_stage_name = self.main_stage_dict[main_stage_num + 1]
        sub_stage_num = 1
        sub_stage_name = "first_attempt"
        num_drafts = 0
        stage_number = current_substage.stage_number + 1
        description = f"first_attempt"
        main_stage_goal = self.main_stage_goals[main_stage_num + 1]

        return Stage(
            name=f"{main_stage_num + 1}_{next_main_stage_name}_{sub_stage_num}_{sub_stage_name}",
            description=description,
            goals=main_stage_goal,
            max_iterations=self._get_max_iterations(main_stage_num + 1),
            num_drafts=num_drafts,
            stage_number=stage_number,
        )

    def _advance_to_next_main_stage(self) -> bool:
        """Create the next main stage while carrying the completed journal."""
        previous_stage = self.stages[-1]
        previous_journal = self.journals[previous_stage.name]
        previous_best = (
            self._best_ready_node(previous_journal, previous_stage.name)
            if hasattr(previous_journal, "good_nodes")
            else previous_journal.get_best_node(cfg=self.cfg)
            if hasattr(previous_journal, "get_best_node")
            else None
        )
        if self._is_terminal_scientific_outcome(previous_best):
            logger.info(
                "Prespecified terminal scientific gate reached; skipping "
                "inapplicable inferential stages."
            )
            self.current_stage = None
            return False
        next_main_stage = self._create_next_main_stage(
            previous_stage, previous_journal
        )
        if next_main_stage is None:
            logger.info(f"Completed stage: {self.current_stage.name}")
            logger.info("No more stages to run -- exiting the loop...")
            self.current_stage = None
            return False

        self.stage_history.append(
            StageTransition(
                from_stage=previous_stage.name,
                to_stage=next_main_stage.name,
                reason=f"Moving to {next_main_stage.description}",
                config_adjustments={},
            )
        )
        self.stages.append(next_main_stage)
        self.journals[next_main_stage.name] = self._carry_memory_to_new_stage(
            previous_journal
        )
        self.current_stage = next_main_stage
        return True

    def run(self, exec_callback, step_callback=None):
        """Run the experiment through generated stages"""
        while self.current_stage:  # Main stage loop
            main_stage = self.parse_stage_names(self.current_stage.name)[0]
            print(f"[green]Starting main stage: {main_stage}[/green]")
            print(f"[cyan]Goals: {self.current_stage.goals}[/cyan]")

            current_substage = self.current_stage
            while current_substage:  # Sub-stage loop
                print(f"[green]Starting sub-stage: {current_substage.name}[/green]")

                with self._create_agent_for_stage(current_substage) as agent:
                    # Initialize with best result from previous sub-stage if available
                    if self.stage_history and not self.journals[self.current_stage.name].nodes:
                        prev_stage = self.stage_history[-1].from_stage
                        print(f"[cyan]prev_stage: {prev_stage}[/cyan]")
                        print(f"[cyan]self.stage_history: {self.stage_history}[/cyan]")
                        prev_best = self._get_best_implementation(prev_stage)
                        if prev_best:
                            prev_best.is_seed_node = True
                            self.journals[self.current_stage.name].append(prev_best)
                        else:
                            print(
                                f"[red]No previous best implementation found for {self.current_stage.name}. Something went wrong so finishing the experiment...[/red]"
                            )
                            self.current_stage = None
                            current_substage = None
                            break

                    # Run until sub-stage completion
                    while True:
                        try:
                            agent.step(exec_callback)
                        except SearchExhaustedError as exc:
                            # A search policy can legitimately run out of
                            # expandable branches before its nominal budget
                            # (for example after all candidate roots reach the
                            # breadth limit).  Treat that as a bounded stage
                            # termination instead of spinning forever on empty
                            # worker submissions.
                            logger.warning(
                                "Search exhausted in %s: %s",
                                current_substage.name,
                                exc,
                            )
                            best_node = self._best_ready_node(
                                self.journals[current_substage.name],
                                current_substage.name,
                            )
                            if best_node is not None:
                                self._mark_stage_completed(current_substage, best_node)
                                current_substage = None
                            else:
                                self.failure_reason = (
                                    f"{current_substage.name} exhausted its search "
                                    "branches without an anomaly-free result"
                                )
                                self.current_stage = None
                                self._persist_stage_state()
                                current_substage = None
                            break
                        # Persist completed node work before summary/API calls
                        # so scheduler interruption can resume this exact stage.
                        self._save_checkpoint()
                        if step_callback:
                            step_callback(
                                current_substage, self.journals[current_substage.name]
                            )

                        # First check if main stage is complete
                        (
                            main_stage_complete,
                            main_stage_feedback,
                        ) = self._check_stage_completion(current_substage)
                        print(
                            f"[cyan]Feedback from _check_stage_completion: {main_stage_feedback}[/cyan]"
                        )
                        if main_stage_complete:
                            # Statistical real-data modules own their explicit
                            # resampling. Do not rerun every module under arbitrary
                            # seeds or plot every candidate. Plot once after Stage 4.
                            if (
                                self.current_stage is not None
                                and main_stage in [1, 2, 3, 4]
                                and not self.probe_mode
                            ):
                                best_node = self._best_ready_node(
                                    self.journals[current_substage.name],
                                    current_substage.name,
                                )
                                if best_node:
                                    if self._is_terminal_scientific_outcome(best_node):
                                        print(
                                            "Prespecified terminal feasibility gate "
                                            "reached; later analysis modules are inapplicable."
                                        )
                                    elif self.real_data_run:
                                        if main_stage == 4:
                                            # Persist the analytical stage before
                                            # entering the optional reporting
                                            # step.  A plotting/provider failure
                                            # must leave a resumable Stage-4
                                            # checkpoint instead of rolling the
                                            # whole run back to Stage 3.
                                            self._mark_stage_completed(
                                                current_substage, best_node
                                            )
                                            # Keep a stage-4 recovery boundary
                                            # before entering the optional
                                            # plotting/reporting process.  The
                                            # analytical artifacts are already
                                            # immutable at this point, so a
                                            # plotting-provider failure must be
                                            # resumable without rerunning Stage 1-3.
                                            self._save_checkpoint()
                                            agent._run_final_real_data_plotting(
                                                best_node
                                            )
                                            if step_callback:
                                                step_callback(
                                                    current_substage,
                                                    self.journals[current_substage.name],
                                                )
                                            print(
                                                "Final real-data plotting completed "
                                                "from the archived module chain."
                                            )
                                    else:
                                        seed_nodes = agent._run_multi_seed_evaluation(
                                            best_node
                                        )
                                        if step_callback:
                                            step_callback(
                                                current_substage,
                                                self.journals[current_substage.name],
                                            )
                                        agent._run_plot_aggregation(best_node, seed_nodes)
                                        if step_callback:
                                            step_callback(
                                                current_substage,
                                                self.journals[current_substage.name],
                                            )
                                        print(
                                            f"Stage {current_substage.name} multi-seed eval done."
                                        )
                                    if not (
                                        self.real_data_run and main_stage == 4
                                    ):
                                        self._mark_stage_completed(
                                            current_substage, best_node
                                        )
                                else:
                                    logger.error(
                                        f"No best node found for {current_substage.name} during multi-seed eval, something went wrong so finishing the experiment..."
                                    )
                                    self.current_stage = None
                                    current_substage = None
                                    break

                            elif self.current_stage is not None:
                                best_node = self._best_ready_node(
                                    self.journals[current_substage.name],
                                    current_substage.name,
                                )
                                if best_node is None:
                                    self.failure_reason = (
                                        f"{current_substage.name} completed without an "
                                        "anomaly-free selected node"
                                    )
                                    self.current_stage = None
                                    self._persist_stage_state()
                                    current_substage = None
                                    break
                                self._mark_stage_completed(current_substage, best_node)

                            # Exit the loop to move to next main stage
                            current_substage = None
                            break

                        (
                            substage_complete,
                            substage_feedback,
                        ) = self._check_substage_completion(
                            current_substage, self.journals[current_substage.name]
                        )

                        if substage_complete:
                            # Create next sub-stage
                            next_substage = self._create_next_substage(
                                current_substage,
                                self.journals[current_substage.name],
                                substage_feedback,
                            )
                            if next_substage:
                                # Record sub-stage transition
                                self.stage_history.append(
                                    StageTransition(
                                        from_stage=current_substage.name,
                                        to_stage=next_substage.name,
                                        reason=substage_feedback,
                                        config_adjustments={},
                                    )
                                )

                                # Setup new sub-stage
                                self.stages.append(next_substage)
                                self.journals[next_substage.name] = (
                                    self._carry_memory_to_new_stage(
                                        self.journals[current_substage.name]
                                    )
                                )
                                current_substage = next_substage
                            else:
                                # If no next sub-stage could be created, end this main stage
                                current_substage = None
                            break
            self._save_checkpoint()
            # Main stage complete - create next main stage
            if self.current_stage:
                self._advance_to_next_main_stage()

    def _create_stage_analysis_prompt(
        self,
        previous_stages: List[Stage],
        previous_results: Optional[Dict[str, Any]],
        is_initial_stage: bool,
    ) -> str:
        """Create detailed prompt to determine next stage configuration"""
        prompt_parts = [
            f"Task Description: {self._curate_task_desc(previous_stages[-1])}",
            f"Current Stage Number: {previous_stages[-1].stage_number}",
        ]

        if previous_stages:
            stage_history = "\n".join(
                f"Stage {i+1}: {stage.name} - {stage.description}"
                for i, stage in enumerate(previous_stages)
            )
            prompt_parts.append(f"Previous Stages:\n{stage_history}")

        if previous_results:
            # Format node summaries
            if "node_summaries" in previous_results["metrics"]:
                summaries = "\n".join(
                    f"Node {i}: {summary}"
                    for i, summary in enumerate(
                        previous_results["metrics"]["node_summaries"]
                    )
                )
                prompt_parts.append(f"Node Analysis:\n{summaries}")

            # Format VLM feedback and plot analysis
            if "plot_insights" in previous_results:
                plot_insights = previous_results["plot_insights"]
                prompt_parts.append("Visual Analysis Findings:")
                for analysis in plot_insights["analyses"]:
                    prompt_parts.append(f"- {analysis['analysis']}")

            # Format other metrics and findings
            metrics_summary = (
                f"Progress Summary:\n"
                f"- Total attempts: {previous_results['metrics']['total_nodes']}\n"
                f"- Successful implementations: {previous_results['metrics']['good_nodes']}\n"
                f"- Failed attempts: {previous_results['metrics']['buggy_nodes']}\n"
                f"- Best performance: {previous_results['metrics']['best_metric']['value'] if previous_results['metrics']['best_metric'] else 'N/A'}\n"
                f"- Issues identified: {', '.join(previous_results['issues'])}\n"
                f"- Progress status: {previous_results['progress']['convergence_status']}"
            )
            prompt_parts.append(metrics_summary)

            # Save stage transition analysis to notes directory
            base_dir = Path(self.workspace_dir).parent.parent
            run_name = Path(self.workspace_dir).name
            notes_dir = (
                base_dir
                / "logs"
                / run_name
                / "notes"
                / f"stage_{stage_number-1}_to_{stage_number}"
            )
            notes_dir.mkdir(parents=True, exist_ok=True)

            analysis_data = {
                "stage_transition": {
                    "from_stage": stage_number - 1,
                    "to_stage": stage_number,
                    "is_initial_stage": is_initial_stage,  # Add flag for initial stage
                    "metrics_summary": metrics_summary,
                    "node_summaries": previous_results["metrics"].get(
                        "node_summaries", []
                    ),
                    "plot_insights": previous_results.get("plot_insights", {}),
                    "issues": previous_results["issues"],
                    "progress": previous_results["progress"],
                }
            }

            with open(notes_dir / "stage_transition_analysis.json", "w") as f:
                json.dump(analysis_data, f, indent=2)

        prompt_parts.append(
            "Based on the above comprehensive analysis, determine the appropriate "
            "configuration for the next experimental stage. Consider:\n"
            "1. Visual analysis insights from plots\n"
            "2. Individual node performance and patterns\n"
            "3. Overall progress and convergence status\n"
            "4. Identified issues and challenges\n\n"
            "Include:\n"
            "1. Stage name (brief, descriptive)\n"
            "2. Detailed description of the stage's purpose\n"
            "3. Specific, measurable goals\n"
            "4. Maximum iterations needed\n"
            "5. Success metric threshold (if applicable)"
        )

        return "\n\n".join(prompt_parts)

    def parse_stage_names(self, stage_name: str) -> Tuple[int, str, int, str]:
        """Parse stage name into main stage number, main stage name,
        sub-stage number, and sub-stage name"""
        # Find the two numbers in the current stage name
        numbers = [int(n) for n in re.findall(r"\d+", stage_name)]

        main_stage = numbers[0]
        sub_stage_num = numbers[1]
        # Extract main_stage_name (everything between the two numbers)
        parts = re.split(r"\d+", stage_name)[1:-1]
        main_stage_name = "_".join(p.strip("_") for p in parts if p.strip("_"))
        # Extract sub_stage_name (everything after the second number)
        sub_stage_name = re.split(r"\d+", stage_name)[-1].strip("_")

        return main_stage, main_stage_name, sub_stage_num, sub_stage_name

    def _save_stage_summary(
        self, current_results: Dict[str, Any], evaluation: Dict[str, Any]
    ):
        """Save comprehensive stage completion summary"""
        base_dir = Path(self.workspace_dir).parent.parent
        run_name = Path(self.workspace_dir).name
        notes_dir = (
            base_dir
            / "logs"
            / run_name
            / "notes"
            / f"stage_{self.current_stage.stage_number}_complete"
        )
        notes_dir.mkdir(parents=True, exist_ok=True)

        completion_data = {
            "stage_completion": {
                "stage_number": self.current_stage.stage_number,
                "stage_name": self.current_stage.name,
                "final_metrics": current_results["metrics"],
                "identified_issues": current_results["issues"],
                "progress_analysis": current_results["progress"],
                "plot_insights": current_results.get("plot_insights", {}),
                "progression_evaluation": {
                    "ready_for_next_stage": evaluation["ready_for_next_stage"],
                    "reasoning": evaluation["reasoning"],
                    "recommendations": evaluation["recommendations"],
                    "suggested_focus": evaluation["suggested_focus"],
                },
            }
        }

        with open(notes_dir / "stage_completion_summary.json", "w") as f:
            json.dump(completion_data, f, indent=2)

    def _get_response(self, prompt: str) -> Dict[str, Any]:
        """Get structured response from LLM for stage configuration.

        Args:
            prompt: The analysis prompt to send to the LLM

        Returns:
            Dictionary containing stage configuration with keys:
            - name: str
            - description: str
            - goals: List[str]
            - max_iterations: int
            - success_metric_threshold: Optional[float]
        """
        stage_config_spec = {
            "name": "generate_stage_config",
            "json_schema": {
                "type": "object",
                "properties": {
                    "name": {
                        "type": "string",
                        "description": "Brief, descriptive name for the stage",
                    },
                    "description": {
                        "type": "string",
                        "description": "Detailed description of the stage's purpose",
                    },
                    "goals": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "List of specific, measurable goals for this stage",
                    },
                    "max_iterations": {
                        "type": "integer",
                        "description": "Maximum number of iterations to run in this stage",
                    },
                },
                "required": ["name", "description", "goals", "max_iterations"],
            },
            "description": "Generate configuration for the next experimental stage",
        }

        try:
            response = query(
                system_message=prompt,
                user_message=None,
                func_spec=stage_config_spec,
                model=self.cfg.agent.feedback.model,
                temperature=self.cfg.agent.feedback.temp,
            )
            return response

        except Exception as e:
            logger.error(f"Error getting LLM response: {e}")
            # Provide a fallback configuration in case of errors
            return {
                "name": "fallback_stage",
                "description": "Fallback stage due to LLM error",
                "goals": ["Recover from error and continue execution"],
                "max_iterations": 3,
                "success_metric_threshold": None,
            }

    def _gather_stage_metrics(self, journal: Journal) -> Dict[str, Any]:
        """Gather detailed metrics and analysis from the stage's nodes"""
        metrics = {
            "total_nodes": len(journal.nodes),
            "good_nodes": len(journal.good_nodes),
            "buggy_nodes": len(journal.buggy_nodes),
            "best_metric": None,
            "node_summaries": [],
            "vlm_feedback": [],
        }

        # Gather individual node summaries
        for node in journal.nodes:
            if hasattr(node, "_agent"):
                node_summary = node._agent._generate_node_summary(node)
                metrics["node_summaries"].append(node_summary)

        # Get VLM feedback from plot analysis
        for node in journal.good_nodes:
            if hasattr(node, "_vlm_feedback"):
                metrics["vlm_feedback"].append(node._vlm_feedback)

        best_node = journal.get_best_node(cfg=self.cfg)
        if best_node:
            metrics["best_metric"] = {
                "value": best_node.metric.value,
                "name": (
                    best_node.metric.name
                    if hasattr(best_node.metric, "name")
                    else "validation_metric"
                ),
                "maximize": (
                    best_node.metric.maximize
                    if hasattr(best_node.metric, "maximize")
                    else False
                ),
                "analysis": (
                    best_node.analysis if hasattr(best_node, "analysis") else None
                ),
            }

        return metrics

    def _identify_issues(self, journal: Journal) -> List[str]:
        """Identify systemic issues and challenges from the current stage's results"""
        issues = []

        # Look for patterns in leaf nodes (endpoints of improvement attempts)
        leaf_nodes = [n for n in journal.nodes if n.is_leaf]
        buggy_leaves = [n for n in leaf_nodes if n.is_buggy]

        # If we have buggy leaf nodes, it means we couldn't fix some issues
        if buggy_leaves:
            # Group similar issues
            error_patterns = {}
            for node in buggy_leaves:
                if hasattr(node, "analysis"):
                    # Use the error message as key to group similar issues
                    error_patterns.setdefault(node.analysis, []).append(node.id)

            # Report persistent issues
            for error_msg, node_ids in error_patterns.items():
                if len(node_ids) >= 2:  # If same error occurs multiple times
                    issues.append(f"Persistent issue in nodes {node_ids}: {error_msg}")

        # Include VLM-identified systemic issues
        vlm_issues = set()  # Use set to avoid duplicate issues
        for node in journal.good_nodes:
            if hasattr(node, "_vlm_feedback"):
                vlm_feedback = node._vlm_feedback
                if isinstance(vlm_feedback, dict):
                    # Look for systemic issues identified by VLM
                    if "systemic_issues" in vlm_feedback:
                        vlm_issues.update(vlm_feedback["systemic_issues"])
                    # Look for recurring patterns in plot analysis
                    if "plot_analyses" in vlm_feedback:
                        for analysis in vlm_feedback["plot_analyses"]:
                            if "limitation" in analysis.get("type", "").lower():
                                vlm_issues.add(
                                    f"VLM (Node {node.id}): {analysis['analysis']}"
                                )

        issues.extend(list(vlm_issues))

        return issues

    def _analyze_progress(self, journal: Journal) -> Dict[str, Any]:
        """Analyze progress and convergence in the current stage"""
        progress = {
            "iterations_completed": len(journal.nodes),
            "improvements_found": 0,
            "convergence_status": "not_converged",
            "improvement_trend": [],
            "recent_changes": [],
        }

        # Analyze recent changes
        recent_nodes = journal.nodes[-3:] if len(journal.nodes) >= 3 else journal.nodes
        for node in recent_nodes:
            if not node.is_buggy:
                change = {
                    "node_id": node.id,
                    "metric": node.metric.value,
                    "parent_id": node.parent.id if node.parent else None,
                    "analysis": node.analysis if hasattr(node, "analysis") else None,
                }
                progress["recent_changes"].append(change)

        return progress

    def _evaluate_stage_progression(
        self, current_stage: Stage, previous_results: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Evaluate whether experiment is ready for next stage"""

        eval_prompt = f"""
        Evaluate whether the current experimental stage should progress to the next stage.
        Consider all available evidence holistically:

        Current Stage Information:
        - Name: {current_stage.name}
        - Description: {current_stage.description}
        - Goals: {', '.join(current_stage.goals) if isinstance(current_stage.goals, list) else current_stage.goals}

        Performance Metrics:
        {json.dumps(previous_results.get('metrics', {}), indent=2)}

        Identified Issues:
        {json.dumps(previous_results.get('issues', []), indent=2)}

        Progress Analysis:
        {json.dumps(previous_results.get('progress', {}), indent=2)}

        Expected Stage Progression:
        1. Initial Implementation: Focus on basic working implementation
        2. Baseline Tuning: Systematic optimization of core parameters
        3. Creative Research: Novel improvements and approaches
        4. Ablation Studies: Systematic component analysis

        Consider factors like:
        - Progress toward stage goals
        - Performance trends and stability
        - Quality and reliability of results
        - Understanding of the problem
        - Presence of systematic issues
        - Convergence indicators
        - Readiness for next stage challenges

        Provide a holistic evaluation of whether the experiment should:
        1. Progress to next stage
        2. Continue current stage with specific focus
        3. Extend current stage with modifications
        """

        try:
            evaluation = query(
                system_message=eval_prompt,
                user_message=None,
                func_spec=stage_progress_eval_spec,
                model=self.cfg.agent.feedback.model,
                temperature=self.cfg.agent.feedback.temp,
            )

            # Log the evaluation for transparency
            logger.info(
                f"Stage progression evaluation:\n{json.dumps(evaluation, indent=2)}"
            )

            return evaluation

        except Exception as e:
            logger.error(f"Error in stage progression evaluation: {e}")
            return {
                "ready_for_next_stage": False,
                "reasoning": "Error in evaluation process - continuing current stage",
                "recommendations": [
                    "Address evaluation error",
                    "Continue current approach",
                ],
                "suggested_focus": "Maintain current direction while resolving evaluation issues",
            }
