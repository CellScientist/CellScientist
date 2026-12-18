from concurrent.futures import ProcessPoolExecutor
from typing import List, Optional, Set, Any, Callable, cast, Dict, Mapping, Tuple
import random
import subprocess
import os
from queue import Queue
import logging
import humanize
from .backend import FunctionSpec, compile_prompt_to_md, query
from .interpreter import ExecutionResult
from .journal import Journal, Node
from .utils import data_preview
from .utils.config import Config
from .utils.metric import MetricValue, WorstMetricValue
from .utils.response import extract_code, extract_text_up_to_code, wrap_code
import copy
import pickle
from dataclasses import asdict
from omegaconf import OmegaConf

from rich import print
from pathlib import Path
import base64
import sys
import json
import shutil
import math

from ai_scientist.scientific_reflection import (
    REFLECTION_JSON_SCHEMA,
    apply_stage_action_gate,
    apply_prespecified_terminal_gate,
    detect_reflection_evidence,
    disabled_reflection,
    enforce_machine_evidence,
    normalize_reflection,
    summarize_experiment_artifacts,
)
from ai_scientist.analysis_runtime import (
    ArtifactContractError,
    MODULE_MANIFEST,
    artifact_catalog_context,
    bounded_filename,
    iter_artifact_chain,
    module_artifact_readiness,
    read_artifact_catalog,
    write_json,
    write_module_manifest,
)
from ai_scientist.experiment_modules import (
    get_module_spec,
    module_prompt_lines,
    stage_number,
)
from ai_scientist.tools.runtime import (
    build_runtime_tool_registry,
    generate_plan_and_code_with_tools,
    is_real_data_research,
)
from ai_scientist.plotting_guidelines import SCIENTIFIC_PLOTTING_GUIDELINES
from ai_scientist.manuscript_inputs import strip_research_contract
from .code_review import (
    REVIEW_INSTRUCTIONS, REVIEW_SCHEMA, CodeReviewRejected, build_review_context, review_feedback,
)
from ai_scientist.treesearch.backend.utils import (
    LLMInfrastructureError,
    LLMProtocolError,
)

logger = logging.getLogger("ai-scientist")

ExecCallbackType = Callable[[str, bool], ExecutionResult]


class WorkerProcessError(RuntimeError):
    """Pickle-safe representation of an unexpected worker exception."""


class SearchExhaustedError(RuntimeError):
    """Raised when the search policy has no expandable node left."""


def _plotting_research_context(task_desc: Any, max_chars: int = 12000) -> str:
    """Keep the scientific question while excluding execution-only context."""
    text = strip_research_contract(str(task_desc or ""))
    for marker in (
        "Persistent evidence/action ledger (binding across stages):\n",
        "Code To Use:\n",
        "Research Contract (pre-experiment, binding):\n",
        "Stage 1A canonical data gate (completed and immutable):\n",
    ):
        text = text.split(marker, 1)[0]
    _, title_marker, title_body = text.partition("Title:\n")
    if title_marker:
        text = title_marker + title_body
    return text.strip()[:max_chars]


def _resolved_results_dir(value: Any) -> Optional[Path]:
    if not value:
        return None
    path = Path(str(value)).expanduser()
    return path.resolve()


def _materialize_final_plot_catalog(
    plot_working: Path,
    *,
    catalog_path: Path | None,
    fallback_result_dir: Path,
) -> Path:
    """Materialize the canonical run catalog for the final plotting worker.

    Final plotting is a reporting consumer, so it must see the same logical
    artifact handoff used by downstream analysis modules.  In particular, the
    selected Stage 4 node's parent chain is not a reliable inventory: a failed
    or retried intermediate candidate may have a different parent while the
    run-scoped catalog still points at the selected artifacts.  The materialized
    catalog keeps logical names and uses absolute paths inside the isolated
    plotting workspace, allowing ``load_analysis_inputs`` and legacy path-based
    plotting code to resolve the same files.
    """

    records: dict[str, dict[str, Any]] = {}
    source_payload: Mapping[str, Any] = {}
    if catalog_path is not None and catalog_path.is_file():
        try:
            source_payload = read_artifact_catalog(catalog_path)
        except (ArtifactContractError, OSError, json.JSONDecodeError, TypeError):
            source_payload = {}

    source_records = source_payload.get("artifacts", {})
    if not isinstance(source_records, Mapping):
        source_records = {}

    # A legacy/incomplete run may not have a run catalog.  Fall back to the
    # immutable module chain, but still emit the current dict-shaped catalog.
    if not source_records:
        chain = list(iter_artifact_chain(fallback_result_dir))
        for chain_index, source_dir in enumerate(reversed(chain), start=1):
            manifest_path = source_dir / MODULE_MANIFEST
            try:
                manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                manifest = {}
            stage_name = str(manifest.get("stage_name") or "")
            for source in sorted(source_dir.iterdir()):
                if not source.is_file() or source.suffix.lower() not in {
                    ".csv",
                    ".json",
                    ".npy",
                    ".npz",
                }:
                    continue
                logical_name = source.stem
                records.setdefault(
                    logical_name,
                    {
                        "path": str(source),
                        "format": source.suffix.lower().lstrip("."),
                        "producer": stage_name or f"stage_{chain_index}",
                        "stage_name": stage_name or f"stage_{chain_index}",
                    },
                )

    for logical_name, raw_record in source_records.items():
        if not isinstance(raw_record, Mapping) or not raw_record.get("path"):
            continue
        source = Path(str(raw_record["path"])).expanduser().resolve()
        if not source.is_file():
            continue
        stage_name = str(
            raw_record.get("stage_name") or raw_record.get("producer") or ""
        )
        module_number = stage_number(stage_name) or 0
        target_dir = plot_working / f"stage_{module_number or 'unassigned'}"
        target_dir.mkdir(parents=True, exist_ok=True)
        # Logical artifact descriptions can be arbitrarily long natural
        # language strings.  Never use them (or a source basename derived from
        # them) directly as a filesystem component: common filesystems impose
        # a 255-byte component limit.  Keep a readable bounded stem and a
        # stable digest for collision resistance; the complete source name is
        # retained in the catalog metadata below.
        target = target_dir / bounded_filename(
            source.name, identity=f"{logical_name}\0{source}"
        )
        # Two logical names can legitimately refer to the same filename (for
        # example two aliases of the raw AnnData input).  Keep both records
        # without overwriting a previously materialized file.
        if target.exists() and target.resolve() != source:
            target = target_dir / bounded_filename(
                source.name, identity=f"{logical_name}\0{source}\0collision"
            )
        shutil.copy2(source, target)
        record = dict(raw_record)
        record["path"] = str(target.resolve())
        record["stage_name"] = stage_name or record.get("stage_name") or ""
        record["materialized_from"] = str(source)
        record["materialized_source_name"] = source.name
        record["materialized_relative_path"] = str(
            target.relative_to(plot_working)
        )
        records[str(logical_name)] = record

    materialized = plot_working / "artifact_catalog.json"
    write_json(
        materialized,
        {"schema_version": 1, "artifacts": records},
    )
    return materialized


def _module_manifest_context(node: Optional[Node]) -> dict[str, Any]:
    """Read only bounded module metadata from a parent node's result directory."""
    if node is None:
        return {}
    result_dir = _resolved_results_dir(getattr(node, "exp_results_dir", None))
    if result_dir is None:
        return {}
    manifest_path = result_dir / MODULE_MANIFEST
    try:
        payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError, TypeError):
        payload = {}
    return {
        "results_dir": str(result_dir),
        "stage_name": payload.get("stage_name"),
        "status": payload.get("status"),
        "artifacts": payload.get("artifacts", []),
        "required_outputs": payload.get("required_outputs", []),
    }


def _direct_real_data_metric_records(working_dir: str | Path) -> list[dict[str, Any]]:
    """Read stable real-data result JSON instead of guessing NPZ schemas.

    Real-data modules publish their primary estimate in ``primary_result.json``
    and their artifact contract in ``module_manifest.json``. The legacy LLM
    metrics parser expects arbitrary benchmark-specific NPZ keys and can mark a
    valid module buggy when those keys are absent. This helper extracts scalar
    numeric estimates from the stable JSON outputs for parser display.
    """
    root = Path(working_dir)
    candidates = [root / "primary_result.json"]
    for name in (
        "validation_result.json",
        "falsification_results.json",
        "sensitivity_results.json",
    ):
        candidates.append(root / name)
    payload = None
    source = None
    for path in candidates:
        if not path.is_file():
            continue
        try:
            loaded = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if isinstance(loaded, dict):
            payload, source = loaded, path.name
            break
    if payload is None:
        return []

    # ``primary_metric: {name, value, ...}`` is the preferred single-metric
    # envelope.  Modules may instead publish a mapping of named scalar
    # estimates.  Both forms are stable machine-readable results and must
    # bypass the legacy free-form metrics parser.  The parser is deliberately
    # agnostic to the topic, model, endpoint, and metric spelling.
    nested_primary = payload.get("primary_metric")
    if isinstance(nested_primary, dict):
        value = nested_primary.get("value")
        if isinstance(value, (int, float)) and math.isfinite(float(value)):
            metric_name = str(nested_primary.get("name") or "primary_metric")
            return [
                {
                    "metric_name": metric_name,
                    "description": f"Stable primary metric from {source}",
                    "dataset_name": source,
                    "final_value": float(value),
                    "best_value": float(value),
                }
            ]
        # Preserve every finite scalar except descriptive/count metadata.  The
        # result envelope, rather than a list of topic-specific metric names,
        # is the contract boundary.
        nested_records: list[dict[str, Any]] = []
        scalar_items = list(nested_primary.items())
        # Prefer an explicitly named contrast/effect when a module publishes
        # several scalars, while remaining endpoint/model agnostic.
        scalar_items.sort(
            key=lambda item: (
                0
                if any(
                    token in str(item[0]).casefold()
                    for token in ("primary", "delta", "difference", "effect", "estimate")
                )
                else 1,
                str(item[0]),
            )
        )
        for key, value in scalar_items:
            if key in {
                "name",
                "description",
                "numerator",
                "denominator",
                "n",
                "count",
                "n_valid",
                "n_total",
            }:
                continue
            if isinstance(value, (int, float)) and math.isfinite(float(value)):
                nested_records.append(
                    {
                        "metric_name": str(key),
                        "description": f"Stable primary metric from {source}",
                        "dataset_name": source,
                        "final_value": float(value),
                        "best_value": float(value),
                    }
                )
        if nested_records:
            return nested_records

    records: list[dict[str, Any]] = []
    for key, value in payload.items():
        if isinstance(value, (int, float)) and math.isfinite(float(value)):
            if str(key).casefold() in {
                "n",
                "count",
                "n_valid",
                "n_total",
                "n_resamples_completed",
            }:
                continue
            records.append(
                {
                    "metric_name": key,
                    "description": f"Stable result from {source}",
                    "dataset_name": source,
                    "final_value": float(value),
                    "best_value": float(value),
                }
            )
    if not records:
        # One level of nested dictionaries covers common result schemas while
        # avoiding an unconstrained traversal of raw arrays or metadata.
        for section, value_map in payload.items():
            if not isinstance(value_map, dict):
                continue
            for key, value in value_map.items():
                if isinstance(value, (int, float)) and math.isfinite(float(value)):
                    if str(key).casefold() in {
                        "n",
                        "count",
                        "n_valid",
                        "n_total",
                        "n_resamples_completed",
                    }:
                        continue
                    records.append(
                        {
                            "metric_name": f"{section}.{key}",
                            "description": f"Stable result from {source}",
                            "dataset_name": source,
                            "final_value": float(value),
                            "best_value": float(value),
                        }
                    )
    return records


def _real_data_module_readiness(
    working_dir: str | Path, module_spec: Any | None
) -> tuple[bool, dict[str, Any]]:
    """Check execution-owned artifact readiness for a real-data module."""
    if module_spec is None:
        return False, {"reason": "no real-data module specification"}
    return module_artifact_readiness(
        working_dir, tuple(module_spec.required_outputs)
    )


def _direct_real_data_metric_code(records: list[dict[str, Any]]) -> str:
    """Return deterministic parser code for the stable JSON metric records."""
    encoded = json.dumps(records, ensure_ascii=True)
    return (
        "import json\n"
        f"records = json.loads({encoded!r})\n"
        "for record in records:\n"
        "    print('Dataset: ' + str(record['dataset_name']))\n"
        "    print(str(record['metric_name']) + ': ' + str(record['final_value']))\n"
    )


def _metric_value_payload(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Convert stable scalar records to the canonical MetricValue envelope."""
    metrics = []
    for record in records:
        metrics.append(
            {
                "metric_name": str(record["metric_name"]),
                "lower_is_better": bool(record.get("lower_is_better", False)),
                "description": str(
                    record.get("description") or "Stable recorded result"
                ),
                "data": [
                    {
                        "dataset_name": str(record["dataset_name"]),
                        "final_value": float(record["final_value"]),
                        "best_value": float(record["best_value"]),
                    }
                ],
            }
        )
    return {"metric_names": metrics}


def _safe_pickle_test(obj, name="object"):
    """Test if an object can be pickled"""
    try:
        pickle.dumps(obj)
        return True
    except Exception as e:
        logger.error(f"Cannot pickle {name}: {str(e)}")
        return False


def _parse_keyword_prefix_response(
    response: str, keyword_prefix1: str, keyword_prefix2: str
) -> Tuple[Optional[str], Optional[str]]:
    """Parse the response into name and description based on keyword prefix"""
    try:
        # Split response into lines and clean up
        lines = [line.strip() for line in response.split("\n") if line.strip()]

        # Find the idea and description
        name = None
        description = None

        for line in lines:
            if line.startswith(keyword_prefix1):
                name = line.replace(keyword_prefix1, "").strip()
            elif line.startswith(keyword_prefix2):
                description = line.replace(keyword_prefix2, "").strip()
                # Combine any following lines that don't start with a marker
                desc_lines = []
                for next_line in lines[lines.index(line) + 1 :]:
                    if not next_line.startswith((keyword_prefix1, keyword_prefix2)):
                        desc_lines.append(next_line)
                    else:
                        break
                if desc_lines:
                    description = " ".join([description] + desc_lines)

        if name is None or description is None:
            raise ValueError(
                f"Missing required keywords in response: {keyword_prefix1} and/or {keyword_prefix2}"
            )

        return name, description

    except Exception as e:
        logger.error(f"Error parsing response: {str(e)}")
        logger.debug(f"Raw response: {response}")
        return None, None


review_func_spec = FunctionSpec(
    name="submit_review",
    json_schema={
        "type": "object",
        "properties": {
            "is_bug": {
                "type": "boolean",
                "description": (
                    "True only for an implementation failure: a runtime exception, "
                    "missing mandatory output, or an unparsable result. A completed "
                    "experiment with a negative, null, underpowered, unstable, or "
                    "hypothesis-falsifying scientific result is not a bug."
                ),
            },
            "summary": {
                "type": "string",
                "description": "if there is a bug, summarize the bug and propose a fix. Otherwise, leave it empty.",
            },
        },
        "required": [
            "is_bug",
            "summary",
        ],
    },
    description="Submit a review evaluating the output of the training script.",
)


_IMPLEMENTATION_FAILURE_MARKERS = (
    "runtime error",
    "runtime exception",
    "execution failed",
    "script failed",
    "script crashes",
    "script crashed",
    "traceback",
    "keyerror",
    "typeerror",
    "modulenotfounderror",
    "serialization error",
    "failed to save",
    "missing mandatory output",
    "missing required output",
    "required artifact was not created",
    "unparsable result",
    "could not parse",
    "primary metric undefined",
    "no analysis executed",
)

_SCIENTIFIC_NEGATIVE_MARKERS = (
    "negative result",
    "null result",
    "hypothesis is not supported",
    "hypothesis not supported",
    "hypothesis was not confirmed",
    "hypothesis not confirmed",
    "underpowered",
    "non-significant",
    "nonsignificant",
    "falsification test failure",
)

_EXECUTION_SUCCESS_MARKERS = (
    "execution completed without runtime errors",
    "executed correctly",
    "executed successfully",
    "completed successfully",
    "code executed correctly",
)


def classify_implementation_bug(
    *, exc_type: str | None, reviewer_is_bug: bool, reviewer_summary: str
) -> bool:
    """Keep implementation failures separate from scientific outcomes.

    The provider review remains useful for detecting missing mandatory outputs,
    but it must not turn a correct negative experiment into a debug node.
    Interpreter exceptions always take precedence.
    """
    if exc_type is not None:
        return True
    if not reviewer_is_bug:
        return False

    summary = str(reviewer_summary or "").casefold()
    if any(marker in summary for marker in _IMPLEMENTATION_FAILURE_MARKERS):
        return True
    if any(marker in summary for marker in _SCIENTIFIC_NEGATIVE_MARKERS) and any(
        marker in summary for marker in _EXECUTION_SUCCESS_MARKERS
    ):
        return False
    return True


def find_numpy_experiment_indexes(directory: str | Path) -> list[Path]:
    """Return saved NPY/NPZ experiment indexes in deterministic order."""
    root = Path(directory)
    if not root.is_dir():
        return []
    return sorted(
        path
        for path in root.iterdir()
        if path.is_file() and path.suffix.casefold() in (".npy", ".npz")
    )


def reflection_suggestions(reflection: dict | None) -> list[str]:
    """Return advisory scientific follow-ups from old or new reflections."""
    payload = reflection or {}
    return list(
        payload.get("suggested_improvements")
        or payload.get("required_actions")
        or []
    )

reflection_func_spec = FunctionSpec(
    name="reflect_on_experiment",
    description=(
        "Assess whether an experiment result is scientifically trustworthy. "
        "Look for shortcut learning, leakage, unfair baselines, unsupported claims, "
        "and missing statistical checks."
    ),
    json_schema=REFLECTION_JSON_SCHEMA,
)

vlm_feedback_spec = FunctionSpec(
    name="analyze_experiment_plots",
    json_schema={
        "type": "object",
        "properties": {
            "plot_analyses": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "analysis": {
                            "type": "string",
                            "description": "Detailed analysis of the plot's results and implications",
                        },
                    },
                    "required": ["analysis"],
                },
            },
            "valid_plots_received": {
                "type": "boolean",
                "description": "True if valid plots were received, False otherwise. For example, if the plots are empty or not meaningful, this should be False.",
            },
            "vlm_feedback_summary": {
                "type": "string",
                "description": "Summarize the feedback from the VLM. If the task involves generative modeling, make sure to focus on the generated samples.",
            },
        },
        "required": ["plot_analyses", "valid_plots_received", "vlm_feedback_summary"],
    },
    description="Analyze experimental plots and provide detailed feedback on the results.",
)

metric_parse_spec = FunctionSpec(
    name="parse_metrics",
    json_schema={
        "type": "object",
        "strict": True,
        "properties": {
            "valid_metrics_received": {
                "type": "boolean",
                "description": "True if the metrics were successfully received, False otherwise. For example if the execution output does not contain any metrics, set this to False.",
            },
            "metric_names": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "metric_name": {
                            "type": "string",
                            "description": "Specify the metric name clearly. Avoid vague terms like 'train,' 'val,' or 'test.' Instead, use precise labels such as 'train accuracy,' 'validation loss,' or 'test F1 score,' etc.",
                        },
                        "lower_is_better": {
                            "type": "boolean",
                            "description": "Whether lower values are better for this metric",
                        },
                        "description": {
                            "type": "string",
                            "description": "Description of the metric",
                        },
                        "data": {
                            "type": "array",
                            "items": {
                                "type": "object",
                                "properties": {
                                    "dataset_name": {
                                        "type": "string",
                                        "description": "The name of the dataset. Never include 'train', 'val', or 'test' in the dataset name.",
                                    },
                                    "final_value": {
                                        "type": "number",
                                        "description": "The final value of the metric for this dataset",
                                    },
                                    "best_value": {
                                        "type": "number",
                                        "description": "The best value of the metric for this dataset",
                                    },
                                },
                                "required": [
                                    "dataset_name",
                                    "final_value",
                                    "best_value",
                                ],
                            },
                        },
                    },
                    "required": [
                        "data",
                        "metric_name",
                        "lower_is_better",
                        "description",
                    ],
                },
                "additionalProperties": False,
            },
        },
        "required": ["valid_metrics_received", "metric_names"],
        "additionalProperties": False,
    },
    description="Parse metrics from execution output",
)


plot_selection_spec = FunctionSpec(
    name="select_plots",
    json_schema={
        "type": "object",
        "properties": {
            "selected_plots": {
                "type": "array",
                "description": "List of selected plot file paths",
                "items": {"type": "string", "description": "Full path to a plot file"},
                "maxItems": 10,
            }
        },
        "required": ["selected_plots"],
    },
    description="Select the 10 most relevant plots for analysis",
)


class AblationConfig:
    """Track state of ablation experiments"""

    def __init__(self, name: str, description: str, code: str, base_node: Node):
        self.name = name
        self.description = description
        self.code = code
        self.base_node = base_node
        self.attempts = 0
        self.max_attempts = 3  # Maximum number of retry attempts
        self.last_error = None
        self.completed = False
        self.current_node = None


class AblationIdea:
    """Ablation idea"""

    def __init__(self, name: str, description: str):
        self.name = name
        self.description = description


class HyperparamTuningIdea:
    """Hyperparameter tuning idea"""

    def __init__(self, name: str, description: str):
        self.name = name
        self.description = description


class MinimalAgent:
    """A minimal agent class that only contains what's needed for processing nodes"""

    def __init__(
        self,
        task_desc,
        cfg,
        memory_summary=None,
        evaluation_metrics=None,
        stage=None,
        stage_name=None,
    ):
        self.task_desc = task_desc
        self.memory_summary = memory_summary
        self.cfg = cfg
        self.evaluation_metrics = evaluation_metrics
        self.stage_name = stage_name
        self.data_preview = None
        self.runtime_tool_registry = (
            build_runtime_tool_registry(cfg) if is_real_data_research() else None
        )

    @property
    def _prompt_environment(self):
        pkgs = [
            "numpy",
            "pandas",
            "scikit-learn",
            "statsmodels",
            "xgboost",
            "lightGBM",
            "torch",
            "torchvision",
            "torch-geometric",
            "bayesian-optimization",
            "timm",
            "albumentations",
        ]
        random.shuffle(pkgs)
        pkg_str = ", ".join([f"`{p}`" for p in pkgs])

        env_prompt = {
            "Installed Packages": f"Your solution can use any relevant machine learning packages such as: {pkg_str}. Feel free to use any other packages too (all packages are already installed!). For neural networks we suggest using PyTorch rather than TensorFlow."
        }
        return env_prompt

    @property
    def _prompt_impl_guideline(self):
        impl_guideline = [
            "COMPUTE DEVICE POLICY - prefer GPU only when the implementation can really use it:",
            "  - Each worker can see at most its one assigned GPU. Never change CUDA_VISIBLE_DEVICES or try to discover/use other GPUs",
            "  - When CUDA is available, use it for substantial GPU-capable work such as neural-network training, scVI/scANVI, large tensor algebra, or a library operation with documented GPU support",
            "  - For PyTorch GPU work, move the model and every participating tensor to the CUDA device, create the optimizer after moving the model, and move each DataLoader batch inside the training loop",
            "  - Configure GPU-aware libraries through their real accelerator/device API; do not silently replace a requested GPU-capable implementation with a CPU-only substitute",
            "  - Keep CPU-only Scanpy routines, classical statistical models/tests, and sklearn operations on CPU unless the chosen library has genuine GPU support",
            "  - Do not add an unused torch device variable, a dummy CUDA operation, or misleading text merely to claim GPU acceleration",
            "  - GPU acceleration must not change the dataset, estimand, statistical protocol, baselines, resampling, or validation design",
            "  - Print and save compute_device, gpu_acceleration_available, gpu_acceleration_used, and gpu_name (when used). If GPU acceleration is not used, also print and save a concrete gpu_fallback_reason",
            "  - gpu_acceleration_used may be true only when the main GPU-capable computation actually executed on CUDA; availability or an allocated worker alone is not evidence of use",
            "CRITICAL MODEL INPUT GUIDELINES:",
            "  - Always pay extra attention to the input to the model being properly normalized",
            "  - This is extremely important because the input to the model's forward pass directly affects the output, and the loss function is computed based on the output",
        ]
        prepared_dir = os.environ.get("AI_SCIENTIST_PREPARED_DATA_DIR")
        required_dataset = os.environ.get(
            "AI_SCIENTIST_REQUIRED_DATA_PATHS"
        ) or os.environ.get("AI_SCIENTIST_REQUIRED_DATA_PATH")
        module_spec = get_module_spec(self.stage_name)
        if (
            (prepared_dir or required_dataset)
            and module_spec is not None
            and module_spec.number > 1
        ):
            impl_guideline.extend(
                [
                    "DOWNSTREAM ARTIFACT BOUNDARY:",
                    "  - Import load_analysis_inputs and other reusable infrastructure from ai_scientist.analysis_runtime",
                    "  - Use load_analysis_inputs(['logical_name', ...]) as the only input-loading pattern in generated code; do not reopen canonical/raw source tables",
                    "  - load_analysis_inputs returns already-loaded data objects, never paths: CSV/TSV -> pandas.DataFrame; JSON -> dict/list; NPZ -> numpy NpzFile; H5AD -> anndata.AnnData (backed when catalogued as backed)",
                    "  - Use only extension-free logical names shown in the registered artifact catalog. Never pass a returned object to pandas.read_csv, open, json.load, numpy.load, read_h5ad, or another file loader",
                    "  - Do not reimplement JSON normalization, lifelines result access, patient bootstrap bookkeeping, upstream artifact lookup, or experiment-index writing",
                    "  - Call write_invariant_checks() once after saving results. Supply exactly frozen_estimand, analysis_unit_lineage, and partition_lineage via numeric_invariant/exact_invariant/collection_invariant; only an analysis with no partition may use not_applicable_invariant for partition_lineage",
                ]
            )
        elif prepared_dir:
            prepared_contract = json.loads(
                (Path(prepared_dir) / "data_contract.json").read_text(
                    encoding="utf-8"
                )
            )
            source_names = [
                source["name"] for source in prepared_contract.get("sources", [])
            ]
            impl_guideline.extend(
                [
                    "STAGE 1B CANONICAL-DATA BOUNDARY:",
                    "  - Use load_analysis_inputs(['logical_name', ...]) from ai_scientist.analysis_runtime for every input. This is the only loader API new code needs; it resolves the catalog, selects backed H5AD access when configured, and validates artifacts for you.",
                    "  - Possible logical names include primary_anndata, scanpy_qc, scanpy_preprocessed, scanpy_differential_expression, and scvi_integrated. Request only names shown in the current catalog; a study does not need every possible transformation.",
                    "  - For single-cell matrices, load only the needed artifacts, for example inputs = load_analysis_inputs(['scanpy_qc', 'scanpy_preprocessed']); metadata = inputs['scanpy_qc'].obs[METADATA_COLUMNS].copy().set_index('observation_joinid'); signature = extract_feature_matrix(inputs['scanpy_qc'], GENES, row_column='observation_joinid'); pca = extract_obsm_matrix(inputs['scanpy_preprocessed'], 'X_pca', row_column='observation_joinid'); cell_table = metadata.join(signature).join(pca). Add scvi_integrated or scanpy_differential_expression only when those names exist and the analysis uses them. The extract helpers already return observation_joinid-indexed tables: never call set_index on them.",
                    "  - The system catalog handles h5ad/table format and the Stage 1A/native-tool handoff; do not add bundle paths to sys.path",
                    "  - Never call pandas/Scanpy directly on raw source paths; all declared inputs go through the unified catalog loader",
                    "  - Join only on canonical_patient_id and do not revise identifier aliases or source inclusion",
                    "  - Treat schema_audit.json, join_audit.csv, identifier_membership.csv, attrition_audit.json, data_contract.json, and provenance_manifest.json as the binding preparation evidence",
                    "  - Import reusable infrastructure from ai_scientist.analysis_runtime; do not reimplement JSON normalization, artifact lookup, or experiment-index writing",
                ]
            )
        elif required_dataset:
            impl_guideline.extend(
                [
                    "NON-NEGOTIABLE REAL-DATA PROVENANCE:",
                    f"  - Load and analyze the exact dataset {required_dataset!r}",
                    "  - Do not generate, inject, augment, or replace data with synthetic or simulated cells, counts, labels, neighborhoods, or effects in any primary or auxiliary experiment",
                    "  - Do not implement synthetic spike-ins or simulated positive controls, even if earlier reviewer feedback requests them",
                    "  - Permutation, bootstrap, jackknife, cross-validation, and downsampling are allowed only as traceable resampling of recorded real observations",
                ]
            )
        elif hasattr(self.cfg.experiment, "num_syn_datasets"):
            num_syn_datasets = self.cfg.experiment.num_syn_datasets
            if num_syn_datasets > 1:
                impl_guideline.extend(
                    [
                        f"You MUST evaluate your solution on at least {num_syn_datasets} different synthetic datasets to ensure robustness:",
                        "  - Use standard benchmark datasets when available",
                        f"  - If using synthetic data, generate at least {num_syn_datasets} variants with different characteristics",
                        "  - Report metrics separately for each dataset",
                        "  - Compute and report the average metric across all datasets",
                    ]
                )
        strict_real_data = bool(prepared_dir or required_dataset)
        if not strict_real_data:
            impl_guideline.extend(
                [
                    "For generative modeling tasks, you must:",
                    "  - Generate a set of samples from your model",
                    "  - Compare these samples with ground truth data using appropriate visualizations",
                ]
            )
        if strict_real_data:
            impl_guideline.extend(module_prompt_lines(self.stage_name))
            impl_guideline.extend(
                [
                    "STABLE ANALYSIS RUNTIME API (import from ai_scientist.analysis_runtime):",
                    "  - write_json(path, payload)",
                    "  - merge_donor_matrix(table, matrix, donor_ids, columns) attaches donor-level NPZ matrices without pandas suffix collisions; reuse existing canonical columns and validate one-to-one donor IDs",
                    "  - lifelines_summary_row(result, row=None)",
                    "  - load_analysis_inputs(['logical_name', ...]) is the sole generated-code loader. It returns a dict of already-loaded objects using the catalog format; do not specify modes or reconstruct paths",
                    "  - Fixed loader return contract: delimited_table/CSV/TSV -> pandas.DataFrame; JSON -> dict/list; NPZ -> numpy.lib.npyio.NpzFile; H5AD -> anndata.AnnData. Use each returned value directly",
                    "  - resolve_feature_indices(adata, identifiers) returns exactly one list[int] of matrix column positions; use gene_idx = resolve_feature_indices(adata, identifiers) followed by adata[:, gene_idx] (NEVER tuple-unpack it)",
                    "  - resolve_feature_matches(adata, identifiers) is the separate non-raising report API returning a dict with indices/found/missing/sources; use it only when writing an explicit infeasible result",
                    "  - extract_feature_matrix(adata, identifiers, row_names=..., row_column=...) is the required helper for gene/signature matrices when cells are filtered; it safely handles backed AnnData and guarantees row alignment",
                    "  - extract_obsm_matrix(adata, key, row_names=..., row_column=...) is the required helper for filtered PCA/scVI embeddings; do not chain backed AnnData row/column views",
                    "  - Import materialize_anndata when a graph/clustering step must mutate an H5AD object; call materialize_anndata(adata) before copy/assignment. Never call .copy() directly on a backed AnnData returned by load_analysis_inputs",
                    "  - When aligning cells across primary_anndata, scanpy_preprocessed, and scvi_integrated, use the shared observation column observation_joinid with row_column='observation_joinid'; obs_names may be rewritten by QC and are not a cross-artifact key",
                    "  - observation_joinid already exists in each artifact's obs. Preserve it exactly; never assign obs['observation_joinid'] = obs_names. Calling either extract helper with row_column='observation_joinid' and no row selector returns a joinable DataFrame indexed by that key.",
                    "  - Do not call set_index('observation_joinid') on a table returned by extract_feature_matrix or extract_obsm_matrix. Set the index only on a raw adata.obs metadata DataFrame, then join all returned tables directly.",
                    "  - Gene signatures must be scored from primary_anndata (full measured gene set) because scanpy_preprocessed/scvi_integrated may be HVG-filtered; use those artifacts only for embeddings unless the requested genes are verified present",
                    "  - When a registered scanpy_qc artifact exists and the analysis also consumes scanpy_preprocessed/scvi_integrated, use scanpy_qc as the single cell-level source for obs, metadata, and gene signatures; it is the QC-passing row universe shared with embeddings. Do not mix primary_anndata cell rows with QC-filtered embeddings. primary_anndata is only a fallback when the requested measured features are absent from scanpy_qc.",
                    "  - run_patient_bootstrap(patient_table, statistic, n_resamples=..., seed=..., patient_id_column=..., strata_columns=...) accepts statistic(resampled_table) or statistic(resampled_table, resample_id); it returns BootstrapResult with .records (DataFrame), .assignments (DataFrame), and .summary (dict)",
                    "  - save_bootstrap_result(result, working_dir) writes validation_result.json, resampling_records.csv, and resampling_assignments.csv; use result.records/result.assignments/result.summary directly and do not assume the result is a filesystem path",
                    "  - Bootstrap assignments use source_patient_id for the actual observed donor and bootstrap_patient_id for a unique draw identifier such as b0_d0. Compare source_patient_id with the donor ID column, never with DataFrame row indices. Draw identifiers are bookkeeping, not fabricated donors, and must not be required to belong to the source donor-ID set.",
                    "  - import kmedoids_fit_predict from ai_scientist.analysis_runtime and call kmedoids_fit_predict(distance_matrix, n_clusters, random_state=...) for precomputed-distance PAM/K-medoids; this is the project-owned implementation",
                    "  - write_experiment_index(working_dir=working_dir, artifacts={role: filename}, metadata={...}, output_path=os.path.join(working_dir, 'experiment_data.npz'))",
                    f"  - Stage 2-4 only: write_invariant_checks(working_dir, stage_name={self.stage_name!r}, checks=[numeric_invariant('frozen_estimand', frozen_value, value_used_or_recomputed, evidence=[...]), collection_invariant('analysis_unit_lineage', frozen_unit_ids, unit_ids_used, evidence=[...]), collection_invariant('partition_lineage', frozen_partition_records, partition_records_used, evidence=[...])]). Read every expected value directly from registered frozen upstream artifacts; derive every observed value from the current module's actual records. The runtime computes pass/fail. Use exact_invariant for non-numeric estimands. Use not_applicable_invariant only when the design genuinely has no partition.",
                    "Do not define local replacements for these functions. Do not import sklearn_extra or assume KMedoids exists in sklearn; those optional APIs are not part of the runtime contract.",
                ]
            )
        else:
            impl_guideline.append(
                "Save plots inside the declared working_dir and give every figure a unique, descriptive filename"
            )
        impl_guideline.extend(
            [
                "Important code structure requirements:",
                "  - Do NOT put any execution code inside 'if __name__ == \"__main__\":' block",
                "  - All code should be at the global scope or in functions that are called from the global scope",
                "  - The script should execute immediately when run, without requiring any special entry point",
                "The code should start with:",
                "  import os",
                "  working_dir = os.path.join(os.getcwd(), 'working')",
                "  os.makedirs(working_dir, exist_ok=True)",
                (
                    "The code is one small executable module in a system-managed pipeline; keep only this stage's study-specific logic in it."
                    if strict_real_data
                    else "The code should be a single-file python program that is self-contained and can be executed as-is."
                ),
                "No parts of the code should be skipped, don't terminate the code execution before finishing the script.",
                (
                    "Treat the Research Contract as binding, but implement only the clauses assigned to the current module. Preserve later clauses for their assigned stages."
                    if strict_real_data
                    else "Treat the Research Contract in the research idea as binding. Implement its exact analysis unit, metric formula, decision rules, feasibility checks, and required falsification tests rather than inventing easier substitutes."
                ),
                "Save every raw record assigned to the current module so its result can be recomputed at the true unit of inference; summary-only output is insufficient.",
                "Before expensive nested validation, inspect the saved input schema and verify that the exact contracted estimator can be reconstructed. Time a small real-data pilot of the unchanged computation, count all nested resamples/permutations/folds/model fits, and record the estimated runtime against the execution time limit. Optimize implementation without changing the scientific procedure or requested counts. If required inputs are absent or the exact procedure remains infeasible, save an explicit non-computable status and diagnostic evidence for automatic scientific review; never silently substitute frozen-prediction resampling for model refitting or relax the contract yourself.",
                "Your response should only contain a single code block.",
                f"Be aware of the running time of the code, it should complete within {humanize.naturaldelta(self.cfg.exec.timeout)}.",
                'You can also use the "./working" directory to store any temporary files that your code needs to create.',
                "Data saving requirements:",
                "- Save the current module's required raw evidence in machine-readable CSV, JSON, NPY, or NPZ artifacts",
                "- Include timestamps, resample/fold identifiers, and the true analysis-unit identifier only when applicable to this module",
                "- For large datasets, save compact patient-level or chunked artifacts rather than duplicating raw cell tables",
                "- In Stage 1, export the compact analysis-unit design matrices, labels, identifiers, eligibility/feature mappings, fold definitions and fixed estimator/preprocessing configuration that the contracted downstream refitting and controls require. Check exported arrays and tables align exactly. An experiment-index NPZ containing only summary metrics does not replace these downstream inputs. Do not wait until later stages to discover they are missing.",
            ]
        )
        if strict_real_data:
            impl_guideline.extend(
                [
                    "REAL-DATA EVALUATION REQUIREMENTS:",
                    "  1. Print this module's exact metric name and value, or an explicit prespecified infeasible/underpowered status",
                    "  2. Save only this module's required raw evidence; consume earlier evidence with load_analysis_inputs([...]) rather than recomputing it",
                    "  3. Use training/validation loss or epoch records only when the selected method genuinely trains an iterative model",
                    "  4. Do not invent train/validation datasets, epochs, losses, predictions, or generated samples for a statistical analysis",
                    "  5. Call ai_scientist.analysis_runtime.write_experiment_index() to save experiment_data.npz",
                    "  6. Do not import matplotlib, seaborn, plotly, or create figures; final plotting runs after all analysis modules",
                ]
            )
        else:
            impl_guideline.extend(
                [
                "- Use the following naming convention for saved files:",
                "  ```python",
                "  # At the start of your code",
                "  experiment_data = {",
                "      'dataset_name_1': {",
                "          'metrics': {'train': [], 'val': []},",
                "          'losses': {'train': [], 'val': []},",
                "          'predictions': [],",
                "          'ground_truth': [],",
                "          # Add other relevant data",
                "      },",
                "      # Add additional datasets as needed:",
                "      'dataset_name_2': {",
                "          'metrics': {'train': [], 'val': []},",
                "          'losses': {'train': [], 'val': []},",
                "          'predictions': [],",
                "          'ground_truth': [],",
                "          # Add other relevant data",
                "      },",
                "  }",
                "  # During training/evaluation:",
                "  experiment_data['dataset_name_1']['metrics']['train'].append(train_metric)",
                "  ```",
                "- Include timestamps or epochs with the saved metrics",
                "- For large datasets, consider saving in chunks or using np.savez_compressed()",
                "CRITICAL EVALUATION REQUIREMENTS - Your code MUST include ALL of these:",
                "  1. Track and print validation loss at each epoch or at suitable intervals:",
                "     ```python",
                "     print(f'Epoch {{epoch}}: validation_loss = {{val_loss:.4f}}')",
                "     ```",
                "  2. Track and update ALL these additional metrics: "
                + str(self.evaluation_metrics),
                "  3. Update metrics at EACH epoch:",
                "  4. Save ALL metrics at the end:",
                "     ```python",
                "     np.save(os.path.join(working_dir, 'experiment_data.npy'), experiment_data)",
                "     ```",
                ]
            )

        if self.cfg.agent.k_fold_validation > 1:
            impl_guideline.append(
                f"The evaluation should be based on {self.cfg.agent.k_fold_validation}-fold cross-validation but only if that's an appropriate evaluation for the task at hand."
            )

        return {"Implementation guideline": impl_guideline}

    @property
    def _prompt_resp_fmt(self):
        return {
            "Response format": (
                "Your response should be a brief outline/sketch of your proposed solution in natural language (7-10 sentences), "
                "followed by a single markdown code block (using the format ```python ... ```) which implements this solution and prints out the evaluation metric(s) if applicable. "
                "There should be no additional headings or text in your response. Just natural language text followed by a newline and then the markdown code block. "
                "Make sure to write concise code."
            )
        }

    def _prompt_metricparse_resp_fmt(self):
        return {
            "Response format": (
                "Your response should be a brief outline/sketch of your proposed solution in natural language (3-5 sentences), "
                "followed by a single markdown code block (using the format ```python ... ```) which implements the full code for the metric parsing. "
                "There should be no additional headings or text in your response. Just natural language text followed by a newline and then the markdown code block. "
                "Your generated code should be complete and executable. "
            )
        }

    @property
    def _prompt_debug_resp_fmt(self):
        return {
            "Response format": (
                "Your response should be a brief outline/sketch of your proposed solution in natural language (3-5 sentences), "
                "followed by a single markdown code block (using the format ```python ... ```) which implements the full code including the bugfix/solution. "
                "There should be no additional headings or text in your response. Just natural language text followed by a newline and then the markdown code block. "
                "Your generated code should be complete and executable. Do not omit any part of the code, even if it was part of a previous implementation."
                "Make sure to write concise code."
            )
        }

    @property
    def _prompt_hyperparam_tuning_resp_fmt(self):
        return {
            "Response format": (
                "Your response should be a brief outline/sketch of your proposed solution in natural language (3-5 sentences), "
                "followed by a single markdown code block (using the format ```python ... ```) which implements the full code including hyperparameter tuning. "
                "There should be no additional headings or text in your response. Do not omit any part of the code, "
                "Your generated code should be complete and executable."
                "Make sure to write concise code."
            )
        }

    @property
    def _prompt_ablation_resp_fmt(self):
        return {
            "Response format": (
                "Your response should be a brief outline/sketch of your proposed solution in natural language (3-5 sentences), "
                "followed by a single markdown code block (using the format ```python ... ```) which implements the full code including the ablation study. "
                "There should be no additional headings or text in your response. Do not omit any part of the code, "
                "Your generated code should be complete and executable."
                "Make sure to write concise code."
            )
        }

    def _draft(self) -> Node:
        prepared_dir = os.environ.get("AI_SCIENTIST_PREPARED_DATA_DIR")
        required_dataset = os.environ.get(
            "AI_SCIENTIST_REQUIRED_DATA_PATHS"
        ) or os.environ.get("AI_SCIENTIST_REQUIRED_DATA_PATH")
        data_instruction = (
            "Stage 1A and the provider-native tools have already registered real inputs. "
            "Use load_analysis_inputs(['logical_name', ...]) from ai_scientist.analysis_runtime "
            "for every input (for example primary_anndata, scanpy_preprocessed, or "
            "scvi_integrated), join only on canonical_patient_id when a patient key exists, "
            "and do not read or reinterpret raw sources."
            if prepared_dir
            else (
            "A real dataset is mandatory for this run. Load the exact required "
            f"dataset path {required_dataset!r}. Do not generate, inject, augment, "
            "or replace data with synthetic or simulated cells, counts, labels, "
            "or effects in any primary or auxiliary experiment. Permutation, "
            "bootstrap, jackknife, cross-validation, and downsampling are allowed "
            "only as traceable resampling of the recorded real observations."
            if required_dataset
            else "Make sure to create synthetic data if needed."
            )
        )
        if prepared_dir:
            introduction = (
                "You are implementing the small core-analysis module for a publishable "
                "real-data study. Stage 1A has already frozen schema, provenance, and "
                "identifier normalization. Implement only cohort construction, the "
                "hypothesis-specific primary feature/exposure, the primary estimand, "
                "and its minimum model diagnostic. Later modules own resampling, "
                "falsification, sensitivity analysis, independent validation, and plots."
            )
        else:
            introduction = (
                "You are an AI researcher who is looking to publish a paper that will contribute significantly to the field."
                "Your first task is to write a python code to implement a solid baseline based on your research idea provided below, "
                "from data preparation to model training, as well as evaluation and visualization. "
                "Focus on getting a simple but working implementation first, before any sophisticated improvements. "
                "We will explore more advanced variations in later stages."
            )
        prompt: Any = {
            "Introduction": (
                introduction
            ),
            "Research idea": self.task_desc,
            "Memory": self.memory_summary if self.memory_summary else "",
            "Instructions": {},
        }
        prompt["Instructions"] |= self._prompt_resp_fmt
        prompt["Instructions"] |= {
            "Experiment design sketch guideline": [
                "This core module must be narrow and executable; do not pull later validation work into it.",
                "Take the Memory section into consideration when proposing the design. ",
                "The solution sketch should be 6-10 sentences. ",
                (
                    "Do not redo Stage 1A schema discovery or identifier normalization."
                    if prepared_dir
                    else "Don't suggest to do EDA."
                ),
                data_instruction,
                "Use write_json(), lifelines_summary_row(), and write_experiment_index() from ai_scientist.analysis_runtime where applicable.",
            ],
            "Evaluation Metric(s)": self.evaluation_metrics,
        }
        prompt["Instructions"] |= self._prompt_impl_guideline
        prompt["Instructions"] |= self._prompt_environment

        if self.cfg.agent.data_preview:
            prompt["Data Overview"] = self.data_preview

        print("[cyan]--------------------------------[/cyan]")
        print("[cyan]self.task_desc[/cyan]")
        print("[cyan]" + self.task_desc + "[/cyan]")
        print("[cyan]--------------------------------[/cyan]")

        print("MinimalAgent: Getting plan and code")
        plan, code = self.plan_and_code_query(prompt)
        print("MinimalAgent: Draft complete")
        return Node(plan=plan, code=code)

    def _debug(self, parent_node: Node) -> Node:
        prompt: Any = {
            "Introduction": (
                "You are an experienced AI researcher. Your previous code for research experiment had a bug, so based on the information below, you should revise it in order to fix this bug. "
                "Your response should be an implementation outline in natural language,"
                " followed by a single markdown code block which implements the bugfix/solution."
            ),
            "Research idea": self.task_desc,
            "Previous (buggy) implementation": wrap_code(parent_node.code),
            "Execution output": wrap_code(parent_node.term_out, lang=""),
            "Parsed execution analysis": parent_node.analysis or "",
            # Prompt compilation only accepts strings and string collections;
            # reflection also contains numeric confidence values.
            "Scientific validity reflection": str(parent_node.reflection or {}),
            "Advisory scientific follow-up ideas": reflection_suggestions(
                parent_node.reflection
            ),
            "Feedback based on generated plots": parent_node.vlm_feedback_summary,
            "Feedback about execution time": parent_node.exec_time_feedback,
            "Instructions": {},
        }
        prompt["Instructions"] |= self._prompt_debug_resp_fmt
        prompt["Instructions"] |= {
            "Bugfix improvement sketch guideline": [
                "You should write a brief natural language description (3-5 sentences) of how the issue in the previous implementation can be fixed.",
                "Fix every concrete implementation anomaly in Parsed execution analysis. Preserve scientific reflection as context, but do not change the binding method merely to make the scientific conclusion look stronger.",
                "Don't suggest to do EDA.",
            ],
        }
        prompt["Instructions"] |= self._prompt_impl_guideline

        if self.cfg.agent.data_preview:
            prompt["Data Overview"] = self.data_preview

        if parent_node.exc_type == "CodeReviewRejected":
            rejection = parent_node.exc_info or {}
            prompt["Prior generation evidence"] = rejection.get("generation_evidence", {})
            prompt["Code Review History"] = json.dumps(rejection.get("reviews", []), ensure_ascii=False)

        plan, code = self.plan_and_code_query(prompt)
        return Node(plan=plan, code=code, parent=parent_node)

    def _generate_real_data_stage_module(self, parent_node: Node) -> Node:
        """Generate one downstream module without copying the upstream program."""
        spec = get_module_spec(self.stage_name)
        if spec is None or spec.number == 1:
            raise ValueError(f"no downstream module contract for {self.stage_name!r}")

        upstream = _module_manifest_context(parent_node)
        try:
            registered_artifacts = artifact_catalog_context()
        except Exception as exc:
            registered_artifacts = f"- unavailable before execution: {type(exc).__name__}: {exc}"
        previous_stage = stage_number(upstream.get("stage_name"))
        revising_current_module = previous_stage == spec.number
        prompt: Any = {
            "Introduction": (
                f"Implement Stage {spec.number} ({spec.name}) as one small executable "
                "module. The upstream experiment is frozen. Read its saved artifacts "
                "through load_analysis_inputs([...]) and add only this stage's evidence; never copy "
                "or rerun the complete upstream program."
            ),
            "Research idea": self.task_desc,
            "Upstream artifact manifest": json.dumps(
                upstream, indent=2, ensure_ascii=True
            ),
            "Registered artifact catalog and fixed return types": registered_artifacts,
            "Memory": self.memory_summary if self.memory_summary else "",
            "Scientific reflection": str(parent_node.reflection or {}),
            "Advisory follow-up ideas": reflection_suggestions(
                parent_node.reflection
            ),
            "Instructions": {},
        }
        if revising_current_module:
            prompt["Previous implementation of this same module"] = wrap_code(
                parent_node.code
            )
        else:
            prompt["Upstream code policy"] = (
                "The prior stage's implementation is intentionally not included. "
                "Its artifacts are the interface. Do not reconstruct it."
            )
        prompt["Instructions"] |= self._prompt_resp_fmt
        prompt["Instructions"] |= self._prompt_impl_guideline
        prompt["Instructions"] |= {
            "Module implementation guidance": [
                f"Implement only: {spec.responsibility}",
                "Start with inputs = load_analysis_inputs(['needed_logical_name', ...]) from ai_scientist.analysis_runtime. Values are already-loaded objects, not paths; use them directly.",
                "Use upstream analysis-unit records as immutable inputs; do not read canonical source tables in this module.",
                "Use stable runtime helpers rather than writing local JSON encoders, lifelines adapters, bootstrap bookkeeping, or artifact traversal.",
                "For paired method comparisons, filter each method's records separately, align by the declared unit key, and assert that full-data recomputation reproduces the saved upstream scores before resampling. Never score both methods from the same unfiltered prediction column.",
                "Bootstrap draws contain repeated units. Preserve their multiplicities using explicit repeated rows or weights; membership filtering with isin/set alone is not a bootstrap. Keep all copies of a held-out donor out of supervised training. Refit the fixed supervised estimator when the contract requires refitting; reweighting frozen predictions is a different estimand.",
                "Use only the resampling and permutation counts in the binding contract. Keep permutation controls in their assigned stage unless nested tests are explicitly required. Vectorize inexpensive bookkeeping, record seeds and assignments, and report infeasible computation honestly instead of silently approximating the statistical procedure.",
                "A null, negative, unstable, or falsifying result must still be saved and printed; it is not an implementation failure.",
                "Do not generate any plot. Final plotting is a separate system step after Stage 4.",
            ]
        }
        plan, code = self.plan_and_code_query(prompt)
        return Node(plan=plan, code=code, parent=parent_node)

    def _improve(self, parent_node: Node) -> Node:
        spec = get_module_spec(self.stage_name)
        if is_real_data_research() and spec is not None and spec.number > 1:
            return self._generate_real_data_stage_module(parent_node)
        prompt: Any = {
            "Introduction": (
                "You are an experienced AI researcher. You are provided with a previously developed "
                "implementation. Your task is to improve it based on the current experimental stage."
            ),
            "Research idea": self.task_desc,
            "Memory": self.memory_summary if self.memory_summary else "",
            "Scientific validity reflection": str(parent_node.reflection or {}),
            "Advisory scientific follow-up ideas": reflection_suggestions(
                parent_node.reflection
            ),
            "Feedback based on generated plots": parent_node.vlm_feedback_summary,
            "Feedback about execution time": parent_node.exec_time_feedback,
            "Instructions": {},
        }
        prompt["Previous solution"] = {
            "Code": wrap_code(parent_node.code),
        }

        prompt["Instructions"] |= self._prompt_resp_fmt
        prompt["Instructions"] |= self._prompt_impl_guideline
        prompt["Instructions"] |= {
            "Scientific improvement guidance": [
                "Use the advisory scientific follow-up ideas to choose a justified next experiment; they are not mandatory gates and need not all be implemented in one node.",
                "Do not relabel a metric or restate a claim to hide a validity issue; change the experiment and saved raw records.",
                "If a suggested analysis cannot be completed with available data, preserve it as a limitation or future direction instead of claiming success.",
            ]
        }

        plan, code = self.plan_and_code_query(prompt)
        return Node(
            plan=plan,
            code=code,
            parent=parent_node,
        )

    def _generate_seed_node(self, parent_node: Node):
        return Node(
            plan="Seed node",
            code=parent_node.code,
            parent=parent_node,
            is_seed_node=True,
        )

    def _generate_hyperparam_tuning_node(
        self, parent_node: Node, hyperparam_idea: HyperparamTuningIdea
    ):
        prompt: Any = {
            "Introduction": (
                "You are an experienced AI researcher. You are provided with a previously developed "
                "baseline implementation. Your task is to implement hyperparameter tuning for the following idea: "
                + hyperparam_idea.name
                + ". "
                + hyperparam_idea.description
            ),
            "Base code you are working on": wrap_code(parent_node.code),
            "Scientific validity reflection": str(parent_node.reflection or {}),
            "Advisory scientific follow-up ideas": reflection_suggestions(
                parent_node.reflection
            ),
            "Instructions": {},
        }
        prompt["Instructions"] |= {
            "Implementation guideline": [
                "The code should be a single-file python program that is self-contained and can be executed as-is.",
                "No parts of the code should be skipped, don't terminate the code execution before finishing the script.",
                "Consider relevant advisory scientific follow-ups while tuning; never optimize merely to reverse a null or negative result.",
                "Data saving requirements:",
                "- Save all plottable data (metrics, losses, predictions, etc.) as numpy arrays using np.save()",
                "- Use the following naming convention for saved files:",
                "  ```python",
                "  # At the start of your code",
                "  experiment_data = {",
                "      'hyperparam_tuning_type_1': {",
                "          'dataset_name_1': {",
                "              'metrics': {'train': [], 'val': []},",
                "              'losses': {'train': [], 'val': []},",
                "              'predictions': [],",
                "              'ground_truth': [],",
                "              # Add other relevant data",
                "          },",
                "          # Add additional datasets as needed:",
                "      },",
                "      # Add additional hyperparam tuning types as needed",
                "  }",
                "Make sure to use a filename 'experiment_data.npy' to save the data. Do not use any other filename.",
            ]
        }
        prompt["Instructions"] |= self._prompt_hyperparam_tuning_resp_fmt
        plan, code = self.plan_and_code_query(prompt)
        return Node(
            plan="Hyperparam tuning name: " + hyperparam_idea.name + ".\n" + plan,
            code=code,
            parent=parent_node,
            hyperparam_name=hyperparam_idea.name,
        )

    def _generate_ablation_node(self, parent_node: Node, ablation_idea: AblationIdea):
        prompt: Any = {
            "Introduction": (
                "You are an experienced AI researcher. You are provided with a previously developed "
                "baseline implementation. Your task is to implement the ablation study for the following idea: "
                + ablation_idea.name
                + ". "
                + ablation_idea.description
            ),
            "Base code you are working on": wrap_code(parent_node.code),
            "Scientific validity reflection": str(parent_node.reflection or {}),
            "Advisory scientific follow-up ideas": reflection_suggestions(
                parent_node.reflection
            ),
            "Instructions": {},
        }
        prompt["Instructions"] |= {
            "Implementation guideline": [
                "The code should be a single-file python program that is self-contained and can be executed as-is.",
                "No parts of the code should be skipped, don't terminate the code execution before finishing the script.",
                "Use relevant advisory scientific follow-ups to motivate the ablation and preserve the Research Contract.",
                "Data saving requirements:",
                "- Save all plottable data (metrics, losses, predictions, etc.) as numpy arrays using np.save()",
                "- Use the following naming convention for saved files:",
                "  ```python",
                "  # At the start of your code",
                "  experiment_data = {",
                "      'ablation_type_1': {",
                "          'dataset_name_1': {",
                "              'metrics': {'train': [], 'val': []},",
                "              'losses': {'train': [], 'val': []},",
                "              'predictions': [],",
                "              'ground_truth': [],",
                "              # Add other relevant data",
                "          },",
                "          # Add additional datasets as needed:",
                "          'dataset_name_2': {",
                "              'metrics': {'train': [], 'val': []},",
                "              'losses': {'train': [], 'val': []},",
                "              'predictions': [],",
                "              'ground_truth': [],",
                "              # Add other relevant data",
                "          },",
                "      },",
                "      # Add additional ablation types as needed",
                "  }",
                "Make sure to use a filename 'experiment_data.npy' to save the data. Do not use any other filename.",
            ]
        }
        prompt["Instructions"] |= self._prompt_ablation_resp_fmt
        plan, code = self.plan_and_code_query(prompt)
        return Node(
            plan="Ablation name: " + ablation_idea.name + ".\n" + plan,
            code=code,
            parent=parent_node,
            ablation_name=ablation_idea.name,
        )

    def plan_and_code_query(
        self, prompt, retries=3, *, require_native_tools: bool = True
    ) -> tuple[str, str]:
        """Generate a natural language plan + code in the same LLM call and split them apart."""
        completion_text = None
        protocol_errors = []
        generation_evidence = prompt.pop("Prior generation evidence", {})
        # Older saved configs also default to direct execution. Review is an
        # explicit opt-in; runtime errors still use the normal debug path.
        review_enabled = bool(getattr(self.cfg.agent, "code_review_enabled", False))
        review_history = (
            json.loads(prompt.get("Code Review History", "[]"))
            if review_enabled else []
        )
        last_rejection = None
        for _ in range(retries):
            # Keep tool evidence across repairs, without replaying entire chats.
            if generation_evidence.get("tool_results"):
                prompt["Tool execution evidence"] = json.dumps(
                    generation_evidence["tool_results"], ensure_ascii=False
                )
            last_rejection = None
            try:
                completion_text = (
                    generate_plan_and_code_with_tools(
                        prompt,
                        cfg=self.cfg,
                        registry=self.runtime_tool_registry,
                        require_native_tools=require_native_tools,
                        generation_evidence=generation_evidence,
                    )
                    if self.runtime_tool_registry is not None
                    else query(
                        system_message=prompt,
                        user_message=None,
                        model=self.cfg.agent.code.model,
                        temperature=self.cfg.agent.code.temp,
                    )
                )
            except LLMProtocolError as exc:
                protocol_errors.append(str(exc))
                continue

            code = extract_code(completion_text)
            nl_text = extract_text_up_to_code(completion_text)

            if code:
                # A valid fenced implementation is sufficient to execute a
                # node.  Some gateways omit the prose plan when the response
                # reaches its token limit; that is a protocol degradation, not
                # an implementation failure.
                if not nl_text:
                    nl_text = "Generated implementation (provider omitted the prose plan)."
                if not review_enabled:
                    logger.info("Pre-execution code review disabled; returning code for execution.")
                    return nl_text, code
                try:
                    review = query(
                        system_message=REVIEW_INSTRUCTIONS,
                        user_message=json.dumps(
                            build_review_context(
                                code=code,
                                task_desc=self.task_desc,
                                stage_name=self.stage_name,
                                request=prompt,
                                generation_evidence=generation_evidence,
                            ),
                            ensure_ascii=False,
                            separators=(",", ":"),
                        ),
                        model=self.cfg.agent.code.model,
                        temperature=0.0,
                        max_tokens=1024,
                        func_spec=FunctionSpec(
                            name="review_analysis_code",
                            description="Review implementation using concrete evidence.",
                            json_schema=REVIEW_SCHEMA,
                        ),
                    )
                except LLMProtocolError as exc:
                    protocol_errors.append(str(exc))
                    continue
                feedback = review_feedback(review)
                logger.info(
                    "Pre-execution code review: %s — %s",
                    review.get("decision"), review.get("summary", ""),
                )
                if feedback:
                    review_history.append(review)
                    # Preserve one complete, latest implementation plus compact
                    # review history. Old issues are regression context; the
                    # generator decides which still apply to the current code.
                    for old_key in ("Previous (buggy) implementation", "Previous implementation of this same module"):
                        prompt.pop(old_key, None)
                    prompt["Previous implementation to repair"] = wrap_code(code)
                    prompt["Code Review History"] = json.dumps(review_history, ensure_ascii=False)
                    prompt["Repair instructions"] = (
                        "Repair the supplied implementation and return the complete module. "
                        "Preserve correct computations, definitions and evidence. Use prior "
                        "reviews to avoid regressions; do not reapply corrections already "
                        "satisfied by the current code. Address the latest feedback."
                    )
                    prompt["Code Review Feedback"] = feedback
                    last_rejection = CodeReviewRejected(
                        code=code, plan=nl_text, reviews=review_history,
                        evidence=generation_evidence,
                    )
                    continue
                # merge all code blocks into a single string
                return nl_text, code

            print("Plan + code extraction failed, retrying...")
            prompt["Parsing Feedback"] = (
                "The code extraction failed. Make sure to use the format ```python ... ``` for the code blocks."
            )
            protocol_errors.append("provider returned no parseable Python code")
        if last_rejection is not None:
            raise last_rejection
        print("Final plan + code extraction attempt failed, giving up...")
        if self.runtime_tool_registry is not None or protocol_errors:
            detail = "; ".join(protocol_errors) or "provider returned no parseable code"
            raise LLMProtocolError(detail)
        return "", completion_text  # type: ignore

    def parse_exec_result(
        self, node: Node, exec_result: ExecutionResult, workspace: str
    ):
        logger.info(f"Agent is parsing execution results for node {node.id}")

        node.absorb_exec_result(exec_result)

        prompt = {
            "Introduction": (
                "You are an experienced AI researcher. "
                "You have written code for your research experiment and now need to evaluate the output of the code execution. "
                "Analyze only whether the implementation executed correctly and produced its mandatory outputs. "
                "Set is_bug=true only for a runtime exception, missing mandatory output, or unparsable result. "
                "Negative, null, underpowered, unstable, or hypothesis-falsifying scientific findings are valid outcomes, "
                "not implementation bugs. Summarize those findings with is_bug=false. "
            ),
            "Research idea": self.task_desc,
            "Implementation": wrap_code(node.code),
            "Execution output": wrap_code(node.term_out, lang=""),
        }

        response = cast(
            dict,
            query(
                system_message=prompt,
                user_message=None,
                func_spec=review_func_spec,
                model=self.cfg.agent.feedback.model,
                temperature=self.cfg.agent.feedback.temp,
            ),
        )

        node.analysis = response["summary"]
        node.is_buggy = classify_implementation_bug(
            exc_type=node.exc_type,
            reviewer_is_bug=bool(response["is_bug"]),
            reviewer_summary=node.analysis,
        )
        print(
            "[red]Checking if response contains metric name and description[/red]",
            flush=True,
        )
        print(response)

    def _reflect_on_experiment(
        self, node: Node, artifact_dir: Optional[str] = None
    ) -> dict:
        """Run a validity check inside the experiment loop.

        Reflection is deliberately attached to the experiment node, so it is
        available to later search steps and is not a post-hoc paper-only review.
        """
        reflection_cfg = getattr(self.cfg.agent, "reflection", None)
        if reflection_cfg is None or not reflection_cfg.get("enabled", True):
            return disabled_reflection()

        context_limit = int(reflection_cfg.get("max_context_chars", 12000))
        def limit(value: Any, ratio: float) -> str:
            text = str(value or "")
            max_chars = max(200, int(context_limit * ratio))
            if len(text) <= max_chars:
                return text
            marker = "\n...[middle truncated for reflection]...\n"
            available = max_chars - len(marker)
            head = available * 2 // 3
            return text[:head] + marker + text[-(available - head):]

        contract_marker = "Research Contract (pre-experiment, binding):"
        contract_context = "not available"
        if contract_marker in self.task_desc:
            contract_context = self.task_desc.split(contract_marker, 1)[1]

        ledger_context = "No earlier evidence obligations are recorded."
        ledger_path = os.environ.get("AI_SCIENTIST_ACTION_LEDGER")
        if ledger_path:
            try:
                ledger_payload = json.loads(Path(ledger_path).read_text(encoding="utf-8"))
                ledger_context = json.dumps(
                    {
                        "path": ledger_path,
                        "open_actions": [
                            action
                            for action in ledger_payload.get("actions", [])
                            if action.get("status") == "open"
                        ],
                    },
                    ensure_ascii=True,
                    indent=2,
                )
            except (OSError, json.JSONDecodeError, TypeError) as exc:
                ledger_context = f"Ledger could not be read: {exc}"

        artifact_summary = summarize_experiment_artifacts(
            (node.exp_results_dir, artifact_dir),
            max_chars=max(2000, int(context_limit * 0.25)),
        )
        deterministic_evidence = detect_reflection_evidence(
            node.code, node.term_out, artifact_summary
        )
        module_spec = get_module_spec(self.stage_name)
        if is_real_data_research() and module_spec is not None:
            stage_audit_scope = (
                f"Audit only Stage {module_spec.number} ({module_spec.name}): "
                f"{module_spec.responsibility} Later or earlier module work is not a "
                "mandatory output here. Its absence is expected and must not be called "
                "a blocking anomaly. Scientific concerns and follow-up ideas remain "
                "advisory."
            )
        else:
            stage_audit_scope = (
                "Audit the requirements assigned to the current stage and inherited "
                "from completed stages."
            )

        prompt = {
            "Role": (
                "You are a skeptical scientific methodologist. Interpret one completed "
                "experiment and propose useful follow-up work without acting as a "
                "publication gatekeeper."
            ),
            "Research idea": limit(self.task_desc, 0.10),
            "Binding Research Contract": limit(contract_context, 0.25),
            "Persistent open evidence obligations": limit(ledger_context, 0.15),
            "Plan": limit(node.plan, 0.05),
            "Implementation": wrap_code(limit(node.code, 0.25)),
            "Execution output": wrap_code(limit(node.term_out, 0.12), lang=""),
            "Parsed analysis": limit(node.analysis, 0.05),
            "Metric": str(node.metric) if node.metric else "none",
            "Plot feedback": limit(node.vlm_feedback_summary, 0.05),
            "Saved raw artifact audit": artifact_summary,
            "Machine-detected evidence requiring verification": deterministic_evidence,
            "Current stage audit scope": stage_audit_scope,
            "Audit protocol": [
                "DATA DESIGN: reconstruct included/excluded labels and actual group counts; check imbalance, unit of inference, independence/pseudoreplication, zero-contribution resamples, data provenance, exposure/offsets, and required covariates. Do not mark pass when these are absent from evidence.",
                "METRIC SEMANTICS: write down the actual numerator, denominator, aggregation levels, and threshold sequence implemented in code. Distinguish an individual resampling score from the fraction of selected items passing a threshold. Treat all-0/all-1 values as a saturation alert requiring explanation.",
                "STATISTICAL VALIDITY: compare the full-data and resampling decision rules, including multiple-testing correction, effect threshold and direction. Check model assumptions, convergence, uncertainty, imbalance, and whether valid resamples can actually change the analyzed data.",
                "FALSIFICATION: verify from code and artifacts which required permutation/null tests, negative controls, baselines, sensitivity analyses and genuinely distinct seeds actually ran. A test mentioned only in the plan is missing, not completed.",
                "COMPUTE AUDIT: when the implementation includes scVI, neural/deep training, or large tensor work and CUDA was assigned, verify actual CUDA execution from code plus output/artifacts. A printed or unused device variable is not evidence. CPU-only methods are allowed only with a concrete recorded reason; acceleration must not alter the scientific protocol.",
                "CONTRACT: compare implementation and saved records with the Research Contract embedded in the research idea. List exact violations and missing evidence. If no contract is available, use not_available rather than inventing one post hoc.",
                "Every issue and action must cite concrete code, output, artifact, or contract evidence. Missing raw evidence is itself an issue. Do not reject a result merely because it is strong.",
                "SCIENTIFIC REFLECTION IS ADVISORY: validity may be valid, suspicious, or invalid as your scientific assessment. Put biological interpretation, assumption concerns, alternative analyses, limitations, and future work in suggested_improvements and required_actions. These assessments must remain visible to later search and paper writing but never determine whether the pipeline may continue.",
                "BLOCKING ANOMALIES ARE NARROW: use blocking_anomalies only for a runtime failure, missing mandatory artifact/output, unparsable or non-finite result, synthetic-data substitution, or an actual mutation of the binding primary estimand/cohort/endpoint. A negative/null/underpowered result, failed falsification, violated model assumption, weak biological rationale, or an unconvincing scientific claim is not a blocking anomaly; discuss it and suggest follow-up work instead.",
                "For each earlier ledger action actually fixed, add an action_resolutions item naming its action_id, resolved status, rationale, and exact saved evidence artifact paths. Use waived only for an evidenced terminal scientific outcome. Leaving the action out of required_actions does not close it.",
            ],
        }
        try:
            result = query(
                system_message=prompt,
                user_message=None,
                func_spec=reflection_func_spec,
                model=reflection_cfg.get("model", self.cfg.agent.feedback.model),
                temperature=reflection_cfg.get("temp", 0.2),
                max_tokens=reflection_cfg.get("max_tokens", 2048),
            )
            result = dict(result or {})
            result["evidence"] = list(result.get("evidence") or []) + deterministic_evidence
            normalized = normalize_reflection(result, "llm")
            reflected = normalize_reflection(
                enforce_machine_evidence(normalized, deterministic_evidence),
                "llm",
            )
            return apply_stage_action_gate(
                apply_prespecified_terminal_gate(
                    reflected,
                    self.stage_name or "",
                    node.code,
                    node.term_out,
                    artifact_summary,
                ),
                self.stage_name,
            )
        except Exception as exc:
            # Keep the loop usable when the optional reflection API is unavailable.
            code_lower = (node.code or "").lower()
            output_lower = (node.term_out or "").lower()
            issues = []
            evidence = []
            if " % 2" in code_lower or "%2" in code_lower:
                issues.append("possible deterministic modulo-based label shortcut")
                evidence.append("experiment code contains modulo-based construction")
            if "accuracy" in output_lower and any(
                token in output_lower for token in ("1.0", "100%", "100.0")
            ):
                issues.append("perfect accuracy requires a harder-task check")
                evidence.append("execution output reports perfect accuracy")
            fallback = disabled_reflection()
            fallback.update({
                "validity": "suspicious" if issues else "valid",
                "confidence": 0.35,
                "issues": issues,
                "evidence": evidence + deterministic_evidence,
                "required_actions": (
                    ["inspect data generation and add a stronger baseline"]
                    if issues
                    else []
                ),
                "summary": f"LLM reflection unavailable: {exc}",
            })
            if deterministic_evidence:
                fallback["validity"] = "suspicious"
                fallback["metric_semantics"]["status"] = "warning"
                fallback["metric_semantics"]["evidence"] = deterministic_evidence
                fallback["metric_semantics"]["required_actions"] = [
                    "Resolve each machine-detected metric warning with raw recomputable evidence."
                ]
            return apply_stage_action_gate(
                normalize_reflection(fallback, "heuristic"), self.stage_name
            )

    def _generate_plotting_code(
        self,
        node: Node,
        working_dir: str,
        plot_code_from_prev_stage: str = None,
        revision_context: str | None = None,
    ) -> str:
        """Generate code for plotting experiment results"""
        strict_real_data = is_real_data_research()
        if strict_real_data:
            artifact_files = [
                str(path.relative_to(working_dir))
                for path in Path(working_dir).rglob("*")
                if path.is_file()
            ]
            prompt_guideline = [
                "FINAL REAL-DATA PLOTTING STEP:",
                "All analysis modules have finished. Do not fit models, resample, or recompute statistics.",
                "Read working/artifact_catalog.json first. It is the canonical dict-shaped catalog: artifacts[logical_name] contains an absolute materialized path and stage_name.",
                "Prefer `from ai_scientist.analysis_runtime import load_analysis_inputs` followed by `inputs = load_analysis_inputs(['primary_result', 'sensitivity_results'])`; the AI_SCIENTIST_ARTIFACT_CATALOG environment variable is already configured.",
                "Never assume that a selected node's parent chain contains every earlier stage, and never hard-code stage_1/primary_result.json or any guessed filename path.",
                "Available files: " + json.dumps(artifact_files, ensure_ascii=True),
                "Create only 3-5 paper-relevant figures from exact saved CSV/JSON/NPY/NPZ values.",
                "Prefer patient-level estimates, confidence/stability summaries, falsification results, and sensitivity comparisons that the artifacts actually support.",
                "Do not invent values and do not add training curves unless an upstream artifact contains genuine training records.",
                "Start with matplotlib, numpy, pandas, json, os, and pathlib imports as needed.",
                "Set working_dir = os.path.join(os.getcwd(), 'working') and save PNG files directly there.",
                "If a legacy path-based read is necessary, use the absolute `path` from the catalog record; do not assume experiment_data.npz is at the top level.",
                "Use basic matplotlib, descriptive labels, and close every figure.",
            ]
        else:
            numpy_indexes = [
                path.name for path in find_numpy_experiment_indexes(working_dir)
            ]
            experiment_data_label = ", ".join(numpy_indexes) or "no NumPy index saved"
            prompt_guideline = [
                "AVAILABLE DATA: ",
                f"NumPy experiment indexes: {experiment_data_label}",
                "Raw CSV/JSON artifacts in working_dir are also authoritative plotting inputs.",
                "REQUIREMENTS: ",
                "The code should start with matplotlib, numpy, and os imports.",
                "Set working_dir = os.path.join(os.getcwd(), 'working').",
                "Create standard visualizations of experiment results and save all plots to working_dir.",
                "Include training/validation curves if available.",
                "ONLY plot saved NPY/NPZ/CSV/JSON data; do not make up values.",
                "Use basic matplotlib, descriptive names and titles, and close every figure.",
                "Generate at most 5 figures.",
                "Use the following experiment code to infer the data to plot: " + node.code,
            ]
        # Keep plotting requirements explicit because generated code can
        # otherwise choose a dark UI theme that is unreadable in print.
        prompt_guideline.extend(SCIENTIFIC_PLOTTING_GUIDELINES)
        prompt_guideline.extend(
            [
                "Use the scientific background to understand the research question, biological setting, and proposed comparison. A hypothesis is not an observed finding: saved experiment artifacts take precedence over background and analysis prose.",
                "In the existing brief outline before the code, state what each proposed figure will help the reader understand, which groups or quantities it compares, and which saved artifacts or fields support it. Infer that purpose from the research question and completed results; no upstream per-figure purpose is supplied.",
                "Identify the experimental unit, variable meanings, units, and uncertainty from saved evidence before choosing visual encodings. Select scientifically related quantities instead of plotting the first numeric columns or guessing meaning from column-name keywords. Omit unsupported comparisons and do not force the data to support the hypothesis.",
            ]
        )

        completed_analyses = {}
        for label, selected_node in (
            ("Stage 1", getattr(self, "best_stage1_node", None)),
            ("Stage 2", getattr(self, "best_stage2_node", None)),
            ("Stage 3", getattr(self, "best_stage3_node", None)),
            (self.stage_name or "Current analysis", node),
        ):
            analysis = getattr(selected_node, "analysis", None)
            if analysis:
                completed_analyses[label] = str(analysis)[:6000]
        # add instruction for format
        plotting_prompt = {
            "Scientific background (proposed research, not observed results)": (
                _plotting_research_context(self.task_desc)
            ),
            "Completed analysis summaries (verify against saved artifacts)": (
                completed_analyses
            ),
            "Instructions": {},
        }
        plotting_prompt["Instructions"] |= self._prompt_resp_fmt
        plotting_prompt["Instructions"] |= {
            "Plotting code guideline": prompt_guideline,
        }
        if revision_context:
            plotting_prompt["Instructions"]["Previous attempt review"] = [
                "The previous plotting implementation did not satisfy the runtime artifact contract.",
                "Revise the implementation using this execution evidence; do not suppress the error or invent replacement data.",
                revision_context,
            ]

        # For stage 3, initialize with stage 2's plotting code
        if (
            self.stage_name
            and self.stage_name.startswith("3_")
            and plot_code_from_prev_stage
        ):
            prompt_guideline.extend(
                [
                    "IMPORTANT: Use the following base plotting code as a starting point:",
                    "Base plotting code: " + plot_code_from_prev_stage,
                    "Modify the base plotting code to:",
                    "1. Keep the same data structure and scientific encodings, but rewrite any colors/backgrounds to satisfy the mandatory light publication standard",
                    "2. Add comparison plots between different datasets",
                    "3. Add dataset-specific visualizations if needed",
                    "4. Include clear labels indicating which plots are from which dataset",
                    "5. Use consistent naming conventions for saved files",
                ]
            )
        # For stage 4, initialize with stage 3's plotting code
        elif (
            self.stage_name
            and self.stage_name.startswith("4_")
            and plot_code_from_prev_stage
        ):
            prompt_guideline.extend(
                [
                    "IMPORTANT: This is an ablation study. Use the following base plotting code as a starting point:",
                    "Base plotting code: \n" + plot_code_from_prev_stage,
                    "Modify the base plotting code to:",
                    "1. Keep the same data structure and scientific encodings, but rewrite any colors/backgrounds to satisfy the mandatory light publication standard",
                    "2. Add comparison plots between ablation and baseline results",
                    "3. Add ablation-specific visualizations if needed",
                    "4. Include clear labels indicating which plots are from ablation vs baseline",
                    "5. Use consistent naming conventions for saved files",
                ]
            )

        # Get plotting code from LLM. Real-data plotting consumes the immutable
        # Stage 1-4 artifact catalog and must not inherit Stage 1's mandatory
        # data-audit tool protocol. Keep the legacy benchmark call shape intact.
        if strict_real_data:
            plan, code = self.plan_and_code_query(
                plotting_prompt, require_native_tools=False
            )
        else:
            plan, code = self.plan_and_code_query(plotting_prompt)

        # Ensure the code starts with imports
        if not code.strip().startswith("import"):
            code = "import matplotlib.pyplot as plt\nimport numpy as np\n\n" + code

        node.plot_code = code
        node.plot_plan = plan

        return code

    def _determine_datasets_successfully_tested(self, node: Node) -> List[str]:
        """Determine which datasets are successfully tested based on VLM feedback"""
        plot_analyses = ""
        for i, plot_analysis in enumerate(node.plot_analyses):
            plot_analyses += f"plot {i+1}: {plot_analysis['analysis']}\n"

        determine_prompt = {
            "Introduction": "You are an AI researcher analyzing experiment results. Based on the plot analyses and feedback, determine which datasets are successfully tested. Return reasoning and the dataset names that are successfully executed, or an empty string if no datasets are successfully executed.",
            "Plot analyses": plot_analyses,
            "VLM feedback summary": node.vlm_feedback_summary,
            "Original plotting code": node.plot_code,
            "Response format": (
                "Your response should start with 'REASONING: <reasoning>' to think about the plot analysis and feedback in the first line."
                "In the second line, you should have a list of dataset names that are successfully executed, starting with 'SUCCESSFULLY_TESTED_DATASETS: <list_datasets_successfully_tested>', "
            ),
        }

        retry_count = 0
        retry_limit = 5
        while retry_count < retry_limit:
            response = query(
                system_message=determine_prompt,
                user_message=None,
                model=self.cfg.agent.feedback.model,
                temperature=self.cfg.agent.feedback.temp,
            )

            (
                reasoning,
                datasets_successfully_tested_str,
            ) = _parse_keyword_prefix_response(
                response, "REASONING:", "SUCCESSFULLY_TESTED_DATASETS:"
            )
            print(f"[green]Reasoning:[/green] {reasoning}")
            print(
                f"[green]Datasets successfully tested:[/green] {datasets_successfully_tested_str}"
            )
            if reasoning is not None and datasets_successfully_tested_str is not None:
                if datasets_successfully_tested_str == "":
                    return [""]
                # Split by comma and clean each dataset name
                datasets = [
                    ds.strip() for ds in datasets_successfully_tested_str.split(",")
                ]
                # Filter out empty strings and ensure all elements are strings
                datasets = [ds for ds in datasets if isinstance(ds, str) and ds]
                logger.info(f"Successfully parsed datasets: {datasets}")
                return datasets

            retry_count += 1
            logger.warning(
                f"Failed to parse successfully tested datasets response (attempt {retry_count}/{retry_limit})"
            )

        logger.error(
            f"Failed to parse successfully tested datasets response after {retry_limit} retries. Falling back to an empty list."
        )
        return [""]

    def _analyze_plots_with_vlm(self, node: Node) -> None:
        """Analyze experimental plots using VLM"""
        if not node.plot_paths:
            return

        # for debugging
        print(f"[cyan]Plot paths:[/cyan] {node.plot_paths}")

        def encode_image_to_base64(image_path):
            with open(image_path, "rb") as image_file:
                try:
                    return base64.b64encode(image_file.read()).decode("utf-8")
                except Exception as e:
                    print(f"[red]Error encoding image {image_path}: {e}[/red]")
                    return None

        if not len(node.plot_paths) > 10:
            selected_plots = node.plot_paths
        else:
            print(
                f"[red]Warning: {len(node.plot_paths)} plots received, this may be too many to analyze effectively. Calling LLM to select the most relevant plots to analyze.[/red]"
            )
            # select 10 plots to analyze
            prompt_select_plots = {
                "Introduction": (
                    "You are an experienced AI researcher analyzing experimental results. "
                    "You have been provided with plots from a machine learning experiment. "
                    "Please select 10 most relevant plots to analyze. "
                    "For similar plots (e.g. generated samples at each epoch), select only at most 5 plots at a suitable interval of epochs."
                    "Format your response as a list of plot paths, where each plot path includes the full path to the plot file."
                ),
                "Plot paths": node.plot_paths,
            }

            try:
                response_select_plots = cast(
                    dict,
                    query(
                        system_message=prompt_select_plots,
                        user_message=None,
                        func_spec=plot_selection_spec,
                        model=self.cfg.agent.feedback.model,
                        temperature=self.cfg.agent.feedback.temp,
                    ),
                )

                print(f"[cyan]Plot selection response:[/cyan] {response_select_plots}")
                # Extract the plot paths list
                selected_plots = response_select_plots.get("selected_plots", [])

                # Validate that all paths exist and are image files
                valid_plots = []
                for plot_path in selected_plots:
                    if (
                        isinstance(plot_path, str)
                        and os.path.exists(plot_path)
                        and plot_path.lower().endswith((".png", ".jpg", ".jpeg"))
                    ):
                        valid_plots.append(plot_path)
                    else:
                        logger.warning(f"Invalid plot path received: {plot_path}")

                # Use the validated list
                if valid_plots:
                    print(f"[cyan]Selected valid plots:[/cyan] {valid_plots}")
                    selected_plots = valid_plots
                else:
                    logger.warning(
                        "No valid plot paths found in response, falling back to first 10 plots"
                    )
                    # fallback to first 10 plots
                    # validate node.plot_paths
                    selected_plots = []
                    for plot_path in node.plot_paths[:10]:
                        if os.path.exists(plot_path) and plot_path.lower().endswith(
                            (".png", ".jpg", ".jpeg")
                        ):
                            selected_plots.append(plot_path)
                        else:
                            logger.warning(f"Invalid plot path received: {plot_path}")

            except Exception as e:
                logger.error(
                    f"Error in plot selection: {str(e)}; falling back to first 10 plots"
                )
                # Fallback to using first 10 plots
                selected_plots = node.plot_paths[:10]

        print("[cyan]Before encoding images[/cyan]")
        user_message = [
            {
                "type": "text",
                "text": (
                    "You are an experienced AI researcher analyzing experimental results. "
                    "You have been provided with plots from a machine learning experiment. "
                    f"This experiment is based on the following research idea: {self.task_desc}"
                    "Please analyze these plots and provide detailed insights about the results. "
                    "If you don't receive any plots, say 'No plots received'. "
                    "Never make up plot analysis. "
                    "Please return the analyzes with strict order of uploaded images, but DO NOT include any word "
                    "like 'the first plot'."
                ),
            }
        ] + [
            {
                "type": "image_url",
                "image_url": {
                    "url": f"data:image/jpeg;base64,{encode_image_to_base64(plot_path)}"
                },
            }
            for plot_path in selected_plots
        ]

        response = cast(
            dict,
            query(
                system_message=None,
                user_message=user_message,
                func_spec=vlm_feedback_spec,
                model=self.cfg.agent.vlm_feedback.model,
                temperature=self.cfg.agent.vlm_feedback.temp,
            ),
        )
        print(
            f"[cyan]VLM response from {self.cfg.agent.vlm_feedback.model}:[/cyan] {response}"
        )
        if response["valid_plots_received"]:
            node.is_buggy_plots = False
        else:
            node.is_buggy_plots = True

        for index, analysis in enumerate(response["plot_analyses"]):
            analysis["plot_path"] = node.plot_paths[index]

        node.plot_analyses = response["plot_analyses"]
        node.vlm_feedback_summary = response["vlm_feedback_summary"]

        node.datasets_successfully_tested = (
            self._determine_datasets_successfully_tested(node)
        )

    def _generate_node_summary(self, node: Node) -> dict:
        """Generate a summary of the node's experimental findings"""
        summary_prompt = {
            "Introduction": (
                "You are an AI researcher analyzing experimental results. "
                "Please summarize the findings from this experiment iteration."
            ),
            "Research idea": self.task_desc,
            "Implementation": wrap_code(node.code),
            "Plan": node.plan,
            "Execution output": wrap_code(node.term_out, lang=""),
            "Analysis": node.analysis,
            "Metric": str(node.metric) if node.metric else "Failed",
            "Plot Analyses": (
                node.plot_analyses if hasattr(node, "plot_analyses") else []
            ),
            "VLM Feedback": (
                node.vlm_feedback_summary
                if hasattr(node, "vlm_feedback_summary")
                else ""
            ),
        }

        return cast(
            dict,
            query(
                system_message=summary_prompt,
                user_message=None,
                func_spec={
                    "name": "summarize_experiment",
                    "description": "Summarize experimental findings",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "findings": {
                                "type": "string",
                                "description": "Key findings and results",
                            },
                            "significance": {
                                "type": "string",
                                "description": "Why these results matter",
                            },
                            "next_steps": {
                                "type": "string",
                                "description": "Suggested improvements or next experiments",
                            },
                        },
                        "required": ["findings", "significance"],
                    },
                },
                model=self.cfg.agent.feedback.model,
                temperature=self.cfg.agent.feedback.temp,
            ),
        )


class GPUManager:
    """Manages GPU allocation across processes"""

    def __init__(self, device_ids: List[str]):
        self.device_ids = list(device_ids)
        self.num_gpus = len(self.device_ids)
        self.available_gpus: Set[str] = set(self.device_ids)
        self.gpu_assignments: Dict[str, str] = {}  # process_id -> visible device id

    def acquire_gpu(self, process_id: str) -> str:
        """Assigns a GPU to a process"""
        if not self.available_gpus:
            raise RuntimeError("No GPUs available")
        print(f"Available GPUs: {self.available_gpus}")
        print(f"Process ID: {process_id}")
        gpu_id = min(self.available_gpus)
        print(f"Acquiring GPU {gpu_id} for process {process_id}")
        self.available_gpus.remove(gpu_id)
        self.gpu_assignments[process_id] = gpu_id
        print(f"GPU assignments: {self.gpu_assignments}")
        return gpu_id

    def release_gpu(self, process_id: str):
        """Releases GPU assigned to a process"""
        if process_id in self.gpu_assignments:
            gpu_id = self.gpu_assignments[process_id]
            self.available_gpus.add(gpu_id)
            del self.gpu_assignments[process_id]


def get_visible_gpu_ids() -> List[str]:
    """Get at most two usable device identifiers without initializing CUDA."""
    cuda_visible_devices = os.environ.get("CUDA_VISIBLE_DEVICES")
    if cuda_visible_devices is not None:
        return [
            device.strip()
            for device in cuda_visible_devices.split(",")
            if device.strip() and device.strip() != "-1"
        ][:2]

    try:
        nvidia_smi = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=index",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            check=True,
            timeout=5,
        )
        return [
            line.strip()
            for line in nvidia_smi.stdout.splitlines()
            if line.strip()
        ][:2]
    except (subprocess.SubprocessError, FileNotFoundError, OSError):
        return []


def get_gpu_count() -> int:
    """Compatibility helper returning the capped visible GPU count."""
    return len(get_visible_gpu_ids())


class ParallelAgent:
    def __init__(
        self,
        task_desc: str,
        cfg: Config,
        journal: Journal,
        stage_name=None,
        best_stage3_node=None,
        best_stage2_node=None,
        best_stage1_node=None,
        initial_code=None,
        evaluation_metrics=None,
    ):
        super().__init__()
        self.task_desc = task_desc
        self.cfg = cfg
        self.journal = journal
        self.journal.deduplicate_code = bool(
            self.cfg.agent.search.get("prune_duplicate_code", True)
        )
        self.stage_name = stage_name
        self.best_stage3_node = (
            best_stage3_node  # to initialize ablation stuides (stage 4)
        )
        self.best_stage1_node = (
            best_stage1_node  # to initialize hyperparam tuning (stage 2)
        )
        self.best_stage2_node = (
            best_stage2_node  # to initialize plotting code (stage 3)
        )
        self.initial_code = initial_code
        self.data_preview = None
        self.runtime_tool_registry = (
            build_runtime_tool_registry(cfg) if is_real_data_research() else None
        )
        self.num_workers = cfg.agent.num_workers
        self.gpu_device_ids = get_visible_gpu_ids()
        self.num_gpus = len(self.gpu_device_ids)
        print(f"num_gpus: {self.num_gpus}")
        if self.num_gpus == 0:
            print("No GPUs detected, falling back to CPU-only mode")
        else:
            print(f"Detected {self.num_gpus} GPUs")

        self.gpu_manager = (
            GPUManager(self.gpu_device_ids) if self.num_gpus > 0 else None
        )

        if self.num_gpus > 0:
            self.num_workers = min(self.num_workers, self.num_gpus)
            logger.info(f"Limiting workers to {self.num_workers} to match GPU count")

        self.timeout = self.cfg.exec.timeout
        # A worker includes LLM planning, code execution, metric extraction,
        # reflection, and artifact serialization. Its deadline must be longer
        # than the code-only deadline enforced by Interpreter.
        self.worker_timeout = self.cfg.exec.timeout + 1200
        self.executor = ProcessPoolExecutor(max_workers=self.num_workers)
        self._is_shutdown = False
        self._infrastructure_failures = 0
        self._max_infrastructure_failures = 3
        # Real-data studies receive a contract-derived metric definition from the
        # manager. Legacy benchmark tasks may still ask the LLM to define one.
        self.evaluation_metrics = (
            evaluation_metrics
            if evaluation_metrics is not None
            else self._define_global_metrics()
        )
        self._ablation_state = {  # store ablation names
            "completed_ablations": set(),
        }
        self._hyperparam_tuning_state = {  # store hyperparam tuning ideas
            "tried_hyperparams": set(),
        }

    @property
    def _prompt_resp_fmt(self):
        """Shared response contract for plotting-code generation.

        Plotting generation originally lived on ``MinimalAgent`` because stage
        workers used it. Final real-data plotting is owned by ``ParallelAgent``;
        expose the same contract here so both call sites use one implementation.
        """
        return MinimalAgent._prompt_resp_fmt.fget(self)

    def _generate_plotting_code(
        self,
        node: Node,
        working_dir: str,
        plot_code_from_prev_stage: str = None,
        revision_context: str | None = None,
    ) -> str:
        """Generate plotting code through the worker implementation.

        ``ParallelAgent`` owns final plotting orchestration while
        ``MinimalAgent`` owns the existing prompt construction and code
        extraction. The explicit delegation keeps those responsibilities
        separate without duplicating the prompt logic.
        """
        return MinimalAgent._generate_plotting_code(
            self,
            node,
            working_dir,
            plot_code_from_prev_stage,
            revision_context,
        )

    def _define_global_metrics(self) -> str:
        """Define eval metric to be used across all experiments"""
        prompt = {
            "Introduction": (
                "You are an AI researcher setting up experiments. "
                "Please propose meaningful evaluation metrics that will help analyze "
                "the performance and characteristics of solutions for this research task."
            ),
            "Research idea": self.task_desc,
            "Instructions": [
                "Propose a single evaluation metric that would be useful for analyzing the performance of solutions for this research task.",
                "Note: Validation loss will be tracked separately so you don't need to include it in your response.",
                "Format your response as a list containing:",
                "- name: The name of the metric",
                "- maximize: Whether higher values are better (true/false)",
                "- description: A brief explanation of what the metric measures"
                "Your list should contain only one metric.",
            ],
        }

        response = query(
            system_message=prompt,
            user_message=None,
            model=self.cfg.agent.code.model,
            temperature=self.cfg.agent.code.temp,
        )

        print(f"[green]Defined eval metrics:[/green] {response}")
        return response

    def plan_and_code_query(
        self, prompt, retries=3, *, require_native_tools: bool = True
    ) -> tuple[str, str]:
        """Generate a natural language plan + code in the same LLM call and split them apart."""
        completion_text = None
        protocol_errors = []
        for _ in range(retries):
            try:
                completion_text = (
                    generate_plan_and_code_with_tools(
                        prompt,
                        cfg=self.cfg,
                        registry=self.runtime_tool_registry,
                        require_native_tools=require_native_tools,
                    )
                    if self.runtime_tool_registry is not None
                    else query(
                        system_message=prompt,
                        user_message=None,
                        model=self.cfg.agent.code.model,
                        temperature=self.cfg.agent.code.temp,
                    )
                )
            except LLMProtocolError as exc:
                protocol_errors.append(str(exc))
                continue

            code = extract_code(completion_text)
            nl_text = extract_text_up_to_code(completion_text)

            if code:
                if not nl_text:
                    nl_text = "Generated implementation (provider omitted the prose plan)."
                # merge all code blocks into a single string
                return nl_text, code
            print("Plan + code extraction failed, retrying...")
            prompt["Parsing Feedback"] = (
                "The code extraction failed. Make sure to use the format ```python ... ``` for the code blocks."
            )
        print("Final plan + code extraction attempt failed, giving up...")
        if self.runtime_tool_registry is not None:
            detail = "; ".join(protocol_errors) or "provider returned no parseable code"
            raise LLMProtocolError(detail)
        return "", completion_text

    def _generate_seed_eval_aggregation_node(
        self, node: Node, agg_plotting_code: str
    ) -> Node:
        """Generate a special aggregation node for seed evaluation results"""
        return Node(
            plan="Aggregate results from multiple seeds",
            code="# plotting aggregation code",
            plot_code=agg_plotting_code,
            parent=node,
            is_seed_node=True,
            is_seed_agg_node=True,
        )

    def _run_multi_seed_evaluation(self, node: Node) -> List[Node]:
        """Run multiple seeds of the same node to get statistical metrics.
        Returns a list of nodes with different random seeds."""

        # Convert node to dict for parallel processing
        node_data = node.to_dict()
        node_code = node.code

        # Submit parallel jobs for different seeds
        seed_nodes = []
        futures = []
        for seed in range(self.cfg.agent.multi_seed_eval.num_seeds):
            gpu_id = None
            if self.gpu_manager is not None:
                try:
                    process_id = f"seed_{seed}_worker"
                    gpu_id = self.gpu_manager.acquire_gpu(process_id)
                    logger.info(f"Assigned GPU {gpu_id} to seed {seed}")
                except RuntimeError as e:
                    logger.warning(
                        f"Could not acquire GPU for seed {seed}: {e}. Running on CPU"
                    )

            # Add seed to node code
            node_data["code"] = (
                f"# Set random seed\nimport random\nimport numpy as np\nimport torch\n\nseed = {seed}\nrandom.seed(seed)\nnp.random.seed(seed)\ntorch.manual_seed(seed)\nif torch.cuda.is_available():\n    torch.cuda.manual_seed(seed)\n\n"
                + node_code
            )

            new_ablation_idea = None
            new_hyperparam_idea = None
            best_stage1_plot_code = None
            best_stage2_plot_code = None
            best_stage3_plot_code = None
            seed_eval = True
            memory_summary = ""
            print("[yellow]Starting multi-seed eval...[/yellow]")
            futures.append(
                self.executor.submit(
                    self._process_node_wrapper,
                    node_data,
                    self.task_desc,
                    self.cfg,
                    gpu_id,
                    memory_summary,
                    self.evaluation_metrics,
                    self.stage_name,
                    new_ablation_idea,
                    new_hyperparam_idea,
                    best_stage1_plot_code,
                    best_stage2_plot_code,
                    best_stage3_plot_code,
                    seed_eval,
                    None,
                )
            )

        for future in futures:
            try:
                result_data = future.result(timeout=self.worker_timeout)
                result_node = Node.from_dict(result_data, self.journal)
                print(f"Parent node id: {result_node.parent.id}")
                print(f"Sanity check: actual parent node id: {node.id}")
                # Add node to journal's list and assign its step number
                self.journal.append(result_node)
                seed_nodes.append(self.journal.get_node_by_id(result_node.id))
                print("Added result node to journal")
            except Exception as e:
                logger.error(f"Error in multi-seed evaluation: {str(e)}")

        return seed_nodes

    def _run_plot_aggregation(self, node: Node, seed_nodes: List[Node]) -> Node:
        """Generate an aggregation node for seed evaluation results"""
        if seed_nodes:
            try:
                from .interpreter import Interpreter

                # Create aggregation plotting code
                agg_plotting_code = self._aggregate_seed_eval_results(seed_nodes, node)

                # Create a special aggregation node
                agg_node = self._generate_seed_eval_aggregation_node(
                    node, agg_plotting_code
                )
                agg_node.parent = node

                # Execute aggregation plotting code
                print("[blue]Creating Interpreter for seed node aggregation[/blue]")
                process_interpreter = Interpreter(
                    working_dir=self.cfg.workspace_dir,
                    timeout=self.cfg.exec.timeout,
                    format_tb_ipython=self.cfg.exec.format_tb_ipython,
                    agent_file_name=self.cfg.exec.agent_file_name,
                    env_vars={"AI_SCIENTIST_ROOT": os.getenv("AI_SCIENTIST_ROOT")},
                )

                try:
                    working_dir = process_interpreter.working_dir
                    plot_exec_result = process_interpreter.run(
                        agg_plotting_code,
                        True,
                        run_label="seed_aggregation_plot",
                    )
                    print(plot_exec_result)
                    process_interpreter.cleanup_session()
                    # Save aggregated plots
                    plots_dir = Path(working_dir) / "working"
                    print("[red]plots_dir[/red]", plots_dir)
                    if plots_dir.exists():
                        base_dir = Path(self.cfg.workspace_dir).parent  # .parent
                        run_name = Path(self.cfg.workspace_dir).name
                        exp_results_dir = (
                            base_dir
                            / "logs"
                            / run_name
                            / "experiment_results"
                            / f"seed_aggregation_{agg_node.id}"
                        )
                        print("[red]exp_results_dir[/red]", exp_results_dir)
                        exp_results_dir.mkdir(parents=True, exist_ok=True)

                        # Save plotting code
                        with open(
                            exp_results_dir / "aggregation_plotting_code.py", "w"
                        ) as f:
                            f.write(agg_plotting_code)

                        # Move generated plots
                        for plot_file in plots_dir.glob("*.png"):
                            final_path = exp_results_dir / plot_file.name
                            print("mv_from:plot_file.resolve(): ", plot_file.resolve())
                            print("mv_to:final_path: ", final_path)
                            plot_file.resolve().rename(final_path)
                            web_path = f"../../logs/{Path(self.cfg.workspace_dir).name}/experiment_results/seed_aggregation_{agg_node.id}/{plot_file.name}"
                            agg_node.plots.append(web_path)
                            agg_node.plot_paths.append(str(final_path.absolute()))

                    agg_node.is_buggy = False
                    agg_node.exp_results_dir = exp_results_dir
                    agg_node_dict = agg_node.to_dict()
                    agg_node_new = Node.from_dict(
                        agg_node_dict, self.journal
                    )  # to update the parent-child relationship in the journal
                    # Add aggregation node to journal
                    self.journal.append(agg_node_new)
                finally:
                    if process_interpreter:
                        process_interpreter.cleanup_session()

            except Exception as e:
                print(f"Error in seed result aggregation: {str(e)}")

    def _run_final_real_data_plotting(self, node: Node) -> None:
        """Plot once from the complete immutable artifact chain after Stage 4."""
        from .interpreter import Interpreter

        result_dir = _resolved_results_dir(node.exp_results_dir)
        if result_dir is None or not result_dir.is_dir():
            raise ArtifactContractError("final node has no archived module results")

        plot_workspace = Path(self.cfg.workspace_dir) / "final_plotting"
        plot_working = plot_workspace / "working"
        plot_working.mkdir(parents=True, exist_ok=True)
        for stale_path in plot_working.iterdir():
            if stale_path.is_dir():
                shutil.rmtree(stale_path)
            else:
                stale_path.unlink()

        run_catalog_value = os.environ.get("AI_SCIENTIST_ARTIFACT_CATALOG")
        run_catalog = (
            Path(run_catalog_value).expanduser().resolve()
            if run_catalog_value
            else Path(self.cfg.log_dir) / ARTIFACT_CATALOG_FILENAME
        )
        materialized_catalog = _materialize_final_plot_catalog(
            plot_working,
            catalog_path=run_catalog,
            fallback_result_dir=result_dir,
        )

        interpreter = Interpreter(
            working_dir=plot_workspace,
            timeout=self.cfg.exec.timeout,
            format_tb_ipython=self.cfg.exec.format_tb_ipython,
            agent_file_name="final_plotting.py",
            env_vars={
                "AI_SCIENTIST_UPSTREAM_RESULTS_DIR": str(result_dir),
                "AI_SCIENTIST_ARTIFACT_CATALOG": str(materialized_catalog),
            },
        )
        try:
            plotting_code = None
            plot_result = None
            plotting_failures: list[dict[str, Any]] = []
            revision_context = None
            for attempt in range(1, 4):
                for stale_path in plot_working.glob("*.png"):
                    stale_path.unlink()
                try:
                    plotting_code = self._generate_plotting_code(
                        node,
                        str(plot_working),
                        plot_code_from_prev_stage=None,
                        revision_context=revision_context,
                    )
                    plot_result = interpreter.run(
                        plotting_code,
                        True,
                        run_label=f"final_real_data_plotting_attempt_{attempt}",
                    )
                    if plot_result.exc_type:
                        raise RuntimeError(
                            f"{plot_result.exc_type}: {plot_result.exc_info}"
                        )
                    generated = sorted(plot_working.glob("*.png"))
                    if not generated:
                        raise ArtifactContractError(
                            "plotting code completed without producing a PNG figure"
                        )
                    # A script can execute successfully while producing an
                    # unusable paper figure (for example, one row per
                    # sensitivity setting with height proportional to the row
                    # count). Reject these outputs and give the dimensions to
                    # the next model attempt so it can choose a compact
                    # encoding rather than silently publishing unreadable
                    # labels.
                    figure_shape_issues = []
                    try:
                        from PIL import Image

                        for figure_path in generated:
                            with Image.open(figure_path) as image:
                                width, height = image.size
                            long_side = max(width, height)
                            short_side = max(1, min(width, height))
                            aspect = long_side / short_side
                            if long_side > 6000 or aspect > 4.0:
                                figure_shape_issues.append(
                                    f"{figure_path.name}: {width}x{height}px "
                                    f"(aspect {aspect:.2f})"
                                )
                    except ImportError:
                        logger.info("Pillow unavailable; skipping figure shape validation")
                    if figure_shape_issues:
                        raise ArtifactContractError(
                            "unreadable figure dimensions; keep every figure <= "
                            "6000 px per side and aspect ratio <= 4:1: "
                            + "; ".join(figure_shape_issues)
                        )
                    break
                except Exception as exc:
                    failure = {
                        "attempt": attempt,
                        "error": f"{type(exc).__name__}: {exc}",
                    }
                    plotting_failures.append(failure)
                    revision_context = json.dumps(
                        {
                            **failure,
                            "previous_code": (plotting_code or "")[-12000:],
                            "required_output": (
                                "At least one paper-relevant PNG derived only from "
                                "the cataloged Stage 1-4 artifacts"
                            ),
                        },
                        ensure_ascii=True,
                    )
                    logger.warning(
                        "Final plotting attempt %s/3 failed: %s",
                        attempt,
                        failure["error"],
                    )
            else:
                raise ArtifactContractError(
                    "final plotting exhausted three reviewed implementations: "
                    + "; ".join(item["error"] for item in plotting_failures)
                )

            node.plot_code = plotting_code
            node.absorb_plot_exec_result(plot_result)

            destination = result_dir / "final_plots"
            destination.mkdir(parents=True, exist_ok=True)
            (destination / "plotting_code.py").write_text(
                plotting_code, encoding="utf-8"
            )
            shutil.copy2(
                materialized_catalog,
                destination / "artifact_catalog.json",
            )
            for plot_file in sorted(plot_working.glob("*.png")):
                final_path = destination / plot_file.name
                shutil.copy2(plot_file, final_path)
                node.plot_paths.append(str(final_path.resolve()))
                node.plots.append(str(final_path.resolve()))
            node.plots_generated = bool(node.plot_paths)
            if not node.plots_generated:
                raise ArtifactContractError(
                    "final plotting completed without producing a PNG figure"
                )
            if plotting_failures:
                write_json(
                    destination / "plotting_retries.json",
                    {
                        "attempts_before_success": len(plotting_failures),
                        "failures": plotting_failures,
                        "policy": "execution-reviewed regeneration without data substitution",
                    },
                )
        finally:
            interpreter.cleanup_session()

    @staticmethod
    def _process_node_wrapper(
        node_data,
        task_desc,
        cfg,
        gpu_id: str = None,
        memory_summary: str = None,
        evaluation_metrics=None,
        stage_name=None,
        new_ablation_idea=None,
        new_hyperparam_idea=None,
        best_stage3_plot_code=None,
        best_stage2_plot_code=None,
        best_stage1_plot_code=None,
        seed_eval=False,
        initial_code=None,
    ):
        """Wrapper function that creates a fresh environment for each process"""
        from .interpreter import Interpreter
        from .journal import Node, Journal
        from copy import deepcopy
        import os
        import multiprocessing

        print("Starting _process_node_wrapper")

        # Create process-specific workspace
        process_id = multiprocessing.current_process().name
        workspace = os.path.join(cfg.workspace_dir, f"process_{process_id}")
        os.makedirs(workspace, exist_ok=True)
        print(f"Process {process_id} using workspace: {workspace}")
        # Create process-specific working directory
        working_dir = os.path.join(workspace, "working")
        os.makedirs(working_dir, exist_ok=True)
        # A process-pool worker is reused across candidates.  Remove only its
        # generated artifact directory so one node cannot inherit stale evidence.
        for stale_path in Path(working_dir).iterdir():
            if stale_path.is_dir():
                shutil.rmtree(stale_path)
            else:
                stale_path.unlink()

        if gpu_id is not None:
            os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
            logger.info(f"Process {process_id} assigned to GPU {gpu_id}")
        else:
            os.environ["CUDA_VISIBLE_DEVICES"] = ""
            logger.info(f"Process {process_id} running on CPU")

        # Create minimal agent for worker process with the global metric definition
        worker_agent = MinimalAgent(
            task_desc=task_desc,
            cfg=cfg,
            memory_summary=memory_summary,
            evaluation_metrics=evaluation_metrics,
            stage_name=stage_name,
        )

        # Create interpreter instance for worker process
        print("Creating Interpreter")
        process_interpreter = Interpreter(
            working_dir=workspace,
            timeout=cfg.exec.timeout,
            format_tb_ipython=cfg.exec.format_tb_ipython,
            agent_file_name=cfg.exec.agent_file_name,
        )

        try:
            print(f"stage_name: {stage_name}")
            # Recreate node object from node_data, which becomes a parent node.
            if node_data:
                parent_node = Node.from_dict(node_data, journal=None)
                print(f"Recreated parent node: {parent_node.id}")
            else:
                parent_node = None
                print("No parent node to recreate")

            upstream_results = _resolved_results_dir(
                getattr(parent_node, "exp_results_dir", None)
            )
            if upstream_results is not None:
                os.environ["AI_SCIENTIST_UPSTREAM_RESULTS_DIR"] = str(
                    upstream_results
                )
            else:
                os.environ.pop("AI_SCIENTIST_UPSTREAM_RESULTS_DIR", None)
            if stage_name:
                os.environ["AI_SCIENTIST_STAGE_NAME"] = str(stage_name)

            # Process the node using worker agent
            print("Starting node processing")
            if seed_eval:
                # Use the parent node's code to run the same code again
                child_node = worker_agent._generate_seed_node(parent_node)
                child_node.parent = parent_node
                # Plot code should also be the same as the parent node
                child_node.plot_code = parent_node.plot_code
            else:
                if parent_node is None:
                    if initial_code:
                        print("Executing loaded initial code without LLM rewrite")
                        child_node = Node(
                            plan=(
                                "Execute the vetted implementation supplied by "
                                "--load_code as the stage-1 seed."
                            ),
                            code=initial_code,
                        )
                    else:
                        print("Drafting new node")
                        child_node = worker_agent._draft()
                elif parent_node.is_buggy:
                    print("Debugging node with id: ", parent_node.id)
                    child_node = worker_agent._debug(parent_node)
                    child_node.parent = parent_node
                elif (
                    is_real_data_research()
                    and (get_module_spec(stage_name) is not None)
                    and get_module_spec(stage_name).number > 1
                ):
                    print(f"Generating modular real-data stage: {stage_name}")
                    child_node = worker_agent._generate_real_data_stage_module(
                        parent_node
                    )
                    child_node.parent = parent_node
                else:
                    if (
                        new_hyperparam_idea is not None and new_ablation_idea is None
                    ):  # stage 2
                        child_node = worker_agent._generate_hyperparam_tuning_node(
                            parent_node, new_hyperparam_idea
                        )
                        child_node.parent = parent_node
                        logger.info(
                            f"Processing hyperparam tuning: {child_node.hyperparam_name}"
                        )
                        print(
                            f"[cyan]Running hyperparam tuning: {child_node.hyperparam_name}[/cyan]"
                        )
                    elif (
                        new_ablation_idea is not None and new_hyperparam_idea is None
                    ):  # stage 4
                        child_node = worker_agent._generate_ablation_node(
                            parent_node, new_ablation_idea
                        )
                        child_node.parent = parent_node
                        logger.info(f"Processing ablation: {child_node.ablation_name}")
                        print(
                            f"[cyan]Running ablation study: {child_node.ablation_name}[/cyan]"
                        )
                    else:
                        print("Improving node with id: ", parent_node.id)
                        child_node = worker_agent._improve(parent_node)
                        child_node.parent = parent_node

            # Execute and parse results
            print("Running code")
            exec_result = process_interpreter.run(
                child_node.code,
                True,
                run_label="experiment",
            )
            process_interpreter.cleanup_session()

            module_spec = get_module_spec(stage_name)
            module_ready = False
            module_readiness_details: dict[str, Any] = {}
            if (
                is_real_data_research()
                and module_spec is not None
                and exec_result.exc_type is None
            ):
                try:
                    write_module_manifest(
                        working_dir,
                        stage_name=str(stage_name),
                        required_outputs=module_spec.required_outputs,
                        upstream_dir=upstream_results,
                    )
                except ArtifactContractError as exc:
                    message = f"ArtifactContractError: {exc}"
                    exec_result.term_out.append(message + "\n")
                    exec_result.exc_type = "ArtifactContractError"
                    exec_result.exc_info = {"message": str(exc)}
                    exec_result.exc_stack = []
                else:
                    module_ready, module_readiness_details = _real_data_module_readiness(
                        working_dir, module_spec
                    )
                    if not module_ready:
                        logger.warning(
                            "Real-data module artifact contract is incomplete for %s: %s",
                            child_node.id,
                            module_readiness_details,
                        )

            print("Parsing execution results")
            try:
                worker_agent.parse_exec_result(
                    node=child_node, exec_result=exec_result, workspace=working_dir
                )
            except Exception as exc:
                # Result review is advisory. A gateway may ignore the forced
                # review tool even after the experiment itself completed. Do
                # not discard a valid real-data run for that infrastructure
                # failure; classify from the actual execution status and let
                # mandatory-output validation remain authoritative.
                protocol_message = (
                    "LLM result-review unavailable; execution status used instead: "
                    f"{type(exc).__name__}: {exc}"
                )
                logger.warning(protocol_message)
                child_node.analysis = protocol_message
                child_node.is_buggy = bool(exec_result.exc_type)
                if child_node.is_buggy:
                    child_node.metric = WorstMetricValue()
                child_node.reflection = {
                    "validity": "invalid" if child_node.is_buggy else "valid",
                    "confidence": 0.5,
                    "issues": [protocol_message],
                    "evidence": [
                        "The configured result-review tool call was not returned by the gateway; execution status was retained."
                    ],
                    "required_actions": [
                        "Review manually when the provider is available; this is not an execution failure."
                    ],
                    "summary": protocol_message,
                }

            # Add check for saved data files
            data_files = [
                path.name for path in find_numpy_experiment_indexes(working_dir)
            ]
            # Stable JSON module results are sufficient for real-data metric
            # selection; do not require an auxiliary NPZ index merely to
            # review an already completed module.
            direct_metric_records = _direct_real_data_metric_records(working_dir)
            if not data_files and not direct_metric_records:
                logger.warning(
                    "No .npy or .npz files found in working directory. Data may not have been saved properly."
                )
            else:
                metrics_parser_fallback = False
                if seed_eval:
                    # Use the parent node's parse code to parse the same data files again
                    parse_metrics_code = parent_node.parse_metrics_code
                    parse_metrics_plan = parent_node.parse_metrics_plan
                    print(
                        f"[blue]SEED EVAL: Parse metrics plan:[/blue] {parse_metrics_plan}"
                    )
                    print(
                        f"[blue]SEED EVAL: Parse metrics code:[/blue] {parse_metrics_code}"
                    )
                    child_node.parse_metrics_code = parse_metrics_code
                    child_node.parse_metrics_plan = parse_metrics_plan
                else:
                    # Call LLM to parse data files and extract metrics
                    # A stable result JSON is a valid metric source even when
                    # the caller did not set the real-data environment marker
                    # in a forked worker.  This keeps parser behavior tied to
                    # the published artifact contract rather than process
                    # inheritance details.
                    if direct_metric_records:
                        parse_metrics_plan = (
                            "Read the stable real-data result JSON and print its "
                            "primary scalar metric; do not infer NPZ field names."
                        )
                        parse_metrics_code = _direct_real_data_metric_code(
                            direct_metric_records
                        )
                        child_node.parse_metrics_plan = parse_metrics_plan
                        child_node.parse_metrics_code = parse_metrics_code
                    else:
                        parse_metrics_prompt = {
                        "Introduction": (
                            "You are an AI researcher analyzing experimental results stored in numpy files. "
                            "Write code to load and analyze metrics from the saved NPY/NPZ experiment index."
                        ),
                        "Context": [
                            "Original Code: " + child_node.code,
                        ],
                        "Instructions": [
                            "0. Make sure to get the working directory from os.path.join(os.getcwd(), 'working')",
                            "1. Load one of these exact saved files from the working directory: "
                            + ", ".join(data_files),
                            "1a. np.load(...).item() is appropriate for a scalar object NPY; for NPZ, read its named arrays via loaded.files instead.",
                            "2. Extract metrics for each dataset. Make sure to refer to the original code to understand the structure of the data.",
                            "3. Always print the name of the dataset before printing the metrics",
                            "4. Always print the name of the metric before printing the value by specifying the metric name clearly. Avoid vague terms like 'train,' 'val,' or 'test.' Instead, use precise labels such as 'train accuracy,' 'validation loss,' or 'test F1 score,' etc.",
                            "5. You only need to print the best or final value for each metric for each dataset",
                            "6. DO NOT CREATE ANY PLOTS",
                            "Important code structure requirements:",
                            "  - Do NOT put any execution code inside 'if __name__ == \"__main__\":' block. Do not use 'if __name__ == \"__main__\":' at all.",
                            "  - All code should be at the global scope or in functions that are called from the global scope",
                            "  - The script should execute immediately when run, without requiring any special entry point",
                        ],
                        "Example data loading code": [
                            """
                            import matplotlib.pyplot as plt
                            import numpy as np

                            working_dir = os.path.join(os.getcwd(), 'working')
                            data_path = os.path.join(working_dir, DATA_FILE_NAME_FROM_THE_LIST_ABOVE)
                            loaded = np.load(data_path, allow_pickle=True)
                            if isinstance(loaded, np.lib.npyio.NpzFile):
                                experiment_data = {name: loaded[name] for name in loaded.files}
                                loaded.close()
                            else:
                                experiment_data = loaded.item()
                            """
                        ],
                        "Response format": worker_agent._prompt_metricparse_resp_fmt(),
                    }

                        try:
                            (
                                parse_metrics_plan,
                                parse_metrics_code,
                            ) = worker_agent.plan_and_code_query(parse_metrics_prompt)
                        except LLMInfrastructureError as exc:
                            # Metrics parsing is a reporting convenience, not
                            # the experiment itself. Preserve the executed
                            # node and record the infrastructure limitation;
                            # stable real-data JSON is parsed deterministically
                            # whenever it exists, while legacy NPZ-only nodes
                            # remain inspectable without blocking the pipeline.
                            parse_metrics_plan = (
                                "Deterministic fallback: list available raw metric files "
                                "because the metrics-parser model was unavailable."
                            )
                            parse_metrics_code = (
                                "import os\n"
                                "print('Raw metric files: ' + ', '.join(sorted(os.listdir(os.path.join(os.getcwd(), 'working')))))\n"
                            )
                            metrics_parser_fallback = True
                            child_node.analysis = (
                                (child_node.analysis or "")
                                + "\nLLM metrics parser unavailable; raw artifacts retained: "
                                + str(exc)
                            ).strip()
                        print(f"[blue]Parse metrics plan:[/blue] {parse_metrics_plan}")
                        print(f"[blue]Parse metrics code:[/blue] {parse_metrics_code}")
                        child_node.parse_metrics_plan = parse_metrics_plan
                        child_node.parse_metrics_code = parse_metrics_code
                try:
                    # Execute the parsing code
                    metrics_exec_result = process_interpreter.run(
                        parse_metrics_code,
                        True,
                        run_label="metric_parse",
                    )
                    process_interpreter.cleanup_session()
                    child_node.parse_term_out = metrics_exec_result.term_out
                    child_node.parse_exc_type = metrics_exec_result.exc_type
                    child_node.parse_exc_info = metrics_exec_result.exc_info
                    child_node.parse_exc_stack = metrics_exec_result.exc_stack

                    if metrics_exec_result.exc_type is None:
                        # Extract metrics from the execution output
                        metrics_prompt = {
                            "Introduction": "Parse the metrics from the execution output. You only need the final or best value of a metric for each dataset, not the entire list during training.",
                            "Execution Output": metrics_exec_result.term_out,
                        }
                        print(
                            f"[blue]Metrics_exec_result.term_out: {metrics_exec_result.term_out}[/blue]"
                        )
                        print(
                            f"[blue]Metrics Parsing Execution Result:\n[/blue] {metrics_exec_result}"
                        )

                        if direct_metric_records:
                            metrics_response = {
                                "valid_metrics_received": True,
                                **_metric_value_payload(direct_metric_records),
                            }
                        elif metrics_parser_fallback:
                            metrics_response = {
                                "valid_metrics_received": True,
                                **_metric_value_payload(
                                    [
                                        {
                                            "metric_name": "raw_artifacts_available",
                                            "description": (
                                                "Operational fallback indicating that "
                                                "raw experiment artifacts were retained"
                                            ),
                                            "dataset_name": "experiment",
                                            "final_value": 1.0,
                                            "best_value": 1.0,
                                        }
                                    ]
                                ),
                            }
                        else:
                            metrics_response = cast(
                                dict,
                                query(
                                    system_message=metrics_prompt,
                                    user_message=None,
                                    func_spec=metric_parse_spec,
                                    model=cfg.agent.feedback.model,
                                    temperature=cfg.agent.feedback.temp,
                                ),
                            )
                        # If there is any None value, child_node.metric should be set to WorstMetricValue.
                        # This is achieved by raising an error in the MetricValue class,
                        # which sets child_node.is_buggy to True, thereby
                        # causing child_node.metric to be assigned WorstMetricValue.
                        print(f"[blue]Metrics:[/blue] {metrics_response}")
                        # Some OpenAI-compatible gateways occasionally omit the
                        # required boolean while still returning a complete
                        # metric_names array.  Treat that populated array as the
                        # backward-compatible validity signal instead of
                        # crashing the node with KeyError.
                        valid_metrics_received = metrics_response.get(
                            "valid_metrics_received"
                        )
                        if valid_metrics_received is None:
                            valid_metrics_received = bool(
                                metrics_response.get("metric_names")
                            )
                        if valid_metrics_received:
                            child_node.metric = MetricValue(
                                value={"metric_names": metrics_response["metric_names"]}
                            )
                            logger.info(
                                f"Successfully extracted metrics for node {child_node.id}"
                            )
                        else:
                            child_node.metric = WorstMetricValue()
                            child_node.is_buggy = True
                            logger.error(
                                f"No valid metrics received for node {child_node.id}"
                            )
                    else:
                        # The experiment itself may have completed and written
                        # a stable result even when a legacy metrics parser
                        # failed.  Do not relabel that executable node as a
                        # code bug solely because optional reporting failed.
                        if direct_metric_records:
                            child_node.metric = MetricValue(
                                value={"metric_names": direct_metric_records}
                            )
                            child_node.is_buggy = False
                            child_node.analysis = (
                                (child_node.analysis or "")
                                + "\nStable result JSON recovered after metrics-parser failure."
                            ).strip()
                            logger.warning(
                                "Recovered executable node %s from stable result JSON "
                                "after metrics parsing failure",
                                child_node.id,
                            )
                        else:
                            logger.error(
                                f"Error executing metrics parsing code: {metrics_exec_result.exc_info}"
                            )
                            child_node.metric = WorstMetricValue()
                            child_node.is_buggy = True

                except Exception as e:
                    logger.error(
                        f"Error parsing metrics for node {child_node.id}: {str(e)}"
                    )
                    child_node.metric = WorstMetricValue()
                    child_node.is_buggy = True
                    child_node.parse_exc_type = str(e)
                    child_node.parse_exc_info = None
                    child_node.parse_exc_stack = None
                    child_node.parse_term_out = (
                        "Error parsing metrics. There was an error in the parsing code: "
                        + str(e)
                    )

            # Real-data figures are generated once from the completed module
            # chain, after Stage 4. Candidate nodes should only produce evidence.
            should_plot_now = not child_node.is_buggy and not is_real_data_research()
            if should_plot_now:
                try:
                    retry_count = 0
                    while True:
                        if seed_eval:
                            # Use the parent node's plotting code instead of generating new one
                            plotting_code = parent_node.plot_code
                        else:
                            if (
                                worker_agent.stage_name
                                and worker_agent.stage_name.startswith("3_")
                                and best_stage2_plot_code
                            ):
                                plot_code_from_prev_stage = best_stage2_plot_code
                            elif (
                                worker_agent.stage_name
                                and worker_agent.stage_name.startswith("4_")
                                and best_stage3_plot_code
                            ):
                                plot_code_from_prev_stage = best_stage3_plot_code
                            else:
                                plot_code_from_prev_stage = None

                            plotting_code = worker_agent._generate_plotting_code(
                                child_node, working_dir, plot_code_from_prev_stage
                            )
                        plot_exec_result = process_interpreter.run(
                            plotting_code,
                            True,
                            run_label="plotting",
                        )
                        process_interpreter.cleanup_session()
                        child_node.plot_exec_result = plot_exec_result
                        if child_node.plot_exc_type and retry_count < 3:
                            print(
                                f"[red]Plotting code failed with exception: {child_node.plot_exc_type}[/red]"
                            )
                            print(
                                f"[red]Plotting code term out:[/red] {child_node.plot_term_out}"
                            )
                            print(
                                f"[red]Plotting code code:[/red] {child_node.plot_code}"
                            )
                            retry_count += 1
                            continue
                        else:
                            break

                    print("[blue]Plotting result:[/blue] ", plot_exec_result)
                    # Track generated plots
                    plots_dir = Path(working_dir)
                    if plots_dir.exists():
                        print("Plots directory exists, saving plots to node")
                        # Save the plotting code first
                        base_dir = Path(cfg.workspace_dir).parent
                        run_name = Path(cfg.workspace_dir).name
                        exp_results_dir = (
                            base_dir
                            / "logs"
                            / run_name
                            / "experiment_results"
                            / f"experiment_{child_node.id}_proc_{os.getpid()}"
                        )
                        child_node.exp_results_dir = exp_results_dir
                        exp_results_dir.mkdir(parents=True, exist_ok=True)
                        plot_code_path = exp_results_dir / "plotting_code.py"
                        with open(plot_code_path, "w") as f:
                            f.write(plotting_code)
                        logger.info(f"Saved plotting code to {plot_code_path}")
                        # Save experiment code to experiment_results directory
                        exp_code_path = exp_results_dir / "experiment_code.py"
                        with open(exp_code_path, "w") as f:
                            f.write(child_node.code)
                        logger.info(f"Saved experiment code to {exp_code_path}")
                        # Move experiment data files to experiment_results directory
                        for pattern in ("*.npy", "*.npz"):
                            for exp_data_file in plots_dir.glob(pattern):
                                exp_data_path = exp_results_dir / exp_data_file.name
                                exp_data_file.resolve().rename(exp_data_path)
                                logger.info(f"Saved experiment data to {exp_data_path}")

                        for plot_file in plots_dir.glob("*.png"):
                            # Get the base directory (parent of workspaces/logs)
                            base_dir = Path(cfg.workspace_dir).parent.parent
                            run_name = Path(cfg.workspace_dir).name

                            # Create the final path in logs directory
                            final_path = exp_results_dir / plot_file.name
                            plot_file.resolve().rename(final_path)

                            # Create a web-friendly relative path starting from logs directory
                            web_path = f"../../logs/{Path(cfg.workspace_dir).name}/experiment_results/experiment_{child_node.id}_proc_{os.getpid()}/{plot_file.name}"

                            child_node.plots.append(web_path)  # For visualization
                            child_node.plot_paths.append(
                                str(final_path.absolute())
                            )  # For programmatic access

                            logger.info(
                                f"[green]Generated plot: {plot_file.stem}[/green]"
                            )
                            logger.debug(f"Plot absolute path: {final_path.absolute()}")
                            logger.debug(f"Plot web path: {web_path}")
                except Exception as e:
                    logger.error(
                        f"Error generating plots for node {child_node.id}: {str(e)}"
                    )

                if child_node.plots:
                    try:
                        worker_agent._analyze_plots_with_vlm(child_node)
                        logger.info(
                            f"Generated VLM analysis for plots in node {child_node.id}"
                        )
                    except Exception as e:
                        logger.error(
                            f"Error analyzing plots for node {child_node.id}: {str(e)}"
                        )

            # Reflect inside the experiment loop before the node is returned to
            # the search manager. Seed reruns reuse the parent's design and do
            # not need another expensive validity call.
            if not seed_eval:
                child_node.reflection = worker_agent._reflect_on_experiment(
                    child_node, artifact_dir=working_dir
                )
                if not child_node.exp_results_dir:
                    base_dir = Path(cfg.workspace_dir).parent
                    run_name = Path(cfg.workspace_dir).name
                    child_node.exp_results_dir = (
                        base_dir
                        / "logs"
                        / run_name
                        / "experiment_results"
                        / f"experiment_{child_node.id}_proc_{os.getpid()}"
                    )
                    Path(child_node.exp_results_dir).mkdir(parents=True, exist_ok=True)
                    with open(
                        Path(child_node.exp_results_dir) / "experiment_code.py",
                        "w",
                        encoding="utf-8",
                    ) as experiment_file:
                        experiment_file.write(child_node.code)
                raw_dir = Path(working_dir)
                for pattern in ("*.npy", "*.npz", "*.csv", "*.json", "*.png"):
                    for raw_path in raw_dir.glob(pattern):
                        destination = Path(child_node.exp_results_dir) / raw_path.name
                        if raw_path.is_file() and not destination.exists():
                            shutil.copy2(raw_path, destination)

                reflection_path = (
                    Path(child_node.exp_results_dir) / "scientific_reflection.json"
                )
                with open(reflection_path, "w", encoding="utf-8") as reflection_file:
                    json.dump(
                        child_node.reflection,
                        reflection_file,
                        indent=2,
                        ensure_ascii=True,
                    )
                if child_node.reflection.get("terminal_scientific_outcome"):
                    # The stricter contract-aware reflection takes precedence
                    # over a generic result reviewer that mistakes an enforced
                    # infeasibility gate for an incomplete experiment.
                    child_node.is_buggy = False
                    child_node.is_buggy_plots = False
                if (
                    child_node.reflection.get("validity") == "invalid"
                    and float(child_node.reflection.get("confidence", 0.0)) >= 0.7
                ):
                    child_node.analysis = (
                        (child_node.analysis or "")
                        + "\nIn-loop reflection flagged this result as scientifically invalid: "
                        + child_node.reflection.get("summary", "")
                    ).strip()

            # Real-data modules are selected by execution and artifact
            # readiness, not by whether an LLM invented a scalar metric or
            # judged the scientific finding to be persuasive.  Once the
            # interpreter completed without an exception and the module
            # contract is complete, restore the node to the executable set.
            # Reflection remains attached as advisory scientific evidence.
            if (
                is_real_data_research()
                and module_ready
                and exec_result.exc_type is None
            ):
                child_node.is_buggy = False
                child_node.is_buggy_plots = False
                if child_node.metric is None or isinstance(
                    child_node.metric, WorstMetricValue
                ):
                    child_node.metric = MetricValue(
                        value={
                            "metric_names": [
                                {
                                    "metric_name": "artifact_contract_ready",
                                    "description": (
                                        "Operational readiness indicator; module outputs "
                                        "are complete and recomputable."
                                    ),
                                    "lower_is_better": False,
                                    "data": [
                                        {
                                            "dataset_name": str(stage_name),
                                            "final_value": 1.0,
                                            "best_value": 1.0,
                                        }
                                    ],
                                }
                            ]
                        }
                    )
                child_node.analysis = (
                    (child_node.analysis or "")
                    + "\nModule artifact contract is complete; metric/scientific review is advisory."
                ).strip()

            # Convert result node to dict
            print("Converting result to dict")
            result_data = child_node.to_dict()
            print(f"Result data keys: {result_data.keys()}")
            print(f"Result data size: {len(str(result_data))} chars")
            print("Returning result")
            return result_data

        except CodeReviewRejected as exc:
            # Rejected code never reaches Interpreter.run. Retain it as a
            # failed implementation so normal node/debug budgets apply.
            child_node = exc.to_node(parent=parent_node)
            result_dir = Path(cfg.log_dir) / "experiment_results" / f"experiment_{child_node.id}"
            result_dir.mkdir(parents=True, exist_ok=True)
            child_node.exp_results_dir = str(result_dir)
            (result_dir / "experiment_code.py").write_text(exc.code, encoding="utf-8")
            (result_dir / "code_review.json").write_text(
                json.dumps(child_node.exc_info, ensure_ascii=False, indent=2), encoding="utf-8"
            )
            process_interpreter.cleanup_session()
            from ai_scientist.observability import get_active_archive
            archive = get_active_archive()
            if archive is not None:
                archive.record("code_review_rejected", {
                    "node_id": child_node.id, "stage": stage_name,
                    "executed": False, "scientific_node_consumed": True,
                    "review_count": len(exc.reviews), "artifact_dir": str(result_dir),
                })
            return child_node.to_dict()
        except LLMInfrastructureError as exc:
            print(f"Worker LLM infrastructure error: {str(exc)}")
            import traceback

            traceback.print_exc()
            # Reconstruct project-owned exceptions so provider SDK exception
            # objects never cross the multiprocessing serialization boundary.
            raise type(exc)(str(exc)) from None
        except Exception as exc:
            print(f"Worker process error: {str(exc)}")
            import traceback

            traceback.print_exc()
            raise WorkerProcessError(
                f"{type(exc).__name__}: {exc}\n{traceback.format_exc()}"
            ) from None

    def _generate_hyperparam_tuning_idea(self) -> Optional[HyperparamTuningIdea]:
        """Generate the next hyperparam tuning idea based on what's been done.
        This is minaly for Stage 2 (baseline tuning).
        """
        tried = list(self._hyperparam_tuning_state["tried_hyperparams"])

        hyperparam_tuning_prompt = {
            "Introduction": (
                "You are an AI researcher conducting hyperparameter tuning for baseline experiments. "
                "Based on the current implementation and previous hyperparameter tuning attempts (if any), "
                "propose ONE new hyperparameter tuning idea to see if it improves the performance."
                "You should first check if simply training longer (more epochs) improves the performance."
                "Then try tuning common hyperparameters such as learning rate, batch size, etc."
                "Only propose algorithm-specific and/or model-specific hyperparameters after you have tried the above."
            ),
            "Base code you are working on": wrap_code(self.best_stage1_node.code),
            "Previous Hyperparam Tuning Attempts": {
                "Has been tried": tried if tried else "Nothing has been tried yet.",
            },
            "Instructions": {
                "Requirements": [
                    "1. Identify ONE specific hyperparameter to tune",
                    "2. Ensure the hyperparameter is different from previous attempts",
                ]
            },
            "Response format": (
                "Your response should start with 'HYPERPARAM NAME: <hyperparam name>' on the first line to represent the name of the hyperparameter."
                "The second line should start with 'DESCRIPTION: <description>', a brief description of what hyperparameter is being tuned and why (3-5 sentences). "
            ),
        }

        retry_count = 0
        retry_limit = 5
        while retry_count < retry_limit:
            response = query(
                system_message=hyperparam_tuning_prompt,
                user_message=None,
                model=self.cfg.agent.code.model,
                temperature=self.cfg.agent.code.temp,
            )

            # Parse the response
            hyperparam_name, hyperparam_description = _parse_keyword_prefix_response(
                response, "HYPERPARAM NAME:", "DESCRIPTION:"
            )
            if hyperparam_name and hyperparam_description:
                return HyperparamTuningIdea(
                    name=hyperparam_name, description=hyperparam_description
                )

            retry_count += 1
            logger.warning(
                f"Failed to parse hyperparam tuning response (attempt {retry_count}/{retry_limit})"
            )

        logger.error(
            f"Failed to parse hyperparam tuning response after {retry_limit} retries. Falling back to default idea of increasing learning rate."
        )
        return HyperparamTuningIdea(
            name="increase learning rate", description="increase learning rate"
        )

    def _generate_ablation_idea(self) -> Optional[AblationIdea]:
        """Generate the next ablation idea based on what's been done"""

        # Prepare context of what's been tried
        completed = list(self._ablation_state["completed_ablations"])
        required_dataset = os.environ.get("AI_SCIENTIST_PREPARED_DATA_DIR") or os.environ.get(
            "AI_SCIENTIST_REQUIRED_DATA_PATHS"
        ) or os.environ.get("AI_SCIENTIST_REQUIRED_DATA_PATH")
        provenance_ablation_rule = (
            "4. This is a strict real-data run: do not propose synthetic datasets, "
            "simulated effects, or synthetic spike-ins; ablate only using the recorded "
            "real observations and traceable resampling."
            if required_dataset
            else "4. If you have only used a single synthetic dataset throughout the "
            "experiment, one of your ablations should be to use multiple synthetic "
            "datasets (at least 3 different datasets)"
        )

        ablation_prompt = {
            "Introduction": (
                "You are an AI researcher conducting ablation studies. "
                "Based on the current implementation and previous ablations (if any), "
                "propose ONE new ablation study that tests a different aspect of the model."
            ),
            "Base code you are working on": wrap_code(self.best_stage3_node.code),
            "Previous Ablations": {
                "Has been tried": (
                    completed if completed else "Nothing has been tried yet."
                ),
            },
            "Instructions": {
                "Requirements": [
                    "1. Identify ONE specific component/feature to ablate",
                    "2. Ensure the ablation is different from previous completed or running attempts",
                    "3. The ablation should be a new idea, not a variation of previous ideas",
                    provenance_ablation_rule,
                ]
            },
            "Response format": (
                "Your response should start with 'ABLATION NAME: <ablation name>' on the first line to represent the name of the ablation."
                "The second line should start with 'ABLATION DESCRIPTION: <description>', a brief description of what component is being ablated and why (3-5 sentences), "
            ),
        }

        retry_count = 0
        retry_limit = 5
        while retry_count < retry_limit:
            response = query(
                system_message=ablation_prompt,
                user_message=None,
                model=self.cfg.agent.code.model,
                temperature=self.cfg.agent.code.temp,
            )

            # Parse the response
            ablation_name, ablation_description = _parse_keyword_prefix_response(
                response, "ABLATION NAME:", "ABLATION DESCRIPTION:"
            )
            if ablation_name and ablation_description:
                return AblationIdea(
                    name=ablation_name, description=ablation_description
                )

            retry_count += 1
            logger.warning(
                f"Failed to parse ablation response (attempt {retry_count}/{retry_limit})"
            )

        logger.error(
            f"Failed to parse ablation response after {retry_limit} retries. Falling back to default idea of removing dropout."
        )
        return AblationIdea(name="add one more layer", description="add one more layer")

    def _get_leaves(self, node: Node) -> List[Node]:
        """Get all leaf nodes in the subtree rooted at node."""
        if not node.children:
            return [node]

        leaves = []
        for child in node.children:
            leaves.extend(self._get_leaves(child))
        return leaves

    def _select_parallel_nodes(self) -> List[Optional[Node]]:
        """Select N nodes to process in parallel,
        balancing between tree exploration and exploitation.
        Note:
        - This function runs in the main process.
        Some design considerations:
        - For Stage 2 and 4, we generate nodes in the main process and
        send them to worker processes.
        This is to make sure we don't run duplicate ideas in parallel.
        - For Stage 1 and 3, we generate nodes in worker processes.
        """
        nodes_to_process = []
        processed_trees = set()
        search_cfg = self.cfg.agent.search
        print(f"[cyan]self.num_workers: {self.num_workers}, [/cyan]")
        max_children = int(search_cfg.get("max_children_per_parent", 3))

        def can_expand(node: Optional[Node]) -> bool:
            if node is None or getattr(node, "pruned", False):
                return node is None
            return len(node.children) < max_children

        # --load_code is an executable seed, not merely prompt context. Run it
        # alone first so its audited behavior cannot be lost in an LLM rewrite.
        if (
            self.initial_code
            and not self.journal.nodes
            and (self.stage_name or "").startswith("1_")
        ):
            return [None]

        while len(nodes_to_process) < self.num_workers:
            # Initial drafting phase, creating root nodes
            print(
                f"Checking draft nodes... num of journal.draft_nodes: {len(self.journal.draft_nodes)}, search_cfg.num_drafts: {search_cfg.num_drafts}"
            )
            if len(self.journal.draft_nodes) < search_cfg.num_drafts:
                nodes_to_process.append(None)
                continue

            # Get viable trees
            viable_trees = [
                root
                for root in self.journal.draft_nodes
                if not getattr(root, "pruned", False)
                and not all(
                    leaf.is_buggy
                    or getattr(leaf, "pruned", False)
                    for leaf in self._get_leaves(root)
                )
            ]

            # Debugging phase (with some probability while viable trees exist).
            # If every current tree is invalid, debugging is the only useful
            # action; never return an empty task list and silently burn a step.
            if random.random() < search_cfg.debug_prob or not viable_trees:
                print("Checking debuggable nodes")
                # print(f"Buggy nodes: {self.journal.buggy_nodes}")
                try:
                    debuggable_nodes = None
                    print("Checking buggy nodes...")
                    buggy_nodes = self.journal.buggy_nodes
                    print(f"Type of buggy_nodes: {type(buggy_nodes)}")
                    print(f"Length of buggy_nodes: {len(buggy_nodes)}")

                    for i, n in enumerate(buggy_nodes):
                        if not isinstance(n, Node):
                            print(f"Found non-Node object in journal.buggy_nodes: {n}")
                            raise ValueError(
                                "Found non-Node object in journal.buggy_nodes"
                            )
                    debuggable_nodes = [
                        n
                        for n in self.journal.buggy_nodes
                        if (
                            isinstance(n, Node)
                            and n.is_leaf
                            and not n.pruned
                            and n.debug_depth <= search_cfg.max_debug_depth
                            and can_expand(n)
                        )
                    ]
                except Exception as e:
                    print(f"Error getting debuggable nodes: {e}")
                if debuggable_nodes:
                    print("Found debuggable nodes")
                    node = random.choice(debuggable_nodes)
                    tree_root = node
                    while tree_root.parent:
                        tree_root = tree_root.parent

                    tree_id = id(tree_root)
                    if tree_id not in processed_trees or (
                        viable_trees and len(processed_trees) >= len(viable_trees)
                    ):
                        nodes_to_process.append(node)
                        processed_trees.add(tree_id)
                        continue

                if not viable_trees:
                    # All roots are currently invalid and none can be repaired
                    # within max_debug_depth. Report a terminal search state to
                    # the manager instead of spinning through empty steps.
                    break

            # Special handling for Stage 4 (Ablation Studies)
            print(f"[red]self.stage_name: {self.stage_name}[/red]")
            # print(f"[red]self.best_stage3_node: {self.best_stage3_node}[/red]")
            if self.stage_name and self.stage_name.startswith("4_"):
                if can_expand(self.best_stage3_node):
                    nodes_to_process.append(self.best_stage3_node)
                    continue
                break
            # Special handling for Stage 2 (Hyperparam tuning for baseline)
            elif self.stage_name and self.stage_name.startswith("2_"):
                if can_expand(self.best_stage1_node):
                    nodes_to_process.append(self.best_stage1_node)
                    continue
                break
            else:  # Stage 1, 3 (normal best-first search)
                # Improvement phase
                print("Checking good nodes..")
                good_nodes = [n for n in self.journal.good_nodes if can_expand(n)]
                if not good_nodes:
                    # Do not silently create unlimited new drafts once the
                    # configured root count or breadth limit is exhausted.
                    break

                # Get best node from unprocessed tree if possible
                best_node = self.journal.get_best_node(cfg=self.cfg)
                tree_root = best_node
                while tree_root.parent:
                    tree_root = tree_root.parent

                tree_id = id(tree_root)
                if (
                    can_expand(best_node)
                    and (
                        tree_id not in processed_trees
                        or len(processed_trees) >= len(viable_trees)
                    )
                ):
                    nodes_to_process.append(best_node)
                    processed_trees.add(tree_id)
                    continue

                # If we can't use best node (tree already processed), try next best nodes
                for node in sorted(good_nodes, key=lambda n: n.metric, reverse=True):
                    tree_root = node
                    while tree_root.parent:
                        tree_root = tree_root.parent
                    tree_id = id(tree_root)
                    if (
                        can_expand(node)
                        and (
                            tree_id not in processed_trees
                            or len(processed_trees) >= len(viable_trees)
                        )
                    ):
                        nodes_to_process.append(node)
                        processed_trees.add(tree_id)
                        break
                else:
                    break

        return nodes_to_process

    def step(self, exec_callback: ExecCallbackType):
        print("Selecting nodes to process")
        nodes_to_process = self._select_parallel_nodes()
        print(f"Selected nodes: {[n.id if n else None for n in nodes_to_process]}")

        # An empty selection means the search policy has no legal expansion
        # left.  Returning from ``step`` without adding a node makes the
        # manager retry the same state forever, which is especially easy to
        # trigger when optional plot review leaves ``is_buggy_plots`` unset.
        # Surface a terminal search state so the stage manager can either
        # select an existing valid node or fail with a bounded diagnostic.
        if not nodes_to_process:
            raise SearchExhaustedError(
                f"No expandable nodes remain in stage {self.stage_name}; "
                f"generated={len(self.journal.nodes)}"
            )

        # Convert nodes to dicts
        node_data_list = []
        for node in nodes_to_process:
            if node:
                try:
                    node_data = node.to_dict()
                    _safe_pickle_test(node_data, f"node {node.id} data")
                    node_data_list.append(node_data)
                except Exception as e:
                    logger.error(f"Error preparing node {node.id}: {str(e)}")
                    raise
            else:
                node_data_list.append(None)  # None means new draft

        memory_cfg = self.cfg.agent.get("memory", {})
        summary_cfg = self.cfg.agent.get("summary", {})
        memory_summary = self.journal.build_memory(
            model=memory_cfg.get(
                "model", summary_cfg.get("model", "gpt-5.6-sol")
            ),
            temp=memory_cfg.get("temp", summary_cfg.get("temp", 0.3)),
            max_tokens=memory_cfg.get("max_tokens", 1200),
            long_term_max_chars=memory_cfg.get("long_term_max_chars", 8000),
            short_term_max_chars=memory_cfg.get("short_term_max_chars", 5000),
            new_events_max_chars=memory_cfg.get("new_events_max_chars", 8000),
        )

        print("Submitting tasks to process pool")
        futures = []
        for node_data in node_data_list:
            gpu_id = None
            if self.gpu_manager is not None:
                try:
                    # Get current process ID for GPU assignment
                    process_id = f"worker_{len(futures)}"
                    gpu_id = self.gpu_manager.acquire_gpu(process_id)
                    logger.info(f"Assigned GPU {gpu_id} to process {process_id}")
                except RuntimeError as e:
                    logger.warning(f"Could not acquire GPU: {e}. Running on CPU")

            if (
                not is_real_data_research()
                and
                self.stage_name
                and self.stage_name.startswith("2_")
                and node_data["is_buggy"] is False
            ):
                new_hyperparam_idea = self._generate_hyperparam_tuning_idea()
                self._hyperparam_tuning_state["tried_hyperparams"].add(
                    new_hyperparam_idea.name
                )
                new_ablation_idea = None
            elif (
                not is_real_data_research()
                and
                self.stage_name
                and self.stage_name.startswith("4_")
                and node_data["is_buggy"] is False
            ):
                new_ablation_idea = self._generate_ablation_idea()
                self._ablation_state["completed_ablations"].add(new_ablation_idea.name)
                new_hyperparam_idea = None
            else:
                new_ablation_idea = None
                new_hyperparam_idea = None

            best_stage1_plot_code = (
                self.best_stage1_node.plot_code if self.best_stage1_node else None
            )
            best_stage2_plot_code = (
                self.best_stage2_node.plot_code if self.best_stage2_node else None
            )
            best_stage3_plot_code = (
                self.best_stage3_node.plot_code if self.best_stage3_node else None
            )
            seed_eval = False
            futures.append(
                self.executor.submit(
                    self._process_node_wrapper,
                    node_data,
                    self.task_desc,
                    self.cfg,
                    gpu_id,
                    memory_summary,
                    self.evaluation_metrics,
                    self.stage_name,
                    new_ablation_idea,
                    new_hyperparam_idea,
                    best_stage1_plot_code,
                    best_stage2_plot_code,
                    best_stage3_plot_code,
                    seed_eval,
                    (
                        self.initial_code
                        if node_data is None
                        and not self.journal.nodes
                        and (self.stage_name or "").startswith("1_")
                        else None
                    ),
                )
            )

        # Add results to journal
        print("Waiting for results")
        for i, future in enumerate(futures):
            try:
                print("About to get result from future")
                result_data = future.result(timeout=self.timeout)
                self._infrastructure_failures = 0
                if "metric" in result_data:
                    print(f"metric type: {type(result_data['metric'])}")
                    print(f"metric contents: {result_data['metric']}")

                # Create node and restore relationships using journal.
                # Journal acts as a database to look up a parent node,
                # and add the result node as a child.
                result_node = Node.from_dict(result_data, self.journal)
                print("[red]Investigating if result node has metric[/red]", flush=True)
                print(result_node.metric)
                # Update hyperparam tuning state if in Stage 2
                self._update_hyperparam_tuning_state(result_node)
                # Update ablation state if in Stage 4
                self._update_ablation_state(result_node)

                # Add node to journal's list and assign its step number
                self.journal.append(result_node)
                print("Added result node to journal")

            except TimeoutError:
                print("Worker process timed out, couldn't get the result")
                logger.error(f"Worker process timed out, couldn't get the result")
                self._infrastructure_failures += 1
                for pending_future in futures:
                    pending_future.cancel()
                self._restart_executor()
                if self._infrastructure_failures >= self._max_infrastructure_failures:
                    raise RuntimeError(
                        "Worker pool exceeded its deadline repeatedly; aborting "
                        "instead of retrying indefinitely"
                    )
                break
            except Exception as e:
                if isinstance(e, LLMInfrastructureError):
                    self._infrastructure_failures += 1
                    try:
                        from ai_scientist.observability import get_active_archive

                        archive = get_active_archive()
                        if archive is not None:
                            archive.record(
                                "infrastructure_retry",
                                {
                                    "kind": (
                                        "llm_tool_protocol"
                                        if isinstance(e, LLMProtocolError)
                                        else "llm_transport"
                                    ),
                                    "stage": self.stage_name,
                                    "attempt": self._infrastructure_failures,
                                    "error": str(e),
                                    "scientific_node_consumed": False,
                                },
                            )
                    except Exception:
                        pass
                    if self._infrastructure_failures < self._max_infrastructure_failures:
                        logger.warning(
                            "LLM infrastructure failure; retrying without consuming "
                            "a scientific node"
                        )
                        continue
                    raise RuntimeError(
                        "LLM infrastructure health failed repeatedly; aborting before "
                        "the failure can be misclassified as a scientific result"
                    ) from e
                print(f"Error processing node: {str(e)}")
                logger.error(f"Error processing node: {str(e)}")
                import traceback

                traceback.print_exc()
                raise
            finally:
                # Release GPU for this process if it was using one
                process_id = f"worker_{i}"
                if (
                    self.gpu_manager is not None
                    and process_id in self.gpu_manager.gpu_assignments
                ):
                    self.gpu_manager.release_gpu(process_id)
                    logger.info(f"Released GPU for process {process_id}")

    def _update_hyperparam_tuning_state(self, result_node: Node):
        """Update hyperparam tuning tracking state based on execution results."""
        if not self.stage_name or not self.stage_name.startswith("2_"):
            return

        hyperparam_name = result_node.hyperparam_name
        if hyperparam_name is None:
            print(
                f"[red]hyperparam_name is None for result_node: {result_node.id}[/red]"
            )
            return

        if not result_node.is_buggy:
            self._hyperparam_tuning_state["tried_hyperparams"].add(hyperparam_name)
            logger.info(f"Hyperparam tuning {hyperparam_name} ran successfully")
        else:
            logger.warning(f"Hyperparam tuning {hyperparam_name} failed")

    def _update_ablation_state(self, result_node: Node):
        """Update ablation tracking state based on execution results.

        Args:
            result_node: Node containing ablation execution results
        """
        if not self.stage_name or not self.stage_name.startswith("4_"):
            return

        ablation_name = result_node.ablation_name
        if ablation_name is None:
            print(f"[red]ablation_name is None for result_node: {result_node.id}[/red]")
            return

        if not result_node.is_buggy:
            self._ablation_state["completed_ablations"].add(ablation_name)
            logger.info(f"Ablation {ablation_name} completed successfully")

    def _aggregate_seed_eval_results(
        self, seed_nodes: List[Node], parent_node: Node
    ) -> str:
        """Generate aggregated plots from multi-seed evaluation results.

        Args:
            seed_nodes: List of nodes from seed evaluation
            parent_node: The original node that was evaluated

        Returns:
            str: The plotting code for aggregated results
        """
        prompt_guideline = []
        prompt_guideline += [
            "REQUIREMENTS: ",
            "The code should start with:",
            "  import matplotlib.pyplot as plt",
            "  import numpy as np",
            "  import os",
            "  working_dir = os.path.join(os.getcwd(), 'working')",
            "Create standard visualizations of experiment results",
            "Save all plots to working_dir",
            "Include training/validation curves if available",
            "ONLY plot data that exists in the saved NPY/NPZ/CSV/JSON artifacts - DO NOT make up or simulate any values",
            "Use basic matplotlib without custom styles",
            "Each plot should be in a separate try-except block",
            "Always close figures after saving",
            "Always include a title for each plot, and be sure to use clear subtitles—such as 'Left: Ground Truth, Right: Generated Samples'—while also specifying the type of dataset being used.",
            "Make sure to use descriptive names for figures when saving e.g. always include the dataset name and the type of plot in the name",
            "When there are many similar figures to plot (e.g. generated samples at each epoch), make sure to plot only at a suitable interval of epochs so that you only plot at most 5 figures.",
            "Example to extract data from experiment_data: experiment_data['dataset_name_1']['metrics']['train']",
            "Make sure to add legend for standard error bars and means if applicable",
        ]
        prompt_guideline += [
            "Example data loading and plot saving code: ",
            """
                try:
                    experiment_data_path_list = # Make sure to use the correct experiment data path that's provided in the Experiment Data Path section
                    all_experiment_data = []
                    for experiment_data_path in experiment_data_path_list:
                        experiment_data = np.load(os.path.join(os.getenv("AI_SCIENTIST_ROOT"), experiment_data_path), allow_pickle=True).item()
                        all_experiment_data.append(experiment_data)
                except Exception as e:
                    print(f'Error loading experiment data: {{e}}')

                try:
                    # First plot
                    plt.figure()
                    # ... plotting code ...
                    plt.savefig('working_dir/[plot_name_1].png')
                    plt.close()
                except Exception as e:
                    print(f"Error creating plot1: {{e}}")
                    plt.close()  # Always close figure even if error occurs

                try:
                    # Second plot
                    plt.figure()
                    # ... plotting code ...
                    plt.savefig('working_dir/[plot_name_2].png')
                    plt.close()
                except Exception as e:
                    print(f"Error creating plot2: {{e}}")
                    plt.close()
            """,
        ]
        prompt_guideline.extend(SCIENTIFIC_PLOTTING_GUIDELINES)
        # add instruction for format
        plotting_prompt = {
            "Introduction": (
                "You are an expert in data visualization and plotting. "
                "You are given a set of evaluation results and the code that was used to plot them. "
                "Your task is to write a new plotting code that aggregate the results "
                "e.g. for example, by adding mean values and standard error bars to the plots."
            ),
            "Instructions": {},
        }
        plotting_prompt["Instructions"] |= {
            "Response format": (
                "Your response should be a brief outline/sketch of your proposed solution in natural language (7-10 sentences), "
                "followed by a single markdown code block (wrapped in ```) which implements this solution and prints out the evaluation metric(s) if applicable. "
                "There should be no additional headings or text in your response. Just natural language text followed by a newline and then the markdown code block. "
            )
        }
        plotting_prompt["Instructions"] |= {
            "Plotting code guideline": prompt_guideline,
        }
        plotting_prompt["Instructions"] |= {
            "Plotting code reference": (
                "plotting code 1:\n" + seed_nodes[0].plot_code + "\n\n"
                "plotting code 2:\n" + seed_nodes[1].plot_code + "\n\n"
                "plotting code 3:\n" + seed_nodes[2].plot_code + "\n\n"
            ),
            "Experiment Data Path": "\n".join(
                str(
                    next(
                        (
                            candidate
                            for candidate in (
                                Path(node.exp_results_dir) / "experiment_data.npy",
                                Path(node.exp_results_dir) / "experiment_data.npz",
                            )
                            if candidate.is_file()
                        ),
                        Path(node.exp_results_dir) / "experiment_data.npy",
                    )
                )
                for node in seed_nodes[:3]
            ),
        }
        plan, code = self.plan_and_code_query(plotting_prompt)

        print("[green]Plan:[/green]\n", plan)
        print(f"[green]Generated aggregated plotting code:[/green]\n{code}")

        return code

    def __enter__(self):
        return self

    def _stop_executor(self) -> None:
        """Cancel queued work and make every pool process finite."""
        process_table = getattr(self.executor, "_processes", None) or {}
        processes = list(process_table.values())
        self.executor.shutdown(wait=False, cancel_futures=True)
        for process in processes:
            if process.is_alive():
                process.terminate()
        for process in processes:
            process.join(timeout=2)
        for process in processes:
            if process.is_alive():
                process.kill()
                process.join(timeout=2)
        # The non-blocking shutdown above cancels queued futures before worker
        # termination. A final blocking shutdown joins the executor's management
        # threads after every process has become finite.
        self.executor.shutdown(wait=True, cancel_futures=True)

    def _restart_executor(self) -> None:
        """Replace a timed-out pool so abandoned work cannot consume workers."""
        self._stop_executor()
        self.executor = ProcessPoolExecutor(max_workers=self.num_workers)

    def cleanup(self):
        """Cleanup parallel workers and resources"""
        if not self._is_shutdown:
            print("Shutting down parallel executor...")
            try:
                # Release all GPUs
                if self.gpu_manager is not None:
                    for process_id in list(self.gpu_manager.gpu_assignments.keys()):
                        self.gpu_manager.release_gpu(process_id)

                self._stop_executor()

                print("Executor shutdown complete")

            except Exception as e:
                print(f"Error during executor shutdown: {e}")
            finally:
                self._is_shutdown = True

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.cleanup()
