import os.path as osp
import json
import argparse
import shutil
import os
import re
import subprocess
import sys
import traceback
from datetime import datetime
from pathlib import Path

# Bootstrap an immutable source tree before importing any project module.  The
# launcher is re-executed from that snapshot exactly once, so code changes in
# the working tree cannot silently alter an in-flight run.
from scripts.source_snapshot_bootstrap import maybe_reexec_from_snapshot

if __name__ == "__main__":
    maybe_reexec_from_snapshot()

from ai_scientist.llm import create_client

from contextlib import contextmanager
from ai_scientist.treesearch.perform_experiments_bfts_with_agentmanager import (
    IncompleteFullRunError,
    NoValidStage1Result,
    PublicationGateError,
    perform_experiments_bfts,
)
from ai_scientist.treesearch.data_preparation import DataPreparationError
from ai_scientist.treesearch.bfts_utils import (
    idea_to_markdown,
    edit_bfts_config_file,
)
from ai_scientist.perform_plotting import aggregate_plots
from ai_scientist.perform_writeup import perform_writeup
from ai_scientist.perform_icbinb_writeup import (
    perform_writeup as perform_icbinb_writeup,
    gather_citations,
)
from ai_scientist.perform_llm_review import perform_review, load_paper
from ai_scientist.perform_vlm_review import perform_imgs_cap_ref_review
from ai_scientist.utils.token_tracker import token_tracker
from ai_scientist.observability import archive_phase, start_archive
from ai_scientist.pipeline_outcome import PipelineOutcome
from ai_scientist.analysis_runtime import ArtifactContractError, ResumeStateError
from ai_scientist.manuscript_evidence import materialize_real_data_reporting_assets


_ACTIVE_PIPELINE_CONTEXT = {}


class WriteupFailure(RuntimeError):
    """The reporting infrastructure exhausted retries without producing a PDF."""


def has_terminal_scientific_result(manager):
    if manager is None:
        return False
    return any(
        bool((getattr(node, "reflection", None) or {}).get("terminal_scientific_outcome"))
        for journal in manager.journals.values()
        for node in journal.good_nodes
    )


def cleanup_child_processes():
    """Stop only child processes created by this launcher."""
    try:
        import psutil
        import signal

        children = psutil.Process().children(recursive=True)
        for child in children:
            try:
                child.send_signal(signal.SIGTERM)
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                continue
        _, alive = psutil.wait_procs(children, timeout=3)
        for process in alive:
            try:
                process.kill()
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                continue
    except Exception as exc:
        print(f"Process cleanup warning: {exc}")


def print_time():
    print(datetime.now().strftime("%Y-%m-%d %H:%M:%S"))


def save_token_tracker(idea_dir):
    def atomic_json_dump(path, payload):
        temp_path = f"{path}.tmp"
        try:
            with open(temp_path, "w", encoding="utf-8") as f:
                json.dump(payload, f, ensure_ascii=False)
                f.flush()
                os.fsync(f.fileno())
            os.replace(temp_path, path)
        except Exception:
            try:
                os.remove(temp_path)
            except FileNotFoundError:
                pass
            raise

    atomic_json_dump(
        osp.join(idea_dir, "token_tracker.json"), token_tracker.get_summary()
    )
    atomic_json_dump(
        osp.join(idea_dir, "token_tracker_interactions.json"),
        token_tracker.get_interactions(),
    )


def write_run_manifest(path, payload):
    if not path:
        return
    destination = Path(path).resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=True, indent=2, default=str),
        encoding="utf-8",
    )
    os.replace(temporary, destination)


def build_probe_summary(manager, idea_dir):
    populated = [
        (stage_name, journal)
        for stage_name, journal in manager.journals.items()
        if journal.nodes
    ]
    if not populated:
        return {
            "status": "failed",
            "idea_dir": str(Path(idea_dir).resolve()),
            "reason": "probe produced no experiment nodes",
        }
    stage_name, journal = populated[-1]
    best = journal.get_best_node(cfg=manager.cfg)
    log_dir = getattr(getattr(manager, "cfg", None), "log_dir", None)
    return {
        "status": "completed" if best is not None else "failed",
        "idea_dir": str(Path(idea_dir).resolve()),
        "stage": stage_name,
        "node_count": len(journal.nodes),
        "buggy_node_count": len(journal.buggy_nodes),
        "best_node_id": getattr(best, "id", None),
        "metric": str(getattr(best, "metric", "")) if best is not None else None,
        "analysis": getattr(best, "analysis", None) if best is not None else None,
        "scientific_reflection": (
            getattr(best, "reflection", None) if best is not None else None
        ),
        "experiment_results_dir": (
            str(getattr(best, "exp_results_dir", "")) if best is not None else None
        ),
        "manager_path": (
            str((Path(log_dir) / "manager.pkl").resolve()) if log_dir else None
        ),
        "data_bundle_dir": os.environ.get("AI_SCIENTIST_PREPARED_DATA_DIR"),
    }


def reject_stale_idea_file(idea_json_path):
    """Require re-ideation when a sibling Topic Seed was edited afterwards."""
    idea_path = Path(idea_json_path).resolve()
    for suffix in (".md", ".txt"):
        topic_path = idea_path.with_suffix(suffix)
        if topic_path.is_file() and topic_path.stat().st_mtime > idea_path.stat().st_mtime:
            raise ValueError(
                f"ideas file is stale relative to Topic Seed {topic_path}; run "
                f"./run_ai_scientist.sh ideate {topic_path} before experiments"
            )


def required_native_tools_for_idea(idea):
    """Read mandatory provider-native tools from the research contract.

    Tool requirements are part of the data/analysis contract, rather than a
    launcher heuristic based on disease names, model names, or free-form
    prose.  The format is deliberately small so direct ``paper`` launches and
    idea-evolution launches use the same protocol::

        "data_source_constraints": {
            "required_native_tools": ["InspectAnnData", "ScanpyQC"]
        }

    Older contracts without the field retain a format-only fallback for h5ad
    sources, preserving compatibility while new studies become explicit.
    """
    contract = idea.get("Research Contract") or {}
    source_constraints = contract.get("data_source_constraints") or {}
    explicit = source_constraints.get("required_native_tools")
    if explicit is None:
        explicit = contract.get("required_native_tools")
    if explicit is not None:
        if not isinstance(explicit, list) or not all(
            isinstance(name, str) and name.strip() for name in explicit
        ):
            raise ValueError(
                "Research Contract required_native_tools must be a non-empty list "
                "of tool names when provided"
            )
        return list(dict.fromkeys(name.strip() for name in explicit))

    # Compatibility for legacy real-data contracts.  This fallback only uses
    # declared file formats and never guesses from a topic's scientific prose.
    sources = source_constraints.get("primary_data_paths") or []
    has_h5ad = any(
        isinstance(source, dict)
        and str(source.get("path", "")).lower().endswith(".h5ad")
        for source in sources
    )
    return ["InspectAnnData"] if has_h5ad else []


def required_native_tool_calls_for_idea(idea, required_tools):
    """Return the frozen provider-native invocation plan, when declared.

    Tool names alone are sufficient for older contracts, but a structured plan
    removes file-path and scientific-parameter reconstruction from the model's
    code-generation turn. The runtime expands only ``{native_artifact_dir}``;
    every other argument remains exactly as committed here.
    """
    contract = idea.get("Research Contract") or {}
    source_constraints = contract.get("data_source_constraints") or {}
    calls = source_constraints.get("required_native_tool_calls")
    if calls is None:
        return []
    if not isinstance(calls, list) or not calls:
        raise ValueError(
            "Research Contract required_native_tool_calls must be a non-empty list"
        )
    normalized = []
    for index, call in enumerate(calls):
        if not isinstance(call, dict):
            raise ValueError(
                f"required_native_tool_calls[{index}] must be an object"
            )
        name = call.get("tool_name")
        arguments = call.get("arguments")
        if not isinstance(name, str) or not name.strip():
            raise ValueError(
                f"required_native_tool_calls[{index}].tool_name must be a non-empty string"
            )
        if not isinstance(arguments, dict):
            raise ValueError(
                f"required_native_tool_calls[{index}].arguments must be an object"
            )
        normalized.append({"tool_name": name.strip(), "arguments": arguments})
    names = [call["tool_name"] for call in normalized]
    if names != list(required_tools):
        raise ValueError(
            "Research Contract required_native_tool_calls must match "
            "required_native_tools exactly and in the same order"
        )
    return normalized


def parse_arguments():
    parser = argparse.ArgumentParser(description="Run AI scientist experiments")
    parser.add_argument(
        "--writeup-type",
        type=str,
        default="icbinb",
        choices=["normal", "icbinb"],
        help="Type of writeup to generate (normal=8 page, icbinb=4 page)",
    )
    parser.add_argument(
        "--load_ideas",
        type=str,
        default=None,
        help="Path to a JSON file containing pregenerated ideas",
    )
    parser.add_argument(
        "--load_code",
        action="store_true",
        help="If set, load a Python file with same name as ideas file but .py extension",
    )
    parser.add_argument(
        "--idea_idx",
        type=int,
        default=0,
        help="Index of the idea to run",
    )
    parser.add_argument(
        "--add_dataset_ref",
        action="store_true",
        help="If set, add a HF dataset reference to the idea",
    )
    parser.add_argument(
        "--writeup-retries",
        type=int,
        default=3,
        help="Number of writeup attempts to try",
    )
    parser.add_argument(
        "--attempt_id",
        type=int,
        default=0,
        help="Attempt ID, used to distinguish same idea in different attempts in parallel runs",
    )
    parser.add_argument(
        "--model_agg_plots",
        type=str,
        default="gpt-5.6-sol",
        help="Model to use for plot aggregation",
    )
    parser.add_argument(
        "--model_writeup",
        type=str,
        default="gpt-5.6-sol",
        help="Model to use for writeup",
    )
    parser.add_argument(
        "--model_citation",
        type=str,
        default="gpt-5.6-sol",
        help="Model to use for citation gathering",
    )
    parser.add_argument(
        "--num_cite_rounds",
        type=int,
        default=20,
        help="Number of citation rounds to perform",
    )
    parser.add_argument(
        "--model_writeup_small",
        type=str,
        default="gpt-5.6-sol",
        help="Smaller model to use for writeup",
    )
    parser.add_argument(
        "--model_review",
        type=str,
        default="gpt-5.6-sol",
        help="Model to use for review main text and captions",
    )
    parser.add_argument(
        "--model-agent",
        type=str,
        default=None,
        help=(
            "Optional model override for all tree-search agent roles "
            "(code, feedback, reflection, memory, summary, and selection)."
        ),
    )
    parser.add_argument(
        "--skip_writeup",
        "--skip-writeup",
        dest="skip_writeup",
        action="store_true",
        help="If set, skip the writeup process",
    )
    parser.add_argument(
        "--skip_review",
        "--skip-review",
        dest="skip_review",
        action="store_true",
        help="If set, skip the review process",
    )
    parser.add_argument(
        "--probe-only",
        action="store_true",
        help="Run a reduced Stage 1 idea probe without aggregation or writeup.",
    )
    parser.add_argument(
        "--stage1-only",
        action="store_true",
        help=(
            "Run the complete Stage 1 main experiment and stop before Stage 2; "
            "the controller may resume this manager for downstream stages."
        ),
    )
    parser.add_argument(
        "--probe-stage1-iters",
        type=int,
        default=4,
        help="Maximum Stage 1 nodes for --probe-only runs.",
    )
    parser.add_argument(
        "--run-manifest",
        type=str,
        default=None,
        help="Optional JSON path receiving the run directory and terminal status.",
    )
    parser.add_argument(
        "--resume-manager",
        type=str,
        default=None,
        help="Parent manager.pkl used for a result-guided scientific mutation.",
    )
    parser.add_argument(
        "--resume-checkpoint",
        type=str,
        default=None,
        help="Stage checkpoint.pkl used to resume after a downstream process failure.",
    )
    parser.add_argument(
        "--resume-from-stage",
        type=int,
        choices=(1, 2, 3, 4),
        default=None,
        help="Earliest invalidated stage for a scientific mutation.",
    )
    parser.add_argument(
        "--resume-in-place", action="store_true",
        help="Resume the unchanged contract and all saved current-stage nodes after interruption.",
    )
    parser.add_argument(
        "--reuse-data-bundle",
        type=str,
        default=None,
        help="Frozen parent Stage 1A bundle retained by the child contract.",
    )
    return parser.parse_args()


def get_available_gpus(gpu_ids=None):
    """List visible device identifiers without initializing a CUDA runtime."""
    configured = gpu_ids if gpu_ids is not None else os.getenv("CUDA_VISIBLE_DEVICES")
    if configured is not None:
        return [
            gpu_id.strip()
            for gpu_id in configured.split(",")
            if gpu_id.strip() and gpu_id.strip() != "-1"
        ][:2]
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=index", "--format=csv,noheader,nounits"],
            check=True,
            capture_output=True,
            text=True,
            timeout=5,
        )
    except (FileNotFoundError, subprocess.SubprocessError, OSError):
        return []
    return [line.strip() for line in result.stdout.splitlines() if line.strip()][:2]


def _config_model_names(config_path):
    """Collect model values from the generated YAML without logging secrets."""
    try:
        import yaml

        payload = yaml.safe_load(Path(config_path).read_text(encoding="utf-8")) or {}
    except Exception:
        return set()

    names = set()

    def visit(value, key=None):
        if isinstance(value, dict):
            for child_key, child_value in value.items():
                visit(child_value, child_key)
        elif isinstance(value, list):
            for child in value:
                visit(child, key)
        elif key and "model" in str(key).lower() and isinstance(value, str):
            names.add(value)

    visit(payload)
    return names


def validate_runtime_environment(args, config_path=None):
    """Fail before worker creation when a selected provider is misconfigured."""
    from ai_scientist.treesearch.backend.backend_openai import CUSTOM_OPENAI_MODELS

    model_names = {
        getattr(args, name, None)
        for name in (
            "model_agg_plots",
            "model_writeup",
            "model_writeup_small",
            "model_citation",
            "model_review",
        )
    }
    model_names.discard(None)
    if config_path:
        model_names.update(_config_model_names(config_path))

    custom_claude = sorted(
        model for model in model_names if model in CUSTOM_OPENAI_MODELS
    )
    direct_claude = sorted(
        model
        for model in model_names
        if isinstance(model, str)
        and model.startswith("claude-")
        and model not in CUSTOM_OPENAI_MODELS
    )
    gemini_models = sorted(
        model
        for model in model_names
        if isinstance(model, str) and model.casefold().startswith("gemini")
    )
    openai_models = sorted(
        model
        for model in model_names
        if isinstance(model, str)
        and not model.startswith("claude-")
        and not model.casefold().startswith("gemini")
        and not model.startswith("ollama/")
    )
    missing = []
    if custom_claude and not os.environ.get("ANTHROPIC_BASE_URL"):
        missing.append(
            "ANTHROPIC_BASE_URL (required by custom Claude models: "
            + ", ".join(custom_claude)
            + ")"
        )
    if (custom_claude or direct_claude) and not os.environ.get("ANTHROPIC_API_KEY"):
        missing.append("ANTHROPIC_API_KEY (required by Claude models)")
    if gemini_models and not os.environ.get("GEMINI_API_KEY"):
        missing.append("GEMINI_API_KEY (required by Gemini models)")
    if openai_models and not os.environ.get("OPENAI_API_KEY"):
        missing.append("OPENAI_API_KEY (required by OpenAI-compatible models)")

    report = {
        "status": "ok" if not missing else "failed",
        "models": sorted(str(model) for model in model_names),
        "custom_claude_models": custom_claude,
        "direct_claude_models": direct_claude,
        "gemini_models": gemini_models,
        "openai_models": openai_models,
        "anthropic_base_url_configured": bool(os.environ.get("ANTHROPIC_BASE_URL")),
        "anthropic_api_key_configured": bool(os.environ.get("ANTHROPIC_API_KEY")),
        "gemini_base_url_configured": bool(os.environ.get("GOOGLE_GEMINI_BASE_URL")),
        "gemini_api_key_configured": bool(os.environ.get("GEMINI_API_KEY")),
        "openai_api_key_configured": bool(os.environ.get("OPENAI_API_KEY")),
        "semantic_scholar_api_key_configured": bool(os.environ.get("S2_API_KEY")),
        "missing": missing,
    }
    return report


def find_pdf_path_for_review(idea_dir):
    pdf_files = [f for f in os.listdir(idea_dir) if f.endswith(".pdf")]
    reflection_pdfs = [f for f in pdf_files if "reflection" in f]
    if reflection_pdfs:
        # First check if there's a final version
        final_pdfs = [f for f in reflection_pdfs if "final" in f.lower()]
        if final_pdfs:
            # Use the final version if available
            pdf_path = osp.join(idea_dir, final_pdfs[0])
        else:
            # Try to find numbered reflections
            reflection_nums = []
            for f in reflection_pdfs:
                match = re.search(r"reflection[_.]?(\d+)", f)
                if match:
                    reflection_nums.append((int(match.group(1)), f))

            if reflection_nums:
                # Get the file with the highest reflection number
                highest_reflection = max(reflection_nums, key=lambda x: x[0])
                pdf_path = osp.join(idea_dir, highest_reflection[1])
            else:
                # Fall back to the first reflection PDF if no numbers found
                pdf_path = osp.join(idea_dir, reflection_pdfs[0])
        return pdf_path

    if pdf_files:
        return osp.join(idea_dir, sorted(pdf_files)[-1])
    return None


@contextmanager
def redirect_stdout_stderr_to_file(log_file_path):
    original_stdout = sys.stdout
    original_stderr = sys.stderr
    log = open(log_file_path, "a")
    sys.stdout = log
    sys.stderr = log
    try:
        yield
    finally:
        sys.stdout = original_stdout
        sys.stderr = original_stderr
        log.close()


def main():
    global _ACTIVE_PIPELINE_CONTEXT
    args = parse_arguments()
    os.environ["AI_SCIENTIST_ROOT"] = os.path.dirname(os.path.abspath(__file__))
    print(f"Set AI_SCIENTIST_ROOT to {os.environ['AI_SCIENTIST_ROOT']}")

    # Check available GPUs and adjust parallel processes if necessary
    available_gpus = get_available_gpus()
    print(f"Using GPUs: {available_gpus}")

    if not args.load_ideas:
        raise SystemExit("Supply --load_ideas with a generated ideas JSON file.")
    reject_stale_idea_file(args.load_ideas)
    with open(args.load_ideas, "r") as f:
        ideas = json.load(f)
    # Accept both the canonical list format and a single idea object emitted
    # by an individual completed run.  Historical run directories store the
    # latter, and treating it as a sequence leads to the opaque ``KeyError: 0``
    # before the pipeline can even reach its resume logic.
    if isinstance(ideas, dict):
        ideas = [ideas]
    if not isinstance(ideas, list):
        raise TypeError(
            f"ideas file must contain a JSON list or object, got {type(ideas).__name__}"
        )
    print(f"Loaded {len(ideas)} pregenerated ideas from {args.load_ideas}")

    idea = ideas[args.idea_idx]
    required_native_tools = required_native_tools_for_idea(idea)
    required_native_tool_calls = required_native_tool_calls_for_idea(
        idea, required_native_tools
    )
    if required_native_tools:
        os.environ["AI_SCIENTIST_REQUIRED_NATIVE_TOOLS"] = ",".join(
            required_native_tools
        )
    else:
        # Prevent a stale inherited requirement from silently changing a
        # non-single-cell launch.
        os.environ.pop("AI_SCIENTIST_REQUIRED_NATIVE_TOOLS", None)
    if required_native_tool_calls:
        os.environ["AI_SCIENTIST_REQUIRED_NATIVE_TOOL_CALLS"] = json.dumps(
            required_native_tool_calls, ensure_ascii=True
        )
    else:
        os.environ.pop("AI_SCIENTIST_REQUIRED_NATIVE_TOOL_CALLS", None)

    date = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    idea_dir = f"experiments/{date}_{idea['Name']}_attempt_{args.attempt_id}"
    print(f"Results will be saved in {idea_dir}")
    os.makedirs(idea_dir, exist_ok=True)
    write_run_manifest(
        args.run_manifest,
        {
            "status": "running",
            "mode": (
                "probe"
                if args.probe_only
                else "stage1"
                if args.stage1_only
                else "full"
            ),
            "idea_index": args.idea_idx,
            "idea_dir": str(Path(idea_dir).resolve()),
        },
    )
    snapshot_manifest = os.environ.get("AI_SCIENTIST_SOURCE_SNAPSHOT_MANIFEST")
    snapshot_copy = None
    if snapshot_manifest and os.path.isfile(snapshot_manifest):
        snapshot_copy = osp.join(idea_dir, "source_snapshot_manifest.json")
        shutil.copy2(snapshot_manifest, snapshot_copy)
    archive = start_archive(
        kind="full_pipeline",
        archive_dir=osp.join(idea_dir, "audit_archive"),
        metadata={
            "idea_name": idea.get("Name"),
            "idea_index": args.idea_idx,
            "models": {
                "aggregation": args.model_agg_plots,
                "writeup": args.model_writeup,
                "citation": args.model_citation,
                "review": args.model_review,
            },
            "required_native_tools": required_native_tools,
            "required_native_tool_calls": required_native_tool_calls,
            "source_snapshot": {
                "active": bool(snapshot_manifest),
                "manifest": snapshot_copy or snapshot_manifest,
                "root": os.environ.get("AI_SCIENTIST_SOURCE_SNAPSHOT"),
            },
        },
    )
    outcome = PipelineOutcome(osp.join(idea_dir, "pipeline_status.json"), archive)
    _ACTIVE_PIPELINE_CONTEXT = {
        "archive": archive,
        "outcome": outcome,
        "idea_dir": idea_dir,
        "run_manifest": args.run_manifest,
        "run_mode": (
            "probe"
            if args.probe_only
            else "stage1"
            if args.stage1_only
            else "full"
        ),
    }
    outcome.set_phase("tool_protocol_preflight")
    from ai_scientist.perform_ideation_temp_free import tool_registry

    # The local registry check is deterministic and belongs in the startup
    # gate.  A synthetic model-side nonce probe is deliberately advisory: a
    # gateway may reject that prompt as a security test, or a transient
    # network call may hang, even while real registered tools work normally.
    # Native tool execution is still enforced by the runtime tool loop when
    # generating each experiment implementation and is recorded in the audit
    # archive.  Keeping the startup gate local prevents an unrelated provider
    # preflight from blocking a full experiment for hours.
    registry_health = tool_registry.protocol_healthcheck()
    tool_health = {
        "registry": registry_health,
        "model_protocol": {
            "ok": None,
            "status": "advisory_skipped",
            "reason": "model-side synthetic protocol probe is not a startup gate; real native calls are checked by the runtime tool loop",
            "model": args.model_writeup,
        },
    }
    archive.record("model_tool_protocol_healthcheck", tool_health["model_protocol"])
    with open(osp.join(idea_dir, "tool_protocol_healthcheck.json"), "w", encoding="utf-8") as handle:
        json.dump(tool_health, handle, ensure_ascii=False, indent=2)
    archive.record("workflow_start", {"workflow": "full_pipeline", "idea": idea})

    # Convert idea json to markdown file
    idea_path_md = osp.join(idea_dir, "idea.md")

    # If load_code is True, get the Python file with same name as JSON
    code = None
    if args.load_code:
        code_path = args.load_ideas.rsplit(".", 1)[0] + ".py"
        if os.path.exists(code_path):
            with open(code_path, "r") as f:
                code = f.read()
        else:
            print(f"Warning: Code file {code_path} not found")
    else:
        code_path = None

    idea_to_markdown(ideas[args.idea_idx], idea_path_md, code_path)

    dataset_ref_code = None
    if args.add_dataset_ref:
        dataset_ref_path = "hf_dataset_reference.py"
        if os.path.exists(dataset_ref_path):
            with open(dataset_ref_path, "r") as f:
                dataset_ref_code = f.read()
        else:
            print(f"Warning: Dataset reference file {dataset_ref_path} not found")
            dataset_ref_code = None

    if dataset_ref_code is not None and code is not None:
        added_code = dataset_ref_code + "\n" + code
    elif dataset_ref_code is not None and code is None:
        added_code = dataset_ref_code
    elif dataset_ref_code is None and code is not None:
        added_code = code
    else:
        added_code = None

    print(added_code)

    # Add code to idea json if it was loaded
    if added_code is not None:
        ideas[args.idea_idx]["Code"] = added_code

    # Store raw idea json
    idea_path_json = osp.join(idea_dir, "idea.json")
    with open(idea_path_json, "w") as f:
        json.dump(ideas[args.idea_idx], f, indent=4)

    config_path = "bfts_config.yaml"
    config_overrides = None
    if args.probe_only and args.stage1_only:
        raise ValueError("--probe-only and --stage1-only are mutually exclusive")
    if args.probe_only:
        config_overrides = {
            "max_main_stage": 1,
            "probe_mode": True,
            "agent": {
                "stages": {"stage1_max_iters": max(1, args.probe_stage1_iters)},
                "multi_seed_eval": {"num_seeds": 0},
            },
        }
    elif args.stage1_only:
        config_overrides = {
            "max_main_stage": 1,
            "probe_mode": False,
        }
    if args.model_agent:
        if config_overrides is None:
            config_overrides = {}
        config_overrides.setdefault("report", {})["model"] = args.model_agent
        agent_overrides = config_overrides.setdefault("agent", {})
        for role in (
            "code",
            "feedback",
            "vlm_feedback",
            "reflection",
            "memory",
            "summary",
            "select_node",
        ):
            agent_overrides.setdefault(role, {})["model"] = args.model_agent
    idea_config_path = edit_bfts_config_file(
        config_path,
        idea_dir,
        idea_path_json,
        config_overrides=config_overrides,
    )

    # Validate the complete provider configuration after the generated config
    # is available, but before any process-pool worker or expensive LLM call.
    # This turns late Stage 4 failures into an immediate, actionable startup
    # error and keeps direct Python launches equivalent to run_full_pipeline.sh.
    runtime_preflight = validate_runtime_environment(args, idea_config_path)
    runtime_preflight_path = osp.join(idea_dir, "runtime_preflight.json")
    with open(runtime_preflight_path, "w", encoding="utf-8") as handle:
        json.dump(runtime_preflight, handle, ensure_ascii=False, indent=2)
    archive.record("runtime_preflight", runtime_preflight)
    if runtime_preflight["status"] != "ok":
        raise RuntimeError(
            "Runtime preflight failed before worker startup: "
            + "; ".join(runtime_preflight["missing"])
        )

    outcome.set_phase("experiments", config_path=idea_config_path)
    with archive_phase("experiments", {"config_path": idea_config_path}):
        manager = perform_experiments_bfts(
            idea_config_path,
            resume_manager_path=args.resume_manager,
            resume_checkpoint_path=args.resume_checkpoint,
            resume_from_stage=args.resume_from_stage,
            resume_in_place=args.resume_in_place,
            reuse_data_bundle=args.reuse_data_bundle,
            stage1_only=args.stage1_only,
        )
    experiment_results_dir = osp.join(idea_dir, "logs/0-run/experiment_results")
    if os.path.exists(experiment_results_dir):
        shutil.copytree(
            experiment_results_dir,
            osp.join(idea_dir, "experiment_results"),
            dirs_exist_ok=True,
        )

    if args.probe_only:
        probe_summary = build_probe_summary(manager, idea_dir)
        probe_summary_path = Path(idea_dir) / "idea_probe_summary.json"
        probe_summary_path.write_text(
            json.dumps(probe_summary, ensure_ascii=True, indent=2, default=str),
            encoding="utf-8",
        )
        save_token_tracker(idea_dir)
        return {
            "status": "succeeded",
            "phase": "idea_probe_complete",
            "reason": "reduced Stage 1 idea probe completed",
            "paper_pdf": None,
            "details": {
                "analysis_only": True,
                "probe_only": True,
                "probe_summary": str(probe_summary_path.resolve()),
            },
        }

    if args.stage1_only:
        manager_path = Path(idea_dir) / "logs" / "0-run" / "manager.pkl"
        prepared_dir = os.environ.get("AI_SCIENTIST_PREPARED_DATA_DIR")
        main_stage_summary = build_probe_summary(manager, idea_dir)
        main_stage_summary_path = Path(idea_dir) / "main_stage_summary.json"
        main_stage_summary_path.write_text(
            json.dumps(main_stage_summary, ensure_ascii=True, indent=2, default=str),
            encoding="utf-8",
        )
        return {
            "status": "succeeded",
            "phase": "stage1_complete",
            "reason": "complete Stage 1 main experiment completed",
            "paper_pdf": None,
            "details": {
                "analysis_only": True,
                "stage1_only": True,
                "manager_path": str(manager_path.resolve()) if manager_path.is_file() else None,
                "data_bundle_dir": prepared_dir,
                "main_stage_summary": str(main_stage_summary_path.resolve()),
            },
        }

    if manager.real_data_run:
        outcome.set_phase("materialize_reporting_assets")
        with archive_phase("materialize_reporting_assets", {}):
            manuscript_evidence_path = materialize_real_data_reporting_assets(
                manager, idea_dir
            )
        print(
            "Using the archived modular figures and unified manuscript evidence: "
            f"{manuscript_evidence_path}"
        )
    else:
        outcome.set_phase("plot_aggregation")
        with archive_phase("plot_aggregation", {"model": args.model_agg_plots}):
            aggregate_plots(base_folder=idea_dir, model=args.model_agg_plots)

        copied_results_dir = osp.join(idea_dir, "experiment_results")
        if os.path.isdir(copied_results_dir):
            shutil.rmtree(copied_results_dir)

    save_token_tracker(idea_dir)

    if not args.skip_writeup:
        writeup_success = False
        outcome.set_phase("citation_gathering")
        with archive_phase("citation_gathering", {"rounds": args.num_cite_rounds}):
            citations_text = gather_citations(
                idea_dir,
                num_cite_rounds=args.num_cite_rounds,
                small_model=args.model_citation,
            )
        outcome.set_phase("writeup", writeup_type=args.writeup_type)
        with archive_phase("writeup", {"retries": args.writeup_retries}):
            for attempt in range(args.writeup_retries):
                print(f"Writeup attempt {attempt+1} of {args.writeup_retries}")
                if args.writeup_type == "normal":
                    writeup_success = perform_writeup(
                        base_folder=idea_dir,
                        small_model=args.model_writeup_small,
                        big_model=args.model_writeup,
                        page_limit=8,
                        citations_text=citations_text,
                    )
                else:
                    writeup_success = perform_icbinb_writeup(
                        base_folder=idea_dir,
                        small_model=args.model_writeup_small,
                        big_model=args.model_writeup,
                        page_limit=4,
                        citations_text=citations_text,
                    )
                if writeup_success:
                    break

        if not writeup_success:
            raise WriteupFailure(
                "writeup exhausted all retries without producing a valid PDF"
            )

    save_token_tracker(idea_dir)

    paper_pdf = None if args.skip_writeup else find_pdf_path_for_review(idea_dir)
    if not args.skip_writeup and not (
        paper_pdf and os.path.isfile(paper_pdf) and os.path.getsize(paper_pdf) > 0
    ):
        raise WriteupFailure("writeup reported success but no non-empty PDF exists")

    review_error = None
    if not args.skip_review and not args.skip_writeup:
        # Perform paper review if the paper exists
        pdf_path = paper_pdf
        if pdf_path and os.path.exists(pdf_path):
            print("Paper found at: ", pdf_path)
            outcome.set_phase("review", paper_pdf=str(Path(pdf_path).resolve()))
            try:
                with archive_phase("review", {"pdf_path": pdf_path, "model": args.model_review}):
                    paper_content = load_paper(pdf_path)
                    client, client_model = create_client(args.model_review)
                    review_text = perform_review(paper_content, client_model, client)
                    review_img_cap_ref = perform_imgs_cap_ref_review(
                        client, client_model, pdf_path
                    )
                with open(osp.join(idea_dir, "review_text.txt"), "w") as f:
                    f.write(json.dumps(review_text, indent=4))
                with open(osp.join(idea_dir, "review_img_cap_ref.json"), "w") as f:
                    json.dump(review_img_cap_ref, f, indent=4)
                print("Paper review completed.")
            except Exception as exc:
                review_error = f"{type(exc).__name__}: {exc}"
                archive.record(
                    "review_error",
                    {"error": review_error, "paper_pdf": str(pdf_path)},
                )
                print(f"Paper review failed after PDF generation: {review_error}")
        else:
            print("No paper PDF was produced; skipping review.")

    terminal_result = has_terminal_scientific_result(manager)
    paper_label = (
        "8-page normal paper"
        if args.writeup_type == "normal"
        else "4-page workshop paper"
    )
    paper_article = "an" if args.writeup_type == "normal" else "a"
    return {
        "status": "terminal_result" if terminal_result else "succeeded",
        "phase": "complete" if paper_pdf else "analysis_complete",
        "reason": (
            f"evidenced terminal scientific result written as {paper_article} {paper_label}"
            if terminal_result and paper_pdf
            else f"{paper_label} generated"
            if paper_pdf
            else "analysis completed; writeup explicitly skipped"
        ),
        "paper_pdf": paper_pdf,
        "details": {
            "analysis_only": bool(args.skip_writeup),
            "writeup_type": args.writeup_type,
            "terminal_scientific_result": terminal_result,
            "review_error": review_error,
        },
    }


def run_cli():
    """Close archives and emit one explicit terminal state for every run."""
    exit_code = 0
    try:
        result = main()
        outcome = _ACTIVE_PIPELINE_CONTEXT["outcome"]
        outcome.finish(
            result["status"],
            phase=result["phase"],
            reason=result["reason"],
            paper_pdf=result.get("paper_pdf"),
            details=result.get("details"),
        )
    except (
        NoValidStage1Result,
        PublicationGateError,
        IncompleteFullRunError,
        DataPreparationError,
        ArtifactContractError,
        ResumeStateError,
    ) as exc:
        exit_code = 2
        context = _ACTIVE_PIPELINE_CONTEXT
        outcome = context.get("outcome")
        if outcome is not None:
            outcome.finish_exception(
                "controlled_failure",
                phase=outcome.payload.get("phase", "experiments"),
                exception=exc,
                include_traceback=False,
                details={
                    "retryable": not isinstance(exc, (DataPreparationError, ArtifactContractError, ResumeStateError)),
                    "failure_class": (
                        "deterministic_data_contract"
                        if isinstance(exc, DataPreparationError)
                        else "invalid_resume_state"
                        if isinstance(exc, ResumeStateError)
                        else "invalid_artifact_handoff"
                        if isinstance(exc, ArtifactContractError)
                        else "experiment_or_publication"
                    ),
                },
            )
        print(f"Controlled pipeline stop: {type(exc).__name__}: {exc}")
    except KeyboardInterrupt as exc:
        exit_code = 130
        context = _ACTIVE_PIPELINE_CONTEXT
        outcome = context.get("outcome")
        if outcome is not None:
            outcome.finish_exception(
                "cancelled",
                phase=outcome.payload.get("phase", "unknown"),
                exception=exc,
                include_traceback=False,
            )
        print("Pipeline cancelled by user.")
    except Exception as exc:
        exit_code = 1
        context = _ACTIVE_PIPELINE_CONTEXT
        outcome = context.get("outcome")
        if outcome is not None:
            outcome.finish_exception(
                "infra_failure",
                phase=outcome.payload.get("phase", "initializing"),
                exception=exc,
                include_traceback=True,
            )
        print(f"Pipeline infrastructure failure: {type(exc).__name__}: {exc}")
        traceback.print_exc()
    finally:
        context = _ACTIVE_PIPELINE_CONTEXT
        idea_dir = context.get("idea_dir")
        if idea_dir:
            try:
                save_token_tracker(idea_dir)
            except Exception as exc:
                print(f"Token tracker save warning: {exc}")
        run_manifest = context.get("run_manifest")
        if run_manifest:
            outcome = context.get("outcome")
            payload = dict(getattr(outcome, "payload", {}) or {})
            payload.update(
                {
                    "mode": context.get("run_mode"),
                    "idea_dir": str(Path(idea_dir).resolve()) if idea_dir else None,
                    "probe_summary": (
                        str((Path(idea_dir) / "idea_probe_summary.json").resolve())
                        if idea_dir
                        and (Path(idea_dir) / "idea_probe_summary.json").is_file()
                        else None
                    ),
                    "main_stage_summary": (
                        str((Path(idea_dir) / "main_stage_summary.json").resolve())
                        if idea_dir
                        and (Path(idea_dir) / "main_stage_summary.json").is_file()
                        else None
                    ),
                }
            )
            try:
                write_run_manifest(run_manifest, payload)
            except Exception as exc:
                print(f"Run manifest save warning: {exc}")
        cleanup_child_processes()
        archive = context.get("archive")
        if archive is not None:
            try:
                status = (context.get("outcome") or {}).payload.get("status")
            except Exception:
                status = "unknown"
            archive.record(
                "workflow_end",
                {"workflow": "full_pipeline", "status": status},
            )
            archive.close()
    return exit_code


if __name__ == "__main__":
    sys.exit(run_cli())
