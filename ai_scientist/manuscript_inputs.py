"""Idea context for writers; the archived experimental plan stays intact."""

import ast
from pathlib import Path
import re


def strip_research_contract(idea_text: str) -> str:
    """Remove the generated Markdown contract section, including its subheadings.

    This is a document-structure filter, not a scientific interpretation. Keep
    sibling sections and ignore heading-like text inside fenced code blocks.
    """
    lines = []
    contract_level = None
    fence = None
    for line in idea_text.splitlines(keepends=True):
        marker = re.match(r"^ {0,3}(`{3,}|~{3,})(.*)$", line.rstrip("\r\n"))
        if marker:
            run, suffix = marker.groups()
            if fence is None:
                fence = run
            elif run[0] == fence[0] and len(run) >= len(fence) and not suffix.strip():
                fence = None
        elif fence is None:
            heading = re.match(r"^ {0,3}(#{1,6})[ \t]+(.+?)\s*$", line)
            if heading:
                level = len(heading[1])
                title = heading[2].rstrip("#").strip()
                if contract_level is not None and level <= contract_level:
                    contract_level = None
                if title.casefold() == "research contract":
                    contract_level = level if contract_level is None else contract_level
        if contract_level is None:
            lines.append(line)
    return "".join(lines)


def load_manuscript_idea_text(base_folder) -> str:
    """Load the preferred idea document without duplicating its full contract."""
    for name in ("research_idea.md", "idea.md"):
        path = Path(base_folder) / name
        if path.exists():
            return strip_research_contract(path.read_text(encoding="utf-8"))
    return ""


def build_figure_evidence(summaries, *, plot_names, plot_descriptions, plotting_code):
    """Select recorded results and plotting inputs, without research plans.

    The standard module outputs supply table values and uncertainty. Additional
    artifacts are selected by literal file references in the plotting program,
    not by guessing scientific relevance from names or prose. Artifact previews
    retain their row counts/shapes so partial records cannot imply full data.
    """
    result_names = {
        "primary_result.json", "validation_result.json", "resampling_results.json",
        "bootstrap_results.json", "falsification_results.json", "sensitivity_results.json",
    }
    try:
        referenced_files = {
            Path(node.value).name for node in ast.walk(ast.parse(plotting_code or ""))
            if isinstance(node, ast.Constant) and isinstance(node.value, str)
        }
    except (SyntaxError, ValueError):
        referenced_files = set()

    def without_contract_objects(value):
        if isinstance(value, dict):
            return {
                key: without_contract_objects(item) for key, item in value.items()
                if key not in {"Research Contract", "research_contract", "contract"}
            }
        if isinstance(value, list):
            return [without_contract_objects(item) for item in value]
        return value

    evidence = {
        "available_figures": list(plot_names),
        "figure_descriptions": plot_descriptions,
        "plotting_code": plotting_code,
        "recorded_results": [],
    }
    package = summaries.get("MANUSCRIPT_EVIDENCE")
    if isinstance(package, dict):
        for stage in package.get("selected_stages") or []:
            artifacts = []
            for artifact in stage.get("artifacts") or []:
                name = artifact.get("name") or Path(artifact.get("path") or "").name
                if name not in result_names | referenced_files:
                    continue
                artifacts.append(without_contract_objects({
                    key: artifact[key] for key in (
                        "name", "path", "content", "columns", "row_count", "preview",
                        "arrays", "array", "inspection_error",
                    ) if key in artifact
                }))
            record = {
                "stage_number": stage.get("stage_number"),
                "stage_name": stage.get("stage_name"),
                "metric": without_contract_objects(stage.get("metric")),
                "result_artifacts": artifacts,
            }
            if not any("content" in artifact for artifact in artifacts):
                # Older archives may have metrics/analysis but no JSON results.
                record["result_summary"] = stage.get("analysis")
            evidence["recorded_results"].append(record)
    else:
        # Legacy summaries store the observed result in each best node.
        for stage_name, summary in summaries.items():
            entries = summary if isinstance(summary, list) else [summary]
            for entry in entries:
                if not isinstance(entry, dict):
                    continue
                node = entry.get("best node", entry)
                if not isinstance(node, dict):
                    continue
                result = {key: node[key] for key in (
                    "analysis", "metric", "plot_analyses", "vlm_feedback_summary",
                ) if key in node}
                if result:
                    evidence["recorded_results"].append({
                        "stage_name": stage_name, **without_contract_objects(result),
                    })
    return evidence
