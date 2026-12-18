import argparse
import json
import os
import os.path as osp
import re
import shutil
import subprocess
import traceback
import unicodedata
import time

from ai_scientist.llm import (
    get_response_from_llm,
    extract_json_between_markers,
    create_client,
    AVAILABLE_LLMS,
)

from ai_scientist.utils.token_tracker import track_token_usage

from ai_scientist.tools.semantic_scholar import search_for_papers

from ai_scientist.perform_vlm_review import generate_vlm_img_review
from ai_scientist.vlm import create_client as create_vlm_client
from ai_scientist.manuscript_evidence import load_manuscript_evidence
from ai_scientist.manuscript_inputs import build_figure_evidence, load_manuscript_idea_text
from ai_scientist.manuscript_writing import finish_manuscript, manuscript_system_message


def remove_accents_and_clean(s):
    # Normalize to separate accents
    nfkd_form = unicodedata.normalize("NFKD", s)
    # Remove non-ASCII characters
    ascii_str = nfkd_form.encode("ASCII", "ignore").decode("ascii")
    # Remove anything but letters, digits, underscores, colons, dashes, @, {, }, and commas
    ascii_str = re.sub(r"[^a-zA-Z0-9:_@\{\},-]+", "", ascii_str)
    # Convert to lowercase
    ascii_str = ascii_str.lower()
    return ascii_str


def compile_latex(cwd, pdf_file, timeout=None):
    print("GENERATING LATEX")

    if timeout is None:
        try:
            timeout = max(
                30, int(os.environ.get("AI_SCIENTIST_LATEX_TIMEOUT_S", "300"))
            )
        except ValueError:
            timeout = 300

    pdflatex = shutil.which("pdflatex")
    bibtex = shutil.which("bibtex")
    tectonic = os.getenv("AI_SCIENTIST_TECTONIC") or shutil.which("tectonic")
    prefer_tectonic = os.getenv("AI_SCIENTIST_PREFER_TECTONIC", "1").lower() not in {
        "0", "false", "no"
    }
    # The host TeX Live is minimal; Tectonic provides a reproducible bundle
    # containing common packages such as mathtools and cleveref.
    if tectonic and prefer_tectonic:
        commands = [[tectonic, "--keep-logs", "--keep-intermediates", "template.tex"]]
    elif pdflatex and bibtex:
        commands = [
            [pdflatex, "-interaction=nonstopmode", "template.tex"],
            [bibtex, "template"],
            [pdflatex, "-interaction=nonstopmode", "template.tex"],
            [pdflatex, "-interaction=nonstopmode", "template.tex"],
        ]
    elif tectonic:
        commands = [[tectonic, "--keep-logs", "--keep-intermediates", "template.tex"]]
    else:
        raise FileNotFoundError(
            "No LaTeX compiler found. Install pdflatex+bibtex or set AI_SCIENTIST_TECTONIC."
        )

    for command in commands:
        try:
            result = subprocess.run(
                command,
                cwd=cwd,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                timeout=timeout,
            )
            print("Standard Output:\n", result.stdout)
            print("Standard Error:\n", result.stderr)
            if result.returncode != 0:
                print(
                    "EXCEPTION in compile_latex: command returned "
                    f"{result.returncode}: {' '.join(command)}"
                )
                return False
        except subprocess.TimeoutExpired:
            print(
                f"EXCEPTION in compile_latex: LaTeX timed out after {timeout} seconds."
            )
            print(traceback.format_exc())
            return False
        except subprocess.CalledProcessError:
            print(
                f"EXCEPTION in compile_latex: Error running command {' '.join(command)}"
            )
            print(traceback.format_exc())
            return False

    print("FINISHED GENERATING LATEX")

    try:
        shutil.move(osp.join(cwd, "template.pdf"), pdf_file)
        return osp.exists(pdf_file) and os.path.getsize(pdf_file) > 0
    except FileNotFoundError:
        print("Failed to rename PDF.")
        print("EXCEPTION in compile_latex while moving PDF:")
        print(traceback.format_exc())
        return False


def get_citation_addition(
    client, model, context, current_round, total_rounds, idea_text
):
    report, citations = context
    msg_history = []
    citation_system_msg_template = """You are collecting verified literature for a scientific paper based on completed experiments.
Choose references relevant to the biological question, methods, and actual findings, without a preference for positive or negative results.
You have already completed the experiments and now you are looking to collect citations to related papers.
This phase focuses on collecting references and annotating them to be integrated later.
Collected citations will be added to a references.bib file.

Reasons to reference papers include:
1. Summarizing Research: Cite sources when summarizing the existing literature.
2. Using Specific Concepts: Provide citations when discussing specific theories or concepts.
3. Datasets, models, and optimizers: Cite the creators of datasets, models, and optimizers.
4. Comparing Findings: Cite relevant studies when comparing or contrasting different findings.
5. Highlighting Research Gaps: Cite previous research when pointing out gaps your study addresses.
6. Using Established Methods: Cite the creators of methodologies you employ.
7. Supporting Arguments: Cite sources that back up your conclusions and arguments.
8. Suggesting Future Research: Reference studies related to proposed future research directions.

Ensure sufficient cites will be collected for all of these categories, and no categories are missed.
You will be given access to the Semantic Scholar API; only add citations that you have found using the API.
Aim to discuss a broad range of relevant papers, not just the most popular ones.
Make sure not to copy verbatim from prior literature to avoid plagiarism.
You will have {total_rounds} rounds to add to the references but do not need to use them all.

DO NOT ADD A CITATION THAT ALREADY EXISTS!"""

    citation_first_prompt_template = """Round {current_round}/{total_rounds}:

You planned and executed the following idea:
```markdown
{Idea}
```

You produced the following report:
```markdown
{report}
```

Your current list of citations is:
```
{citations}
```

Identify the most important citation that you still need to add, and the query to find the paper.

Respond in the following format:

THOUGHT:
<THOUGHT>

RESPONSE:
```json
<JSON>
```

In <THOUGHT>, first briefly reason and identify which citations are missing.
If no more citations are needed, add "No more citations needed" to your thoughts.
Do not add "No more citations needed" if you are adding citations this round.

In <JSON>, respond in JSON format with the following fields:
- "Description": The purpose of the desired citation and a brief description of what you are looking for.
- "Query": The search query to find the paper (e.g., attention is all you need).
This JSON will be automatically parsed, so ensure the format is precise."""

    citation_second_prompt_template = """Search has recovered the following articles:

{papers}

Respond in the following format:

THOUGHT:
<THOUGHT>

RESPONSE:
```json
<JSON>
```

In <THOUGHT>, briefly reason over the search results and identify which citation(s) best fit your paper.
If none are appropriate or would contribute significantly to the write-up, add "Do not add any" to your thoughts.
Do not select papers that are already in the `references.bib` file, or if the same citation exists under a different name.

In <JSON>, respond in JSON format with the following fields:
- "Selected": A list of integer indices for the selected papers, for example [0, 1]. Do not use quotes for the indices, e.g. "['0', '1']" is invalid.
- "Description": Update the previous description of the citation(s) with the additional context. This should be a brief description of the work(s), their relevance, and where in a paper these should be cited.
This JSON will be automatically parsed, so ensure the format is precise."""

    try:
        text, msg_history = get_response_from_llm(
            prompt=citation_first_prompt_template.format(
                current_round=current_round + 1,
                total_rounds=total_rounds,
                Idea=idea_text,
                report=report,
                citations=citations,
            ),
            client=client,
            model=model,
            system_message=citation_system_msg_template.format(
                total_rounds=total_rounds
            ),
            msg_history=msg_history,
            print_debug=False,
        )
        if "No more citations needed" in text:
            print("No more citations needed.")
            return None, True

        json_output = extract_json_between_markers(text)
        if not isinstance(json_output, dict):
            raise ValueError("Failed to extract a citation-search JSON object from LLM output")
        query = json_output["Query"]
    except Exception:
        print("EXCEPTION in get_citation_addition (initial search):")
        print(traceback.format_exc())
        return None, False

    try:
        papers = search_for_papers(
            query,
            result_limit=5,
            raise_on_error=True,
        )
    except Exception:
        print(
            "Semantic Scholar unavailable; citation enrichment is degraded, "
            "but manuscript generation will continue with verified existing references."
        )
        print(traceback.format_exc())
        # Stop the remaining citation rounds instead of repeatedly hitting a
        # known-unavailable service. The caller proceeds to manuscript writing.
        return None, True

    if papers is None:
        print("No papers found.")
        # A literature miss is not an experiment failure. Stop enrichment
        # rather than repeating the same query for every remaining round.
        return None, True

    paper_strings = []
    for i, paper in enumerate(papers):
        paper_strings.append(
            "{i}: {title}. {authors}. {venue}, {year}.\nAbstract: {abstract}".format(
                i=i,
                title=paper["title"],
                authors=paper["authors"],
                venue=paper["venue"],
                year=paper["year"],
                abstract=paper["abstract"],
            )
        )
    papers_str = "\n\n".join(paper_strings)

    try:
        text, msg_history = get_response_from_llm(
            prompt=citation_second_prompt_template.format(
                papers=papers_str,
                current_round=current_round + 1,
                total_rounds=total_rounds,
            ),
            client=client,
            model=model,
            system_message=citation_system_msg_template.format(
                total_rounds=total_rounds
            ),
            msg_history=msg_history,
            print_debug=False,
        )
        if "Do not add any" in text:
            print("Do not add any.")
            return None, True

        json_output = extract_json_between_markers(text)
        if not isinstance(json_output, dict):
            raise ValueError("Failed to extract a citation-selection JSON object from LLM output")
        desc = json_output["Description"]
        selected_papers = str(json_output["Selected"])

        if selected_papers != "[]":
            selected_indices = []
            for x in selected_papers.strip("[]").split(","):
                x_str = x.strip().strip('"').strip("'")
                if x_str:
                    selected_indices.append(int(x_str))
            if any(i < 0 or i >= len(papers) for i in selected_indices):
                raise ValueError("Invalid paper index returned by LLM")
            bibtexs = [papers[i]["citationStyles"]["bibtex"] for i in selected_indices]

            cleaned_bibtexs = []
            for bibtex in bibtexs:
                newline_index = bibtex.find("\n")
                cite_key_line = bibtex[:newline_index]
                cite_key_line = remove_accents_and_clean(cite_key_line)
                cleaned_bibtexs.append(cite_key_line + bibtex[newline_index:])
            bibtexs = cleaned_bibtexs

            bibtex_string = "\n".join(bibtexs)
        else:
            return None, True

    except Exception:
        print("EXCEPTION in get_citation_addition (selecting papers):")
        print(traceback.format_exc())
        return None, False

    references_format = """% {description}
{bibtex}"""

    references_prompt = references_format.format(bibtex=bibtex_string, description=desc)
    return references_prompt, False


writeup_prompt = """Your goal is to write up the following idea:

```markdown
{idea_text}
```

We have the following experiment evidence package (JSON):
```json
{summaries}
```

We also have a script used to produce the final plots (use this to see how the plots are generated and what names are used in the legend):
```python
{aggregator_code}
```
Please also consider which plots can naturally be grouped together as subfigures.

Available plots for the writeup (use these filenames):
```
{plot_list}
```

We also have VLM-based figure descriptions:
```
{plot_descriptions}
```

Your current progress on the LaTeX write-up is:
```latex
{latex_writeup}
```

Produce the final version of the LaTeX manuscript now, ensuring the paper is coherent, concise, and reports results accurately.
Return the entire file in full, with no unfilled placeholders!
This must be an acceptable complete LaTeX writeup, suitable for a 4-page single-column workshop paper.
Make sure to use the citations from the references.bib file.

Please provide the updated LaTeX code for 'template.tex', wrapped in triple backticks
with "latex" syntax highlighting, like so:

```latex
<UPDATED LATEX CODE>
```
"""


def load_idea_text(base_folder):
    """Load writing context; core contract fields arrive through the evidence."""
    return load_manuscript_idea_text(base_folder)


def load_exp_summaries(base_folder):
    """
    Load the experiment summaries from the base folder.
    """
    manuscript_evidence = load_manuscript_evidence(base_folder)
    if manuscript_evidence is not None:
        return {"MANUSCRIPT_EVIDENCE": manuscript_evidence}
    summary_files = [
        ("logs/0-run/draft_summary.json", "DRAFT_SUMMARY"),
        ("logs/0-run/baseline_summary.json", "BASELINE_SUMMARY"),
        ("logs/0-run/research_summary.json", "RESEARCH_SUMMARY"),
        ("logs/0-run/ablation_summary.json", "ABLATION_SUMMARY"),
    ]
    loaded_summaries = {}
    for fname, key in summary_files:
        path = osp.join(base_folder, fname)
        if osp.exists(path):
            try:
                with open(path, "r") as f:
                    loaded_summaries[key] = json.load(f)
            except json.JSONDecodeError:
                print(
                    f"Warning: {fname} is not valid JSON. Using empty data for {key}."
                )
                loaded_summaries[key] = {}
        else:
            loaded_summaries[key] = {}
    return loaded_summaries


def _bounded_text(value, limit=12000):
    """Keep prompts bounded while retaining the beginning and conclusion.

    The complete manuscript evidence remains archived on disk.  Prompt views
    must not inline generated source code, raw arrays, or repeated artifact
    payloads because that can turn an ordinary citation request into a
    multi-hundred-thousand-token request.
    """
    if value is None:
        return None
    text = str(value)
    if len(text) <= limit:
        return text
    head = max(1, int(limit * 0.72))
    tail = max(1, limit - head)
    return text[:head] + "\n...[truncated for prompt view]...\n" + text[-tail:]


def _compact_artifacts(artifacts):
    compact = []
    for artifact in artifacts or []:
        if not isinstance(artifact, dict):
            compact.append(_bounded_text(artifact, 500))
            continue
        item = {}
        for key in ("name", "path", "suffix", "size_bytes", "status"):
            if key in artifact:
                item[key] = artifact[key]
        if not item:
            item["description"] = _bounded_text(artifact, 500)
        compact.append(item)
    return compact


def _compact_manuscript_evidence(evidence, *, purpose="writeup"):
    """Create a factual, compact view of the archived evidence for an LLM.

    ``manuscript_evidence.json`` is intentionally an audit archive and can
    contain every generated script and artifact payload.  It is not a prompt
    format.  This view preserves the contract, selected node results,
    reflections, and figure paths while excluding code and raw arrays.
    """
    if not isinstance(evidence, dict):
        return evidence

    contract = evidence.get("research_contract") or {}
    contract_view = {}
    if isinstance(contract, dict):
        for key in (
            "title", "research_question", "research_questions", "hypothesis",
            "primary_estimand", "primary_metric", "comparison_groups",
            "unit_of_inference", "validation", "negative_result_policy",
            "forbidden_claims", "data_sources", "analysis_plan",
        ):
            if key in contract:
                value = contract[key]
                contract_view[key] = (
                    _bounded_text(value, 5000)
                    if isinstance(value, str)
                    else value
                )

    stages = []
    for stage in evidence.get("selected_stages") or []:
        if not isinstance(stage, dict):
            continue
        stage_view = {
            "stage_number": stage.get("stage_number"),
            "stage_name": stage.get("stage_name"),
            "node_id": stage.get("node_id"),
            "status": stage.get("status"),
            "plan": _bounded_text(stage.get("plan") or stage.get("overall_plan"), 7000),
            "analysis": _bounded_text(stage.get("analysis"), 10000),
            "metric": stage.get("metric"),
            "execution_time_seconds": stage.get("execution_time_seconds"),
            "result_directory": stage.get("result_directory"),
            "reflection": stage.get("reflection"),
            "artifacts": _compact_artifacts(stage.get("artifacts")),
        }
        stages.append(stage_view)

    data_evidence = []
    for item in evidence.get("data_preparation_evidence") or []:
        if isinstance(item, dict):
            data_evidence.append({
                key: (_bounded_text(value, 3000) if isinstance(value, str) else value)
                for key, value in item.items()
                if key not in {"content", "raw", "code", "data"}
            })
        else:
            data_evidence.append(_bounded_text(item, 1000))

    view = {
        "schema_version": evidence.get("schema_version"),
        "research_contract": contract_view,
        "pipeline_completion": evidence.get("pipeline_completion"),
        "selected_stages": stages,
        "data_preparation_evidence": data_evidence,
        "evidence_ledger": evidence.get("evidence_ledger"),
        "final_figures": evidence.get("final_figures"),
        "raw_evidence_location": evidence.get("raw_evidence_location"),
        "interpretation_policy": evidence.get("interpretation_policy"),
    }
    return view


def filter_experiment_summaries(exp_summaries, step_name):
    if "MANUSCRIPT_EVIDENCE" in exp_summaries:
        return {
            "MANUSCRIPT_EVIDENCE": _compact_manuscript_evidence(
                exp_summaries["MANUSCRIPT_EVIDENCE"], purpose=step_name
            )
        }
    if step_name == "citation_gathering":
        node_keys_to_keep = {
            "overall_plan",
            "analysis",
            "metric",
            "vlm_feedback_summary",
        }
    elif step_name == "writeup":
        node_keys_to_keep = {
            "overall_plan",
            "analysis",
            "metric",
            "code",
            "plot_analyses",
            "vlm_feedback_summary",
        }
    elif step_name == "plot_aggregation":
        node_keys_to_keep = {
            "overall_plan",
            "analysis",
            "plot_plan",
            "plot_code",
            "plot_analyses",
            "vlm_feedback_summary",
            "exp_results_npy_files",
        }
    else:
        raise ValueError(f"Invalid step name: {step_name}")

    filtered_summaries = {}
    for stage_name in exp_summaries.keys():
        if stage_name in {"DRAFT_SUMMARY", "BASELINE_SUMMARY", "RESEARCH_SUMMARY"}:
            filtered_summaries[stage_name] = {}
            for key in exp_summaries[stage_name].keys():
                if key in {"best node"}:
                    filtered_summaries[stage_name][key] = {}
                    for node_key in exp_summaries[stage_name][key].keys():
                        if node_key in node_keys_to_keep:
                            filtered_summaries[stage_name][key][node_key] = (
                                exp_summaries[stage_name][key][node_key]
                            )
        elif stage_name == "ABLATION_SUMMARY" and step_name == "plot_aggregation":
            filtered_summaries[stage_name] = {}
            for ablation_summary in exp_summaries[stage_name]:
                filtered_summaries[stage_name][ablation_summary["ablation_name"]] = {}
                for node_key in ablation_summary.keys():
                    if node_key in node_keys_to_keep:
                        filtered_summaries[stage_name][
                            ablation_summary["ablation_name"]
                        ][node_key] = ablation_summary[node_key]
    return filtered_summaries


def _extract_latex_revision(response: str) -> str | None:
    """Extract one complete or provider-truncated LaTeX code block."""
    match = re.search(r"```latex\s*(.*?)```", response, re.DOTALL)
    if match is None:
        match = re.search(r"```latex\s*(.*)", response, re.DOTALL)
    if match is None:
        return None
    latex = match.group(1).strip()
    if latex.endswith("```"):
        latex = latex[:-3].strip()
    if not latex.rstrip().endswith(r"\end{document}"):
        latex += "\n\\end{document}\n"
    return latex


def gather_citations(base_folder, num_cite_rounds=20, small_model="gpt-4o-2024-05-13"):
    """
    Gather citations for a paper, with ability to resume from previous progress.

    Args:
        base_folder: Path to project folder
        num_cite_rounds: Maximum number of citation gathering rounds
        small_model: Model to use for citation collection
        resume: Whether to try to resume from previous progress

    Returns:
        str: The gathered citations text, or None if failed
    """

    # Paths for storing progress
    citations_cache_path = osp.join(base_folder, "cached_citations.bib")
    progress_path = osp.join(base_folder, "citations_progress.json")

    # Initialize or load progress
    current_round = 0
    citations_text = ""

    if osp.exists(citations_cache_path) and osp.exists(progress_path):
        try:
            with open(citations_cache_path, "r") as f:
                citations_text = f.read()
            with open(progress_path, "r") as f:
                progress = json.load(f)
                current_round = progress.get("completed_rounds", 0)
            print(f"Resuming citation gathering from round {current_round}")
        except Exception as e:
            print(f"Error loading cached citations: {e}")
            print("Starting fresh")
            current_round = 0
            citations_text = ""

    # Citation enrichment is optional infrastructure. Bound its wall-clock
    # cost so rate limits or a slow provider cannot prevent manuscript writing.
    try:
        citation_timeout_s = max(
            1.0, float(os.environ.get("AI_SCIENTIST_CITATION_TIMEOUT_S", "300"))
        )
    except ValueError:
        citation_timeout_s = 300.0
    started_at = time.monotonic()

    try:
        # Load idea text and summaries
        idea_text = load_idea_text(base_folder)
        exp_summaries = load_exp_summaries(base_folder)
        filtered_summaries = filter_experiment_summaries(
            exp_summaries, step_name="citation_gathering"
        )
        filtered_summaries_str = json.dumps(filtered_summaries, indent=2)

        # Run small model for citation additions
        client, client_model = create_client(small_model)

        for round_idx in range(current_round, num_cite_rounds):
            if time.monotonic() - started_at >= citation_timeout_s:
                print(
                    "Citation gathering reached its wall-clock budget; "
                    "continuing with cached references."
                )
                break
            try:
                context_for_citation = (filtered_summaries_str, citations_text)
                addition, done = get_citation_addition(
                    client,
                    client_model,
                    context_for_citation,
                    round_idx,
                    num_cite_rounds,
                    _bounded_text(idea_text, 14000),
                )

                if done:
                    # Save final state before exiting
                    with open(citations_cache_path, "w") as f:
                        f.write(citations_text)
                    with open(progress_path, "w") as f:
                        json.dump(
                            {"completed_rounds": round_idx + 1, "status": "completed"},
                            f,
                        )
                    break

                if addition is not None:
                    # Simple check to avoid duplicating the same title
                    title_match = re.search(r" title = {(.*?)}", addition)
                    if title_match:
                        new_title = title_match.group(1).lower()
                        existing_titles = re.findall(
                            r" title = {(.*?)}", citations_text
                        )
                        existing_titles = [t.lower() for t in existing_titles]
                        if new_title not in existing_titles:
                            citations_text += "\n" + addition
                            # Save progress after each successful addition
                            with open(citations_cache_path, "w") as f:
                                f.write(citations_text)
                            with open(progress_path, "w") as f:
                                json.dump(
                                    {
                                        "completed_rounds": round_idx + 1,
                                        "status": "in_progress",
                                    },
                                    f,
                                )

            except Exception as e:
                print(f"Error in citation round {round_idx}: {e}")
                print(traceback.format_exc())
                # Save progress even if there's an error
                with open(citations_cache_path, "w") as f:
                    f.write(citations_text)
                with open(progress_path, "w") as f:
                    json.dump({"completed_rounds": round_idx, "status": "error"}, f)
                continue

        # Exhausting the requested rounds is also a successful terminal state.
        with open(progress_path, "w") as f:
            json.dump(
                {
                    "completed_rounds": min(
                        num_cite_rounds,
                        max(current_round, round_idx + 1)
                        if "round_idx" in locals()
                        else current_round,
                    ),
                    "status": "completed",
                    "elapsed_s": round(time.monotonic() - started_at, 3),
                    "timed_out": time.monotonic() - started_at >= citation_timeout_s,
                },
                f,
            )

        return citations_text if citations_text else None

    except Exception:
        print("EXCEPTION in gather_citations:")
        print(traceback.format_exc())
        return citations_text if citations_text else None


def perform_writeup(
    base_folder,
    citations_text=None,
    no_writing=False,
    num_cite_rounds=20,
    small_model="gpt-4o-2024-05-13",
    big_model="o1-2024-12-17",
    n_writeup_reflections=None,
    page_limit=4,
):
    if n_writeup_reflections is not None:
        print("n_writeup_reflections is deprecated and ignored; using draft, skill polish, and figure checks.")
    pdf_file = osp.join(base_folder, f"{osp.basename(base_folder)}.pdf")
    latex_folder = osp.join(base_folder, "latex")

    # Cleanup any previous latex folder and pdf
    if osp.exists(latex_folder):
        shutil.rmtree(latex_folder)
    if osp.exists(pdf_file):
        os.remove(pdf_file)

    # Remove any previous reflection PDFs
    for old_pdf in os.listdir(base_folder):
        if old_pdf.endswith(".pdf") and "reflection" in old_pdf:
            os.remove(osp.join(base_folder, old_pdf))

    try:
        idea_text = load_idea_text(base_folder)
        exp_summaries = load_exp_summaries(base_folder)
        filtered_summaries_for_writeup = filter_experiment_summaries(
            exp_summaries, step_name="writeup"
        )
        # Convert them to one big JSON string for context
        combined_summaries_str = json.dumps(filtered_summaries_for_writeup, indent=2)

        # Prepare a new fresh latex folder
        if not osp.exists(osp.join(latex_folder, "template.tex")):
            shutil.copytree(
                "ai_scientist/blank_icbinb_latex", latex_folder, dirs_exist_ok=True
            )

        writeup_file = osp.join(latex_folder, "template.tex")
        with open(writeup_file, "r") as f:
            writeup_text = f.read()

        # Gather plot filenames from figures/ folder
        figures_dir = osp.join(base_folder, "figures")
        plot_names = []
        if osp.exists(figures_dir):
            for fplot in os.listdir(figures_dir):
                if fplot.lower().endswith(".png"):
                    plot_names.append(fplot)

        # Load aggregator script to include in the prompt
        aggregator_path = osp.join(base_folder, "auto_plot_aggregator.py")
        aggregator_code = ""
        if osp.exists(aggregator_path):
            with open(aggregator_path, "r") as fa:
                aggregator_code = fa.read()
        else:
            final_plotting_path = osp.join(base_folder, "final_plotting.py")
            if osp.exists(final_plotting_path):
                with open(final_plotting_path, "r") as fa:
                    aggregator_code = fa.read()
            else:
                aggregator_code = "No plotting script found."

        if no_writing:
            compile_latex(latex_folder, pdf_file)
            return osp.exists(pdf_file)

        # If no citations provided, try to load from cache first
        if citations_text is None:
            citations_cache_path = osp.join(base_folder, "cached_citations.bib")
            if osp.exists(citations_cache_path):
                try:
                    with open(citations_cache_path, "r") as f:
                        citations_text = f.read()
                    print("Loaded citations from cache")
                except Exception as e:
                    print(f"Error loading cached citations: {e}")
                    citations_text = None

            # If still no citations, gather them
            if not citations_text:
                citations_text = gather_citations(
                    base_folder, num_cite_rounds, small_model
                )
                if citations_text is None:
                    print("Warning: Citation gathering failed")
                    citations_text = ""

        # Insert citations into template.tex
        if citations_text:
            with open(writeup_file, "r") as f:
                content = f.read()
            pattern_end = r"\end{filecontents}"
            content = content.replace(pattern_end, f"\n{citations_text}{pattern_end}")
            with open(writeup_file, "w") as f:
                f.write(content)

        # Generate VLM-based descriptions.  Vision review is advisory; a
        # missing VLM endpoint must not invalidate an otherwise compilable
        # manuscript.
        vlm_client = None
        vlm_model = None
        try:
            if os.environ.get("AI_SCIENTIST_DISABLE_VLM", "0").lower() in {
                "1", "true", "yes"
            }:
                raise RuntimeError("VLM disabled by AI_SCIENTIST_DISABLE_VLM")
            vlm_client, vlm_model = create_vlm_client(small_model)
            desc_map = {}
            for pf in plot_names:
                ppath = osp.join(figures_dir, pf)
                if not osp.exists(ppath):
                    continue
                img_dict = {
                    "images": [ppath],
                    "caption": "No direct caption",
                }
                review_data = generate_vlm_img_review(img_dict, vlm_model, vlm_client)
                if review_data:
                    desc_map[pf] = review_data.get(
                        "Img_description", "No description found"
                    )
                else:
                    desc_map[pf] = "No description found"

            plot_descriptions_list = []
            for fname in plot_names:
                desc_text = desc_map.get(fname, "No description found")
                plot_descriptions_list.append(f"{fname}: {desc_text}")
            plot_descriptions_str = "\n".join(plot_descriptions_list)
        except Exception:
            print("EXCEPTION in VLM figure description generation:")
            print(traceback.format_exc())
            plot_descriptions_str = "No descriptions available."

        big_model_system_message = manuscript_system_message(page_limit, "icbinb")
        big_client, big_client_model = create_client(big_model)
        with open(writeup_file, "r") as f:
            writeup_text = f.read()

        combined_prompt = writeup_prompt.format(
            idea_text=idea_text,
            summaries=combined_summaries_str,
            aggregator_code=aggregator_code,
            plot_list=", ".join(plot_names),
            latex_writeup=writeup_text,
            plot_descriptions=plot_descriptions_str,
        )

        response, msg_history = get_response_from_llm(
            prompt=combined_prompt,
            client=big_client,
            model=big_client_model,
            system_message=big_model_system_message,
            print_debug=False,
        )

        updated_latex_code = _extract_latex_revision(response)
        if updated_latex_code is None:
            print("ERROR: Failed to extract latex code from LLM response.")
            print(f"Response preview (first 1000 chars): {response[:1000]}")
            print(f"Response preview (last 500 chars): {response[-500:]}")
            return False

        return finish_manuscript(
            base_folder=base_folder,
            initial_latex=updated_latex_code,
            figure_evidence=build_figure_evidence(
                exp_summaries, plot_names=plot_names,
                plot_descriptions=plot_descriptions_str, plotting_code=aggregator_code,
            ),
            verified_citations=writeup_text,
            plot_names=plot_names,
            client=big_client,
            model=big_client_model,
            respond=get_response_from_llm,
            compile_pdf=compile_latex,
            page_limit=page_limit,
            style="icbinb",
            vlm_client=vlm_client,
            vlm_model=vlm_model,
        )

    except Exception:
        print("EXCEPTION in perform_writeup:")
        print(traceback.format_exc())
        return False


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Perform writeup for a project")
    parser.add_argument("--folder", type=str, help="Project folder", required=True)
    parser.add_argument("--no-writing", action="store_true", help="Only generate")
    parser.add_argument("--num-cite-rounds", type=int, default=20)
    parser.add_argument(
        "--model",
        type=str,
        default="bedrock/anthropic.claude-3-5-sonnet-20240620-v1:0",
        choices=AVAILABLE_LLMS,
        help="Model to use for citation collection (small model).",
    )
    parser.add_argument(
        "--big-model",
        type=str,
        default="o1-2024-12-17",
        choices=AVAILABLE_LLMS,
        help="Model to use for final writeup (big model).",
    )
    parser.add_argument(
        "--writeup-reflections",
        type=int,
        default=None,
        help="Deprecated compatibility option; the three manuscript stages always run.",
    )
    parser.add_argument(
        "--page-limit",
        type=int,
        default=4,
        help="Target page limit for the main paper (excluding references).",
    )
    args = parser.parse_args()

    try:
        success = perform_writeup(
            base_folder=args.folder,
            no_writing=args.no_writing,
            num_cite_rounds=args.num_cite_rounds,
            small_model=args.model,
            big_model=args.big_model,
            n_writeup_reflections=args.writeup_reflections,
            page_limit=args.page_limit,
        )
        if not success:
            print("Writeup process did not complete successfully.")
    except Exception:
        print("EXCEPTION in main:")
        print(traceback.format_exc())
