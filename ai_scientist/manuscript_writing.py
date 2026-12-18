"""Fixed manuscript stages: complete draft, skill polish, figures and layout.

The writers supply the initial draft and their compiler. Polish receives only
the manuscript and editorial instructions; figure checks receive selected result
evidence. Mechanical repairs keep the same stage-specific input boundary.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re
import shutil

from ai_scientist.manuscript_figures import audit_figure_references, ensure_figure_references


SKILL_DIR = Path(__file__).resolve().parent / "skills" / "writingskill"


def load_writing_skill(stage: str = "draft") -> str:
    if stage == "draft":
        files = [SKILL_DIR / "SKILL.md"]
    elif stage == "polish":
        files = [SKILL_DIR / "references" / "prose.md"]
    elif stage == "figures":
        files = [SKILL_DIR / "references" / "figures.md"]
    else:
        raise ValueError(f"Unknown writing stage: {stage}")
    return "\n\n".join(path.read_text(encoding="utf-8") for path in files)


def manuscript_system_message(page_limit: int, style: str, *, stage: str = "draft") -> str:
    formatting = (
        "Use the supplied ICBINB/ICLR single-column template. Include at most four "
        "main-text figures; complementary material can go in an appendix."
        if style == "icbinb"
        else "Use the supplied ICML double-column template, with an Impact Statement "
        "after the main text. Appendices may be single-column."
    )
    role = {
        "draft": "You are writing a scientifically accurate paper from completed experiments.",
        "polish": (
            "You are editing a completed scientific manuscript. Improve structure and prose "
            "using the evidence already reported in the manuscript. Preserve numerical "
            "results, methods, uncertainty, limitations, and the strength of conclusions. "
            "Do not redesign, re-evaluate, or invent experiments."
        ),
        "figures": (
            "You check a completed manuscript against its figures and recorded result "
            "evidence. Correct supported discrepancies in text, tables, captions, and "
            "layout. If evidence is unavailable, record the uncertainty rather than infer "
            "a missing value."
        ),
    }[stage]
    return f"""{role}
{formatting}
The main text, including figures and tables, is limited to {page_limit} pages;
references, the impact statement, and appendices are excluded. The venue style
is a formatting requirement, not a preference for any kind of experimental result.
Preserve the document class, venue package, graphicspath, and embedded
references.bib. Use only the supplied verified citations and recorded results.
Return the complete LaTeX manuscript in a single fenced latex block, without
placeholders, translations, or editorial checklists in the paper.

{load_writing_skill(stage)}
"""


def extract_latex(response: str) -> str:
    match = re.search(r"```latex\s*(.*?)```", response, re.DOTALL)
    if not match:
        raise ValueError("Writer did not return a complete latex block")
    return match.group(1).strip()


def sanitize_embedded_bibliography(latex: str) -> str:
    """Escape raw ampersands only inside the embedded BibTeX database."""
    pattern = re.compile(
        r"(\\begin\{filecontents\}\{references\.bib\})(.*?)(\\end\{filecontents\})",
        re.DOTALL,
    )

    def sanitize(match: re.Match[str]) -> str:
        bibliography = re.sub(r"(?<!\\)&", r"\\&", match.group(2))
        return match.group(1) + bibliography + match.group(3)

    return pattern.sub(sanitize, latex, count=1)


def pdf_layout_report(pdf_path: str | Path, page_limit: int) -> dict:
    """Locate the main-text boundary using actual PDF headings, not body mentions."""
    import pymupdf

    with pymupdf.open(pdf_path) as doc:
        for page_index, page in enumerate(doc):
            lines = [line.strip() for line in page.get_text().splitlines() if line.strip()]
            for index, line in enumerate(lines):
                if re.fullmatch(r"(?:\d+\s+)?(?:References|Bibliography|Impact Statement)", line, re.I):
                    # Headers and page numbers can precede a heading on a fresh page.
                    preceding = [item for item in lines[:index]
                                 if not re.fullmatch(r"\d+", item)
                                 and not item.startswith(("Under review", "Published as"))]
                    main_pages = page_index + (1 if preceding else 0)
                    return {"total_pages": len(doc), "main_text_pages": main_pages,
                            "boundary": line, "boundary_page": page_index + 1,
                            "page_limit": page_limit, "within_limit": main_pages <= page_limit}
        return {"total_pages": len(doc), "page_limit": page_limit,
                "within_limit": None, "reason": "Main-text boundary not detected"}


def review_pdf_visuals(pdf_path: str | Path, client, model: str | None) -> dict:
    """Review rendered pages so tables and captions are visible as well as plots."""
    if client is None or model is None:
        return {"status": "unavailable", "reason": "No vision client; evidence/text checks only"}
    import pymupdf
    from ai_scientist.vlm import get_response_from_vlm

    folder = Path(pdf_path).parent / "visual_review"
    folder.mkdir(exist_ok=True)
    pages = []
    with pymupdf.open(pdf_path) as doc:
        for i, page in enumerate(doc):
            image_path = folder / f"page_{i + 1}.png"
            page.get_pixmap(dpi=110).save(image_path)
            pages.append(str(image_path))
    reviews = []
    for start in range(0, len(pages), 6):
        response, _ = get_response_from_vlm(
            msg=("Review these consecutive manuscript pages for figure/table/caption/text "
                    "consistency and readable layout. Identify wrong panel references, mismatched "
                    "labels, scales, directions or uncertainty, duplicated panels, clipped or "
                    "unreadable labels and tables, and unsupported visual interpretations. "
                    "Specify page/figure/table and concrete correction. Do not request new "
                    "experiments or favor positive or negative results. Pages start at "
                    f"{start + 1}. Report when no substantive issue is visible."),
            image_paths=pages[start:start + 6], client=client, model=model,
            system_message="You are a scientific figure, table, and manuscript consistency editor.",
        )
        reviews.append({"first_page": start + 1, "review": response})
    return {"status": "completed", "pages_reviewed": len(pages), "reviews": reviews}


def finish_manuscript(
    *, base_folder, initial_latex, figure_evidence, verified_citations, plot_names, client, model,
    respond, compile_pdf, page_limit, style,
    vlm_client=None, vlm_model=None,
) -> bool:
    """Complete the two required editing stages and publish only their final PDF."""
    base = Path(base_folder)
    latex_dir = base / "latex"
    source = latex_dir / "template.tex"
    artifacts = base / "writing_stages"
    artifacts.mkdir(exist_ok=True)
    figure_context = json.dumps(figure_evidence, ensure_ascii=False, indent=2)
    (artifacts / "figure_evidence.json").write_text(figure_context, encoding="utf-8")
    # The plotting program is retained in the audit artifact above, but it is
    # not result evidence and can consume enough context to truncate Gemini's
    # required full-manuscript response.
    prompt_evidence = dict(figure_evidence)
    prompt_evidence.pop("plotting_code", None)
    figure_prompt_context = json.dumps(
        prompt_evidence, ensure_ascii=False, separators=(",", ":")
    )
    final_pdf = base / f"{base.name}_final.pdf"
    # A retry must not accidentally report an earlier final PDF as this attempt.
    final_pdf.unlink(missing_ok=True)
    manifest = {"workflow": "draft_polish_figures", "style": style,
                "page_limit": page_limit, "status": "running", "stages": [],
                "skill_path": str(SKILL_DIR), "skill_sha256": {
                    str(path.relative_to(SKILL_DIR)): hashlib.sha256(path.read_bytes()).hexdigest()
                    for path in sorted(SKILL_DIR.rglob("*.md"))}}
    bib_key_pattern = r"@(?:article|book|inproceedings|misc|techreport|incollection|phdthesis|mastersthesis|proceedings|unpublished|manual|inbook|booklet)\s*\{\s*([^,\s]+)"
    allowed_bib_keys = set(re.findall(bib_key_pattern, verified_citations, re.I))
    if not allowed_bib_keys:
        allowed_bib_keys = set(re.findall(bib_key_pattern, initial_latex, re.I))

    def record():
        temporary = base / "writing_pipeline.json.tmp"
        temporary.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
        temporary.replace(base / "writing_pipeline.json")

    def validate(candidate):
        candidate = sanitize_embedded_bibliography(candidate)
        if not re.search(r"\\documentclass(?:\[[^]]*\])?\{article\}", candidate):
            raise ValueError("Missing article document class")
        venue = "iclr2025" if style == "icbinb" else "icml2025"
        if not re.search(r"\\usepackage(?:\[[^]]*\])?\{[^}]*\b" + venue + r"\b[^}]*\}", candidate):
            raise ValueError(f"Missing {venue} venue package")
        for required in (r"\graphicspath{{../figures/}}", r"\begin{filecontents}{references.bib}",
                         r"\begin{document}", r"\end{document}"):
            if required not in candidate:
                raise ValueError(f"Missing required LaTeX structure: {required}")
        bib_keys = set(re.findall(bib_key_pattern, candidate, re.I))
        cited = {key.strip() for group in re.findall(
            r"\\cite\w*\*?(?:\[[^]]*\])*\{([^}]+)\}", candidate
        ) for key in group.split(",")}
        if bib_keys - allowed_bib_keys:
            raise ValueError(f"Bibliography keys absent from supplied references: {sorted(bib_keys - allowed_bib_keys)}")
        if cited - bib_keys:
            raise ValueError(f"Citations missing from embedded bibliography: {sorted(cited - bib_keys)}")
        return ensure_figure_references(candidate, plot_names)

    def call(prompt, stage):
        response, _ = respond(prompt=prompt, client=client, model=model,
                              system_message=manuscript_system_message(page_limit, style, stage=stage),
                              msg_history=None, print_debug=False)
        return extract_latex(response)

    def persist(candidate, name, *, stage):
        """One bounded mechanical repair; never substitute captions or figures silently."""
        entry = {"name": name, "status": "running", "editorial_context": stage}
        print(f"Manuscript stage: {name}", flush=True)
        manifest["stages"].append(entry)
        record()
        previous = source.read_text(encoding="utf-8") if source.exists() else initial_latex
        for attempt in range(2):
            error = None
            try:
                candidate = validate(candidate)
                source.write_text(candidate, encoding="utf-8")
                stage_pdf = artifacts / f"{name}.pdf"
                stage_pdf.unlink(missing_ok=True)
                # Remove compiler intermediates that could preserve an old bibliography/PDF.
                for suffix in ("pdf", "aux", "bbl", "blg"):
                    (latex_dir / f"template.{suffix}").unlink(missing_ok=True)
                (latex_dir / "references.bib").unlink(missing_ok=True)
                compiled = compile_pdf(str(latex_dir), str(stage_pdf))
                if compiled is False or not stage_pdf.is_file() or stage_pdf.stat().st_size == 0:
                    log_path = latex_dir / "template.log"
                    detail = log_path.read_text(errors="replace")[-12000:] if log_path.exists() else "No compiler log"
                    raise ValueError(f"LaTeX compilation failed:\n{detail}")
                (artifacts / f"{name}.tex").write_text(candidate, encoding="utf-8")
                entry.update(status="completed", tex=str(artifacts / f"{name}.tex"),
                             pdf=str(stage_pdf), mechanical_repairs=attempt,
                             figure_audit=audit_figure_references(candidate, plot_names),
                             layout=pdf_layout_report(stage_pdf, page_limit))
                record()
                return candidate, stage_pdf
            except Exception as exc:
                error = str(exc)
                source.write_text(previous, encoding="utf-8")
            if attempt == 0:
                supporting_evidence = (
                    "Related figure/table result evidence:\n" + figure_prompt_context
                    if stage == "figures" else ""
                )
                candidate = call(f"""Repair only the mechanical LaTeX/template/figure-file error below.
Keep scientific meaning, recorded values, existing bibliography, captions and
claims aligned. Available figures: {json.dumps(plot_names)}.
Error: {error}
{supporting_evidence}
Current candidate:
```latex
{candidate}
```
Return the entire corrected file in a latex block.""", stage)
            else:
                entry.update(status="failed", error=error)
                record()
                raise ValueError(error)

    try:
        current, draft_pdf = persist(initial_latex, "01_draft", stage="polish")
        manifest["active_stage"] = "02_polish"
        record()
        print("Polishing complete manuscript with writingskill", flush=True)
        polish_prompt = f"""STAGE 2: WRITING SKILL POLISH
Polish the complete current paper once using the following writing skill.
Improve argument structure, paragraph flow, clarity, and terminology using only
the findings already reported in this manuscript. Preserve numerical results,
methods, uncertainty, limitations, and conclusion strength. Do not conduct or
imply new experiments. Return the complete LaTeX file.

Current PDF layout: {json.dumps(pdf_layout_report(draft_pdf, page_limit))}
Current manuscript to edit:
```latex
{current}
```
"""
        current, polished_pdf = persist(call(polish_prompt, "polish"), "02_polish", stage="polish")
        manifest["active_stage"] = "03_figures"
        record()
        print("Checking figure/table/text consistency and layout", flush=True)
        try:
            visual_review = review_pdf_visuals(polished_pdf, vlm_client, vlm_model)
        except Exception as exc:
            visual_review = {"status": "unavailable", "reason": str(exc)}
        (artifacts / "figure_table_review.json").write_text(
            json.dumps(visual_review, indent=2, ensure_ascii=False), encoding="utf-8")
        manifest["visual_review"] = visual_review
        record()
        figures_prompt = f"""STAGE 3: FIGURE, TABLE, TEXT AND LAYOUT CONSISTENCY
Check and adjust the current polished paper once. Match every figure and table
to its caption, labels, numerical evidence and text discussion. Reorder, group,
resize existing figures or move secondary material to the appendix as useful.
Correct table formatting and mismatches without changing observed values.
Fit the {page_limit}-page main-text budget in this pass. Retain scientific
limitations and the polished argument. Do not invent or execute new analyses.
Return the complete current LaTeX file, even if no edit is needed.

Related figure/table result evidence (recorded values take precedence over
generated descriptions; previews are partial and must not be treated as full data):
{figure_prompt_context}

Figure reference audit: {json.dumps(audit_figure_references(current, plot_names))}
PDF layout: {json.dumps(pdf_layout_report(polished_pdf, page_limit))}
Visual review: {json.dumps(visual_review, ensure_ascii=False)}

Current manuscript to edit:
```latex
{current}
```
"""
        current, result_pdf = persist(call(figures_prompt, "figures"), "03_figures", stage="figures")
        layout = pdf_layout_report(result_pdf, page_limit)
        # Pagination is recorded for audit but is not enforced.
        manifest["pagination_check"] = "disabled"
        if layout.get("within_limit") is False:
            manifest["pagination_warning"] = f"Main text exceeds page limit: {layout}"
        record()
        shutil.copyfile(result_pdf, final_pdf)
        manifest.update(status="completed", active_stage=None, final_pdf=str(final_pdf), final_layout=layout)
        record()
        return True
    except Exception as exc:
        manifest.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        record()
        raise
