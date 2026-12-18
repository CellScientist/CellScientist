#!/usr/bin/env python3
"""Resume citation gathering, 4-page workshop writeup, review, and archival."""

from __future__ import annotations

import argparse
from datetime import datetime
import json
import os
from pathlib import Path

from ai_scientist.llm import create_client
from ai_scientist.observability import archive_phase, start_archive
from ai_scientist.perform_icbinb_writeup import (
    gather_citations,
    perform_writeup as perform_workshop_writeup,
)
from ai_scientist.perform_llm_review import load_paper, perform_review
from ai_scientist.perform_vlm_review import perform_imgs_cap_ref_review
from ai_scientist.perform_writeup import perform_writeup as perform_normal_writeup
from ai_scientist.utils.token_tracker import token_tracker
from ai_scientist.writeup_readiness import (
    WriteupReadinessError,
    prepare_writeup_inputs,
    verify_generated_pdf,
)


def _atomic_json(path: Path, payload: object) -> None:
    temp_path = path.with_name(f"{path.name}.tmp")
    try:
        with temp_path.open("w", encoding="utf-8") as stream:
            json.dump(payload, stream, ensure_ascii=False, indent=2)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temp_path, path)
    finally:
        temp_path.unlink(missing_ok=True)


def _latest_pdf(experiment: Path) -> Path | None:
    candidates = [
        path
        for path in experiment.glob("*.pdf")
        if path.is_file() and path.stat().st_size > 0
    ]
    return max(candidates, key=lambda path: path.stat().st_mtime) if candidates else None


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment", type=Path)
    parser.add_argument("--model", default="gpt-5.6-sol")
    parser.add_argument("--citation-rounds", type=int, default=20)
    parser.add_argument("--writeup-retries", type=int, default=3)
    parser.add_argument("--writeup-reflections", type=int, default=None,
                        help="Deprecated; draft, skill polish, and figure checks always run.")
    parser.add_argument(
        "--writeup-type",
        choices=("icbinb", "normal"),
        default="icbinb",
        help="Workshop mode is the pipeline default; normal is explicit opt-in.",
    )
    parser.add_argument("--page-limit", type=int, default=4)
    parser.add_argument(
        "--require-terminal-review",
        action="store_true",
        help=(
            "Require terminal_scientific_review.json with disposition=pass "
            "before citation gathering or PDF generation."
        ),
    )
    parser.add_argument(
        "--skip-review",
        action="store_true",
        help=(
            "Stop after PDF generation. This is intended for providers whose "
            "post-write review adapter is unavailable; writeup artifacts and "
            "the generated PDF remain authoritative."
        ),
    )
    args = parser.parse_args()

    experiment = args.experiment.resolve()
    try:
        readiness = prepare_writeup_inputs(experiment)
    except WriteupReadinessError as exc:
        parser.error(str(exc))
    _atomic_json(experiment / "writeup_readiness.json", readiness)

    if args.require_terminal_review:
        terminal_review_path = experiment / "terminal_scientific_review.json"
        try:
            terminal_review = json.loads(
                terminal_review_path.read_text(encoding="utf-8")
            )
        except (OSError, json.JSONDecodeError) as exc:
            parser.error(
                "Terminal scientific review is required before writing: "
                f"{terminal_review_path} ({exc})"
            )
        if terminal_review.get("disposition") != "pass":
            parser.error(
                "Terminal scientific review did not pass; manuscript generation "
                "is deferred until the idea mutation completes."
            )

    archive_dir = experiment / "audit_archive_paper_resume" / datetime.now().strftime(
        "%Y-%m-%d_%H-%M-%S"
    )
    archive = start_archive(
        "paper_pipeline_resume",
        archive_dir,
        {
            "experiment": str(experiment),
            "resume_from": "citation_gathering",
            "writeup_type": args.writeup_type,
            "page_limit": args.page_limit,
            "model": args.model,
        },
    )
    archive.record("workflow_start", {"workflow": "paper_pipeline_resume"})
    try:
        with archive_phase(
            "citation_gathering", {"rounds": args.citation_rounds}
        ):
            citations = gather_citations(
                str(experiment),
                num_cite_rounds=args.citation_rounds,
                small_model=args.model,
            )

        writeup_success = False
        with archive_phase(
            "writeup",
            {
                "type": args.writeup_type,
                "page_limit": args.page_limit,
                "retries": args.writeup_retries,
            },
        ):
            for attempt in range(1, args.writeup_retries + 1):
                print(
                    f"{args.writeup_type} writeup attempt {attempt} "
                    f"of {args.writeup_retries}"
                )
                writeup_function = (
                    perform_workshop_writeup
                    if args.writeup_type == "icbinb"
                    else perform_normal_writeup
                )
                writeup_success = writeup_function(
                    base_folder=str(experiment),
                    citations_text=citations,
                    small_model=args.model,
                    big_model=args.model,
                    n_writeup_reflections=args.writeup_reflections,
                    page_limit=args.page_limit,
                )
                if writeup_success:
                    break
        if not writeup_success:
            raise RuntimeError(
                f"{args.writeup_type} writeup failed after all retries"
            )

        pdf_path = _latest_pdf(experiment)
        if pdf_path is None:
            raise FileNotFoundError("Writeup succeeded but no PDF was found")
        verification = verify_generated_pdf(experiment, pdf_path)
        _atomic_json(experiment / "artifact_verification.json", verification)
        print(f"Paper found at: {pdf_path}")

        if args.skip_review:
            _atomic_json(
                experiment / "review_status.json",
                {
                    "status": "skipped",
                    "reason": "provider_review_adapter_unavailable",
                    "model": args.model,
                    "pdf_path": str(pdf_path),
                },
            )
            print("Post-write review skipped; PDF generation completed.")
        else:
            with archive_phase("review", {"pdf_path": str(pdf_path)}):
                paper_content = load_paper(str(pdf_path))
                client, client_model = create_client(args.model)
                review_text = perform_review(paper_content, client_model, client)
                review_img_cap_ref = perform_imgs_cap_ref_review(
                    client, client_model, str(pdf_path)
                )
            _atomic_json(experiment / "review_text.json", review_text)
            _atomic_json(
                experiment / "review_img_cap_ref.json", review_img_cap_ref
            )
            print("Paper review completed.")

        _atomic_json(
            experiment / "token_tracker_paper_resume.json",
            token_tracker.get_summary(),
        )
        _atomic_json(
            experiment / "token_tracker_interactions_paper_resume.json",
            token_tracker.get_interactions(),
        )
        archive.record(
            "workflow_end",
            {
                "workflow": "paper_pipeline_resume",
                "pdf_path": str(pdf_path),
                "artifact_verification": verification,
            },
        )
        return 0
    except Exception as exc:
        archive.record(
            "workflow_error",
            {
                "workflow": "paper_pipeline_resume",
                "exception_type": type(exc).__name__,
                "exception": str(exc),
            },
        )
        raise
    finally:
        archive.close()


if __name__ == "__main__":
    raise SystemExit(main())
