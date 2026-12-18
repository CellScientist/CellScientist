#!/usr/bin/env python3
"""Retry paper generation for completed analyses recorded as writeup failures."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path


def _read_json(path: Path) -> object | None:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def _experiment_from_manager(manager: Path) -> Path:
    """Find the experiment owning a persisted logs/0-run manager."""
    for candidate in manager.parents:
        if (
            (candidate / "logs/0-run/research_summary.json").is_file()
            or (candidate / "logs/0-run/manuscript_evidence.json").is_file()
            or (candidate / "manuscript_evidence.json").is_file()
        ):
            return candidate
    # Standard layout: <experiment>/logs/0-run/manager.pkl.
    return manager.parent.parent.parent


def failed_experiments(batch: Path) -> list[Path]:
    """Return unique experiment directories referenced by failed writeup nodes."""
    found: set[Path] = set()
    for lineage in sorted(batch.rglob("idea_lineage.json")):
        payload = _read_json(lineage)
        if payload is None:
            continue

        def visit(value: object) -> None:
            if isinstance(value, dict):
                if value.get("status") == "writeup_failed":
                    context = value.get("resume_context") or {}
                    manager_value = context.get("resume_manager_path")
                    if manager_value:
                        manager = Path(str(manager_value)).expanduser()
                        if not manager.is_absolute():
                            manager = (lineage.parent / manager).resolve()
                        found.add(_experiment_from_manager(manager).resolve())
                for child in value.values():
                    visit(child)
            elif isinstance(value, list):
                for child in value:
                    visit(child)

        visit(payload)
    return sorted(found)


def has_final_pdf(experiment: Path) -> bool:
    return any(
        path.is_file() and path.stat().st_size > 0
        for path in experiment.glob("*_final.pdf")
    )


def write_final_index(batch: Path, experiments: list[Path], model: str) -> None:
    entries = []
    for experiment in experiments:
        pdfs = sorted(experiment.glob("*_final.pdf"))
        pipeline = _read_json(experiment / "writing_pipeline.json") or {}
        if not isinstance(pipeline, dict):
            pipeline = {}
        entries.append(
            {
                "experiment": str(experiment),
                "pdf": str(pdfs[-1]) if pdfs else None,
                "pdf_size_bytes": pdfs[-1].stat().st_size if pdfs else 0,
                "writing_status": pipeline.get("status"),
                "final_layout": pipeline.get("final_layout"),
            }
        )
    payload = {
        "model": model,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "total": len(entries),
        "pdf_count": sum(entry["pdf"] is not None for entry in entries),
        "completed_count": sum(
            entry["writing_status"] == "completed" for entry in entries
        ),
        "experiments": entries,
    }
    output = batch / "paper_rewrite_final_index.json"
    temporary = output.with_suffix(".json.tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    temporary.replace(output)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("batch", type=Path)
    parser.add_argument("--model", default="gpt-5.6-sol")
    parser.add_argument("--citation-rounds", type=int, default=20)
    parser.add_argument("--writeup-retries", type=int, default=3)
    parser.add_argument("--writeup-type", choices=("icbinb", "normal"), default="icbinb")
    parser.add_argument("--page-limit", type=int, default=4)
    parser.add_argument(
        "--with-review",
        action="store_true",
        help="Run post-write paper and image reviews after a PDF is generated.",
    )
    args = parser.parse_args()

    batch = args.batch.resolve()
    if not batch.is_dir():
        parser.error(f"Batch directory does not exist: {batch}")
    root = Path(__file__).resolve().parents[1]
    manifest = batch / "paper_rewrite_manifest.jsonl"
    experiments = failed_experiments(batch)
    print(f"Found {len(experiments)} unique writeup-failed experiments", flush=True)
    remaining = [path for path in experiments if not has_final_pdf(path)]
    print(
        f"Need rewrite: {len(remaining)}; already have final PDF: "
        f"{len(experiments) - len(remaining)}",
        flush=True,
    )

    with manifest.open("a", encoding="utf-8") as stream:
        for index, experiment in enumerate(remaining, start=1):
            started = datetime.now(timezone.utc).isoformat()
            log_path = experiment / "paper_rewrite.log"
            command = [
                sys.executable,
                str(root / "scripts/resume_paper_pipeline.py"),
                str(experiment),
                "--model",
                args.model,
                "--writeup-type",
                args.writeup_type,
                "--page-limit",
                str(args.page_limit),
                "--citation-rounds",
                str(args.citation_rounds),
                "--writeup-retries",
                str(args.writeup_retries),
            ]
            if not args.with_review:
                command.append("--skip-review")
            print(f"[{index}/{len(remaining)}] {experiment.name}", flush=True)
            with log_path.open("a", encoding="utf-8") as log:
                log.write(f"\n===== rewrite started {started} =====\n")
                log.flush()
                result = subprocess.run(
                    command,
                    cwd=root,
                    env=os.environ.copy(),
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    check=False,
                )
            record = {
                "experiment": str(experiment),
                "model": args.model,
                "returncode": result.returncode,
                "pdf_produced": has_final_pdf(experiment),
                "started_at": started,
                "finished_at": datetime.now(timezone.utc).isoformat(),
                "log": str(log_path),
            }
            stream.write(json.dumps(record, ensure_ascii=False) + "\n")
            stream.flush()
            print(json.dumps(record, ensure_ascii=False), flush=True)
    write_final_index(batch, experiments, args.model)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
