"""Run each pytest module in a fresh process to bound scientific-stack memory."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path


TEST_DIR = Path(__file__).resolve().parent


def main() -> int:
    test_files = sorted(TEST_DIR.glob("test_*.py"))
    failures: list[str] = []
    results: list[dict[str, object]] = []
    report_path = TEST_DIR.parent / ".pytest_cache" / "last_module_run.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    for index, test_file in enumerate(test_files, 1):
        print(f"[{index}/{len(test_files)}] {test_file.name}", flush=True)
        completed = subprocess.run(
            [sys.executable, "-m", "pytest", "-q", str(test_file)],
            cwd=TEST_DIR.parent,
            check=False,
        )
        results.append(
            {"test_module": test_file.name, "returncode": completed.returncode}
        )
        if completed.returncode != 0:
            failures.append(test_file.name)
        temporary = report_path.with_suffix(".json.tmp")
        temporary.write_text(
            json.dumps(
                {
                    "updated_at": datetime.now(timezone.utc).isoformat(),
                    "complete": index == len(test_files),
                    "module_count": len(test_files),
                    "completed_modules": index,
                    "failures": failures,
                    "results": results,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        os.replace(temporary, report_path)
    if failures:
        print("Failed test modules: " + ", ".join(failures), flush=True)
        return 1
    print(f"All {len(test_files)} test modules passed.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
