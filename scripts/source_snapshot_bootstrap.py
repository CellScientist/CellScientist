"""Create an immutable source snapshot before importing project modules.

This module intentionally uses only the Python standard library so it can run
before ``ai_scientist`` is imported.  The snapshot is used by the launcher
itself; the original project directory remains the working directory for
relative data and experiment output paths.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import shlex
import sys
import uuid
from datetime import datetime, timezone


_ACTIVE_ENV = "AI_SCIENTIST_SOURCE_SNAPSHOT_ACTIVE"
_SNAPSHOT_ENV = "AI_SCIENTIST_SOURCE_SNAPSHOT"
_MANIFEST_ENV = "AI_SCIENTIST_SOURCE_SNAPSHOT_MANIFEST"

_MAX_SOURCE_FILE_BYTES = 10 * 1024 * 1024
_DATA_SUFFIXES = {
    ".arrow",
    ".ckpt",
    ".feather",
    ".h5",
    ".h5ad",
    ".hdf5",
    ".loom",
    ".npy",
    ".npz",
    ".parquet",
    ".pt",
    ".pth",
}


def _parse_env_assignment(line: str) -> tuple[str, str] | None:
    """Parse the small, shell-compatible subset used by the project .env."""
    stripped = line.strip()
    if not stripped or stripped.startswith("#"):
        return None
    if stripped.startswith("export "):
        stripped = stripped[7:].lstrip()
    if "=" not in stripped:
        return None
    key, raw_value = stripped.split("=", 1)
    key = key.strip()
    if not key or not key.replace("_", "a").isalnum() or key[0].isdigit():
        return None
    raw_value = raw_value.strip()
    if not raw_value:
        return key, ""
    try:
        # shlex handles quoted secrets and inline comments without adding a
        # runtime dependency on python-dotenv in worker processes.
        tokens = shlex.split(raw_value, comments=True, posix=True)
        return key, " ".join(tokens)
    except ValueError:
        # A malformed optional line should not hide otherwise valid settings.
        return key, raw_value.strip("'\"")


def load_project_environment(project_root: str | Path) -> dict[str, object]:
    """Load the project's API environment for direct Python launches.

    Shell wrappers call ``setup_env.sh``, but resume jobs and schedulers often
    invoke ``python launch_scientist_bfts.py`` directly.  Loading only missing
    variables makes explicit scheduler/container settings take precedence while
    ensuring all child workers inherit the same configuration.
    """
    root = Path(project_root).resolve()
    configured = os.environ.get("AI_SCIENTIST_ENV_FILE")
    candidates = [
        Path(configured).expanduser() if configured else None,
        root / ".env",
    ]
    env_path = next((path for path in candidates if path and path.is_file()), None)
    if env_path is None:
        return {"status": "missing", "path": str(candidates[1])}

    loaded: list[str] = []
    for line in env_path.read_text(encoding="utf-8").splitlines():
        assignment = _parse_env_assignment(line)
        if assignment is None:
            continue
        key, value = assignment
        if key not in os.environ:
            os.environ[key] = value
            loaded.append(key)
    # Normalize the legacy variable used by the v1 wrapper for openai-python.
    if os.environ.get("OPENAI_API_BASE") and not os.environ.get("OPENAI_BASE_URL"):
        os.environ["OPENAI_BASE_URL"] = os.environ["OPENAI_API_BASE"]
        loaded.append("OPENAI_BASE_URL")
    return {"status": "loaded", "path": str(env_path), "loaded_keys": loaded}


def _ignore(directory: str, names: list[str]) -> set[str]:
    """Exclude mutable or heavyweight runtime state from a code snapshot."""
    excluded = {
        ".git",
        ".env",
        ".tmp",
        ".cache",
        ".pytest_cache",
        ".mypy_cache",
        ".ruff_cache",
        "__pycache__",
        ".venv",
        ".venvs",
        "experiments",
        "idea_evolution_runs",
        "ideation_outputs",
        "logs",
        "run_archives",
        "workspaces",
        "working",
        "data",
    }
    ignored = {name for name in names if name in excluded or name.startswith(".env.") or name.startswith("._")}
    root = Path(directory)
    for name in names:
        if name in ignored:
            continue
        path = root / name
        if path.suffix.lower() in _DATA_SUFFIXES or name.lower().endswith(".zarr"):
            ignored.add(name)
            continue
        try:
            if path.is_file() and path.stat().st_size > _MAX_SOURCE_FILE_BYTES:
                ignored.add(name)
        except OSError:
            # A source file that cannot be inspected should not make a code
            # snapshot silently copy an unbounded runtime artifact.
            ignored.add(name)
    return ignored


def _make_read_only(root: Path) -> None:
    for path in sorted(root.rglob("*"), reverse=True):
        try:
            path.chmod(0o555 if path.is_dir() else 0o444)
        except OSError:
            pass
    root.chmod(0o555)


def _build_snapshot(project_root: Path) -> tuple[Path, Path]:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    snapshot_root = project_root / ".tmp" / "source_snapshots" / f"{stamp}_{os.getpid()}_{uuid.uuid4().hex[:8]}"
    snapshot_root.parent.mkdir(parents=True, exist_ok=True)
    if snapshot_root.exists():
        raise RuntimeError(f"source snapshot already exists: {snapshot_root}")
    try:
        shutil.copytree(project_root, snapshot_root, ignore=_ignore)
    except BaseException:
        shutil.rmtree(snapshot_root, ignore_errors=True)
        raise
    manifest = {
        "schema_version": 1,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "project_root": str(project_root),
        "snapshot_root": str(snapshot_root),
        "python": sys.version,
        "argv": list(sys.argv),
    }
    manifest_path = snapshot_root / "source_snapshot_manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    _make_read_only(snapshot_root)
    return snapshot_root, manifest_path


def maybe_reexec_from_snapshot() -> None:
    """Re-exec the launcher from a snapshot exactly once per process."""
    project_root = Path(__file__).resolve().parents[1]
    # This must happen before the re-exec so the immutable snapshot and every
    # process worker receive the same API configuration.
    load_project_environment(project_root)
    if os.environ.get(_ACTIVE_ENV) == "1":
        return
    if os.environ.get("AI_SCIENTIST_DISABLE_SOURCE_SNAPSHOT") == "1":
        return

    snapshot_root, manifest_path = _build_snapshot(project_root)
    launcher = snapshot_root / "launch_scientist_bfts.py"
    if not launcher.is_file():
        raise RuntimeError(f"snapshot is missing launcher: {launcher}")

    environment = os.environ.copy()
    environment[_ACTIVE_ENV] = "1"
    environment[_SNAPSHOT_ENV] = str(snapshot_root)
    environment[_MANIFEST_ENV] = str(manifest_path)
    existing_pythonpath = environment.get("PYTHONPATH", "")
    environment["PYTHONPATH"] = ":".join(
        value for value in (str(snapshot_root), existing_pythonpath) if value
    )
    os.execve(
        sys.executable,
        [sys.executable, str(launcher), *sys.argv[1:]],
        environment,
    )
