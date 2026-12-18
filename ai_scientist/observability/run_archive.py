"""Raw, append-only run archives for reproducibility and review.

The event log is the source of truth. ``summary.json`` is derived from it at
run end and can always be rebuilt from ``events.jsonl``. Events are written by
each process independently, which is important because experiment workers are
forked processes.
"""

from __future__ import annotations

import atexit
from contextlib import contextmanager
import csv
from importlib.metadata import distributions
import json
import os
import platform
import subprocess
import sys
import threading
import time
import uuid
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Optional

try:
    import fcntl
except ImportError:  # pragma: no cover - only relevant on non-POSIX hosts
    fcntl = None


_ACTIVE_ARCHIVE: Optional["RunArchive"] = None


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _jsonable(value: Any) -> Any:
    """Convert SDK objects and common scientific values without losing events."""
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    if isinstance(value, Mapping):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_jsonable(item) for item in value]
    for method_name in ("model_dump", "to_dict"):
        method = getattr(value, method_name, None)
        if callable(method):
            try:
                return _jsonable(method())
            except Exception:
                pass
    if hasattr(value, "__dict__"):
        try:
            return _jsonable(vars(value))
        except Exception:
            pass
    return str(value)


def _usage_dict(usage: Any) -> dict[str, Any]:
    if usage is None:
        return {}
    result = _jsonable(usage)
    return result if isinstance(result, dict) else {"raw": result}


def _command_output(args: list[str], *, cwd: Path | None = None) -> str | None:
    try:
        completed = subprocess.run(
            args,
            cwd=cwd,
            check=True,
            capture_output=True,
            text=True,
            timeout=5,
        )
    except (FileNotFoundError, subprocess.SubprocessError, OSError):
        return None
    return completed.stdout.strip()


def _gpu_inventory() -> list[dict[str, Any]]:
    output = _command_output(
        [
            "nvidia-smi",
            "--query-gpu=index,name,uuid,driver_version,memory.total",
            "--format=csv,noheader,nounits",
        ]
    )
    if not output:
        return []
    fields = ("index", "name", "uuid", "driver_version", "memory_total_mib")
    return [
        dict(zip(fields, (value.strip() for value in row)))
        for row in csv.reader(output.splitlines())
    ]


def _package_versions() -> dict[str, str]:
    packages: dict[str, str] = {}
    for distribution in distributions():
        name = distribution.metadata.get("Name")
        if name:
            packages[str(name)] = distribution.version
    return dict(sorted(packages.items(), key=lambda item: item[0].lower()))


def _repository_snapshot(cwd: Path) -> dict[str, Any]:
    root_value = _command_output(["git", "rev-parse", "--show-toplevel"], cwd=cwd)
    if not root_value:
        return {"detected": False}
    root = Path(root_value)
    status = _command_output(["git", "status", "--porcelain=v1"], cwd=root)
    return {
        "detected": True,
        "root": str(root),
        "commit": _command_output(["git", "rev-parse", "HEAD"], cwd=root),
        "branch": _command_output(["git", "branch", "--show-current"], cwd=root),
        "status": status.splitlines() if status else [],
        "dirty": bool(status),
    }


class RunArchive:
    """An append-only archive shared by the parent and worker processes."""

    def __init__(self, archive_dir: Path, *, owner_pid: Optional[int] = None):
        self.archive_dir = Path(archive_dir).resolve()
        self.events_path = self.archive_dir / "events.jsonl"
        self.manifest_path = self.archive_dir / "manifest.json"
        self.summary_path = self.archive_dir / "summary.json"
        self.owner_pid = owner_pid if owner_pid is not None else os.getpid()
        self._closed = False
        self._thread_lock = threading.Lock()

    @classmethod
    def start(
        cls,
        kind: str = "run",
        archive_dir: str | Path | None = None,
        metadata: Optional[Mapping[str, Any]] = None,
    ) -> "RunArchive":
        if archive_dir is None:
            inherited = os.environ.get("AI_SCIENTIST_ARCHIVE_DIR")
            base_dir = (
                Path(inherited).resolve().parent
                if inherited
                else Path(
                    os.environ.get("AI_SCIENTIST_ARCHIVE_ROOT", Path.cwd() / "run_archives")
                ).resolve()
            )
            stamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
            target_dir = base_dir / f"{stamp}_{kind}_{uuid.uuid4().hex[:8]}"
        else:
            target_dir = Path(archive_dir).resolve()
        target_dir.mkdir(parents=True, exist_ok=True)
        archive = cls(target_dir)
        cwd = Path.cwd().resolve()
        manifest = {
            "schema_version": 1,
            "run_id": target_dir.name,
            "kind": kind,
            "started_at": _utc_now(),
            "pid": os.getpid(),
            "hostname": platform.node(),
            "python": sys.version,
            "cwd": str(cwd),
            "command": list(sys.argv),
            "metadata": _jsonable(dict(metadata or {})),
            "system": {
                "platform": platform.platform(),
                "machine": platform.machine(),
                "processor": platform.processor(),
                "cpu_count": os.cpu_count(),
                "gpus": _gpu_inventory(),
            },
            "repository": _repository_snapshot(cwd),
            "packages": _package_versions(),
            "environment": {
                key: ("<redacted>" if any(secret in key.upper() for secret in ("KEY", "TOKEN", "PASSWORD", "SECRET")) else value)
                for key, value in os.environ.items()
                if key in {
                    "AI_SCIENTIST_ROOT",
                    "AI_SCIENTIST_WORKSPACE_ROOT",
                    "AI_SCIENTIST_ARCHIVE_DIR",
                    "AI_SCIENTIST_REQUIRED_DATA_PATH",
                    "AI_SCIENTIST_REQUIRED_DATA_PATHS",
                    "AI_SCIENTIST_GPU_POLICY",
                    "AI_SCIENTIST_MAX_GPUS",
                    "AI_SCIENTIST_SOURCE_SNAPSHOT_ACTIVE",
                    "AI_SCIENTIST_SOURCE_SNAPSHOT",
                    "AI_SCIENTIST_SOURCE_SNAPSHOT_MANIFEST",
                    "CUDA_VISIBLE_DEVICES",
                    "CUDA_DEVICE_ORDER",
                    "PYTHONPATH",
                    "OPENAI_BASE_URL",
                    "ANTHROPIC_BASE_URL",
                    "MODEL",
                }
            },
        }
        archive.manifest_path.write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        os.environ["AI_SCIENTIST_ARCHIVE_DIR"] = str(target_dir)
        global _ACTIVE_ARCHIVE
        _ACTIVE_ARCHIVE = archive
        atexit.register(archive.close)
        archive.record("run_start", {"kind": kind, "metadata": dict(metadata or {})})
        return archive

    @classmethod
    def attach(cls, archive_dir: str | Path) -> "RunArchive":
        """Attach a worker process to an existing archive without owning close."""
        return cls(Path(archive_dir), owner_pid=-1)

    def record(self, event_type: str, payload: Mapping[str, Any] | Any) -> dict[str, Any]:
        event = {
            "event_id": uuid.uuid4().hex,
            "event_type": event_type,
            "timestamp": _utc_now(),
            "unix_time": time.time(),
            "pid": os.getpid(),
            "thread": threading.current_thread().name,
            "payload": _jsonable(payload),
        }
        line = json.dumps(event, ensure_ascii=False, default=str) + "\n"
        with self._thread_lock:
            with self.events_path.open("a", encoding="utf-8") as handle:
                if fcntl is not None:
                    fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
                handle.write(line)
                handle.flush()
                if fcntl is not None:
                    fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
        return event

    def _iter_events(self):
        if not self.events_path.exists():
            return
        with self.events_path.open(encoding="utf-8") as handle:
            for line in handle:
                try:
                    yield json.loads(line)
                except json.JSONDecodeError:
                    continue

    def build_summary(self) -> dict[str, Any]:
        events = list(self._iter_events() or [])
        counts = Counter(event.get("event_type", "unknown") for event in events)
        tool_counts: dict[str, dict[str, Any]] = defaultdict(
            lambda: {"calls": 0, "successes": 0, "failures": 0, "duration_s": 0.0}
        )
        token_totals = {
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "reasoning_tokens": 0,
            "cached_tokens": 0,
            "total_tokens": 0,
        }
        llm_models: dict[str, dict[str, Any]] = defaultdict(
            lambda: {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
        )
        literature_searches = 0
        literature_http_requests = 0
        literature_http_successes = 0
        literature_http_failures = 0
        literature_retrieval_degradations = 0
        knowledge_searches = 0
        experiment_runs = 0
        experiments_by_label: Counter[str] = Counter()
        phases: dict[str, dict[str, Any]] = defaultdict(
            lambda: {"calls": 0, "successes": 0, "failures": 0, "duration_s": 0.0}
        )
        for event in events:
            payload = event.get("payload") or {}
            event_type = event.get("event_type")
            if event_type == "tool_call":
                name = str(payload.get("tool_name", "unknown"))
                entry = tool_counts[name]
                entry["calls"] += 1
                entry["successes"] += int(bool(payload.get("ok")))
                entry["failures"] += int(not payload.get("ok"))
                entry["duration_s"] += float(payload.get("duration_s", 0.0) or 0.0)
                if payload.get("telemetry_kind") == "literature_search":
                    literature_searches += 1
                elif payload.get("telemetry_kind") == "knowledge_search":
                    knowledge_searches += 1
            elif (
                event_type == "network_request"
                and payload.get("service") == "semantic_scholar"
            ):
                literature_http_requests += 1
                literature_http_successes += int(bool(payload.get("ok")))
                literature_http_failures += int(not payload.get("ok"))
            elif event_type == "literature_retrieval_degraded":
                literature_retrieval_degradations += 1
            elif event_type == "llm_call":
                model = str(payload.get("model", "unknown"))
                usage = payload.get("usage") or {}
                prompt = int(usage.get("prompt_tokens", usage.get("input_tokens", 0)) or 0)
                completion = int(usage.get("completion_tokens", usage.get("output_tokens", 0)) or 0)
                completion_details = usage.get("completion_tokens_details") or {}
                prompt_details = usage.get("prompt_tokens_details") or {}
                reasoning = int(usage.get("reasoning_tokens", completion_details.get("reasoning_tokens", 0)) or 0)
                cached = int(
                    usage.get(
                        "cached_tokens",
                        usage.get("cache_read_input_tokens", prompt_details.get("cached_tokens", 0)),
                    )
                    or 0
                )
                total = int(usage.get("total_tokens", prompt + completion) or 0)
                for key, value in {
                    "prompt_tokens": prompt,
                    "completion_tokens": completion,
                    "reasoning_tokens": reasoning,
                    "cached_tokens": cached,
                    "total_tokens": total,
                }.items():
                    token_totals[key] += value
                model_entry = llm_models[model]
                model_entry["calls"] += 1
                model_entry["prompt_tokens"] += prompt
                model_entry["completion_tokens"] += completion
                model_entry["total_tokens"] += total
            elif event_type == "experiment_run":
                experiment_runs += 1
                experiments_by_label[str(payload.get("label", "code"))] += 1
            elif event_type == "phase_end":
                phase = phases[str(payload.get("name", "unknown"))]
                phase["calls"] += 1
                phase["successes"] += int(payload.get("status") == "success")
                phase["failures"] += int(payload.get("status") != "success")
                phase["duration_s"] += float(payload.get("duration_s", 0.0) or 0.0)

        started = None
        ended = None
        for event in events:
            if event.get("event_type") == "run_start" and started is None:
                started = event.get("timestamp")
            if event.get("event_type") == "run_end":
                ended = event.get("timestamp")
            elif event.get("event_type") == "reporting_recovery":
                # A recovered reporting phase may legitimately append after a
                # worker wrote its interrupted run_end event.  Use the
                # recovery timestamp as the terminal wall-clock boundary.
                ended = event.get("timestamp")
        run_duration_s = None
        if started and ended:
            try:
                run_duration_s = (
                    datetime.fromisoformat(ended) - datetime.fromisoformat(started)
                ).total_seconds()
            except ValueError:
                pass
        return {
            "schema_version": 1,
            "run_id": self.archive_dir.name,
            "archive_dir": str(self.archive_dir),
            "started_at": started,
            "ended_at": ended,
            "run_duration_s": run_duration_s,
            "event_count": len(events),
            "event_counts": dict(counts),
            "counts": {
                "llm_calls": counts.get("llm_call", 0),
                "tool_calls": counts.get("tool_call", 0),
                "literature_searches": literature_searches,
                "literature_http_requests": literature_http_requests,
                "literature_http_successes": literature_http_successes,
                "literature_http_failures": literature_http_failures,
                "literature_retrieval_degradations": literature_retrieval_degradations,
                "knowledge_searches": knowledge_searches,
                "experiment_runs": experiment_runs,
                "code_executions": experiment_runs,
            },
            "experiments_by_label": dict(experiments_by_label),
            "phases": dict(phases),
            "tokens": token_totals,
            "llm_by_model": dict(llm_models),
            "quality_status": {
                "literature_retrieval": (
                    "degraded"
                    if literature_retrieval_degradations
                    else "available_or_not_requested"
                )
            },
            "tools": dict(tool_counts),
        }

    def close(self) -> None:
        if self._closed or self.owner_pid != os.getpid():
            return
        self._closed = True
        self.record("run_end", {"closed_at": _utc_now()})
        self.summary_path.write_text(
            json.dumps(self.build_summary(), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        global _ACTIVE_ARCHIVE
        if _ACTIVE_ARCHIVE is self:
            _ACTIVE_ARCHIVE = None
        if os.environ.get("AI_SCIENTIST_ARCHIVE_DIR") == str(self.archive_dir):
            os.environ.pop("AI_SCIENTIST_ARCHIVE_DIR", None)


def get_active_archive() -> Optional[RunArchive]:
    global _ACTIVE_ARCHIVE
    if _ACTIVE_ARCHIVE is not None and not _ACTIVE_ARCHIVE._closed:
        return _ACTIVE_ARCHIVE
    _ACTIVE_ARCHIVE = None
    archive_dir = os.environ.get("AI_SCIENTIST_ARCHIVE_DIR")
    if archive_dir:
        _ACTIVE_ARCHIVE = RunArchive.attach(archive_dir)
    return _ACTIVE_ARCHIVE


def set_active_archive(archive: Optional[RunArchive]) -> None:
    global _ACTIVE_ARCHIVE
    _ACTIVE_ARCHIVE = archive
    if archive is not None:
        os.environ["AI_SCIENTIST_ARCHIVE_DIR"] = str(archive.archive_dir)


def start_archive(kind: str = "run", archive_dir: str | Path | None = None, metadata: Optional[Mapping[str, Any]] = None) -> RunArchive:
    return RunArchive.start(kind=kind, archive_dir=archive_dir, metadata=metadata)


def record_llm_call(
    *,
    model: str,
    provider: str,
    request: Any,
    response: Any,
    usage: Any = None,
    duration_s: float | None = None,
    status: str = "success",
    error: Any = None,
) -> None:
    archive = get_active_archive()
    if archive is None:
        return
    archive.record(
        "llm_call",
        {
            "model": model,
            "provider": provider,
            "request": request,
            "response": response,
            "usage": _usage_dict(usage),
            "duration_s": duration_s,
            "status": status,
            "error": error,
        },
    )


def record_experiment(
    *,
    label: str,
    code: str,
    result: Any,
    duration_s: float,
    working_dir: str | Path,
    timeout: int | None,
) -> None:
    archive = get_active_archive()
    if archive is None:
        return
    archive.record(
        "experiment_run",
        {
            "label": label,
            "code": code,
            "duration_s": duration_s,
            "working_dir": str(working_dir),
            "timeout_s": timeout,
            "compute_resources": {
                "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
                "gpu_policy": os.environ.get(
                    "AI_SCIENTIST_GPU_POLICY", "prefer_when_supported"
                ),
                "max_gpus": os.environ.get("AI_SCIENTIST_MAX_GPUS", "2"),
            },
            "result": result,
        },
    )


@contextmanager
def archive_phase(name: str, metadata: Optional[Mapping[str, Any]] = None):
    """Persist phase start/end timing without changing workflow semantics."""
    archive = get_active_archive()
    started = time.perf_counter()
    if archive is not None:
        archive.record("phase_start", {"name": name, "metadata": dict(metadata or {})})
    try:
        yield
    except BaseException as exc:
        if archive is not None:
            archive.record(
                "phase_end",
                {
                    "name": name,
                    "duration_s": time.perf_counter() - started,
                    "status": "error",
                    "exception_type": type(exc).__name__,
                    "exception": str(exc),
                },
            )
        raise
    else:
        if archive is not None:
            archive.record(
                "phase_end",
                {"name": name, "duration_s": time.perf_counter() - started, "status": "success"},
            )
