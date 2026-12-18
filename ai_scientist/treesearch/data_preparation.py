"""Deterministic Stage 1A gate for declared real-data sources.

Stage 1A audits source metadata without assuming that every biological source
is a delimited table.  Tabular sources are scanned in chunks; AnnData sources
are opened in backed mode so their expression matrix is not loaded merely to
build the provenance bundle.  Other formats are accepted as opaque sources
and remain available through their recorded path for a format-specific tool.
"""

from __future__ import annotations

import csv
import json
import os
import re
import math
from pathlib import Path
from typing import Any, Dict, Iterable

from ai_scientist.research_contract import RESEARCH_CONTRACT_KEY


class DataPreparationError(RuntimeError):
    """Raised when declared source data cannot form an auditable bundle."""


def _atomic_json(path: Path, payload: Any) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=True, indent=2, default=str),
        encoding="utf-8",
    )
    os.replace(temporary, path)


def _safe_name(value: str, index: int) -> str:
    normalized = re.sub(r"[^a-z0-9]+", "_", value.lower()).strip("_")
    return normalized or f"source_{index}"


def declared_primary_sources(task_desc: Dict[str, Any]) -> list[Dict[str, str]]:
    """Return machine-readable sources from the binding Research Contract."""
    contract = task_desc.get(RESEARCH_CONTRACT_KEY) or {}
    constraints = contract.get("data_source_constraints") or {}
    entries = constraints.get("primary_data_paths") or []
    sources: list[Dict[str, str]] = []
    used_names: set[str] = set()
    for index, entry in enumerate(entries, start=1):
        if not isinstance(entry, dict):
            raise DataPreparationError(
                f"primary_data_paths[{index - 1}] must be an object"
            )
        missing = [
            field
            for field in ("path", "role")
            if not str(entry.get(field, "")).strip()
        ]
        if missing:
            raise DataPreparationError(
                f"primary_data_paths[{index - 1}] is missing: {', '.join(missing)}"
            )
        name = _safe_name(str(entry.get("name") or entry["role"]), index)
        if name in used_names:
            name = f"{name}_{index}"
        used_names.add(name)
        sources.append(
            {
                "name": name,
                "path": str(Path(str(entry["path"])).expanduser().resolve()),
                "role": str(entry["role"]).strip(),
                "identifier_column": str(entry.get("identifier_column", "")).strip(),
                "declared_identifier_column": str(
                    entry.get("identifier_column", "")
                ).strip(),
            }
        )
    return sources


def _table_separator(path: Path) -> str:
    lower_name = path.name.lower()
    return "\t" if lower_name.endswith((".tsv", ".tsv.gz")) else ","


def _source_format(path: Path) -> str:
    """Return a stable format label without opening large binary sources."""
    lower_name = path.name.lower()
    if lower_name.endswith((".csv", ".csv.gz", ".tsv", ".tsv.gz", ".txt", ".txt.gz")):
        return "delimited_table"
    if lower_name.endswith(".h5ad"):
        return "h5ad"
    if lower_name.endswith((".mtx", ".mtx.gz")):
        return "matrix_market"
    if lower_name.endswith((".h5", ".hdf5", ".hdf", ".loom")):
        return "hdf5"
    if lower_name.endswith((".parquet", ".pq")):
        return "parquet"
    if lower_name.endswith((".feather", ".arrow")):
        return "feather"
    if lower_name.endswith((".xlsx", ".xls")):
        return "excel"
    if lower_name.endswith((".json", ".jsonl", ".ndjson")):
        return "json"
    if lower_name.endswith((".rds", ".rdata", ".rda")):
        return "r_data"
    return "opaque"


def _inspect_delimited_table(
    source: Dict[str, str], chunk_size: int
) -> tuple[Dict[str, Any], set[str]]:
    import pandas as pd

    path = Path(source["path"])
    if not path.is_file():
        raise DataPreparationError(f"declared source does not exist: {path}")
    separator = _table_separator(path)
    try:
        reader = pd.read_csv(path, sep=separator, chunksize=chunk_size, low_memory=False)
        first_chunk = next(reader)
    except StopIteration:
        reader.close()
        raise DataPreparationError(f"declared source is empty: {path}")
    except Exception as exc:
        raise DataPreparationError(f"failed to inspect {path}: {exc}") from exc

    columns = [str(column) for column in first_chunk.columns]
    identifier = source["identifier_column"]
    if identifier not in columns:
        casefold_matches = [
            column for column in columns if column.casefold() == identifier.casefold()
        ]
        if len(casefold_matches) != 1:
            reader.close()
            raise DataPreparationError(
                f"declared identifier_column {identifier!r} is absent or ambiguous "
                f"in {path}; available columns are {columns}"
            )
        identifier = casefold_matches[0]
        source["identifier_column"] = identifier
    if "canonical_patient_id" in columns and identifier != "canonical_patient_id":
        reader.close()
        raise DataPreparationError(
            f"{path} already contains canonical_patient_id alongside declared "
            f"identifier {identifier!r}; normalization would be ambiguous"
        )

    null_counts = {column: 0 for column in columns}
    dtype_observations = {column: set() for column in columns}
    unique_values = {column: set() for column in columns}
    unique_overflow = set()
    numeric_min: Dict[str, float] = {}
    numeric_max: Dict[str, float] = {}
    identifier_values: set[str] = set()
    missing_identifiers = 0
    row_count = 0
    sample_rows: list[Dict[str, Any]] = []

    def consume(chunk: Any) -> None:
        nonlocal row_count, missing_identifiers
        row_count += int(len(chunk))
        for column in columns:
            null_counts[column] += int(chunk[column].isna().sum())
            dtype_observations[column].add(str(chunk[column].dtype))
            if column not in unique_overflow:
                observed = chunk[column].dropna().astype(str).str.strip()
                unique_values[column].update(observed.tolist())
                if len(unique_values[column]) > 1000:
                    unique_overflow.add(column)
                    unique_values[column].clear()
            numeric = pd.to_numeric(chunk[column], errors="coerce").dropna()
            if len(numeric):
                numeric_min[column] = min(numeric_min.get(column, math.inf), float(numeric.min()))
                numeric_max[column] = max(numeric_max.get(column, -math.inf), float(numeric.max()))
        identifier_series = chunk[identifier]
        missing_identifiers += int(identifier_series.isna().sum())
        normalized_ids = identifier_series.dropna().astype(str).str.strip()
        missing_identifiers += int((normalized_ids == "").sum())
        identifier_values.update(value for value in normalized_ids if value)
        if len(sample_rows) < 5:
            remaining = 5 - len(sample_rows)
            sample_rows.extend(
                chunk.head(remaining)
                .where(chunk.head(remaining).notna(), None)
                .to_dict(orient="records")
            )

    try:
        consume(first_chunk)
        for chunk in reader:
            consume(chunk)
    finally:
        reader.close()

    audit = {
        **source,
        "format": "delimited_table",
        "declared_identifier_column": source.get(
            "declared_identifier_column", identifier
        ),
        "resolved_identifier_column": identifier,
        "file_size_bytes": int(path.stat().st_size),
        "modified_time_ns": int(path.stat().st_mtime_ns),
        "row_count": row_count,
        "column_count": len(columns),
        "columns": columns,
        "dtypes": {
            column: sorted(observed) for column, observed in dtype_observations.items()
        },
        "columns_profile": {
            column: {
                "dtype": sorted(dtype_observations[column]),
                "null_count": null_counts[column],
                "null_fraction": null_counts[column] / row_count if row_count else 1.0,
                "unique_count_observed": (
                    None if column in unique_overflow else len(unique_values[column])
                ),
                "unique_values_sample": (
                    [] if column in unique_overflow else sorted(unique_values[column])[:100]
                ),
                "numeric_min": numeric_min.get(column),
                "numeric_max": numeric_max.get(column),
            }
            for column in columns
        },
        "null_counts": null_counts,
        "identifier": {
            "source_column": identifier,
            "canonical_column": "canonical_patient_id",
            "missing_rows": missing_identifiers,
            "unique_nonempty_values": len(identifier_values),
            "repeated_rows": max(0, row_count - missing_identifiers - len(identifier_values)),
        },
        "sample_rows": sample_rows,
    }
    return audit, identifier_values


def _inspect_h5ad(
    source: Dict[str, str], chunk_size: int
) -> tuple[Dict[str, Any], set[str]]:
    """Audit AnnData metadata without loading the expression matrix."""
    try:
        import anndata as ad
        import pandas as pd
    except ImportError as exc:
        raise DataPreparationError("h5ad sources require the anndata package") from exc

    path = Path(source["path"])
    if not path.is_file():
        raise DataPreparationError(f"declared source does not exist: {path}")
    data = None
    try:
        data = ad.read_h5ad(path, backed="r")
        columns = [str(column) for column in data.obs.columns]
        identifier = source.get("identifier_column", "")
        if identifier:
            if identifier not in columns:
                matches = [
                    column for column in columns if column.casefold() == identifier.casefold()
                ]
                if len(matches) != 1:
                    raise DataPreparationError(
                        f"declared identifier_column {identifier!r} is absent or ambiguous "
                        f"in {path}; available obs columns are {columns}"
                    )
                identifier = matches[0]
                source["identifier_column"] = identifier
        elif columns:
            # A source without a declared patient key remains valid, but the
            # bundle records that patient-level joins are unavailable.
            identifier = ""
        obs = data.obs
        columns_profile: Dict[str, Any] = {}
        for column in columns:
            values = obs[column]
            nonmissing = values.dropna().astype("string").str.strip()
            unique = nonmissing[nonmissing != ""].unique().tolist()
            columns_profile[column] = {
                "dtype": [str(values.dtype)],
                "null_count": int(values.isna().sum()),
                "null_fraction": float(values.isna().mean()) if len(values) else 1.0,
                "unique_count_observed": int(len(unique)) if len(unique) <= 1000 else None,
                "unique_values_sample": sorted(str(value) for value in unique[:100])
                if len(unique) <= 1000
                else [],
                "numeric_min": None,
                "numeric_max": None,
            }
        identifier_values: set[str] = set()
        identifier_audit: Dict[str, Any] = {
            "source_column": identifier,
            "canonical_column": "canonical_patient_id",
            "missing_rows": None,
            "unique_nonempty_values": None,
            "repeated_rows": None,
        }
        if identifier:
            values = obs[identifier]
            normalized = values.dropna().astype("string").str.strip()
            identifier_values = {str(value) for value in normalized if str(value)}
            missing = int(values.isna().sum()) + int((normalized == "").sum())
            identifier_audit.update(
                {
                    "missing_rows": missing,
                    "unique_nonempty_values": len(identifier_values),
                    "repeated_rows": max(0, int(data.n_obs) - missing - len(identifier_values)),
                }
            )
        sample_rows = (
            obs.head(5).where(obs.head(5).notna(), None).to_dict(orient="records")
        )
        audit = {
            **source,
            "format": "h5ad",
            "file_size_bytes": int(path.stat().st_size),
            "modified_time_ns": int(path.stat().st_mtime_ns),
            "row_count": int(data.n_obs),
            "feature_count": int(data.n_vars),
            "column_count": len(columns),
            "columns": columns,
            "columns_profile": columns_profile,
            "identifier": identifier_audit,
            "sample_rows": sample_rows,
            "read_strategy": "anndata.read_h5ad(backed='r') for metadata audit",
        }
        return audit, identifier_values
    except DataPreparationError:
        raise
    except Exception as exc:
        raise DataPreparationError(f"failed to inspect h5ad metadata {path}: {exc}") from exc
    finally:
        try:
            if data is not None:
                data.file.close()
        except Exception:
            pass


def _inspect_matrix_or_opaque(
    source: Dict[str, str], chunk_size: int
) -> tuple[Dict[str, Any], set[str]]:
    """Accept non-tabular sources and defer content parsing to a format tool."""
    path = Path(source["path"])
    if not path.is_file():
        raise DataPreparationError(f"declared source does not exist: {path}")
    source_format = _source_format(path)
    audit: Dict[str, Any] = {
        **source,
        "format": source_format,
        "file_size_bytes": int(path.stat().st_size),
        "modified_time_ns": int(path.stat().st_mtime_ns),
        "row_count": None,
        "column_count": None,
        "columns": [],
        "columns_profile": {},
        "identifier": {
            "source_column": source.get("identifier_column", ""),
            "canonical_column": "canonical_patient_id",
            "missing_rows": None,
            "unique_nonempty_values": None,
            "repeated_rows": None,
        },
        "sample_rows": [],
        "read_strategy": "format-specific adapter required",
        "content_audit_status": "deferred",
    }
    # Matrix Market headers provide dimensions without reading the matrix body.
    if source_format == "matrix_market":
        try:
            from scipy.io import mminfo

            rows, columns, entries = mminfo(str(path))
            audit.update(
                {
                    "row_count": int(rows),
                    "column_count": int(columns),
                    "matrix_nonzero_entries": int(entries),
                    "read_strategy": "scipy.io.mminfo (header only)",
                }
            )
        except Exception as exc:
            audit["content_audit_error"] = str(exc)
    return audit, set()


def _inspect_source(
    source: Dict[str, str], chunk_size: int
) -> tuple[Dict[str, Any], set[str]]:
    path = Path(source["path"])
    source_format = _source_format(path)
    if source_format == "delimited_table":
        return _inspect_delimited_table(source, chunk_size)
    if source_format == "h5ad":
        return _inspect_h5ad(source, chunk_size)
    return _inspect_matrix_or_opaque(source, chunk_size)


def _join_audit(
    audits: Iterable[Dict[str, Any]], identifiers: Dict[str, set[str]]
) -> list[Dict[str, Any]]:
    audits = list(audits)
    rows: list[Dict[str, Any]] = []
    for left_index, left in enumerate(audits):
        for right in audits[left_index + 1 :]:
            left_ids = identifiers[left["name"]]
            right_ids = identifiers[right["name"]]
            overlap = left_ids & right_ids
            rows.append(
                {
                    "left_source": left["name"],
                    "right_source": right["name"],
                    "left_unique_ids": len(left_ids),
                    "right_unique_ids": len(right_ids),
                    "overlap_ids": len(overlap),
                    "left_coverage": len(overlap) / len(left_ids) if left_ids else 0.0,
                    "right_coverage": len(overlap) / len(right_ids) if right_ids else 0.0,
                }
            )
    return rows


def _assert_connected_sources(
    sources: list[Dict[str, str]], join_rows: list[Dict[str, Any]]
) -> None:
    if len(sources) < 2:
        return
    adjacency = {source["name"]: set() for source in sources}
    for row in join_rows:
        if row["overlap_ids"] > 0:
            adjacency[row["left_source"]].add(row["right_source"])
            adjacency[row["right_source"]].add(row["left_source"])
    visited: set[str] = set()
    pending = [sources[0]["name"]]
    while pending:
        current = pending.pop()
        if current in visited:
            continue
        visited.add(current)
        pending.extend(adjacency[current] - visited)
    missing = sorted(set(adjacency) - visited)
    if missing:
        raise DataPreparationError(
            "declared sources do not form a connected identifier-overlap graph; "
            f"disconnected sources: {', '.join(missing)}"
        )


_ANALYSIS_SCAFFOLD = '''"""Generated Stage 1B analysis helpers.

This module deliberately contains only lossless joins and audit helpers. It
does not choose features, thresholds, models, or outcomes for the researcher.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable

import pandas as pd

BUNDLE_DIR = Path(__file__).resolve().parent


def normalize_patient_id(frame: pd.DataFrame, column: str = "canonical_patient_id") -> pd.DataFrame:
    if column not in frame.columns:
        raise KeyError(f"missing canonical patient identifier: {column}")
    result = frame.copy()
    result[column] = result[column].astype("string").str.strip()
    if result[column].isna().any() or (result[column] == "").any():
        raise ValueError("patient identifiers contain missing or empty values")
    return result


def join_cell_table_to_patient(
    cells: pd.DataFrame,
    patients: pd.DataFrame,
    *,
    patient_column: str = "canonical_patient_id",
    columns: Iterable[str] | None = None,
    require_complete: bool = False,
) -> tuple[pd.DataFrame, dict]:
    """Perform an audited many-cells-to-one-patient left join.

    The patient table must have one row per canonical patient. The function
    never fabricates rows or silently resolves duplicate identifiers.
    """
    left = normalize_patient_id(cells, patient_column)
    right = normalize_patient_id(patients, patient_column)
    if right[patient_column].duplicated().any():
        raise ValueError("patient table is not unique at canonical_patient_id")
    if columns is not None:
        requested = [patient_column, *columns]
        missing = [column for column in requested if column not in right.columns]
        if missing:
            raise KeyError(f"patient table missing requested columns: {missing}")
        right = right[requested]
    before = len(left)
    merged = left.merge(right, on=patient_column, how="left", validate="many_to_one", indicator=True)
    unmatched = int((merged["_merge"] == "left_only").sum())
    merged = merged.drop(columns=["_merge"])
    if require_complete and unmatched:
        raise ValueError(f"{unmatched} cell rows have no patient-level match")
    audit = {
        "left_rows": before,
        "output_rows": len(merged),
        "unmatched_left_rows": unmatched,
        "matched_fraction": (before - unmatched) / before if before else 0.0,
        "relationship": "many_cells_to_one_patient",
    }
    return merged, audit


def patient_level_counts(frame: pd.DataFrame, *, patient_column: str = "canonical_patient_id") -> pd.DataFrame:
    frame = normalize_patient_id(frame, patient_column)
    return frame.groupby(patient_column, dropna=False).size().rename("n_rows").reset_index()


def save_analysis_audit(path: str | Path, payload: dict) -> None:
    Path(path).write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
'''


def _find_column(audit: Dict[str, Any], patterns: Iterable[str]) -> str | None:
    columns = audit.get("columns", [])
    lowered = {str(column).casefold(): str(column) for column in columns}
    for pattern in patterns:
        for lowered_name, original in lowered.items():
            if pattern in lowered_name:
                return original
    return None


def _read_selected(path: Path, usecols: list[str], chunk_size: int):
    import pandas as pd

    separator = _table_separator(path)
    return pd.read_csv(path, sep=separator, usecols=usecols, chunksize=chunk_size, low_memory=False)


def _feasibility_report(
    audits: list[Dict[str, Any]],
    sources: list[Dict[str, str]],
    task_desc: Dict[str, Any],
    *,
    chunk_size: int,
) -> Dict[str, Any]:
    """Describe observable cohort feasibility without changing the estimand."""
    import pandas as pd

    source_reports: list[Dict[str, Any]] = []
    event_candidates = ("event", "status", "recurrence", "outcome", "death")
    time_candidates = ("months", "followup", "follow_up", "survival", "time", "rfs")
    group_candidates = ("mpr", "group", "condition", "disease", "response", "status")
    clone_candidates = ("clonotype", "clone", "tcr", "cdr3")
    for audit, source in zip(audits, sources):
        report: Dict[str, Any] = {
            "name": audit["name"],
            "role": audit["role"],
            "format": audit.get("format", "opaque"),
            "row_count": audit["row_count"],
            "unique_patient_ids": audit["identifier"]["unique_nonempty_values"],
            "candidate_columns": {
                "event": _find_column(audit, event_candidates),
                "time": _find_column(audit, time_candidates),
                "group": _find_column(audit, group_candidates),
                "clone": _find_column(audit, clone_candidates),
            },
            "numeric_covariate_variance": {},
        }
        # Metadata-only and opaque formats are already audited by their
        # format-specific inspector.  Do not force them through a CSV reader.
        if audit.get("format") != "delimited_table":
            report["feature_count"] = audit.get("feature_count")
            report["read_strategy"] = audit.get("read_strategy")
            report["event_summary"] = audit.get("observed_event_and_group_counts", {})
            source_reports.append(report)
            continue
        path = Path(source["path"])
        numeric_columns = [
            column
            for column, profile in audit.get("columns_profile", {}).items()
            if profile.get("numeric_min") is not None and column != audit.get("identifier_column")
        ][:40]
        if numeric_columns and audit["row_count"] <= 2_000_000:
            try:
                moments = {
                    column: {"n": 0, "sum": 0.0, "sum_sq": 0.0, "unique": set(), "unique_overflow": False}
                    for column in numeric_columns
                }
                for chunk in _read_selected(path, numeric_columns, chunk_size):
                    for column in numeric_columns:
                        observed = pd.to_numeric(chunk[column], errors="coerce").dropna()
                        state = moments[column]
                        state["n"] += int(len(observed))
                        state["sum"] += float(observed.sum())
                        state["sum_sq"] += float((observed * observed).sum())
                        if not state["unique_overflow"]:
                            state["unique"].update(observed.unique().tolist())
                            if len(state["unique"]) > 1000:
                                state["unique"].clear()
                                state["unique_overflow"] = True
                for column, state in moments.items():
                    if state["n"]:
                        variance = 0.0
                        if state["n"] > 1:
                            variance = max(
                                0.0,
                                (state["sum_sq"] - state["sum"] ** 2 / state["n"])
                                / (state["n"] - 1),
                            )
                        report["numeric_covariate_variance"][column] = {
                            "n": state["n"],
                            "variance": variance,
                            "unique": None if state["unique_overflow"] else len(state["unique"]),
                        }
            except Exception as exc:
                report["numeric_covariate_variance_error"] = str(exc)

        role_lower = audit["role"].casefold()
        if report["candidate_columns"]["event"]:
            event_column = report["candidate_columns"]["event"]
            id_column = audit["identifier_column"]
            try:
                event_values = []
                group_column = report["candidate_columns"]["group"]
                selected_columns = [id_column, event_column] + ([group_column] if group_column else [])
                event_rows = []
                for chunk in _read_selected(path, selected_columns, chunk_size):
                    event_values.extend(chunk[event_column].tolist())
                    if group_column:
                        event_rows.append(chunk[selected_columns])
                numeric = pd.to_numeric(pd.Series(event_values), errors="coerce")
                report["event_summary"] = {
                    "column": event_column,
                    "nonmissing": int(numeric.notna().sum()),
                    "positive_events": int((numeric > 0).sum()),
                    "unique_values": sorted({str(value) for value in pd.Series(event_values).dropna().unique()})[:30],
                }
                if event_rows and group_column:
                    event_frame = pd.concat(event_rows, ignore_index=True)
                    conflicts = int(
                        (
                            event_frame.groupby(id_column, dropna=False)[[event_column, group_column]]
                            .nunique(dropna=False)
                            .max(axis=1)
                            > 1
                        ).sum()
                    )
                    patient_frame = event_frame.drop_duplicates(id_column, keep="first").copy()
                    patient_frame["__event_numeric"] = pd.to_numeric(
                        patient_frame[event_column], errors="coerce"
                    )
                    report["event_summary"]["by_group"] = {
                        str(group): {
                            "patients": int(len(group_frame)),
                            "positive_events": int((group_frame["__event_numeric"] > 0).sum()),
                        }
                        for group, group_frame in patient_frame.groupby(group_column, dropna=False)
                    }
                    report["event_summary"]["patient_value_conflicts"] = conflicts
            except Exception as exc:
                report["event_summary_error"] = str(exc)
        if report["candidate_columns"]["group"]:
            group_column = report["candidate_columns"]["group"]
            try:
                counts: Dict[str, int] = {}
                patients_by_group: Dict[str, set[str]] = {}
                id_column = audit["identifier_column"]
                for chunk in _read_selected(path, [id_column, group_column], chunk_size):
                    for value, count in chunk[group_column].astype("string").fillna("<NA>").value_counts().items():
                        counts[str(value)] = counts.get(str(value), 0) + int(count)
                    normalized_groups = chunk[group_column].astype("string").fillna("<NA>")
                    normalized_ids = chunk[id_column].astype("string").str.strip()
                    for group, patient_ids in normalized_ids.groupby(normalized_groups):
                        patients_by_group.setdefault(str(group), set()).update(patient_ids)
                report["group_counts"] = {
                    key: {
                        "rows": counts[key],
                        "unique_patients": len(patients_by_group.get(key, set())),
                    }
                    for key in sorted(counts)
                }
            except Exception as exc:
                report["group_counts_error"] = str(exc)
        if report["candidate_columns"]["clone"] and (
            audit["identifier"]["repeated_rows"] > 0 or "cell-level" in role_lower
        ):
            clone_column = report["candidate_columns"]["clone"]
            if clone_column:
                try:
                    id_column = audit["identifier_column"]
                    n_rows = n_with_clone = 0
                    patients_with_clone: set[str] = set()
                    for chunk in _read_selected(path, [id_column, clone_column], chunk_size):
                        n_rows += len(chunk)
                        valid = chunk[clone_column].notna() & (chunk[clone_column].astype("string").str.strip() != "")
                        n_with_clone += int(valid.sum())
                        patients_with_clone.update(chunk.loc[valid, id_column].astype("string").str.strip())
                    report["tcr_coverage"] = {
                        "clone_column": clone_column,
                        "rows": n_rows,
                        "rows_with_clone": n_with_clone,
                        "row_fraction_with_clone": n_with_clone / n_rows if n_rows else 0.0,
                        "patients_with_clone": len(patients_with_clone),
                        "patient_fraction_with_clone": len(patients_with_clone) / audit["identifier"]["unique_nonempty_values"] if audit["identifier"]["unique_nonempty_values"] else 0.0,
                    }
                except Exception as exc:
                    report["tcr_coverage_error"] = str(exc)
        source_reports.append(report)

    contract = task_desc.get(RESEARCH_CONTRACT_KEY) or {}
    checks = contract.get("data_feasibility_checks") or []
    return {
        "version": "1.0",
        "status": "ready",
        "purpose": "observational feasibility only; no result-dependent filtering or model optimization",
        "source_reports": source_reports,
        "contract_checks_declared": [
            {"check": item.get("check"), "minimum_requirement": item.get("minimum_requirement"), "failure_response": item.get("failure_response")}
            for item in checks if isinstance(item, dict)
        ],
        "interpretation": "Candidate columns and counts are evidence for Stage 1B design. They do not silently redefine cohort inclusion or the primary estimand.",
    }


def prepare_data_bundle(
    task_desc: Dict[str, Any], output_dir: Path, *, chunk_size: int = 100_000
) -> Dict[str, Any] | None:
    """Build and validate a frozen canonical-data view for Stage 1B."""
    sources = declared_primary_sources(task_desc)
    if not sources:
        return None

    output_dir = Path(output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    audits: list[Dict[str, Any]] = []
    identifiers: Dict[str, set[str]] = {}
    for source in sources:
        audit, source_identifiers = _inspect_source(source, int(chunk_size))
        audits.append(audit)
        identifiers[source["name"]] = source_identifiers

    join_rows = _join_audit(audits, identifiers)
    _assert_connected_sources(sources, join_rows)
    source_contracts = [
        {
            "name": audit["name"],
            "path": audit["path"],
            "role": audit["role"],
            "format": audit.get("format", "opaque"),
            "identifier_column": audit["identifier_column"],
            "declared_identifier_column": audit.get(
                "declared_identifier_column", audit["identifier_column"]
            ),
            "resolved_identifier_column": audit.get(
                "resolved_identifier_column", audit["identifier_column"]
            ),
            "canonical_identifier_column": "canonical_patient_id",
            "row_count": audit["row_count"],
            "feature_count": audit.get("feature_count"),
            "file_size_bytes": audit["file_size_bytes"],
            "modified_time_ns": audit["modified_time_ns"],
            "read_strategy": audit.get("read_strategy"),
        }
        for audit in audits
    ]
    data_contract = {
        "version": "1.1",
        "status": "ready",
        "transformation_scope": (
            "lossless column aliasing and whitespace normalization of declared "
            "patient identifiers only; no outcome-dependent transformation"
        ),
        "canonical_identifier_column": "canonical_patient_id",
        "sources": source_contracts,
    }
    attrition_audit = {
        "source_identifier_missingness": [
            {
                "source": audit["name"],
                "rows": audit["row_count"],
                "missing_identifier_rows": audit["identifier"]["missing_rows"],
                "unique_nonempty_identifiers": audit["identifier"][
                    "unique_nonempty_values"
                ],
            }
            for audit in audits
        ],
        "pairwise_identifier_attrition": [
            {
                **row,
                "left_ids_without_match": row["left_unique_ids"] - row["overlap_ids"],
                "right_ids_without_match": row["right_unique_ids"] - row["overlap_ids"],
            }
            for row in join_rows
        ],
    }
    _atomic_json(output_dir / "schema_audit.json", {"sources": audits})
    schema_profile = {
        "version": "1.0",
        "sources": {
            audit["name"]: {
                "role": audit["role"],
                "path": audit["path"],
                "format": audit.get("format", "opaque"),
                "row_count": audit["row_count"],
                "column_count": audit["column_count"],
                "feature_count": audit.get("feature_count"),
                "columns": audit.get("columns_profile", {}),
            }
            for audit in audits
        },
        "identifier_rule": {
            "canonical_column": "canonical_patient_id",
            "normalization": "astype string then strip surrounding whitespace",
            "missing_values": "reject",
        },
    }
    categorical_encodings = {"version": "1.0", "encoding": "category_ordered_by_unicode", "sources": {}}
    for audit in audits:
        categorical_encodings["sources"][audit["name"]] = {}
        for column, profile in audit.get("columns_profile", {}).items():
            values = profile.get("unique_values_sample", [])
            if values and profile.get("unique_count_observed") is not None and len(values) <= 100:
                categorical_encodings["sources"][audit["name"]][column] = {
                    "categories": values,
                    "codes": {value: index for index, value in enumerate(values)},
                    "applied": False,
                }
    join_contract = {
        "version": "1.0",
        "canonical_key": "canonical_patient_id",
        "normalization": "case-preserving string trim; no fuzzy matching",
        "allowed_relationships": ["many_cells_to_one_patient", "one_patient_to_one_patient"],
        "sources": [
            {
                "name": source["name"],
                "role": source["role"],
                "source_key": source["identifier_column"],
                "canonical_key": "canonical_patient_id",
                "duplicate_key_policy": "reject for patient-level tables; preserve for cell-level tables",
            }
            for source in sources
        ],
        "pairwise_overlap": join_rows,
        "helper": "analysis_scaffold.join_cell_table_to_patient",
    }
    feasibility = _feasibility_report(
        audits, sources, task_desc, chunk_size=int(chunk_size)
    )
    _atomic_json(output_dir / "schema_profile.json", schema_profile)
    _atomic_json(output_dir / "categorical_encodings.json", categorical_encodings)
    _atomic_json(output_dir / "join_contract.json", join_contract)
    _atomic_json(output_dir / "cohort_feasibility.json", feasibility)
    _atomic_json(output_dir / "data_contract.json", data_contract)
    _atomic_json(output_dir / "attrition_audit.json", attrition_audit)
    with (output_dir / "join_audit.csv").open("w", encoding="utf-8", newline="") as handle:
        fieldnames = [
            "left_source",
            "right_source",
            "left_unique_ids",
            "right_unique_ids",
            "overlap_ids",
            "left_coverage",
            "right_coverage",
        ]
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(join_rows)
    source_names = [source["name"] for source in sources]
    all_identifiers = sorted(set().union(*identifiers.values()))
    with (output_dir / "identifier_membership.csv").open(
        "w", encoding="utf-8", newline=""
    ) as handle:
        writer = csv.DictWriter(
            handle, fieldnames=["canonical_patient_id", *source_names]
        )
        writer.writeheader()
        for identifier in all_identifiers:
            writer.writerow(
                {
                    "canonical_patient_id": identifier,
                    **{
                        name: int(identifier in identifiers[name])
                        for name in source_names
                    },
                }
            )
    (output_dir / "analysis_scaffold.py").write_text(_ANALYSIS_SCAFFOLD, encoding="utf-8")

    # Register Stage 1A sources before building the provenance manifest so the
    # catalog itself can be listed as a measured preparation artifact.
    from ai_scientist.analysis_runtime import register_stage_artifacts

    source_entries = {}
    for source in source_contracts:
        fmt = source.get("format", "opaque")
        logical = "primary_anndata" if fmt == "h5ad" else "primary_data"
        source_entries[logical] = {
            "path": source["path"],
            "format": fmt,
            "producer": "Stage1A",
            "source_name": source["name"],
            "backed": fmt == "h5ad",
        }
        source_entries[source["name"]] = dict(source_entries[logical])
    register_stage_artifacts(output_dir / "artifact_catalog.json", source_entries)

    artifact_names = (
        "schema_audit.json",
        "data_contract.json",
        "attrition_audit.json",
        "join_audit.csv",
        "identifier_membership.csv",
        "schema_profile.json",
        "categorical_encodings.json",
        "join_contract.json",
        "cohort_feasibility.json",
        "analysis_scaffold.py",
        "artifact_catalog.json",
    )
    provenance = {
        "version": "1.1",
        "status": "ready",
        "bundle_dir": str(output_dir),
        "source_files": [
            {
                "name": source["name"],
                "path": source["path"],
                "format": source.get("format", "opaque"),
                "file_size_bytes": source["file_size_bytes"],
                "modified_time_ns": source["modified_time_ns"],
            }
            for source in source_contracts
        ],
        "artifacts": [
            {"name": name, "size_bytes": (output_dir / name).stat().st_size}
            for name in artifact_names
        ],
    }
    _atomic_json(output_dir / "provenance_manifest.json", provenance)
    return provenance
