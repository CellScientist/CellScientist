"""Read-only dataset facts and one reusable semantic Data Card."""

from __future__ import annotations

import copy
import hashlib
import json
import os
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

from ai_scientist.research_contract import topic_local_data_paths


DATASET_FACTS_SCHEMA_VERSION = 2
DATASET_CARD_SCHEMA_VERSION = 2
_LOW_CARDINALITY_LIMIT = 50
_UNIQUE_TRACK_LIMIT = 256
_VALUE_COUNT_BUDGET = 800


def _atomic_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=True, indent=2, default=str),
        encoding="utf-8",
    )
    os.replace(temporary, path)


def _separator(path: Path) -> str:
    return "\t" if path.name.lower().endswith((".tsv", ".tsv.gz")) else ","


def _format_label(path: Path) -> str:
    lower = path.name.lower()
    if lower.endswith((".csv", ".csv.gz", ".tsv", ".tsv.gz", ".txt", ".txt.gz")):
        return "delimited_table"
    if lower.endswith(".h5ad"):
        return "h5ad"
    if lower.endswith((".mtx", ".mtx.gz")):
        return "matrix_market"
    if lower.endswith((".h5", ".hdf5", ".hdf")):
        return "hdf5"
    if lower.endswith((".xlsx", ".xls")):
        return "excel"
    if lower.endswith((".parquet", ".pq")):
        return "parquet"
    if lower.endswith((".rds", ".rdata", ".rda")):
        return "r_data"
    return "opaque"


def _bounded_value_counts(series: Any, limit: int = _LOW_CARDINALITY_LIMIT) -> dict[str, int]:
    values = series.dropna().astype("string").str.strip()
    values = values[values != ""]
    counts = values.value_counts(dropna=False).head(limit)
    return {str(key): int(value) for key, value in counts.items()}


def _numeric_summary(series: Any) -> dict[str, float] | None:
    import pandas as pd

    if not pd.api.types.is_numeric_dtype(series.dtype):
        return None
    values = pd.to_numeric(series, errors="coerce").dropna()
    if values.empty:
        return None
    return {
        "minimum": float(values.min()),
        "maximum": float(values.max()),
        "mean": float(values.mean()),
    }


def _profile_series(column: str, series: Any, *, namespace: str) -> dict[str, Any]:
    missing = int(series.isna().sum())
    nonmissing = series.dropna()
    unique = int(nonmissing.nunique(dropna=True))
    profile: dict[str, Any] = {
        "column": str(column),
        "namespace": namespace,
        "dtype": str(series.dtype),
        "nonmissing_count": int(len(series) - missing),
        "missing_count": missing,
        "unique_nonmissing_count": unique,
        "unique_count_truncated": False,
    }
    if unique <= _LOW_CARDINALITY_LIMIT:
        profile["value_counts"] = _bounded_value_counts(series)
    numeric = _numeric_summary(series)
    if numeric is not None:
        profile["numeric_summary"] = numeric
    return profile


def _apply_value_count_budget(
    profiles: list[dict[str, Any]], limit: int = _VALUE_COUNT_BUDGET
) -> None:
    """Keep all column metadata while bounding categorical values sent to the LLM."""
    remaining = max(0, int(limit))
    for profile in profiles:
        counts = profile.get("value_counts")
        if not isinstance(counts, dict):
            continue
        if remaining <= 0:
            profile.pop("value_counts", None)
            profile["value_counts_omitted_by_budget"] = True
            continue
        if len(counts) > remaining:
            profile["value_counts"] = dict(list(counts.items())[:remaining])
            profile["value_counts_truncated_by_budget"] = True
        remaining -= min(len(counts), remaining)


def _inspect_non_tabular(path: Path, source_format: str) -> dict[str, Any]:
    """Return factual metadata without coercing an unknown binary source."""
    result: dict[str, Any] = {
        "format": source_format,
        "row_count": None,
        "column_count": None,
        "columns": [],
        "column_profiles": [],
        "read_strategy": "format-specific adapter required",
    }
    if source_format == "matrix_market":
        try:
            from scipy.io import mminfo

            rows, columns, entries = mminfo(str(path))
            result.update(
                {
                    "row_count": int(rows),
                    "column_count": int(columns),
                    "matrix_nonzero_entries": int(entries),
                    "read_strategy": "scipy.io.mminfo (header only)",
                }
            )
        except Exception as exc:
            result["inspection_note"] = f"Matrix Market header unavailable: {exc}"
    elif source_format == "hdf5":
        try:
            import h5py

            with h5py.File(path, "r") as handle:
                result["root_keys"] = sorted(str(key) for key in handle.keys())
                result["read_strategy"] = "h5py metadata/key inspection"
        except Exception as exc:
            result["inspection_note"] = f"HDF5 metadata unavailable: {exc}"
    return result


def _new_column_state() -> dict[str, Any]:
    return {
        "missing": 0,
        "nonmissing": 0,
        "dtypes": set(),
        "unique_values": set(),
        "unique_overflow": False,
        "counts": Counter(),
        "numeric_count": 0,
        "numeric_sum": 0.0,
        "numeric_min": None,
        "numeric_max": None,
    }


def _update_column_state(state: dict[str, Any], series: Any) -> None:
    import pandas as pd

    state["dtypes"].add(str(series.dtype))
    missing = int(series.isna().sum())
    state["missing"] += missing
    state["nonmissing"] += int(len(series) - missing)

    if not state["unique_overflow"]:
        values = series.dropna().astype("string").str.strip()
        values = values[values != ""]
        text_values = [str(value) for value in values]
        state["unique_values"].update(text_values)
        state["counts"].update(text_values)
        if len(state["unique_values"]) > _UNIQUE_TRACK_LIMIT:
            state["unique_overflow"] = True
            state["unique_values"].clear()
            state["counts"].clear()

    if pd.api.types.is_numeric_dtype(series.dtype):
        numeric = pd.to_numeric(series, errors="coerce").dropna()
        if not numeric.empty:
            current_min = float(numeric.min())
            current_max = float(numeric.max())
            state["numeric_min"] = (
                current_min
                if state["numeric_min"] is None
                else min(state["numeric_min"], current_min)
            )
            state["numeric_max"] = (
                current_max
                if state["numeric_max"] is None
                else max(state["numeric_max"], current_max)
            )
            state["numeric_sum"] += float(numeric.sum())
            state["numeric_count"] += int(len(numeric))


def _finalize_column_state(
    column: str, state: Mapping[str, Any], *, namespace: str
) -> dict[str, Any]:
    overflow = bool(state["unique_overflow"])
    unique = None if overflow else len(state["unique_values"])
    profile: dict[str, Any] = {
        "column": column,
        "namespace": namespace,
        "dtype": " | ".join(sorted(state["dtypes"])),
        "nonmissing_count": int(state["nonmissing"]),
        "missing_count": int(state["missing"]),
        "unique_nonmissing_count": unique,
        "unique_nonmissing_count_at_least": (
            _UNIQUE_TRACK_LIMIT + 1 if overflow else unique
        ),
        "unique_count_truncated": overflow,
    }
    if not overflow and unique is not None and unique <= _LOW_CARDINALITY_LIMIT:
        ordered = sorted(state["counts"].items(), key=lambda item: (-item[1], item[0]))
        profile["value_counts"] = {
            str(value): int(count) for value, count in ordered[:_LOW_CARDINALITY_LIMIT]
        }
    if state["numeric_count"]:
        profile["numeric_summary"] = {
            "minimum": float(state["numeric_min"]),
            "maximum": float(state["numeric_max"]),
            "mean": float(state["numeric_sum"] / state["numeric_count"]),
        }
    return profile


def _inspect_delimited(path: Path, *, chunk_size: int) -> dict[str, Any]:
    import pandas as pd

    separator = _separator(path)
    try:
        header = pd.read_csv(path, sep=separator, nrows=0)
    except Exception as exc:
        raise RuntimeError(f"failed to read table header: {exc}") from exc
    columns = [str(column) for column in header.columns]
    if not columns:
        raise RuntimeError("table has no columns")

    states = {column: _new_column_state() for column in columns}
    row_count = 0
    try:
        reader = pd.read_csv(
            path,
            sep=separator,
            chunksize=max(1, int(chunk_size)),
            low_memory=False,
        )
        for chunk in reader:
            row_count += int(len(chunk))
            for column in columns:
                _update_column_state(states[column], chunk[column])
    except Exception as exc:
        raise RuntimeError(f"failed while scanning table: {exc}") from exc

    profiles = [
        _finalize_column_state(column, states[column], namespace="table")
        for column in columns
    ]
    _apply_value_count_budget(profiles)
    return {
        "format": "delimited_table",
        "row_count": row_count,
        "column_count": len(columns),
        "columns": columns,
        "column_profiles": profiles,
        "read_strategy": "pandas chunked full-column metadata scan",
    }


def _inspect_h5ad(path: Path) -> dict[str, Any]:
    data = None
    try:
        import anndata as ad
    except ImportError as exc:
        raise RuntimeError("anndata is required to inspect h5ad metadata") from exc

    try:
        data = ad.read_h5ad(path, backed="r")
        obs_columns = [str(column) for column in data.obs.columns]
        var_columns = [str(column) for column in data.var.columns]
        obs_profiles = [
            _profile_series(column, data.obs[column], namespace="obs")
            for column in obs_columns
        ]
        var_profiles = [
            _profile_series(column, data.var[column], namespace="var")
            for column in var_columns
        ]
        _apply_value_count_budget(obs_profiles)
        _apply_value_count_budget(var_profiles)

        raw_shape = None
        if data.raw is not None:
            raw_shape = [int(data.raw.n_obs), int(data.raw.n_vars)]
        obsm = {}
        for key in sorted(str(key) for key in data.obsm.keys() if key is not None):
            value = data.obsm[key]
            shape = getattr(value, "shape", None)
            obsm[key] = [int(part) for part in shape] if shape is not None else None
        return {
            "format": "h5ad",
            "row_count": int(data.n_obs),
            "feature_count": int(data.n_vars),
            "column_count": len(obs_columns),
            "columns": obs_columns,
            "column_profiles": obs_profiles,
            "var_columns": var_columns,
            "var_column_profiles": var_profiles,
            "matrix": {
                "shape": [int(data.n_obs), int(data.n_vars)],
                "x_storage": type(data.X).__name__,
                "raw_shape": raw_shape,
                "layers": sorted(
                    str(key) for key in data.layers.keys() if key is not None
                ),
                "obsm": obsm,
            },
            "read_strategy": "anndata backed metadata and annotation scan",
        }
    except Exception as exc:
        raise RuntimeError(f"failed to inspect h5ad metadata: {exc}") from exc
    finally:
        try:
            if data is not None:
                data.file.close()
        except Exception:
            pass


def compile_precontract_feasibility(
    workshop_description: str,
    output_path: str | Path | None,
    *,
    chunk_size: int = 100_000,
) -> dict[str, Any]:
    """Inspect every available metadata column once without assigning semantics."""
    paths = sorted(topic_local_data_paths(workshop_description))
    sources: list[dict[str, Any]] = []
    for raw_path in paths:
        path = Path(raw_path).expanduser().resolve()
        source: dict[str, Any] = {"path": str(path)}
        if not path.is_file():
            source.update({"status": "unavailable", "error": "path is not a readable file"})
            sources.append(source)
            continue
        stat = path.stat()
        source.update(
            {
                "file_size_bytes": int(stat.st_size),
                "modified_time_ns": int(stat.st_mtime_ns),
            }
        )
        try:
            source_format = _format_label(path)
            if source_format == "h5ad":
                inspection = _inspect_h5ad(path)
            elif source_format == "delimited_table":
                inspection = _inspect_delimited(path, chunk_size=chunk_size)
            else:
                inspection = _inspect_non_tabular(path, source_format)
            source.update({"status": "ready", **inspection})
        except Exception as exc:
            source.update({"status": "inspection_failed", "error": str(exc)})
        sources.append(source)

    failed = [source for source in sources if source.get("status") != "ready"]
    payload = {
        "schema_version": DATASET_FACTS_SCHEMA_VERSION,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "status": (
            "no_local_data_declared"
            if not paths
            else "partial"
            if failed and len(failed) < len(sources)
            else "failed"
            if failed
            else "ready"
        ),
        "purpose": (
            "Dataset facts collected before candidate generation. Every available "
            "metadata column is profiled without assigning a scientific meaning."
        ),
        "topic_paths": paths,
        "sources": sources,
    }
    if output_path is not None:
        _atomic_json(Path(output_path).resolve(), payload)
    return payload


def _column_reference_schema(*, include_source: bool = False) -> dict[str, Any]:
    properties: dict[str, Any] = {
        "namespace": {"type": "string", "enum": ["table", "obs", "var"]},
        "column": {"type": "string", "minLength": 1},
    }
    if include_source:
        properties = {"source_path": {"type": "string", "minLength": 1}, **properties}
    return {
        "type": "object",
        "properties": properties,
        "required": list(properties),
        "additionalProperties": False,
    }


def dataset_card_schema() -> dict[str, Any]:
    reference = _column_reference_schema()
    return {
        "type": "object",
        "properties": {
            "dataset_summary": {"type": "string", "minLength": 1},
            "sources": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "source_path": {"type": "string", "minLength": 1},
                        "description": {"type": "string", "minLength": 1},
                        "observation_unit": {"type": "string", "minLength": 1},
                        "column_roles": {
                            "type": "array",
                            "items": {
                                "type": "object",
                                "properties": {
                                    **reference["properties"],
                                    "role": {"type": "string", "minLength": 1},
                                    "evidence": {"type": "string", "minLength": 1},
                                },
                                "required": ["namespace", "column", "role", "evidence"],
                                "additionalProperties": False,
                            },
                        },
                        "unit_hierarchy": {
                            "type": "array",
                            "items": {
                                "type": "object",
                                "properties": {
                                    **reference["properties"],
                                    "level": {"type": "string", "minLength": 1},
                                    "evidence": {"type": "string", "minLength": 1},
                                },
                                "required": ["namespace", "column", "level", "evidence"],
                                "additionalProperties": False,
                            },
                        },
                        "relationships": {
                            "type": "array",
                            "items": {
                                "type": "object",
                                "properties": {
                                    "description": {"type": "string", "minLength": 1},
                                    "columns": {"type": "array", "items": reference},
                                },
                                "required": ["description", "columns"],
                                "additionalProperties": False,
                            },
                        },
                        "matrix_interpretation": {
                            "type": "object",
                            "properties": {
                                "observations": {"type": "string"},
                                "features": {"type": "string"},
                                "values": {"type": "string"},
                                "available_representations": {
                                    "type": "array",
                                    "items": {"type": "string"},
                                },
                            },
                            "required": [
                                "observations", "features", "values",
                                "available_representations",
                            ],
                            "additionalProperties": False,
                        },
                    },
                    "required": [
                        "source_path", "description", "observation_unit",
                        "column_roles", "unit_hierarchy", "relationships",
                        "matrix_interpretation",
                    ],
                    "additionalProperties": False,
                },
            },
            "cross_source_relationships": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "description": {"type": "string", "minLength": 1},
                        "references": {
                            "type": "array",
                            "items": _column_reference_schema(include_source=True),
                        },
                    },
                    "required": ["description", "references"],
                    "additionalProperties": False,
                },
            },
        },
        "required": [
            "dataset_summary", "sources", "cross_source_relationships",
        ],
        "additionalProperties": False,
    }


def _source_columns(source: Mapping[str, Any]) -> dict[str, set[str]]:
    source_format = source.get("format")
    if source_format == "h5ad":
        return {
            "obs": {str(value) for value in source.get("columns", [])},
            "var": {str(value) for value in source.get("var_columns", [])},
            "table": set(),
        }
    return {
        "table": {str(value) for value in source.get("columns", [])},
        "obs": set(),
        "var": set(),
    }


def validate_dataset_card_columns(
    card: Mapping[str, Any], facts: Mapping[str, Any]
) -> dict[str, Any]:
    """Validate structure and exact column existence without judging semantics."""
    from jsonschema import Draft7Validator

    content = {
        key: copy.deepcopy(card[key])
        for key in dataset_card_schema()["required"]
        if key in card
    }
    structural_errors = sorted(
        Draft7Validator(dataset_card_schema()).iter_errors(content),
        key=lambda error: list(error.absolute_path),
    )
    if structural_errors:
        details = "; ".join(error.message for error in structural_errors)
        raise ValueError(f"dataset card does not match its schema: {details}")

    ready_sources = {
        str(Path(str(source["path"])).expanduser().resolve()): source
        for source in facts.get("sources", [])
        if isinstance(source, Mapping)
        and source.get("path")
        and source.get("status") == "ready"
    }
    card_paths = [
        str(Path(str(source["source_path"])).expanduser().resolve())
        for source in content["sources"]
    ]
    if len(card_paths) != len(set(card_paths)):
        raise ValueError("dataset card repeats a source_path")
    if set(card_paths) != set(ready_sources):
        raise ValueError(
            "dataset card source paths do not exactly match inspected ready sources"
        )

    checked = 0

    def check(reference: Mapping[str, Any], source_path: str) -> None:
        nonlocal checked
        resolved = str(Path(source_path).expanduser().resolve())
        source = ready_sources.get(resolved)
        if source is None:
            raise ValueError(f"dataset card references an uninspected source: {source_path}")
        namespace = str(reference.get("namespace", ""))
        column = str(reference.get("column", ""))
        available = _source_columns(source).get(namespace, set())
        if column not in available:
            raise ValueError(
                f"dataset card column {column!r} does not exist in "
                f"{source_path} namespace {namespace!r}"
            )
        checked += 1

    for source_card in content["sources"]:
        source_path = str(source_card["source_path"])
        for item in source_card["column_roles"]:
            check(item, source_path)
        for item in source_card["unit_hierarchy"]:
            check(item, source_path)
        for relationship in source_card["relationships"]:
            for item in relationship["columns"]:
                check(item, source_path)
    for relationship in content["cross_source_relationships"]:
        for item in relationship["references"]:
            check(item, str(item["source_path"]))

    return {
        "valid": True,
        "validation": "exact_column_existence_only",
        "ready_source_count": len(ready_sources),
        "checked_column_references": checked,
    }


def _card_cache_key(facts: Mapping[str, Any], model: str) -> str:
    identity = {
        "facts_schema_version": facts.get("schema_version"),
        "card_schema_version": DATASET_CARD_SCHEMA_VERSION,
        "model": model,
        "sources": [
            {
                "path": source.get("path"),
                "status": source.get("status"),
                "file_size_bytes": source.get("file_size_bytes"),
                "modified_time_ns": source.get("modified_time_ns"),
            }
            for source in facts.get("sources", [])
            if isinstance(source, Mapping)
        ],
    }
    encoded = json.dumps(identity, sort_keys=True, ensure_ascii=True).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def build_dataset_card(
    facts: Mapping[str, Any],
    *,
    model: str,
    output_path: str | Path,
    validation_path: str | Path | None = None,
    cache_dir: str | Path | None = None,
    query_fn: Any = None,
) -> dict[str, Any]:
    """Generate or reuse one semantic card with bounded evidence-driven repair.

    The model is responsible for semantic interpretation, while the local
    validator checks only schema and exact source-column existence.  A failed
    validation is fed back to the model together with the inspected facts so a
    provider can correct a namespace/type mistake without dataset-specific
    keyword rules.  Invalid cached cards are ignored and regenerated.
    """
    output = Path(output_path).expanduser().resolve()
    cache_root = Path(
        cache_dir
        or os.environ.get(
            "AI_SCIENTIST_DATA_CARD_CACHE_DIR",
            Path(__file__).resolve().parents[1] / "data" / "dataset_cards",
        )
    ).expanduser().resolve()
    cache_path = cache_root / f"v{DATASET_CARD_SCHEMA_VERSION}_{_card_cache_key(facts, model)}.json"
    if cache_path.is_file():
        try:
            card = json.loads(cache_path.read_text(encoding="utf-8"))
            validation = validate_dataset_card_columns(card, facts)
        except (OSError, ValueError, TypeError, json.JSONDecodeError):
            # A card generated by an older model/provider may be structurally
            # valid but point to the wrong namespace.  It must not poison all
            # later runs through the shared cache.
            card = None
        if card is not None:
            validation["cache_hit"] = True
            _atomic_json(output, card)
            if validation_path is not None:
                _atomic_json(Path(validation_path).resolve(), validation)
            return card

    ready_sources = [
        source
        for source in facts.get("sources", [])
        if isinstance(source, Mapping) and source.get("status") == "ready"
    ]
    if not ready_sources:
        content = {
            "dataset_summary": "No inspectable local dataset was declared.",
            "sources": [],
            "cross_source_relationships": [],
        }
        generated_by = "deterministic_empty_card"
    else:
        if query_fn is None:
            from ai_scientist.treesearch import backend

            query_fn = backend.query
        from ai_scientist.treesearch.backend import FunctionSpec

        spec = FunctionSpec(
            name="BuildDatasetCard",
            description=(
                "Interpret inspected dataset metadata into a reusable semantic Data Card."
            ),
            json_schema=dataset_card_schema(),
        )
        prompt_facts = {
            "schema_version": facts.get("schema_version"),
            "sources": ready_sources,
        }
        generated_by = model

        # Keep this small: a correction normally needs one extra request and
        # should not consume a large fraction of a topic's review budget.
        try:
            max_attempts = int(os.environ.get("AI_SCIENTIST_DATA_CARD_RETRIES", "3"))
        except ValueError:
            max_attempts = 3
        max_attempts = max(1, min(max_attempts, 4))
        base_system = (
            "You interpret dataset schemas for scientific planning. Read every "
            "provided column profile and map scientifically meaningful columns "
            "to roles using names, dtypes, observed low-cardinality values, and "
            "matrix metadata together. Do not infer roles from keyword rules. "
            "Do not invent columns, values, relationships, or biological facts. "
            "High-cardinality values were intentionally omitted. Produce one "
            "descriptive Data Card for all sources."
        )
        correction = ""
        content = None
        validation = None
        validation_error = None
        for attempt in range(1, max_attempts + 1):
            user_message = (
                "INSPECTED DATASET FACTS:\n"
                + json.dumps(prompt_facts, ensure_ascii=False)
            )
            if correction:
                user_message += (
                    "\n\nPREVIOUS CARD VALIDATION ERROR (correct this in the new card):\n"
                    + correction
                    + "\nUse the inspected namespace and column lists as the source of truth. "
                    "Return only the fields defined by the BuildDatasetCard schema; "
                    "do not add status, success, or wrapper fields."
                )
            try:
                content = query_fn(
                    system_message=base_system,
                    user_message=user_message,
                    model=model,
                    temperature=0.1,
                    max_tokens=5000,
                    func_spec=spec,
                )
            except Exception as exc:
                # Provider-native tool adapters may reject a malformed tool
                # payload before returning a Python object. Treat that as
                # corrective evidence too; the next bounded request gets the
                # exact protocol/schema error instead of aborting the topic.
                validation_error = f"provider/schema error: {type(exc).__name__}: {exc}"
                correction = validation_error
                if attempt == max_attempts:
                    raise
                continue
            candidate = {
                "schema_version": DATASET_CARD_SCHEMA_VERSION,
                "generated_at": datetime.now(timezone.utc).isoformat(),
                "generated_by": generated_by,
                **dict(content),
            }
            try:
                validation = validate_dataset_card_columns(candidate, facts)
                validation.update({"cache_hit": False, "generation_attempts": attempt})
                card = candidate
                break
            except (ValueError, TypeError, KeyError) as exc:
                validation_error = str(exc)
                correction = validation_error
                card = None
                if attempt == max_attempts:
                    raise ValueError(
                        f"dataset card failed validation after {max_attempts} attempts: "
                        f"{validation_error}"
                    ) from exc

    if not ready_sources:
        card = {
            "schema_version": DATASET_CARD_SCHEMA_VERSION,
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "generated_by": generated_by,
            **dict(content),
        }
        validation = validate_dataset_card_columns(card, facts)
        validation.update({"cache_hit": False, "generation_attempts": 0})

    _atomic_json(cache_path, card)
    _atomic_json(output, card)
    if validation_path is not None:
        _atomic_json(Path(validation_path).resolve(), validation)
    return card


def validate_candidate_source_identifiers(
    idea: Mapping[str, Any], feasibility: Mapping[str, Any]
) -> dict[str, Any]:
    """Validate exact contract identifier names against inspected source schemas."""
    candidate = copy.deepcopy(dict(idea))
    contract = candidate.get("Research Contract") or {}
    constraints = contract.get("data_source_constraints") or {}
    declared_sources = constraints.get("primary_data_paths") or []
    inspected_by_path = {
        str(Path(str(source.get("path", ""))).expanduser().resolve()): source
        for source in feasibility.get("sources", [])
        if isinstance(source, Mapping) and source.get("path")
    }

    for index, declared in enumerate(declared_sources):
        if not isinstance(declared, dict):
            continue
        raw_path = str(declared.get("path", "")).strip()
        if not raw_path:
            continue
        resolved_path = str(Path(raw_path).expanduser().resolve())
        inspected = inspected_by_path.get(resolved_path)
        if inspected is None:
            raise ValueError(
                f"primary_data_paths[{index}] was not present in the pre-contract "
                f"source inspection: {resolved_path}"
            )
        if inspected.get("status") != "ready":
            raise ValueError(
                f"primary_data_paths[{index}] could not be inspected: "
                + str(inspected.get("error") or inspected.get("status"))
            )

        identifier = str(declared.get("identifier_column", "")).strip()
        columns = [str(column) for column in inspected.get("columns", [])]
        if not identifier or not columns:
            continue
        if identifier in columns:
            declared["identifier_column"] = identifier
            continue
        casefold_matches = [
            column for column in columns if column.casefold() == identifier.casefold()
        ]
        if len(casefold_matches) == 1:
            declared["identifier_column"] = casefold_matches[0]
            continue
        raise ValueError(
            f"primary_data_paths[{index}].identifier_column {identifier!r} is not "
            f"an exact source column; available columns are {columns}"
        )
    return candidate


def feasibility_prompt_context(payload: Mapping[str, Any]) -> str:
    """Compatibility serializer for callers that still consume raw facts."""
    return (
        "PRE-CONTRACT LOCAL DATA FACTS (system-generated, read-only):\n"
        + json.dumps(payload, ensure_ascii=True, indent=2)
        + "\nThese are observations, not scientific results. Do not optimize "
        "thresholds or features against them or claim a biological finding."
    )


def dataset_card_prompt_context(card: Mapping[str, Any]) -> str:
    """Serialize the single validated semantic context reused by downstream stages."""
    return (
        "VALIDATED DATASET CARD (generated once and reused; read-only):\n"
        + json.dumps(card, ensure_ascii=True, indent=2)
        + "\nColumn references were checked for exact existence. Semantic roles are "
        "the Data Card model's interpretation of the factual profile; preserve "
        "stated uncertainty and do not invent unavailable fields."
    )
