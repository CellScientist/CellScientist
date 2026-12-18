"""Stable runtime helpers for generated real-data analysis modules.

Generated experiment code should contain study-specific cohort, feature, and
model logic.  This module owns repetitive infrastructure that is easy to get
subtly wrong when regenerated for every candidate.
"""

from __future__ import annotations

import json
import csv
import inspect
import math
import os
import tempfile
import hashlib
from collections import Counter
from dataclasses import dataclass
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

MODULE_MANIFEST = "module_manifest.json"
INVARIANT_CHECKS_FILENAME = "invariant_checks.json"
UPSTREAM_RESULTS_ENV = "AI_SCIENTIST_UPSTREAM_RESULTS_DIR"
ARTIFACT_CATALOG_FILENAME = "artifact_catalog.json"
ARTIFACT_CATALOG_ENV = "AI_SCIENTIST_ARTIFACT_CATALOG"


def bounded_filename(
    name: str | Path, *, identity: str | None = None, max_bytes: int = 180
) -> str:
    """Create a safe, deterministic single filesystem component.

    Artifact labels may be natural-language descriptions and exceed filesystem
    component limits. Keep a readable bounded prefix plus a digest, preserve
    the suffix, and never allow a label to create nested directories.
    """
    supplied = str(name)
    raw = Path(supplied).name
    if raw != supplied:
        raise ValueError("filename must be a single path component")
    suffix = Path(raw).suffix
    stem = Path(raw).stem
    safe = "".join(ch if ch.isalnum() or ch in "._-" else "_" for ch in stem)
    safe = safe.strip("._-") or "artifact"
    digest_part = "__" + hashlib.sha256(
        (identity if identity is not None else str(name)).encode("utf-8", errors="replace")
    ).hexdigest()[:12]
    budget = max(32, int(max_bytes)) - len(suffix.encode("utf-8")) - len(digest_part)
    prefix = safe.encode("utf-8")[: max(1, budget)].decode("utf-8", errors="ignore").rstrip("._-")
    return f"{prefix or 'artifact'}{digest_part}{suffix}"


class ArtifactContractError(RuntimeError):
    """Raised when an analysis module does not produce its required evidence."""

    retryable = False


class ResumeStateError(ValueError):
    """A frozen checkpoint cannot supply the requested upstream state."""

    retryable = False


def _catalog_path(catalog_path: str | Path | None = None) -> Path:
    """Resolve the run-scoped logical artifact catalog."""
    value = catalog_path or os.environ.get(ARTIFACT_CATALOG_ENV)
    if not value:
        raise ArtifactContractError(
            f"{ARTIFACT_CATALOG_ENV} is not configured for this run"
        )
    path = Path(value).expanduser().resolve()
    if not path.is_file():
        raise ArtifactContractError(f"artifact catalog does not exist: {path}")
    return path


def read_artifact_catalog(catalog_path: str | Path | None = None) -> dict[str, Any]:
    """Read the run-scoped catalog without exposing path discovery to generated code."""
    path = _catalog_path(catalog_path)
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ArtifactContractError(f"artifact catalog is unreadable: {path}: {exc}") from exc
    if not isinstance(payload, dict) or not isinstance(payload.get("artifacts"), dict):
        raise ArtifactContractError(f"artifact catalog has invalid schema: {path}")
    return payload


def artifact_catalog_context(catalog_path: str | Path | None = None) -> str:
    """Return canonical logical artifact names and their generated-code types.

    The generated-code interface exposes only extension-free logical names.
    """
    payload = read_artifact_catalog(catalog_path)
    artifacts = payload.get("artifacts", {})
    rows = []
    for name, record in sorted(artifacts.items()):
        if not isinstance(record, Mapping):
            continue
        # Catalogs produced by the current pipeline contain only logical names.
        # Ignore filename-shaped entries if an externally supplied old catalog
        # still contains them; they are not part of the current protocol.
        if Path(name).suffix:
            continue
        fmt = str(record.get("format", "unknown")).lower()
        python_type = {
            "csv": "pandas.DataFrame",
            "tsv": "pandas.DataFrame",
            "delimited_table": "pandas.DataFrame",
            "json": "dict/list",
            "npz": "numpy.lib.npyio.NpzFile",
            "h5ad": "anndata.AnnData",
        }.get(fmt, "format-specific loaded object")
        rows.append(
            f"- {name}: format={record.get('format', 'unknown')}, "
            f"returns={python_type}, producer={record.get('producer', 'unknown')}"
        )
    return "\n".join(rows) if rows else "- (no registered artifacts)"


def _resolve_catalog_artifact(
    name: str, catalog_path: str | Path | None = None
) -> tuple[Path, dict[str, Any]]:
    """Resolve one logical artifact and validate that it is registered and present."""
    if not isinstance(name, str) or not name or Path(name).name != name:
        raise ValueError("stage artifact names must be simple logical names")
    payload = read_artifact_catalog(catalog_path)
    record = payload["artifacts"].get(name)
    if not isinstance(record, Mapping) or not record.get("path"):
        raise ArtifactContractError(f"artifact is not registered: {name}")
    path = Path(str(record["path"])).expanduser().resolve()
    if not path.is_file():
        raise ArtifactContractError(f"registered artifact is unavailable: {name}: {path}")
    return path, dict(record)


def _load_catalog_artifact(
    name: str,
    *,
    catalog_path: str | Path | None = None,
) -> Any:
    """Load one registered artifact using the catalog-defined Python type.

    This is intentionally private. Generated modules have one public input
    boundary, :func:`load_analysis_inputs`; no single-artifact or mode-based
    compatibility API is exposed.
    """
    path, record = _resolve_catalog_artifact(name, catalog_path)
    fmt = str(record.get("format") or path.suffix.lstrip(".")).lower()
    if fmt == "h5ad":
        import anndata as ad

        backed = bool(record.get("backed", False))
        return ad.read_h5ad(path, backed="r" if backed else None)
    if fmt in {"csv", "tsv", "delimited_table"}:
        import pandas as pd

        try:
            return pd.read_csv(
                path, sep="\t" if fmt == "tsv" or path.suffix.lower() == ".tsv" else ","
            )
        except (pd.errors.EmptyDataError, pd.errors.ParserError) as exc:
            raise ArtifactContractError(
                f"unreadable upstream table {name!r} from "
                f"{record.get('producer', 'unknown')}: {path}: {exc}"
            ) from exc
    if fmt == "json":
        return read_json(path)
    if fmt == "npz":
        import numpy as np

        # Registered NPZ artifacts are produced inside this run and may contain
        # object-dtype metadata arrays (for example donor IDs saved by
        # ``np.savez``).  ``allow_pickle=False`` makes those valid artifacts
        # unreadable before a downstream stage can inspect them.  The catalog
        # is the trust boundary here; generated code never supplies an
        # arbitrary path, so load the complete registered archive consistently.
        return np.load(path, allow_pickle=True)
    raise ArtifactContractError(
        f"unsupported registered artifact format={fmt!r} for {name!r}"
    )


def load_analysis_inputs(
    requests: Sequence[str],
    *,
    catalog_path: str | Path | None = None,
) -> dict[str, Any]:
    """Load declared logical inputs through the run-scoped catalog.

    This is the sole recommended generated-code interface. Callers provide a
    sequence of canonical logical names and receive already-loaded objects::

        inputs = load_analysis_inputs(["analysis_units", "primary_result"])
        analysis_units = inputs["analysis_units"]  # pandas.DataFrame
        primary_result = inputs["primary_result"]  # dict

    Automatic format dispatch is fixed: CSV/TSV -> ``pandas.DataFrame``, JSON ->
    ``dict``/``list``, NPZ -> ``numpy.lib.npyio.NpzFile``, and H5AD ->
    ``anndata.AnnData`` (backed when the catalog marks it backed). Returned
    values are data objects, never paths. The request must be a sequence of
    canonical logical names; format and backed/in-memory behavior are controlled
    exclusively by the catalog. Mode mappings are deliberately rejected so
    generated modules cannot disagree about the Python type returned for an
    artifact. All names are resolved before opening any input, so an invalid
    request fails early without a partially constructed analysis state.

    Scientific compatibility of the requested inputs is reviewed before execution.
    This loader resolves actual catalog entries and loads their declared formats;
    it does not infer compatibility or required transformations from their names.
    """
    if isinstance(requests, (str, bytes)) or isinstance(requests, Mapping):
        raise TypeError(
            "load_analysis_inputs expects a sequence of canonical logical names; "
            "do not pass an artifact-to-mode mapping. Example: "
            "load_analysis_inputs(['analysis_units', 'primary_result'])"
        )
    names = [str(name) for name in requests]
    if not names:
        raise ValueError("load_analysis_inputs requires at least one logical artifact")

    if any(not name or Path(name).name != name or Path(name).suffix for name in names):
        raise ValueError(
            "load_analysis_inputs accepts extension-free canonical logical names only"
        )
    names = list(dict.fromkeys(names))
    # Resolve every name first.  Besides validating the request atomically,
    # this protects analysis modules from path discovery and stale catalogs.
    for name in names:
        _resolve_catalog_artifact(name, catalog_path)
    loaded = {
        name: _load_catalog_artifact(name, catalog_path=catalog_path)
        for name in names
    }
    # Stage handoffs intentionally preserve the producer's audit-oriented
    # column names.  Provide deterministic aliases for common downstream
    # modules without changing values or adding any observations.  This keeps
    # generated code on the registered frozen table while avoiding guesses such
    # as reopening the original H5AD to recover response/assay metadata.
    analysis_units = loaded.get("analysis_units")
    if analysis_units is not None and hasattr(analysis_units, "columns"):
        aliases = {
            "response": "assigned_response",
            "response_group": "assigned_response",
            "pCR_status": "assigned_response",
            "assay": "assay_values",
            "assay_group": "assay_values",
            "assay_version": "assay_values",
            "normalized_entropy": "normalized_mm_entropy",
            "endpoint": "normalized_mm_entropy",
        }
        for alias, source in aliases.items():
            if alias not in analysis_units.columns and source in analysis_units.columns:
                analysis_units[alias] = analysis_units[source]
    return loaded


def materialize_anndata(adata: Any) -> Any:
    """Return an in-memory AnnData copy when a computation needs mutation.

    Native single-cell tools register large H5AD outputs as backed objects so
    candidates do not eagerly load gigabytes of counts. Backed AnnData cannot
    be copied or mutated like an in-memory object. Generated modules should
    call this helper before building graphs or adding annotations; read-only
    feature extraction can remain backed.
    """
    if not hasattr(adata, "isbacked"):
        raise TypeError("materialize_anndata expects an AnnData-like object")
    if bool(getattr(adata, "isbacked", False)):
        return adata.to_memory()
    return adata.copy()


def merge_donor_matrix(
    table: Any,
    matrix: Any,
    donor_ids: Sequence[Any],
    columns: Sequence[str],
    *,
    donor_id_column: str = "donor_id",
) -> Any:
    """Attach a donor-level matrix without pandas suffix collisions.

    Stage artifacts often retain the same composition columns in both the
    analysis-unit table and a compact NPZ.  A plain ``DataFrame.merge`` then
    renames both copies with ``_x``/``_y`` and downstream code silently loses
    the declared names.  This helper validates donor alignment and reuses
    existing columns when present; otherwise it adds the matrix columns once.
    """
    import numpy as np
    import pandas as pd

    if not isinstance(table, pd.DataFrame):
        raise TypeError("table must be a pandas.DataFrame")
    if donor_id_column not in table.columns:
        raise ValueError(f"missing donor identifier column: {donor_id_column}")
    names = [str(name) for name in columns]
    if not names or len(set(names)) != len(names):
        raise ValueError("matrix columns must be non-empty and unique")
    ids = np.asarray(donor_ids).astype(str)
    values = np.asarray(matrix)
    if values.ndim != 2 or values.shape != (len(ids), len(names)):
        raise ValueError(
            "donor matrix shape must be (len(donor_ids), len(columns)); "
            f"got {values.shape} for {len(ids)} donors and {len(names)} columns"
        )
    right = pd.DataFrame(values, columns=names)
    right[donor_id_column] = ids
    if right[donor_id_column].duplicated().any():
        raise ValueError("donor_ids contain duplicates")
    result = table.copy()
    result[donor_id_column] = result[donor_id_column].astype(str)
    if result[donor_id_column].duplicated().any():
        raise ValueError("analysis table contains duplicate donor identifiers")
    table_ids = set(result[donor_id_column])
    right_ids = set(right[donor_id_column])
    if table_ids != right_ids:
        missing = sorted(table_ids - right_ids)[:5]
        extra = sorted(right_ids - table_ids)[:5]
        raise ValueError(
            "donor matrix IDs do not match analysis table; "
            f"missing={missing}, extra={extra}"
        )
    for name in names:
        if name in result.columns:
            # Existing analysis-unit columns are canonical.  Do not create
            # pandas suffixes or overwrite measured values from the table.
            continue
        result = result.merge(
            right[[donor_id_column, name]],
            on=donor_id_column,
            how="left",
            validate="one_to_one",
        )
    return result


def resolve_feature_indices(
    adata: Any,
    identifiers: Sequence[str],
    *,
    columns: Sequence[str] = ("feature_name", "gene_name", "symbol"),
) -> list[int]:
    """Resolve gene symbols/IDs against AnnData var names and annotations.

    CellxGene and similar exports commonly use Ensembl IDs as ``var_names``
    while storing readable symbols in ``var['feature_name']``. Generated code
    must not assume one representation; this helper returns column positions
    in the same order as ``identifiers``. The function deliberately returns a
    plain list because generated analysis code passes it directly to matrix
    slicing. It raises :class:`ArtifactContractError` when any requested
    identifier is absent; callers that need a non-raising presence report
    should use :func:`resolve_feature_matches`.
    """
    requested = [str(item) for item in identifiers]
    var_names = [str(item) for item in getattr(adata, "var_names", [])]
    lookup = {value: index for index, value in enumerate(var_names)}
    var = getattr(adata, "var", None)
    if var is not None:
        for column in columns:
            if column not in var.columns:
                continue
            for index, value in enumerate(var[column].astype(str).tolist()):
                lookup.setdefault(value, index)
    missing = [item for item in requested if item not in lookup]
    if missing:
        available = [str(column) for column in columns if var is not None and column in var.columns]
        raise ArtifactContractError(
            "requested features are absent from AnnData var_names and supported "
            f"annotations: {missing}; checked columns={available}"
        )
    return [int(lookup[item]) for item in requested]


def resolve_feature_matches(
    adata: Any,
    identifiers: Sequence[str],
    *,
    columns: Sequence[str] = ("feature_name", "gene_name", "symbol"),
) -> dict[str, Any]:
    """Resolve features without raising for explicit feasibility reporting.

    ``resolve_feature_indices`` intentionally has one stable return type
    (``list[int]``). This companion API lets a module record matched and
    missing identifiers before stopping, without making the strict API's
    return shape ambiguous.
    """
    requested = [str(item) for item in identifiers]
    var_names = [str(item) for item in getattr(adata, "var_names", [])]
    lookup = {value: index for index, value in enumerate(var_names)}
    sources: dict[str, str] = {value: "var_names" for value in lookup}
    var = getattr(adata, "var", None)
    if var is not None:
        for column in columns:
            if column not in var.columns:
                continue
            for index, value in enumerate(var[column].astype(str).tolist()):
                lookup.setdefault(value, index)
                sources.setdefault(value, column)
    found = [item for item in requested if item in lookup]
    missing = [item for item in requested if item not in lookup]
    return {
        "indices": [int(lookup[item]) for item in found],
        "found": found,
        "missing": missing,
        "sources": {item: sources[item] for item in found},
    }


def resolve_feature_sources(
    adata: Any,
    identifiers: Sequence[str],
    *,
    columns: Sequence[str] = ("feature_name", "gene_name", "symbol"),
) -> dict[str, str]:
    """Report whether requested features matched var_names or an annotation column."""
    var_names = {str(item) for item in getattr(adata, "var_names", [])}
    var = getattr(adata, "var", None)
    sources: dict[str, str] = {}
    for item in map(str, identifiers):
        if item in var_names:
            sources[item] = "var_names"
            continue
        for column in columns:
            if var is not None and column in var.columns and item in set(var[column].astype(str)):
                sources[item] = column
                break
    return sources


def _row_positions(
    adata: Any,
    *,
    row_indices: Sequence[int] | Any | None = None,
    row_names: Sequence[str] | Any | None = None,
    row_column: str | None = None,
) -> Any:
    """Normalize an AnnData row selector to positional NumPy indices.

    Keeping this in the runtime avoids the two common generated-code mistakes:
    nested slicing of backed AnnData views and assigning arrays computed for all
    cells to a filtered metadata table.
    """
    import numpy as np

    if row_indices is not None and row_names is not None:
        raise ValueError("provide row_indices or row_names, not both")
    if row_names is not None:
        if row_column:
            obs = getattr(adata, "obs", None)
            if obs is None or row_column not in obs.columns:
                raise ArtifactContractError(
                    f"AnnData observation key column is unavailable: {row_column}"
                )
            names = [str(value) for value in obs[row_column].tolist()]
        else:
            names = [str(value) for value in getattr(adata, "obs_names", [])]
        positions = {name: index for index, name in enumerate(names)}
        requested = [str(value) for value in row_names]
        missing = [value for value in requested if value not in positions]
        if missing:
            raise ArtifactContractError(
                f"requested AnnData observations are absent: {missing[:10]}"
            )
        return np.asarray([positions[value] for value in requested], dtype=int)
    if row_indices is None:
        return None
    values = np.asarray(row_indices)
    if values.dtype == bool:
        if values.ndim != 1 or values.shape[0] != int(adata.n_obs):
            raise ValueError("boolean row_indices must have length adata.n_obs")
        return np.flatnonzero(values)
    values = values.astype(int, copy=False).reshape(-1)
    if np.any(values < 0) or np.any(values >= int(adata.n_obs)):
        raise IndexError("row_indices contain positions outside AnnData")
    return values


def extract_feature_matrix(
    adata: Any,
    identifiers: Sequence[str],
    *,
    row_indices: Sequence[int] | Any | None = None,
    row_names: Sequence[str] | Any | None = None,
    row_column: str | None = None,
    columns: Sequence[str] = ("feature_name", "gene_name", "symbol"),
) -> Any:
    """Materialize a feature matrix with safe backed-AnnData row alignment.

    The feature selection is performed once on the AnnData object and rows are
    selected after materialization.  This is intentional: ``adata[rows, :][:,
    cols]`` is not supported for nested backed views by AnnData.  ``row_names``
    follows ``adata.obs_names`` and ``row_indices`` follows the original cell
    order, so either can be used without reconstructing a source path. When a
    ``row_column`` is supplied without a selector, this returns a DataFrame
    indexed by that stable observation key for an explicit artifact join.
    """
    import numpy as np

    feature_indices = resolve_feature_indices(adata, identifiers, columns=columns)
    # One AnnData view only; never create a backed view and index it again.
    selected = adata[:, feature_indices].X
    if hasattr(selected, "toarray"):
        selected = selected.toarray()
    matrix = np.asarray(selected)
    positions = _row_positions(
        adata, row_indices=row_indices, row_names=row_names, row_column=row_column
    )
    if positions is not None:
        matrix = matrix[positions, :]
    if matrix.ndim != 2 or matrix.shape[1] != len(feature_indices):
        raise ArtifactContractError(
            "feature matrix has unexpected shape after extraction: "
            f"{matrix.shape}; expected (*, {len(feature_indices)})"
        )
    if row_column is not None and row_names is None and row_indices is None:
        import pandas as pd

        return pd.DataFrame(
            matrix,
            index=getattr(adata, "obs")[row_column].astype(str).to_numpy(),
            columns=[str(identifier) for identifier in identifiers],
        )
    return matrix


def extract_obsm_matrix(
    adata: Any,
    key: str,
    *,
    row_indices: Sequence[int] | Any | None = None,
    row_names: Sequence[str] | Any | None = None,
    row_column: str | None = None,
) -> Any:
    """Materialize an ``obsm`` matrix and apply the same safe row alignment.

    Supplying ``row_column`` without a selector returns a DataFrame indexed by
    the stable observation key. Standard embeddings receive stable dimension
    names (``PC1`` and ``scVI_1``) for joins in generated analysis modules.
    """
    import numpy as np

    if key not in adata.obsm:
        raise ArtifactContractError(f"AnnData obsm key is unavailable: {key}")
    matrix = np.asarray(adata.obsm[key])
    positions = _row_positions(
        adata, row_indices=row_indices, row_names=row_names, row_column=row_column
    )
    if positions is not None:
        matrix = matrix[positions, :]
    if matrix.ndim != 2:
        raise ArtifactContractError(
            f"AnnData obsm[{key!r}] must be two-dimensional, got {matrix.shape}"
        )
    if row_column is not None and row_names is None and row_indices is None:
        import pandas as pd

        if key == "X_pca":
            names = [f"PC{index + 1}" for index in range(matrix.shape[1])]
        elif key == "X_scVI":
            names = [f"scVI_{index + 1}" for index in range(matrix.shape[1])]
        else:
            names = [f"{key}_{index + 1}" for index in range(matrix.shape[1])]
        return pd.DataFrame(
            matrix,
            index=getattr(adata, "obs")[row_column].astype(str).to_numpy(),
            columns=names,
        )
    return matrix


def initialize_artifact_catalog(
    catalog_path: str | Path,
    *,
    artifacts: Mapping[str, Mapping[str, Any]] | None = None,
) -> Path:
    """Create a run catalog. Existing entries are retained for resumed runs."""
    destination = Path(catalog_path).expanduser().resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {"schema_version": 1, "artifacts": {}}
    if destination.is_file():
        try:
            existing = json.loads(destination.read_text(encoding="utf-8"))
            if isinstance(existing, dict) and isinstance(existing.get("artifacts"), dict):
                payload["artifacts"].update(existing["artifacts"])
        except (OSError, json.JSONDecodeError):
            pass
    for name, record in (artifacts or {}).items():
        payload["artifacts"][str(name)] = dict(record)
    write_json(destination, payload)
    return destination


def register_stage_artifacts(
    catalog_path: str | Path,
    artifacts: Mapping[str, Mapping[str, Any]],
) -> Path:
    """Register measured artifacts by logical name without hashes or content checksums."""
    destination = initialize_artifact_catalog(catalog_path)
    payload = read_json(destination)
    for name, record in artifacts.items():
        value = dict(record)
        if value.get("path"):
            value["path"] = str(Path(str(value["path"])).expanduser().resolve())
            if not Path(value["path"]).is_file():
                raise ArtifactContractError(
                    f"cannot register missing artifact {name!r}: {value['path']}"
                )
        payload["artifacts"][str(name)] = value
    write_json(destination, payload)
    return destination


def register_module_artifacts(
    catalog_path: str | Path,
    output_dir: str | Path,
    *,
    stage_name: str,
) -> Path:
    """Register one completed module's files under stable logical names.

    Module files are generated inside an isolated result directory. The
    catalog is the only cross-stage handoff, so registration happens after a
    module has passed its manifest contract. Each artifact is registered under
    its extension-free logical name.
    """
    output = Path(output_dir).expanduser().resolve()
    manifest_path = output / MODULE_MANIFEST
    if not manifest_path.is_file():
        raise ArtifactContractError(f"module manifest does not exist: {manifest_path}")
    manifest = read_json(manifest_path)
    if manifest.get("status") != "ready":
        raise ArtifactContractError(
            f"cannot register incomplete module {stage_name}: {manifest.get('missing_outputs', [])}"
        )

    records: dict[str, dict[str, Any]] = {}
    invalid = _invalid_required_artifacts(output, manifest.get("required_outputs", []))
    if invalid:
        raise ArtifactContractError(f"cannot register invalid module {stage_name}: {invalid}")
    for item in manifest.get("artifacts", []):
        if not isinstance(item, Mapping) or not item.get("name"):
            continue
        filename = str(item["name"])
        path = output / filename
        if not path.is_file():
            continue
        suffix = path.suffix.lower().lstrip(".")
        fmt = suffix
        record = {
            "path": str(path),
            "format": fmt,
            "producer": stage_name,
            "stage_name": stage_name,
            "size_bytes": path.stat().st_size,
        }
        stem = path.stem
        records[stem] = record
    return register_stage_artifacts(catalog_path, records)


def kmedoids_fit_predict(
    distance_matrix: Any,
    n_clusters: int,
    *,
    random_state: int = 0,
    max_iter: int = 100,
) -> Any:
    """Cluster a precomputed distance matrix with a small, dependency-free PAM helper.

    This is intentionally a project-owned primitive for generated real-data
    modules.  It avoids optional binary packages such as ``scikit-learn-extra``
    whose wheels can be ABI-incompatible with the pinned NumPy environment.
    The implementation is designed for patient-level matrices (not millions of
    cells) and returns a NumPy integer label vector.
    """
    import numpy as np

    distances = np.asarray(distance_matrix, dtype=float)
    if distances.ndim != 2 or distances.shape[0] != distances.shape[1]:
        raise ValueError("distance_matrix must be a square 2D array")
    if not np.isfinite(distances).all():
        raise ValueError("distance_matrix must contain only finite values")
    n_samples = distances.shape[0]
    n_clusters = int(n_clusters)
    if n_samples == 0 or not 1 <= n_clusters <= n_samples:
        raise ValueError("n_clusters must be between 1 and the number of samples")
    if np.any(distances < 0):
        raise ValueError("distance_matrix cannot contain negative distances")

    rng = np.random.default_rng(random_state)
    # Greedy BUILD initialization: first medoid minimizes total distance, then
    # each additional medoid maximizes the distance from the current set.
    medoids = [int(np.argmin(distances.sum(axis=1)))]
    while len(medoids) < n_clusters:
        nearest = np.min(distances[:, medoids], axis=1)
        nearest[medoids] = -np.inf
        candidates = np.flatnonzero(nearest == np.max(nearest))
        medoids.append(int(rng.choice(candidates)))
    medoids = np.asarray(medoids, dtype=int)

    for _ in range(max(1, int(max_iter))):
        labels = np.argmin(distances[:, medoids], axis=1)
        updated = medoids.copy()
        assigned = np.min(distances[:, medoids], axis=1)
        for cluster in range(n_clusters):
            members = np.flatnonzero(labels == cluster)
            if len(members) == 0:
                # Repair an empty cluster with the point currently farthest
                # from its nearest medoid.
                candidates = np.setdiff1d(np.arange(n_samples), updated, assume_unique=False)
                if len(candidates):
                    updated[cluster] = int(candidates[np.argmax(assigned[candidates])])
                continue
            within = distances[np.ix_(members, members)]
            updated[cluster] = int(members[np.argmin(within.sum(axis=1))])
        if np.array_equal(np.sort(updated), np.sort(medoids)):
            break
        medoids = updated

    return np.argmin(distances[:, medoids], axis=1).astype(int)


def to_jsonable(value: Any) -> Any:
    """Convert common scientific Python values into strict JSON values."""
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (datetime, date)):
        return value.isoformat()
    if isinstance(value, Mapping):
        return {str(key): to_jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [to_jsonable(item) for item in value]

    item = getattr(value, "item", None)
    if callable(item):
        try:
            return to_jsonable(item())
        except (TypeError, ValueError):
            pass
    tolist = getattr(value, "tolist", None)
    if callable(tolist):
        try:
            return to_jsonable(tolist())
        except (TypeError, ValueError):
            pass
    to_dict = getattr(value, "to_dict", None)
    if callable(to_dict):
        try:
            return to_jsonable(to_dict())
        except (TypeError, ValueError):
            pass
    raise TypeError(f"unsupported JSON value: {type(value).__name__}")


def write_json(path: str | Path, payload: Any) -> Path:
    """Write strict, atomic JSON after normalizing scientific scalar types.

    The canonical order is ``write_json(path, payload)``.  Mapping/list payloads
    passed first are also accepted because both conventions are common in
    scientific utility libraries and the destination remains unambiguous.
    """
    if not isinstance(path, (str, Path)) and isinstance(payload, (str, Path)):
        path, payload = payload, path
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    # Use a process-unique temporary file. Multiple Stage 1 workers can update
    # the same run catalog concurrently; a fixed ``.tmp`` sibling lets one
    # worker replace or unlink another worker's file between write and rename.
    with tempfile.NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        dir=destination.parent,
        prefix=f".{destination.name}.",
        suffix=".tmp",
        delete=False,
    ) as handle:
        temporary = Path(handle.name)
        handle.write(
            json.dumps(to_jsonable(payload), indent=2, ensure_ascii=True, allow_nan=False)
            + "\n"
        )
        handle.flush()
        os.fsync(handle.fileno())
    try:
        os.replace(temporary, destination)
    finally:
        temporary.unlink(missing_ok=True)
    return destination


def read_json(path: str | Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def lifelines_summary_table(result: Any) -> Any:
    """Return the DataFrame behind a lifelines model or statistical result."""
    summary = getattr(result, "summary", result)
    if not hasattr(summary, "loc") or not hasattr(summary, "to_dict"):
        raise TypeError(
            "expected a lifelines result with a .summary DataFrame or a DataFrame"
        )
    return summary.copy()


def lifelines_summary_row(result: Any, row: Any | None = None) -> dict[str, Any]:
    """Extract one JSON-safe lifelines summary row through its public API."""
    summary = lifelines_summary_table(result)
    if row is None:
        if len(summary.index) != 1:
            raise ValueError(
                "row must be specified when lifelines summary has != 1 row"
            )
        selected = summary.iloc[0]
    else:
        selected = summary.loc[row]
        if getattr(selected, "ndim", 1) != 1:
            raise ValueError(f"lifelines summary row is ambiguous: {row!r}")
    return to_jsonable(selected.to_dict())


class BootstrapResult(dict):
    """Auditable bootstrap output with attribute and mapping access.

    Generated modules historically treated helper returns as either objects or
    dictionaries.  Supporting both keeps the handoff stable while the prompt
    teaches the preferred ``result.records``/``result.summary`` form.
    """

    def __init__(self, records: Any, assignments: Any, summary: dict[str, Any]):
        self.records = records
        self.assignments = assignments
        self.summary = summary
        super().__init__(records=records, assignments=assignments, summary=summary)


def run_patient_bootstrap(
    patient_table: Any,
    statistic: Callable[[Any, int], Mapping[str, Any] | float | int],
    *,
    n_resamples: int,
    seed: int,
    patient_id_column: str = "canonical_patient_id",
    strata_columns: Sequence[str] = (),
) -> BootstrapResult:
    """Run an auditable patient-level bootstrap and retain every draw assignment.

    ``patient_table`` must contain exactly one row per patient. ``statistic``
    may accept either ``statistic(resampled_table)`` or
    ``statistic(resampled_table, resample_id)``; the runtime detects the
    callable signature once before drawing resamples. The resampled table
    retains the source id and adds ``bootstrap_patient_id``, a unique id for
    each draw that downstream clustered models can use safely.
    """
    import numpy as np
    import pandas as pd

    if n_resamples < 1:
        raise ValueError("n_resamples must be positive")
    required = [patient_id_column, *strata_columns]
    missing = [column for column in required if column not in patient_table.columns]
    if missing:
        raise KeyError(f"bootstrap table is missing columns: {missing}")
    if patient_table[patient_id_column].isna().any():
        raise ValueError("patient ids must be non-null")
    if patient_table[patient_id_column].duplicated().any():
        raise ValueError("patient bootstrap requires exactly one row per patient")

    table = patient_table.reset_index(drop=True).copy()
    if strata_columns:
        grouper: Any = list(strata_columns)
        if len(grouper) == 1:
            grouper = grouper[0]
        strata = [
            group.index.to_numpy() for _, group in table.groupby(grouper, dropna=False)
        ]
    else:
        strata = [table.index.to_numpy()]
    if any(len(indices) == 0 for indices in strata):
        raise ValueError("bootstrap strata must be non-empty")

    # Accept both concise one-argument statistics and the fully auditable
    # two-argument form without catching a real TypeError raised inside the
    # statistic itself as an arity mismatch.
    callback_arity = 2
    try:
        signature = inspect.signature(statistic)
        try:
            signature.bind(table, 0)
        except TypeError:
            signature.bind(table)
            callback_arity = 1
    except (TypeError, ValueError):
        # Some extension/builtin callables do not expose a signature; preserve
        # the original documented two-argument behavior for those callables.
        callback_arity = 2

    rng = np.random.default_rng(seed)
    assignment_rows: list[dict[str, Any]] = []
    result_rows: list[dict[str, Any]] = []
    for resample_id in range(n_resamples):
        sampled_indices: list[int] = []
        draw_number = 0
        for stratum_number, indices in enumerate(strata):
            draws = rng.choice(indices, size=len(indices), replace=True)
            for source_index in draws:
                source_id = table.at[int(source_index), patient_id_column]
                bootstrap_id = f"b{resample_id}_d{draw_number}"
                assignment_rows.append(
                    {
                        "resample_id": resample_id,
                        "draw_number": draw_number,
                        "stratum_number": stratum_number,
                        "source_patient_id": source_id,
                        "bootstrap_patient_id": bootstrap_id,
                    }
                )
                sampled_indices.append(int(source_index))
                draw_number += 1

        sampled = table.iloc[sampled_indices].reset_index(drop=True).copy()
        sampled["source_patient_id"] = sampled[patient_id_column]
        sampled["bootstrap_patient_id"] = [
            f"b{resample_id}_d{index}" for index in range(len(sampled))
        ]
        try:
            estimate = (
                statistic(sampled, resample_id)
                if callback_arity == 2
                else statistic(sampled)
            )
            values = (
                dict(estimate)
                if isinstance(estimate, Mapping)
                else {"estimate": estimate}
            )
            result_rows.append(
                {
                    "resample_id": resample_id,
                    "valid": True,
                    "error": None,
                    **to_jsonable(values),
                }
            )
        except Exception as exc:
            result_rows.append(
                {
                    "resample_id": resample_id,
                    "valid": False,
                    "error": f"{type(exc).__name__}: {exc}",
                }
            )

    records = pd.DataFrame(result_rows)
    assignments = pd.DataFrame(assignment_rows)
    valid_count = int(records["valid"].sum())
    summary = {
        "n_resamples_requested": int(n_resamples),
        "n_resamples_valid": valid_count,
        "n_resamples_failed": int(n_resamples - valid_count),
        "valid_fraction": valid_count / n_resamples,
        "seed": int(seed),
        "patient_id_column": patient_id_column,
        "strata_columns": list(strata_columns),
    }
    # Publish deterministic summaries for every numeric statistic so generated
    # modules do not need to reverse-engineer the DataFrame schema.  Keep the
    # raw records as the source of truth; these summaries are convenience
    # envelopes for reporting and manuscript generation.
    for column in records.columns:
        if column in {"resample_id", "valid", "error"}:
            continue
        values = pd.to_numeric(records.loc[records["valid"], column], errors="coerce")
        # Pandas keeps boolean series boolean after numeric coercion; quantile
        # then attempts boolean subtraction.  Criterion flags are useful in
        # raw records but are not numeric distribution summaries.
        if getattr(values.dtype, "kind", None) == "b":
            values = values.astype(float)
        values = values[np.isfinite(values.to_numpy())]
        if values.empty:
            continue
        summary[str(column)] = {
            "mean": float(values.mean()),
            "ci_lower": float(values.quantile(0.025)),
            "ci_upper": float(values.quantile(0.975)),
            "n_valid": int(values.size),
        }
    # The primary Stage 2 contract calls this scalar ``difference`` while
    # modules often use the fully qualified column name. Expose both names.
    for column in list(summary):
        if "diff" in str(column).lower() and isinstance(summary[column], dict):
            summary.setdefault("difference", summary[column])
            break
    return BootstrapResult(records=records, assignments=assignments, summary=summary)


def save_bootstrap_result(
    result: BootstrapResult,
    output_dir: str | Path,
    *,
    records_name: str = "resampling_records.csv",
    assignments_name: str = "resampling_assignments.csv",
    summary_name: str = "validation_result.json",
) -> None:
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    result.records.to_csv(output / records_name, index=False)
    result.assignments.to_csv(output / assignments_name, index=False)
    write_json(output / summary_name, result.summary)


def upstream_results_dir(explicit: str | Path | None = None) -> Path:
    value = explicit or os.environ.get(UPSTREAM_RESULTS_ENV)
    if not value:
        raise ArtifactContractError(f"{UPSTREAM_RESULTS_ENV} is not set")
    path = Path(value).expanduser().resolve()
    if not path.is_dir():
        raise ArtifactContractError(
            f"upstream results directory does not exist: {path}"
        )
    return path


def iter_artifact_chain(start_dir: str | Path | None = None) -> Iterable[Path]:
    """Yield newest-to-oldest module result directories without content hashes."""
    current = upstream_results_dir(start_dir)
    visited: set[Path] = set()
    while current not in visited:
        visited.add(current)
        yield current
        manifest_path = current / MODULE_MANIFEST
        if not manifest_path.is_file():
            return
        upstream = read_json(manifest_path).get("upstream_results_dir")
        if not upstream:
            return
        candidate = Path(upstream).expanduser()
        current = (
            candidate.resolve()
            if candidate.is_absolute()
            else (manifest_path.parent / candidate).resolve()
        )


def write_experiment_index(
    output_dir: str | Path | None = None,
    *,
    working_dir: str | Path | None = None,
    stage: str | None = None,
    primary_metric_name: str | None = None,
    primary_metric_value: float | None = None,
    artifacts: Sequence[str] | Mapping[str, str] = (),
    status: str = "completed",
    metadata: Mapping[str, Any] | None = None,
    output_path: str | Path | None = None,
) -> Path:
    """Write the compact NPZ index expected by the existing metric parser.

    ``output_dir`` and ``working_dir`` are aliases.  ``output_path`` may be
    supplied when a caller has already constructed the exact destination.  If
    metric fields are omitted, the helper reads conventional fields from
    ``primary_result.json`` so generated modules do not duplicate index logic.
    """
    import numpy as np

    base_value = output_dir or working_dir
    if output_path is not None:
        destination = Path(output_path)
        output = destination.parent
    elif base_value is not None:
        output = Path(base_value)
        destination = output / "experiment_data.npz"
    else:
        raise ValueError("output_dir, working_dir, or output_path is required")
    output.mkdir(parents=True, exist_ok=True)

    primary_path = output / "primary_result.json"
    primary = read_json(primary_path) if primary_path.is_file() else {}
    resolved_status = str(primary.get("status", status))
    nested_primary = primary.get("primary_metric")
    if not isinstance(nested_primary, Mapping):
        nested_primary = {}
    resolved_name = (
        primary_metric_name
        or nested_primary.get("name")
        or primary.get("metric_name")
        or "module_metric"
    )
    resolved_value = primary_metric_value
    if resolved_value is None:
        for key in ("primary_metric_value", "metric_value"):
            if key in primary:
                resolved_value = primary[key]
                break
    if resolved_value is None:
        resolved_value = nested_primary.get("value")
    if resolved_value is None:
        metric_keys = sorted(key for key in primary if key.startswith("metric_value"))
        if metric_keys:
            resolved_value = primary[metric_keys[0]]
    try:
        numeric_value = float(resolved_value)
    except (TypeError, ValueError):
        numeric_value = float("nan")

    if isinstance(artifacts, Mapping):
        artifact_names = list(artifacts.values())
        artifact_roles = list(artifacts.keys())
    else:
        artifact_names = list(artifacts)
        artifact_roles = list(artifacts)
    np.savez_compressed(
        destination,
        stage=np.asarray(stage or (metadata or {}).get("module", "analysis_module")),
        status=np.asarray(resolved_status),
        primary_metric_name=np.asarray(resolved_name),
        primary_metric_value=np.asarray(numeric_value),
        artifacts=np.asarray(artifact_names, dtype=str),
        artifact_roles=np.asarray(artifact_roles, dtype=str),
        metadata_json=np.asarray(
            json.dumps(to_jsonable(metadata or {}), allow_nan=False)
        ),
    )
    return destination


def validate_required_outputs(
    output_dir: str | Path, required_outputs: Sequence[str]
) -> list[str]:
    output = Path(output_dir)
    return [name for name in required_outputs if not (output / name).is_file()]


def _invalid_required_artifacts(output: Path, required_outputs: Sequence[str]) -> dict[str, str]:
    """Check serialization, allowing zero-row tables with a declared schema.

    An empty cohort can be a scientific outcome. A headerless CSV is an
    unusable handoff and must be repaired by its producer, before promotion.
    """
    invalid = {}
    for name in required_outputs:
        path = output / name
        if not path.is_file():
            continue
        try:
            if path.suffix.lower() in {".csv", ".tsv"}:
                with path.open(encoding="utf-8-sig", newline="") as stream:
                    reader = csv.reader(stream, delimiter="\t" if path.suffix.lower() == ".tsv" else ",")
                    header = next((row for row in reader if any(v.strip() for v in row)), None)
                if not header or not any(value.strip() for value in header):
                    invalid[name] = "table has no column header; preserve the schema even for an empty cohort"
            elif path.suffix.lower() == ".json":
                json.loads(path.read_text(encoding="utf-8"))
        except (OSError, UnicodeError, csv.Error, json.JSONDecodeError) as exc:
            invalid[name] = str(exc)
    return invalid


_REQUIRED_INVARIANT_CATEGORIES = (
    "frozen_estimand",
    "analysis_unit_lineage",
    "partition_lineage",
)


def numeric_invariant(
    category: str,
    expected: Any,
    observed: Any,
    *,
    atol: float = 1e-8,
    rtol: float = 1e-7,
    evidence: Sequence[str] = (),
) -> dict[str, Any]:
    """Describe a numeric upstream invariant for deterministic evaluation."""
    return {
        "category": category,
        "comparison": "numeric_close",
        "expected": expected,
        "observed": observed,
        "atol": atol,
        "rtol": rtol,
        "evidence": list(evidence),
    }


def exact_invariant(
    category: str,
    expected: Any,
    observed: Any,
    *,
    evidence: Sequence[str] = (),
) -> dict[str, Any]:
    """Describe an exact scalar or structured-value invariant."""
    return {
        "category": category,
        "comparison": "exact",
        "expected": expected,
        "observed": observed,
        "evidence": list(evidence),
    }


def collection_invariant(
    category: str,
    expected: Iterable[Any],
    observed: Iterable[Any],
    *,
    evidence: Sequence[str] = (),
) -> dict[str, Any]:
    """Describe an order-independent, multiplicity-preserving lineage invariant."""
    return {
        "category": category,
        "comparison": "collection_equal",
        "expected": list(expected),
        "observed": list(observed),
        "evidence": list(evidence),
    }


def not_applicable_invariant(
    category: str,
    *,
    reason: str,
    evidence: Sequence[str] = (),
) -> dict[str, Any]:
    """Record why a partition invariant does not apply to an unpartitioned design."""
    return {
        "category": category,
        "comparison": "not_applicable",
        "reason": reason,
        "evidence": list(evidence),
    }


def _canonical_collection_item(value: Any) -> str:
    return json.dumps(
        to_jsonable(value),
        sort_keys=True,
        ensure_ascii=True,
        separators=(",", ":"),
        allow_nan=False,
    )


def _evaluate_invariant_spec(spec: Mapping[str, Any]) -> dict[str, Any]:
    if not isinstance(spec, Mapping):
        raise ArtifactContractError("each invariant check must be an object")
    category = str(spec.get("category") or "")
    if category not in _REQUIRED_INVARIANT_CATEGORIES:
        raise ArtifactContractError(
            "invariant category must be one of: "
            + ", ".join(_REQUIRED_INVARIANT_CATEGORIES)
        )
    comparison = str(spec.get("comparison") or "")
    evidence = spec.get("evidence") or []
    if isinstance(evidence, (str, bytes)) or not isinstance(evidence, Sequence):
        raise ArtifactContractError("invariant evidence must be a sequence of artifact names")

    result: dict[str, Any] = {
        "category": category,
        "comparison": comparison,
        "evidence": [str(item) for item in evidence],
    }
    if comparison == "numeric_close":
        try:
            expected = float(spec.get("expected"))
            observed = float(spec.get("observed"))
            atol = float(spec.get("atol", 1e-8))
            rtol = float(spec.get("rtol", 1e-7))
        except (TypeError, ValueError) as exc:
            raise ArtifactContractError(
                f"{category} numeric invariant contains a non-numeric value"
            ) from exc
        if not all(math.isfinite(value) for value in (expected, observed, atol, rtol)):
            raise ArtifactContractError(
                f"{category} numeric invariant values and tolerances must be finite"
            )
        if atol < 0 or rtol < 0:
            raise ArtifactContractError(
                f"{category} numeric invariant tolerances must be non-negative"
            )
        result.update(
            {
                "expected": expected,
                "observed": observed,
                "atol": atol,
                "rtol": rtol,
                "absolute_difference": abs(expected - observed),
                "passed": math.isclose(expected, observed, abs_tol=atol, rel_tol=rtol),
            }
        )
        return result

    if comparison == "exact":
        expected = to_jsonable(spec.get("expected"))
        observed = to_jsonable(spec.get("observed"))
        result.update(
            {
                "expected": expected,
                "observed": observed,
                "passed": expected == observed,
            }
        )
        return result

    if comparison == "collection_equal":
        expected = spec.get("expected")
        observed = spec.get("observed")
        if (
            isinstance(expected, (str, bytes, Mapping))
            or isinstance(observed, (str, bytes, Mapping))
            or not isinstance(expected, Sequence)
            or not isinstance(observed, Sequence)
        ):
            raise ArtifactContractError(
                f"{category} collection invariant requires two sequences"
            )
        expected_values = to_jsonable(list(expected))
        observed_values = to_jsonable(list(observed))
        expected_counter = Counter(
            _canonical_collection_item(value) for value in expected_values
        )
        observed_counter = Counter(
            _canonical_collection_item(value) for value in observed_values
        )
        missing = list((expected_counter - observed_counter).elements())
        unexpected = list((observed_counter - expected_counter).elements())
        result.update(
            {
                "expected": expected_values,
                "observed": observed_values,
                "expected_count": len(expected_values),
                "observed_count": len(observed_values),
                "missing": [json.loads(value) for value in missing],
                "unexpected": [json.loads(value) for value in unexpected],
                "passed": not missing and not unexpected,
            }
        )
        return result

    if comparison == "not_applicable":
        reason = str(spec.get("reason") or "").strip()
        if category != "partition_lineage":
            raise ArtifactContractError(
                "not_applicable is allowed only for partition_lineage"
            )
        if not reason:
            raise ArtifactContractError(
                "not_applicable partition_lineage requires a concrete reason"
            )
        result.update({"reason": reason, "passed": True})
        return result

    raise ArtifactContractError(
        f"unsupported invariant comparison for {category}: {comparison!r}"
    )


def validate_invariant_report(
    payload: Any, *, expected_stage_name: str | None = None
) -> tuple[bool, dict[str, Any]]:
    """Recompute a downstream module's execution invariants from saved values."""
    details: dict[str, Any] = {"all_passed": False, "checks": [], "reason": None}
    if not isinstance(payload, Mapping):
        details["reason"] = "invariant report is not an object"
        return False, details
    if expected_stage_name and payload.get("stage_name") != expected_stage_name:
        details["reason"] = "invariant report stage_name does not match the module"
        return False, details
    checks = payload.get("checks")
    if not isinstance(checks, Sequence) or isinstance(checks, (str, bytes)):
        details["reason"] = "invariant report checks must be a sequence"
        return False, details
    try:
        evaluated = [_evaluate_invariant_spec(check) for check in checks]
    except ArtifactContractError as exc:
        details["reason"] = str(exc)
        return False, details
    categories = [check["category"] for check in evaluated]
    missing_categories = [
        category for category in _REQUIRED_INVARIANT_CATEGORIES if category not in categories
    ]
    duplicate_categories = sorted(
        category for category, count in Counter(categories).items() if count != 1
    )
    details["checks"] = evaluated
    details["missing_categories"] = missing_categories
    details["duplicate_categories"] = duplicate_categories
    if missing_categories:
        details["reason"] = "required invariant categories are missing"
        return False, details
    if duplicate_categories:
        details["reason"] = "each invariant category must appear exactly once"
        return False, details
    failed = [check["category"] for check in evaluated if not check["passed"]]
    details["failed_categories"] = failed
    details["all_passed"] = not failed
    if failed:
        details["reason"] = "one or more execution invariants failed"
        return False, details
    if payload.get("all_passed") is not True:
        details["reason"] = "saved all_passed flag does not agree with recomputation"
        return False, details
    details["reason"] = "all execution invariants passed"
    return True, details


def write_invariant_checks(
    output_dir: str | Path,
    *,
    stage_name: str,
    checks: Sequence[Mapping[str, Any]],
) -> Path:
    """Evaluate and save the standard Stage 2-4 lineage handoff report.

    The caller supplies observed and frozen values, not a pass/fail flag. The
    runtime computes every comparison and the manifest independently recomputes
    it after module execution.
    """
    evaluated = [_evaluate_invariant_spec(check) for check in checks]
    categories = [check["category"] for check in evaluated]
    missing = [
        category for category in _REQUIRED_INVARIANT_CATEGORIES if category not in categories
    ]
    duplicates = sorted(
        category for category, count in Counter(categories).items() if count != 1
    )
    if missing:
        raise ArtifactContractError(
            "required invariant categories are missing: " + ", ".join(missing)
        )
    if duplicates:
        raise ArtifactContractError(
            "each invariant category must appear exactly once: "
            + ", ".join(duplicates)
        )
    payload = {
        "version": 1,
        "stage_name": stage_name,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "all_passed": all(check["passed"] for check in evaluated),
        "checks": evaluated,
    }
    return write_json(Path(output_dir) / INVARIANT_CHECKS_FILENAME, payload)


def module_artifact_readiness(
    output_dir: str | Path, required_outputs: Sequence[str]
) -> tuple[bool, dict[str, Any]]:
    """Return whether a generated real-data module has a complete artifact contract.

    A module's scientific estimate may be non-significant, unstable, or have no
    single scalar optimization metric.  Those are valid outcomes.  The
    pipeline therefore uses this operational check only for execution
    readiness: the manifest must be readable, declare ``status=ready``, and all
    outputs assigned to the module must exist as files.
    """
    output = Path(output_dir).expanduser().resolve()
    manifest_path = output / MODULE_MANIFEST
    details: dict[str, Any] = {
        "output_dir": str(output),
        "manifest_path": str(manifest_path),
        "status": None,
        "missing_outputs": [],
        "invariant_checks": None,
    }
    if not manifest_path.is_file():
        details["reason"] = "module_manifest.json is missing"
        return False, details
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        details["reason"] = f"module_manifest.json is unreadable: {exc}"
        return False, details
    if not isinstance(manifest, Mapping):
        details["reason"] = "module_manifest.json is not an object"
        return False, details
    details["status"] = manifest.get("status")
    declared_missing = manifest.get("missing_outputs") or []
    missing = sorted(
        set(str(name) for name in declared_missing)
        | set(validate_required_outputs(output, required_outputs))
    )
    details["missing_outputs"] = missing
    if manifest.get("status") != "ready":
        details["reason"] = "manifest status is not ready"
        return False, details
    if missing:
        details["reason"] = "required outputs are missing"
        return False, details
    invalid = _invalid_required_artifacts(output, required_outputs)
    if invalid:
        details["invalid_outputs"] = invalid
        details["reason"] = "required outputs are unreadable"
        return False, details
    stage_name = str(manifest.get("stage_name") or "")
    stage_prefix = stage_name.split("_", 1)[0]
    if stage_prefix.isdigit() and int(stage_prefix) > 1:
        invariant_path = output / INVARIANT_CHECKS_FILENAME
        try:
            invariant_payload = json.loads(invariant_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            details["reason"] = f"invariant_checks.json is unreadable: {exc}"
            return False, details
        invariant_ready, invariant_details = validate_invariant_report(
            invariant_payload, expected_stage_name=stage_name
        )
        details["invariant_checks"] = invariant_details
        if not invariant_ready:
            details["reason"] = "execution invariants are not satisfied"
            return False, details
    details["reason"] = "artifact contract is complete"
    return True, details


def write_module_manifest(
    output_dir: str | Path,
    *,
    stage_name: str,
    required_outputs: Sequence[str],
    upstream_dir: str | Path | None = None,
) -> Path:
    """Validate a module and record its artifact inventory without hashes."""
    output = Path(output_dir).resolve()
    output.mkdir(parents=True, exist_ok=True)
    missing = validate_required_outputs(output, required_outputs)
    invalid = _invalid_required_artifacts(output, required_outputs)
    artifacts = [
        {"name": path.name, "size_bytes": path.stat().st_size}
        for path in sorted(output.iterdir())
        if path.is_file() and path.name != MODULE_MANIFEST
    ]
    stage_prefix = str(stage_name).split("_", 1)[0]
    downstream_stage = stage_prefix.isdigit() and int(stage_prefix) > 1
    invariant_ready = True
    invariant_details: dict[str, Any] | None = None
    if downstream_stage and INVARIANT_CHECKS_FILENAME not in missing:
        invariant_path = output / INVARIANT_CHECKS_FILENAME
        try:
            invariant_payload = json.loads(invariant_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            invariant_ready = False
            invariant_details = {"reason": f"invariant report is unreadable: {exc}"}
        else:
            invariant_ready, invariant_details = validate_invariant_report(
                invariant_payload, expected_stage_name=stage_name
            )
    elif downstream_stage:
        invariant_ready = False
        invariant_details = {"reason": "invariant_checks.json is missing"}

    status = "ready"
    if missing:
        status = "missing_required_outputs"
    elif invalid:
        status = "invalid_required_outputs"
    elif not invariant_ready:
        status = "invariant_failure"
    manifest = {
        "version": 1,
        "stage_name": stage_name,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "status": status,
        "required_outputs": list(required_outputs),
        "missing_outputs": missing,
        "invalid_outputs": invalid,
        "upstream_results_dir": (
            str(Path(upstream_dir).expanduser().resolve()) if upstream_dir else None
        ),
        "artifacts": artifacts,
        "invariant_checks": invariant_details,
    }
    path = write_json(output / MODULE_MANIFEST, manifest)
    if missing:
        raise ArtifactContractError(
            "analysis module did not produce required outputs: " + ", ".join(missing)
        )
    if invalid:
        raise ArtifactContractError(f"analysis module produced unreadable required outputs: {invalid}")
    if not invariant_ready:
        failed = (invariant_details or {}).get("failed_categories") or []
        suffix = f": {', '.join(failed)}" if failed else ""
        raise ArtifactContractError(
            "analysis module failed deterministic execution invariants" + suffix
        )
    return path
