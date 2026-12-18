"""Real, bounded single-cell analysis adapters.

These adapters deliberately expose fixed analysis operations rather than a
generic Python executor. Every operation reads/writes an AnnData artifact,
checks that paths stay inside the configured workspace, and returns measured
metadata that can be audited by the run archive.
"""

from __future__ import annotations

import json
import os
import platform
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Iterable, List

from ai_scientist.tools.base_tool import BaseTool


def _workspace_roots() -> list[Path]:
    configured = os.environ.get("AI_SCIENTIST_TOOL_ROOTS", "")
    roots = [Path(item).expanduser().resolve() for item in configured.split(os.pathsep) if item]
    roots.extend(
        [
            Path(os.environ.get("AI_SCIENTIST_WORKSPACE_ROOT", Path.cwd())).resolve(),
            Path(os.environ.get("AI_SCIENTIST_ROOT", Path.cwd())).resolve(),
        ]
    )
    unique: list[Path] = []
    for root in roots:
        if root not in unique:
            unique.append(root)
    return unique


def _safe_path(value: str, *, must_exist: bool, suffixes: Iterable[str]) -> Path:
    if not value or not isinstance(value, str):
        raise ValueError("path must be a non-empty string")
    candidate = Path(value).expanduser()
    if not candidate.is_absolute():
        candidate = Path.cwd() / candidate
    candidate = candidate.resolve()
    if not any(candidate == root or root in candidate.parents for root in _workspace_roots()):
        raise PermissionError(f"path is outside configured tool workspace: {candidate}")
    if candidate.suffix.lower() not in {suffix.lower() for suffix in suffixes}:
        raise ValueError(f"expected one of {sorted(suffixes)}: {candidate.name}")
    if must_exist and not candidate.is_file():
        raise FileNotFoundError(candidate)
    # Deliberately do not reject large biological files by byte count.  Matrix
    # size and memory strategy are format- and operation-specific: metadata
    # inspection can use backed reads, while transformations may stream or fail
    # with an explicit resource error from the underlying library.
    candidate.parent.mkdir(parents=True, exist_ok=True)
    return candidate


def _load_anndata(path: Path):
    import anndata as ad

    return ad.read_h5ad(path)


def _write_h5ad(adata: Any, path: Path) -> None:
    """Write portable H5AD files across pandas/anndata string defaults."""
    import anndata as ad

    settings = getattr(ad, "settings", None)
    if (
        settings is not None
        and hasattr(settings, "allow_write_nullable_strings")
        and settings.allow_write_nullable_strings is None
    ):
        # pandas <3 defaults infer_string to False, while anndata >=0.13
        # requires an explicit policy when a source H5AD contains StringArray
        # columns. The legacy-compatible representation is readable by both
        # old and new anndata releases.
        settings.allow_write_nullable_strings = False
    adata.write_h5ad(path)


def _is_count_like(matrix: Any) -> bool:
    """Return whether a matrix is finite, non-negative, and integer-like."""
    import numpy as np

    values = matrix.data if hasattr(matrix, "data") and hasattr(matrix, "tocsr") else np.asarray(matrix).reshape(-1)
    values = np.asarray(values)
    if values.size == 0:
        return True
    # A bounded deterministic sample avoids duplicating a very large dense
    # biological matrix solely to validate its statistical representation.
    if values.size > 1_000_000:
        positions = np.linspace(0, values.size - 1, 1_000_000, dtype=np.int64)
        values = values[positions]
    return bool(
        np.isfinite(values).all()
        and np.min(values) >= 0
        and np.allclose(values, np.rint(values), rtol=0.0, atol=1e-4)
    )


def _summary(adata: Any, path: Path) -> Dict[str, Any]:
    return {
        "path": str(path),
        "n_obs": int(adata.n_obs),
        "n_vars": int(adata.n_vars),
        "obs_columns": [str(item) for item in adata.obs.columns],
        "var_columns": [str(item) for item in adata.var.columns],
        "obsm_keys": sorted(str(item) for item in adata.obsm.keys()),
        "layers": sorted(str(item) for item in adata.layers.keys()),
        "uns_keys": sorted(str(item) for item in adata.uns.keys()),
    }


class InspectAnnDataTool(BaseTool):
    telemetry_kind = "analysis_tool"

    def __init__(self):
        super().__init__(
            "InspectAnnData",
            "Read an h5ad file in backed mode and return measured dimensions and available metadata.",
            [{"name": "input_path", "type": "str", "description": "Workspace-relative or absolute h5ad path."}],
        )

    def use_tool(self, input_path: str) -> Dict[str, Any]:
        path = _safe_path(input_path, must_exist=True, suffixes=(".h5ad",))
        started = time.perf_counter()
        import anndata as ad
        adata = ad.read_h5ad(path, backed="r")
        result = _summary(adata, path)
        result["duration_s"] = time.perf_counter() - started
        result["implementation"] = "anndata.read_h5ad"
        return result


class InspectTabularDataTool(BaseTool):
    telemetry_kind = "analysis_tool"

    def __init__(self):
        super().__init__(
            "InspectTabularData",
            (
                "Inspect a real CSV/TSV table without changing it. Returns the "
                "header, inferred dtypes, bounded sample values, and measured file size. "
                "Optionally profiles one declared identifier and one categorical/outcome "
                "column across the full table for feasibility and overlap checks."
            ),
            [
                {
                    "name": "input_path",
                    "type": "str",
                    "description": "Workspace-relative or absolute CSV/TSV path, optionally gzip-compressed.",
                },
                {
                    "name": "sample_rows",
                    "type": "int",
                    "description": "Number of rows to inspect; capped by the adapter.",
                    "default": 5,
                },
                {
                    "name": "identifier_column",
                    "type": "str",
                    "description": "Optional identifier column to scan for unique values and missingness.",
                    "default": "",
                },
                {
                    "name": "profile_column",
                    "type": "str",
                    "description": "Optional categorical or outcome column for full-table value counts.",
                    "default": "",
                },
            ],
        )

    def use_tool(
        self,
        input_path: str,
        sample_rows: int = 5,
        identifier_column: str = "",
        profile_column: str = "",
    ) -> Dict[str, Any]:
        import pandas as pd

        path = _safe_path(
            input_path,
            must_exist=True,
            suffixes=(".csv", ".tsv", ".txt", ".gz"),
        )
        max_rows = int(os.environ.get("AI_SCIENTIST_TOOL_MAX_PREVIEW_ROWS", "100"))
        requested_rows = int(sample_rows)
        if requested_rows < 1 or requested_rows > max_rows:
            raise ValueError(f"sample_rows must be between 1 and {max_rows}")
        lower_name = path.name.lower()
        separator = "\t" if lower_name.endswith((".tsv", ".tsv.gz")) else ","
        started = time.perf_counter()
        table = pd.read_csv(path, sep=separator, nrows=requested_rows)
        result = {
            "path": str(path),
            "file_size_bytes": int(path.stat().st_size),
            "sample_row_count": int(len(table)),
            "columns": [str(column) for column in table.columns],
            "dtypes": {str(column): str(dtype) for column, dtype in table.dtypes.items()},
            "sample_values": {
                str(column): [None if pd.isna(value) else str(value) for value in values]
                for column, values in table.to_dict(orient="list").items()
            },
            "implementation": "pandas.read_csv(nrows=bounded)",
            "duration_s": time.perf_counter() - started,
        }
        scan_columns = list(
            dict.fromkeys(
                column
                for column in (identifier_column, profile_column)
                if str(column).strip()
            )
        )
        missing_columns = [column for column in scan_columns if column not in table.columns]
        if missing_columns:
            raise ValueError(
                "profile columns are absent from table: " + ", ".join(missing_columns)
            )
        if scan_columns:
            unique_identifiers: set[str] = set()
            identifier_missing = 0
            profile_counts: Counter[str] = Counter()
            scanned_rows = 0
            chunk_size = int(
                os.environ.get("AI_SCIENTIST_TOOL_PROFILE_CHUNK_ROWS", "100000")
            )
            for chunk in pd.read_csv(
                path,
                sep=separator,
                usecols=scan_columns,
                chunksize=chunk_size,
                low_memory=False,
            ):
                scanned_rows += int(len(chunk))
                if identifier_column:
                    values = chunk[identifier_column]
                    identifier_missing += int(values.isna().sum())
                    normalized = values.dropna().astype(str).str.strip()
                    identifier_missing += int((normalized == "").sum())
                    unique_identifiers.update(value for value in normalized if value)
                if profile_column:
                    profile_counts.update(
                        "<MISSING>" if pd.isna(value) else str(value)
                        for value in chunk[profile_column]
                    )
            result["profiled_row_count"] = scanned_rows
            if identifier_column:
                max_unique = int(
                    os.environ.get("AI_SCIENTIST_TOOL_MAX_RETURNED_IDS", "5000")
                )
                result["identifier_profile"] = {
                    "column": identifier_column,
                    "missing_rows": identifier_missing,
                    "unique_nonempty_count": len(unique_identifiers),
                    "unique_values": (
                        sorted(unique_identifiers)
                        if len(unique_identifiers) <= max_unique
                        else []
                    ),
                    "unique_values_omitted": len(unique_identifiers) > max_unique,
                }
            if profile_column:
                result["column_profile"] = {
                    "column": profile_column,
                    "value_counts": dict(profile_counts.most_common()),
                }
            result["duration_s"] = time.perf_counter() - started
        return result


class ScanpyQCTool(BaseTool):
    telemetry_kind = "analysis_tool"

    def __init__(self):
        super().__init__(
            "ScanpyQC",
            "Run real Scanpy cell/gene QC, mitochondrial percentage filtering, and write a new h5ad artifact.",
            [
                {"name": "input_path", "type": "str", "description": "Input h5ad path."},
                {"name": "output_path", "type": "str", "description": "Output h5ad path; input is never overwritten."},
                {"name": "min_genes", "type": "int", "description": "Minimum detected genes per cell.", "default": 200},
                {"name": "max_genes", "type": "int", "description": "Maximum detected genes; 0 disables this filter.", "default": 0},
                {"name": "max_mito_pct", "type": "number", "description": "Maximum mitochondrial percentage.", "default": 20.0},
            ],
        )

    def use_tool(self, input_path: str, output_path: str, min_genes: int = 200, max_genes: int = 0, max_mito_pct: float = 20.0) -> Dict[str, Any]:
        import scanpy as sc

        source = _safe_path(input_path, must_exist=True, suffixes=(".h5ad",))
        target = _safe_path(output_path, must_exist=False, suffixes=(".h5ad",))
        if source == target:
            raise ValueError("output_path must differ from input_path")
        started = time.perf_counter()
        adata = _load_anndata(source)
        count_source = "X"
        if adata.raw is not None:
            # QC must use measured counts when X contains a normalized/scaled
            # representation. Keep all recorded obs and raw gene identifiers.
            adata = adata.raw.to_adata()
            count_source = "raw"
        initial = _summary(adata, source)
        gene_names = adata.var_names.astype(str)
        adata.var["mt"] = gene_names.str.upper().str.startswith("MT-")
        has_mito = bool(adata.var["mt"].any())
        if has_mito:
            sc.pp.calculate_qc_metrics(
                adata,
                qc_vars=["mt"],
                percent_top=None,
                inplace=True,
                log1p=False,
            )
            mito = adata.obs["pct_counts_mt"] <= float(max_mito_pct)
        else:
            # Some CellxGene exports store Ensembl IDs in var_names and keep
            # human-readable gene symbols in var[feature_name]. There is still
            # a valid gene-detection QC metric even when mitochondrial symbols
            # cannot be resolved.
            matrix = adata.X
            if hasattr(matrix, "getnnz"):
                detected = matrix.getnnz(axis=1)
            else:
                import numpy as np

                detected = np.count_nonzero(np.asarray(matrix), axis=1)
            adata.obs["n_genes_by_counts"] = detected
            adata.obs["pct_counts_mt"] = 0.0
            import numpy as np

            mito = np.ones(adata.n_obs, dtype=bool)
        keep = adata.obs["n_genes_by_counts"] >= int(min_genes)
        if int(max_genes) > 0:
            keep &= adata.obs["n_genes_by_counts"] <= int(max_genes)
        keep &= mito
        adata = adata[keep].copy()
        sc.pp.filter_genes(adata, min_cells=1)
        _write_h5ad(adata, target)
        result = _summary(adata, target)
        result.update(
            {
                "implementation": "scanpy.pp.calculate_qc_metrics+filter_cells+filter_genes",
                "initial": initial,
                "removed_cells": initial["n_obs"] - result["n_obs"],
                "count_source": count_source,
                "mitochondrial_genes_detected": int(adata.var["mt"].sum()),
                "duration_s": time.perf_counter() - started,
            }
        )
        return result


class ScanpyPreprocessTool(BaseTool):
    telemetry_kind = "analysis_tool"

    def __init__(self):
        super().__init__(
            "ScanpyPreprocess",
            "Run Scanpy normalization, log1p, HVG selection, scaling, PCA, neighbors, and Leiden clustering on an h5ad artifact.",
            [
                {"name": "input_path", "type": "str", "description": "Input h5ad path."},
                {"name": "output_path", "type": "str", "description": "Output h5ad path; input is never overwritten."},
                {"name": "batch_key", "type": "str", "description": "obs column for batch-aware HVG selection; empty disables it.", "default": ""},
                {"name": "n_top_genes", "type": "int", "description": "Number of highly variable genes.", "default": 2000},
                {"name": "n_pcs", "type": "int", "description": "Number of principal components.", "default": 30},
                {"name": "n_neighbors", "type": "int", "description": "Number of neighbors.", "default": 15},
                {"name": "resolution", "type": "number", "description": "Leiden clustering resolution.", "default": 1.0},
                {"name": "random_seed", "type": "int", "description": "Deterministic random seed.", "default": 0},
            ],
        )

    def use_tool(self, input_path: str, output_path: str, batch_key: str = "", n_top_genes: int = 2000, n_pcs: int = 30, n_neighbors: int = 15, resolution: float = 1.0, random_seed: int = 0) -> Dict[str, Any]:
        from ai_scientist.shared_preprocessing import cached_preprocess

        source = _safe_path(input_path, must_exist=True, suffixes=(".h5ad",))
        target = _safe_path(output_path, must_exist=False, suffixes=(".h5ad",))
        if source == target:
            raise ValueError("output_path must differ from input_path")
        maximum_genes = int(os.environ.get("AI_SCIENTIST_PREPROCESS_MAX_GENES", "0"))
        if maximum_genes and int(n_top_genes) > maximum_genes:
            raise ValueError(f"Preprocessing resource budget allows at most {maximum_genes} HVGs; the primary sparse count dataset retains all genes")
        maximum_rows = int(os.environ.get("AI_SCIENTIST_PREPROCESS_MAX_OBS", "0"))
        if maximum_rows:
            import anndata as ad
            inspected = ad.read_h5ad(source, backed="r")
            try:
                if inspected.n_obs > maximum_rows:
                    raise ValueError(f"Preprocessing input exceeds the fixed {maximum_rows}-observation budget; use the declared bounded dataset")
            finally:
                inspected.file.close()
        parameters = dict(batch_key=batch_key, n_top_genes=int(n_top_genes), n_pcs=int(n_pcs),
                          n_neighbors=int(n_neighbors), resolution=float(resolution), random_seed=int(random_seed))
        return cached_preprocess(source, target, parameters,
            lambda destination: self._compute(str(source), str(destination), **parameters))

    def _compute(self, input_path: str, output_path: str, batch_key: str = "", n_top_genes: int = 2000, n_pcs: int = 30, n_neighbors: int = 15, resolution: float = 1.0, random_seed: int = 0) -> Dict[str, Any]:
        import scanpy as sc

        source = _safe_path(input_path, must_exist=True, suffixes=(".h5ad",))
        target = _safe_path(output_path, must_exist=False, suffixes=(".h5ad",))
        if source == target:
            raise ValueError("output_path must differ from input_path")
        started = time.perf_counter()
        adata = _load_anndata(source)
        count_source = "X"
        if adata.raw is not None:
            # Scanpy normalization must start from measured counts. Many public
            # h5ad files keep scaled values in X and integer counts in raw.
            adata = adata.raw.to_adata()
            count_source = "raw"
        if batch_key and batch_key not in adata.obs:
            raise ValueError(f"batch_key not found in obs: {batch_key}")
        if adata.n_obs < 4 or adata.n_vars < 4:
            raise ValueError("ScanpyPreprocess requires at least 4 cells and 4 genes")
        if not _is_count_like(adata.X):
            raise ValueError(
                "ScanpyPreprocess requires finite non-negative count-like input; "
                "use the ScanpyQC artifact rather than a normalized/scaled artifact"
            )
        # Preserve the measured input counts through HVG subsetting so a
        # downstream count model can consume this artifact without mistaking
        # scaled X for counts.
        adata.layers["counts"] = adata.X.copy()
        sc.pp.normalize_total(adata, target_sum=1e4)
        sc.pp.log1p(adata)
        kwargs: Dict[str, Any] = {"n_top_genes": min(int(n_top_genes), int(adata.n_vars)), "flavor": "seurat"}
        if batch_key:
            kwargs["batch_key"] = batch_key
        sc.pp.highly_variable_genes(adata, **kwargs)
        if bool(adata.var["highly_variable"].any()):
            adata = adata[:, adata.var["highly_variable"]].copy()
        sc.pp.scale(adata, max_value=10)
        n_pcs_actual = max(2, min(int(n_pcs), int(adata.n_obs) - 1, int(adata.n_vars) - 1))
        from ai_scientist.shared_preprocessing import pca
        pca_backend = pca(adata, n_pcs_actual, random_seed)
        n_neighbors_actual = max(2, min(int(n_neighbors), int(adata.n_obs) - 1))
        sc.pp.neighbors(adata, n_neighbors=n_neighbors_actual, n_pcs=n_pcs_actual, random_state=int(random_seed))
        leiden_backend = os.environ.get("AI_SCIENTIST_LEIDEN_BACKEND", "leidenalg")
        leiden_options = {"flavor": "igraph", "n_iterations": 2, "directed": False} if leiden_backend == "igraph" else {}
        sc.tl.leiden(adata, resolution=float(resolution), random_state=int(random_seed), key_added="leiden", **leiden_options)
        _write_h5ad(adata, target)
        result = _summary(adata, target)
        result.update(
            {
                "implementation": "scanpy.pp.normalize_total+log1p+highly_variable_genes+scale+tl.pca+pp.neighbors+tl.leiden",
                "n_pcs": n_pcs_actual,
                "n_neighbors": n_neighbors_actual,
                "pca_backend": pca_backend,
                "leiden_backend": leiden_backend,
                "count_source": count_source,
                "duration_s": time.perf_counter() - started,
            }
        )
        return result


class HarmonyIntegrationTool(BaseTool):
    telemetry_kind = "analysis_tool"
    def __init__(self):
        super().__init__("HarmonyIntegration", "Compute a Harmony-corrected embedding from PCA coordinates and a batch column.", [
            {"name":"input_path","type":"str","description":"Input h5ad with obsm['X_pca']."},
            {"name":"output_path","type":"str","description":"Output h5ad path."},
            {"name":"batch_key","type":"str","description":"obs batch column."},
            {"name":"random_seed","type":"int","description":"Random seed.","default":0},
        ])
    def use_tool(self, input_path: str, output_path: str, batch_key: str, random_seed: int = 0) -> Dict[str, Any]:
        import numpy as np
        source=_safe_path(input_path,must_exist=True,suffixes=(".h5ad",)); target=_safe_path(output_path,must_exist=False,suffixes=(".h5ad",))
        if source==target: raise ValueError("output_path must differ from input_path")
        adata=_load_anndata(source)
        if "X_pca" not in adata.obsm: raise ValueError("HarmonyIntegration requires obsm['X_pca']")
        if batch_key not in adata.obs: raise ValueError(f"batch_key not found in obs: {batch_key}")
        try: import harmonypy as hm
        except ImportError as exc: raise RuntimeError("HarmonyIntegration requires harmonypy") from exc
        ho=hm.run_harmony(np.asarray(adata.obsm["X_pca"]), adata.obs, batch_key, random_state=int(random_seed))
        adata.obsm["X_harmony"]=np.asarray(ho.Z_corr).T
        _write_h5ad(adata,target)
        return {"path":str(target),"n_obs":int(adata.n_obs),"n_vars":int(adata.n_vars),"embedding":"X_harmony","batch_key":batch_key,"implementation":"harmonypy.run_harmony"}


class PseudobulkDonorSummaryTool(BaseTool):
    telemetry_kind = "analysis_tool"
    def __init__(self):
        super().__init__("PseudobulkDonorSummary", "Aggregate observed expression to donor/sample units and write a CSV.", [
            {"name":"input_path","type":"str","description":"Input h5ad."},{"name":"output_path","type":"str","description":"Output CSV path."},
            {"name":"unit_column","type":"str","description":"obs donor/sample identifier."},{"name":"feature_names","type":"array","description":"Optional feature names; empty uses first features.","default":[]},
        ])
    def use_tool(self,input_path:str,output_path:str,unit_column:str,feature_names:list|None=None)->Dict[str,Any]:
        import pandas as pd, numpy as np
        source=_safe_path(input_path,must_exist=True,suffixes=(".h5ad",)); target=_safe_path(output_path,must_exist=False,suffixes=(".csv",".tsv"))
        adata=_load_anndata(source)
        if unit_column not in adata.obs: raise ValueError(f"unit_column not found in obs: {unit_column}")
        names=[str(x) for x in (feature_names or list(adata.var_names[:min(50,adata.n_vars)]))]
        missing=[x for x in names if x not in adata.var_names]
        if missing: raise ValueError("feature_names not found: "+", ".join(missing[:10]))
        matrix=adata[:,names].X; matrix=matrix.toarray() if hasattr(matrix,"toarray") else np.asarray(matrix)
        frame=pd.DataFrame(matrix,columns=names); frame.insert(0,unit_column,adata.obs[unit_column].astype("string").to_numpy())
        out=frame.groupby(unit_column,dropna=False,sort=True)[names].mean().reset_index(); out.to_csv(target,index=False)
        return {"path":str(target),"n_units":int(len(out)),"n_features":len(names),"unit_column":unit_column,"implementation":"pandas groupby mean on observed cells"}


class CompositionAnalysisTool(BaseTool):
    telemetry_kind = "analysis_tool"
    def __init__(self):
        super().__init__("CompositionAnalysis", "Create an observed unit-by-label count and proportion table.", [
            {"name":"input_path","type":"str","description":"Input h5ad."},{"name":"output_path","type":"str","description":"Output CSV path."},
            {"name":"unit_column","type":"str","description":"Donor/sample column."},{"name":"label_column","type":"str","description":"Cell type/cluster column."},
        ])
    def use_tool(self,input_path:str,output_path:str,unit_column:str,label_column:str)->Dict[str,Any]:
        import pandas as pd
        source=_safe_path(input_path,must_exist=True,suffixes=(".h5ad",)); target=_safe_path(output_path,must_exist=False,suffixes=(".csv",".tsv")); adata=_load_anndata(source)
        for c in (unit_column,label_column):
            if c not in adata.obs: raise ValueError(f"column not found in obs: {c}")
        counts=pd.crosstab(adata.obs[unit_column],adata.obs[label_column],dropna=False); props=counts.div(counts.sum(axis=1).replace(0,pd.NA),axis=0)
        out=counts.add_suffix("__count").join(props.add_suffix("__proportion")); out.reset_index().to_csv(target,index=False)
        return {"path":str(target),"n_units":int(len(out)),"n_labels":int(counts.shape[1]),"unit_column":unit_column,"label_column":label_column,"implementation":"pandas crosstab"}


class SpatialSectionAuditTool(BaseTool):
    telemetry_kind = "analysis_tool"
    def __init__(self):
        super().__init__("SpatialSectionAudit", "Audit donor/section/puck nesting and coordinate availability in an h5ad.", [
            {"name":"input_path","type":"str","description":"Input h5ad."},{"name":"unit_columns","type":"array","description":"Nested metadata columns to audit.","default":[]},
        ])
    def use_tool(self,input_path:str,unit_columns:list|None=None)->Dict[str,Any]:
        adata=_load_anndata(_safe_path(input_path,must_exist=True,suffixes=(".h5ad",))); columns=[str(x) for x in (unit_columns or ["donor_id","sample_id","section_id","puck_id"])]
        present=[c for c in columns if c in adata.obs]; absent=[c for c in columns if c not in adata.obs]
        levels={c:{"n_unique":int(adata.obs[c].nunique(dropna=True)),"missing":int(adata.obs[c].isna().sum())} for c in present}
        coords=[str(k) for k in adata.obsm.keys() if str(k).lower() in {"spatial","x_spatial","coordinates"}]
        return {"path":str(_safe_path(input_path,must_exist=True,suffixes=(".h5ad",))),"n_obs":int(adata.n_obs),"columns_present":present,"columns_absent":absent,"levels":levels,"coordinate_keys":coords,"has_coordinates":bool(coords),"implementation":"AnnData obs nesting audit"}


class ScanpyDifferentialExpressionTool(BaseTool):
    telemetry_kind = "analysis_tool"

    def __init__(self):
        super().__init__(
            "ScanpyDifferentialExpression",
            (
                "Run descriptive Scanpy rank_genes_groups on a declared observed-cell "
                "subset and write a JSON table of measured differential-expression "
                "results. Count inputs are normalized and log-transformed by the adapter."
            ),
            [
                {"name": "input_path", "type": "str", "description": "Input h5ad path."},
                {"name": "output_path", "type": "str", "description": "Output JSON path."},
                {"name": "groupby", "type": "str", "description": "obs column defining groups."},
                {"name": "group", "type": "str", "description": "Specific group; empty means all groups.", "default": ""},
                {"name": "subset_column", "type": "str", "description": "Optional obs column used to select a biological cell subset.", "default": ""},
                {"name": "subset_value", "type": "str", "description": "Required category value when subset_column is set.", "default": ""},
                {"name": "method", "type": "str", "description": "Scanpy DE method.", "default": "wilcoxon"},
                {"name": "n_genes", "type": "int", "description": "Number of genes per group.", "default": 50},
            ],
        )

    def use_tool(
        self,
        input_path: str,
        output_path: str,
        groupby: str,
        group: str = "",
        subset_column: str = "",
        subset_value: str = "",
        method: str = "wilcoxon",
        n_genes: int = 50,
    ) -> Dict[str, Any]:
        import numpy as np
        import scanpy as sc

        source = _safe_path(input_path, must_exist=True, suffixes=(".h5ad",))
        target = _safe_path(output_path, must_exist=False, suffixes=(".json",))
        started = time.perf_counter()
        adata = _load_anndata(source)
        if groupby not in adata.obs:
            raise ValueError(f"groupby not found in obs: {groupby}")
        if bool(subset_column) != bool(subset_value):
            raise ValueError(
                "subset_column and subset_value must be supplied together"
            )
        if subset_column:
            if subset_column not in adata.obs:
                raise ValueError(f"subset_column not found in obs: {subset_column}")
            keep = adata.obs[subset_column].astype(str) == str(subset_value)
            if not bool(keep.any()):
                raise ValueError(
                    f"subset has no cells: {subset_column}={subset_value!r}"
                )
            adata = adata[keep].copy()

        expression_source = "X"
        transformed = False
        if "counts" in adata.layers and _is_count_like(adata.layers["counts"]):
            adata.X = adata.layers["counts"].copy()
            expression_source = "layer:counts"
        elif adata.raw is not None and _is_count_like(adata.raw.X):
            adata = adata.raw.to_adata()
            expression_source = "raw"
        if _is_count_like(adata.X):
            sc.pp.normalize_total(adata, target_sum=1e4)
            sc.pp.log1p(adata)
            transformed = True
        else:
            values = adata.X.data if hasattr(adata.X, "data") else np.asarray(adata.X)
            if np.asarray(values).size and float(np.nanmin(values)) < 0:
                raise ValueError(
                    "ScanpyDifferentialExpression received scaled values without a "
                    "count layer or raw counts; use the ScanpyQC artifact"
                )

        group_counts = adata.obs[groupby].astype(str).value_counts()
        if len(group_counts) < 2:
            raise ValueError("differential expression requires at least two groups")
        if group and group not in set(group_counts.index):
            raise ValueError(f"group not found in {groupby}: {group}")
        adata.obs[groupby] = adata.obs[groupby].astype("category")
        sc.tl.rank_genes_groups(adata, groupby=groupby, method=method, n_genes=int(n_genes))
        groups = [group] if group else [str(item) for item in adata.obs[groupby].cat.categories]
        rows: List[Dict[str, Any]] = []
        for current_group in groups:
            table = sc.get.rank_genes_groups_df(adata, group=current_group)
            rows.extend(table.replace({float("nan"): None}).to_dict(orient="records"))
        payload = {
            "implementation": "scanpy.tl.rank_genes_groups+scanpy.get.rank_genes_groups_df",
            "input_path": str(source),
            "groupby": groupby,
            "groups": groups,
            "subset": (
                {"column": subset_column, "value": subset_value}
                if subset_column
                else None
            ),
            "group_cell_counts": {
                str(key): int(value) for key, value in group_counts.items()
            },
            "expression_source": expression_source,
            "normalized_log1p_by_adapter": transformed,
            "rows": rows,
            "duration_s": time.perf_counter() - started,
        }
        target.write_text(json.dumps(payload, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
        return {
            "output_path": str(target),
            "groupby": groupby,
            "groups": groups,
            "subset": payload["subset"],
            "group_cell_counts": payload["group_cell_counts"],
            "expression_source": expression_source,
            "normalized_log1p_by_adapter": transformed,
            "row_count": len(rows),
            "duration_s": payload["duration_s"],
            "implementation": payload["implementation"],
        }


class ScVIIntegrationTool(BaseTool):
    telemetry_kind = "analysis_tool"

    def __init__(self):
        super().__init__(
            "ScVIIntegration",
            (
                "Train scVI on finite non-negative measured counts using a declared "
                "batch key and write an h5ad with X_scVI. Prefer the ScanpyQC output; "
                "a preprocessed artifact is valid only when it retains a counts layer."
            ),
            [
                {"name": "input_path", "type": "str", "description": "Input h5ad path."},
                {"name": "output_path", "type": "str", "description": "Output h5ad path; input is never overwritten."},
                {"name": "batch_key", "type": "str", "description": "obs column used for batch correction."},
                {"name": "n_latent", "type": "int", "description": "Latent dimensionality.", "default": 10},
                {"name": "max_epochs", "type": "int", "description": "Training epochs.", "default": 20},
                {"name": "random_seed", "type": "int", "description": "Deterministic random seed.", "default": 0},
            ],
        )

    def use_tool(self, input_path: str, output_path: str, batch_key: str, n_latent: int = 10, max_epochs: int = 20, random_seed: int = 0) -> Dict[str, Any]:
        try:
            import scvi
            import torch
        except ImportError as exc:
            raise RuntimeError("ScVIIntegration requires installed scvi-tools") from exc

        source = _safe_path(input_path, must_exist=True, suffixes=(".h5ad",))
        target = _safe_path(output_path, must_exist=False, suffixes=(".h5ad",))
        if source == target:
            raise ValueError("output_path must differ from input_path")
        max_allowed_epochs = int(os.environ.get("AI_SCIENTIST_TOOL_MAX_EPOCHS", "100"))
        if not 1 <= int(max_epochs) <= max_allowed_epochs:
            raise ValueError(
                f"max_epochs must be between 1 and {max_allowed_epochs} for this adapter"
            )
        if not 2 <= int(n_latent) <= 128:
            raise ValueError("n_latent must be between 2 and 128")
        started = time.perf_counter()
        adata = _load_anndata(source)
        count_source = "X"
        setup_layer = None
        if "counts" in adata.layers and _is_count_like(adata.layers["counts"]):
            count_source = "layer:counts"
            setup_layer = "counts"
        elif adata.raw is not None and _is_count_like(adata.raw.X):
            # scVI requires count-like input. Public single-cell h5ad files
            # commonly keep normalized values in X and measured counts in raw.
            # Prefer the recorded raw matrix while preserving the same cells and
            # observation metadata.
            adata = adata.raw.to_adata()
            count_source = "raw"
        elif not _is_count_like(adata.X):
            raise ValueError(
                "ScVIIntegration requires finite non-negative count-like values. "
                "The selected artifact has neither a valid counts layer, valid raw "
                "counts, nor count-like X; pass the ScanpyQC output instead of a "
                "normalized/scaled artifact."
            )
        if batch_key not in adata.obs:
            raise ValueError(f"batch_key not found in obs: {batch_key}")
        scvi.settings.seed = int(random_seed)
        scvi.model.SCVI.setup_anndata(
            adata,
            batch_key=batch_key,
            layer=setup_layer,
        )
        model = scvi.model.SCVI(adata, n_latent=int(n_latent))
        model.train(max_epochs=int(max_epochs), accelerator="gpu" if torch.cuda.is_available() else "cpu")
        adata.obsm["X_scVI"] = model.get_latent_representation()
        _write_h5ad(adata, target)
        result = _summary(adata, target)
        result.update(
            {
                "implementation": "scvi.model.SCVI.setup_anndata+train+get_latent_representation",
                "batch_key": batch_key,
                "n_latent": int(n_latent),
                "max_epochs": int(max_epochs),
                "device": "cuda" if torch.cuda.is_available() else "cpu",
                "count_source": count_source,
                "duration_s": time.perf_counter() - started,
            }
        )
        return result


def single_cell_tools() -> list[BaseTool]:
    """Return all installed/declared single-cell adapters in stable order."""
    return [
        InspectAnnDataTool(),
        InspectTabularDataTool(),
        ScanpyQCTool(),
        ScanpyPreprocessTool(),
        ScanpyDifferentialExpressionTool(),
        ScVIIntegrationTool(),
        HarmonyIntegrationTool(),
        PseudobulkDonorSummaryTool(),
        CompositionAnalysisTool(),
        SpatialSectionAuditTool(),
    ]
