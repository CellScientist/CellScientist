import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd

from ai_scientist.analysis_runtime import (
    ArtifactContractError,
    initialize_artifact_catalog,
    load_analysis_inputs,
    merge_donor_matrix,
    resolve_feature_indices,
    resolve_feature_matches,
    resolve_feature_sources,
    extract_feature_matrix,
    extract_obsm_matrix,
    collection_invariant,
    exact_invariant,
    register_stage_artifacts,
    kmedoids_fit_predict,
    lifelines_summary_row,
    run_patient_bootstrap,
    save_bootstrap_result,
    write_experiment_index,
    write_invariant_checks,
    write_json,
    write_module_manifest,
)


class AnalysisRuntimeTest(unittest.TestCase):
    @staticmethod
    def _write_passing_invariants(root: Path, stage_name: str) -> None:
        write_invariant_checks(
            root,
            stage_name=stage_name,
            checks=[
                exact_invariant("frozen_estimand", "effect", "effect"),
                collection_invariant(
                    "analysis_unit_lineage", ["p1", "p2"], ["p2", "p1"]
                ),
                collection_invariant(
                    "partition_lineage",
                    [["p1", "train"], ["p2", "test"]],
                    [["p2", "test"], ["p1", "train"]],
                ),
            ],
        )

    def test_merge_donor_matrix_reuses_existing_columns_without_suffixes(self):
        table = pd.DataFrame(
            {
                "donor_id": ["d1", "d2"],
                "cell_type_prop_T": [0.2, 0.8],
            }
        )
        merged = merge_donor_matrix(
            table,
            np.array([[0.2, 1.0], [0.8, 2.0]]),
            ["d1", "d2"],
            ["cell_type_prop_T", "cell_type_prop_B"],
        )
        self.assertEqual(
            [c for c in merged.columns if "cell_type_prop" in c],
            ["cell_type_prop_T", "cell_type_prop_B"],
        )
        self.assertNotIn("cell_type_prop_T_x", merged.columns)
        self.assertEqual(merged["cell_type_prop_B"].tolist(), [1.0, 2.0])

    def test_merge_donor_matrix_rejects_mismatched_donors(self):
        table = pd.DataFrame({"donor_id": ["d1", "d2"]})
        with self.assertRaisesRegex(ValueError, "IDs do not match"):
            merge_donor_matrix(table, np.ones((2, 1)), ["d1", "d3"], ["x"])

    def test_logical_artifact_loader_uses_catalog_not_embedded_paths(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "measured.json"
            source.write_text('{"value": 7}', encoding="utf-8")
            catalog = initialize_artifact_catalog(root / "artifact_catalog.json")
            register_stage_artifacts(
                catalog,
                {"measured": {"path": str(source), "format": "json", "producer": "Stage1A"}},
            )
            with mock.patch.dict(os.environ, {"AI_SCIENTIST_ARTIFACT_CATALOG": str(catalog)}):
                self.assertEqual(
                    load_analysis_inputs(["measured"]), {"measured": {"value": 7}}
                )

    def test_logical_artifact_loader_rejects_unregistered_name(self):
        with tempfile.TemporaryDirectory() as tmp:
            catalog = initialize_artifact_catalog(Path(tmp) / "artifact_catalog.json")
            with mock.patch.dict(os.environ, {"AI_SCIENTIST_ARTIFACT_CATALOG": str(catalog)}):
                with self.assertRaisesRegex(ArtifactContractError, "not registered"):
                    load_analysis_inputs(["missing"])

    def test_bulk_logical_input_loader_resolves_requested_artifacts(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "measured.json"
            source.write_text('{"value": 7}', encoding="utf-8")
            catalog = initialize_artifact_catalog(
                root / "artifact_catalog.json",
                artifacts={
                    "measured": {
                        "path": str(source),
                        "format": "json",
                        "producer": "test",
                    }
                },
            )
            self.assertEqual(
                load_analysis_inputs(["measured"], catalog_path=catalog),
                {"measured": {"value": 7}},
            )

    def test_bulk_loader_rejects_mode_mapping(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "measured.json"
            source.write_text('{"value": 7}', encoding="utf-8")
            catalog = initialize_artifact_catalog(
                root / "artifact_catalog.json",
                artifacts={
                    "measured": {
                        "path": str(source),
                        "format": "json",
                        "producer": "test",
                    }
                },
            )
            with self.assertRaisesRegex(TypeError, "sequence of canonical logical names"):
                load_analysis_inputs({"measured": "r"}, catalog_path=catalog)

    def test_bulk_loader_rejects_filename_aliases(self):
        with self.assertRaisesRegex(ValueError, "extension-free canonical"):
            load_analysis_inputs(["analysis_units.csv"], catalog_path="/unused/catalog.json")

    def test_bulk_loader_returns_table_and_json_objects_without_paths(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            table = root / "analysis_units.csv"
            table.write_text("donor_id,value\nd1,3\n", encoding="utf-8")
            result = root / "primary_result.json"
            result.write_text('{"status": "ok"}', encoding="utf-8")
            catalog = initialize_artifact_catalog(
                root / "artifact_catalog.json",
                artifacts={
                    "analysis_units": {
                        "path": str(table),
                        "format": "delimited_table",
                        "producer": "stage1",
                    },
                    "primary_result": {
                        "path": str(result),
                        "format": "json",
                        "producer": "stage1",
                    },
                },
            )
            inputs = load_analysis_inputs(
                ["analysis_units", "primary_result"], catalog_path=catalog
            )
            self.assertIsInstance(inputs["analysis_units"], pd.DataFrame)
            self.assertEqual(inputs["analysis_units"].loc[0, "donor_id"], "d1")
            self.assertEqual(inputs["primary_result"], {"status": "ok"})

    def test_catalog_dispatches_registered_npz_with_object_metadata(self):
        """Stage artifacts may contain string metadata saved as object arrays."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "donor_pseudobulk.npz"
            np.savez(
                source,
                donor_id=np.array(["d1", "d2"], dtype=object),
                score=np.array([0.1, 0.2], dtype=float),
            )
            catalog = initialize_artifact_catalog(
                root / "artifact_catalog.json",
                artifacts={
                    "donor_pseudobulk": {
                        "path": str(source),
                        "format": "npz",
                        "producer": "stage1",
                    }
                },
            )
            loaded = load_analysis_inputs(
                ["donor_pseudobulk"], catalog_path=catalog
            )["donor_pseudobulk"]
            try:
                np.testing.assert_array_equal(loaded["donor_id"], ["d1", "d2"])
                np.testing.assert_allclose(loaded["score"], [0.1, 0.2])
            finally:
                loaded.close()

    def test_catalog_dispatches_table_without_mode(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            table = root / "analysis_units.csv"
            table.write_text("value\n3\n", encoding="utf-8")
            catalog = initialize_artifact_catalog(
                root / "artifact_catalog.json",
                artifacts={
                    "analysis_units": {
                        "path": str(table),
                        "format": "delimited_table",
                        "producer": "stage1",
                    }
                },
            )
            loaded = load_analysis_inputs(["analysis_units"], catalog_path=catalog)
            self.assertEqual(loaded["analysis_units"]["value"].tolist(), [3])

    def test_catalog_dispatches_table_alias_without_mode(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            table = root / "analysis_units.csv"
            table.write_text("value\n3\n", encoding="utf-8")
            catalog = initialize_artifact_catalog(
                root / "artifact_catalog.json",
                artifacts={
                    "analysis_units": {
                        "path": str(table),
                        "format": "delimited_table",
                        "producer": "stage1",
                    }
                },
            )
            loaded = load_analysis_inputs(["analysis_units"], catalog_path=catalog)
            self.assertEqual(loaded["analysis_units"]["value"].tolist(), [3])

    def test_patient_bootstrap_accepts_one_argument_statistic_and_mapping_result(self):
        with tempfile.TemporaryDirectory() as tmp:
            import pandas as pd

            table = pd.DataFrame(
                {
                    "donor_id": ["d1", "d2", "d3", "d4"],
                    "stratum": ["a", "a", "b", "b"],
                    "value": [1.0, 2.0, 3.0, 4.0],
                }
            )

            def statistic(sampled):
                return {"estimate": float(sampled["value"].mean())}

            result = run_patient_bootstrap(
                table,
                statistic,
                n_resamples=5,
                seed=0,
                patient_id_column="donor_id",
                strata_columns=["stratum"],
            )
            self.assertIsInstance(result, dict)
            self.assertIs(result["records"], result.records)
            self.assertEqual(result.summary["n_resamples_valid"], 5)

    def test_patient_bootstrap_summary_contains_numeric_ci_and_difference_alias(self):
        import pandas as pd

        table = pd.DataFrame(
            {
                "donor_id": ["d1", "d2", "d3", "d4"],
                "stratum": ["a", "a", "b", "b"],
                "value": [1.0, 2.0, 3.0, 4.0],
            }
        )
        result = run_patient_bootstrap(
            table,
            lambda sampled: {
                "max_corr_diff_scVI_minus_PCA": float(sampled["value"].mean())
            },
            n_resamples=5,
            seed=0,
            patient_id_column="donor_id",
            strata_columns=["stratum"],
        )
        self.assertEqual(
            result.summary["difference"],
            result.summary["max_corr_diff_scVI_minus_PCA"],
        )
        self.assertEqual(result.summary["difference"]["n_valid"], 5)

    def test_bulk_loader_loads_raw_and_embeddings_without_inventing_qc_dependency(self):
        import anndata as ad

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            raw = ad.AnnData(np.ones((3, 4)))
            raw.obs_names = ["cell_a", "cell_b", "cell_c"]
            embedded = raw.copy()
            embedded.obsm["X_pca"] = np.ones((3, 2))
            raw.write_h5ad(root / "raw.h5ad")
            embedded.write_h5ad(root / "embedded.h5ad")
            catalog = initialize_artifact_catalog(
                root / "artifact_catalog.json",
                artifacts={
                    name: {"path": str(root / filename), "format": "h5ad", "producer": "test"}
                    for name, filename in [
                        ("primary_anndata", "raw.h5ad"),
                        ("scanpy_preprocessed", "embedded.h5ad"),
                    ]
                },
            )
            loaded = load_analysis_inputs(
                ["primary_anndata", "scanpy_preprocessed"], catalog_path=catalog
            )
            self.assertEqual(list(loaded["primary_anndata"].obs_names), ["cell_a", "cell_b", "cell_c"])
            self.assertEqual(list(loaded["scanpy_preprocessed"].obs_names), ["cell_a", "cell_b", "cell_c"])
            self.assertEqual(loaded["scanpy_preprocessed"].obsm["X_pca"].shape, (3, 2))

    def test_logical_artifact_loader_uses_catalog_backed_anndata(self):
        import anndata as ad

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "input.h5ad"
            ad.AnnData(np.ones((2, 2))).write_h5ad(source)
            catalog = initialize_artifact_catalog(
                root / "artifact_catalog.json",
                artifacts={
                    "anndata": {
                        "path": str(source),
                        "format": "h5ad",
                        "producer": "test",
                        "backed": True,
                    }
                },
            )
            loaded = load_analysis_inputs(["anndata"], catalog_path=catalog)["anndata"]
            try:
                self.assertTrue(loaded.isbacked)
                self.assertEqual(loaded.shape, (2, 2))
            finally:
                loaded.file.close()

    def test_logical_artifact_loader_uses_catalog_memory_anndata(self):
        import anndata as ad

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "input.h5ad"
            ad.AnnData(np.ones((2, 2))).write_h5ad(source)
            catalog = initialize_artifact_catalog(
                root / "artifact_catalog.json",
                artifacts={
                    "anndata": {
                        "path": str(source),
                        "format": "h5ad",
                        "producer": "test",
                    }
                },
            )
            loaded = load_analysis_inputs(["anndata"], catalog_path=catalog)["anndata"]
            self.assertFalse(loaded.isbacked)
            self.assertEqual(loaded.shape, (2, 2))

    def test_resolve_feature_indices_supports_feature_name_annotations(self):
        import anndata as ad

        data = ad.AnnData(np.ones((1, 2)))
        data.var_names = ["ENSG1", "ENSG2"]
        data.var["feature_name"] = ["IFI6", "ISG15"]
        indices = resolve_feature_indices(data, ["IFI6", "ENSG2"])
        self.assertEqual(indices, [0, 1])
        self.assertEqual(
            resolve_feature_sources(data, ["IFI6", "ENSG2"]),
            {"IFI6": "feature_name", "ENSG2": "var_names"},
        )

    def test_resolve_feature_matches_reports_missing_without_ambiguous_unpacking(self):
        import anndata as ad

        data = ad.AnnData(np.ones((1, 2)))
        data.var_names = ["ENSG1", "ENSG2"]
        data.var["feature_name"] = ["IFI6", "ISG15"]
        self.assertEqual(
            resolve_feature_matches(data, ["IFI6", "MX1"]),
            {
                "indices": [0],
                "found": ["IFI6"],
                "missing": ["MX1"],
                "sources": {"IFI6": "feature_name"},
            },
        )

    def test_extract_feature_matrix_aligns_rows_without_nested_backed_views(self):
        import anndata as ad

        data = ad.AnnData(np.arange(12, dtype=float).reshape(4, 3))
        data.var_names = ["ENSG1", "ENSG2", "ENSG3"]
        data.var["feature_name"] = ["IFI6", "ISG15", "MX1"]
        data.obs_names = ["c0", "c1", "c2", "c3"]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "data.h5ad"
            data.write_h5ad(path)
            backed = ad.read_h5ad(path, backed="r")
            try:
                matrix = extract_feature_matrix(
                    backed, ["IFI6", "MX1"], row_names=["c3", "c1"]
                )
                np.testing.assert_array_equal(matrix, [[9, 11], [3, 5]])
            finally:
                backed.file.close()

    def test_extract_feature_matrix_aligns_by_shared_observation_column(self):
        import anndata as ad

        data = ad.AnnData(np.arange(12, dtype=float).reshape(4, 3))
        data.var_names = ["g1", "g2", "g3"]
        data.obs_names = ["rewritten0", "rewritten1", "rewritten2", "rewritten3"]
        data.obs["observation_joinid"] = ["j0", "j1", "j2", "j3"]
        matrix = extract_feature_matrix(
            data,
            ["g1", "g3"],
            row_names=["j3", "j1"],
            row_column="observation_joinid",
        )
        np.testing.assert_array_equal(matrix, [[9, 11], [3, 5]])

    def test_extract_obsm_matrix_aligns_filtered_rows(self):
        import anndata as ad

        data = ad.AnnData(np.ones((3, 2)))
        data.obs_names = ["a", "b", "c"]
        data.obsm["X_test"] = np.arange(6).reshape(3, 2)
        np.testing.assert_array_equal(
            extract_obsm_matrix(data, "X_test", row_indices=[2, 0]),
            [[4, 5], [0, 1]],
        )

    def test_extract_helpers_return_joinable_tables_for_unfiltered_keyed_rows(self):
        import anndata as ad

        data = ad.AnnData(np.arange(6, dtype=float).reshape(3, 2))
        data.var_names = ["g1", "g2"]
        data.obs["observation_joinid"] = ["j1", "j2", "j3"]
        data.obsm["X_pca"] = np.arange(9, dtype=float).reshape(3, 3)
        feature_table = extract_feature_matrix(
            data, ["g1"], row_column="observation_joinid"
        )
        embedding_table = extract_obsm_matrix(
            data, "X_pca", row_column="observation_joinid"
        )
        self.assertEqual(feature_table.index.tolist(), ["j1", "j2", "j3"])
        self.assertEqual(feature_table.columns.tolist(), ["g1"])
        self.assertEqual(embedding_table.index.tolist(), ["j1", "j2", "j3"])
        self.assertEqual(embedding_table.columns.tolist(), ["PC1", "PC2", "PC3"])

    def test_kmedoids_helper_handles_precomputed_distances_without_optional_binary_package(self):
        distances = np.array(
            [[0.0, 1.0, 8.0, 9.0], [1.0, 0.0, 7.0, 8.0],
             [8.0, 7.0, 0.0, 1.0], [9.0, 8.0, 1.0, 0.0]]
        )
        labels = kmedoids_fit_predict(distances, 2, random_state=0)
        self.assertEqual(labels.tolist(), [0, 0, 1, 1])

    def test_write_json_normalizes_numpy_scalars_and_nonfinite_values(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "result.json"
            write_json(
                path,
                {
                    "success": np.bool_(True),
                    "count": np.int64(3),
                    "estimate": np.float64(1.25),
                    "not_finite": np.float64(np.nan),
                },
            )
            payload = json.loads(path.read_text(encoding="utf-8"))
            self.assertIs(payload["success"], True)
            self.assertEqual(payload["count"], 3)
            self.assertEqual(payload["estimate"], 1.25)
            self.assertIsNone(payload["not_finite"])

    def test_write_json_accepts_unambiguous_payload_first_order(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "result.json"
            write_json({"success": np.bool_(True)}, path)
            self.assertEqual(json.loads(path.read_text()), {"success": True})

    def test_experiment_index_accepts_generated_module_call_shape(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp)
            write_json(
                output / "primary_result.json",
                {
                    "status": "completed",
                    "metric_name": "hazard_ratio",
                    "metric_value_HR": np.float64(0.75),
                },
            )
            destination = write_experiment_index(
                working_dir=output,
                artifacts={"primary": "primary_result.json"},
                metadata={"module": "stage1_core_analysis"},
                output_path=output / "experiment_data.npz",
            )
            with np.load(destination) as index:
                self.assertEqual(index["primary_metric_name"].item(), "hazard_ratio")
                self.assertEqual(index["primary_metric_value"].item(), 0.75)
                self.assertEqual(index["artifacts"].tolist(), ["primary_result.json"])

    def test_experiment_index_reads_nested_primary_metric_envelope(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp)
            write_json(
                output / "primary_result.json",
                {
                    "status": "fit",
                    "primary_metric": {
                        "name": "scvi_minus_pca",
                        "value": np.float64(0.11),
                    },
                },
            )
            destination = write_experiment_index(working_dir=output)
            with np.load(destination) as index:
                self.assertEqual(index["primary_metric_name"].item(), "scvi_minus_pca")
                self.assertEqual(index["primary_metric_value"].item(), 0.11)

    def test_lifelines_result_uses_public_summary_dataframe(self):
        result = type(
            "StatisticalResult",
            (),
            {
                "summary": pd.DataFrame(
                    {"test_statistic": [4.5], "p": [0.03]}, index=["x"]
                )
            },
        )()
        row = lifelines_summary_row(result, "x")
        self.assertEqual(row, {"test_statistic": 4.5, "p": 0.03})

    def test_patient_bootstrap_is_reproducible_and_archives_draw_ids(self):
        patients = pd.DataFrame(
            {
                "canonical_patient_id": ["p1", "p2", "p3", "p4"],
                "group": ["a", "a", "b", "b"],
                "value": [1.0, 2.0, 4.0, 8.0],
            }
        )

        def statistic(sampled, _resample_id):
            return {"mean": sampled["value"].mean()}

        first = run_patient_bootstrap(
            patients,
            statistic,
            n_resamples=5,
            seed=7,
            strata_columns=("group",),
        )
        second = run_patient_bootstrap(
            patients,
            statistic,
            n_resamples=5,
            seed=7,
            strata_columns=("group",),
        )
        pd.testing.assert_frame_equal(first.assignments, second.assignments)
        self.assertEqual(len(first.assignments), 20)
        self.assertEqual(first.summary["n_resamples_valid"], 5)
        self.assertEqual(first.assignments["bootstrap_patient_id"].nunique(), 20)

        with tempfile.TemporaryDirectory() as tmp:
            save_bootstrap_result(first, tmp)
            self.assertTrue((Path(tmp) / "resampling_records.csv").is_file())
            self.assertTrue((Path(tmp) / "resampling_assignments.csv").is_file())
            self.assertTrue((Path(tmp) / "validation_result.json").is_file())

    def test_manifest_validates_outputs_and_artifact_chain_has_no_hashes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            stage1 = root / "stage1"
            stage2 = root / "stage2"
            stage1.mkdir()
            stage2.mkdir()
            (stage1 / "primary_result.json").write_text("{}", encoding="utf-8")
            write_module_manifest(
                stage1,
                stage_name="1_experimental_analysis_1_first_attempt",
                required_outputs=("primary_result.json",),
            )
            (stage2 / "validation_result.json").write_text("{}", encoding="utf-8")
            stage2_name = "2_resampling_validation_1_first_attempt"
            self._write_passing_invariants(stage2, stage2_name)
            manifest = write_module_manifest(
                stage2,
                stage_name=stage2_name,
                required_outputs=("validation_result.json",),
                upstream_dir=stage1,
            )
            manifest_payload = json.loads(manifest.read_text(encoding="utf-8"))
            self.assertNotIn("sha256", json.dumps(manifest_payload).lower())
            catalog = initialize_artifact_catalog(
                root / "artifact_catalog.json",
                artifacts={
                    "primary_result": {
                        "path": str(stage1 / "primary_result.json"),
                        "format": "json",
                        "producer": "stage1",
                    }
                },
            )
            with mock.patch.dict(
                os.environ,
                {"AI_SCIENTIST_UPSTREAM_RESULTS_DIR": str(stage2)},
            ):
                loaded = load_analysis_inputs(
                    ["primary_result"],
                    catalog_path=catalog,
                )
                self.assertEqual(loaded["primary_result"], {})

            with self.assertRaisesRegex(ArtifactContractError, "missing.csv"):
                write_module_manifest(
                    root / "missing",
                    stage_name="3_falsification_controls_1_first_attempt",
                    required_outputs=("missing.csv",),
                )

    def test_downstream_manifest_rejects_failed_execution_invariant(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            stage_name = "3_falsification_controls_1_first_attempt"
            (root / "result.json").write_text("{}", encoding="utf-8")
            write_invariant_checks(
                root,
                stage_name=stage_name,
                checks=[
                    exact_invariant("frozen_estimand", "effect", "changed-effect"),
                    collection_invariant(
                        "analysis_unit_lineage", ["p1", "p2"], ["p1", "p2"]
                    ),
                    collection_invariant(
                        "partition_lineage", [["p1", 1]], [["p1", 1]]
                    ),
                ],
            )

            with self.assertRaisesRegex(
                ArtifactContractError, "frozen_estimand"
            ):
                write_module_manifest(
                    root,
                    stage_name=stage_name,
                    required_outputs=("result.json", "invariant_checks.json"),
                )
            manifest = json.loads((root / "module_manifest.json").read_text())
            self.assertEqual(manifest["status"], "invariant_failure")
            self.assertEqual(
                manifest["invariant_checks"]["failed_categories"],
                ["frozen_estimand"],
            )

    def test_manifest_recomputes_invariants_instead_of_trusting_pass_flags(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            stage_name = "2_resampling_validation_1_first_attempt"
            (root / "result.json").write_text("{}", encoding="utf-8")
            self._write_passing_invariants(root, stage_name)
            path = root / "invariant_checks.json"
            payload = json.loads(path.read_text())
            payload["checks"][0]["observed"] = "tampered"
            payload["checks"][0]["passed"] = True
            path.write_text(json.dumps(payload), encoding="utf-8")

            with self.assertRaisesRegex(
                ArtifactContractError, "frozen_estimand"
            ):
                write_module_manifest(
                    root,
                    stage_name=stage_name,
                    required_outputs=("result.json", "invariant_checks.json"),
                )


if __name__ == "__main__":
    unittest.main()
