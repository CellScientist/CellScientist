import os
import tempfile
import unittest
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd

from ai_scientist.tools.registry import ToolRegistry
from ai_scientist.tools.single_cell import single_cell_tools


class SingleCellToolTest(unittest.TestCase):
    def test_tabular_inspector_reads_a_bounded_real_preview(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            os.environ["AI_SCIENTIST_TOOL_ROOTS"] = str(root)
            csv_source = root / "metadata.csv"
            pd.DataFrame(
                {
                    "cell_id": ["c1", "c2", "c3", "c4"],
                    "batch": ["b1", "b1", "b2", "b2"],
                    "group": ["A", "A", "B", "B"],
                }
            ).to_csv(csv_source, index=False)
            registry = ToolRegistry(single_cell_tools())

            tabular = registry.execute(
                "InspectTabularData",
                {
                    "input_path": str(csv_source),
                    "sample_rows": 3,
                    "identifier_column": "cell_id",
                    "profile_column": "group",
                },
            )

            self.assertTrue(tabular.ok, tabular.error)
            self.assertEqual(tabular.output["sample_row_count"], 3)
            self.assertEqual(tabular.output["columns"], ["cell_id", "batch", "group"])
            self.assertEqual(tabular.output["identifier_profile"]["unique_nonempty_count"], 4)
            self.assertEqual(
                tabular.output["column_profile"]["value_counts"], {"A": 2, "B": 2}
            )
        os.environ.pop("AI_SCIENTIST_TOOL_ROOTS", None)

    def test_scanpy_and_scvi_adapters_write_real_artifacts(self):
        rng = np.random.default_rng(7)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            os.environ["AI_SCIENTIST_TOOL_ROOTS"] = str(root)
            source = root / "input.h5ad"
            qc_path = root / "qc.h5ad"
            preprocessed_path = root / "preprocessed.h5ad"
            de_path = root / "de.json"
            scvi_path = root / "scvi.h5ad"
            matrix = rng.poisson(2.0, size=(32, 20)).astype(np.float32)
            matrix[:16, :3] += 4
            obs = pd.DataFrame(
                {
                    "batch": ["b1"] * 16 + ["b2"] * 16,
                    "group": ["A"] * 16 + ["B"] * 16,
                    "lineage": (["T"] * 8 + ["other"] * 8) * 2,
                },
                index=[f"cell_{i}" for i in range(32)],
            )
            var = pd.DataFrame(index=["MT-G1", "MT-G2", "G3"] + [f"G{i}" for i in range(4, 21)])
            source_adata = ad.AnnData(X=matrix, obs=obs, var=var)
            source_adata.raw = source_adata
            source_adata.write_h5ad(source)

            registry = ToolRegistry(single_cell_tools())
            inspect = registry.execute("InspectAnnData", {"input_path": str(source)})
            self.assertTrue(inspect.ok, inspect.error)
            self.assertEqual(inspect.output["n_obs"], 32)

            qc = registry.execute(
                "ScanpyQC",
                {
                    "input_path": str(source),
                    "output_path": str(qc_path),
                    "min_genes": 0,
                    "max_mito_pct": 100,
                },
            )
            self.assertTrue(qc.ok, qc.error)
            self.assertTrue(qc_path.exists())

            preprocess = registry.execute(
                "ScanpyPreprocess",
                {
                    "input_path": str(qc_path),
                    "output_path": str(preprocessed_path),
                    "batch_key": "batch",
                    "n_top_genes": 10,
                    "n_pcs": 5,
                    "n_neighbors": 5,
                    "resolution": 0.5,
                },
            )
            self.assertTrue(preprocess.ok, preprocess.error)
            # ScanpyQC has already materialized raw counts into X, so the
            # downstream module correctly reports X as its count source.
            self.assertEqual(preprocess.output["count_source"], "X")
            self.assertTrue(preprocessed_path.exists())
            processed = ad.read_h5ad(preprocessed_path)
            self.assertIn("X_pca", processed.obsm)
            self.assertIn("leiden", processed.obs)
            self.assertIn("counts", processed.layers)

            de = registry.execute(
                "ScanpyDifferentialExpression",
                {
                    "input_path": str(preprocessed_path),
                    "output_path": str(de_path),
                    "groupby": "group",
                    "group": "A",
                    "subset_column": "lineage",
                    "subset_value": "T",
                    "n_genes": 5,
                },
            )
            self.assertTrue(de.ok, de.error)
            self.assertTrue(de_path.exists())
            self.assertGreater(de.output["row_count"], 0)
            self.assertEqual(de.output["group_cell_counts"], {"A": 8, "B": 8})
            self.assertEqual(de.output["expression_source"], "layer:counts")
            self.assertTrue(de.output["normalized_log1p_by_adapter"])

            scvi_result = registry.execute(
                "ScVIIntegration",
                {
                    "input_path": str(qc_path),
                    "output_path": str(scvi_path),
                    "batch_key": "batch",
                    "n_latent": 2,
                    "max_epochs": 1,
                },
            )
            self.assertTrue(scvi_result.ok, scvi_result.error)
            self.assertEqual(scvi_result.output["count_source"], "X")
            self.assertTrue(scvi_path.exists())
            self.assertIn("X_scVI", ad.read_h5ad(scvi_path).obsm)

            scvi_from_preprocessed_path = root / "scvi_from_preprocessed.h5ad"
            scvi_from_preprocessed = registry.execute(
                "ScVIIntegration",
                {
                    "input_path": str(preprocessed_path),
                    "output_path": str(scvi_from_preprocessed_path),
                    "batch_key": "batch",
                    "n_latent": 2,
                    "max_epochs": 1,
                },
            )
            self.assertTrue(scvi_from_preprocessed.ok, scvi_from_preprocessed.error)
            self.assertEqual(
                scvi_from_preprocessed.output["count_source"], "layer:counts"
            )

    def test_scvi_rejects_scaled_input_before_training(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            os.environ["AI_SCIENTIST_TOOL_ROOTS"] = str(root)
            source = root / "scaled.h5ad"
            target = root / "scvi.h5ad"
            ad.AnnData(
                X=np.asarray([[-1.0, 0.5], [1.0, -0.5]], dtype=np.float32),
                obs=pd.DataFrame(
                    {"batch": ["a", "b"]}, index=["cell_1", "cell_2"]
                ),
                var=pd.DataFrame(index=["gene_1", "gene_2"]),
            ).write_h5ad(source)
            result = ToolRegistry(single_cell_tools()).execute(
                "ScVIIntegration",
                {
                    "input_path": str(source),
                    "output_path": str(target),
                    "batch_key": "batch",
                    "max_epochs": 1,
                },
            )
            self.assertFalse(result.ok)
            self.assertIn("count-like", result.error)
            self.assertFalse(target.exists())

        os.environ.pop("AI_SCIENTIST_TOOL_ROOTS", None)

    def test_scanpy_qc_handles_datasets_without_mitochondrial_var_names(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            os.environ["AI_SCIENTIST_TOOL_ROOTS"] = str(root)
            source = root / "no_mito.h5ad"
            target = root / "qc.h5ad"
            matrix = np.ones((8, 6), dtype=np.float32)
            obs = pd.DataFrame(index=[f"cell_{i}" for i in range(8)])
            var = pd.DataFrame(
                {"feature_name": [f"ENSG{i}" for i in range(6)]},
                index=[f"gene_{i}" for i in range(6)],
            )
            ad.AnnData(X=matrix, obs=obs, var=var).write_h5ad(source)
            result = ToolRegistry(single_cell_tools()).execute(
                "ScanpyQC",
                {
                    "input_path": str(source),
                    "output_path": str(target),
                    "min_genes": 1,
                    "max_mito_pct": 100,
                },
            )
            self.assertTrue(result.ok, result.error)
            self.assertEqual(result.output["mitochondrial_genes_detected"], 0)
            self.assertEqual(result.output["n_obs"], 8)
        os.environ.pop("AI_SCIENTIST_TOOL_ROOTS", None)

    def test_scanpy_qc_writes_nullable_string_columns_with_explicit_policy(self):
        previous = ad.settings.allow_write_nullable_strings
        try:
            with tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                os.environ["AI_SCIENTIST_TOOL_ROOTS"] = str(root)
                source = root / "nullable_strings.h5ad"
                target = root / "qc.h5ad"
                obs = pd.DataFrame(
                    {
                        "group": pd.Series(
                            ["A", "A", "B", "B"],
                            dtype="string",
                        ).array
                    },
                    index=[f"cell_{i}" for i in range(4)],
                )
                ad.settings.allow_write_nullable_strings = True
                ad.AnnData(
                    X=np.ones((4, 4), dtype=np.float32),
                    obs=obs,
                    var=pd.DataFrame(index=[f"gene_{i}" for i in range(4)]),
                ).write_h5ad(source)
                ad.settings.allow_write_nullable_strings = None

                result = ToolRegistry(single_cell_tools()).execute(
                    "ScanpyQC",
                    {
                        "input_path": str(source),
                        "output_path": str(target),
                        "min_genes": 1,
                        "max_mito_pct": 100,
                    },
                )

                self.assertTrue(result.ok, result.error)
                self.assertEqual(ad.settings.allow_write_nullable_strings, False)
                self.assertEqual(ad.read_h5ad(target).obs["group"].tolist(), ["A", "A", "B", "B"])
        finally:
            ad.settings.allow_write_nullable_strings = previous
            os.environ.pop("AI_SCIENTIST_TOOL_ROOTS", None)


if __name__ == "__main__":
    unittest.main()
