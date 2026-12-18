import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

import pandas as pd

from ai_scientist.treesearch.data_preparation import (
    DataPreparationError,
    prepare_data_bundle,
)


def _task(*sources):
    return {
        "Research Contract": {
            "data_source_constraints": {"primary_data_paths": list(sources)}
        }
    }


def _source(path, role, identifier):
    return {
        "path": str(path),
        "role": role,
        "identifier_column": identifier,
    }


class DataPreparationTest(unittest.TestCase):
    def test_builds_profiled_canonical_bundle(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cells = root / "cells.csv"
            outcomes = root / "outcomes.csv"
            clinical = root / "clinical.csv"
            pd.DataFrame(
                {"sampleID": [" P1 ", "P1", "P3"], "cell_type": ["T", "B", "T"]}
            ).to_csv(cells, index=False)
            pd.DataFrame(
                {"SampleID": ["P1", "P2"], "event": [0, 1]}
            ).to_csv(outcomes, index=False)
            pd.DataFrame(
                {"Tumor_Sample_Barcode": ["P2", "P3"], "age": [60, 70]}
            ).to_csv(clinical, index=False)

            bundle = root / "bundle"
            result = prepare_data_bundle(
                _task(
                    _source(cells, "cell annotations", "sampleID"),
                    _source(outcomes, "patient outcomes", "SampleID"),
                    _source(clinical, "clinical companion", "Tumor_Sample_Barcode"),
                ),
                bundle,
                chunk_size=2,
            )

            self.assertEqual(result["status"], "ready")
            for name in (
                "schema_audit.json",
                "data_contract.json",
                "attrition_audit.json",
                "join_audit.csv",
                "identifier_membership.csv",
                "provenance_manifest.json",
                "schema_profile.json",
                "categorical_encodings.json",
                "join_contract.json",
                "cohort_feasibility.json",
                "analysis_scaffold.py",
            ):
                self.assertTrue((bundle / name).is_file(), name)
            contract = json.loads((bundle / "data_contract.json").read_text())
            self.assertEqual(contract["canonical_identifier_column"], "canonical_patient_id")
            self.assertEqual(len(contract["sources"]), 3)
            join_contract = json.loads((bundle / "join_contract.json").read_text())
            self.assertEqual(join_contract["canonical_key"], "canonical_patient_id")
            feasibility = json.loads((bundle / "cohort_feasibility.json").read_text())
            self.assertEqual(feasibility["status"], "ready")
            membership = pd.read_csv(bundle / "identifier_membership.csv")
            self.assertEqual(set(membership["canonical_patient_id"]), {"P1", "P2", "P3"})

    def test_unique_case_insensitive_identifier_alias_is_recorded(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            table = root / "table.csv"
            pd.DataFrame({"sampleID": ["P1", "P2"]}).to_csv(table, index=False)
            result = prepare_data_bundle(
                _task(_source(table, "patients", "SampleID")), root / "bundle"
            )
            audit = json.loads((root / "bundle" / "schema_audit.json").read_text())
            self.assertEqual(
                audit["sources"][0]["declared_identifier_column"], "SampleID"
            )
            self.assertEqual(
                audit["sources"][0]["resolved_identifier_column"], "sampleID"
            )
            self.assertEqual(result["status"], "ready")

            catalog = json.loads((root / "bundle" / "artifact_catalog.json").read_text())
            self.assertIn("patients", catalog["artifacts"])

    def test_missing_declared_identifier_fails_closed(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            table = root / "table.csv"
            pd.DataFrame({"sampleID": ["P1"]}).to_csv(table, index=False)
            with self.assertRaisesRegex(DataPreparationError, "patient_id.*absent"):
                prepare_data_bundle(
                    _task(_source(table, "patients", "patient_id")),
                    root / "bundle",
                )

    def test_disconnected_identifier_spaces_fail_closed(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            left = root / "left.csv"
            right = root / "right.csv"
            pd.DataFrame({"sampleID": ["P1"]}).to_csv(left, index=False)
            pd.DataFrame({"SampleID": ["Q1"]}).to_csv(right, index=False)
            with self.assertRaisesRegex(DataPreparationError, "disconnected"):
                prepare_data_bundle(
                    _task(
                        _source(left, "left", "sampleID"),
                        _source(right, "right", "SampleID"),
                    ),
                    root / "bundle",
                )

    def test_h5ad_sources_are_audited_backed_and_exposed_by_format_loader(self):
        import anndata as ad
        import numpy as np

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "cells.h5ad"
            ad.AnnData(
                X=np.ones((3, 4)),
                obs=pd.DataFrame(
                    {"donor_id": ["D1", "D1", "D2"]},
                    index=["cell_1", "cell_2", "cell_3"],
                ),
            ).write_h5ad(source)
            bundle = root / "bundle"
            result = prepare_data_bundle(
                _task(_source(source, "single-cell matrix", "donor_id")),
                bundle,
            )
            self.assertEqual(result["status"], "ready")
            audit = json.loads((bundle / "schema_audit.json").read_text())["sources"][0]
            self.assertEqual(audit["format"], "h5ad")
            self.assertEqual(audit["row_count"], 3)
            self.assertEqual(audit["feature_count"], 4)

            from ai_scientist.analysis_runtime import load_analysis_inputs

            loaded = load_analysis_inputs(
                ["single_cell_matrix"],
                catalog_path=bundle / "artifact_catalog.json",
            )["single_cell_matrix"]
            try:
                self.assertTrue(loaded.isbacked)
                self.assertEqual((loaded.n_obs, loaded.n_vars), (3, 4))
            finally:
                loaded.file.close()


if __name__ == "__main__":
    unittest.main()
