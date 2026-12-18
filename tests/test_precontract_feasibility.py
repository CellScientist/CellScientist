import json
import tempfile
import unittest
from unittest import mock
from pathlib import Path

import numpy as np
import pandas as pd

from ai_scientist.precontract_feasibility import (
    build_dataset_card,
    compile_precontract_feasibility,
    validate_candidate_source_identifiers,
    validate_dataset_card_columns,
)


class PrecontractFeasibilityTest(unittest.TestCase):
    def test_profiles_every_column_without_keyword_selection(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            table = root / "cohort.csv"
            output = root / "precontract.json"
            pd.DataFrame(
                {
                    "PatientID": ["P1", "P1", "P2", "P3"],
                    "MPR_group": ["MPR", "MPR", "non-MPR", "non-MPR"],
                    "recurrence_event": [0, 0, 1, 0],
                    "clonotype_id": ["c1", None, "c2", None],
                    "cell_type": ["T", "B", "T", "T"],
                    "tissue": ["cortex", "medulla", "cortex", "medulla"],
                    "opaque_name": ["x", "y", "x", "z"],
                }
            ).to_csv(table, index=False)

            result = compile_precontract_feasibility(
                f"Study immune response using `{table}`.",
                output,
                chunk_size=2,
            )

            self.assertEqual(result["status"], "ready")
            self.assertTrue(output.is_file())
            source = result["sources"][0]
            self.assertEqual(source["row_count"], 4)
            profiles = {item["column"]: item for item in source["column_profiles"]}
            self.assertEqual(set(profiles), set(source["columns"]))
            self.assertEqual(
                profiles["tissue"]["value_counts"],
                {"cortex": 2, "medulla": 2},
            )
            self.assertEqual(profiles["opaque_name"]["unique_nonmissing_count"], 3)
            self.assertNotIn("candidate_columns", source)
            serialized = json.dumps(result).lower()
            self.assertNotIn("sha256", serialized)
            self.assertNotIn("fingerprint", serialized)

    def test_h5ad_profiles_every_obs_column_and_matrix_representations(self):
        try:
            import anndata as ad
        except ImportError:
            self.skipTest("anndata is not installed")
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "cells.h5ad"
            data = ad.AnnData(
                X=np.ones((4, 3)),
                obs=pd.DataFrame(
                    {
                        "tissue": ["cortex", "medulla", "cortex", "medulla"],
                        "subject_code": ["d1", "d1", "d2", "d2"],
                    },
                    index=["c1", "c2", "c3", "c4"],
                ),
                var=pd.DataFrame({"feature_class": ["a", "b", "a"]}),
            )
            data.layers["counts"] = data.X.copy()
            data.obsm["X_pca"] = np.ones((4, 2))
            data.write_h5ad(path)

            result = compile_precontract_feasibility(f"Use `{path}`.", None)
            source = result["sources"][0]
            profiles = {item["column"]: item for item in source["column_profiles"]}

            self.assertEqual(set(profiles), {"tissue", "subject_code"})
            self.assertEqual(profiles["tissue"]["value_counts"]["cortex"], 2)
            self.assertEqual(source["var_columns"], ["feature_class"])
            self.assertEqual(source["matrix"]["layers"], ["counts"])
            self.assertEqual(source["matrix"]["obsm"]["X_pca"], [4, 2])

    @staticmethod
    def _card_for(path: Path, column: str = "tissue"):
        return {
            "dataset_summary": "Observed cohort table.",
            "sources": [
                {
                    "source_path": str(path.resolve()),
                    "description": "Cell metadata.",
                    "observation_unit": "cell",
                    "column_roles": [
                        {
                            "namespace": "table",
                            "column": column,
                            "role": "anatomical region",
                            "evidence": "Observed values describe compartments.",
                        }
                    ],
                    "unit_hierarchy": [],
                    "relationships": [],
                    "matrix_interpretation": {
                        "observations": "rows",
                        "features": "not represented",
                        "values": "metadata",
                        "available_representations": [],
                    },
                }
            ],
            "cross_source_relationships": [],
        }

    def test_data_card_validation_checks_column_existence_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "cells.csv"
            pd.DataFrame({"tissue": ["cortex"], "batch": ["b1"]}).to_csv(
                path, index=False
            )
            facts = compile_precontract_feasibility(f"Use `{path}`.", None)
            valid = validate_dataset_card_columns(self._card_for(path), facts)
            self.assertTrue(valid["valid"])
            self.assertEqual(valid["checked_column_references"], 1)

            with self.assertRaisesRegex(ValueError, "does not exist"):
                validate_dataset_card_columns(
                    self._card_for(path, column="invented_region"), facts
                )

    def test_data_card_is_generated_once_then_reused_from_cache(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / "cells.csv"
            pd.DataFrame({"tissue": ["cortex", "medulla"]}).to_csv(path, index=False)
            facts = compile_precontract_feasibility(f"Use `{path}`.", root / "facts.json")
            query = mock.Mock(return_value=self._card_for(path))

            first = build_dataset_card(
                facts,
                model="test-model",
                output_path=root / "card-1.json",
                validation_path=root / "validation-1.json",
                cache_dir=root / "cache",
                query_fn=query,
            )
            second = build_dataset_card(
                facts,
                model="test-model",
                output_path=root / "card-2.json",
                validation_path=root / "validation-2.json",
                cache_dir=root / "cache",
                query_fn=query,
            )

            self.assertEqual(query.call_count, 1)
            self.assertEqual(first, second)
            self.assertFalse(json.loads((root / "validation-1.json").read_text())["cache_hit"])
            self.assertTrue(json.loads((root / "validation-2.json").read_text())["cache_hit"])

    def test_records_unavailable_declared_path_without_inventing_schema(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "precontract.json"
            result = compile_precontract_feasibility(
                "Use `/definitely/missing/cohort.csv`.", output
            )
            self.assertEqual(result["status"], "failed")
            self.assertEqual(result["sources"][0]["status"], "unavailable")
            self.assertNotIn("columns", result["sources"][0])

    def test_identifier_validation_normalizes_only_unique_case_alias(self):
        idea = {
            "Research Contract": {
                "data_source_constraints": {
                    "primary_data_paths": [
                        {
                            "path": "/data/cohort.h5ad",
                            "role": "single-cell source",
                            "identifier_column": "DONOR_ID",
                        }
                    ]
                }
            }
        }
        feasibility = {
            "sources": [
                {
                    "path": "/data/cohort.h5ad",
                    "status": "ready",
                    "columns": ["donor_id", "disease"],
                }
            ]
        }

        validated = validate_candidate_source_identifiers(idea, feasibility)

        identifier = validated["Research Contract"]["data_source_constraints"][
            "primary_data_paths"
        ][0]["identifier_column"]
        self.assertEqual(identifier, "donor_id")
        original_identifier = idea["Research Contract"]["data_source_constraints"][
            "primary_data_paths"
        ][0]["identifier_column"]
        self.assertEqual(original_identifier, "DONOR_ID")

    def test_identifier_validation_rejects_profile_text(self):
        idea = {
            "Research Contract": {
                "data_source_constraints": {
                    "primary_data_paths": [
                        {
                            "path": "/data/cohort.h5ad",
                            "role": "single-cell source",
                            "identifier_column": "donor_id (261 unique values)",
                        }
                    ]
                }
            }
        }
        feasibility = {
            "sources": [
                {
                    "path": "/data/cohort.h5ad",
                    "status": "ready",
                    "columns": ["donor_id", "disease"],
                }
            ]
        }

        with self.assertRaisesRegex(ValueError, "not an exact source column"):
            validate_candidate_source_identifiers(idea, feasibility)


if __name__ == "__main__":
    unittest.main()
