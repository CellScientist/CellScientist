import json
import tempfile
import unittest
from pathlib import Path

from launch_idea_evolution import load_candidate_file
from tests.test_idea_evolution import valid_idea


class CandidateResumeTest(unittest.TestCase):
    def test_existing_candidate_pool_is_loaded_and_validated(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "candidates.json"
            source.write_text(
                json.dumps([valid_idea(index) for index in range(3)]),
                encoding="utf-8",
            )

            candidates = load_candidate_file(
                source,
                topic="Open research topic without declared primary_data_paths.",
            )

            self.assertEqual([idea["Name"] for idea in candidates], ["idea_0", "idea_1", "idea_2"])

    def test_candidate_pool_requires_three_roots(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "candidates.json"
            source.write_text(json.dumps([valid_idea(0)]), encoding="utf-8")

            with self.assertRaisesRegex(ValueError, "at least 3 ideas"):
                load_candidate_file(source, topic="Open research topic.")

    def test_invalid_identifier_candidate_is_removed_before_root_selection(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "candidates.json"
            data_path = "/data/cells.h5ad"
            ideas = [valid_idea(index) for index in range(4)]
            for idea in ideas:
                idea["Research Contract"]["data_source_constraints"][
                    "primary_data_paths"
                ] = [
                    {
                        "path": data_path,
                        "role": "single-cell source",
                        "identifier_column": "donor_id",
                    }
                ]
            ideas[1]["Research Contract"]["data_source_constraints"][
                "primary_data_paths"
            ][0]["identifier_column"] = "donor_id (261 unique values)"
            source.write_text(json.dumps(ideas), encoding="utf-8")
            feasibility = {
                "sources": [
                    {
                        "path": data_path,
                        "status": "ready",
                        "columns": ["donor_id", "disease"],
                    }
                ]
            }
            errors = []

            candidates = load_candidate_file(
                source,
                topic=f"Study the real data at {data_path}",
                feasibility=feasibility,
                validation_errors=errors,
            )

            self.assertEqual(
                [idea["Name"] for idea in candidates],
                ["idea_0", "idea_2", "idea_3"],
            )
            self.assertEqual(errors[0]["candidate_index"], 1)
            self.assertIn("not an exact source column", errors[0]["error"])


if __name__ == "__main__":
    unittest.main()
