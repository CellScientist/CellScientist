import copy
import unittest

from ai_scientist.research_contract import (
    topic_required_native_tools,
    topic_local_data_paths,
    validate_research_contract,
    validate_topic_data_paths,
)
import test_ideation_native_tools as ideation_test_support


class ResearchContractTest(unittest.TestCase):
    def setUp(self):
        self.idea = {
            "Name": "contract_test",
            "Research Contract": ideation_test_support.NativeIdeationToolTest._contract(),
        }

    def test_complete_contract_is_valid(self):
        self.assertIs(validate_research_contract(self.idea), self.idea)

    def test_missing_metric_denominator_is_rejected(self):
        idea = copy.deepcopy(self.idea)
        del idea["Research Contract"]["primary_metric"]["denominator"]

        with self.assertRaisesRegex(ValueError, "denominator"):
            validate_research_contract(idea)

    def test_falsification_test_requires_explicit_required_flag(self):
        idea = copy.deepcopy(self.idea)
        del idea["Research Contract"]["falsification_tests"][0]["required"]

        with self.assertRaisesRegex(ValueError, "required"):
            validate_research_contract(idea)

    def test_unknown_contract_version_is_rejected(self):
        idea = copy.deepcopy(self.idea)
        idea["Research Contract"]["version"] = "2.0"

        with self.assertRaisesRegex(ValueError, "version"):
            validate_research_contract(idea)

    def test_local_topic_paths_must_survive_finalization(self):
        workshop = "Use `/data/patients.csv` and `/data/cells.csv.gz`."
        contract = self.idea["Research Contract"]
        contract["data_source_constraints"]["primary_data_paths"] = [
            {
                "path": "/data/patients.csv",
                "role": "patient outcomes",
                "identifier_column": "patient_id",
            }
        ]

        with self.assertRaisesRegex(ValueError, "cells.csv.gz"):
            validate_topic_data_paths(self.idea, workshop)

        contract["data_source_constraints"]["primary_data_paths"].append(
            {
                "path": "/data/cells.csv.gz",
                "role": "cell annotations",
                "identifier_column": "sampleID",
            }
        )
        self.assertIs(validate_topic_data_paths(self.idea, workshop), self.idea)

    def test_native_output_placeholders_are_not_topic_source_paths(self):
        workshop = """
        Use `/data/source.h5ad`.
        Write `{native_artifact_dir}/qc.h5ad` and
        `{native_artifact_dir}/de.json` during native execution.
        """
        self.assertEqual(topic_local_data_paths(workshop), {"/data/source.h5ad"})

    def test_topic_native_tool_plan_is_preserved_in_order(self):
        workshop = """
        Every contract must preserve provider-native calls in this order.
        1. `InspectAnnData`
        2. `ScanpyQC`
        3. `ScanpyPreprocess`
        4. `ScanpyDifferentialExpression`

        The scientific analysis follows afterward.
        """
        self.assertEqual(
            topic_required_native_tools(workshop),
            [
                "InspectAnnData",
                "ScanpyQC",
                "ScanpyPreprocess",
                "ScanpyDifferentialExpression",
            ],
        )

    def test_topic_native_tool_omission_is_rejected(self):
        workshop = """
        Require provider-native calls in this order.
        1. `InspectAnnData`
        2. `ScanpyQC`
        3. `ScanpyPreprocess`
        """
        constraints = self.idea["Research Contract"]["data_source_constraints"]
        constraints["primary_data_paths"] = [
            {
                "path": "/data/source.h5ad",
                "role": "source observations",
                "identifier_column": "donor_id",
            }
        ]
        constraints["required_native_tools"] = ["InspectAnnData", "ScanpyQC"]
        constraints["required_native_tool_calls"] = [
            {"tool_name": "InspectAnnData", "arguments": {"input_path": "/data/source.h5ad"}},
            {
                "tool_name": "ScanpyQC",
                "arguments": {
                    "input_path": "/data/source.h5ad",
                    "output_path": "{native_artifact_dir}/scanpy_qc.h5ad",
                },
            },
        ]
        with self.assertRaisesRegex(ValueError, "changed the Topic Seed native-tool plan"):
            validate_topic_data_paths(self.idea, workshop)

        self.assertIs(
            validate_topic_data_paths(
                self.idea,
                workshop,
                enforce_native_tool_plan=False,
            ),
            self.idea,
        )

    def test_undeclared_primary_paths_are_rejected(self):
        workshop = "Use `/data/source.h5ad`."
        self.idea["Research Contract"]["data_source_constraints"][
            "primary_data_paths"
        ] = [
            {
                "path": "/data/source.h5ad",
                "role": "source observations",
                "identifier_column": "donor_id",
            },
            {
                "path": "/runtime/qc.h5ad",
                "role": "derived QC output",
                "identifier_column": "donor_id",
            },
        ]

        with self.assertRaisesRegex(ValueError, "not declared by the Topic Seed"):
            validate_topic_data_paths(self.idea, workshop)

    def test_record_semantics_are_not_decided_by_keyword_matching(self):
        records = (
            "artifact paths and checksums",
            "SHA-256 fingerprint for every source file",
            "code tree hash verification",
            "content hash for the analysis table",
            "Do not record or request hashes, checksums, or file-integrity fingerprints.",
            "No hashes or checksums.",
            "Stage handoff manifests without SHA-256, checksums, file/content hashes, code-tree hashes, or other integrity fingerprints.",
            "不记录哈希或校验和。",
        )
        for record in records:
            with self.subTest(record=record):
                idea = copy.deepcopy(self.idea)
                idea["Research Contract"]["required_raw_records"].append(record)
                self.assertIs(validate_research_contract(idea), idea)

    def test_raw_record_structure_remains_mandatory(self):
        for records in ([], [""], ["   "], [17], [{"record": "an observation"}]):
            with self.subTest(records=records):
                idea = copy.deepcopy(self.idea)
                idea["Research Contract"]["required_raw_records"] = records
                with self.assertRaisesRegex(ValueError, "required_raw_records"):
                    validate_research_contract(idea)

    def test_biological_cell_hashing_record_is_not_a_file_hash(self):
        self.idea["Research Contract"]["required_raw_records"].append(
            "observed cell hashing multiplexing assignments"
        )
        self.assertIs(validate_research_contract(self.idea), self.idea)

    def test_more_than_two_required_falsification_tests_are_rejected(self):
        tests = self.idea["Research Contract"]["falsification_tests"]
        tests.extend(
            [
                {
                    "test": f"negative control {index}",
                    "rationale": "detect implementation artifacts",
                    "acceptance_criterion": "finite calibrated result",
                    "required": True,
                }
                for index in range(2)
            ]
        )

        with self.assertRaisesRegex(ValueError, "at most 2 required tests"):
            validate_research_contract(self.idea)

    def test_native_tool_call_plan_must_match_declared_order(self):
        constraints = self.idea["Research Contract"]["data_source_constraints"]
        constraints["required_native_tools"] = ["InspectAnnData", "ScanpyQC"]
        constraints["required_native_tool_calls"] = [
            {
                "tool_name": "InspectAnnData",
                "arguments": {"input_path": "/data/input.h5ad"},
            },
            {
                "tool_name": "ScanpyQC",
                "arguments": {
                    "input_path": "/data/input.h5ad",
                    "output_path": "{native_artifact_dir}/scanpy_qc.h5ad",
                },
            },
        ]
        self.assertIs(validate_research_contract(self.idea), self.idea)

        constraints["required_native_tool_calls"].reverse()
        with self.assertRaisesRegex(ValueError, "same order"):
            validate_research_contract(self.idea)


if __name__ == "__main__":
    unittest.main()
