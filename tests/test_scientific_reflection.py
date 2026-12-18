import tempfile
import unittest
from pathlib import Path

import numpy as np

from ai_scientist.scientific_reflection import (
    apply_stage_action_gate,
    apply_prespecified_terminal_gate,
    detect_reflection_evidence,
    enforce_machine_evidence,
    summarize_experiment_artifacts,
)


class ScientificReflectionEvidenceTest(unittest.TestCase):
    def test_later_validation_actions_do_not_block_stage_one(self):
        result = apply_stage_action_gate(
            {
                "validity": "valid",
                "required_actions": [
                    "Run the prespecified permutation and bootstrap validation."
                ],
            },
            "1_experimental_analysis_1_first_attempt",
        )

        self.assertTrue(result["stage_valid"])
        self.assertFalse(result["publication_valid"])
        self.assertEqual(result["action_ledger"][0]["due_stage"], 3)

    def test_data_integrity_action_blocks_stage_one(self):
        result = apply_stage_action_gate(
            {
                "validity": "valid",
                "required_actions": ["Resolve the patient identifier join mismatch."],
            },
            "1_experimental_analysis_1_first_attempt",
        )

        self.assertFalse(result["stage_valid"])
        self.assertTrue(result["blocking_actions"])

    def test_scientifically_invalid_result_is_advisory_not_a_gate(self):
        result = apply_stage_action_gate(
            {
                "validity": "invalid",
                "blocking_anomalies": [],
                "required_actions": [
                    "Explore an alternative biological mechanism in future work."
                ],
                "suggested_improvements": [
                    "Explore an alternative biological mechanism in future work."
                ],
            },
            "1_experimental_analysis_1_first_attempt",
        )

        self.assertTrue(result["stage_valid"])
        self.assertTrue(result["publication_valid"])
        self.assertEqual(result["scientific_validity"], "invalid")
        self.assertEqual(result["blocking_actions"], [])

    def test_saved_boundary_values_trigger_saturation_warning(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "experiment_data.npy"
            np.save(
                path,
                {
                    "summary": [
                        {"metric": "stability_rate", "value": 1.0},
                        {"metric": "stability_rate", "value": 1.0},
                    ]
                },
            )

            summary = summarize_experiment_artifacts([tmp])
            evidence = detect_reflection_evidence("", "", summary)

        self.assertIn("experiment_data.npy", summary)
        self.assertTrue(any("boundary-saturated" in item for item in evidence))

    def test_thresholded_stability_aggregation_is_flagged(self):
        code = "stable_mask = scores >= 0.5\nrate = stable_mask.mean()"
        evidence = detect_reflection_evidence(code, "", '{"files": []}')

        self.assertTrue(any("thresholded stability" in item for item in evidence))
        self.assertTrue(any("No inspectable raw" in item for item in evidence))

    def test_machine_warning_cannot_be_silently_marked_valid(self):
        reflection = {
            "validity": "valid",
            "evidence": [],
            "required_actions": [],
            "metric_semantics": {
                "status": "pass",
                "evidence": [],
                "required_actions": [],
            },
        }

        result = enforce_machine_evidence(reflection, ["metric is saturated"])

        self.assertEqual(result["validity"], "suspicious")
        self.assertEqual(result["metric_semantics"]["status"], "warning")
        self.assertTrue(result["required_actions"])

    def test_prespecified_stage_one_gate_is_a_valid_terminal_outcome(self):
        reflection = {
            "validity": "invalid",
            "confidence": 0.9,
            "required_actions": ["run downstream inference"],
            "evidence": [],
            "contract_compliance": {
                "status": "fail",
                "matched_items": [],
                "violations": ["downstream tests missing"],
                "missing_evidence": ["bootstrap"],
            },
        }
        for dimension in (
            "data_design",
            "metric_semantics",
            "statistical_validity",
            "falsification",
        ):
            reflection[dimension] = {
                "status": "fail",
                "required_actions": ["run downstream inference"],
            }

        result = apply_prespecified_terminal_gate(
            reflection,
            "1_initial_implementation_1_preliminary",
            "primary_interpretable = False",
            "not_run_due_to_prespecified_confounding_gate",
            '{"files":[{"path":"feasibility_and_design_audit.json"}],'
            '"status":"confounded_not_interpretable_as_disease_specific"}',
        )

        self.assertEqual(result["validity"], "valid")
        self.assertTrue(result["terminal_scientific_outcome"])
        self.assertEqual(result["required_actions"], [])
        self.assertEqual(result["contract_compliance"]["status"], "pass")


if __name__ == "__main__":
    unittest.main()
