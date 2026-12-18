import json
import tempfile
import unittest
from pathlib import Path

from ai_scientist.evidence_ledger import EvidenceLedger


class EvidenceLedgerTest(unittest.TestCase):
    def test_scientific_followups_do_not_enter_blocking_ledger(self):
        with tempfile.TemporaryDirectory() as tmp:
            ledger = EvidenceLedger(Path(tmp) / "action_ledger.json")
            ledger.ingest_reflection(
                {
                    "validity": "invalid",
                    "blocking_anomalies": [],
                    "required_actions": ["Test a different biological mechanism."],
                    "suggested_improvements": [
                        "Test a different biological mechanism."
                    ],
                    "action_resolutions": [],
                },
                stage_name="1_experimental_analysis_1_preliminary",
                node_id="n0",
                artifact_roots=[tmp],
            )

            self.assertEqual(ledger.actions, [])

    def test_semantic_duplicates_share_one_action_and_keep_provenance(self):
        with tempfile.TemporaryDirectory() as tmp:
            ledger = EvidenceLedger(Path(tmp) / "action_ledger.json")
            ledger.ingest_reflection(
                {
                    "validity": "suspicious",
                    "required_actions": [
                        "ACTION_DATA_FATAL_01: Abandon the MPI ratio and fit separate FOLR2 and VCAN terms."
                    ],
                    "action_resolutions": [],
                },
                stage_name="1_experimental_analysis_1_preliminary",
                node_id="n1",
                artifact_roots=[tmp],
            )
            ledger.ingest_reflection(
                {
                    "validity": "suspicious",
                    "required_actions": [
                        "ACTION_DATA_FATAL_01: Replace the correlated MPI ratio with separate additive FOLR2/VCAN predictors."
                    ],
                    "action_resolutions": [],
                },
                stage_name="1_experimental_analysis_1_preliminary",
                node_id="n2",
                artifact_roots=[tmp],
            )

            self.assertEqual(len(ledger.actions), 1)
            self.assertEqual(len(ledger.actions[0]["aliases"]), 2)
            self.assertEqual(
                [item["node_id"] for item in ledger.actions[0]["occurrences"]],
                ["n1", "n2"],
            )

    def test_actions_persist_until_validated_artifact_closes_them(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / "action_ledger.json"
            ledger = EvidenceLedger(path)
            ledger.ingest_reflection(
                {
                    "validity": "valid",
                    "required_actions": ["Save raw evidence for every patient."],
                    "action_resolutions": [],
                },
                stage_name="1_experimental_analysis_1_preliminary",
                node_id="n1",
                artifact_roots=[root],
            )
            action_id = ledger.actions[0]["action_id"]
            self.assertEqual(ledger.actions[0]["status"], "open")

            # Omitting an old action in a later reflection cannot erase it.
            ledger.ingest_reflection(
                {
                    "validity": "valid",
                    "required_actions": [],
                    "action_resolutions": [],
                },
                stage_name="2_robustness_validation_1_preliminary",
                node_id="n2",
                artifact_roots=[root],
            )
            self.assertEqual(ledger.actions[0]["status"], "open")

            # A prose-only resolution attempt is rejected.
            ledger.ingest_reflection(
                {
                    "validity": "valid",
                    "required_actions": [],
                    "action_resolutions": [
                        {
                            "action_id": action_id,
                            "resolution": "resolved",
                            "rationale": "implemented",
                            "evidence_artifacts": [],
                        }
                    ],
                },
                stage_name="2_robustness_validation_1_preliminary",
                node_id="n3",
                artifact_roots=[root],
            )
            self.assertEqual(ledger.actions[0]["status"], "open")
            self.assertFalse(ledger.resolution_attempts[-1]["accepted"])

            evidence = root / "patient_records.json"
            evidence.write_text(
                json.dumps({"patients": [{"id": "P1", "score": 0.2}]}),
                encoding="utf-8",
            )
            ledger.ingest_reflection(
                {
                    "validity": "valid",
                    "required_actions": [],
                    "action_resolutions": [
                        {
                            "action_id": action_id,
                            "resolution": "resolved",
                            "rationale": "Patient-level records are now saved.",
                            "evidence_artifacts": [str(evidence)],
                        }
                    ],
                },
                stage_name="2_robustness_validation_1_preliminary",
                node_id="n4",
                artifact_roots=[root],
            )

            self.assertEqual(ledger.actions[0]["status"], "resolved")
            self.assertTrue(ledger.actions[0]["resolution_evidence"])
            reloaded = EvidenceLedger(path)
            self.assertEqual(reloaded.actions[0]["status"], "resolved")

    def test_terminal_outcome_waives_only_future_actions_with_evidence(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ledger = EvidenceLedger(root / "action_ledger.json")
            ledger.ingest_reflection(
                {
                    "validity": "valid",
                    "required_actions": ["Run patient-level permutation validation."],
                    "action_resolutions": [],
                },
                stage_name="1_experimental_analysis_1_preliminary",
                node_id="n1",
                artifact_roots=[root],
            )
            audit = root / "feasibility_and_design_audit.json"
            audit.write_text(
                json.dumps({"status": "underpowered", "events": 2}),
                encoding="utf-8",
            )
            ledger.ingest_reflection(
                {
                    "validity": "valid",
                    "terminal_scientific_outcome": True,
                    "required_actions": [],
                    "action_resolutions": [],
                },
                stage_name="1_experimental_analysis_1_preliminary",
                node_id="n2",
                artifact_roots=[root],
            )
            self.assertEqual(ledger.actions[0]["status"], "waived")
            self.assertIn("terminal", ledger.actions[0]["resolution"].lower())


if __name__ == "__main__":
    unittest.main()
