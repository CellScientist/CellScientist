import json
import tempfile
import unittest
from pathlib import Path

from ai_scientist.pipeline_outcome import PipelineOutcome


class PipelineOutcomeTest(unittest.TestCase):
    def test_success_requires_real_pdf(self):
        with tempfile.TemporaryDirectory() as tmp:
            status_path = Path(tmp) / "pipeline_status.json"
            outcome = PipelineOutcome(status_path)
            with self.assertRaisesRegex(ValueError, "requires an existing"):
                outcome.finish(
                    "succeeded",
                    phase="complete",
                    reason="done",
                    paper_pdf=Path(tmp) / "missing.pdf",
                )
            pdf = Path(tmp) / "paper.pdf"
            pdf.write_bytes(b"%PDF-1.4\n")
            result = outcome.finish(
                "succeeded",
                phase="complete",
                reason="paper generated",
                paper_pdf=pdf,
            )
            self.assertTrue(result["pdf_produced"])
            self.assertEqual(json.loads(status_path.read_text())["status"], "succeeded")

    def test_controlled_failure_does_not_require_pdf_or_traceback(self):
        with tempfile.TemporaryDirectory() as tmp:
            outcome = PipelineOutcome(Path(tmp) / "pipeline_status.json")
            try:
                raise RuntimeError("no stage-valid result")
            except RuntimeError as exc:
                result = outcome.finish_exception(
                    "controlled_failure",
                    phase="stage_1b_experimental_analysis",
                    exception=exc,
                    include_traceback=False,
                )
            self.assertFalse(result["pdf_produced"])
            self.assertNotIn("traceback", result)

    def test_analysis_only_success_is_explicit(self):
        with tempfile.TemporaryDirectory() as tmp:
            outcome = PipelineOutcome(Path(tmp) / "pipeline_status.json")
            result = outcome.finish(
                "succeeded",
                phase="analysis_complete",
                reason="writeup explicitly skipped",
                details={"analysis_only": True},
            )
            self.assertTrue(result["analysis_only"])
            self.assertFalse(result["pdf_produced"])

    def test_reporting_recovery_reconciles_existing_pdf(self):
        with tempfile.TemporaryDirectory() as tmp:
            status_path = Path(tmp) / "pipeline_status.json"
            outcome = PipelineOutcome(status_path)
            outcome.finish_exception(
                "cancelled", phase="writeup", exception=KeyboardInterrupt(),
                include_traceback=False,
            )
            pdf = Path(tmp) / "paper.pdf"
            pdf.write_bytes(b"%PDF-1.4\n")
            recovered = PipelineOutcome.load(status_path).reconcile_pdf(pdf)
            self.assertEqual(recovered["status"], "succeeded")
            self.assertTrue(recovered["recovered_reporting"])
            self.assertEqual(Path(recovered["paper_pdf"]), pdf.resolve())


if __name__ == "__main__":
    unittest.main()
