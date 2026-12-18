import contextlib
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

from scripts import resume_paper_pipeline


class ResumePaperPipelineTest(unittest.TestCase):
    def test_skip_review_records_status_without_calling_review_adapters(self):
        with tempfile.TemporaryDirectory() as tmp:
            experiment = Path(tmp)
            summary = experiment / "logs/0-run/research_summary.json"
            summary.parent.mkdir(parents=True)
            summary.write_text("{}", encoding="utf-8")

            def write_paper(**kwargs):
                pdf = Path(kwargs["base_folder"]) / "recovered_final.pdf"
                pdf.write_bytes(b"%PDF-1.4\n")
                return True

            archive = mock.Mock()
            argv = [
                "resume_paper_pipeline.py",
                str(experiment),
                "--model",
                "test-model",
                "--skip-review",
            ]
            with (
                mock.patch.object(sys, "argv", argv),
                mock.patch.object(resume_paper_pipeline, "prepare_writeup_inputs",
                                  return_value={"ready": True}) as readiness,
                mock.patch.object(resume_paper_pipeline, "verify_generated_pdf",
                                  return_value={"verified": True}) as verification,
                mock.patch.object(resume_paper_pipeline, "start_archive", return_value=archive),
                mock.patch.object(
                    resume_paper_pipeline,
                    "archive_phase",
                    side_effect=lambda *args, **kwargs: contextlib.nullcontext(),
                ),
                mock.patch.object(resume_paper_pipeline, "gather_citations", return_value=""),
                mock.patch.object(
                    resume_paper_pipeline,
                    "perform_workshop_writeup",
                    side_effect=write_paper,
                ),
                mock.patch.object(resume_paper_pipeline, "load_paper") as load_paper,
                mock.patch.object(resume_paper_pipeline, "create_client") as create_client,
                mock.patch.object(resume_paper_pipeline, "perform_review") as perform_review,
                mock.patch.object(
                    resume_paper_pipeline,
                    "perform_imgs_cap_ref_review",
                ) as image_review,
            ):
                self.assertEqual(resume_paper_pipeline.main(), 0)

            status = json.loads(
                (experiment / "review_status.json").read_text(encoding="utf-8")
            )
            self.assertEqual(status["status"], "skipped")
            self.assertEqual(status["model"], "test-model")
            self.assertTrue(status["pdf_path"].endswith("recovered_final.pdf"))
            readiness.assert_called_once_with(experiment.resolve())
            verification.assert_called_once_with(experiment.resolve(), experiment.resolve() / "recovered_final.pdf")
            load_paper.assert_not_called()
            create_client.assert_not_called()
            perform_review.assert_not_called()
            image_review.assert_not_called()
            archive.close.assert_called_once()


if __name__ == "__main__":
    unittest.main()
