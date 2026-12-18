import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import pymupdf

from ai_scientist.manuscript_writing import finish_manuscript, pdf_layout_report, review_pdf_visuals
from ai_scientist.manuscript_inputs import build_figure_evidence
from tests.test_normal_writeup import compile_fixture, manuscript


class ManuscriptFailureTest(unittest.TestCase):
    def run_writer(self, base, response):
        (base / "latex").mkdir()
        return finish_manuscript(
            base_folder=str(base), initial_latex=manuscript("icbinb", "Draft"),
            figure_evidence={"recorded_result": "Recorded result 0.17"},
            verified_citations="", plot_names=[], client=object(),
            model="test", respond=response,
            compile_pdf=compile_fixture, page_limit=4, style="icbinb",
        )

    def test_failed_required_polish_does_not_publish_draft_or_stale_pdf(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            final = base / f"{base.name}_final.pdf"
            final.write_bytes(b"stale")
            with self.assertRaises(RuntimeError):
                self.run_writer(base, mock.Mock(side_effect=RuntimeError("provider unavailable")))
            self.assertFalse(final.exists())
            self.assertTrue((base / "writing_stages/01_draft.pdf").exists())
            self.assertEqual(json.loads((base / "writing_pipeline.json").read_text())["status"], "failed")

    def test_polish_repair_does_not_receive_experimental_context(self):
        with tempfile.TemporaryDirectory() as tmp:
            response = mock.Mock(side_effect=[
                ("```latex\n" + manuscript("icbinb", r"Wrong \includegraphics{missing.png}") + "\n```", []),
                ("```latex\n" + manuscript("icbinb", "Repaired polish") + "\n```", []),
                ("```latex\n" + manuscript("icbinb", "Final") + "\n```", []),
            ])
            self.assertTrue(self.run_writer(Path(tmp), response))
            repair = response.call_args_list[1].kwargs["prompt"]
            self.assertIn("missing.png", repair)
            self.assertNotIn("Recorded result 0.17", repair)
            self.assertIn("Recorded result 0.17", response.call_args_list[2].kwargs["prompt"])
            report = json.loads((Path(tmp) / "writing_pipeline.json").read_text())
            self.assertEqual(report["stages"][1]["mechanical_repairs"], 1)

    def test_figure_repair_keeps_related_result_evidence(self):
        with tempfile.TemporaryDirectory() as tmp:
            response = mock.Mock(side_effect=[
                ("```latex\n" + manuscript("icbinb", "Polished") + "\n```", []),
                ("```latex\n" + manuscript("icbinb", r"Wrong \includegraphics{missing.png}") + "\n```", []),
                ("```latex\n" + manuscript("icbinb", "Repaired figures") + "\n```", []),
            ])
            self.assertTrue(self.run_writer(Path(tmp), response))
            self.assertNotIn("Recorded result 0.17", response.call_args_list[0].kwargs["prompt"])
            for call in response.call_args_list[1:]:
                self.assertIn("Recorded result 0.17", call.kwargs["prompt"])
                self.assertIsNone(call.kwargs["msg_history"])
            report = json.loads((Path(tmp) / "writing_pipeline.json").read_text())
            self.assertEqual(report["stages"][2]["mechanical_repairs"], 1)

    def test_final_pagination_overrun_is_recorded_without_further_model_calls(self):
        with tempfile.TemporaryDirectory() as tmp:
            response = mock.Mock(side_effect=[
                ("```latex\n" + manuscript("icbinb", "Polished") + "\n```", []),
                ("```latex\n" + manuscript("icbinb", "Figures") + "\n```", []),
            ])

            def layout(pdf_path, page_limit):
                name = Path(pdf_path).name
                within_limit = False
                if name.startswith(("01_draft", "02_polish")):
                    within_limit = True
                return {
                    "main_text_pages": 4 if within_limit else 5,
                    "page_limit": page_limit,
                    "within_limit": within_limit,
                }

            with mock.patch(
                "ai_scientist.manuscript_writing.pdf_layout_report",
                side_effect=layout,
            ):
                self.assertTrue(self.run_writer(Path(tmp), response))

            report = json.loads((Path(tmp) / "writing_pipeline.json").read_text())
            self.assertEqual(
                [stage["name"] for stage in report["stages"]],
                ["01_draft", "02_polish", "03_figures"],
            )
            self.assertFalse(report["final_layout"]["within_limit"])
            self.assertIn("exceeds page limit", report["pagination_warning"])
            self.assertEqual(response.call_count, 2)

    def test_figure_evidence_keeps_results_and_referenced_data_not_plans(self):
        summaries = {"MANUSCRIPT_EVIDENCE": {
            "research_contract": {"hypothesis": "DO_NOT_INCLUDE"},
            "evidence_ledger": {"plan": "DO_NOT_INCLUDE"},
            "selected_stages": [{
                "stage_number": 1, "plan": "DO_NOT_INCLUDE",
                "reflection": {"summary": "DO_NOT_INCLUDE"},
                "artifacts": [
                    {"name": "primary_result.json", "content": {"estimate": 0.17}},
                    {"name": "custom_points.csv", "row_count": 80,
                     "columns": ["estimate"], "preview": [{"estimate": "0.17"}]},
                    {"name": "module_manifest.json", "content": "DO_NOT_INCLUDE"},
                ],
            }],
        }}
        evidence = build_figure_evidence(
            summaries, plot_names=["figure.png"], plot_descriptions="Two donor groups",
            plotting_code="data = read_csv('/saved/custom_points.csv')",
        )
        artifacts = evidence["recorded_results"][0]["result_artifacts"]
        self.assertEqual([item["name"] for item in artifacts], ["primary_result.json", "custom_points.csv"])
        self.assertEqual(artifacts[1]["row_count"], 80)
        self.assertNotIn("DO_NOT_INCLUDE", json.dumps(evidence))
        self.assertIn("research_contract", summaries["MANUSCRIPT_EVIDENCE"])

    def test_legacy_figure_evidence_keeps_result_summary_without_plan(self):
        evidence = build_figure_evidence(
            {"DRAFT_SUMMARY": {"best node": {
                "analysis": "Observed effect 0.17", "metric": 0.17,
                "overall_plan": "DO_NOT_INCLUDE", "code": "DO_NOT_INCLUDE",
            }}}, plot_names=[], plot_descriptions="Unavailable", plotting_code="",
        )
        self.assertIn("Observed effect 0.17", json.dumps(evidence))
        self.assertNotIn("DO_NOT_INCLUDE", json.dumps(evidence))

    def test_body_mentions_of_references_do_not_end_main_text(self):
        with tempfile.TemporaryDirectory() as tmp:
            pdf = Path(tmp) / "paper.pdf"
            with pymupdf.open() as doc:
                for _ in range(5):
                    doc.new_page().insert_text((50, 50), "References to existing methods appear in the discussion.")
                doc.new_page().insert_text((50, 50), "References")
                doc.save(pdf)
            report = pdf_layout_report(pdf, 4)
            self.assertEqual(report["main_text_pages"], 5)
            self.assertFalse(report["within_limit"])

    def test_visual_review_reads_rendered_pages_including_tables(self):
        with tempfile.TemporaryDirectory() as tmp:
            pdf = Path(tmp) / "paper.pdf"
            compile_fixture(None, pdf)
            with mock.patch("ai_scientist.vlm.get_response_from_vlm", return_value=("Table label needs units", [])) as review:
                report = review_pdf_visuals(pdf, object(), "test")
            self.assertEqual(report["pages_reviewed"], 2)
            self.assertEqual(len(review.call_args.kwargs["image_paths"]), 2)
            self.assertIn("table", review.call_args.kwargs["msg"])


if __name__ == "__main__":
    unittest.main()
