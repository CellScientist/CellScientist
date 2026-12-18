"""Both public writers must execute the same three manuscript stages."""
import importlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import pymupdf


def manuscript(style, text):
    venue = "iclr2025" if style == "icbinb" else "icml2025"
    return (
        "\\documentclass{article}\n\\usepackage{" + venue + "}\n"
        "\\graphicspath{{../figures/}}\n"
        "\\begin{filecontents}{references.bib}\n"
        "@article{example, title={Example}, year={2026}}\n"
        "\\end{filecontents}\n\\begin{document}\n" + text + "\n\\end{document}"
    )


def compile_fixture(_latex_folder, pdf_path):
    with pymupdf.open() as doc:
        doc.new_page().insert_text((50, 50), "Observed donor result")
        doc.new_page().insert_text((50, 50), "References")
        doc.save(pdf_path)
    return True


class WriteupStagesTest(unittest.TestCase):
    def test_both_writers_partition_idea_contract_and_results_by_writing_stage(self):
        for style, module_name in (("normal", "perform_writeup"), ("icbinb", "perform_icbinb_writeup")):
            with self.subTest(style=style), tempfile.TemporaryDirectory() as tmp:
                module = importlib.import_module("ai_scientist." + module_name)
                base = Path(tmp)
                idea_text = (
                    "# Donor states\nQuestion about donor states\n"
                    "## Research Contract\n### primary_metric\nFULL_IDEA_CONTRACT_ONLY\n"
                    "## Related Work\nRelevant observed biology\n"
                )
                (base / "idea.md").write_text(idea_text)
                (base / "manuscript_evidence.json").write_text(json.dumps({
                    "research_contract": {
                        "research_question": "Preserve donor signal?",
                        "primary_metric": {"name": "Donor association"},
                        "data_source_constraints": {"audit_only": "FULL_EVIDENCE_CONTRACT_ONLY"},
                    },
                    "selected_stages": [{
                        "stage_number": 1,
                        "analysis": "Observed effect 0.17; 18 donors",
                        "plan": "ORIGINAL_RESEARCH_PLAN_ONLY",
                        "reflection": {"summary": "CONTRACT_REVIEW_ONLY"},
                        "artifacts": [{
                            "name": "primary_result.json", "path": "/saved/primary_result.json",
                            "content": {"estimate": 0.17, "n_donors": 18, "units": "log2 units",
                                        "research_contract": {"instruction": "NESTED_CONTRACT_ONLY"}},
                        }],
                    }],
                }))
                (base / "auto_plot_aggregator.py").write_text("# PLOTTING_CODE_ONLY\nprint('figure')\n")
                answers = [manuscript(style, value) for value in ("Draft finding", "Polished finding", "Figure aligned finding")]
                with mock.patch.object(module, "create_client", return_value=(object(), "test-model")), \
                     mock.patch.object(module, "get_response_from_llm", side_effect=[("```latex\n" + item + "\n```", []) for item in answers]) as respond, \
                     mock.patch.object(module, "compile_latex", side_effect=compile_fixture), \
                     mock.patch.dict("os.environ", {"AI_SCIENTIST_DISABLE_VLM": "1"}):
                    self.assertTrue(module.perform_writeup(
                        str(base), citations_text="@article{example, title={Example}, year={2026}}",
                        small_model="test-model", big_model="test-model",
                        n_writeup_reflections=0,
                    ))
                self.assertEqual(respond.call_count, 3)
                prompts = [call.kwargs["prompt"] for call in respond.call_args_list]
                systems = [call.kwargs["system_message"] for call in respond.call_args_list]
                self.assertIn("Draft finding", prompts[1])
                self.assertIn("Polished finding", prompts[2])
                for prompt in prompts:
                    self.assertNotIn("FULL_IDEA_CONTRACT_ONLY", prompt)
                    self.assertNotIn("FULL_EVIDENCE_CONTRACT_ONLY", prompt)
                    self.assertIn("@article{example", prompt)
                for value in ["Question about donor states", "Relevant observed biology",
                              "Preserve donor signal?", "Donor association",
                              "ORIGINAL_RESEARCH_PLAN_ONLY", "CONTRACT_REVIEW_ONLY"]:
                    self.assertIn(value, prompts[0])
                    for prompt, system in zip(prompts[1:], systems[1:]):
                        self.assertNotIn(value, prompt + system)
                self.assertIn("Observed effect 0.17; 18 donors", prompts[0])
                self.assertNotIn("Observed effect 0.17; 18 donors", prompts[1])
                self.assertNotIn("PLOTTING_CODE_ONLY", prompts[1])
                self.assertNotIn("log2 units", prompts[1])
                self.assertNotIn("PLOTTING_CODE_ONLY", prompts[2])
                self.assertRegex(prompts[2], r'"estimate"\s*:\s*0[.]17\b')
                self.assertIn("log2 units", prompts[2])
                self.assertNotIn("NESTED_CONTRACT_ONLY", prompts[2])
                for call in respond.call_args_list[1:]:
                    self.assertIsNone(call.kwargs["msg_history"])
                self.assertEqual((base / "idea.md").read_text(), idea_text)
                self.assertIn("Whole-paper polishing", systems[1])
                self.assertIn("Figure, table, and text consistency", systems[2])
                self.assertEqual((base / "latex/template.tex").read_text(), answers[2])
                report = json.loads((base / "writing_pipeline.json").read_text())
                self.assertEqual(report["status"], "completed")
                self.assertEqual([item["name"] for item in report["stages"]], ["01_draft", "02_polish", "03_figures"])
                self.assertEqual(report["visual_review"]["status"], "unavailable")
                figure_evidence = (base / "writing_stages/figure_evidence.json").read_text()
                self.assertIn('"estimate": 0.17', figure_evidence)
                self.assertIn("PLOTTING_CODE_ONLY", figure_evidence)
                self.assertNotIn("research_contract", figure_evidence)
                self.assertTrue(Path(report["final_pdf"]).is_file())


if __name__ == "__main__":
    unittest.main()
