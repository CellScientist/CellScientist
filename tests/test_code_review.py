import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from ai_scientist.analysis_runtime import initialize_artifact_catalog, load_analysis_inputs
from ai_scientist.treesearch.code_review import (
    REVIEW_INSTRUCTIONS,
    build_review_context,
    review_feedback,
)


class CodeReviewTest(unittest.TestCase):
    def test_reviewer_is_scoped_to_execution_and_contract_scope(self):
        self.assertIn("execution readiness", REVIEW_INSTRUCTIONS)
        self.assertIn("research question", REVIEW_INSTRUCTIONS)
        for phrase in ["effect size", "weighting scheme", "p-value", "biological interpretation"]:
            self.assertIn(phrase, REVIEW_INSTRUCTIONS)
        self.assertIn("Do NOT review scientific semantics", REVIEW_INSTRUCTIONS)

    def test_uncertainty_and_unsupported_rejections_do_not_require_regeneration(self):
        for result in [
            {"decision": "proceed", "errors": []},
            {"decision": "insufficient_information", "errors": []},
            {"decision": "revise", "errors": [{"error": "May be misaligned", "evidence": ""}]},
        ]:
            with self.subTest(result=result):
                self.assertEqual(review_feedback(result), "")

    def test_error_and_evidence_are_preserved_in_regeneration_feedback(self):
        issue = {
            "location": "estimate()",
            "error": "Both methods are scored from method A predictions.",
            "evidence": "score_b = score(pred_a); contract requires a paired method comparison.",
            "correction": "Score method B from its own predictions before computing the difference.",
        }
        feedback = review_feedback({"decision": "revise", "errors": [issue]})
        for value in issue.values():
            self.assertIn(value, feedback)

    def test_review_context_uses_contract_and_actual_catalog_without_history(self):
        with tempfile.TemporaryDirectory() as tmp:
            catalog = initialize_artifact_catalog(
                Path(tmp) / "artifact_catalog.json",
                artifacts={
                    "primary_anndata": {"format": "h5ad", "producer": "Stage1A"},
                    "scanpy_preprocessed": {"format": "h5ad", "producer": "ScanpyPreprocess"},
                },
            )
            contract = {"primary_metric": {"name": "paired difference"}, "evidence_basis": ["LONG LITERATURE"]}
            task = "Research Contract (pre-experiment, binding):\n" + json.dumps(contract) + "\nOTHER HISTORY"
            code = (
                "from ai_scientist.analysis_runtime import load_analysis_inputs as load\n"
                "inputs = load(['primary_anndata', 'scanpy_preprocessed'])\n"
            )
            with mock.patch.dict(os.environ, {"AI_SCIENTIST_ARTIFACT_CATALOG": str(catalog)}, clear=True):
                context = build_review_context(
                    code=code, task_desc=task,
                    stage_name="1_experimental_analysis_1_preliminary",
                    request={"Introduction": "Implement core analysis", "Memory": "OLD FAILURES"},
                )
            self.assertEqual(context["code"], code)
            self.assertEqual(set(context["artifacts"]), {"primary_anndata", "scanpy_preprocessed"})
            self.assertEqual(context["research_contract"], {})
            self.assertIn("load_analysis_inputs", context["interfaces"])
            self.assertNotIn("resolve_feature_indices", context["interfaces"])
            self.assertEqual(context["stage"]["name"], "core_analysis")
            for excluded in ["OLD FAILURES", "OTHER HISTORY"]:
                self.assertNotIn(excluded, json.dumps(context))

    def test_missing_catalog_is_reported_as_missing_information(self):
        with mock.patch.dict(os.environ, {}, clear=True):
            context = build_review_context(
                code="print('done')", task_desc="Analyze measured data",
                stage_name=None, request={},
            )
        self.assertIn("unavailable", context["artifacts"])

    def test_loader_resolves_actual_artifacts_without_name_combination_gate(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "raw.json").write_text('{"ids": ["A", "C"]}')
            (root / "embedding.json").write_text('{"ids": ["A", "C"]}')
            catalog = initialize_artifact_catalog(
                root / "artifact_catalog.json",
                artifacts={name: {"path": str(root / filename), "format": "json"}
                           for name, filename in [("primary_anndata", "raw.json"),
                                                  ("scanpy_preprocessed", "embedding.json")]},
            )
            loaded = load_analysis_inputs(["primary_anndata", "scanpy_preprocessed"], catalog_path=catalog)
            self.assertEqual(loaded["primary_anndata"]["ids"], loaded["scanpy_preprocessed"]["ids"])
            # Actual missing inputs still fail during catalog resolution.
            with self.assertRaisesRegex(RuntimeError, "scanpy_qc"):
                load_analysis_inputs(["scanpy_qc"], catalog_path=catalog)


if __name__ == "__main__":
    unittest.main()
