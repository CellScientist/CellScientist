import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from ai_scientist.experiment_modules import get_module_spec
from ai_scientist.treesearch.journal import Node
from ai_scientist.treesearch.parallel_agent import (
    MinimalAgent,
)


def _cfg():
    return SimpleNamespace(
        agent=SimpleNamespace(
            code=SimpleNamespace(),
            data_preview=False,
            k_fold_validation=1,
        ),
        exec=SimpleNamespace(timeout=3600),
        experiment=SimpleNamespace(num_syn_datasets=1),
    )


class ModularExperimentPipelineTest(unittest.TestCase):
    def test_stage_contracts_split_core_validation_falsification_and_sensitivity(self):
        self.assertEqual(
            get_module_spec("1_experimental_analysis_1_x").name, "core_analysis"
        )
        self.assertEqual(get_module_spec("2_anything").name, "resampling_validation")
        self.assertEqual(get_module_spec("3_anything").name, "falsification_controls")
        self.assertEqual(get_module_spec("4_anything").name, "sensitivity_validation")
        self.assertIn(
            "plot or figure generation",
            get_module_spec("1_experimental_analysis").forbidden_work,
        )
        self.assertNotIn(
            "invariant_checks.json",
            get_module_spec("1_experimental_analysis").required_outputs,
        )
        self.assertIn(
            "invariant_checks.json", get_module_spec("2_anything").required_outputs
        )

    def test_stage_one_prompt_excludes_later_modules_and_plotting(self):
        with tempfile.TemporaryDirectory() as tmp:
            bundle = Path(tmp)
            (bundle / "data_contract.json").write_text(
                json.dumps({"sources": [{"name": "patients"}]}), encoding="utf-8"
            )
            captured = {}
            agent = MinimalAgent.__new__(MinimalAgent)
            agent.task_desc = "research contract"
            agent.memory_summary = ""
            agent.cfg = _cfg()
            agent.evaluation_metrics = "metric"
            agent.stage_name = "1_experimental_analysis_1_first_attempt"
            agent.data_preview = None
            agent.plan_and_code_query = lambda prompt: (
                captured.setdefault("prompt", prompt) and "plan",
                "print('ok')",
            )
            with mock.patch.dict(
                os.environ, {"AI_SCIENTIST_PREPARED_DATA_DIR": str(bundle)}, clear=False
            ):
                agent._draft()
            text = json.dumps(captured["prompt"])
            self.assertIn("core-analysis module", text)
            self.assertIn(
                "bootstrap, permutation, or other repeated resampling", text.lower()
            )
            self.assertIn("plot or figure generation", text.lower())
            self.assertIn("ai_scientist.analysis_runtime", text)

    def test_downstream_prompt_uses_artifacts_without_copying_upstream_code(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            bundle = root / "bundle"
            bundle.mkdir()
            (bundle / "data_contract.json").write_text(
                json.dumps({"sources": [{"name": "patients"}]}), encoding="utf-8"
            )
            upstream = root / "upstream"
            upstream.mkdir()
            (upstream / "module_manifest.json").write_text(
                json.dumps(
                    {
                        "stage_name": "1_experimental_analysis_1_first_attempt",
                        "status": "ready",
                        "artifacts": [{"name": "analysis_units.csv"}],
                        "required_outputs": ["analysis_units.csv"],
                    }
                ),
                encoding="utf-8",
            )
            parent = Node(
                code="SECRET_UPSTREAM_MONOLITH = True",
                exp_results_dir=str(upstream),
                reflection={},
            )
            captured = {}
            agent = MinimalAgent.__new__(MinimalAgent)
            agent.task_desc = "research contract"
            agent.memory_summary = ""
            agent.cfg = _cfg()
            agent.evaluation_metrics = "metric"
            agent.stage_name = "2_resampling_validation_1_first_attempt"
            agent.data_preview = None
            agent.plan_and_code_query = lambda prompt: (
                captured.setdefault("prompt", prompt) and "plan",
                "from ai_scientist.analysis_runtime import load_analysis_inputs\n"
                "inputs = load_analysis_inputs(['analysis_units'])\n"
                "units = inputs['analysis_units']",
            )
            with mock.patch.dict(
                os.environ, {"AI_SCIENTIST_PREPARED_DATA_DIR": str(bundle)}, clear=False
            ):
                agent._generate_real_data_stage_module(parent)
            prompt_text = json.dumps(captured["prompt"])
            self.assertIn("load_analysis_inputs", prompt_text)
            self.assertIn(str(upstream.resolve()), prompt_text)
            self.assertNotIn("SECRET_UPSTREAM_MONOLITH", prompt_text)
            self.assertNotIn("Add that exact bundle directory", prompt_text)
            self.assertIn("load_analysis_inputs(['logical_name', ...])", prompt_text)
            self.assertIn("write_invariant_checks", prompt_text)



if __name__ == "__main__":
    unittest.main()
