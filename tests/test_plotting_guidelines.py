import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from ai_scientist.plotting_guidelines import SCIENTIFIC_PLOTTING_GUIDELINES
from ai_scientist.treesearch.parallel_agent import (
    MinimalAgent,
    _plotting_research_context,
)


class PlottingGuidelinesTest(unittest.TestCase):
    def test_shared_standard_requires_print_safe_figures(self):
        text = "\n".join(SCIENTIFIC_PLOTTING_GUIDELINES).lower()
        for required in (
            "white figure background",
            "high-contrast text",
            "color-blind-safe",
            "categorical",
            "incompatible units",
            "confidence intervals",
            "synthetic fallback",
            "bbox_inches='tight'",
        ):
            self.assertIn(required, text)

    def test_legacy_aggregator_system_prompt_includes_shared_standard(self):
        # Importing perform_plotting pulls in the optional VLM stack, which is
        # not required to verify prompt wiring. Check the source-level wiring
        # and the shared contract independently.
        source = Path("ai_scientist/perform_plotting.py").read_text(encoding="utf-8")
        self.assertIn("SCIENTIFIC_PLOTTING_SYSTEM_RULES", source)
        prompt = "\n".join(SCIENTIFIC_PLOTTING_GUIDELINES).lower()
        self.assertIn("scientific publication figure standard", prompt)
        self.assertIn("white figure background", prompt)
        self.assertIn("transparent backgrounds", prompt)

    def test_stage_plotting_prompt_includes_shared_standard(self):
        captured = {}
        agent = MinimalAgent.__new__(MinimalAgent)
        agent.task_desc = "research task"
        agent.cfg = SimpleNamespace(
            agent=SimpleNamespace(k_fold_validation=1),
            exec=SimpleNamespace(timeout=3600),
        )
        agent.stage_name = None
        agent.evaluation_metrics = "metric"
        agent.data_preview = None
        agent.plan_and_code_query = lambda prompt: (
            captured.setdefault("prompt", prompt) and "plan",
            "import matplotlib.pyplot as plt",
        )
        node = SimpleNamespace(code="print('data-backed result')")
        with tempfile.TemporaryDirectory() as tmp, mock.patch(
            "ai_scientist.treesearch.parallel_agent.is_real_data_research",
            return_value=False,
        ), mock.patch(
            "ai_scientist.treesearch.parallel_agent.find_numpy_experiment_indexes",
            return_value=[],
        ):
            MinimalAgent._generate_plotting_code(agent, node, str(Path(tmp)))

        prompt_text = str(captured["prompt"]).lower()
        self.assertIn("white figure background", prompt_text)
        self.assertIn("incompatible units", prompt_text)
        self.assertIn("dummy curves", prompt_text)

    def test_final_plotting_receives_question_and_completed_results(self):
        captured = {}
        agent = MinimalAgent.__new__(MinimalAgent)
        agent.task_desc = """Title:
Donor-level transfer study
Abstract:
Test whether a transcriptomic score transfers between donor cohorts.
Short Hypothesis:
The score improves held-out donor discrimination.
Research Contract (pre-experiment, binding):
SECRET_CONTRACT_TOKEN
"""
        agent.cfg = SimpleNamespace(
            agent=SimpleNamespace(k_fold_validation=1),
            exec=SimpleNamespace(timeout=3600),
        )
        agent.stage_name = "stage_4_sensitivity_validation"
        agent.evaluation_metrics = "metric"
        agent.data_preview = None
        agent.plan_and_code_query = lambda prompt, **kwargs: (
            captured.setdefault("prompt", prompt) and "plan",
            "import matplotlib.pyplot as plt",
        )
        node = SimpleNamespace(
            code="print('data-backed result')",
            analysis="Held-out donor performance decreased relative to baseline.",
        )
        with tempfile.TemporaryDirectory() as tmp, mock.patch(
            "ai_scientist.treesearch.parallel_agent.is_real_data_research",
            return_value=True,
        ):
            MinimalAgent._generate_plotting_code(agent, node, str(Path(tmp)))

        prompt_text = str(captured["prompt"])
        self.assertIn("Donor-level transfer study", prompt_text)
        self.assertIn("Held-out donor performance decreased", prompt_text)
        self.assertIn("what each proposed figure will help the reader understand", prompt_text)
        self.assertNotIn("SECRET_CONTRACT_TOKEN", prompt_text)

    def test_plotting_context_drops_execution_only_sections(self):
        context = _plotting_research_context("""Preamble
Title:
Scientific title
Abstract:
Scientific question
Short Hypothesis:
Directional hypothesis
Persistent evidence/action ledger (binding across stages):
SECRET_LEDGER_TOKEN
""")
        self.assertTrue(context.startswith("Title:"))
        self.assertIn("Scientific question", context)
        self.assertNotIn("SECRET_LEDGER_TOKEN", context)


if __name__ == "__main__":
    unittest.main()
