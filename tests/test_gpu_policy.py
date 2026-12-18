import ast
import os
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from ai_scientist.treesearch.parallel_agent import (
    GPUManager,
    MinimalAgent,
    get_visible_gpu_ids,
)
from launch_scientist_bfts import get_available_gpus, parse_arguments


class GPUVisibilityTest(unittest.TestCase):
    def test_custom_visible_ids_are_preserved(self):
        with patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "2,5"}):
            self.assertEqual(get_visible_gpu_ids(), ["2", "5"])
            self.assertEqual(get_available_gpus(), ["2", "5"])

    def test_visible_ids_are_hard_capped_at_two(self):
        with patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "0,1,2"}):
            self.assertEqual(get_visible_gpu_ids(), ["0", "1"])
            self.assertEqual(get_available_gpus(), ["0", "1"])

    def test_minus_one_disables_gpu(self):
        with patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "-1"}):
            self.assertEqual(get_visible_gpu_ids(), [])
            self.assertEqual(get_available_gpus(), [])

    def test_gpu_manager_assigns_configured_ids(self):
        manager = GPUManager(["2", "5"])
        self.assertEqual(manager.acquire_gpu("worker_a"), "2")
        self.assertEqual(manager.acquire_gpu("worker_b"), "5")
        manager.release_gpu("worker_a")
        self.assertEqual(manager.acquire_gpu("worker_c"), "2")


class GPUGenerationPolicyTest(unittest.TestCase):
    def test_prompt_requires_real_acceleration_evidence(self):
        cfg = SimpleNamespace(
            experiment=SimpleNamespace(),
            exec=SimpleNamespace(timeout=3600),
            agent=SimpleNamespace(k_fold_validation=1),
        )
        agent = MinimalAgent("test", cfg, evaluation_metrics=[])
        guideline = "\n".join(agent._prompt_impl_guideline["Implementation guideline"])
        self.assertIn("substantial GPU-capable work", guideline)
        self.assertIn("gpu_acceleration_used", guideline)
        self.assertIn("unused torch device variable", guideline)
        self.assertIn("CPU-only Scanpy", guideline)

    def test_launcher_does_not_import_torch_before_worker_assignment(self):
        source = Path("launch_scientist_bfts.py").read_text(encoding="utf-8")
        tree = ast.parse(source)
        imported_modules = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imported_modules.extend(alias.name for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                imported_modules.append(node.module)
        self.assertNotIn("torch", imported_modules)

    def test_full_launcher_defaults_to_four_page_workshop(self):
        with patch("sys.argv", ["launch_scientist_bfts.py"]):
            args = parse_arguments()
        self.assertEqual(args.writeup_type, "icbinb")

    def test_launcher_accepts_hyphenated_skip_flag_aliases(self):
        with patch(
            "sys.argv",
            ["launch_scientist_bfts.py", "--skip-writeup", "--skip-review"],
        ):
            args = parse_arguments()
        self.assertTrue(args.skip_writeup)
        self.assertTrue(args.skip_review)

    def test_paper_wrapper_is_noninteractive(self):
        source = Path("run_ai_scientist.sh").read_text(encoding="utf-8")
        paper_branch = source.split("paper)", 1)[1].split(";;", 1)[0]
        self.assertNotIn("read -r", paper_branch)
        self.assertIn("python launch_scientist_bfts.py", paper_branch)

    def test_shell_wrappers_default_to_sol_and_forward_agent_model(self):
        main_wrapper = Path("run_ai_scientist.sh").read_text(encoding="utf-8")
        full_wrapper = Path("run_full_pipeline.sh").read_text(encoding="utf-8")
        ideation_wrapper = Path("run_ideation.sh").read_text(encoding="utf-8")
        smoke_test = Path("tests/smoke_test.py").read_text(encoding="utf-8")

        for source in (main_wrapper, full_wrapper, ideation_wrapper):
            self.assertIn('MODEL="${MODEL:-gpt-5.6-sol}"', source)

        paper_branch = main_wrapper.split("paper)", 1)[1].split(";;", 1)[0]
        evolve_branch = main_wrapper.split("evolve)", 1)[1].split(";;", 1)[0]
        self.assertIn('--model-agent "$MODEL"', paper_branch)
        self.assertIn('--model "$MODEL"', evolve_branch)
        self.assertIn('--model-agent "$MODEL"', full_wrapper)
        self.assertIn('os.environ.get("MODEL", "gpt-5.6-sol")', smoke_test)
        self.assertNotIn("--num-reflections", ideation_wrapper)

    def test_default_model_is_available_to_ideation_cli(self):
        from ai_scientist.llm import AVAILABLE_LLMS

        self.assertIn("gpt-5.6-sol", AVAILABLE_LLMS)


if __name__ == "__main__":
    unittest.main()
