import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import yaml

from ai_scientist.treesearch.agent_manager import AgentManager, Stage
from ai_scientist.treesearch.bfts_utils import edit_bfts_config_file
from launch_scientist_bfts import build_probe_summary, write_run_manifest


class ProbeModeTest(unittest.TestCase):
    def test_config_overrides_are_deep_merged_without_changing_base(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            base = root / "base.yaml"
            base.write_text(
                yaml.safe_dump(
                    {
                        "max_main_stage": 4,
                        "probe_mode": False,
                        "agent": {
                            "stages": {
                                "stage1_max_iters": 20,
                                "stage2_max_iters": 6,
                            },
                            "multi_seed_eval": {"num_seeds": 2},
                        },
                    }
                ),
                encoding="utf-8",
            )
            idea = root / "idea.json"
            idea.write_text("{}", encoding="utf-8")
            run_dir = root / "run"
            run_dir.mkdir()

            output = edit_bfts_config_file(
                str(base),
                str(run_dir),
                str(idea),
                config_overrides={
                    "max_main_stage": 1,
                    "probe_mode": True,
                    "agent": {
                        "stages": {"stage1_max_iters": 4},
                        "multi_seed_eval": {"num_seeds": 0},
                    },
                },
            )

            config = yaml.safe_load(Path(output).read_text(encoding="utf-8"))
            original = yaml.safe_load(base.read_text(encoding="utf-8"))
            self.assertEqual(config["max_main_stage"], 1)
            self.assertTrue(config["probe_mode"])
            self.assertEqual(config["agent"]["stages"]["stage1_max_iters"], 4)
            self.assertEqual(config["agent"]["stages"]["stage2_max_iters"], 6)
            self.assertEqual(config["agent"]["multi_seed_eval"]["num_seeds"], 0)
            self.assertEqual(original["agent"]["stages"]["stage1_max_iters"], 20)

    def test_max_main_stage_stops_probe_after_stage_one(self):
        manager = AgentManager.__new__(AgentManager)
        manager.max_main_stage = 1
        manager.main_stage_dict = {1: "experimental_analysis", 2: "baseline_tuning"}
        current = Stage(
            name="1_experimental_analysis_1_first_attempt",
            description="first_attempt",
            goals=[],
            max_iterations=4,
            num_drafts=3,
            stage_number=1,
        )

        self.assertIsNone(manager._create_next_main_stage(current, SimpleNamespace()))

    def test_probe_summary_and_run_manifest_are_machine_readable(self):
        with tempfile.TemporaryDirectory() as tmp:
            best = SimpleNamespace(
                id=4,
                metric=0.0,
                analysis="clean null result",
                reflection={"blocking_anomalies": []},
                exp_results_dir=Path(tmp) / "results",
            )
            journal = SimpleNamespace(
                nodes=[best],
                buggy_nodes=[],
                get_best_node=lambda cfg: best,
            )
            manager = SimpleNamespace(
                journals={"1_experimental_analysis_1_first_attempt": journal},
                cfg=object(),
            )

            summary = build_probe_summary(manager, tmp)
            manifest = Path(tmp) / "manifest.json"
            write_run_manifest(manifest, {"status": "succeeded", "summary": summary})
            payload = json.loads(manifest.read_text(encoding="utf-8"))

            self.assertEqual(payload["summary"]["status"], "completed")
            self.assertEqual(payload["summary"]["metric"], "0.0")
            self.assertEqual(payload["summary"]["scientific_reflection"]["blocking_anomalies"], [])


if __name__ == "__main__":
    unittest.main()
