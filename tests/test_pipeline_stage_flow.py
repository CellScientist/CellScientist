import json
import os
import tempfile
import unittest
from types import SimpleNamespace
from unittest import mock
from pathlib import Path

from ai_scientist.treesearch.agent_manager import AgentManager, Stage
from ai_scientist.treesearch.log_summarization import overall_summarize
from ai_scientist.treesearch.perform_experiments_bfts_with_agentmanager import (
    IncompleteFullRunError,
    NoValidStage1Result,
    require_complete_real_data_run,
    require_publication_ready_result,
    require_valid_stage1_result,
)
from ai_scientist.scientific_reflection import apply_stage_action_gate
from ai_scientist.treesearch.parallel_agent import (
    _direct_real_data_metric_records,
    _metric_value_payload,
    MinimalAgent,
    ParallelAgent,
)
from ai_scientist.analysis_runtime import module_artifact_readiness


class _AgentConfig:
    summary = {"model": "test-model"}

    def get(self, key, default=None):
        return getattr(self, key, default)


class PipelineStageFlowTest(unittest.TestCase):
    def test_stage_three_receives_only_required_falsification_controls(self):
        manager = AgentManager.__new__(AgentManager)
        manager.task_desc = {
            "Research Contract": {
                "primary_metric": {"name": "effect"},
                "primary_estimand": "group difference",
                "falsification_tests": [
                    {"test": "required null", "required": True},
                    {"test": "future robustness idea", "required": False},
                ],
            }
        }

        context = json.loads(manager._stage_metric_context(3))

        self.assertEqual(
            context["falsification_tests"],
            [{"test": "required null", "required": True}],
        )

    def test_final_plotting_has_generator_on_parallel_agent(self):
        manager_agent = ParallelAgent.__new__(ParallelAgent)
        with mock.patch.object(
            MinimalAgent,
            "_generate_plotting_code",
            return_value="import matplotlib.pyplot as plt",
        ) as generator:
            result = manager_agent._generate_plotting_code(
                "node", "/tmp/plots", revision_context="prior traceback"
            )
        self.assertEqual(result, "import matplotlib.pyplot as plt")
        generator.assert_called_once_with(
            manager_agent, "node", "/tmp/plots", None, "prior traceback"
        )

    def test_direct_metric_parser_reads_nested_primary_metric(self):
        import tempfile
        from pathlib import Path

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "primary_result.json").write_text(
                json.dumps(
                    {
                        "primary_metric": {
                            "name": "scvi_minus_pca",
                            "value": 0.11,
                        }
                    }
                ),
                encoding="utf-8",
            )
            self.assertEqual(
                _direct_real_data_metric_records(root),
                [
                    {
                        "metric_name": "scvi_minus_pca",
                        "description": "Stable primary metric from primary_result.json",
                        "dataset_name": "primary_result.json",
                        "final_value": 0.11,
                        "best_value": 0.11,
                    }
                ],
            )

    def test_stable_metric_records_use_canonical_metric_value_schema(self):
        from ai_scientist.treesearch.utils.metric import MetricValue

        payload = _metric_value_payload(
            [
                {
                    "metric_name": "effect",
                    "description": "Measured effect",
                    "dataset_name": "primary_result.json",
                    "final_value": -0.2,
                    "best_value": -0.2,
                }
            ]
        )
        value = MetricValue(value=payload)
        self.assertEqual(
            value.value["metric_names"][0]["data"][0]["final_value"], -0.2
        )

    def test_direct_metric_parser_reads_named_scalar_primary_metric_mapping(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "primary_result.json").write_text(
                json.dumps(
                    {
                        "primary_metric": {
                            "AUROC_scVI_pooled": 0.70,
                            "AUROC_PCA_pooled": 0.82,
                            "delta_AUROC": -0.12,
                            "n_pooled_donors": 227,
                        }
                    }
                ),
                encoding="utf-8",
            )
            records = _direct_real_data_metric_records(root)
            self.assertEqual(records[0]["metric_name"], "delta_AUROC")
            self.assertEqual(records[0]["final_value"], -0.12)
            self.assertTrue(
                all(record["dataset_name"] == "primary_result.json" for record in records)
            )

    def test_direct_metric_parser_accepts_stage_specific_scalar_result(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "sensitivity_results.json").write_text(
                json.dumps(
                    {
                        "status": "ok",
                        "baseline_max_corr_diff": 0.11,
                        "n_perturbations_run": 15,
                    }
                ),
                encoding="utf-8",
            )
            records = _direct_real_data_metric_records(root)
            self.assertTrue(any(r["metric_name"] == "baseline_max_corr_diff" for r in records))

    def test_complete_module_artifacts_are_ready_without_scientific_metric(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            required = ("result.json", "records.csv")
            (root / "result.json").write_text("{}", encoding="utf-8")
            (root / "records.csv").write_text("value\n", encoding="utf-8")
            (root / "module_manifest.json").write_text(
                json.dumps(
                    {
                        "status": "ready",
                        "required_outputs": list(required),
                        "missing_outputs": [],
                    }
                ),
                encoding="utf-8",
            )
            ready, details = module_artifact_readiness(root, required)
            self.assertTrue(ready)
            self.assertEqual(details["missing_outputs"], [])

    def test_scientific_followup_is_advisory_for_publication(self):
        manager = AgentManager.__new__(AgentManager)
        stage_name = "1_experimental_analysis_1_first_attempt"
        node = SimpleNamespace(
            reflection=apply_stage_action_gate(
                {
                    "validity": "valid",
                    "required_actions": ["Run patient-level permutation validation."],
                },
                stage_name,
            )
        )
        manager.journals = {stage_name: SimpleNamespace(good_nodes=[node])}

        import tempfile
        from pathlib import Path

        with tempfile.TemporaryDirectory() as tmp:
            cfg = SimpleNamespace(log_dir=Path(tmp))
            self.assertEqual(require_valid_stage1_result(manager, cfg), [node])
            self.assertEqual(require_publication_ready_result(manager, cfg), [node])

    def test_normal_writeup_is_blocked_without_valid_stage1b_node(self):
        with self.subTest("invalid nodes"):
            manager = AgentManager.__new__(AgentManager)
            invalid = SimpleNamespace(
                reflection={
                    "validity": "invalid",
                    "required_actions": ["repair patient join"],
                    "blocking_anomalies": ["patient join cardinality is invalid"],
                }
            )
            manager.journals = {
                "1_initial_implementation_1_preliminary": SimpleNamespace(
                    good_nodes=[invalid]
                )
            }
            import tempfile
            from pathlib import Path

            with tempfile.TemporaryDirectory() as tmp:
                cfg = SimpleNamespace(log_dir=Path(tmp))
                with self.assertRaises(NoValidStage1Result):
                    require_valid_stage1_result(manager, cfg)
                status = (Path(tmp) / "pipeline_status.json").read_text()
                self.assertIn('"normal_writeup_allowed": false', status)

    def test_terminal_scientific_stage1b_result_can_be_written_up(self):
        manager = AgentManager.__new__(AgentManager)
        terminal = SimpleNamespace(
            reflection={
                "validity": "valid",
                "required_actions": [],
                "terminal_scientific_outcome": True,
            }
        )
        manager.journals = {
            "1_initial_implementation_1_preliminary": SimpleNamespace(
                good_nodes=[terminal]
            )
        }
        cfg = SimpleNamespace(log_dir=None)

        self.assertEqual(require_valid_stage1_result(manager, cfg), [terminal])

    def test_scientifically_invalid_but_non_anomalous_result_can_be_published(self):
        manager = AgentManager.__new__(AgentManager)
        stage_name = "1_experimental_analysis_1_preliminary"
        reflection = apply_stage_action_gate(
            {
                "validity": "invalid",
                "blocking_anomalies": [],
                "required_actions": [
                    "Discuss a different mechanism in future research."
                ],
            },
            stage_name,
        )
        node = SimpleNamespace(reflection=reflection)
        manager.journals = {stage_name: SimpleNamespace(good_nodes=[node])}

        self.assertEqual(require_publication_ready_result(manager, None), [node])

    def test_initial_stage_success_wins_when_parallel_batch_crosses_limit(self):
        manager = AgentManager.__new__(AgentManager)
        stage = Stage(
            name="1_initial_implementation_1_preliminary",
            description="preliminary",
            goals=[],
            max_iterations=10,
            num_drafts=3,
            stage_number=1,
        )
        journal = SimpleNamespace(nodes=[object()] * 11, good_nodes=[object()])
        manager.journals = {stage.name: journal}
        manager.current_stage = stage

        complete, reason = manager._check_stage_completion(stage)

        self.assertTrue(complete)
        self.assertEqual(reason, "Found working implementation")
        self.assertIs(manager.current_stage, stage)

    def test_initial_stage_still_fails_at_limit_without_working_node(self):
        manager = AgentManager.__new__(AgentManager)
        stage = Stage(
            name="1_initial_implementation_1_preliminary",
            description="preliminary",
            goals=[],
            max_iterations=10,
            num_drafts=3,
            stage_number=1,
        )
        journal = SimpleNamespace(nodes=[object()] * 10, good_nodes=[])
        manager.journals = {stage.name: journal}
        manager.current_stage = stage

        complete, reason = manager._check_stage_completion(stage)

        self.assertTrue(complete)
        self.assertEqual(reason, "Failed to find working implementation")
        self.assertIsNone(manager.current_stage)

    def test_initial_stage_advances_with_advisory_scientific_actions(self):
        manager = AgentManager.__new__(AgentManager)
        stage = Stage(
            name="1_initial_implementation_1_preliminary",
            description="preliminary",
            goals=[],
            max_iterations=10,
            num_drafts=3,
            stage_number=1,
        )
        node = SimpleNamespace(
            reflection={
                "validity": "suspicious",
                "blocking_anomalies": [],
                "required_actions": ["recompute the metric from per-fold records"],
            }
        )
        journal = SimpleNamespace(nodes=[node], good_nodes=[node])
        manager.journals = {stage.name: journal}
        manager.current_stage = stage

        complete, reason = manager._check_stage_completion(stage)

        self.assertTrue(complete)
        self.assertEqual(reason, "Found working implementation")

    def test_initial_stage_blocks_on_concrete_output_anomaly(self):
        manager = AgentManager.__new__(AgentManager)
        stage = Stage(
            name="1_initial_implementation_1_preliminary",
            description="preliminary",
            goals=[],
            max_iterations=10,
            num_drafts=3,
            stage_number=1,
        )
        node = SimpleNamespace(
            reflection={
                "validity": "valid",
                "blocking_anomalies": ["Primary output contains NaN."],
                "required_actions": [],
            }
        )
        journal = SimpleNamespace(nodes=[node], good_nodes=[node])
        manager.journals = {stage.name: journal}
        manager.current_stage = stage

        complete, reason = manager._check_stage_completion(stage)

        self.assertFalse(complete)
        self.assertEqual(reason, "stage not completed")

    def test_real_data_stage_advances_on_first_stage_valid_node(self):
        manager = AgentManager.__new__(AgentManager)
        manager.real_data_run = True
        manager.current_stage = None
        manager.action_ledger = None
        stage = Stage(
            name="1_experimental_analysis_1_preliminary",
            description="preliminary",
            goals=[],
            max_iterations=4,
            num_drafts=3,
            stage_number=1,
        )
        ready = SimpleNamespace(id="ready", reflection={"blocking_anomalies": []})
        journal = SimpleNamespace(nodes=[object()] * 3, good_nodes=[ready])
        manager.journals = {stage.name: journal}
        manager._best_ready_node = mock.Mock(return_value=ready)

        complete, reason = manager._check_stage_completion(stage)

        self.assertTrue(complete)
        self.assertEqual(reason, "Found anomaly-free stage-valid module")
        manager._best_ready_node.assert_called_once_with(journal, stage.name)
        manager._best_ready_node.assert_called_once_with(journal, stage.name)

    def test_unselected_candidate_anomaly_does_not_block_a_clean_candidate(self):
        manager = AgentManager.__new__(AgentManager)
        manager.action_ledger = SimpleNamespace(
            stage_blockers=lambda stage_name: [{"description": "old candidate failed"}]
        )
        clean = SimpleNamespace(
            reflection={"validity": "suspicious", "blocking_anomalies": []}
        )

        self.assertTrue(
            manager._scientifically_ready(
                clean, "2_resampling_validation_1_first_attempt"
            )
        )

    def test_full_real_data_run_requires_all_four_selected_modules(self):
        manager = AgentManager.__new__(AgentManager)
        manager.real_data_run = True
        manager.probe_mode = False
        manager.failure_reason = None
        manager.completed_stages = [
            "1_experimental_analysis_1_first_attempt",
            "2_resampling_validation_1_first_attempt",
            "3_falsification_controls_1_first_attempt",
        ]
        manager.selected_stage_nodes = {1: "one", 2: "two", 3: "three"}
        manager.journals = {}

        import tempfile
        from pathlib import Path

        with tempfile.TemporaryDirectory() as tmp:
            cfg = SimpleNamespace(log_dir=Path(tmp))
            with self.assertRaises(IncompleteFullRunError):
                require_complete_real_data_run(manager, cfg)
            status = json.loads((Path(tmp) / "pipeline_status.json").read_text())
            self.assertEqual(status["status"], "incomplete_full_run")
            self.assertIn(4, status["expected_stage_numbers"])

    def test_next_stage_memory_is_carried_from_previous_journal(self):
        manager = AgentManager.__new__(AgentManager)
        previous_stage = Stage(
            name="1_initial_implementation_1_preliminary",
            description="preliminary",
            goals=[],
            max_iterations=10,
            num_drafts=3,
            stage_number=1,
        )
        next_stage = Stage(
            name="2_baseline_tuning_1_first_attempt",
            description="first_attempt",
            goals=[],
            max_iterations=6,
            num_drafts=0,
            stage_number=2,
        )
        previous_journal = object()
        carried_journal = object()
        manager.stages = [previous_stage]
        manager.journals = {previous_stage.name: previous_journal}
        manager.stage_history = []
        manager.current_stage = previous_stage
        manager._create_next_main_stage = mock.Mock(return_value=next_stage)
        manager._carry_memory_to_new_stage = mock.Mock(return_value=carried_journal)

        advanced = manager._advance_to_next_main_stage()

        self.assertTrue(advanced)
        manager._carry_memory_to_new_stage.assert_called_once_with(previous_journal)
        self.assertIs(manager.journals[next_stage.name], carried_journal)
        self.assertIs(manager.current_stage, next_stage)
        self.assertEqual(manager.stage_history[0].from_stage, previous_stage.name)
        self.assertEqual(manager.stage_history[0].to_stage, next_stage.name)

    def test_terminal_scientific_outcome_skips_inapplicable_stages(self):
        manager = AgentManager.__new__(AgentManager)
        stage = Stage(
            name="1_initial_implementation_1_preliminary",
            description="preliminary",
            goals=[],
            max_iterations=10,
            num_drafts=1,
            stage_number=1,
        )
        node = SimpleNamespace(
            reflection={
                "validity": "valid",
                "required_actions": [],
                "terminal_scientific_outcome": True,
            }
        )
        journal = SimpleNamespace(get_best_node=mock.Mock(return_value=node))
        manager.stages = [stage]
        manager.journals = {stage.name: journal}
        manager.current_stage = stage
        manager.cfg = object()

        advanced = manager._advance_to_next_main_stage()

        self.assertFalse(advanced)
        self.assertIsNone(manager.current_stage)

    @mock.patch("ai_scientist.treesearch.log_summarization.get_stage_summary")
    @mock.patch("ai_scientist.treesearch.log_summarization.get_ai_client")
    @mock.patch("ai_scientist.treesearch.log_summarization.annotate_history")
    def test_summary_accepts_a_single_stage(
        self, annotate_history, get_ai_client, get_stage_summary
    ):
        get_stage_summary.return_value = {"Experiment_description": "stage one"}
        cfg = SimpleNamespace(agent=_AgentConfig())

        draft, baseline, research, ablations = overall_summarize(
            [("1_initial_implementation_1_preliminary", object())], cfg
        )

        self.assertEqual(draft["Experiment_description"], "stage one")
        self.assertEqual(baseline["status"], "not_run")
        self.assertEqual(research["status"], "not_run")
        self.assertEqual(ablations, [])


if __name__ == "__main__":
    unittest.main()
