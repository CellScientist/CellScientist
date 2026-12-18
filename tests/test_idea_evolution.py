import copy
import json
import os
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from ai_scientist.idea_evolution import (
    EvolutionConfig,
    IdeaEvolutionController,
    IdeaNode,
    IdeaReflection,
    KnowledgeBackedMutator,
    NativeIdeaReasoner,
    ProbeResult,
    ScientificTerminalReview,
    SubprocessPipelineRunner,
    _merge_mutation_patch,
    changed_contract_fields,
    mutation_restart_stage,
)
from ai_scientist.treesearch.agent_manager import AgentManager


def valid_idea(index=0):
    return {
        "Name": f"idea_{index}",
        "Title": f"Idea {index}",
        "Short Hypothesis": "Observed donor-level biology is associated with outcome.",
        "Related Work": "Prior work.",
        "Abstract": "Test the question on real observations.",
        "Experiments": "Run donor-level analysis.",
        "Risk Factors and Limitations": "Limited sample size.",
        "Research Contract": {
            "version": "1.0",
            "research_question": "Is the observed donor-level state associated with outcome?",
            "hypothesis": "The association is non-zero.",
            "unit_of_inference": "donor",
            "target_population": "observed cohort",
            "comparison_groups": [
                {"name": "case", "inclusion": "case", "exclusion": "control"}
            ],
            "data_source_constraints": {
                "primary_data": "local observed cohort",
                "synthetic_data_policy": "Synthetic data are prohibited.",
            },
            "primary_estimand": "donor-level adjusted association",
            "primary_metric": {
                "name": "effect",
                "formula": "mean(case)-mean(control)",
                "numerator": "case mean minus control mean",
                "denominator": "one",
                "aggregation": "donor",
                "analysis_unit": "donor",
                "direction": "two-sided",
                "interpretation": "signed donor-level difference",
            },
            "full_data_decision_rule": {
                "statistical_threshold": "q < 0.05",
                "effect_threshold": "absolute effect > 0.2",
                "direction_requirement": "prespecified direction",
                "multiplicity_scope": "primary test",
            },
            "resampling_validation_rule": {
                "statistical_threshold": "q < 0.05",
                "effect_threshold": "absolute effect > 0.2",
                "direction_requirement": "prespecified direction",
                "multiplicity_scope": "primary test",
                "valid_resample_definition": "donor bootstrap with both groups",
                "pass_fraction": "0.8",
            },
            "multiplicity_control": "BH",
            "covariates_and_exposures": ["case status"],
            "data_feasibility_checks": [
                {
                    "check": "both groups exist",
                    "minimum_requirement": "two donors per group",
                    "failure_response": "report infeasible",
                }
            ],
            "falsification_tests": [
                {
                    "test": "label permutation",
                    "rationale": "detect leakage",
                    "acceptance_criterion": "null performance",
                    "required": True,
                }
            ],
            "success_criteria": ["estimand is computed"],
            "failure_criteria": ["estimand cannot be computed"],
            "required_raw_records": ["per-donor metric"],
            "assumptions": ["donors are independent"],
            "evidence_basis": [
                {
                    "source": "literature",
                    "finding": "state is plausible",
                    "contract_implication": "test donor-level effect",
                }
            ],
        },
    }


def clean_probe(summary=None):
    return ProbeResult(
        completed=True,
        manifest={"status": "succeeded"},
        summary=summary
        or {
            "status": "completed",
            "manager_path": "/tmp/parent-manager.pkl",
            "data_bundle_dir": "/tmp/parent-data-bundle",
            "idea_dir": "/tmp/parent-probe",
        },
    )


def reflection(disposition, *, null=False):
    return IdeaReflection(
        disposition=disposition,
        failure_mode="none" if disposition == "promote" else "uninformative",
        scientific_summary="The probe is interpretable.",
        lessons_learned=["Preserve donor-level inference."],
        invariants_to_preserve=["real observations"],
        allowed_changes=["analysis method"],
        next_idea_rationale="Refine the analysis without changing the observed cohort.",
        null_result_is_publishable=null,
    )


class IdeaEvolutionControllerTest(unittest.TestCase):
    def test_stage1_mutation_runs_before_terminal_review(self):
        calls = []

        def main_stage(node, attempt):
            calls.append(("stage1", node.depth))
            return {
                "completed": True,
                "manager_path": "/tmp/manager.pkl",
                "data_bundle_dir": "/tmp/bundle",
            }

        def full_run(node, attempt):
            calls.append(("stage4", node.depth))
            return {"completed": True, "analysis_only": True}

        def full_reflection(node, result):
            calls.append(("stage1_reflection", node.depth))
            return reflection("mutate" if node.depth == 0 else "reflect")

        def terminal_review(node, result):
            calls.append(("terminal_review", node.depth))
            return ScientificTerminalReview(
                disposition="pass",
                failure_mode="none",
                scientific_summary="The corrected result is reportable.",
                primary_question_answered=True,
                estimand_measurable=True,
                required_mutation=False,
                mutation_rationale="",
                publishable_as_null_or_inconclusive=True,
            )

        def mutate(node, reflection_result):
            child = copy.deepcopy(node.idea)
            child["Research Contract"]["primary_estimand"] = "corrected estimand"
            return child

        def writeup(node, result, attempt):
            calls.append(("writeup", node.depth))
            return {"completed": True, "paper_pdf": "/tmp/paper.pdf"}

        with tempfile.TemporaryDirectory() as tmp:
            controller = IdeaEvolutionController(
                candidates=[valid_idea()],
                root_selector=lambda items, count: [0],
                probe_runner=lambda node, attempt: clean_probe(),
                reflector=lambda node, result: reflection("reflect"),
                main_stage_runner=main_stage,
                full_runner=full_run,
                full_reflector=full_reflection,
                terminal_reflector=terminal_review,
                writeup_runner=writeup,
                mutator=mutate,
                archive_dir=tmp,
                config=EvolutionConfig(root_count=1, max_runtime_retries=0),
            )
            result = controller.run()

        self.assertEqual(result["status"], "completed")
        self.assertEqual(
            calls,
            [
                ("stage1", 0),
                ("stage1_reflection", 0),
                ("stage1", 1),
                ("stage1_reflection", 1),
                ("stage4", 1),
                ("terminal_review", 1),
                ("writeup", 1),
            ],
        )
        self.assertEqual(result["final_idea_id"], "root_1_d1")

    def test_infeasible_main_stage_never_runs_later_stages(self):
        calls = []

        def infeasible_reflection(node, result):
            return IdeaReflection(
                disposition="reflect",
                failure_mode="infeasible",
                scientific_summary="No comparison group remains after eligibility.",
                lessons_learned=[],
                invariants_to_preserve=["observed data"],
                allowed_changes=[],
                next_idea_rationale="",
                null_result_is_publishable=False,
            )

        with tempfile.TemporaryDirectory() as tmp:
            controller = IdeaEvolutionController(
                candidates=[valid_idea()],
                root_selector=lambda items, count: [0],
                probe_runner=lambda node, attempt: clean_probe(),
                reflector=lambda node, result: reflection("reflect"),
                main_stage_runner=lambda node, attempt: (
                    calls.append("stage1") or {"completed": True}
                ),
                full_runner=lambda node, attempt: (
                    calls.append("stage4") or {"completed": True}
                ),
                full_reflector=infeasible_reflection,
                terminal_reflector=lambda node, result: self.fail(
                    "terminal review must not run for an infeasible Stage 1"
                ),
                writeup_runner=lambda node, result, attempt: self.fail(
                    "writeup must not run for an infeasible Stage 1"
                ),
                mutator=lambda node, result: self.fail(
                    "an infeasible reflection without mutation must retire"
                ),
                archive_dir=tmp,
                config=EvolutionConfig(root_count=1, max_runtime_retries=0),
            )
            result = controller.run()

        self.assertEqual(result["status"], "controlled_failure")
        self.assertEqual(calls, ["stage1"])
        self.assertEqual(controller.nodes[0].status, "retired_after_main_stage")

    def test_infeasible_probe_is_not_used_as_fallback(self):
        full_calls = []

        def probe_reflection(node, result):
            if node.root_rank == 2:
                return IdeaReflection(
                    disposition="reflect",
                    failure_mode="infeasible",
                    scientific_summary="The probe found no estimable comparison.",
                    lessons_learned=[],
                    invariants_to_preserve=["observed data"],
                    allowed_changes=[],
                    next_idea_rationale="",
                    null_result_is_publishable=False,
                )
            return reflection("promote")

        with tempfile.TemporaryDirectory() as tmp:
            controller = IdeaEvolutionController(
                candidates=[valid_idea(0), valid_idea(1)],
                root_selector=lambda items, count: [0, 1],
                probe_runner=lambda node, attempt: clean_probe(),
                reflector=probe_reflection,
                promote_selector=lambda records: {
                    "order": [record["idea_id"] for record in records]
                },
                full_runner=lambda node, attempt: (
                    full_calls.append(node.idea_id) or {"completed": False}
                ),
                mutator=lambda node, result: valid_idea(2),
                archive_dir=tmp,
                config=EvolutionConfig(root_count=2, max_runtime_retries=0),
            )
            result = controller.run()

        self.assertEqual(result["status"], "controlled_failure")
        self.assertEqual(full_calls, ["root_1_d0"])
        self.assertEqual(
            controller.nodes[1].status, "retired_after_infeasible_probe"
        )
        self.assertFalse(
            any(
                event["event"] == "fallback_root_promoted"
                and event["idea_id"] == "root_2_d0"
                for event in controller.events
            )
        )

    def test_estimated_negative_stage1_result_continues(self):
        calls = []

        def negative_reflection(node, result):
            return IdeaReflection(
                disposition="reflect",
                failure_mode="none",
                scientific_summary="The estimated effect is negative but interpretable.",
                lessons_learned=["The hypothesis was not supported."],
                invariants_to_preserve=["observed estimate"],
                allowed_changes=[],
                next_idea_rationale="",
                null_result_is_publishable=True,
            )

        with tempfile.TemporaryDirectory() as tmp:
            controller = IdeaEvolutionController(
                candidates=[valid_idea()],
                root_selector=lambda items, count: [0],
                probe_runner=lambda node, attempt: clean_probe(),
                reflector=lambda node, result: reflection("reflect"),
                main_stage_runner=lambda node, attempt: (
                    calls.append("stage1") or {"completed": True}
                ),
                full_runner=lambda node, attempt: (
                    calls.append("stage4") or {"completed": True}
                ),
                full_reflector=negative_reflection,
                mutator=lambda node, result: self.fail(
                    "an estimated negative result must not mutate"
                ),
                archive_dir=tmp,
                config=EvolutionConfig(root_count=1, max_runtime_retries=0),
            )
            result = controller.run()

        self.assertEqual(result["status"], "completed")
        self.assertEqual(calls, ["stage1", "stage4"])
        self.assertEqual(result["final_idea_id"], "root_1_d0")

    def test_terminal_pass_writes_only_after_stage4_review(self):
        calls = []

        def main_stage(node, attempt):
            calls.append("stage1")
            return {
                "completed": True,
                "manager_path": "/tmp/manager.pkl",
                "data_bundle_dir": "/tmp/bundle",
            }

        def full_run(node, attempt):
            calls.append("stage4")
            return {"completed": True, "analysis_only": True}

        def terminal_review(node, result):
            calls.append("terminal_review")
            return ScientificTerminalReview(
                disposition="pass",
                failure_mode="none",
                scientific_summary="The null result remains interpretable.",
                primary_question_answered=True,
                estimand_measurable=True,
                required_mutation=False,
                mutation_rationale="",
                publishable_as_null_or_inconclusive=True,
            )

        def writeup(node, result, attempt):
            calls.append("writeup")
            self.assertIn("analysis_only", result)
            return {"completed": True, "paper_pdf": "/tmp/paper.pdf"}

        with tempfile.TemporaryDirectory() as tmp:
            controller = IdeaEvolutionController(
                candidates=[valid_idea()],
                root_selector=lambda items, count: [0],
                probe_runner=lambda node, attempt: clean_probe(),
                reflector=lambda node, result: reflection("reflect"),
                main_stage_runner=main_stage,
                full_runner=full_run,
                terminal_reflector=terminal_review,
                writeup_runner=writeup,
                mutator=lambda node, result: valid_idea(1),
                archive_dir=tmp,
                config=EvolutionConfig(root_count=1, max_runtime_retries=0),
            )
            result = controller.run()

        self.assertEqual(result["status"], "completed")
        self.assertEqual(calls, ["stage1", "stage4", "terminal_review", "writeup"])

    def test_writeup_failure_retries_reporting_then_stops_without_root_fallback(self):
        full_calls = []
        writeup_calls = []

        def terminal_review(node, result):
            return ScientificTerminalReview(
                disposition="pass",
                failure_mode="none",
                scientific_summary="The completed analysis is reportable.",
                primary_question_answered=True,
                estimand_measurable=True,
                required_mutation=False,
                mutation_rationale="",
                publishable_as_null_or_inconclusive=True,
            )

        def full_run(node, attempt):
            full_calls.append((node.idea_id, attempt))
            return {
                "completed": True,
                "analysis_only": True,
                "idea_dir": f"/tmp/{node.idea_id}",
            }

        def writeup(node, result, attempt):
            writeup_calls.append((node.idea_id, attempt, result["idea_dir"]))
            return {
                "completed": False,
                "retryable": True,
                "reason": "paper compilation failed",
            }

        with tempfile.TemporaryDirectory() as tmp:
            controller = IdeaEvolutionController(
                candidates=[valid_idea(0), valid_idea(1)],
                root_selector=lambda items, count: [0, 1],
                probe_runner=lambda node, attempt: clean_probe(),
                reflector=lambda node, result: reflection("reflect"),
                promote_selector=lambda records: {
                    "order": [record["idea_id"] for record in records]
                },
                full_runner=full_run,
                terminal_reflector=terminal_review,
                writeup_runner=writeup,
                mutator=lambda node, result: valid_idea(2),
                archive_dir=tmp,
                config=EvolutionConfig(
                    root_count=2,
                    max_runtime_retries=4,
                    max_writeup_retries=1,
                ),
            )
            result = controller.run()

            lineage = json.loads((Path(tmp) / "idea_lineage.json").read_text())

        self.assertEqual(result["status"], "controlled_failure")
        self.assertEqual(result["failure_type"], "writeup_failure")
        self.assertEqual(result["phase"], "writeup")
        self.assertTrue(result["analysis_preserved"])
        self.assertEqual(full_calls, [("root_1_d0", 0)])
        self.assertEqual(
            writeup_calls,
            [
                ("root_1_d0", 0, "/tmp/root_1_d0"),
                ("root_1_d0", 1, "/tmp/root_1_d0"),
            ],
        )
        self.assertEqual(controller.nodes[0].status, "writeup_failed")
        self.assertEqual(controller.nodes[1].status, "retired_after_probe_selection")
        self.assertEqual(
            result["full_run"]["writeup"]["failure_type"], "writeup_failure"
        )
        self.assertEqual(lineage["run_failure"]["failure_type"], "writeup_failure")
        self.assertFalse(
            any(event["event"] == "fallback_root_promoted" for event in controller.events)
        )

    def test_terminal_mutation_does_not_write_pdf_and_restarts_lineage(self):
        calls = []

        def main_stage(node, attempt):
            calls.append(("stage1", node.depth))
            return {
                "completed": True,
                "manager_path": "/tmp/manager.pkl",
                "data_bundle_dir": "/tmp/bundle",
            }

        def full_run(node, attempt):
            calls.append(("stage4", node.depth))
            return {"completed": True, "analysis_only": True}

        def terminal_review(node, result):
            calls.append(("review", node.depth))
            return ScientificTerminalReview(
                disposition="mutate" if node.depth == 0 else "pass",
                failure_mode="estimand_mismatch" if node.depth == 0 else "none",
                scientific_summary="The endpoint omitted a definition-critical component.",
                primary_question_answered=False,
                estimand_measurable=False,
                required_mutation=node.depth == 0,
                mutation_rationale="Restore the prespecified endpoint definition.",
                publishable_as_null_or_inconclusive=False,
            )

        def mutate(node, reflection_result):
            child = copy.deepcopy(node.idea)
            child["Research Contract"]["primary_estimand"] = "corrected estimand"
            return child

        def writeup(node, result, attempt):
            calls.append(("writeup", node.depth))
            return {"completed": True, "paper_pdf": "/tmp/paper.pdf"}

        with tempfile.TemporaryDirectory() as tmp:
            controller = IdeaEvolutionController(
                candidates=[valid_idea()],
                root_selector=lambda items, count: [0],
                probe_runner=lambda node, attempt: clean_probe(),
                reflector=lambda node, result: reflection("reflect"),
                main_stage_runner=main_stage,
                full_runner=full_run,
                terminal_reflector=terminal_review,
                writeup_runner=writeup,
                mutator=mutate,
                archive_dir=tmp,
                config=EvolutionConfig(root_count=1, max_runtime_retries=0),
            )
            result = controller.run()

        self.assertEqual(result["status"], "completed")
        self.assertEqual(
            calls,
            [
                ("stage1", 0),
                ("stage4", 0),
                ("review", 0),
                ("stage1", 1),
                ("stage4", 1),
                ("review", 1),
                ("writeup", 1),
            ],
        )
    def test_mutation_patch_preserves_omitted_parent_fields(self):
        parent = valid_idea()
        patch = {
            "patch": {
                "top_level_updates": {
                    "Short Hypothesis": "The association is heterogeneous by cohort."
                },
                "research_contract_updates": {
                    "hypothesis": "The association is heterogeneous by cohort."
                },
                "changed_fields": [
                    "Short Hypothesis",
                    "Research Contract.hypothesis",
                ],
                "rationale": "The probe showed a prespecified heterogeneity risk.",
            }
        }

        child = _merge_mutation_patch(parent, patch)

        self.assertEqual(child["Related Work"], parent["Related Work"])
        self.assertEqual(
            child["Research Contract"]["primary_metric"],
            parent["Research Contract"]["primary_metric"],
        )
        self.assertEqual(
            child["Research Contract"]["hypothesis"],
            "The association is heterogeneous by cohort.",
        )

    def test_mutation_patch_recursively_preserves_nested_metric_fields(self):
        parent = valid_idea()
        patch = {
            "patch": {
                "research_contract_updates": {
                    "primary_metric": {
                        "name": "cohort-adjusted effect",
                        "interpretation": "signed adjusted donor-level difference",
                    }
                },
                "rationale": "Refine the reporting scale without redefining it.",
            }
        }

        child = _merge_mutation_patch(parent, patch)

        metric = child["Research Contract"]["primary_metric"]
        self.assertEqual(metric["name"], "cohort-adjusted effect")
        self.assertEqual(metric["numerator"], "case mean minus control mean")
        self.assertEqual(metric["denominator"], "one")

    def test_mutation_patch_cannot_change_primary_data_source(self):
        parent = valid_idea()
        parent["Research Contract"]["data_source_constraints"]["primary_data_paths"] = [
            {"path": "/data/source.h5ad", "role": "primary"}
        ]
        patch = {
            "patch": {
                "top_level_updates": {},
                "research_contract_updates": {
                    "data_source_constraints": {
                        "primary_data": "another cohort",
                        "synthetic_data_policy": "Synthetic data are prohibited.",
                        "primary_data_paths": [
                            {"path": "/data/other.h5ad", "role": "primary"}
                        ],
                    }
                },
                "changed_fields": ["Research Contract.data_source_constraints"],
                "rationale": "This must be rejected.",
            }
        }

        with self.assertRaises(ValueError, msg="data source changes must be blocked"):
            _merge_mutation_patch(parent, patch)

    def test_mutation_patch_can_change_registered_tool_plan_only(self):
        parent = valid_idea()
        constraints = parent["Research Contract"]["data_source_constraints"]
        constraints["primary_data_paths"] = [
            {
                "path": "/data/source.h5ad",
                "role": "primary",
                "identifier_column": "donor_id",
            }
        ]
        constraints["required_native_tools"] = ["InspectAnnData"]
        constraints["required_native_tool_calls"] = [
            {
                "tool_name": "InspectAnnData",
                "arguments": {"input_path": "/data/source.h5ad"},
            }
        ]
        patch = {
            "patch": {
                "research_contract_updates": {
                    "data_source_constraints": {
                        "required_native_tools": ["InspectAnnData", "ScanpyQC"],
                        "required_native_tool_calls": [
                            {
                                "tool_name": "InspectAnnData",
                                "arguments": {"input_path": "/data/source.h5ad"},
                            },
                            {
                                "tool_name": "ScanpyQC",
                                "arguments": {
                                    "input_path": "/data/source.h5ad",
                                    "output_path": (
                                        "{native_artifact_dir}/scanpy_qc.h5ad"
                                    ),
                                },
                            },
                        ],
                    }
                },
                "rationale": "The corrected analysis needs deterministic QC.",
            }
        }
        topic = """
        Use `/data/source.h5ad`.
        Require provider-native calls in this order.
        1. `InspectAnnData`
        """

        child = _merge_mutation_patch(parent, patch, original_topic=topic)

        child_constraints = child["Research Contract"]["data_source_constraints"]
        self.assertEqual(
            child_constraints["primary_data_paths"],
            constraints["primary_data_paths"],
        )
        self.assertEqual(
            child_constraints["required_native_tools"],
            ["InspectAnnData", "ScanpyQC"],
        )
        self.assertEqual(
            mutation_restart_stage(changed_contract_fields(parent, child)), 1
        )

    def test_failed_mutation_isolated_from_remaining_roots(self):
        full_calls = []

        def mutate(node, result):
            raise TimeoutError("mutation provider timed out")

        with tempfile.TemporaryDirectory() as tmp:
            controller = IdeaEvolutionController(
                candidates=[valid_idea(0), valid_idea(1)],
                root_selector=lambda items, count: [0, 1],
                probe_runner=lambda node, attempt: clean_probe(),
                reflector=lambda node, result: reflection("reflect"),
                full_reflector=lambda node, result: reflection(
                    "mutate" if node.root_rank == 1 else "reflect"
                ),
                mutator=mutate,
                full_runner=lambda node, attempt: (
                    full_calls.append(node.idea_id) or {"completed": True}
                ),
                archive_dir=tmp,
                config=EvolutionConfig(root_count=2, max_idea_states=3),
            )

            result = controller.run()

        self.assertEqual(result["status"], "completed")
        self.assertEqual(full_calls, ["root_1_d0", "root_2_d0"])
        self.assertEqual(controller.nodes[0].status, "mutation_failed")
        self.assertTrue(
            any(event["event"] == "scientific_mutation_failed" for event in controller.events)
        )

    def test_native_mutator_returns_patch_merged_child_without_candidate_loop(self):
        with tempfile.TemporaryDirectory() as tmp:
            node = IdeaNode("root_1_d0", None, 1, 0, valid_idea())
            data_card = {"dataset_summary": "donor-level observed data"}
            mutator = KnowledgeBackedMutator(
                model="test-model",
                original_topic="Open topic using the existing observed cohort.",
                archive_dir=tmp,
                dataset_card=data_card,
            )
            patch_response = {
                "patch": {
                    "top_level_updates": {},
                    "research_contract_updates": {
                        "hypothesis": "A refined hypothesis."
                    },
                    "changed_fields": ["Research Contract.hypothesis"],
                    "rationale": "The probe supports a narrower hypothesis.",
                }
            }
            with mock.patch(
                "ai_scientist.idea_evolution.backend.query",
                return_value=patch_response,
            ) as query:
                child = mutator(node, reflection("mutate"))

            self.assertEqual(
                child["Research Contract"]["hypothesis"], "A refined hypothesis."
            )
            self.assertEqual(child["Experiments"], node.idea["Experiments"])
            self.assertTrue(Path(mutator.last_patch_path).is_file())
            self.assertTrue(
                (Path(tmp) / "idea_states/root_1_d0/scientific_mutation_depth_1.json").is_file()
            )
            prompt = json.loads(query.call_args.kwargs["user_message"])
            self.assertEqual(prompt["dataset_card"], data_card)
            self.assertIn("parent_idea_snapshot", prompt)
            self.assertNotIn("Research Contract" , prompt["parent_idea_snapshot"].get("unshown_contract_fields", []))

    def test_native_mutator_retries_an_empty_patch_with_compact_correction(self):
        with tempfile.TemporaryDirectory() as tmp:
            node = IdeaNode("root_1_d0", None, 1, 0, valid_idea())
            mutator = KnowledgeBackedMutator(
                model="test-model",
                original_topic="Open topic using the existing observed cohort.",
                archive_dir=tmp,
                max_attempts=2,
            )
            valid_patch = {
                "patch": {
                    "research_contract_updates": {
                        "hypothesis": "A corrected donor-level hypothesis."
                    },
                    "rationale": "Correct the hypothesis after the probe.",
                }
            }
            with mock.patch(
                "ai_scientist.idea_evolution.backend.query",
                side_effect=[{}, valid_patch],
            ) as query:
                child = mutator(node, reflection("mutate"))

            self.assertEqual(query.call_count, 2)
            self.assertEqual(
                child["Research Contract"]["hypothesis"],
                "A corrected donor-level hypothesis.",
            )
            correction = json.loads(query.call_args.kwargs["user_message"])
            self.assertIn("previous_response_error", correction)
            self.assertNotIn("topic_seed", correction)
            error_records = list(
                (Path(tmp) / "idea_states/root_1_d0").glob("*.error.json")
            )
            self.assertEqual(len(error_records), 1)

    def test_native_mutator_rejects_unregistered_tool_change(self):
        with tempfile.TemporaryDirectory() as tmp:
            node = IdeaNode("root_1_d0", None, 1, 0, valid_idea())
            mutator = KnowledgeBackedMutator(
                model="test-model",
                original_topic="Open topic using the existing observed cohort.",
                archive_dir=tmp,
                max_attempts=1,
                available_native_tools=[
                    {"name": "InspectAnnData", "arguments": {"type": "object"}}
                ],
            )
            invalid_patch = {
                "patch": {
                    "research_contract_updates": {
                        "data_source_constraints": {
                            "required_native_tools": ["InventedTool"],
                            "required_native_tool_calls": [
                                {
                                    "tool_name": "InventedTool",
                                    "arguments": {"input_path": "/data/source.h5ad"},
                                }
                            ],
                        }
                    },
                    "rationale": "Attempt to use a nonexistent tool.",
                }
            }

            with mock.patch(
                "ai_scientist.idea_evolution.backend.query",
                return_value=invalid_patch,
            ), self.assertRaisesRegex(ValueError, "unregistered native tools"):
                mutator(node, reflection("mutate"))

    def test_twenty_candidates_are_reduced_to_three_unique_roots(self):
        candidates = [valid_idea(i) for i in range(20)]
        observed = {}

        def select(items, count):
            observed["candidate_count"] = len(items)
            observed["root_count"] = count
            return [2, 7, 13]

        with tempfile.TemporaryDirectory() as tmp:
            controller = IdeaEvolutionController(
                candidates=candidates,
                root_selector=select,
                probe_runner=lambda node, attempt: clean_probe(),
                reflector=lambda node, probe: reflection("promote"),
                evolver=lambda node, result: valid_idea(99),
                full_runner=lambda node, attempt: {"completed": True},
                archive_dir=tmp,
            )
            result = controller.run()

            self.assertEqual(result["status"], "completed")
            self.assertEqual(observed, {"candidate_count": 20, "root_count": 3})
            roots = [node for node in controller.nodes if node.depth == 0]
            self.assertEqual(len(roots), 3)
            self.assertEqual([node.idea["Name"] for node in roots], ["idea_2", "idea_7", "idea_13"])

    def test_native_root_selector_receives_the_reused_dataset_card(self):
        data_card = {"dataset_summary": "brain regions are encoded by tissue"}
        reasoner = NativeIdeaReasoner("test-model", dataset_card=data_card)
        response = {
            "selected": [
                {"candidate_index": 0, "rationale": "feasible"},
                {"candidate_index": 1, "rationale": "distinct"},
                {"candidate_index": 2, "rationale": "important"},
            ],
            "diversity_summary": "three directions",
        }
        with mock.patch(
            "ai_scientist.idea_evolution.backend.query", return_value=response
        ) as query:
            selected = reasoner.select_roots(
                [valid_idea(0), valid_idea(1), valid_idea(2)], 3
            )

        self.assertEqual(selected["indices"], [0, 1, 2])
        self.assertIn(
            "brain regions are encoded by tissue",
            query.call_args.kwargs["user_message"],
        )

    def test_runtime_retry_does_not_consume_depth_or_an_extra_idea_state(self):
        attempts = []

        def probe(node, attempt):
            attempts.append((node.idea_id, node.depth, attempt))
            if attempt == 0:
                return ProbeResult(
                    completed=False,
                    blocking_anomalies=["process exited"],
                )
            return clean_probe()

        with tempfile.TemporaryDirectory() as tmp:
            controller = IdeaEvolutionController(
                candidates=[valid_idea()],
                root_selector=lambda items, count: [0],
                probe_runner=probe,
                reflector=lambda node, result: reflection("reflect"),
                evolver=lambda node, result: valid_idea(1),
                full_runner=lambda node, attempt: {"completed": True},
                archive_dir=tmp,
                config=EvolutionConfig(root_count=1, max_idea_states=3),
            )
            result = controller.run()

            self.assertEqual(result["evaluated_idea_states"], 1)
            self.assertEqual(attempts, [("root_1_d0", 0, 0), ("root_1_d0", 0, 1)])

    def test_deterministic_probe_failure_is_not_retried(self):
        attempts = []

        def probe(node, attempt):
            attempts.append(attempt)
            return ProbeResult(
                completed=False,
                reason="declared identifier is not a source column",
                blocking_anomalies=["deterministic data contract failure"],
                retryable=False,
            )

        with tempfile.TemporaryDirectory() as tmp:
            controller = IdeaEvolutionController(
                candidates=[valid_idea()],
                root_selector=lambda items, count: [0],
                probe_runner=probe,
                reflector=lambda node, result: reflection("promote"),
                evolver=lambda node, result: valid_idea(1),
                full_runner=lambda node, attempt: {"completed": True},
                archive_dir=tmp,
                config=EvolutionConfig(root_count=1, max_runtime_retries=4),
            )
            result = controller.run()

        self.assertEqual(result["status"], "controlled_failure")
        self.assertEqual(attempts, [0])
        self.assertEqual(controller.nodes[0].status, "deterministic_probe_failure")

    def test_one_lineage_mutates_at_most_twice_before_full_run(self):
        probed_depths = []
        full_calls = []

        def reflect(node, result):
            return reflection("reflect")

        with tempfile.TemporaryDirectory() as tmp:
            controller = IdeaEvolutionController(
                candidates=[valid_idea()],
                root_selector=lambda items, count: [0],
                probe_runner=lambda node, attempt: (
                    probed_depths.append(node.depth) or clean_probe()
                ),
                reflector=reflect,
                evolver=lambda node, result: valid_idea(node.depth + 1),
                full_reflector=lambda node, result: reflection(
                    "mutate" if node.depth < 2 else "reflect"
                ),
                full_runner=lambda node, attempt: (
                    full_calls.append((node.depth, attempt))
                    or {
                        "completed": True,
                        "manager_path": "/tmp/parent-manager.pkl",
                        "data_bundle_dir": "/tmp/parent-data-bundle",
                    }
                ),
                archive_dir=tmp,
                config=EvolutionConfig(root_count=1, max_idea_states=3),
            )
            result = controller.run()

            self.assertEqual(result["status"], "completed")
            self.assertEqual(probed_depths, [0])
            self.assertEqual(full_calls, [(0, 0), (1, 0), (2, 0)])
            self.assertEqual([node.parent_idea_id for node in controller.nodes], [None, "root_1_d0", "root_1_d1"])

    def test_three_lineages_obey_global_nine_state_budget(self):
        probe_count = 0

        def probe(node, attempt):
            nonlocal probe_count
            probe_count += 1
            return clean_probe()

        def reflect(node, result):
            return reflection("reflect")

        with tempfile.TemporaryDirectory() as tmp:
            controller = IdeaEvolutionController(
                candidates=[valid_idea(i) for i in range(20)],
                root_selector=lambda items, count: [0, 1, 2],
                probe_runner=probe,
                reflector=reflect,
                evolver=lambda node, result: copy.deepcopy(node.idea),
                full_runner=lambda node, attempt: {
                    "completed": False,
                    "retryable": False,
                },
                archive_dir=tmp,
            )
            result = controller.run()

            self.assertEqual(result["status"], "controlled_failure")
            self.assertEqual(result["evaluated_idea_states"], 3)
            self.assertEqual(probe_count, 3)
            self.assertEqual(len(controller.nodes), 3)

    def test_hypothesis_only_mutation_reuses_stage_one_probe(self):
        probe_calls = []

        def mutate(node, result):
            child = copy.deepcopy(node.idea)
            child["Research Contract"]["hypothesis"] = "The association may be heterogeneous."
            return child

        with tempfile.TemporaryDirectory() as tmp:
            controller = IdeaEvolutionController(
                candidates=[valid_idea()],
                root_selector=lambda items, count: [0],
                probe_runner=lambda node, attempt: (
                    probe_calls.append(node.idea_id) or clean_probe()
                ),
                reflector=lambda node, result: reflection("reflect"),
                full_reflector=lambda node, result: reflection(
                    "mutate" if node.depth == 0 else "reflect"
                ),
                mutator=mutate,
                full_runner=lambda node, attempt: {
                    "completed": True,
                    "manager_path": "/tmp/parent-manager.pkl",
                    "data_bundle_dir": "/tmp/parent-data-bundle",
                },
                archive_dir=tmp,
                config=EvolutionConfig(root_count=1, max_idea_states=2),
            )

            result = controller.run()

            self.assertEqual(result["status"], "completed")
            self.assertEqual(probe_calls, ["root_1_d0"])
            child = controller.nodes[-1]
            self.assertEqual(child.reused_probe_from, "root_1_d0")
            self.assertEqual(
                child.scientific_mutation["invalidate_from_stage"], 2
            )

    def test_primary_estimand_mutation_invalidates_stage_one(self):
        parent = valid_idea()
        child = copy.deepcopy(parent)
        child["Research Contract"]["primary_estimand"] = "a different estimand"

        fields = changed_contract_fields(parent, child)

        self.assertIn("primary_estimand", fields)
        self.assertEqual(mutation_restart_stage(fields), 1)

    def test_clean_null_result_can_be_promoted(self):
        full_calls = []
        with tempfile.TemporaryDirectory() as tmp:
            controller = IdeaEvolutionController(
                candidates=[valid_idea()],
                root_selector=lambda items, count: [0],
                probe_runner=lambda node, attempt: clean_probe(
                    {"status": "completed", "analysis": "prespecified effect is null"}
                ),
                reflector=lambda node, result: reflection("promote", null=True),
                evolver=lambda node, result: valid_idea(1),
                full_runner=lambda node, attempt: (
                    full_calls.append(node.idea_id) or {"completed": True}
                ),
                archive_dir=tmp,
                config=EvolutionConfig(root_count=1, max_idea_states=3),
            )
            result = controller.run()

            self.assertEqual(result["status"], "completed")
            self.assertEqual(full_calls, ["root_1_d0"])

    def test_full_pipeline_runtime_failure_retries_the_same_promoted_idea(self):
        full_calls = []

        def full_run(node, attempt):
            full_calls.append((node.idea_id, node.depth, attempt))
            return {"completed": attempt == 1}

        with tempfile.TemporaryDirectory() as tmp:
            controller = IdeaEvolutionController(
                candidates=[valid_idea()],
                root_selector=lambda items, count: [0],
                probe_runner=lambda node, attempt: clean_probe(),
                reflector=lambda node, result: reflection("promote"),
                evolver=lambda node, result: valid_idea(1),
                full_runner=full_run,
                archive_dir=tmp,
                config=EvolutionConfig(
                    root_count=1,
                    max_idea_states=3,
                    max_runtime_retries=2,
                ),
            )
            result = controller.run()

            self.assertEqual(result["status"], "completed")
            self.assertEqual(
                full_calls,
                [("root_1_d0", 0, 0), ("root_1_d0", 0, 1)],
            )
            self.assertEqual(result["evaluated_idea_states"], 1)

    def test_failed_promoted_full_run_continues_to_remaining_root(self):
        full_calls = []

        def full_run(node, attempt):
            full_calls.append((node.idea_id, attempt))
            return {"completed": node.root_rank == 2}

        with tempfile.TemporaryDirectory() as tmp:
            controller = IdeaEvolutionController(
                candidates=[valid_idea(0), valid_idea(1)],
                root_selector=lambda items, count: [0, 1],
                probe_runner=lambda node, attempt: clean_probe(),
                reflector=lambda node, result: reflection("promote"),
                evolver=lambda node, result: valid_idea(2),
                full_runner=full_run,
                archive_dir=tmp,
                config=EvolutionConfig(
                    root_count=2,
                    max_idea_states=2,
                    max_runtime_retries=0,
                ),
            )

            result = controller.run()

            self.assertEqual(result["status"], "completed")
            self.assertEqual(result["final_idea_id"], "root_2_d0")
            self.assertEqual(full_calls, [("root_1_d0", 0), ("root_2_d0", 0)])
            self.assertEqual(controller.nodes[0].status, "full_run_failed")

    def test_probe_barrier_selects_one_root_after_all_reflections(self):
        calls = []

        def probe(node, attempt):
            calls.append(("probe", node.idea_id))
            return clean_probe()

        with tempfile.TemporaryDirectory() as tmp:
            controller = IdeaEvolutionController(
                candidates=[valid_idea(i) for i in range(3)],
                root_selector=lambda items, count: [0, 1, 2],
                probe_runner=probe,
                # This old-style mutate disposition must be treated as
                # reflection-only during the probe barrier.
                reflector=lambda node, result: reflection("mutate"),
                promote_selector=lambda records: {
                    "order": ["root_2_d0", "root_1_d0", "root_3_d0"]
                },
                full_runner=lambda node, attempt: (
                    calls.append(("full", node.idea_id)) or {"completed": True}
                ),
                mutator=lambda node, result: self.fail(
                    "probe reflection must not mutate"
                ),
                archive_dir=tmp,
                config=EvolutionConfig(root_count=3, max_runtime_retries=0),
            )
            result = controller.run()

        self.assertEqual(result["final_idea_id"], "root_2_d0")
        self.assertEqual(
            calls,
            [
                ("probe", "root_1_d0"),
                ("probe", "root_2_d0"),
                ("probe", "root_3_d0"),
                ("full", "root_2_d0"),
            ],
        )
        self.assertTrue(
            all(
                node.status == "retired_after_probe_selection"
                for node in controller.nodes
                if node.idea_id != "root_2_d0"
            )
        )

    def test_stage1_reflection_mutates_then_falls_back_to_other_probe_root(self):
        calls = []

        def main_stage(node, attempt):
            calls.append(("stage1", node.idea_id))
            return {
                "completed": True,
                "manager_path": "/tmp/parent-manager.pkl",
                "data_bundle_dir": "/tmp/parent-data-bundle",
            }

        def full_run(node, attempt):
            calls.append(("full", node.idea_id))
            return {"completed": node.root_rank == 2}

        def mutate(node, reflection_result):
            child = copy.deepcopy(node.idea)
            child["Research Contract"]["primary_estimand"] = "corrected estimand"
            return child

        with tempfile.TemporaryDirectory() as tmp:
            controller = IdeaEvolutionController(
                candidates=[valid_idea(i) for i in range(3)],
                root_selector=lambda items, count: [0, 1, 2],
                probe_runner=lambda node, attempt: clean_probe(),
                reflector=lambda node, result: reflection("reflect"),
                promote_selector=lambda records: {
                    "order": ["root_1_d0", "root_2_d0", "root_3_d0"]
                },
                main_stage_runner=main_stage,
                full_runner=full_run,
                full_reflector=lambda node, result: reflection(
                    "mutate" if node.root_rank == 1 and node.depth == 0 else "reflect"
                ),
                mutator=mutate,
                archive_dir=tmp,
                config=EvolutionConfig(root_count=3, max_runtime_retries=0),
            )
            result = controller.run()

        self.assertEqual(result["final_idea_id"], "root_2_d0")
        self.assertEqual(
            calls[:3],
            [
                ("stage1", "root_1_d0"),
                ("stage1", "root_1_d1"),
                ("full", "root_1_d1"),
            ],
        )
        self.assertIn(("stage1", "root_2_d0"), calls)
        self.assertTrue(
            any(event["event"] == "fallback_root_promoted" for event in controller.events)
        )


class SubprocessPipelineRunnerTest(unittest.TestCase):
    def test_dataset_card_path_is_exported_to_every_subprocess(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            card_path = root / "dataset_card.json"
            card_path.write_text('{"dataset_summary": "observed cells"}')
            runner = SubprocessPipelineRunner(
                project_root=root,
                archive_dir=root / "archive",
                model="test-model",
                data_card_path=card_path,
            )

            environment = runner._environment()

            self.assertEqual(
                environment["AI_SCIENTIST_DATA_CARD_PATH"], str(card_path.resolve())
            )

    def test_agent_manager_injects_the_same_card_into_stage_context(self):
        with tempfile.TemporaryDirectory() as tmp:
            card_path = Path(tmp) / "dataset_card.json"
            card_path.write_text(
                json.dumps({"dataset_summary": "tissue identifies brain regions"})
            )
            manager = AgentManager.__new__(AgentManager)
            manager.task_desc = valid_idea()
            with mock.patch.dict(
                os.environ,
                {
                    "AI_SCIENTIST_DATA_CARD_PATH": str(card_path),
                    "AI_SCIENTIST_PREPARED_DATA_DIR": "",
                },
                clear=False,
            ):
                context = manager._get_task_desc_str()

            self.assertIn("Validated Dataset Card", context)
            self.assertIn("tissue identifies brain regions", context)

    def test_deferred_full_run_skips_pdf_and_writeup_flags_until_terminal_pass(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "launch_scientist_bfts.py").write_text("", encoding="utf-8")
            node = IdeaNode("root_1_d0", None, 1, 0, valid_idea())
            captured = {}

            def fake_run(command, **kwargs):
                captured["command"] = command
                manifest_path = Path(command[command.index("--run-manifest") + 1])
                manifest_path.write_text(
                    json.dumps(
                        {
                            "status": "succeeded",
                            "mode": "full",
                            "idea_dir": str(root),
                            "paper_pdf": None,
                        }
                    ),
                    encoding="utf-8",
                )
                return subprocess.CompletedProcess(command, 0)

            runner = SubprocessPipelineRunner(
                project_root=root,
                archive_dir=root / "archive",
                model="test-model",
                defer_writeup=True,
            )
            with mock.patch.dict(
                "os.environ", {"CUDA_VISIBLE_DEVICES": "0,1"}, clear=False
            ), mock.patch("subprocess.run", side_effect=fake_run):
                result = runner.run_full(node)

            self.assertTrue(result["completed"])
            self.assertTrue(result["analysis_only"])
            self.assertIn("--skip-writeup", captured["command"])
            self.assertIn("--skip-review", captured["command"])

    def test_native_cache_isolated_by_declared_tool_plan(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            runner = SubprocessPipelineRunner(
                project_root=root, archive_dir=root / "archive", model="test-model",
                required_native_tools=("InspectAnnData", "ScanpyPreprocess", "ScVIIntegration"),
            )
            first = IdeaNode("one", None, 1, 0, valid_idea())
            second_idea = copy.deepcopy(valid_idea(1))
            # Legacy test ideas have no frozen calls; this verifies the conservative
            # per-idea fallback rather than accidental global reuse.
            self.assertNotEqual(runner.native_tool_cache_dir(first), runner.native_tool_cache_dir(
                IdeaNode("two", None, 2, 0, second_idea)
            ))
            constraints = first.idea["Research Contract"]["data_source_constraints"]
            constraints["required_native_tool_calls"] = [{
                "tool_name": "ScVIIntegration",
                "arguments": {"input_path": "/observed.h5ad", "batch_key": "donor_id", "n_latent": 10},
            }]
            same_plan = IdeaNode("three", None, 3, 0, copy.deepcopy(first.idea))
            self.assertEqual(runner.native_tool_cache_dir(first), runner.native_tool_cache_dir(same_plan))
            changed = copy.deepcopy(first.idea)
            changed["Research Contract"]["data_source_constraints"]["required_native_tool_calls"][0]["arguments"]["n_latent"] = 20
            different_plan = IdeaNode("four", None, 4, 0, changed)
            self.assertNotEqual(runner.native_tool_cache_dir(first), runner.native_tool_cache_dir(different_plan))
            with mock.patch.dict("os.environ", {"CUDA_VISIBLE_DEVICES": "0"}):
                self.assertNotEqual(runner._environment(first)["AI_SCIENTIST_NATIVE_TOOL_CACHE_DIR"],
                                    runner._environment(different_plan)["AI_SCIENTIST_NATIVE_TOOL_CACHE_DIR"])

    def test_writeup_resume_requires_terminal_review_flag(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            scripts = root / "scripts"
            scripts.mkdir()
            (scripts / "resume_paper_pipeline.py").write_text("", encoding="utf-8")
            idea_dir = root / "experiment"
            (idea_dir / "logs/0-run").mkdir(parents=True)
            (idea_dir / "logs/0-run/research_summary.json").write_text("{}", encoding="utf-8")
            node = IdeaNode("root_1_d0", None, 1, 0, valid_idea())
            captured = {}

            def fake_run(command, **kwargs):
                captured["command"] = command
                (idea_dir / "paper.pdf").write_bytes(b"%PDF-1.4\n")
                return subprocess.CompletedProcess(command, 0)

            runner = SubprocessPipelineRunner(
                project_root=root,
                archive_dir=root / "archive",
                model="test-model",
            )
            with mock.patch.dict(
                "os.environ", {"CUDA_VISIBLE_DEVICES": "0,1"}, clear=False
            ), mock.patch("subprocess.run", side_effect=fake_run):
                result = runner.run_writeup(
                    node,
                    {
                        "idea_dir": str(idea_dir),
                        "terminal_scientific_review": {"disposition": "pass"},
                    },
                )

            self.assertTrue(result["completed"])
            self.assertIn("--require-terminal-review", captured["command"])
            self.assertEqual(
                json.loads(
                    (idea_dir / "terminal_scientific_review.json").read_text(
                        encoding="utf-8"
                    )
                )["disposition"],
                "pass",
            )

    def test_probe_run_uses_probe_mode_without_redundant_writeup_flags(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "launch_scientist_bfts.py").write_text("", encoding="utf-8")
            node = IdeaNode("root_1_d0", None, 1, 0, valid_idea())
            captured = {}

            def fake_run(command, **kwargs):
                captured["command"] = command
                manifest_path = Path(command[command.index("--run-manifest") + 1])
                summary_path = root / "probe_summary.json"
                summary_path.write_text(
                    json.dumps(
                        {
                            "status": "completed",
                            "scientific_reflection": {"blocking_anomalies": []},
                        }
                    ),
                    encoding="utf-8",
                )
                manifest_path.write_text(
                    json.dumps(
                        {
                            "status": "succeeded",
                            "probe_summary": str(summary_path),
                        }
                    ),
                    encoding="utf-8",
                )
                return subprocess.CompletedProcess(command, 0)

            runner = SubprocessPipelineRunner(
                project_root=root,
                archive_dir=root / "archive",
                model="test-model",
                probe_stage1_iters=4,
            )
            with mock.patch.dict(
                "os.environ", {"CUDA_VISIBLE_DEVICES": "0,1"}, clear=False
            ), mock.patch("subprocess.run", side_effect=fake_run):
                result = runner.run_probe(node, attempt=0)

            self.assertTrue(result.usable)
            self.assertIn("--probe-only", captured["command"])
            self.assertEqual(
                captured["command"][
                    captured["command"].index("--probe-stage1-iters") + 1
                ],
                "4",
            )
            self.assertNotIn("--skip-writeup", captured["command"])
            self.assertNotIn("--skip-review", captured["command"])
            self.assertNotIn("--skip_writeup", captured["command"])
            self.assertNotIn("--skip_review", captured["command"])

    def test_probe_propagates_non_retryable_manifest_classification(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "launch_scientist_bfts.py").write_text("", encoding="utf-8")
            node = IdeaNode("root_1_d0", None, 1, 0, valid_idea())

            def fake_run(command, **kwargs):
                manifest_path = Path(command[command.index("--run-manifest") + 1])
                manifest_path.write_text(
                    json.dumps(
                        {
                            "status": "controlled_failure",
                            "reason": "Stage 1A data gate failed",
                            "retryable": False,
                            "failure_class": "deterministic_data_contract",
                        }
                    ),
                    encoding="utf-8",
                )
                return subprocess.CompletedProcess(command, 2)

            runner = SubprocessPipelineRunner(
                project_root=root,
                archive_dir=root / "archive",
                model="test-model",
            )
            with mock.patch.dict(
                "os.environ", {"CUDA_VISIBLE_DEVICES": "0,1"}, clear=False
            ), mock.patch("subprocess.run", side_effect=fake_run):
                result = runner.run_probe(node, attempt=0)

            self.assertFalse(result.retryable)
            self.assertFalse(result.usable)

    def test_full_run_is_from_scratch_four_page_writeup_and_two_gpu_limited(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "launch_scientist_bfts.py").write_text("", encoding="utf-8")
            node = IdeaNode("root_1_d0", None, 1, 0, valid_idea())
            captured = {}

            def fake_run(command, **kwargs):
                captured["command"] = command
                captured["env"] = kwargs["env"]
                manifest_path = Path(command[command.index("--run-manifest") + 1])
                pdf_path = root / "paper.pdf"
                pdf_path.write_bytes(b"%PDF-1.4\n")
                manifest_path.write_text(
                    json.dumps(
                        {
                            "status": "succeeded",
                            "mode": "full",
                            "writeup_type": "icbinb",
                            "paper_pdf": str(pdf_path),
                        }
                    ),
                    encoding="utf-8",
                )
                return subprocess.CompletedProcess(command, 0)

            runner = SubprocessPipelineRunner(
                project_root=root,
                archive_dir=root / "archive",
                model="test-model",
            )
            with mock.patch.dict(
                "os.environ", {"CUDA_VISIBLE_DEVICES": "3,5,7"}, clear=False
            ), mock.patch("subprocess.run", side_effect=fake_run):
                result = runner.run_full(node)

            self.assertTrue(result["completed"])
            self.assertIn("--writeup-type", captured["command"])
            self.assertIn("icbinb", captured["command"])
            self.assertEqual(
                captured["command"][
                    captured["command"].index("--model-agent") + 1
                ],
                "test-model",
            )
            self.assertEqual(result["writeup_type"], "icbinb")
            self.assertNotIn("--probe-only", captured["command"])
            self.assertNotIn("--load_code", captured["command"])
            self.assertEqual(captured["env"]["CUDA_VISIBLE_DEVICES"], "3,5")
            self.assertTrue(result["from_scratch"])

    def test_mutated_full_run_resumes_from_declared_stage(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "launch_scientist_bfts.py").write_text("", encoding="utf-8")
            manager_path = root / "manager.pkl"
            manager_path.write_bytes(b"manager")
            bundle_path = root / "bundle"
            bundle_path.mkdir()
            node = IdeaNode(
                "root_1_d1",
                "root_1_d0",
                1,
                1,
                valid_idea(),
                scientific_mutation={
                    "invalidate_from_stage": 2,
                    "resume_manager_path": str(manager_path),
                    "reuse_data_bundle": str(bundle_path),
                },
            )
            captured = {}

            def fake_run(command, **kwargs):
                captured["command"] = command
                manifest_path = Path(command[command.index("--run-manifest") + 1])
                pdf_path = root / "paper.pdf"
                pdf_path.write_bytes(b"%PDF-1.4\n")
                manifest_path.write_text(
                    json.dumps(
                        {
                            "status": "succeeded",
                            "mode": "full",
                            "writeup_type": "icbinb",
                            "paper_pdf": str(pdf_path),
                        }
                    ),
                    encoding="utf-8",
                )
                return subprocess.CompletedProcess(command, 0)

            runner = SubprocessPipelineRunner(
                project_root=root,
                archive_dir=root / "archive",
                model="test-model",
            )
            with mock.patch.dict(
                "os.environ", {"CUDA_VISIBLE_DEVICES": "6,7"}, clear=False
            ), mock.patch("subprocess.run", side_effect=fake_run):
                result = runner.run_full(node)

            self.assertTrue(result["completed"])
            self.assertFalse(result["from_scratch"])
            self.assertEqual(
                captured["command"][
                    captured["command"].index("--resume-from-stage") + 1
                ],
                "2",
            )
            self.assertIn("--resume-manager", captured["command"])
            self.assertIn("--reuse-data-bundle", captured["command"])


if __name__ == "__main__":
    unittest.main()
