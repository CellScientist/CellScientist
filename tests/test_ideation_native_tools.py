import json
import copy
import io
import os
from contextlib import redirect_stdout, redirect_stderr
import tempfile
import unittest
from unittest import mock
from pathlib import Path
from types import SimpleNamespace

from ai_scientist.perform_ideation_temp_free import (
    FinalizeIdeaTool,
    FinalizeScientificProposalTool,
    BuildResearchContractTool,
    configure_topic_tool_roots,
    generate_temp_free_idea,
)
from ai_scientist.candidate_contract import CandidateContractCompiler, REAL_DATA_POLICY
from ai_scientist import perform_ideation_temp_free as ideation
from ai_scientist.observability import start_archive
from ai_scientist.research_contract import RESEARCH_CONTRACT_VERSION
from ai_scientist.tools.registry import ToolRegistry


def _tool_call(call_id, name, arguments):
    return SimpleNamespace(
        id=call_id,
        type="function",
        function=SimpleNamespace(name=name, arguments=json.dumps(arguments)),
    )


def _expansion_response():
    return SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(
                    content='{"search_terms": ["single-cell", "batch correction"], '
                    '"research_tasks": ["donor-level analysis"], '
                    '"constraints": ["real data"]}',
                    tool_calls=[],
                )
            )
        ]
    )


class NativeIdeationToolTest(unittest.TestCase):
    def test_finalize_schema_exposes_complete_contract_to_provider(self):
        schema = ToolRegistry.schema_for(FinalizeIdeaTool())
        self.assertEqual(schema["required"], ["idea"])
        idea_schema = schema["properties"]["idea"]
        self.assertIn("Research Contract", idea_schema["required"])
        contract_schema = idea_schema["properties"]["Research Contract"]
        self.assertIn("research_question", contract_schema["required"])
        self.assertIn("primary_metric", contract_schema["required"])
        self.assertIn("falsification_tests", contract_schema["required"])
        self.assertIn(
            "analysis_unit",
            contract_schema["properties"]["primary_metric"]["required"],
        )

    def test_finalize_accepts_stringified_nested_idea_without_changing_prose(self):
        idea = {
            "Name": "stringified_native_tool_demo",
            "Title": "Stringified native tool protocol demo",
            "Short Hypothesis": "Lossless normalization preserves a valid idea.",
            "Related Work": "Some gateways double-encode nested tool arguments.",
            "Abstract": "We test schema-directed normalization.",
            "Experiments": "Execute one deterministic protocol test.",
            "Risk Factors and Limitations": "This only tests protocol shape.",
            "Research Contract": self._contract(),
        }
        result = ToolRegistry([FinalizeIdeaTool()]).execute(
            "FinalizeIdea", {"idea": json.dumps(idea)}
        )

        self.assertTrue(result.ok, result.error)
        self.assertEqual(result.output, idea)
        self.assertIsInstance(result.output["Experiments"], str)
        self.assertIsInstance(result.output["Risk Factors and Limitations"], str)

    def test_topic_paths_extend_tool_roots_for_the_current_data_directory(self):
        import os
        from unittest import mock

        workshop = "Analyze `/outside/cohort/patients.csv.gz`."
        with mock.patch.dict(os.environ, {"AI_SCIENTIST_TOOL_ROOTS": "/workspace"}):
            roots = configure_topic_tool_roots(workshop)
            self.assertEqual(roots, ["/workspace", "/outside/cohort"])
            self.assertEqual(
                os.environ["AI_SCIENTIST_TOOL_ROOTS"],
                os.pathsep.join(("/workspace", "/outside/cohort")),
            )

    @staticmethod
    def _contract():
        return {
            "version": RESEARCH_CONTRACT_VERSION,
            "research_question": "Does a grounded tool loop improve proposal validity?",
            "hypothesis": "Grounding will reduce unsupported designs.",
            "unit_of_inference": "proposal",
            "target_population": "single-cell research proposals",
            "comparison_groups": [
                {"name": "grounded", "inclusion": "uses retrieval", "exclusion": "none"}
            ],
            "data_source_constraints": {
                "primary_data": "recorded tool traces",
                "synthetic_data_policy": "no synthetic primary evidence",
            },
            "primary_estimand": "difference in valid-proposal rate",
            "primary_metric": {
                "name": "valid-proposal rate",
                "formula": "valid proposals / all proposals",
                "numerator": "valid proposals",
                "denominator": "all evaluated proposals",
                "aggregation": "one value across proposals",
                "analysis_unit": "proposal",
                "direction": "higher is better",
                "interpretation": "fraction satisfying the prespecified checks",
            },
            "full_data_decision_rule": {
                "statistical_threshold": "95% CI excludes zero",
                "effect_threshold": "absolute difference >= 0.1",
                "direction_requirement": "grounded is higher",
                "multiplicity_scope": "one primary test",
            },
            "resampling_validation_rule": {
                "statistical_threshold": "95% CI excludes zero",
                "effect_threshold": "absolute difference >= 0.1",
                "direction_requirement": "grounded is higher",
                "multiplicity_scope": "one primary test",
                "valid_resample_definition": "proposal bootstrap",
                "pass_fraction": ">= 0.8",
            },
            "multiplicity_control": "one primary endpoint",
            "covariates_and_exposures": ["model version"],
            "data_feasibility_checks": [
                {
                    "check": "enough proposals",
                    "minimum_requirement": "20 proposals per group",
                    "failure_response": "report underpowered",
                }
            ],
            "falsification_tests": [
                {
                    "test": "shuffle grounding labels",
                    "rationale": "calibrate null",
                    "acceptance_criterion": "type-I error <= 0.05",
                    "required": True,
                }
            ],
            "success_criteria": ["primary rule passes"],
            "failure_criteria": ["primary rule fails"],
            "required_raw_records": ["proposal-level validity decisions"],
            "assumptions": ["proposal reviews are independent"],
            "evidence_basis": [
                {
                    "source": "retrieved protocol literature",
                    "finding": "prespecification reduces flexibility",
                    "contract_implication": "fix metric before execution",
                }
            ],
        }

    @staticmethod
    def _proposal(index=0):
        return {"Name": f"proposal_{index}", "Title": "Donor effects",
                "Short Hypothesis": "A cell state associates with disease.",
                "Related Work": "Fixed local evidence.", "Abstract": "Study real donors.",
                "Experiments": ["Compare donor-level estimates."],
                "Risk Factors and Limitations": "Small donor cohort."}

    @classmethod
    def _draft(cls):
        return {k: v for k, v in cls._contract().items()
                if k not in ("version", "data_source_constraints")}

    @staticmethod
    def _response(name, arguments):
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(
            content=None, tool_calls=[_tool_call(name, name, arguments)]))])

    def _candidate_responses(self, index=0):
        return [
            self._response("SearchScientificKnowledge", {"query": "candidate wording"}),
            self._response("FinalizeScientificProposal", {"proposal": self._proposal(index)}),
            self._response("BuildResearchContract", self._draft()),
        ]

    def _generate(self, responses, count=1):
        requests = []
        iterator = iter(responses)
        def create(**kwargs):
            requests.append(copy.deepcopy(kwargs))
            return next(iterator)
        client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
        knowledge = mock.Mock(last_retrieval_info={"strategy": "local_embedding"})
        knowledge.get_unified_context.return_value = "fixed topic-level evidence"
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(ideation, "domain_kb", knowledge), \
                mock.patch.dict(os.environ, {"AI_SCIENTIST_DATA_CARD_CACHE_DIR": str(Path(tmp) / "card_cache")}), \
                redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            archive = start_archive("test", Path(tmp) / "archive")
            try:
                path = Path(tmp) / "ideas.json"
                ideas = generate_temp_free_idea(idea_fname=str(path), client=client,
                    model="gpt-5.6-sol", workshop_description="Use observed data.",
                    max_num_generations=count, reload_ideas=False)
                self.assertEqual(json.loads(path.read_text()), ideas)
            finally:
                archive.close()
            events = [json.loads(line) for line in (Path(tmp) / "archive/events.jsonl").read_text().splitlines()]
        return ideas, requests, knowledge, events

    def test_two_pass_native_flow_preserves_original_complete_output(self):
        ideas, requests, knowledge, _ = self._generate(self._candidate_responses())
        self.assertEqual(len(ideas), 1)
        self.assertEqual(set(ideas[0]), set(self._proposal()) | {"Research Contract"})
        self.assertEqual(ideas[0]["Research Contract"]["primary_metric"], self._draft()["primary_metric"])
        self.assertEqual([r["tool_choice"]["function"]["name"] for r in requests],
            ["SearchScientificKnowledge", "FinalizeScientificProposal", "BuildResearchContract"])
        self.assertNotIn("FinalizeIdea", requests[0]["messages"][0]["content"])
        self.assertEqual([t["function"]["name"] for t in requests[-1]["tools"]], ["BuildResearchContract"])
        self.assertIn("fixed topic-level evidence", requests[-1]["messages"][1]["content"])
        knowledge.get_unified_context.assert_called_once()
        knowledge.release_embedding_resources.assert_called_once()

    def test_topic_cache_is_reused_and_candidates_do_not_share_histories(self):
        ideas, requests, knowledge, _ = self._generate(
            self._candidate_responses(0) + self._candidate_responses(1), count=2)
        self.assertEqual(len(ideas), 2)
        self.assertEqual(len(requests), 6)
        knowledge.get_unified_context.assert_called_once()
        self.assertEqual(len(requests[3]["messages"]), 2)
        self.assertNotIn('"required_raw_records"', requests[3]["messages"][1]["content"])

    def test_proposal_without_successful_knowledge_search_is_rejected(self):
        ideas, requests, _, events = self._generate([
            self._response("FinalizeScientificProposal", {"proposal": self._proposal()})])
        self.assertEqual(ideas, [])
        self.assertEqual(len(requests), 1)
        failure = next(e for e in events if e["event_type"] == "candidate_generation_failed")
        self.assertEqual(failure["payload"]["phase"], "scientific_proposal_generation_failed")

    def test_contract_validation_repair_does_not_repeat_search_or_proposal(self):
        responses = self._candidate_responses()
        invalid = self._draft()
        invalid["falsification_tests"] = invalid["falsification_tests"] * 3
        responses.insert(2, self._response("BuildResearchContract", invalid))
        ideas, requests, _, _ = self._generate(responses)
        self.assertEqual(len(ideas), 1)
        self.assertEqual(len(requests), 4)
        self.assertIn("at most 2", requests[-1]["messages"][-1]["content"])

    def test_failed_contract_slot_is_bounded_and_next_candidate_continues(self):
        responses = self._candidate_responses()[:2]
        invalid = self._draft()
        invalid["falsification_tests"][0]["required"] = False
        bad = self._response("BuildResearchContract", invalid)
        ideas, requests, _, events = self._generate(responses + [bad, bad] + self._candidate_responses(1), count=2)
        self.assertEqual([i["Name"] for i in ideas], ["proposal_1"])
        self.assertEqual(len(requests), 7)
        failure = next(e for e in events if e["event_type"] == "candidate_generation_failed")
        self.assertEqual(failure["payload"]["phase"], "contract_compilation_failed")
        self.assertIn("at least one required", failure["payload"]["exception"])

    def test_proposal_schema_excludes_contract_fields(self):
        registry = ToolRegistry([FinalizeScientificProposalTool()])
        self.assertTrue(registry.execute("FinalizeScientificProposal", {"proposal": self._proposal()}).ok)
        proposal = {**self._proposal(), "Research Contract": self._contract()}
        self.assertFalse(registry.execute("FinalizeScientificProposal", {"proposal": proposal}).ok)

    def _compiler_fixture(self, tools=("InspectAnnData", "ScanpyQC", "ScanpyPreprocess", "ScVIIntegration")):
        source = {"path": "/data/cells.h5ad", "status": "ready", "format": "h5ad",
                  "columns": ["sample_id", "donor_id", "disease", "assay"],
                  "candidate_columns": {"identifier": ["sample_id", "donor_id"], "group": ["disease"]}}
        compiler = CandidateContractCompiler("Study /data/cells.h5ad", {"sources": [source]}, tools)
        params = {}
        last_ref = "source_0"
        for name in tools:
            defaults = {k: copy.deepcopy(v.get("default")) for k, v in compiler.bindings_schema[
                "properties"]["native_parameters"]["properties"][name]["properties"]["parameters"]["properties"].items()}
            if "batch_key" in defaults:
                defaults["batch_key"] = "assay"
            params[name] = {"input_ref": last_ref, "parameters": defaults}
            if name != "InspectAnnData":
                last_ref = name
        bindings = {"sources": {"source_0": {"role": "donor-level RNA", "identifier_column": "donor_id"}},
                    "native_parameters": params}
        return compiler, bindings

    def _arguments(self, compiler, bindings, draft=None):
        arguments = copy.deepcopy(draft if draft is not None else self._draft())
        if "source_bindings" in compiler.choice_properties:
            arguments["source_bindings"] = bindings.get("sources", {})
        if "native_settings" in compiler.choice_properties:
            arguments["native_settings"] = {}
            for name, spec in compiler.choice_properties["native_settings"]["properties"].items():
                selection = bindings["native_parameters"][name]
                settings = copy.deepcopy(selection["parameters"])
                if "input_ref" in spec["properties"]:
                    settings["input_ref"] = selection["input_ref"]
                arguments["native_settings"][name] = settings
        return arguments

    def _compile(self, compiler, bindings, draft=None):
        return ToolRegistry([BuildResearchContractTool(compiler, self._proposal())]).execute(
            "BuildResearchContract", self._arguments(compiler, bindings, draft))

    def test_compiler_preserves_science_and_compiles_exact_paths_and_tool_order(self):
        compiler, bindings = self._compiler_fixture()
        original = copy.deepcopy(bindings)
        result = self._compile(compiler, bindings)
        self.assertTrue(result.ok, result.error)
        self.assertEqual(bindings, original)
        constraints = result.output["Research Contract"]["data_source_constraints"]
        self.assertEqual(constraints["primary_data_paths"][0]["identifier_column"], "donor_id")
        self.assertEqual(constraints["primary_data_paths"][0]["path"], "/data/cells.h5ad")
        calls = constraints["required_native_tool_calls"]
        self.assertEqual([c["tool_name"] for c in calls], constraints["required_native_tools"])
        self.assertEqual(calls[2]["arguments"]["batch_key"], "assay")
        self.assertEqual(calls[2]["arguments"]["input_path"], calls[1]["arguments"]["output_path"])
        self.assertEqual(calls[3]["arguments"]["input_path"], calls[2]["arguments"]["output_path"])
        self.assertEqual(constraints["synthetic_data_policy"], REAL_DATA_POLICY)
        self.assertTrue(ToolRegistry([FinalizeIdeaTool()]).execute("FinalizeIdea", {"idea": result.output}).ok)

    def test_no_qc_plan_uses_original_source(self):
        compiler, bindings = self._compiler_fixture(("InspectAnnData", "ScanpyPreprocess"))
        result = self._compile(compiler, bindings)
        self.assertTrue(result.ok, result.error)
        calls = result.output["Research Contract"]["data_source_constraints"]["required_native_tool_calls"]
        self.assertEqual(calls[1]["arguments"]["input_path"], "/data/cells.h5ad")

    def test_model_cannot_supply_paths_duplicate_lists_or_invalid_columns(self):
        compiler, base = self._compiler_fixture()
        for change in ("identifier", "path", "tool_list", "missing_source", "future_input", "batch"):
            with self.subTest(change=change):
                bindings = copy.deepcopy(base)
                draft = self._draft()
                if change == "identifier":
                    bindings["sources"]["source_0"]["identifier_column"] = "sample_id; donor_id"
                elif change == "path":
                    bindings["native_parameters"]["ScanpyQC"]["parameters"]["output_path"] = "/tmp/fake.h5ad"
                elif change == "tool_list":
                    draft["data_source_constraints"] = {"required_native_tools": ["InspectAnnData"] * 2}
                elif change == "missing_source":
                    bindings["sources"] = {}
                elif change == "future_input":
                    bindings["native_parameters"]["ScanpyPreprocess"]["input_ref"] = "ScVIIntegration"
                else:
                    bindings["native_parameters"]["ScVIIntegration"]["parameters"]["batch_key"] = "fake"
                self.assertFalse(self._compile(compiler, bindings, draft).ok)

    def test_bad_configuration_or_unavailable_data_fails_before_llm(self):
        for tools in (("InventedTool",), ("InspectAnnData", "InspectAnnData")):
            with self.subTest(tools=tools), self.assertRaises((KeyError, ValueError)):
                self._compiler_fixture(tools)
        with self.assertRaisesRegex(ValueError, "not ready"):
            CandidateContractCompiler("Study /data/absent.csv", {"sources": []})
        with self.assertRaisesRegex(ValueError, "no compatible"):
            CandidateContractCompiler("Study /data/cells.csv", {"sources": [
                {"path": "/data/cells.csv", "status": "ready", "columns": ["donor_id"]}]}, ["InspectAnnData"])

    def test_all_source_paths_are_preserved_and_wrong_source_columns_rejected(self):
        sources = [{"path": f"/data/{name}.h5ad", "status": "ready", "columns": [column]}
                   for name, column in (("a", "donor_id"), ("b", "sample_id"))]
        compiler = CandidateContractCompiler("Study /data/a.h5ad and /data/b.h5ad", {"sources": sources}, ["ScVIIntegration"])
        bindings = {"sources": {"source_0": {"role": "cohort a", "identifier_column": "donor_id"},
                                "source_1": {"role": "cohort b", "identifier_column": "sample_id"}},
                    "native_parameters": {"ScVIIntegration": {"input_ref": "source_0", "parameters": {
                        "batch_key": "sample_id", "n_latent": 10, "max_epochs": 20, "random_seed": 0}}}}
        result = self._compile(compiler, bindings)
        self.assertFalse(result.ok)
        self.assertIn("absent from selected input", result.error)
        bindings["native_parameters"]["ScVIIntegration"]["parameters"]["batch_key"] = "donor_id"
        result = self._compile(compiler, bindings)
        self.assertTrue(result.ok, result.error)
        self.assertEqual(len(result.output["Research Contract"]["data_source_constraints"]["primary_data_paths"]), 2)

    def test_every_original_scientific_field_is_still_required(self):
        compiler = CandidateContractCompiler("Use observed data.", {"sources": []})
        bindings = {"sources": {}, "native_parameters": {}}
        for field in self._draft():
            with self.subTest(field=field):
                draft = self._draft()
                del draft[field]
                self.assertFalse(self._compile(compiler, bindings, draft).ok)

    def test_tabular_source_binding_and_tool_parameters(self):
        compiler = CandidateContractCompiler("Study /data/patients.csv.gz", {"sources": [
            {"path": "/data/patients.csv.gz", "status": "ready", "columns": ["patient_id", "outcome"]}]},
            ["InspectTabularData"])
        bindings = {"sources": {"source_0": {"role": "patients", "identifier_column": "patient_id"}},
                    "native_parameters": {"InspectTabularData": {"input_ref": "source_0", "parameters": {
                        "sample_rows": 5, "identifier_column": "patient_id", "profile_column": "outcome"}}}}
        result = self._compile(compiler, bindings)
        self.assertTrue(result.ok, result.error)
        args = result.output["Research Contract"]["data_source_constraints"]["required_native_tool_calls"][0]["arguments"]
        self.assertEqual(args["input_path"], "/data/patients.csv.gz")
        self.assertEqual(args["profile_column"], "outcome")

    def test_seed_tool_plan_is_used_and_conflicting_cli_is_rejected(self):
        source = {"path": "/data/cells.h5ad", "status": "ready", "columns": ["donor_id"]}
        topic = "Study /data/cells.h5ad. Use provider-native calls in this order:\n1. `InspectAnnData`\n2. `ScanpyQC`\n"
        compiler = CandidateContractCompiler(topic, {"sources": [source]})
        self.assertEqual(compiler.tools, ["InspectAnnData", "ScanpyQC"])
        with self.assertRaisesRegex(ValueError, "conflicts"):
            CandidateContractCompiler(topic, {"sources": [source]}, ["InspectAnnData"])

    def test_compiler_preserves_exact_seed_spelling_for_symlink(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "original.csv"
            source.write_text("patient_id\na\n")
            alias = Path(tmp) / "alias.csv"
            alias.symlink_to(source)
            compiler = CandidateContractCompiler(f"Study {alias}", {"sources": [
                {"path": str(source), "status": "ready", "columns": ["patient_id"]}]})
            result = self._compile(compiler, {"sources": {"source_0": {
                "role": "patients", "identifier_column": "patient_id"}}, "native_parameters": {}})
            self.assertTrue(result.ok, result.error)
            self.assertEqual(result.output["Research Contract"]["data_source_constraints"]["primary_data_paths"][0]["path"], str(alias))

    def test_empty_adapter_parameters_and_single_input_are_compiler_owned(self):
        compiler, bindings = self._compiler_fixture(("InspectAnnData", "ScanpyPreprocess"))
        tool = BuildResearchContractTool(compiler, self._proposal())
        props = tool.json_schema["properties"]
        self.assertNotIn("contract", props)
        self.assertNotIn("bindings", props)
        settings = props["native_settings"]["properties"]
        self.assertNotIn("InspectAnnData", settings)
        self.assertNotIn("parameters", settings["ScanpyPreprocess"]["properties"])
        self.assertNotIn("input_ref", settings["ScanpyPreprocess"]["properties"])
        self.assertIn("batch_key", settings["ScanpyPreprocess"]["required"])
        arguments = self._arguments(compiler, bindings)
        expanded = compiler.expand_choices({k: arguments[k] for k in compiler.choice_properties})
        self.assertEqual(expanded["native_parameters"]["InspectAnnData"],
                         {"input_ref": "source_0", "parameters": {}})
        self.assertEqual(expanded["native_parameters"]["ScanpyPreprocess"]["parameters"]["batch_key"], "assay")

    def test_ambiguous_inputs_remain_explicit_choices_even_without_parameters(self):
        compiler = CandidateContractCompiler("Use /data/a.h5ad and /data/b.h5ad", {"sources": [
            {"path": p, "status": "ready", "columns": ["donor_id"]}
            for p in ("/data/a.h5ad", "/data/b.h5ad")]}, ["InspectAnnData"])
        settings = compiler.choice_properties["native_settings"]["properties"]["InspectAnnData"]
        self.assertEqual(settings["required"], ["input_ref"])
        self.assertEqual(settings["properties"]["input_ref"]["enum"], ["source_0", "source_1"])

    def test_real_run_record_objects_are_rejected_by_provider_and_runtime_schema(self):
        # Actual failure shape from topic17, reduced to the relevant record.
        record = {"record": "Source-aligned cell table", "contents": "Observed cell ID, donor, disease and assay."}
        compiler, bindings = self._compiler_fixture()
        draft = self._draft()
        draft["required_raw_records"] = [record]
        result = self._compile(compiler, bindings, draft)
        self.assertFalse(result.ok)
        self.assertIn("field required_raw_records.0", result.error)
        self.assertIn("type 'string'", result.error)
        from ai_scientist.research_contract import validate_research_contract
        idea = {"Research Contract": {**self._contract(), "required_raw_records": [record]}}
        with self.assertRaisesRegex(ValueError, "required_raw_records.0"):
            validate_research_contract(idea)

    def test_real_run_negated_hash_records_pass_tool_and_final_validator_unchanged(self):
        compiler, bindings = self._compiler_fixture()
        draft = self._draft()
        draft["required_raw_records"] = [
            "Execution and provenance record containing random seeds, eligibility thresholds, "
            "module definitions, software/tool versions and native tool receipts. "
            "Do not record or request hashes, checksums, or file-integrity fingerprints.",
            "AnnData semantics receipt from InspectAnnData: observed dimensions, X/layer/raw "
            "roles, missingness, group coverage and tool parameters/receipt. No hashes or checksums.",
            "Stage handoff manifests for Stages 1-4 recording schema versions, upstream artifact "
            "references, row counts, aligned identifiers, parameters, seeds and receipts, "
            "without SHA-256, checksums, file/content hashes, code-tree hashes, or other integrity fingerprints.",
        ]
        result = self._compile(compiler, bindings, draft)
        self.assertTrue(result.ok, result.error)
        self.assertEqual(result.output["Research Contract"]["required_raw_records"], draft["required_raw_records"])
        final = ToolRegistry([FinalizeIdeaTool()]).execute("FinalizeIdea", {"idea": result.output})
        self.assertTrue(final.ok, final.error)

    def test_one_feedback_reports_structural_scientific_and_binding_errors(self):
        sources = [{"path": f"/data/{n}.h5ad", "status": "ready", "columns": [column]}
                   for n, column in (("a", "donor_id"), ("b", "assay"))]
        compiler = CandidateContractCompiler("Use /data/a.h5ad and /data/b.h5ad", {"sources": sources}, ["ScVIIntegration"])
        tool = BuildResearchContractTool(compiler, self._proposal())
        draft = self._draft()
        del draft["primary_metric"]["denominator"]
        draft["required_raw_records"] = [{"record": "a table"}]
        draft["falsification_tests"] *= 3
        draft["source_bindings"] = {"source_0": {"role": "a", "identifier_column": "donor_id"},
                                    "source_1": {"role": "b", "identifier_column": "assay"}}
        draft["native_settings"] = {"ScVIIntegration": {"input_ref": "source_0", "batch_key": "assay",
                                   "n_latent": 10, "max_epochs": 20, "random_seed": 0}}
        result = ToolRegistry([tool]).execute("BuildResearchContract", draft)
        self.assertFalse(result.ok)
        for message in ("denominator", "required_raw_records.0", "at most 2", "absent from selected input"):
            self.assertIn(message, result.error)
        self.assertLess(len(result.error), 1800)


if __name__ == "__main__":
    unittest.main()
