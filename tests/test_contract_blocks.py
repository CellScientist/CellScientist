import copy
import unittest
from types import SimpleNamespace

from ai_scientist.candidate_contract import CandidateContractCompiler
from ai_scientist.perform_ideation_temp_free import _generate_contract_blocks
from test_ideation_native_tools import NativeIdeationToolTest, _tool_call


class ContractBlockGenerationTest(unittest.TestCase):
    def test_semantic_blocks_compile_without_rule_filling_required_flag(self):
        contract = NativeIdeationToolTest._contract()
        responses = []
        blocks = [
            (
                "BuildContractCore",
                [
                    "research_question", "hypothesis", "unit_of_inference",
                    "target_population", "comparison_groups", "primary_estimand",
                    "primary_metric",
                ],
            ),
            (
                "BuildContractInference",
                [
                    "full_data_decision_rule", "resampling_validation_rule",
                    "multiplicity_control", "covariates_and_exposures",
                    "data_feasibility_checks",
                ],
            ),
            (
                "BuildContractControls",
                [
                    "falsification_tests", "success_criteria", "failure_criteria",
                    "required_raw_records", "assumptions", "evidence_basis",
                ],
            ),
            ("BuildContractBindings", []),
        ]
        for name, fields in blocks:
            arguments = {field: copy.deepcopy(contract[field]) for field in fields}
            responses.append(
                SimpleNamespace(
                    choices=[
                        SimpleNamespace(
                            message=SimpleNamespace(
                                content=None,
                                tool_calls=[_tool_call("id", name, arguments)],
                            )
                        )
                    ]
                )
            )
        responses.append(
            SimpleNamespace(
                choices=[
                    SimpleNamespace(
                        message=SimpleNamespace(
                            content=None,
                            tool_calls=[
                                _tool_call(
                                    "id",
                                    "ReviewResearchContract",
                                    {
                                        "decision": "insufficient_information",
                                        "summary": "execution evidence is not available yet",
                                        "errors": [],
                                    },
                                )
                            ],
                        )
                    )
                ]
            )
        )
        client = SimpleNamespace(
            chat=SimpleNamespace(
                completions=SimpleNamespace(create=lambda **kwargs: responses.pop(0))
            )
        )
        compiler = CandidateContractCompiler("Study observed data.", {"sources": []}, ())
        proposal = {
            "Name": "blocks",
            "Title": "blocks",
            "Short Hypothesis": "blocks",
            "Related Work": "blocks",
            "Abstract": "blocks",
            "Experiments": "blocks",
            "Risk Factors and Limitations": "blocks",
        }

        result = _generate_contract_blocks(
            proposal=proposal,
            topic="Study observed data.",
            feasibility_context="{}",
            knowledge_context="evidence",
            compiler=compiler,
            client=client,
            model="gpt-5.6-sol",
            stats={},
        )

        self.assertTrue(result["Research Contract"]["falsification_tests"][0]["required"])
        self.assertEqual(len(result["Research Contract"]), 20)
        self.assertFalse(responses)


if __name__ == "__main__":
    unittest.main()
