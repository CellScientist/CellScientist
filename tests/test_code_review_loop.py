import ast
import json
import unittest
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from omegaconf import OmegaConf

from ai_scientist.treesearch.parallel_agent import MinimalAgent, ParallelAgent
from ai_scientist.treesearch.backend.utils import LLMProtocolError
from ai_scientist.treesearch.code_review import CodeReviewRejected
from ai_scientist.treesearch.interpreter import Interpreter
from ai_scientist.treesearch.journal import Journal, Node


class CodeReviewLoopTest(unittest.TestCase):
    def make_agent(self, native=True, review_enabled=True):
        agent = MinimalAgent.__new__(MinimalAgent)
        agent.runtime_tool_registry = object() if native else None
        agent.task_desc = "Compute the prespecified paired difference from measured data."
        agent.stage_name = "1_experimental_analysis_1_preliminary"
        agent.cfg = SimpleNamespace(agent=SimpleNamespace(code=SimpleNamespace(model="test-model", temp=0)))
        if review_enabled is not None:
            agent.cfg.agent.code_review_enabled = review_enabled
        return agent

    def test_disabled_or_legacy_config_skips_review_in_all_stages(self):
        for enabled in (False, None):
            for native in (True, False):
                for stage in range(1, 5):
                    with self.subTest(enabled=enabled, native=native, stage=stage):
                        agent = self.make_agent(native=native, review_enabled=enabled)
                        agent.stage_name = f"{stage}_analysis"
                        completion = "```python\nprint('ready to execute')\n```"
                        with mock.patch("ai_scientist.treesearch.parallel_agent.generate_plan_and_code_with_tools", return_value=completion) as generator, \
                             mock.patch("ai_scientist.treesearch.parallel_agent.query", return_value=completion) as query, \
                             mock.patch("ai_scientist.treesearch.parallel_agent.build_review_context") as context:
                            plan, code = agent.plan_and_code_query({"Code Review History": "unused old history"})
                        self.assertTrue(plan)
                        self.assertEqual(
                            ast.dump(ast.parse("print('ready to execute')")),
                            ast.dump(ast.parse(code)),
                        )
                        context.assert_not_called()
                        if native:
                            generator.assert_called_once()
                            query.assert_not_called()
                        else:
                            generator.assert_not_called()
                            query.assert_called_once()
                            self.assertNotIn("func_spec", query.call_args.kwargs)

    def test_disabled_review_preserves_generation_protocol_retry_budget(self):
        agent = self.make_agent(review_enabled=False)
        with mock.patch("ai_scientist.treesearch.parallel_agent.generate_plan_and_code_with_tools", side_effect=LLMProtocolError("missing required tool call")) as generator, \
             mock.patch("ai_scientist.treesearch.parallel_agent.query") as reviewer:
            with self.assertRaisesRegex(LLMProtocolError, "missing required tool call"):
                agent.plan_and_code_query({}, retries=2)
        self.assertEqual(generator.call_count, 2)
        reviewer.assert_not_called()

    def test_default_config_allows_runtime_failure_then_traceback_driven_debug(self):
        agent = self.make_agent(review_enabled=None)
        agent.cfg = OmegaConf.load(Path(__file__).resolve().parents[1] / "bfts_config.yaml")
        agent.evaluation_metrics = "paired difference"
        completions = [
            "```python\nraise ValueError('runtime evidence for repair')\n```",
            "```python\nprint('repair completed')\n```",
        ]
        with tempfile.TemporaryDirectory() as tmp, \
             mock.patch("ai_scientist.treesearch.parallel_agent.generate_plan_and_code_with_tools", side_effect=completions) as generator, \
             mock.patch("ai_scientist.treesearch.parallel_agent.query", side_effect=AssertionError("Unexpected pre-execution reviewer")) as reviewer:
            interpreter = Interpreter(working_dir=Path(tmp), timeout=10)
            try:
                plan, code = agent.plan_and_code_query({})
                result = interpreter.run(code)
                self.assertEqual(result.exc_type, "ValueError")
                parent = Node(plan=plan, code=code, is_buggy=True, analysis="Repair the recorded runtime exception.")
                parent.absorb_exec_result(result)
                repaired = agent._debug(parent)
                debug_prompt = generator.call_args.args[0]
                self.assertIn("ValueError", debug_prompt["Execution output"])
                self.assertIn("runtime evidence for repair", debug_prompt["Execution output"])
                self.assertIn(code, debug_prompt["Previous (buggy) implementation"])
                repaired_result = interpreter.run(repaired.code)
                self.assertIsNone(repaired_result.exc_type)
                self.assertIn("repair completed", "".join(repaired_result.term_out))
            finally:
                interpreter.cleanup_session()
        self.assertEqual(generator.call_count, 2)
        reviewer.assert_not_called()

    def test_evidenced_error_reuses_existing_generation_loop(self):
        agent = self.make_agent()
        prompt = {"Introduction": "Implement core analysis"}
        revisions = []

        def generate(request, **kwargs):
            revisions.append(dict(request))
            return "Plan\n```python\nresult = " + str(len(revisions)) + "\n```"

        error = {"location": "result", "error": "Wrong comparison", "evidence": "Both scores use method A", "correction": "Use method B for the second score"}
        reviews = [{"decision": "revise", "summary": "Incorrect comparison", "errors": [error]},
                   {"decision": "proceed", "summary": "No evidenced error", "errors": []}]
        with mock.patch("ai_scientist.treesearch.parallel_agent.generate_plan_and_code_with_tools", side_effect=generate), \
             mock.patch("ai_scientist.treesearch.parallel_agent.query", side_effect=reviews) as reviewer:
            _, code = agent.plan_and_code_query(prompt)
        self.assertEqual(len(revisions), 2)
        self.assertNotIn("Code Review Feedback", revisions[0])
        self.assertIn(error["error"], revisions[1]["Code Review Feedback"])
        self.assertIn(error["evidence"], revisions[1]["Code Review Feedback"])
        self.assertIn("result = 1", revisions[1]["Previous implementation to repair"])
        self.assertIn("result = 2", code)
        context = json.loads(reviewer.call_args.kwargs["user_message"])
        self.assertIn("result = 2", context["code"])
        self.assertNotIn("Both scores use method A", reviewer.call_args.kwargs["user_message"])

    def test_insufficient_information_returns_code_without_regeneration(self):
        agent = self.make_agent()
        code = "inputs = load_analysis_inputs(['primary_anndata', 'scanpy_preprocessed'])"
        with mock.patch("ai_scientist.treesearch.parallel_agent.generate_plan_and_code_with_tools", return_value=f"```python\n{code}\n```") as generator, \
             mock.patch("ai_scientist.treesearch.parallel_agent.query", return_value={"decision": "insufficient_information", "summary": "Cell IDs require execution", "errors": []}):
            _, result = agent.plan_and_code_query({})
        self.assertEqual(ast.dump(ast.parse(code)), ast.dump(ast.parse(result)))
        generator.assert_called_once()

    def test_review_does_not_add_retries_beyond_existing_budget(self):
        agent = self.make_agent()
        review = {"decision": "revise", "summary": "Wrong score", "errors": [
            {"location": "result", "error": "Wrong comparison", "evidence": "Both scores use method A", "correction": "Use the second method"}]}
        with mock.patch("ai_scientist.treesearch.parallel_agent.generate_plan_and_code_with_tools", return_value="```python\nresult = 1\n```") as generator, \
             mock.patch("ai_scientist.treesearch.parallel_agent.query", return_value=review) as reviewer:
            with self.assertRaises(CodeReviewRejected):
                agent.plan_and_code_query({}, retries=2)
        self.assertEqual(generator.call_count, 2)
        self.assertEqual(reviewer.call_count, 2)

    def test_non_native_generation_is_reviewed_too(self):
        agent = self.make_agent(native=False)
        with mock.patch("ai_scientist.treesearch.parallel_agent.query", side_effect=[
            "```python\nresult = 1\n```",
            {"decision": "proceed", "summary": "No evidenced error", "errors": []},
        ]) as calls:
            _, result = agent.plan_and_code_query({})
        self.assertIn("result = 1", result)
        self.assertEqual(calls.call_count, 2)
        self.assertEqual(calls.call_args.kwargs["func_spec"].name, "review_analysis_code")

    def test_non_native_exhaustion_does_not_return_rejected_code(self):
        agent = self.make_agent(native=False)
        with mock.patch("ai_scientist.treesearch.parallel_agent.query", side_effect=[
            "```python\nresult = 1\n```",
            {"decision": "revise", "summary": "Wrong comparison", "errors": [
                {"location": "result", "error": "Wrong comparison", "evidence": "Both scores use method A", "correction": "Use the second method"}]},
        ]) as calls:
            with self.assertRaises(CodeReviewRejected):
                agent.plan_and_code_query({}, retries=1)
        self.assertEqual(calls.call_count, 2)

    def test_repairs_keep_code_prior_feedback_and_actual_tool_evidence(self):
        agent = self.make_agent()
        requests = []
        evidence = {"execution_receipt": {"tool_name": "InspectAnnData", "ok": True},
                    "output": {"matrix_semantics": "normalized expression", "source": "measured.h5ad"}}
        def generate(request, **kwargs):
            requests.append(dict(request))
            kwargs["generation_evidence"].setdefault("tool_results", [evidence])
            return f"```python\nversion = {len(requests)}\n```"
        def issue(name):
            return {"decision": "revise", "summary": name, "errors": [
                {"location": "score", "error": name, "evidence": "saved values", "correction": "use aligned values"}]}
        with mock.patch("ai_scientist.treesearch.parallel_agent.generate_plan_and_code_with_tools", side_effect=generate), \
             mock.patch("ai_scientist.treesearch.parallel_agent.query", side_effect=[issue("alignment"), issue("denominator"), {"decision": "proceed", "errors": []}]) as review:
            agent.plan_and_code_query({})
        self.assertIn("version = 2", requests[2]["Previous implementation to repair"])
        self.assertNotIn("version = 1", requests[2]["Previous implementation to repair"])
        self.assertEqual([r["summary"] for r in json.loads(requests[2]["Code Review History"])], ["alignment", "denominator"])
        self.assertEqual(json.loads(requests[1]["Tool execution evidence"]), [evidence])
        for call in review.call_args_list:
            self.assertEqual(json.loads(call.kwargs["user_message"])["generation_evidence"]["tool_results"], [evidence])

    def test_protocol_failure_stays_distinct_from_semantic_rejection(self):
        agent = self.make_agent()
        with mock.patch("ai_scientist.treesearch.parallel_agent.generate_plan_and_code_with_tools", return_value="```python\nx=1\n```"), \
             mock.patch("ai_scientist.treesearch.parallel_agent.query", side_effect=LLMProtocolError("missing evidence field")):
            with self.assertRaisesRegex(LLMProtocolError, "missing evidence field"):
                agent.plan_and_code_query({}, retries=1)

    def test_worker_saves_rejected_code_without_executing_and_journal_retains_it(self):
        rejection = CodeReviewRejected(code="raise AssertionError('must not run')", plan="test",
                                       reviews=[{"decision": "revise", "errors": []}],
                                       evidence={"tool_results": [{"output": "measured facts"}]})
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as tmp:
            cfg = SimpleNamespace(workspace_dir=Path(tmp)/"workspace", log_dir=Path(tmp)/"logs",
                                  exec=SimpleNamespace(timeout=10, format_tb_ipython=False, agent_file_name="runfile.py"))
            with mock.patch("ai_scientist.treesearch.parallel_agent.MinimalAgent") as agent, \
                 mock.patch("ai_scientist.treesearch.interpreter.Interpreter") as interpreter:
                agent.return_value._draft.side_effect = rejection
                result = ParallelAgent._process_node_wrapper(None, "task", cfg, stage_name="1_experimental_analysis_1_preliminary")
            interpreter.return_value.run.assert_not_called()
            self.assertEqual(result["exc_type"], "CodeReviewRejected")
            self.assertFalse(result["exc_info"]["executed"])
            self.assertTrue((Path(result["exp_results_dir"])/"experiment_code.py").exists())
            journal = Journal()
            journal.append(Node.from_dict(result, journal))
            self.assertEqual(len(journal.buggy_nodes), 1)
            self.assertEqual(journal.good_nodes, [])
            self.assertEqual(journal.nodes[0].code, rejection.code)
            self.assertEqual(journal.nodes[0].exc_info["generation_evidence"], rejection.evidence)


if __name__ == "__main__":
    unittest.main()
