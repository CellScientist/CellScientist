import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from ai_scientist.tools.base_tool import BaseTool
from ai_scientist.tools.registry import ToolRegistry
from ai_scientist.tools.protocol_health import probe_model_tool_protocol


class EchoTool(BaseTool):
    def __init__(self):
        super().__init__(
            name="Echo",
            description="Echo a message.",
            parameters=[
                {"name": "message", "type": "str", "description": "Text."},
                {"name": "repeat", "type": "int", "default": 1},
            ],
        )

    def use_tool(self, message: str, repeat: int = 1):
        return message * repeat


class JoinTool(BaseTool):
    def __init__(self):
        super().__init__(
            name="Join",
            description="Join one or more labels.",
            parameters=[{"name": "labels", "type": "list"}],
        )

    def use_tool(self, labels):
        return ",".join(labels)


class NativeOutputTool(BaseTool):
    def __init__(self, name="ScanpyQC"):
        super().__init__(
            name=name,
            description="Test native artifact path enforcement.",
            parameters=[
                {"name": "input_path", "type": "str"},
                {"name": "output_path", "type": "str"},
            ],
        )

    def use_tool(self, input_path: str, output_path: str):
        return {"input_path": input_path, "path": output_path}


class FinalizeShapeTool(BaseTool):
    def __init__(self):
        super().__init__(
            name="FinalizeIdea",
            description="Finalize a proposal using the wrapped idea shape.",
            parameters=[{"name": "idea", "type": "dict"}],
        )

    def use_tool(self, idea):
        return idea


class ToolRegistryTest(unittest.TestCase):
    def test_model_protocol_probe_requires_real_registry_execution(self):
        def create(**kwargs):
            nonce = kwargs["messages"][-1]["content"].rsplit(" ", 1)[-1]
            return SimpleNamespace(
                choices=[
                    SimpleNamespace(
                        message=SimpleNamespace(
                            content=None,
                            tool_calls=[
                                SimpleNamespace(
                                    id="probe_1",
                                    type="function",
                                    function=SimpleNamespace(
                                        name="ProtocolProbe",
                                        arguments='{"nonce": "' + nonce + '"}',
                                    ),
                                )
                            ],
                            function_call=None,
                        )
                    )
                ]
            )

        client = SimpleNamespace(
            chat=SimpleNamespace(completions=SimpleNamespace(create=create))
        )
        report = probe_model_tool_protocol("test-model", client=client)

        self.assertTrue(report["ok"])
        self.assertTrue(report["execution_id"])
        self.assertEqual(report["tool_name"], "ProtocolProbe")

    def test_model_protocol_probe_retries_plain_text_without_faking_execution(self):
        call_count = 0

        def create(**kwargs):
            nonlocal call_count
            call_count += 1
            if call_count == 1:
                return SimpleNamespace(
                    choices=[
                        SimpleNamespace(
                            message=SimpleNamespace(
                                content="I cannot call that tool.",
                                tool_calls=None,
                                function_call=None,
                            )
                        )
                    ]
                )
            nonce = kwargs["messages"][-1]["content"].rsplit(" ", 1)[-1]
            return SimpleNamespace(
                choices=[
                    SimpleNamespace(
                        message=SimpleNamespace(
                            content=None,
                            tool_calls=[
                                SimpleNamespace(
                                    id="probe_retry",
                                    type="function",
                                    function=SimpleNamespace(
                                        name="ProtocolProbe",
                                        arguments='{"nonce": "' + nonce + '"}',
                                    ),
                                )
                            ],
                            function_call=None,
                        )
                    )
                ]
            )

        client = SimpleNamespace(
            chat=SimpleNamespace(completions=SimpleNamespace(create=create))
        )
        report = probe_model_tool_protocol("test-model", client=client)

        self.assertEqual(call_count, 2)
        self.assertEqual(report["attempts"], 2)
        self.assertTrue(report["execution_id"])

    def test_schema_and_openai_shape(self):
        registry = ToolRegistry([EchoTool()])
        schema = registry.openai_tools()[0]["function"]["parameters"]
        self.assertEqual(schema["properties"]["message"]["type"], "string")
        self.assertEqual(schema["properties"]["repeat"]["type"], "integer")
        self.assertEqual(schema["required"], ["message"])

    def test_dispatch_from_json_and_defaults(self):
        result = ToolRegistry([EchoTool()]).execute("Echo", '{"message": "ok"}')
        self.assertTrue(result.ok)
        self.assertEqual(result.output, "ok")

    def test_invalid_and_unknown_calls_are_structured(self):
        registry = ToolRegistry([EchoTool()])
        invalid = registry.execute("Echo", {"repeat": "wrong"})
        unknown = registry.execute("Missing", {})
        self.assertFalse(invalid.ok)
        self.assertFalse(unknown.ok)
        self.assertIn("invalid arguments", invalid.error)
        self.assertIn("field repeat", invalid.error)
        self.assertIn("Unknown tool", unknown.error)

    def test_finalize_shape_error_explains_required_outer_wrapper(self):
        registry = ToolRegistry([FinalizeShapeTool()])
        invalid = registry.execute("FinalizeIdea", {})
        valid = registry.execute("FinalizeIdea", {"idea": {"Name": "demo"}})

        self.assertFalse(invalid.ok)
        self.assertIn("one top-level `idea` key", invalid.error)
        self.assertIn("do not send an empty object", invalid.error)
        self.assertTrue(valid.ok)
        self.assertEqual(valid.output["Name"], "demo")

    def test_dispatch_uses_shared_schema_normalization(self):
        result = ToolRegistry([JoinTool()]).execute("Join", {"labels": "one"})

        self.assertTrue(result.ok)
        self.assertEqual(result.output, "one")

    def test_native_output_path_is_pinned_to_run_artifact_directory(self):
        with tempfile.TemporaryDirectory() as tmp:
            artifact_dir = Path(tmp) / "required_native_tool_artifacts"
            requested = Path(tmp) / "shared" / "working" / "qc.h5ad"
            with mock.patch.dict(
                os.environ,
                {"AI_SCIENTIST_NATIVE_TOOL_ARTIFACT_DIR": str(artifact_dir)},
                clear=False,
            ):
                result = ToolRegistry([NativeOutputTool()]).execute(
                    "ScanpyQC",
                    {
                        "input_path": str(Path(tmp) / "input.h5ad"),
                        "output_path": str(requested),
                    },
                )

            self.assertTrue(result.ok)
            expected = artifact_dir / "scanpy_qc.h5ad"
            self.assertEqual(result.output["path"], str(expected.resolve()))

    def test_native_de_output_is_pinned_to_run_artifact_directory(self):
        with tempfile.TemporaryDirectory() as tmp:
            artifact_dir = Path(tmp) / "required_native_tool_artifacts"
            with mock.patch.dict(
                os.environ,
                {"AI_SCIENTIST_NATIVE_TOOL_ARTIFACT_DIR": str(artifact_dir)},
                clear=False,
            ):
                result = ToolRegistry(
                    [NativeOutputTool("ScanpyDifferentialExpression")]
                ).execute(
                    "ScanpyDifferentialExpression",
                    {
                        "input_path": str(Path(tmp) / "input.h5ad"),
                        "output_path": str(Path(tmp) / "unmanaged.json"),
                    },
                )

            self.assertTrue(result.ok)
            self.assertEqual(
                result.output["path"],
                str(
                    (
                        artifact_dir / "scanpy_differential_expression.json"
                    ).resolve()
                ),
            )

    def test_openai_native_loop_executes_and_returns_followup_text(self):
        responses = iter(
            [
                SimpleNamespace(
                    choices=[
                        SimpleNamespace(
                            message=SimpleNamespace(
                                content=None,
                                tool_calls=[
                                    SimpleNamespace(
                                        id="call_1",
                                        type="function",
                                        function=SimpleNamespace(
                                            name="Echo",
                                            arguments='{"message": "native"}',
                                        ),
                                    )
                                ],
                                function_call=None,
                            )
                        )
                    ]
                ),
                SimpleNamespace(
                    choices=[
                        SimpleNamespace(
                            message=SimpleNamespace(
                                content="Tool result accepted.",
                                tool_calls=None,
                                function_call=None,
                            )
                        )
                    ]
                ),
            ]
        )
        requests = []

        def create(**kwargs):
            requests.append({**kwargs, "messages": [dict(message) for message in kwargs["messages"]]})
            return next(responses)

        client = SimpleNamespace(
            chat=SimpleNamespace(completions=SimpleNamespace(create=create))
        )
        checkpoints = []
        result = ToolRegistry([EchoTool()]).run_openai_loop(
            client,
            "test-model",
            [{"role": "user", "content": "Use Echo"}],
            on_tool_result=checkpoints.append,
        )

        self.assertTrue(result.ok)
        self.assertEqual(result.output, "Tool result accepted.")
        self.assertEqual(result.tool_results[0].output, "native")
        self.assertEqual(requests[1]["messages"][-1]["role"], "tool")
        self.assertEqual(requests[1]["messages"][-1]["tool_call_id"], "call_1")
        self.assertEqual([item.output for item in checkpoints], ["native"])

    def test_required_tool_uses_frozen_arguments_when_model_emits_empty_object(self):
        responses = iter(
            [
                SimpleNamespace(
                    choices=[
                        SimpleNamespace(
                            message=SimpleNamespace(
                                content=None,
                                tool_calls=[
                                    SimpleNamespace(
                                        id="call_required",
                                        type="function",
                                        function=SimpleNamespace(
                                            name="Echo", arguments="{}"
                                        ),
                                    )
                                ],
                                function_call=None,
                            )
                        )
                    ]
                ),
                SimpleNamespace(
                    choices=[
                        SimpleNamespace(
                            message=SimpleNamespace(
                                content="Tool result accepted.",
                                tool_calls=None,
                                function_call=None,
                            )
                        )
                    ]
                ),
            ]
        )
        client = SimpleNamespace(
            chat=SimpleNamespace(
                completions=SimpleNamespace(create=lambda **kwargs: next(responses))
            )
        )

        result = ToolRegistry([EchoTool()]).run_openai_loop(
            client,
            "test-model",
            [{"role": "user", "content": "Use Echo"}],
            required_tool_names=["Echo"],
            required_tool_arguments={"Echo": {"message": "from-contract"}},
        )

        execution = result.tool_results[0]
        self.assertTrue(result.ok)
        self.assertEqual(execution.output, "from-contract")
        self.assertEqual(execution.argument_source, "research_contract")
        self.assertEqual(execution.model_arguments, "{}")
        self.assertEqual(execution.effective_arguments, {"message": "from-contract"})
        self.assertEqual(result.rounds, 2)

    def test_openai_terminal_tool_stops_without_extra_request(self):
        requests = []

        def create(**kwargs):
            requests.append({**kwargs, "messages": [dict(message) for message in kwargs["messages"]]})
            return SimpleNamespace(
                choices=[
                    SimpleNamespace(
                        message=SimpleNamespace(
                            content=None,
                            tool_calls=[
                                SimpleNamespace(
                                    id="call_terminal",
                                    type="function",
                                    function=SimpleNamespace(
                                        name="Echo",
                                        arguments='{"message": "finished"}',
                                    ),
                                )
                            ],
                            function_call=None,
                        )
                    )
                ]
            )

        client = SimpleNamespace(
            chat=SimpleNamespace(completions=SimpleNamespace(create=create))
        )
        result = ToolRegistry([EchoTool()]).run_openai_loop(
            client,
            "test-model",
            [{"role": "user", "content": "Finish"}],
            terminal_tools=("Echo",),
        )

        self.assertEqual(result.output, "finished")
        self.assertEqual(result.terminal_tool, "Echo")
        self.assertEqual(len(requests), 1)

    def test_openai_loop_forces_terminal_tool_at_declared_round(self):
        idea = {"Name": "bounded-candidate"}
        responses = iter(
            [
                SimpleNamespace(
                    choices=[
                        SimpleNamespace(
                            message=SimpleNamespace(
                                content=None,
                                tool_calls=[
                                    SimpleNamespace(
                                        id="call_grounding",
                                        type="function",
                                        function=SimpleNamespace(
                                            name="Echo", arguments="{}"
                                        ),
                                    )
                                ],
                                function_call=None,
                            )
                        )
                    ]
                ),
                SimpleNamespace(
                    choices=[
                        SimpleNamespace(
                            message=SimpleNamespace(
                                content=None,
                                tool_calls=[
                                    SimpleNamespace(
                                        id="call_final",
                                        type="function",
                                        function=SimpleNamespace(
                                            name="FinalizeIdea",
                                            arguments='{"idea": {"Name": "bounded-candidate"}}',
                                        ),
                                    )
                                ],
                                function_call=None,
                            )
                        )
                    ]
                ),
            ]
        )
        requests = []

        def create(**kwargs):
            requests.append(kwargs)
            return next(responses)

        client = SimpleNamespace(
            chat=SimpleNamespace(completions=SimpleNamespace(create=create))
        )
        result = ToolRegistry([EchoTool(), FinalizeShapeTool()]).run_openai_loop(
            client,
            "test-model",
            [{"role": "user", "content": "Generate one grounded candidate"}],
            max_rounds=3,
            terminal_tools=("FinalizeIdea",),
            required_tool_names=("Echo",),
            required_tool_arguments={"Echo": {"message": "grounded"}},
            final_tool_name="FinalizeIdea",
            final_tool_start_round=2,
        )

        self.assertEqual(result.output, idea)
        self.assertEqual(result.terminal_tool, "FinalizeIdea")
        self.assertEqual(result.rounds, 2)
        self.assertEqual(
            [request["tool_choice"]["function"]["name"] for request in requests],
            ["Echo", "FinalizeIdea"],
        )

    def test_anthropic_native_loop_executes_and_returns_followup_text(self):
        responses = iter(
            [
                SimpleNamespace(
                    content=[
                        SimpleNamespace(
                            type="tool_use",
                            id="toolu_1",
                            name="Echo",
                            input={"message": "anthropic"},
                        )
                    ]
                ),
                SimpleNamespace(
                    content=[
                        SimpleNamespace(type="text", text="Tool result accepted.")
                    ]
                ),
            ]
        )
        requests = []

        def create(**kwargs):
            requests.append({**kwargs, "messages": [dict(message) for message in kwargs["messages"]]})
            return next(responses)

        client = SimpleNamespace(messages=SimpleNamespace(create=create))
        checkpoints = []
        result = ToolRegistry([EchoTool()]).run_anthropic_loop(
            client,
            "test-model",
            [{"role": "user", "content": "Use Echo"}],
            system_message="System",
            on_tool_result=checkpoints.append,
        )

        self.assertTrue(result.ok)
        self.assertEqual(result.output, "Tool result accepted.")
        tool_result = requests[1]["messages"][-1]["content"][0]
        self.assertEqual(tool_result["type"], "tool_result")
        self.assertEqual(tool_result["tool_use_id"], "toolu_1")
        self.assertEqual([item.output for item in checkpoints], ["anthropic"])


if __name__ == "__main__":
    unittest.main()
