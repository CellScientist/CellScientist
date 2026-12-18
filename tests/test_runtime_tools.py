import tempfile
import unittest
import json
import os
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from ai_scientist.tools.base_tool import BaseTool
from ai_scientist.tools.registry import ToolRegistry
from ai_scientist.tools.runtime import (
    _configured_required_native_tool_calls,
    _register_native_tool_artifacts,
    generate_plan_and_code_with_tools,
    register_cached_native_artifacts,
)


class KnowledgeTool(BaseTool):
    def __init__(self):
        super().__init__(
            "SearchScientificKnowledge",
            "Return local scientific evidence.",
            [{"name": "query", "type": "str", "description": "Research query."}],
        )

    def use_tool(self, query: str):
        return {"query": query, "evidence": "patient-level inference"}


class NativeEvidenceTool(BaseTool):
    def __init__(self, name):
        super().__init__(
            name,
            f"Execute {name}.",
            [{"name": "input_path", "type": "str", "description": "Input path."}],
        )

    def use_tool(self, input_path: str):
        return {"path": input_path, "implementation": self.name}


class RuntimeToolProtocolTest(unittest.TestCase):
    def test_native_plan_canonicalizes_producer_and_consumer_paths(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "source.h5ad"
            source.write_bytes(b"source")
            artifact_dir = root / "artifacts"
            plan = [
                {
                    "tool_name": "ScanpyQC",
                    "arguments": {
                        "input_path": str(source),
                        "output_path": "{native_artifact_dir}/lupus_qc_main.h5ad",
                    },
                },
                {
                    "tool_name": "ScanpyDifferentialExpression",
                    "arguments": {
                        "input_path": "{native_artifact_dir}/lupus_qc_main.h5ad",
                        "output_path": "{native_artifact_dir}/de_celllevel.json",
                    },
                },
            ]
            with mock.patch.dict(
                os.environ,
                {"AI_SCIENTIST_REQUIRED_NATIVE_TOOL_CALLS": json.dumps(plan)},
                clear=False,
            ):
                normalized = _configured_required_native_tool_calls(
                    ("ScanpyQC", "ScanpyDifferentialExpression"), artifact_dir
                )

            expected_qc = str((artifact_dir / "scanpy_qc.h5ad").resolve())
            expected_de = str(
                (artifact_dir / "scanpy_differential_expression.json").resolve()
            )
            self.assertEqual(normalized["ScanpyQC"]["output_path"], expected_qc)
            self.assertEqual(
                normalized["ScanpyDifferentialExpression"]["input_path"],
                expected_qc,
            )
            self.assertEqual(
                normalized["ScanpyDifferentialExpression"]["output_path"],
                expected_de,
            )

    def test_native_plan_rejects_unproduced_artifact_input(self):
        with tempfile.TemporaryDirectory() as tmp:
            artifact_dir = Path(tmp) / "artifacts"
            plan = [
                {
                    "tool_name": "ScanpyDifferentialExpression",
                    "arguments": {
                        "input_path": "{native_artifact_dir}/missing_qc.h5ad",
                        "output_path": "{native_artifact_dir}/de.json",
                    },
                }
            ]
            with mock.patch.dict(
                os.environ,
                {"AI_SCIENTIST_REQUIRED_NATIVE_TOOL_CALLS": json.dumps(plan)},
                clear=False,
            ):
                with self.assertRaisesRegex(ValueError, "unavailable artifact input"):
                    _configured_required_native_tool_calls(
                        ("ScanpyDifferentialExpression",), artifact_dir
                    )

    def test_native_de_json_is_registered_for_unified_loading(self):
        from ai_scientist.analysis_runtime import (
            initialize_artifact_catalog,
            read_artifact_catalog,
        )

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            output = root / "scanpy_differential_expression.json"
            output.write_text('{"rows": []}', encoding="utf-8")
            catalog = initialize_artifact_catalog(root / "artifact_catalog.json")
            result = SimpleNamespace(
                ok=True,
                tool_name="ScanpyDifferentialExpression",
                output={"output_path": str(output)},
                execution_id="de-call",
            )
            with mock.patch.dict(
                os.environ,
                {"AI_SCIENTIST_ARTIFACT_CATALOG": str(catalog)},
                clear=False,
            ):
                _register_native_tool_artifacts(root / "receipt.json", [result])
            record = read_artifact_catalog(catalog)["artifacts"][
                "scanpy_differential_expression"
            ]
            self.assertEqual(record["format"], "json")
            self.assertEqual(record["path"], str(output.resolve()))

    def test_later_stage_ignores_inherited_stage_one_call_plan(self):
        inherited = [
            {
                "tool_name": "InspectAnnData",
                "arguments": {"input_path": "/data/input.h5ad"},
            }
        ]
        with tempfile.TemporaryDirectory() as tmp, mock.patch.dict(
            os.environ,
            {"AI_SCIENTIST_REQUIRED_NATIVE_TOOL_CALLS": json.dumps(inherited)},
            clear=False,
        ):
            self.assertEqual(
                _configured_required_native_tool_calls((), Path(tmp)), {}
            )

    def test_cached_native_artifacts_are_reconciled_into_stage_catalog(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            output_dir = root / "required_native_tool_artifacts"
            output_dir.mkdir()
            for name in ("lupus_qc.h5ad", "lupus_scanpy_preprocessed.h5ad", "lupus_scvi.h5ad"):
                (output_dir / name).write_bytes(b"measured placeholder")
            catalog = root / "artifact_catalog.json"
            from ai_scientist.analysis_runtime import initialize_artifact_catalog, read_artifact_catalog

            initialize_artifact_catalog(catalog)
            register_cached_native_artifacts(catalog, cache_dir=root)
            artifacts = read_artifact_catalog(catalog)["artifacts"]
            self.assertEqual(
                {"scanpy_qc", "scanpy_preprocessed", "scvi_integrated"},
                set(artifacts),
            )
            receipt = json.loads(
                (root / "required_native_tool_receipt.json").read_text(encoding="utf-8")
            )
            self.assertEqual(
                {"ScanpyQC", "ScanpyPreprocess", "ScVIIntegration"},
                set(receipt["executions"]),
            )

    def test_canonical_cache_names_do_not_make_scanpy_preprocess_ambiguous(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            output_dir = root / "required_native_tool_artifacts"
            output_dir.mkdir()
            (output_dir / "scanpy_qc.h5ad").write_bytes(b"qc")
            (output_dir / "scanpy_preprocessed.h5ad").write_bytes(b"preprocessed")
            receipt_path = root / "required_native_tool_receipt.json"
            receipt_path.write_text(
                json.dumps(
                    {
                        "schema_version": 1,
                        "execution_mode": "provider_native_tools",
                        "required_tools": ["InspectAnnData"],
                        "executions": {
                            "InspectAnnData": {
                                "tool_name": "InspectAnnData",
                                "ok": True,
                                "output": {"n_obs": 10},
                            }
                        },
                    }
                ),
                encoding="utf-8",
            )
            from ai_scientist.analysis_runtime import initialize_artifact_catalog, read_artifact_catalog

            catalog = initialize_artifact_catalog(root / "artifact_catalog.json")
            register_cached_native_artifacts(catalog, cache_dir=root)

            artifacts = read_artifact_catalog(catalog)["artifacts"]
            self.assertEqual(
                {"scanpy_qc", "scanpy_preprocessed"},
                set(artifacts),
            )
            receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
            self.assertEqual(
                {"InspectAnnData", "ScanpyQC", "ScanpyPreprocess"},
                set(receipt["executions"]),
            )

    def test_experiment_codegen_offers_knowledge_tool_without_making_it_a_gate(self):
        responses = iter(
            [
                SimpleNamespace(
                    choices=[
                        SimpleNamespace(
                            message=SimpleNamespace(
                                content="Plan: analyze donors.\n```python\nprint('ok')\n```",
                                tool_calls=None,
                                function_call=None,
                            )
                        )
                    ],
                    usage=SimpleNamespace(prompt_tokens=4, completion_tokens=3),
                )
            ]
        )
        requests = []

        def create(**kwargs):
            requests.append(
                {**kwargs, "messages": [dict(message) for message in kwargs["messages"]]}
            )
            return next(responses)

        client = SimpleNamespace(
            chat=SimpleNamespace(completions=SimpleNamespace(create=create))
        )
        with tempfile.TemporaryDirectory() as tmp:
            cfg = SimpleNamespace(
                workspace_dir=Path(tmp) / "workspace",
                log_dir=Path(tmp) / "logs",
                agent=SimpleNamespace(
                    code=SimpleNamespace(
                        model="test-model", temp=0.0, max_tokens=321
                    )
                ),
            )
            with mock.patch(
                "ai_scientist.tools.runtime.get_ai_client", return_value=client
            ):
                with mock.patch.dict(
                    os.environ,
                    {"AI_SCIENTIST_NATIVE_TOOL_ARTIFACT_DIR": "prior-value"},
                    clear=False,
                ):
                    output = generate_plan_and_code_with_tools(
                        {"Task": "Analyze real cells."},
                        cfg=cfg,
                        registry=ToolRegistry([KnowledgeTool()]),
                    )
                    self.assertEqual(
                        os.environ["AI_SCIENTIST_NATIVE_TOOL_ARTIFACT_DIR"],
                        "prior-value",
                    )

        self.assertIn("```python", output)
        self.assertEqual(requests[0]["tool_choice"], "auto")
        self.assertEqual(
            requests[0]["tools"][0]["function"]["name"],
            "SearchScientificKnowledge",
        )
        self.assertEqual(requests[0]["max_tokens"], 321)

    def test_reporting_codegen_ignores_inherited_native_tool_requirement(self):
        response = SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(
                        content="Plot plan.\n```python\nprint('plot')\n```",
                        tool_calls=None,
                        function_call=None,
                    )
                )
            ],
            usage=SimpleNamespace(prompt_tokens=2, completion_tokens=2),
        )
        requests = []

        def create(**kwargs):
            requests.append(kwargs)
            return response

        client = SimpleNamespace(
            chat=SimpleNamespace(completions=SimpleNamespace(create=create))
        )
        with tempfile.TemporaryDirectory() as tmp:
            cfg = SimpleNamespace(
                workspace_dir=Path(tmp) / "workspace",
                log_dir=Path(tmp) / "logs",
                agent=SimpleNamespace(
                    code=SimpleNamespace(
                        model="test-model", temp=0.0, max_tokens=321
                    )
                ),
            )
            with mock.patch(
                "ai_scientist.tools.runtime.get_ai_client", return_value=client
            ), mock.patch.dict(
                os.environ,
                {
                    "AI_SCIENTIST_REQUIRED_NATIVE_TOOLS": "InspectAnnData",
                    "AI_SCIENTIST_REQUIRED_NATIVE_TOOL_CALLS": "",
                    "AI_SCIENTIST_STAGE_NAME": "",
                },
                clear=False,
            ):
                output = generate_plan_and_code_with_tools(
                    {"Task": "Render saved real-data artifacts."},
                    cfg=cfg,
                    registry=ToolRegistry([KnowledgeTool()]),
                    require_native_tools=False,
                )

        self.assertIn("```python", output)
        self.assertEqual(requests[0]["tool_choice"], "auto")

    def test_stage_one_forces_declared_native_tools_once_in_order(self):
        required = ["InspectAnnData", "ScanpyPreprocess", "ScVIIntegration"]
        response_names = [*required]
        responses = []
        for index, name in enumerate(response_names):
            arguments = '{"input_path":"/tmp/measured.h5ad"}'
            responses.append(
                SimpleNamespace(
                    choices=[
                        SimpleNamespace(
                            message=SimpleNamespace(
                                content=None,
                                tool_calls=[
                                    SimpleNamespace(
                                        id=f"call_{index}",
                                        type="function",
                                        function=SimpleNamespace(
                                            name=name, arguments=arguments
                                        ),
                                    )
                                ],
                                function_call=None,
                            )
                        )
                    ],
                    usage=SimpleNamespace(prompt_tokens=1, completion_tokens=1),
                )
            )
        responses.append(
            SimpleNamespace(
                choices=[
                    SimpleNamespace(
                        message=SimpleNamespace(
                            content="Plan.\n```python\nprint('ok')\n```",
                            tool_calls=None,
                            function_call=None,
                        )
                    )
                ],
                usage=SimpleNamespace(prompt_tokens=1, completion_tokens=1),
            )
        )
        responses = iter(responses)
        requests = []

        def create(**kwargs):
            requests.append(kwargs)
            return next(responses)

        client = SimpleNamespace(
            chat=SimpleNamespace(completions=SimpleNamespace(create=create))
        )
        registry = ToolRegistry(
            [KnowledgeTool(), *(NativeEvidenceTool(name) for name in required)]
        )
        with tempfile.TemporaryDirectory() as tmp:
            cfg = SimpleNamespace(
                workspace_dir=Path(tmp) / "workspace",
                log_dir=Path(tmp) / "logs",
                agent=SimpleNamespace(
                    code=SimpleNamespace(model="test-model", temp=0.0, max_tokens=321)
                ),
            )
            environment = {
                "AI_SCIENTIST_REQUIRED_NATIVE_TOOLS": ",".join(required),
                "AI_SCIENTIST_STAGE_NAME": "1_experimental_analysis_1_preliminary",
            }
            with mock.patch.dict(os.environ, environment, clear=False), mock.patch(
                "ai_scientist.tools.runtime.get_ai_client", return_value=client
            ):
                evidence = {}
                output = generate_plan_and_code_with_tools(
                    {"Task": "Compare representations."},
                    cfg=cfg,
                    registry=registry,
                    generation_evidence=evidence,
                )

            receipt = json.loads(
                (Path(tmp) / "logs" / "required_native_tool_receipt.json").read_text()
            )

        self.assertIn("```python", output)
        self.assertEqual([r["execution_receipt"]["tool_name"] for r in evidence["tool_results"]], list(required))
        tool_messages = [m["content"] for m in requests[-1]["messages"] if m.get("role") == "tool"]
        for record, message in zip(evidence["tool_results"], tool_messages):
            self.assertEqual(record["output"], json.loads(message)["output"])
        self.assertIn("experiment implementation agent", evidence["runtime_instructions"])
        forced = [
            request["tool_choice"]["function"]["name"] for request in requests[:3]
        ]
        self.assertEqual(forced, response_names)
        self.assertEqual(set(receipt["executions"]), set(required))
        self.assertIn("scanpy_preprocessed", requests[0]["messages"][0]["content"])
        self.assertIn("pre-tool snapshot", requests[0]["messages"][0]["content"])

    def test_stage_one_executes_frozen_call_plan_despite_empty_model_arguments(self):
        required = ["InspectAnnData", "ScanpyPreprocess", "ScVIIntegration"]
        responses = []
        for index, name in enumerate(required):
            responses.append(
                SimpleNamespace(
                    choices=[
                        SimpleNamespace(
                            message=SimpleNamespace(
                                content=None,
                                tool_calls=[
                                    SimpleNamespace(
                                        id=f"call_{index}",
                                        type="function",
                                        function=SimpleNamespace(name=name, arguments="{}"),
                                    )
                                ],
                                function_call=None,
                            )
                        )
                    ],
                    usage=SimpleNamespace(prompt_tokens=1, completion_tokens=1),
                )
            )
        responses.append(
            SimpleNamespace(
                choices=[
                    SimpleNamespace(
                        message=SimpleNamespace(
                            content="Plan.\n```python\nprint('ok')\n```",
                            tool_calls=None,
                            function_call=None,
                        )
                    )
                ],
                usage=SimpleNamespace(prompt_tokens=1, completion_tokens=1),
            )
        )
        responses = iter(responses)
        client = SimpleNamespace(
            chat=SimpleNamespace(
                completions=SimpleNamespace(create=lambda **kwargs: next(responses))
            )
        )
        registry = ToolRegistry(
            [KnowledgeTool(), *(NativeEvidenceTool(name) for name in required)]
        )

        with tempfile.TemporaryDirectory() as tmp:
            cfg = SimpleNamespace(
                workspace_dir=Path(tmp) / "workspace",
                log_dir=Path(tmp) / "logs",
                agent=SimpleNamespace(
                    code=SimpleNamespace(model="test-model", temp=0.0, max_tokens=321)
                ),
            )
            plan = [
                {
                    "tool_name": name,
                    "arguments": {"input_path": f"/frozen/{index}.h5ad"},
                }
                for index, name in enumerate(required)
            ]
            environment = {
                "AI_SCIENTIST_REQUIRED_NATIVE_TOOLS": ",".join(required),
                "AI_SCIENTIST_REQUIRED_NATIVE_TOOL_CALLS": json.dumps(plan),
                "AI_SCIENTIST_STAGE_NAME": "1_experimental_analysis_1_preliminary",
            }
            with mock.patch.dict(os.environ, environment, clear=False), mock.patch(
                "ai_scientist.tools.runtime.get_ai_client", return_value=client
            ):
                output = generate_plan_and_code_with_tools(
                    {"Task": "Compare representations."},
                    cfg=cfg,
                    registry=registry,
                )
            receipt = json.loads(
                (Path(tmp) / "logs" / "required_native_tool_receipt.json").read_text()
            )

        self.assertIn("```python", output)
        for index, name in enumerate(required):
            execution = receipt["executions"][name]
            self.assertEqual(execution["argument_source"], "research_contract")
            self.assertEqual(execution["model_arguments"], "{}")
            self.assertEqual(
                execution["effective_arguments"],
                {"input_path": f"/frozen/{index}.h5ad"},
            )


if __name__ == "__main__":
    unittest.main()
