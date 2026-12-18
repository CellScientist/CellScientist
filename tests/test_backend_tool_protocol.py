import unittest
from types import SimpleNamespace
from unittest import mock

import openai

from ai_scientist.treesearch.backend import backend_anthropic, backend_openai
from ai_scientist.treesearch.backend.utils import (
    FunctionSpec,
    LLMProtocolError,
    normalize_json_schema_value,
)


def _completion(tool_arguments=None, tool_name="ReturnResult"):
    calls = None
    content = "ordinary text"
    if tool_arguments is not None:
        calls = [
            SimpleNamespace(
                function=SimpleNamespace(
                    name=tool_name, arguments=tool_arguments
                )
            )
        ]
        content = None
    return SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(content=content, tool_calls=calls)
            )
        ],
        usage=SimpleNamespace(prompt_tokens=10, completion_tokens=5),
        system_fingerprint="test",
        model="test-model",
        created=1,
    )


class BackendToolProtocolTest(unittest.TestCase):
    def setUp(self):
        self.spec = FunctionSpec(
            name="ReturnResult",
            description="Return a structured result.",
            json_schema={
                "type": "object",
                "properties": {"value": {"type": "integer"}},
                "required": ["value"],
            },
        )

    def test_protocol_retry_recovers_without_scientific_failure(self):
        responses = iter([_completion(), _completion('{"value": 7}')])
        requests = []

        def create(**kwargs):
            requests.append(kwargs)
            return next(responses)

        client = SimpleNamespace(
            chat=SimpleNamespace(
                completions=SimpleNamespace(create=create)
            )
        )
        with mock.patch.object(backend_openai, "get_ai_client", return_value=client), mock.patch.object(
            backend_openai, "record_llm_call"
        ) as record:
            output, _, prompt_tokens, completion_tokens, _ = backend_openai.query(
                "system",
                "user",
                func_spec=self.spec,
                model="test-model",
            )

        self.assertEqual(output, {"value": 7})
        self.assertEqual(record.call_count, 2)
        self.assertEqual(prompt_tokens, 20)
        self.assertEqual(completion_tokens, 10)
        self.assertGreater(len(requests[1]["messages"]), len(requests[0]["messages"]))
        self.assertIn("violated its JSON Schema", requests[1]["messages"][-1]["content"])

    def test_named_tool_choice_bad_request_falls_back_to_required(self):
        requests = []

        def create(**kwargs):
            requests.append(kwargs)
            if len(requests) == 1:
                response = mock.Mock(status_code=400, headers={})
                response.request = mock.Mock()
                raise openai.BadRequestError(
                    "invalid request", response=response, body={}
                )
            return _completion('{"value": 7}')

        client = SimpleNamespace(
            chat=SimpleNamespace(completions=SimpleNamespace(create=create))
        )
        with mock.patch.object(
            backend_openai, "get_ai_client", return_value=client
        ), mock.patch.object(backend_openai, "record_llm_call"):
            output, _, _, _, _ = backend_openai.query(
                "system", "user", func_spec=self.spec, model="test-model"
            )

        self.assertEqual(output, {"value": 7})
        self.assertIsInstance(requests[0]["tool_choice"], dict)
        self.assertEqual(requests[1]["tool_choice"], "required")

    def test_protocol_retry_reports_exact_schema_path(self):
        responses = iter(
            [_completion('{"value": "seven"}'), _completion('{"value": 7}')]
        )
        requests = []

        def create(**kwargs):
            requests.append(kwargs)
            return next(responses)

        client = SimpleNamespace(
            chat=SimpleNamespace(completions=SimpleNamespace(create=create))
        )
        with mock.patch.object(
            backend_openai, "get_ai_client", return_value=client
        ), mock.patch.object(backend_openai, "record_llm_call"):
            output, _, _, _, _ = backend_openai.query(
                "system", "user", func_spec=self.spec, model="test-model"
            )

        self.assertEqual(output, {"value": 7})
        self.assertIn("field value", requests[1]["messages"][-1]["content"])
        self.assertIn("is not of type 'integer'", requests[1]["messages"][-1]["content"])

    def test_protocol_retry_fails_closed_after_three_attempts(self):
        client = SimpleNamespace(
            chat=SimpleNamespace(
                completions=SimpleNamespace(create=lambda **kwargs: _completion())
            )
        )
        with mock.patch.object(backend_openai, "get_ai_client", return_value=client), mock.patch.object(
            backend_openai, "record_llm_call"
        ):
            with self.assertRaises(LLMProtocolError):
                backend_openai.query(
                    "system",
                    "user",
                    func_spec=self.spec,
                    model="test-model",
                )

    def test_schema_array_singleton_is_coerced_before_strict_validation(self):
        schema = {
            "type": "object",
            "properties": {
                "issues": {"type": "array", "items": {"type": "string"}},
                "nested": {
                    "type": "object",
                    "properties": {
                        "evidence": {
                            "type": "array",
                            "items": {"type": "string"},
                        }
                    },
                },
            },
            "required": ["issues", "nested"],
        }

        output = normalize_json_schema_value(
            {"issues": "one issue", "nested": {"evidence": "one fact"}},
            schema,
        )

        self.assertEqual(output["issues"], ["one issue"])
        self.assertEqual(output["nested"]["evidence"], ["one fact"])

    def test_double_encoded_object_is_decoded_without_field_specific_rules(self):
        schema = {
            "type": "object",
            "properties": {
                "review": {
                    "type": "object",
                    "properties": {"status": {"type": "string"}},
                    "required": ["status"],
                }
            },
            "required": ["review"],
        }
        spec = FunctionSpec("ReturnNested", schema, "Return nested JSON.")

        output = spec.parse_and_validate({"review": '{"status": "pass"}'})

        self.assertEqual(output, {"review": {"status": "pass"}})

    def test_non_json_object_string_is_not_guessed(self):
        schema = {
            "type": "object",
            "properties": {"review": {"type": "object"}},
            "required": ["review"],
        }
        spec = FunctionSpec("ReturnNested", schema, "Return nested JSON.")

        with self.assertRaisesRegex(Exception, "is not of type 'object'"):
            spec.parse_and_validate({"review": '<parameter name="status">pass'})

    def test_openai_protocol_accepts_array_singleton_tool_output(self):
        spec = FunctionSpec(
            name="ReturnArrayResult",
            description="Return an array-valued result.",
            json_schema={
                "type": "object",
                "properties": {
                    "issues": {"type": "array", "items": {"type": "string"}}
                },
                "required": ["issues"],
            },
        )
        client = SimpleNamespace(
            chat=SimpleNamespace(
                completions=SimpleNamespace(
                    create=lambda **kwargs: _completion(
                        '{"issues": "one issue"}', tool_name="ReturnArrayResult"
                    )
                )
            )
        )
        with mock.patch.object(backend_openai, "get_ai_client", return_value=client), mock.patch.object(
            backend_openai, "record_llm_call"
        ) as record:
            output, _, _, _, _ = backend_openai.query(
                "system", "user", func_spec=spec, model="test-model"
            )

        self.assertEqual(output, {"issues": ["one issue"]})
        self.assertEqual(record.call_count, 1)

    def test_anthropic_protocol_retry_returns_validated_tool_input(self):
        invalid = SimpleNamespace(
            content=[SimpleNamespace(type="text", text="ordinary text")],
            usage=SimpleNamespace(input_tokens=4, output_tokens=2),
            stop_reason="end_turn",
            model="test-claude",
        )
        valid = SimpleNamespace(
            content=[
                SimpleNamespace(
                    type="tool_use",
                    id="toolu_1",
                    name="ReturnResult",
                    input={"value": 9},
                )
            ],
            usage=SimpleNamespace(input_tokens=5, output_tokens=3),
            stop_reason="tool_use",
            model="test-claude",
        )
        responses = iter([invalid, valid])
        client = SimpleNamespace(
            messages=SimpleNamespace(create=lambda **kwargs: next(responses))
        )
        with mock.patch.object(
            backend_anthropic, "get_ai_client", return_value=client
        ), mock.patch.object(backend_anthropic, "record_llm_call") as record:
            output, _, input_tokens, output_tokens, _ = backend_anthropic.query(
                "system",
                "user",
                func_spec=self.spec,
                model="test-claude",
            )

        self.assertEqual(output, {"value": 9})
        self.assertEqual(record.call_count, 2)
        self.assertEqual(input_tokens, 9)
        self.assertEqual(output_tokens, 5)

    def test_anthropic_protocol_fails_closed_after_three_text_responses(self):
        response = SimpleNamespace(
            content=[SimpleNamespace(type="text", text="ordinary text")],
            usage=SimpleNamespace(input_tokens=1, output_tokens=1),
            stop_reason="end_turn",
            model="test-claude",
        )
        client = SimpleNamespace(
            messages=SimpleNamespace(create=lambda **kwargs: response)
        )
        with mock.patch.object(
            backend_anthropic, "get_ai_client", return_value=client
        ), mock.patch.object(backend_anthropic, "record_llm_call"):
            with self.assertRaises(LLMProtocolError):
                backend_anthropic.query(
                    "system",
                    "user",
                    func_spec=self.spec,
                    model="test-claude",
                )


if __name__ == "__main__":
    unittest.main()
