import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import requests

from ai_scientist.llm import get_batch_responses_from_llm
from ai_scientist.observability import record_experiment, record_llm_call, start_archive
from ai_scientist.tools.base_tool import BaseTool
from ai_scientist.tools.registry import ToolRegistry
from ai_scientist.tools.semantic_scholar import search_for_papers


class EchoTool(BaseTool):
    telemetry_kind = "literature_search"

    def __init__(self):
        super().__init__("ArchiveEcho", "Return a message.", [{"name": "message", "type": "str", "description": "Message."}])

    def use_tool(self, message):
        return {"message": message, "executed": True}


class KnowledgeEchoTool(BaseTool):
    telemetry_kind = "knowledge_search"

    def __init__(self):
        super().__init__(
            "ArchiveKnowledgeEcho",
            "Return a knowledge message.",
            [{"name": "message", "type": "str", "description": "Message."}],
        )

    def use_tool(self, message):
        return {"message": message, "executed": True}


class RunArchiveTest(unittest.TestCase):
    def test_failed_semantic_scholar_search_is_archived_and_fails_open(self):
        with tempfile.TemporaryDirectory() as tmp:
            archive_path = Path(tmp) / "semantic_scholar_failure_archive"
            archive = start_archive("test_semantic_scholar_failure", archive_path)
            try:
                with patch(
                    "ai_scientist.tools.semantic_scholar.requests.get",
                    side_effect=requests.exceptions.SSLError("TLS failed"),
                ), patch("ai_scientist.tools.semantic_scholar.time.sleep"):
                    papers = search_for_papers("single-cell SLE", result_limit=5)
                self.assertIsNone(papers)
            finally:
                archive.close()

            events = [
                json.loads(line)
                for line in (archive_path / "events.jsonl")
                .read_text(encoding="utf-8")
                .splitlines()
            ]
            summary = json.loads(
                (archive_path / "summary.json").read_text(encoding="utf-8")
            )
            requests_events = [
                event
                for event in events
                if event["event_type"] == "network_request"
            ]
            logical_events = [
                event
                for event in events
                if event["event_type"] == "tool_call"
                and event["payload"].get("tool_name") == "SearchSemanticScholar"
            ]
            self.assertEqual(len(requests_events), 4)
            self.assertTrue(all(not event["payload"]["ok"] for event in requests_events))
            self.assertEqual(len(logical_events), 1)
            self.assertFalse(logical_events[0]["payload"]["ok"])
            self.assertEqual(summary["counts"]["literature_searches"], 1)
            self.assertEqual(summary["counts"]["literature_http_failures"], 4)
            self.assertEqual(
                summary["counts"]["literature_retrieval_degradations"], 1
            )
            self.assertEqual(
                summary["quality_status"]["literature_retrieval"], "degraded"
            )

    def test_standalone_semantic_scholar_search_records_logical_and_http_counts(self):
        response = SimpleNamespace(
            status_code=200,
            text='{"total": 1, "data": [{"paperId": "paper-1"}]}',
            raise_for_status=lambda: None,
            json=lambda: {"total": 1, "data": [{"paperId": "paper-1"}]},
        )
        with tempfile.TemporaryDirectory() as tmp:
            archive_path = Path(tmp) / "semantic_scholar_archive"
            archive = start_archive("test_semantic_scholar", archive_path)
            try:
                with patch(
                    "ai_scientist.tools.semantic_scholar.requests.get",
                    return_value=response,
                ), patch("ai_scientist.tools.semantic_scholar.time.sleep"):
                    papers = search_for_papers("single-cell SLE", result_limit=5)
                self.assertEqual(papers, [{"paperId": "paper-1"}])
            finally:
                archive.close()

            events = [
                json.loads(line)
                for line in (archive_path / "events.jsonl")
                .read_text(encoding="utf-8")
                .splitlines()
            ]
            summary = json.loads(
                (archive_path / "summary.json").read_text(encoding="utf-8")
            )
            requests = [
                event
                for event in events
                if event["event_type"] == "network_request"
            ]
            self.assertEqual(len(requests), 1)
            self.assertEqual(requests[0]["payload"]["status_code"], 200)
            self.assertEqual(summary["counts"]["tool_calls"], 1)
            self.assertEqual(summary["counts"]["literature_searches"], 1)
            self.assertEqual(summary["counts"]["literature_http_requests"], 1)
            self.assertEqual(summary["counts"]["literature_http_successes"], 1)
            self.assertEqual(summary["counts"]["literature_http_failures"], 0)

    def test_batch_llm_call_records_provider_usage_once(self):
        response = SimpleNamespace(
            model="claude-sonnet-5",
            usage=SimpleNamespace(
                prompt_tokens=23,
                completion_tokens=9,
                total_tokens=32,
                completion_tokens_details=None,
                prompt_tokens_details=None,
            ),
            choices=[
                SimpleNamespace(message=SimpleNamespace(content="first")),
                SimpleNamespace(message=SimpleNamespace(content="second")),
            ],
        )
        client = SimpleNamespace(
            chat=SimpleNamespace(
                completions=SimpleNamespace(create=lambda **kwargs: response)
            )
        )
        with tempfile.TemporaryDirectory() as tmp:
            archive_path = Path(tmp) / "batch_archive"
            archive = start_archive("test_batch", archive_path)
            try:
                content, histories = get_batch_responses_from_llm(
                    prompt="raw batch prompt",
                    client=client,
                    model="claude-sonnet-5",
                    system_message="raw batch system",
                    n_responses=2,
                )
                self.assertEqual(content, ["first", "second"])
                self.assertEqual(len(histories), 2)
            finally:
                archive.close()

            summary = json.loads(
                (archive_path / "summary.json").read_text(encoding="utf-8")
            )
            self.assertEqual(summary["counts"]["llm_calls"], 1)
            self.assertEqual(summary["tokens"]["prompt_tokens"], 23)
            self.assertEqual(summary["tokens"]["completion_tokens"], 9)
            self.assertEqual(summary["tokens"]["total_tokens"], 32)

    def test_events_and_summary_keep_raw_review_data(self):
        with tempfile.TemporaryDirectory() as tmp:
            archive_path = Path(tmp) / "archive"
            archive = start_archive("test", archive_path, {"case": "raw-data"})
            try:
                record_llm_call(
                    model="test-model",
                    provider="test",
                    request={"prompt": "raw request"},
                    response={"content": "raw response"},
                    usage={"prompt_tokens": 11, "completion_tokens": 7, "total_tokens": 18},
                    duration_s=0.25,
                )
                registry = ToolRegistry([EchoTool(), KnowledgeEchoTool()])
                result = registry.execute("ArchiveEcho", {"message": "actual"})
                self.assertTrue(result.ok)
                knowledge_result = registry.execute(
                    "ArchiveKnowledgeEcho", {"message": "actual knowledge"}
                )
                self.assertTrue(knowledge_result.ok)
                record_experiment(
                    label="experiment",
                    code="print('actual execution')",
                    result={"term_out": ["actual execution"], "exc_type": None},
                    duration_s=0.5,
                    working_dir=tmp,
                    timeout=60,
                )
            finally:
                archive.close()

            events = [json.loads(line) for line in (archive_path / "events.jsonl").read_text(encoding="utf-8").splitlines()]
            manifest = json.loads(
                (archive_path / "manifest.json").read_text(encoding="utf-8")
            )
            summary = json.loads((archive_path / "summary.json").read_text(encoding="utf-8"))
            self.assertIn("gpus", manifest["system"])
            repo = manifest["repository"]
            if repo["detected"]:
                self.assertIsInstance(repo["dirty"], bool)
            else:
                self.assertEqual(repo, {"detected": False})
            self.assertIn("jsonschema", {name.lower() for name in manifest["packages"]})
            self.assertTrue(any(event["event_type"] == "llm_call" for event in events))
            self.assertTrue(any(event["event_type"] == "tool_call" for event in events))
            self.assertTrue(any(event["event_type"] == "experiment_run" for event in events))
            experiment_event = next(
                event for event in events if event["event_type"] == "experiment_run"
            )
            resources = experiment_event["payload"]["compute_resources"]
            self.assertEqual(resources["gpu_policy"], "prefer_when_supported")
            self.assertEqual(resources["max_gpus"], "2")
            self.assertIn("cuda_visible_devices", resources)
            self.assertEqual(summary["counts"]["tool_calls"], 2)
            self.assertEqual(summary["counts"]["literature_searches"], 1)
            self.assertEqual(summary["counts"]["knowledge_searches"], 1)
            self.assertEqual(summary["counts"]["experiment_runs"], 1)
            self.assertEqual(summary["tokens"]["total_tokens"], 18)
            self.assertEqual(summary["tools"]["ArchiveEcho"]["successes"], 1)


if __name__ == "__main__":
    unittest.main()
