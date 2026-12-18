import unittest
from types import SimpleNamespace
from unittest.mock import patch

import requests

from ai_scientist.tools.semantic_scholar import (
    SEARCH_MAX_ATTEMPTS,
    SEARCH_MAX_RETRY_DELAY_S,
    SemanticScholarSearchTool,
    search_for_papers,
)
from ai_scientist.tools.registry import ToolRegistry


def _response(status_code, payload=None, headers=None):
    response = requests.Response()
    response.status_code = status_code
    response.headers.update(headers or {})
    response.url = "https://api.semanticscholar.org/graph/v1/paper/search"
    response._content = (
        (payload or {"total": 0, "data": []})
        if isinstance(payload, bytes)
        else __import__("json").dumps(payload or {"total": 0, "data": []}).encode()
    )
    return response


class SemanticScholarRetryTest(unittest.TestCase):
    def test_transient_tls_failures_are_bounded(self):
        with patch(
            "ai_scientist.tools.semantic_scholar.requests.get",
            side_effect=requests.exceptions.SSLError("TLS handshake timed out"),
        ) as get, patch("ai_scientist.tools.semantic_scholar.time.sleep") as sleep:
            papers = search_for_papers("single-cell stability", result_limit=1)

        self.assertIsNone(papers)
        self.assertEqual(get.call_count, SEARCH_MAX_ATTEMPTS)
        self.assertEqual(sleep.call_count, SEARCH_MAX_ATTEMPTS - 1)
        self.assertEqual(get.call_args.kwargs["timeout"], (5, 15))

    def test_retry_after_is_capped_and_success_is_returned(self):
        responses = iter(
            [
                _response(429, {"message": "rate limit"}, {"Retry-After": "120"}),
                _response(
                    200,
                    {"total": 1, "data": [{"paperId": "paper-1"}]},
                ),
            ]
        )
        with patch(
            "ai_scientist.tools.semantic_scholar.requests.get",
            side_effect=lambda *args, **kwargs: next(responses),
        ), patch("ai_scientist.tools.semantic_scholar.time.sleep") as sleep:
            papers = search_for_papers("single-cell stability", result_limit=1)

        self.assertEqual(papers, [{"paperId": "paper-1"}])
        self.assertEqual(sleep.call_count, 1)
        self.assertLessEqual(sleep.call_args.args[0], SEARCH_MAX_RETRY_DELAY_S + 0.25)

    def test_authentication_errors_are_not_retried(self):
        with patch(
            "ai_scientist.tools.semantic_scholar.requests.get",
            return_value=_response(401, {"message": "invalid api key"}),
        ) as get, patch("ai_scientist.tools.semantic_scholar.time.sleep") as sleep:
            papers = search_for_papers("single-cell stability", result_limit=1)

        self.assertIsNone(papers)
        self.assertEqual(get.call_count, 1)
        sleep.assert_not_called()

    def test_strict_diagnostics_can_receive_original_error(self):
        with patch(
            "ai_scientist.tools.semantic_scholar.requests.get",
            return_value=_response(401, {"message": "invalid api key"}),
        ):
            with self.assertRaises(requests.exceptions.HTTPError):
                search_for_papers(
                    "single-cell stability",
                    result_limit=1,
                    raise_on_error=True,
                )

    def test_native_tool_failure_is_structured_and_does_not_escape_registry(self):
        registry = ToolRegistry([SemanticScholarSearchTool(max_results=1)])
        with patch(
            "ai_scientist.tools.semantic_scholar.requests.get",
            side_effect=requests.exceptions.SSLError("TLS handshake timed out"),
        ), patch("ai_scientist.tools.semantic_scholar.time.sleep"):
            result = registry.execute(
                "SearchSemanticScholar",
                {"query": "single-cell stability"},
            )

        self.assertFalse(result.ok)
        self.assertIn("SSLError", result.error)


if __name__ == "__main__":
    unittest.main()
