import unittest
from unittest.mock import patch

import requests

from ai_scientist.perform_icbinb_writeup import get_citation_addition


class CitationDegradationTest(unittest.TestCase):
    def test_semantic_scholar_failure_stops_enrichment_not_writeup(self):
        query_response = (
            'RESPONSE:\n```json\n'
            '{"Description": "needed background", "Query": "single-cell NSCLC"}'
            '\n```'
        )
        with patch(
            "ai_scientist.perform_icbinb_writeup.get_response_from_llm",
            return_value=(query_response, []),
        ), patch(
            "ai_scientist.perform_icbinb_writeup.search_for_papers",
            side_effect=requests.exceptions.SSLError("TLS failed"),
        ):
            addition, done = get_citation_addition(
                client=object(),
                model="test-model",
                context=("experiment report", "existing citations"),
                current_round=0,
                total_rounds=20,
                idea_text="test idea",
            )

        self.assertIsNone(addition)
        self.assertTrue(done)


if __name__ == "__main__":
    unittest.main()
