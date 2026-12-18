import os
import requests
import random
import time
import warnings
from typing import Dict, List, Optional, Union

from ai_scientist.tools.base_tool import BaseTool


SEARCH_ENDPOINT = "https://api.semanticscholar.org/graph/v1/paper/search"

# Semantic Scholar is fronted by several edge addresses.  A transient TLS
# failure on one edge, or a 429 response from another, must not leave an
# autonomous run in an unbounded retry loop.  Keep each request bounded and
# let the caller decide whether a failed literature lookup is recoverable.
SEARCH_TIMEOUT = (5, 15)
SEARCH_MAX_ATTEMPTS = 4
SEARCH_MAX_RETRY_DELAY_S = 8.0
RETRYABLE_STATUS_CODES = frozenset({429, 500, 502, 503, 504})


def _active_archive():
    try:
        from ai_scientist.observability import get_active_archive

        return get_active_archive()
    except Exception:
        return None


def _record_network_request(
    *,
    query: str,
    result_limit: int,
    fields: str,
    response: Optional[requests.Response],
    error: Optional[Exception],
    duration_s: float,
) -> None:
    archive = _active_archive()
    if archive is None:
        return
    try:
        archive.record(
            "network_request",
            {
                "service": "semantic_scholar",
                "endpoint": SEARCH_ENDPOINT,
                "method": "GET",
                "params": {
                    "query": query,
                    "limit": result_limit,
                    "fields": fields,
                },
                "status_code": getattr(response, "status_code", None),
                "response_text": getattr(response, "text", None),
                "ok": error is None,
                "error": (
                    None
                    if error is None
                    else f"{type(error).__name__}: {error}"
                ),
                "duration_s": duration_s,
            },
        )
    except Exception:
        # Telemetry must never make literature retrieval fail.
        pass


def _request_search_results(
    *,
    query: str,
    result_limit: int,
    fields: str,
    api_key: Optional[str],
) -> Dict:
    headers = {"X-API-KEY": api_key} if api_key else {}
    params = {"query": query, "limit": result_limit, "fields": fields}

    for attempt in range(1, SEARCH_MAX_ATTEMPTS + 1):
        started = time.perf_counter()
        response: Optional[requests.Response] = None
        error: Optional[Exception] = None
        try:
            response = requests.get(
                SEARCH_ENDPOINT,
                headers=headers,
                params=params,
                timeout=SEARCH_TIMEOUT,
            )
            print(f"Response Status Code: {response.status_code}")
            print(f"Response Content: {response.text[:500]}")
            response.raise_for_status()
            payload = response.json()
            _record_network_request(
                query=query,
                result_limit=result_limit,
                fields=fields,
                response=response,
                error=None,
                duration_s=time.perf_counter() - started,
            )
            return payload
        except requests.exceptions.RequestException as exc:
            error = exc
            status_code = getattr(response, "status_code", None)
            retryable = (
                isinstance(
                    exc,
                    (
                        requests.exceptions.Timeout,
                        requests.exceptions.ConnectionError,
                    ),
                )
                or status_code in RETRYABLE_STATUS_CODES
            )
            _record_network_request(
                query=query,
                result_limit=result_limit,
                fields=fields,
                response=response,
                error=error,
                duration_s=time.perf_counter() - started,
            )
            if not retryable or attempt >= SEARCH_MAX_ATTEMPTS:
                raise

            retry_after = None
            if status_code == 429 and response is not None:
                raw_retry_after = getattr(response, "headers", {}).get("Retry-After")
                try:
                    retry_after = float(raw_retry_after)
                except (TypeError, ValueError):
                    retry_after = None
            delay = retry_after if retry_after is not None else min(
                SEARCH_MAX_RETRY_DELAY_S,
                2.0 ** (attempt - 1),
            )
            delay = min(SEARCH_MAX_RETRY_DELAY_S, max(0.0, delay))
            # Small jitter prevents several workers from retrying in lockstep.
            delay += random.uniform(0.0, 0.25)
            print(
                f"Semantic Scholar transient failure on attempt {attempt}/"
                f"{SEARCH_MAX_ATTEMPTS}; retrying in {delay:.2f}s"
            )
            time.sleep(delay)
        except (ValueError, TypeError) as exc:
            # A successful HTTP response with malformed JSON is not a network
            # transient.  Return the error immediately to the tool protocol.
            _record_network_request(
                query=query,
                result_limit=result_limit,
                fields=fields,
                response=response,
                error=exc,
                duration_s=time.perf_counter() - started,
            )
            raise


def _record_standalone_search(
    *,
    query: str,
    result_limit: int,
    papers: Optional[List[Dict]],
    error: Optional[Exception],
    duration_s: float,
) -> None:
    archive = _active_archive()
    if archive is None:
        return
    try:
        archive.record(
            "tool_call",
            {
                "tool_name": "SearchSemanticScholar",
                "adapter": (
                    "ai_scientist.tools.semantic_scholar.search_for_papers"
                ),
                "execution_mode": "network_api",
                "generated_code": False,
                "telemetry_kind": "literature_search",
                "arguments": {"query": query, "result_limit": result_limit},
                "ok": error is None,
                "output": papers,
                "error": (
                    None
                    if error is None
                    else f"{type(error).__name__}: {error}"
                ),
                "duration_s": duration_s,
            },
        )
    except Exception:
        pass


def _record_literature_degradation(
    *, query: str, result_limit: int, error: Exception
) -> None:
    archive = _active_archive()
    if archive is None:
        return
    try:
        archive.record(
            "literature_retrieval_degraded",
            {
                "service": "semantic_scholar",
                "query": query,
                "result_limit": result_limit,
                "error": f"{type(error).__name__}: {error}",
                "impact": ["idea_novelty_evidence", "citation_enrichment"],
                "pipeline_continues": True,
                "fallbacks": [
                    "SearchScientificKnowledge",
                    "existing verified references",
                ],
            },
        )
    except Exception:
        pass


class SemanticScholarSearchTool(BaseTool):
    execution_mode = "network_api"
    telemetry_kind = "literature_search"

    def __init__(
        self,
        name: str = "SearchSemanticScholar",
        description: str = (
            "Search for relevant literature using Semantic Scholar. "
            "Provide a search query to find relevant papers."
        ),
        max_results: int = 10,
    ):
        parameters = [
            {
                "name": "query",
                "type": "str",
                "description": "The search query to find relevant papers.",
            }
        ]
        super().__init__(name, description, parameters)
        self.max_results = max_results
        self.S2_API_KEY = os.getenv("S2_API_KEY")
        if not self.S2_API_KEY:
            warnings.warn(
                "No Semantic Scholar API key found. Requests will be subject to stricter rate limits. "
                "Set the S2_API_KEY environment variable for higher limits."
            )

    def use_tool(self, query: str) -> Optional[str]:
        try:
            papers = self.search_for_papers(query)
        except Exception as exc:
            _record_literature_degradation(
                query=query,
                result_limit=self.max_results,
                error=exc,
            )
            raise
        if papers:
            return self.format_papers(papers)
        else:
            return "No papers found."

    def search_for_papers(self, query: str) -> Optional[List[Dict]]:
        if not query:
            return None
        results = _request_search_results(
            query=query,
            result_limit=self.max_results,
            fields="title,authors,venue,year,abstract,citationCount",
            api_key=self.S2_API_KEY,
        )
        total = results.get("total", 0)
        if total == 0:
            return None

        papers = results.get("data", [])
        # Sort papers by citationCount in descending order
        papers.sort(key=lambda x: x.get("citationCount", 0), reverse=True)
        return papers

    def format_papers(self, papers: List[Dict]) -> str:
        paper_strings = []
        for i, paper in enumerate(papers):
            authors = ", ".join(
                [author.get("name", "Unknown") for author in paper.get("authors", [])]
            )
            paper_strings.append(
                f"""{i + 1}: {paper.get("title", "Unknown Title")}. {authors}. {paper.get("venue", "Unknown Venue")}, {paper.get("year", "Unknown Year")}.
Number of citations: {paper.get("citationCount", "N/A")}
Abstract: {paper.get("abstract", "No abstract available.")}"""
            )
        return "\n\n".join(paper_strings)


def _search_for_papers(
    query: str, result_limit: int, api_key: Optional[str]
) -> Union[None, List[Dict]]:
    results = _request_search_results(
        query=query,
        result_limit=result_limit,
        fields="title,authors,venue,year,abstract,citationStyles,citationCount",
        api_key=api_key,
    )
    total = results["total"]
    if not total:
        return None
    return results["data"]


def search_for_papers(
    query: str,
    result_limit: int = 10,
    *,
    raise_on_error: bool = False,
) -> Union[None, List[Dict]]:
    """Search a quality-critical literature source without blocking the pipeline.

    Literature retrieval is optional infrastructure. By default an exhausted
    network, rate-limit, authentication, or response error is archived and
    represented as no result. Diagnostics can request the original exception
    with ``raise_on_error=True``.
    """
    S2_API_KEY = os.getenv("S2_API_KEY")
    if not S2_API_KEY:
        warnings.warn(
            "No Semantic Scholar API key found. Requests will be subject to stricter rate limits."
        )
    if not query:
        return None
    started = time.perf_counter()
    papers: Optional[List[Dict]] = None
    error: Optional[Exception] = None
    try:
        papers = _search_for_papers(query, result_limit, S2_API_KEY)
        return papers
    except Exception as exc:
        error = exc
        _record_literature_degradation(
            query=query,
            result_limit=result_limit,
            error=exc,
        )
        if raise_on_error:
            raise
        warnings.warn(
            "Semantic Scholar is temporarily unavailable; continuing without "
            f"external search results ({type(exc).__name__}: {exc})"
        )
        return None
    finally:
        _record_standalone_search(
            query=query,
            result_limit=result_limit,
            papers=papers,
            error=error,
            duration_s=time.perf_counter() - started,
        )
