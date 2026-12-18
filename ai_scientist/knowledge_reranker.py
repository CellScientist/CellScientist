"""LLM-based query expansion for local scientific knowledge retrieval."""

from __future__ import annotations

import json
from typing import Any, Callable, Dict, List

from ai_scientist.llm import extract_json_between_markers, get_response_from_llm


class LLMQueryExpander:
    """Use an existing AI Scientist client to expand a retrieval query once."""

    SYSTEM_MESSAGE = """You are a scientific retrieval component.
Return only valid JSON. Do not answer the research question. Return concise,
established terminology that can be passed to a local embedding retriever."""

    def __init__(
        self,
        client: Any,
        model: str,
        response_fn: Callable[..., Any] = get_response_from_llm,
        max_query_terms: int = 20,
    ):
        self.client = client
        self.model = model
        self.response_fn = response_fn
        self.max_query_terms = max_query_terms

    def _request_json(self, prompt: str) -> Dict[str, Any]:
        response = self.response_fn(
            prompt=prompt,
            client=self.client,
            model=self.model,
            system_message=self.SYSTEM_MESSAGE,
            msg_history=None,
            temperature=0.0,
        )
        text = response[0] if isinstance(response, tuple) else response
        payload = extract_json_between_markers(str(text))
        if not isinstance(payload, dict):
            raise ValueError("Query expander returned no valid JSON object")
        return payload

    @staticmethod
    def _clean_terms(values: Any) -> List[str]:
        if not isinstance(values, list):
            return []
        terms = []
        seen = set()
        for value in values:
            term = str(value).strip()
            normalized = term.lower()
            if not term or normalized in seen:
                continue
            seen.add(normalized)
            terms.append(term)
        return terms

    def expand_query(self, query: str) -> str:
        """Translate a natural-language question into embedding query terms."""
        prompt = f"""Expand this scientific question for local embedding retrieval.

Query:
{query}

Return this JSON shape:
{{
  "search_terms": ["specific English term or method name"],
  "research_tasks": ["analysis task"],
  "constraints": ["confounder, validity risk, or execution constraint"]
}}

Use established English scientific terminology and tool names. Include useful
synonyms, but keep the combined output to at most {self.max_query_terms} short
phrases."""
        payload = self._request_json(prompt)
        terms = []
        for key in ("search_terms", "research_tasks", "constraints"):
            terms.extend(self._clean_terms(payload.get(key)))
        return " ".join(terms[: self.max_query_terms])



# Compatibility import for callers that used the previous module class name.
LLMKnowledgeReranker = LLMQueryExpander
