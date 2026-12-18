"""Compatibility facade for the unified scientific knowledge layer."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence

from ai_scientist.knowledge_layer import UnifiedKnowledgeLayer


class ScientificKnowledgeLayer(UnifiedKnowledgeLayer):
    """Single-cell specialization of the unified knowledge layer.

    New code should use retrieve(), retrieve_bundle(), or get_unified_context().
    Legacy Tier-specific methods remain available for existing integrations.
    """

    def get_relevant_priors(
        self,
        idea_text: str,
        top_k: int = 5,
    ) -> List[Dict[str, Any]]:
        results = self.retrieve(
            idea_text,
            top_k=top_k,
            knowledge_types=["domain_prior"],
            use_query_expansion=False,
        )
        return self.raw_results(results)

    def get_relevant_methods(
        self,
        idea_text: str,
        top_k: int = 8,
    ) -> List[Dict[str, Any]]:
        results = self.retrieve(
            idea_text,
            top_k=top_k,
            knowledge_types=["method_tool"],
            use_query_expansion=False,
        )
        return self.raw_results(results)

    def get_relevant_tool_experiences(
        self,
        query_text: str,
        top_k: int = 5,
    ) -> List[Dict[str, Any]]:
        results = self.retrieve(
            query_text,
            top_k=top_k,
            knowledge_types=["tool_experience"],
            use_query_expansion=False,
        )
        return self.raw_results(results)

    def search_papers(
        self,
        query_text: str,
        top_k: int = 5,
        tier_filter: Optional[int] = None,
    ) -> List[Dict[str, Any]]:
        tiers: Optional[Sequence[int]] = [tier_filter] if tier_filter else None
        results = self.retrieve(
            query_text,
            top_k=top_k,
            knowledge_types=["literature"],
            tiers=tiers,
            use_query_expansion=False,
        )
        papers = []
        for result in results:
            metadata = result["metadata"]
            papers.append(
                {
                    "title": result["title"],
                    "abstract": result["summary"],
                    "authors": metadata.get("authors", []),
                    "venue": metadata.get("venue", ""),
                    "year": metadata.get("year", 0),
                    "citations": metadata.get("citations", 0),
                    "tier": result["tier"],
                    "paper_id": result["source_id"],
                    "url": metadata.get("url", ""),
                    "score": result.get("score", 0),
                }
            )
        return papers

    @staticmethod
    def format_priors_for_prompt(priors: List[Dict[str, Any]]) -> str:
        if not priors:
            return ""
        lines = ["## Research priors and validity constraints"]
        for prior in priors:
            lines.append(
                f"**[{prior.get('category', 'general')}]** "
                f"{prior.get('content', '')}"
            )
            if prior.get("reference"):
                lines.append(f"- Evidence: {prior['reference']}")
        return "\n\n".join(lines)

    @staticmethod
    def format_methods_for_prompt(methods: List[Dict[str, Any]]) -> str:
        if not methods:
            return ""
        lines = ["## Canonical methods and tool knowledge"]
        for method in methods:
            lines.extend(
                [
                    f"**{method.get('name', 'Unknown')}** "
                    f"({method.get('category', '')})",
                    f"- Problems: {', '.join(method.get('problem_type', []))}",
                    f"- Summary: {method.get('summary', '')}",
                    f"- Use when: {method.get('when_to_use', 'N/A')}",
                    f"- Avoid when: {method.get('when_not_to_use', 'N/A')}",
                    f"- Setup: {method.get('get', method.get('install', 'N/A'))}",
                ]
            )
        return "\n\n".join(lines)

    @staticmethod
    def format_papers_for_prompt(papers: List[Dict[str, Any]]) -> str:
        if not papers:
            return ""
        lines = ["## Literature evidence"]
        for index, paper in enumerate(papers, 1):
            authors = paper.get("authors", [])
            author_text = ", ".join(authors) if isinstance(authors, list) else authors
            lines.extend(
                [
                    f"{index}. **{paper.get('title', '')}**",
                    f"- {paper.get('venue', '')} {paper.get('year', '')}; "
                    f"{paper.get('citations', 0)} citations; Tier {paper.get('tier', 3)}",
                    f"- Authors: {author_text}",
                ]
            )
        return "\n".join(lines)

    def get_unified_context(
        self,
        query_text: str,
        include_literature: bool = True,
        max_chars: int = 12000,
        limits: Optional[Dict[str, int]] = None,
        use_query_expansion: Optional[bool] = None,
    ) -> str:
        effective_limits = dict(self.DEFAULT_LIMITS)
        if limits:
            effective_limits.update(limits)
        if not include_literature:
            effective_limits["literature"] = 0
        return self.get_context(
            query_text,
            limits=effective_limits,
            max_chars=max_chars,
            use_query_expansion=use_query_expansion,
        )

    def get_context_for_idea(
        self,
        idea_text: str,
        include_priors: bool = True,
        include_methods: bool = True,
        include_papers: bool = False,
        include_tool_experience: bool = True,
        top_priors: int = 5,
        top_methods: int = 8,
        top_papers: int = 5,
        top_tool_experiences: int = 4,
        max_chars: int = 12000,
        use_query_expansion: Optional[bool] = None,
    ) -> str:
        limits = {
            "domain_prior": top_priors if include_priors else 0,
            "method_tool": top_methods if include_methods else 0,
            "literature": top_papers if include_papers else 0,
            "tool_experience": (top_tool_experiences if include_tool_experience else 0),
        }
        return self.get_context(
            idea_text,
            limits=limits,
            max_chars=max_chars,
            use_query_expansion=use_query_expansion,
        )


class SingleCellKnowledgeBase(ScientificKnowledgeLayer):
    """Backward-compatible name retained for existing scripts."""


def test_knowledge_base() -> None:
    layer = ScientificKnowledgeLayer()
    query = (
        "lupus disease classification with compositional confounding, "
        "batch correction, and multi-seed evaluation"
    )
    print(layer.get_unified_context(query))
    print(layer.stats())


if __name__ == "__main__":
    test_knowledge_base()
