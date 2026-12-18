"""
Domain Methods Search Tool - 查询单细胞领域Canonical方法
"""

from typing import Any, Dict, List, Optional
from ai_scientist.tools.base_tool import BaseTool
from ai_scientist.domain_knowledge import (
    ScientificKnowledgeLayer,
    SingleCellKnowledgeBase,
)


class UnifiedKnowledgeSearchTool(BaseTool):
    execution_mode = "local_index"
    telemetry_kind = "knowledge_search"

    """Search priors, methods, literature, and execution experience together."""

    def __init__(
        self,
        name: str = "SearchScientificKnowledge",
        description: str = (
            "Search the unified scientific knowledge layer. It combines domain "
            "priors, canonical methods, local literature, and engineering/tool "
            "experience while preserving the source and knowledge type. The "
            "query is expanded once by the LLM and ranked with local embeddings."
        ),
        kb_path: Optional[str] = None,
        query_expander: Optional[Any] = None,
    ):
        parameters = [
            {
                "name": "query",
                "type": "str",
                "description": "Scientific question, method, risk, or execution task.",
            },
            {
                "name": "top_k",
                "type": "int",
                "description": "Approximate maximum number of entries (default: 10).",
                "default": 10,
            },
            {
                "name": "focus",
                "type": "str",
                "description": (
                    "Optional focus: all, research, engineering, prior, method, "
                    "literature, or tool."
                ),
                "default": "all",
            },
        ]
        super().__init__(name, description, parameters)
        self.kb = ScientificKnowledgeLayer(
            kb_path=kb_path,
            query_expander=query_expander,
        )
        self._frozen_context: Optional[str] = None
        self._frozen_retrieval_info: Dict[str, Any] = {}

    def freeze_context(
        self,
        context: str,
        retrieval_info: Optional[Dict[str, Any]] = None,
    ) -> tuple[Optional[str], Dict[str, Any]]:
        """Freeze a precomputed topic bundle for a bounded tool loop.

        Candidate generation still requires a successful native knowledge-tool
        call, but all candidates receive the same topic-level evidence. The
        returned state lets callers restore a previous nested freeze safely.
        """
        previous = (self._frozen_context, dict(self._frozen_retrieval_info))
        self._frozen_context = str(context)
        self._frozen_retrieval_info = dict(retrieval_info or {})
        return previous

    def restore_frozen_context(
        self,
        state: tuple[Optional[str], Dict[str, Any]],
    ) -> None:
        """Restore the state returned by :meth:`freeze_context`."""
        self._frozen_context, self._frozen_retrieval_info = state

    def clear_frozen_context(self) -> None:
        self._frozen_context = None
        self._frozen_retrieval_info = {}

    def use_tool(
        self,
        query: str,
        top_k: int = 10,
        focus: str = "all",
    ) -> str:
        if self._frozen_context is not None:
            self.kb.last_retrieval_info = {
                "strategy": "cached_topic_embedding",
                **self._frozen_retrieval_info,
            }
            return self._frozen_context

        focus = focus.lower().strip()
        type_map = {
            "prior": ["domain_prior"],
            "method": ["method_tool"],
            "literature": ["literature"],
            "tool": ["tool_experience"],
            "research": ["domain_prior", "method_tool", "literature"],
            "engineering": ["method_tool", "tool_experience"],
        }
        if focus == "all":
            per_type = max(1, top_k // 4)
            limits = {
                "domain_prior": per_type,
                "method_tool": per_type,
                "tool_experience": per_type,
                "literature": max(1, top_k - 3 * per_type),
            }
            return self.kb.get_context(query, limits=limits, max_chars=12000)
        if focus not in type_map:
            raise ValueError(
                "focus must be one of: all, research, engineering, prior, "
                "method, literature, tool"
            )
        results = self.kb.retrieve(
            query,
            top_k=top_k,
            knowledge_types=type_map[focus],
        )
        bundle = {knowledge_type: [] for knowledge_type in type_map[focus]}
        for result in results:
            bundle[result["knowledge_type"]].append(result)
        return self.kb.format_bundle(bundle, max_chars=12000)


class DomainMethodsSearchTool(BaseTool):
    """搜索单细胞领域的Canonical方法/工具

    提供基于问题类型的方法推荐，帮助LLM找到合适的baseline和对比方法。
    """

    def __init__(
        self,
        name: str = "SearchDomainMethods",
        description: str = (
            "Search for canonical single-cell analysis methods and tools. "
            "Provide a description of your analysis task (e.g., 'batch correction', "
            "'trajectory inference', 'cell annotation') to find relevant methods. "
            "Returns established tools with their use cases, strengths, and limitations."
        ),
        kb_path: Optional[str] = None,
    ):
        parameters = [
            {
                "name": "query",
                "type": "str",
                "description": (
                    "Describe the analysis problem (e.g., 'batch correction', "
                    "'differential abundance', 'trajectory inference', 'spatial transcriptomics')"
                ),
            },
            {
                "name": "top_k",
                "type": "int",
                "description": "Maximum number of methods to return (default: 5)",
                "default": 5,
            },
        ]
        super().__init__(name, description, parameters)
        self.kb = SingleCellKnowledgeBase(kb_path=kb_path)

    def use_tool(self, query: str, top_k: int = 5) -> str:
        """查询相关方法并格式化返回"""
        methods = self.kb.get_relevant_methods(idea_text=query, top_k=top_k)

        if not methods:
            return (
                f"No methods found for query: '{query}'. "
                "Try a broader description such as 'clustering', 'integration', or 'differential expression'."
            )

        return self._format_methods(methods)

    def _format_methods(self, methods: List[Dict]) -> str:
        """格式化方法列表为可读文本"""
        lines = [f"Found {len(methods)} relevant methods:\n"]

        for i, method in enumerate(methods, 1):
            lines.append(
                f"{i}. **{method.get('name', 'Unknown')}** ({method.get('category', 'General')})"
            )
            lines.append(
                f"   Problem types: {', '.join(method.get('problem_type', []))}"
            )
            lines.append(f"   Summary: {method.get('summary', 'N/A')}")
            lines.append(f"   When to use: {method.get('when_to_use', 'N/A')}")
            lines.append(f"   When NOT to use: {method.get('when_not_to_use', 'N/A')}")

            if method.get("python_package"):
                lines.append(f"   Package: {method['python_package']}")
            if method.get("citation"):
                lines.append(f"   Citation: {method['citation']}")

            lines.append("")

        return "\n".join(lines)


class DomainPriorsSearchTool(BaseTool):
    """搜索单细胞领域的关键先验知识/常见陷阱

    帮助LLM避免已知的方法陷阱和混杂因素。
    """

    def __init__(
        self,
        name: str = "SearchDomainPriors",
        description: str = (
            "Search for domain-specific pitfalls and prior knowledge in single-cell analysis. "
            "Provide a description of your research idea to find relevant warnings about "
            "common confounders, methodological pitfalls, and known issues to avoid."
        ),
        kb_path: Optional[str] = None,
    ):
        parameters = [
            {
                "name": "query",
                "type": "str",
                "description": (
                    "Describe your analysis approach (e.g., 'disease classification', "
                    "'batch correction', 'cell type annotation', 'differential expression')"
                ),
            },
            {
                "name": "top_k",
                "type": "int",
                "description": "Maximum number of priors to return (default: 5)",
                "default": 5,
            },
        ]
        super().__init__(name, description, parameters)
        self.kb = SingleCellKnowledgeBase(kb_path=kb_path)

    def use_tool(self, query: str, top_k: int = 5) -> str:
        """查询相关先验并格式化返回"""
        priors = self.kb.get_relevant_priors(idea_text=query, top_k=top_k)

        if not priors:
            return (
                f"No specific priors found for query: '{query}'. "
                "Your approach may be exploring new territory, but still consider general best practices."
            )

        return self._format_priors(priors)

    def _format_priors(self, priors: List[Dict]) -> str:
        """格式化先验列表为可读文本"""
        lines = [f"⚠️  Found {len(priors)} relevant domain priors/pitfalls:\n"]

        for i, prior in enumerate(priors, 1):
            category = prior.get("category", "general")
            content = prior.get("content", "")
            reference = prior.get("reference", "")

            lines.append(f"{i}. **[{category.upper()}]**")
            lines.append(f"   {content}")
            if reference:
                lines.append(f"   Reference: {reference}")
            lines.append("")

        return "\n".join(lines)


# Test function
def test_tools():
    """测试工具功能"""
    print("=== Testing DomainMethodsSearchTool ===")
    methods_tool = DomainMethodsSearchTool()
    result = methods_tool.use_tool("batch correction integration", top_k=3)
    print(result)
    print()

    print("=== Testing DomainPriorsSearchTool ===")
    priors_tool = DomainPriorsSearchTool()
    result = priors_tool.use_tool("disease classification composition", top_k=3)
    print(result)


if __name__ == "__main__":
    test_tools()
