import json
import os
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest import mock

import numpy as np

from ai_scientist.domain_knowledge import (
    ScientificKnowledgeLayer,
    SingleCellKnowledgeBase,
)
from ai_scientist.tools.domain_knowledge_tools import UnifiedKnowledgeSearchTool


class CountingQueryExpander:
    def __init__(self):
        self.expand_calls = 0

    def expand_query(self, query):
        self.expand_calls += 1
        return "differential abundance Milo scCODA batch confounding"


class CountingEmbeddingModel:
    """Small deterministic embedder used to verify index/query caching."""

    def __init__(self):
        self.calls = []

    def encode(self, texts, **kwargs):
        self.calls.append(list(texts))
        vectors = []
        for text in texts:
            lowered = text.lower()
            vectors.append(
                [
                    float("single" in lowered or "cell" in lowered),
                    float("batch" in lowered or "correction" in lowered),
                    float("lupus" in lowered or "disease" in lowered),
                ]
            )
        return np.asarray(vectors, dtype=float)


class MovableEmbeddingModel(CountingEmbeddingModel):
    def __init__(self):
        super().__init__()
        self.to_calls = []

    def to(self, device):
        self.to_calls.append(device)
        return self


class UnifiedKnowledgeLayerTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Keep the retrieval test independent of any private literature index.
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        root = Path(tmp.name)
        for source in (Path(__file__).resolve().parents[1] / "knowledge_base").glob("*.jsonl"):
            shutil.copyfile(source, root / source.name)
        (root / "papers_db").mkdir()
        (root / "papers_db/papers_raw.json").write_text(json.dumps([{
            "paperId": "test-only", "title": "Single-cell batch correction test fixture",
            "abstract": "Test fixture for literature retrieval.", "tier": 2,
        }]), encoding="utf-8")
        settings = mock.patch.dict(os.environ, {"AI_SCIENTIST_KB_PATH": str(root)})
        settings.start()
        cls.addClassCleanup(settings.stop)
        cls.layer = ScientificKnowledgeLayer(embedding_model=CountingEmbeddingModel())
        cls.query = (
            "lupus disease classification composition batch correction "
            "scVI multiple seeds"
        )

    def test_all_sources_share_one_index(self):
        stats = self.layer.stats()
        self.assertEqual(stats["by_type"]["domain_prior"], len(self.layer.tier0))
        self.assertEqual(stats["by_type"]["method_tool"], len(self.layer.tier1))
        self.assertEqual(stats["by_type"]["tool_experience"], len(self.layer.tool_experiences))
        self.assertEqual(stats["by_type"]["literature"], len(self.layer.papers))

    def test_diverse_bundle(self):
        bundle = self.layer.retrieve_bundle(self.query)
        self.assertTrue(bundle["domain_prior"])
        self.assertTrue(bundle["method_tool"])
        self.assertTrue(bundle["tool_experience"])
        self.assertTrue(bundle["literature"])

    def test_real_data_provenance_prior_is_retrievable(self):
        results = self.layer.retrieve(
            "single-cell experiment using a local dataset, not synthetic data",
            top_k=5,
            knowledge_types=["domain_prior"],
            use_query_expansion=False,
        )
        self.assertIn("domain:prior_016", [result["id"] for result in results])

    def test_filters_and_context_budget(self):
        engineering = self.layer.retrieve(
            self.query,
            top_k=5,
            facets=["engineering"],
        )
        self.assertTrue(engineering)
        self.assertTrue(all("engineering" in entry["facets"] for entry in engineering))
        context = self.layer.get_context(
            self.query,
            max_chars=1000,
            use_query_expansion=False,
        )
        self.assertLessEqual(len(context), 1000)

    def test_legacy_api_uses_unified_layer(self):
        legacy = SingleCellKnowledgeBase(embedding_model=CountingEmbeddingModel())
        self.assertTrue(legacy.get_relevant_priors(self.query))
        self.assertTrue(legacy.get_relevant_methods(self.query))
        self.assertTrue(legacy.search_papers(self.query))

    def test_unified_tool(self):
        tool = UnifiedKnowledgeSearchTool()
        tool.kb = ScientificKnowledgeLayer(embedding_model=CountingEmbeddingModel())
        result = tool.use_tool(
            self.query,
            top_k=8,
            focus="all",
        )
        self.assertIn("Unified scientific knowledge layer", result)
        self.assertIn("Engineering experience", result)

    def test_query_expansion_happens_once_before_embedding_bundle(self):
        expander = CountingQueryExpander()
        embedder = CountingEmbeddingModel()
        layer = ScientificKnowledgeLayer(
            load_literature=False,
            query_expander=expander,
            embedding_model=embedder,
        )
        limits = {
            "domain_prior": 2,
            "method_tool": 3,
            "tool_experience": 2,
            "literature": 0,
        }
        bundle = layer.retrieve_bundle(self.query, limits=limits)
        repeated_bundle = layer.retrieve_bundle(self.query, limits=limits)

        self.assertEqual(expander.expand_calls, 1)
        self.assertEqual(len(embedder.calls), 2)
        self.assertEqual(layer.last_retrieval_info["strategy"], "local_embedding")
        self.assertEqual(layer.last_retrieval_info["query_expansion"], "llm")
        self.assertEqual(
            {key: len(value) for key, value in bundle.items()},
            {key: value for key, value in limits.items() if value > 0},
        )
        self.assertEqual(
            {key: len(value) for key, value in repeated_bundle.items()},
            {key: value for key, value in limits.items() if value > 0},
        )

    def test_local_embedding_bundle_caches_index_and_query(self):
        embedder = CountingEmbeddingModel()
        layer = ScientificKnowledgeLayer(
            load_literature=False,
            embedding_model=embedder,
        )
        limits = {
            "domain_prior": 2,
            "method_tool": 2,
            "tool_experience": 1,
            "literature": 0,
        }

        first = layer.retrieve_bundle(self.query, limits=limits)
        second = layer.retrieve_bundle(self.query, limits=limits)

        self.assertEqual(
            {key: len(value) for key, value in first.items()},
            {key: len(value) for key, value in second.items()},
        )
        self.assertEqual(layer.last_retrieval_info["strategy"], "local_embedding")
        # One batch encodes the entries and one encodes the cached query. The
        # second identical bundle request must not re-encode either one.
        self.assertEqual(len(embedder.calls), 2)
        self.assertTrue(
            all(
                result["retrieval"]["strategy"] == "local_embedding"
                for entries in first.values()
                for result in entries
            )
        )

    def test_release_embedding_resources_clears_model_and_cached_vectors(self):
        embedder = MovableEmbeddingModel()
        layer = ScientificKnowledgeLayer(load_literature=False, embedding_model=embedder)
        layer.retrieve_bundle(
            self.query,
            limits={
                "domain_prior": 1,
                "method_tool": 1,
                "tool_experience": 1,
                "literature": 0,
            },
        )

        layer.release_embedding_resources()

        self.assertEqual(embedder.to_calls, ["cpu"])
        self.assertIsNone(layer._embedding_model)
        self.assertIsNone(layer._entry_embeddings)
        self.assertEqual(layer._query_embeddings, {})

    def test_llm_query_expander_parses_expansion(self):
        responses = iter(
            [
                '{"search_terms": ["Milo"], "research_tasks": '
                '["differential abundance"], "constraints": ["batch effect"]}',
            ]
        )

        def fake_response(**kwargs):
            return next(responses), []

        from ai_scientist.knowledge_reranker import LLMQueryExpander

        expander = LLMQueryExpander(
            client=object(),
            model="test-model",
            response_fn=fake_response,
        )
        expansion = expander.expand_query("中文研究问题")

        self.assertIn("Milo", expansion)
        self.assertIn("batch effect", expansion)
        self.assertFalse(hasattr(expander, "rerank"))

    def test_tool_can_reuse_a_frozen_topic_bundle(self):
        tool = UnifiedKnowledgeSearchTool()
        state = tool.freeze_context(
            "fixed topic-level evidence",
            {"embedding_model": "test-embedder"},
        )
        with mock.patch.object(
            tool.kb,
            "get_context",
            side_effect=AssertionError("frozen tool must not retrieve again"),
        ):
            self.assertEqual(
                tool.use_tool("candidate-specific query", top_k=2),
                "fixed topic-level evidence",
            )
            self.assertEqual(
                tool.use_tool("another query", focus="literature"),
                "fixed topic-level evidence",
            )
        self.assertEqual(tool.kb.last_retrieval_info["strategy"], "cached_topic_embedding")
        tool.restore_frozen_context(state)


if __name__ == "__main__":
    unittest.main()
