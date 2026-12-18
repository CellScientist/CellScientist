"""Unified scientific knowledge retrieval.

The layer normalizes domain priors, canonical methods, literature, and tool
experience into one schema while keeping their provenance and intended use.
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence

KNOWLEDGE_TYPES = {
    "domain_prior",
    "method_tool",
    "literature",
    "tool_experience",
}


_WORD_RE = re.compile(r"[a-zA-Z0-9][a-zA-Z0-9_+.-]*")
_STOP_WORDS = {
    "a",
    "an",
    "and",
    "are",
    "as",
    "at",
    "be",
    "by",
    "for",
    "from",
    "in",
    "is",
    "it",
    "of",
    "on",
    "or",
    "that",
    "the",
    "this",
    "to",
    "using",
    "with",
}


@dataclass(frozen=True)
class KnowledgeEntry:
    """Normalized unit shared by all knowledge sources."""

    id: str
    knowledge_type: str
    tier: int
    title: str
    summary: str
    keywords: List[str] = field(default_factory=list)
    facets: List[str] = field(default_factory=list)
    source: str = ""
    source_id: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self, score: Optional[float] = None) -> Dict[str, Any]:
        result = {
            "id": self.id,
            "knowledge_type": self.knowledge_type,
            "tier": self.tier,
            "title": self.title,
            "summary": self.summary,
            "keywords": list(self.keywords),
            "facets": list(self.facets),
            "source": self.source,
            "source_id": self.source_id,
            "metadata": dict(self.metadata),
        }
        if score is not None:
            result["score"] = score
        return result


class UnifiedKnowledgeLayer:
    """One retrieval surface for research and engineering knowledge."""

    DEFAULT_LIMITS = {
        "domain_prior": 5,
        "method_tool": 6,
        "tool_experience": 4,
        "literature": 3,
    }

    def __init__(
        self,
        kb_path: Optional[str | Path] = None,
        load_literature: bool = True,
        query_expander: Optional[Any] = None,
        embedding_model: Optional[Any] = None,
        embedding_model_path: Optional[str | Path] = None,
    ):
        if kb_path is None:
            kb_path = os.environ.get("AI_SCIENTIST_KB_PATH") or (
                Path(__file__).parent.parent / "knowledge_base"
            )
        self.kb_path = Path(kb_path)
        self.tier0 = self._load_jsonl(self.kb_path / "tier0_priors.jsonl")
        self.tier1 = self._load_jsonl(self.kb_path / "tier1_methods.jsonl")
        self.tool_experiences = self._load_jsonl(
            self.kb_path / "tool_experiences.jsonl"
        )
        self.papers = (
            self._load_json(self.kb_path / "papers_db" / "papers_raw.json", [])
            if load_literature
            else []
        )
        self._raw_by_entry_id: Dict[str, Dict[str, Any]] = {}
        self.entries: List[KnowledgeEntry] = []
        self.query_expander = query_expander
        self.last_retrieval_info: Dict[str, Any] = {
            "strategy": "local_embedding",
            "query_expansion": "none",
        }
        self._embedding_model = embedding_model
        self._embedding_model_path = (
            Path(embedding_model_path).expanduser()
            if embedding_model_path
            else None
        )
        self._embedding_model_source: Optional[str] = (
            "injected" if embedding_model is not None else None
        )
        self._entry_embeddings = None
        self._query_embeddings: Dict[str, Any] = {}
        self._query_expansions: Dict[
            str, tuple[str, Optional[str], Optional[str]]
        ] = {}
        self._build_index()

    def set_query_expander(self, query_expander: Optional[Any]) -> None:
        """Set the optional one-shot LLM query expander."""
        self.query_expander = query_expander
        self._query_expansions.clear()

    def set_embedding_model(self, embedding_model: Optional[Any]) -> None:
        """Replace the local embedder and invalidate its cached vectors."""
        self._embedding_model = embedding_model
        self._embedding_model_source = "injected" if embedding_model is not None else None
        self._entry_embeddings = None
        self._query_embeddings.clear()

    def release_embedding_resources(self) -> None:
        """Release the local embedding model and any accelerator cache.

        Candidate generation is the only phase that needs this retriever. The
        knowledge entries remain available and the model will be loaded lazily
        again if a later caller explicitly performs retrieval.
        """
        model = self._embedding_model
        self._embedding_model = None
        self._embedding_model_source = None
        self._entry_embeddings = None
        self._query_embeddings.clear()
        if model is not None:
            try:
                move_to = getattr(model, "to", None)
                if callable(move_to):
                    move_to("cpu")
            except Exception:
                # Cleanup must not turn a completed candidate run into a
                # failure when an injected model does not support relocation.
                pass
        del model
        try:
            import gc

            gc.collect()
        except Exception:
            pass
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except (ImportError, RuntimeError):
            pass

    def _resolve_embedding_source(self) -> tuple[str, bool]:
        """Resolve the configured local model without changing the working tree."""
        if self._embedding_model_path is not None:
            path = self._embedding_model_path
            if not path.is_absolute():
                path = Path(__file__).resolve().parent.parent / path
            if not path.exists():
                raise FileNotFoundError(
                    f"Configured embedding model path does not exist: {path}"
                )
            return str(path), True

        configured = os.environ.get("AI_SCIENTIST_EMBEDDING_MODEL_PATH", "").strip()
        if configured:
            path = Path(configured).expanduser()
            if not path.is_absolute():
                path = Path(__file__).resolve().parent.parent / path
            if not path.exists():
                raise FileNotFoundError(
                    f"Configured embedding model path does not exist: {path}"
                )
            return str(path), True

        bundled = Path(__file__).resolve().parent.parent / "models" / "bge-m3"
        if bundled.is_dir():
            return str(bundled), True

        model_name = os.environ.get("AI_SCIENTIST_EMBEDDING_MODEL", "BAAI/bge-m3")
        # A model name is retained as a compatibility fallback for deployments
        # that already have it in the local Hugging Face cache. The offline
        # environment variable prevents an accidental network download.
        return model_name, os.environ.get("HF_HUB_OFFLINE") == "1"

    def _load_embedding_model(self) -> Any:
        if self._embedding_model is not None:
            return self._embedding_model

        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise RuntimeError(
                "sentence-transformers is required for embedding knowledge retrieval"
            ) from exc

        source, local_files_only = self._resolve_embedding_source()
        try:
            self._embedding_model = SentenceTransformer(
                source,
                local_files_only=local_files_only,
            )
        except TypeError:
            # Older sentence-transformers releases do not expose
            # ``local_files_only`` on the constructor.
            self._embedding_model = SentenceTransformer(source)
        self._embedding_model_source = source
        return self._embedding_model

    @staticmethod
    def _entry_embedding_text(entry: KnowledgeEntry) -> str:
        return "\n".join(
            [
                entry.title,
                entry.summary,
                " ".join(map(str, entry.keywords)),
                " ".join(map(str, entry.facets)),
                entry.knowledge_type,
            ]
        )

    def _encode_embeddings(self, texts: Sequence[str]):
        """Encode text with normalized vectors using the local model."""
        import numpy as np

        model = self._load_embedding_model()
        # The Hopper container ships a PyTorch build compiled against the
        # NumPy 1.x C-API while the analysis stack uses NumPy 2.x.  Asking
        # sentence-transformers for NumPy output therefore fails inside
        # ``Tensor.numpy()`` even though tensor inference itself works.  Keep
        # embeddings as tensors and materialize them through ``tolist()``,
        # which avoids that ABI bridge and preserves the existing normalized
        # vector contract.
        vectors = model.encode(
            list(texts),
            show_progress_bar=False,
            convert_to_tensor=True,
            normalize_embeddings=True,
        )
        if hasattr(vectors, "detach"):
            array = np.asarray(vectors.detach().cpu().tolist(), dtype=float)
        else:
            array = np.asarray(vectors, dtype=float)
        if array.ndim == 1:
            array = array.reshape(1, -1)
        if array.ndim != 2 or array.shape[0] != len(texts):
            raise ValueError(
                "embedding model returned an unexpected shape: "
                f"{getattr(array, 'shape', None)} for {len(texts)} texts"
            )
        norms = np.linalg.norm(array, axis=1, keepdims=True)
        array = array / np.where(norms == 0, 1.0, norms)
        return array

    def _ensure_embedding_index(self) -> None:
        if self._entry_embeddings is not None:
            return
        if not self.entries:
            import numpy as np

            self._entry_embeddings = np.empty((0, 0), dtype=float)
            return
        texts = [self._entry_embedding_text(entry) for entry in self.entries]
        self._entry_embeddings = self._encode_embeddings(texts)

    def _query_embedding(self, query: str):
        if query not in self._query_embeddings:
            self._query_embeddings[query] = self._encode_embeddings([query])[0]
        return self._query_embeddings[query]

    @staticmethod
    def _load_jsonl(path: Path) -> List[Dict[str, Any]]:
        if not path.exists():
            return []
        rows = []
        with open(path, "r", encoding="utf-8") as f:
            for line_number, line in enumerate(f, 1):
                line = line.strip()
                if not line:
                    continue
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError as exc:
                    raise ValueError(
                        f"Invalid JSONL at {path}:{line_number}: {exc}"
                    ) from exc
        return rows

    @staticmethod
    def _load_json(path: Path, default: Any) -> Any:
        if not path.exists():
            return default
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)

    @staticmethod
    def _tokens(text: str) -> set[str]:
        return {
            token.lower().replace("_", " ").replace("-", " ")
            for token in _WORD_RE.findall(text or "")
            if token.lower() not in _STOP_WORDS and len(token) > 1
        }

    @staticmethod
    def _author_names(authors: Any) -> List[str]:
        if isinstance(authors, str):
            return [authors]
        if not isinstance(authors, list):
            return []
        return [
            author.get("name", "") if isinstance(author, dict) else str(author)
            for author in authors
            if author
        ]

    def _add_entry(self, entry: KnowledgeEntry, raw: Dict[str, Any]) -> None:
        if entry.knowledge_type not in KNOWLEDGE_TYPES:
            raise ValueError(f"Unknown knowledge type: {entry.knowledge_type}")
        self.entries.append(entry)
        self._raw_by_entry_id[entry.id] = raw

    def _build_index(self) -> None:
        for prior in self.tier0:
            prior_id = str(prior.get("id", f"prior_{len(self.entries)}"))
            self._add_entry(
                KnowledgeEntry(
                    id=f"domain:{prior_id}",
                    knowledge_type="domain_prior",
                    tier=0,
                    title=str(prior.get("category", prior_id)),
                    summary=str(prior.get("content", "")),
                    keywords=list(prior.get("trigger_keywords", []))
                    + list(prior.get("related_methods", [])),
                    facets=["research"],
                    source="tier0_priors.jsonl",
                    source_id=prior_id,
                    metadata={
                        "category": prior.get("category", ""),
                        "reference": prior.get("reference", ""),
                        "related_methods": prior.get("related_methods", []),
                    },
                ),
                prior,
            )

        for method in self.tier1:
            method_id = str(method.get("id", f"method_{len(self.entries)}"))
            install = method.get("get", method.get("install", ""))
            self._add_entry(
                KnowledgeEntry(
                    id=f"method:{method_id}",
                    knowledge_type="method_tool",
                    tier=1,
                    title=str(method.get("name", method_id)),
                    summary=str(method.get("summary", "")),
                    keywords=list(method.get("problem_type", []))
                    + [str(method.get("category", "")), str(method.get("name", ""))],
                    facets=["research", "engineering"],
                    source="tier1_methods.jsonl",
                    source_id=method_id,
                    metadata={
                        "category": method.get("category", ""),
                        "problem_type": method.get("problem_type", []),
                        "when_to_use": method.get("when_to_use", ""),
                        "when_not_to_use": method.get("when_not_to_use", ""),
                        "install": install,
                    },
                ),
                method,
            )

        for experience in self.tool_experiences:
            experience_id = str(
                experience.get("id", f"tool_experience_{len(self.entries)}")
            )
            self._add_entry(
                KnowledgeEntry(
                    id=f"experience:{experience_id}",
                    knowledge_type="tool_experience",
                    tier=1,
                    title=str(experience.get("name", experience_id)),
                    summary=str(experience.get("summary", "")),
                    keywords=list(experience.get("trigger_keywords", []))
                    + list(experience.get("related_methods", [])),
                    facets=["engineering"],
                    source="tool_experiences.jsonl",
                    source_id=experience_id,
                    metadata={
                        key: value
                        for key, value in experience.items()
                        if key not in {"id", "name", "summary", "trigger_keywords"}
                    },
                ),
                experience,
            )

        for paper in self.papers:
            paper_id = str(
                paper.get(
                    "paperId", paper.get("paper_id", f"paper_{len(self.entries)}")
                )
            )
            title = str(paper.get("title", "Untitled paper"))
            abstract = str(paper.get("abstract", ""))
            fields = list(paper.get("fieldsOfStudy", []) or [])
            self._add_entry(
                KnowledgeEntry(
                    id=f"paper:{paper_id}",
                    knowledge_type="literature",
                    tier=int(paper.get("tier", 3) or 3),
                    title=title,
                    summary=abstract[:1200],
                    keywords=fields
                    + [str(paper.get("venue", ""))]
                    + list(self._tokens(title)),
                    facets=["research"],
                    source="papers_db/papers_raw.json",
                    source_id=paper_id,
                    metadata={
                        "authors": self._author_names(paper.get("authors", [])),
                        "venue": paper.get("venue", ""),
                        "year": paper.get("year", 0),
                        "citations": paper.get(
                            "citationCount", paper.get("citations", 0)
                        ),
                        "url": (paper.get("openAccessPdf") or {}).get("url", ""),
                    },
                ),
                paper,
            )

    def stats(self) -> Dict[str, Any]:
        by_type = {
            knowledge_type: sum(
                entry.knowledge_type == knowledge_type for entry in self.entries
            )
            for knowledge_type in sorted(KNOWLEDGE_TYPES)
        }
        return {
            "total": len(self.entries),
            "by_type": by_type,
            "research": sum("research" in entry.facets for entry in self.entries),
            "engineering": sum("engineering" in entry.facets for entry in self.entries),
        }

    def get_raw_entry(self, entry_id: str) -> Dict[str, Any]:
        return dict(self._raw_by_entry_id.get(entry_id, {}))

    def _retrieve_embedding_candidates(
        self,
        query: str,
        top_k: int = 10,
        knowledge_types: Optional[Sequence[str]] = None,
        facets: Optional[Sequence[str]] = None,
        tiers: Optional[Sequence[int]] = None,
    ) -> List[Dict[str, Any]]:
        """Retrieve entries by cosine similarity from the local model index."""
        if top_k <= 0:
            return []
        import numpy as np

        type_filter = set(knowledge_types or KNOWLEDGE_TYPES)
        unknown_types = type_filter - KNOWLEDGE_TYPES
        if unknown_types:
            raise ValueError(f"Unknown knowledge types: {sorted(unknown_types)}")
        facet_filter = set(facets or [])
        tier_filter = set(tiers or [])

        self._ensure_embedding_index()
        if not self.entries:
            return []
        query_vector = self._query_embedding(query)
        similarities = np.asarray(self._entry_embeddings @ query_vector).reshape(-1)
        scored = []
        for index, entry in enumerate(self.entries):
            if entry.knowledge_type not in type_filter:
                continue
            if facet_filter and not facet_filter.intersection(entry.facets):
                continue
            if tier_filter and entry.tier not in tier_filter:
                continue
            score = float(similarities[index])
            if np.isfinite(score):
                scored.append((score, entry))

        scored.sort(key=lambda item: (-item[0], item[1].tier, item[1].title, item[1].id))
        results = []
        for rank, (score, entry) in enumerate(scored[:top_k], 1):
            result = entry.to_dict(score=score)
            result["retrieval"] = {
                "strategy": "local_embedding",
                "rank": rank,
                "embedding_model": self._embedding_model_source or "local",
            }
            results.append(result)
        return results

    def _expand_query(
        self,
        query: str,
        enabled: bool = True,
    ) -> tuple[str, Optional[str], Optional[str]]:
        """Expand a Topic query once before embedding retrieval.

        The expansion is only a recall aid. It never ranks knowledge entries;
        ranking is performed exclusively by the local embedding index.
        """
        if not enabled or self.query_expander is None:
            return query, None, None
        if query in self._query_expansions:
            return self._query_expansions[query]
        try:
            expansion = str(self.query_expander.expand_query(query)).strip()
            if not expansion:
                result = (query, None, None)
            else:
                result = (f"{query} {expansion}".strip(), None, expansion)
        except Exception as exc:
            result = (query, f"query expansion failed: {exc}", None)
        self._query_expansions[query] = result
        return result

    def _expansion_enabled(self, use_query_expansion: Optional[bool]) -> bool:
        if use_query_expansion is not None:
            return bool(use_query_expansion)
        return self.query_expander is not None

    def retrieve(
        self,
        query: str,
        top_k: int = 10,
        knowledge_types: Optional[Sequence[str]] = None,
        facets: Optional[Sequence[str]] = None,
        tiers: Optional[Sequence[int]] = None,
        use_query_expansion: Optional[bool] = None,
    ) -> List[Dict[str, Any]]:
        """Retrieve entries with one optional expansion and local embeddings."""
        if top_k <= 0:
            return []
        expanded_query, expansion_error, expansion = self._expand_query(
            query,
            enabled=self._expansion_enabled(use_query_expansion),
        )
        results = self._retrieve_embedding_candidates(
            expanded_query,
            top_k=top_k,
            knowledge_types=knowledge_types,
            facets=facets,
            tiers=tiers,
        )
        self.last_retrieval_info = {
            "strategy": "local_embedding",
            "candidate_count": len(results),
            "embedding_model": self._embedding_model_source or "local",
            "query_expansion": "llm" if expansion else "none",
        }
        if expansion_error:
            self.last_retrieval_info["expansion_error"] = expansion_error
        if expansion:
            self.last_retrieval_info["expanded_terms"] = expansion
        return results

    def retrieve_bundle(
        self,
        query: str,
        limits: Optional[Dict[str, int]] = None,
        use_query_expansion: Optional[bool] = None,
    ) -> Dict[str, List[Dict[str, Any]]]:
        """Retrieve one diverse embedding bundle with one query expansion."""
        effective_limits = dict(self.DEFAULT_LIMITS)
        if limits:
            effective_limits.update(limits)
        active_limits = {
            knowledge_type: int(limit)
            for knowledge_type, limit in effective_limits.items()
            if int(limit) > 0
        }
        expanded_query, expansion_error, expansion = self._expand_query(
            query,
            enabled=self._expansion_enabled(use_query_expansion),
        )
        bundle = {
            knowledge_type: self._retrieve_embedding_candidates(
                expanded_query,
                top_k=limit,
                knowledge_types=[knowledge_type],
            )
            for knowledge_type, limit in active_limits.items()
        }
        self.last_retrieval_info = {
            "strategy": "local_embedding",
            "candidate_count": sum(len(entries) for entries in bundle.values()),
            "limits": active_limits,
            "embedding_model": self._embedding_model_source or "local",
            "query_expansion": "llm" if expansion else "none",
        }
        if expansion_error:
            self.last_retrieval_info["expansion_error"] = expansion_error
        if expansion:
            self.last_retrieval_info["expanded_terms"] = expansion
        return bundle

    @staticmethod
    def _format_entry(entry: Dict[str, Any]) -> str:
        metadata = entry.get("metadata", {})
        lines = [
            f"**{entry['title']}** "
            f"[{entry['knowledge_type']}, Tier {entry['tier']}]",
            f"- Summary: {entry['summary']}",
        ]
        if metadata.get("when_to_use"):
            lines.append(f"- Use when: {metadata['when_to_use']}")
        if metadata.get("when_not_to_use"):
            lines.append(f"- Avoid when: {metadata['when_not_to_use']}")
        if metadata.get("install"):
            lines.append(f"- Setup: {metadata['install']}")
        if metadata.get("interface"):
            lines.append(f"- Interface: {metadata['interface']}")
        if metadata.get("validation_checks"):
            lines.append("- Validation: " + "; ".join(metadata["validation_checks"]))
        if metadata.get("reference"):
            lines.append(f"- Evidence: {metadata['reference']}")
        if entry["knowledge_type"] == "literature":
            lines.append(
                f"- Source: {metadata.get('venue', '')} {metadata.get('year', '')}; "
                f"{metadata.get('citations', 0)} citations"
            )
        return "\n".join(lines)

    def format_bundle(
        self,
        bundle: Dict[str, List[Dict[str, Any]]],
        max_chars: int = 12000,
    ) -> str:
        headings = {
            "domain_prior": "Research priors and validity constraints",
            "method_tool": "Canonical methods and tool knowledge",
            "tool_experience": "Engineering experience and execution guidance",
            "literature": "Literature evidence",
        }
        sections = ["## Unified scientific knowledge layer"]
        for knowledge_type in self.DEFAULT_LIMITS:
            entries = bundle.get(knowledge_type, [])
            if not entries:
                continue
            sections.append(f"\n### {headings[knowledge_type]}")
            sections.extend(self._format_entry(entry) for entry in entries)
        result = "\n\n".join(sections)
        if len(result) <= max_chars:
            return result
        marker = "\n\n...[knowledge truncated]"
        return result[: max(0, max_chars - len(marker))] + marker

    def get_context(
        self,
        query: str,
        limits: Optional[Dict[str, int]] = None,
        max_chars: int = 12000,
        use_query_expansion: Optional[bool] = None,
    ) -> str:
        return self.format_bundle(
            self.retrieve_bundle(
                query,
                limits=limits,
                use_query_expansion=use_query_expansion,
            ),
            max_chars=max_chars,
        )

    def raw_results(self, results: Iterable[Dict[str, Any]]) -> List[Dict[str, Any]]:
        return [self.get_raw_entry(result["id"]) for result in results]
