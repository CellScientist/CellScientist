#!/usr/bin/env python
"""
构建 Tier 2/3 论文向量数据库

数据源策略：
- Tier 2: 高质量综述/benchmark研究（2022-2026，顶刊，高引用）
- Tier 3: 近期前沿工作（2023-2026，顶刊/顶会）

质量过滤：
- Venue白名单：Nature Methods, Nature Medicine, Nature Biotechnology,
  Nature Communications, Cell, Genome Biology, Genome Research,
  NeurIPS, ICML, ICLR, AAAI (computational biology track)
- 引用数阈值：Tier 2 > 50, Tier 3 > 5
- 单细胞相关关键词覆盖

向量数据库：ChromaDB（本地持久化）
Embedding方案：优先OpenAI API（快速启动），可选本地bge-m3（成本优化）
"""

import os
import sys
import json
import time
import warnings
from pathlib import Path
from typing import List, Dict, Optional
import requests
from tqdm import tqdm

# 重定向ChromaDB和HuggingFace的缓存目录到项目目录，避免占用系统盘
PROJECT_ROOT = Path(__file__).parent.parent
CACHE_DIR = PROJECT_ROOT / ".cache"
CACHE_DIR.mkdir(exist_ok=True)

# 设置环境变量
os.environ["CHROMA_CACHE_DIR"] = str(CACHE_DIR / "chroma")
os.environ["HF_HOME"] = str(CACHE_DIR / "huggingface")
os.environ["TRANSFORMERS_CACHE"] = str(CACHE_DIR / "huggingface")

# 检查是否有OpenAI API key（用于embedding）
try:
    import openai
    HAS_OPENAI = True
except ImportError:
    HAS_OPENAI = False
    print("Warning: openai not installed. Will use local embedding if available.")

try:
    import chromadb
    from chromadb.config import Settings
    HAS_CHROMADB = True
except ImportError:
    HAS_CHROMADB = False
    print("Error: chromadb not installed. Run: pip install chromadb")
    sys.exit(1)


class PaperDatabaseBuilder:
    """Tier 2/3 论文数据库构建器"""

    # Tier 2/3 venue白名单（顶刊+顶会）
    TIER2_VENUES = [
        "Nature Methods",
        "Nature Biotechnology",
        "Nature Medicine",
        "Genome Biology",
        "Genome Research",
        "Cell",
        "Cell Systems",
    ]

    TIER3_VENUES = [
        "Nature Communications",
        "Cell Reports",
        "Bioinformatics",
        "Nucleic Acids Research",
        "NeurIPS",
        "ICML",
        "ICLR",
        "AAAI",
    ]

    # 单细胞领域核心关键词（多组合覆盖子领域）
    SEARCH_QUERIES = [
        # 基础方法
        "single cell RNA-seq analysis methods",
        "scRNA-seq computational methods",
        "single cell transcriptomics machine learning",

        # 数据整合与批次校正
        "single cell data integration batch correction",
        "scRNA-seq batch effect removal",

        # 细胞类型注释
        "single cell annotation cell type identification",
        "automatic cell type annotation scRNA-seq",

        # 轨迹推断
        "trajectory inference pseudotime single cell",
        "RNA velocity single cell dynamics",

        # 空间转录组
        "spatial transcriptomics analysis methods",
        "spatial single cell sequencing",

        # 多组学
        "single cell multimodal multi-omics integration",
        "scRNA-seq scATAC-seq integration",

        # 疾病与临床应用
        "single cell disease classification cancer",
        "scRNA-seq clinical applications immune cells",

        # 细胞互作
        "cell-cell communication ligand receptor single cell",
        "cell interaction inference scRNA-seq",

        # 深度学习方法
        "deep learning single cell RNA-seq",
        "variational autoencoder scRNA-seq",
        "graph neural network single cell",
        "transformer single cell",

        # Benchmark与综述
        "single cell benchmark comparison evaluation",
        "scRNA-seq methods review survey",

        # 表观组学
        "single cell ATAC-seq chromatin accessibility",
        "single cell epigenetics",

        # 蛋白组学
        "CITE-seq protein RNA single cell",
        "single cell proteomics",
    ]

    def __init__(
        self,
        output_dir: str = "knowledge_base/papers_db",
        s2_api_key: Optional[str] = None,
        openai_api_key: Optional[str] = None,
        openai_base_url: Optional[str] = None,
    ):
        # 确保output_dir使用绝对路径，并且在项目目录下
        if not Path(output_dir).is_absolute():
            # 默认放在ai-scientist-v2项目根目录下
            project_root = Path(__file__).parent.parent
            self.output_dir = project_root / output_dir
        else:
            self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        self.s2_api_key = s2_api_key or os.getenv("S2_API_KEY")
        if not self.s2_api_key:
            warnings.warn("No S2_API_KEY found. Rate limit: 10 requests/5min")

        # Embedding配置（优先使用OpenAI API，可选本地sentence-transformers）
        self.openai_api_key = openai_api_key or os.getenv("OPENAI_API_KEY")
        self.openai_base_url = openai_base_url or os.getenv("OPENAI_BASE_URL")

        # 尝试加载本地embedding模型作为fallback
        self.local_embedder = None
        if not self.openai_api_key:
            print("No OpenAI API key found, trying local embedding model...")
            try:
                from sentence_transformers import SentenceTransformer
                # 优先使用已有的bge-m3，fallback到轻量级模型
                model_name = "BAAI/bge-m3"
                print(f"Loading local embedding model: {model_name}")
                self.local_embedder = SentenceTransformer(model_name)
                print(f"✓ Local embedder loaded (dim={self.local_embedder.get_sentence_embedding_dimension()})")
            except Exception as e:
                print(f"✗ Failed to load local embedder: {e}")
                print("Will proceed without embedding (database will be text-only for now)")

        # 用于去重的paper ID集合
        self.seen_paper_ids = set()

        # 临时存储抓取的论文（JSON格式）
        self.papers_cache = []

    def search_semantic_scholar(
        self,
        query: str,
        year_filter: str = "2022-",
        limit: int = 100,
    ) -> List[Dict]:
        """调用Semantic Scholar API检索论文"""
        headers = {}
        if self.s2_api_key:
            headers["X-API-KEY"] = self.s2_api_key

        params = {
            "query": query,
            "year": year_filter,
            "limit": limit,
            "fields": "paperId,title,authors,venue,year,abstract,citationCount,publicationDate,fieldsOfStudy",
        }

        try:
            response = requests.get(
                "https://api.semanticscholar.org/graph/v1/paper/search",
                headers=headers,
                params=params,
                timeout=30,
            )
            response.raise_for_status()
            result = response.json()

            papers = result.get("data", [])
            print(f"  Query: '{query[:60]}...' -> {len(papers)} results")

            # Rate limit尊重
            time.sleep(1.5 if self.s2_api_key else 3.0)

            return papers

        except requests.exceptions.RequestException as e:
            print(f"  Error querying Semantic Scholar: {e}")
            return []

    def filter_by_venue_and_citations(
        self,
        papers: List[Dict],
        min_citations: int = 5,
        tier2_threshold: int = 50,
    ) -> List[Dict]:
        """根据venue和引用数过滤论文，并打上tier标签"""
        filtered = []

        for paper in papers:
            paper_id = paper.get("paperId")
            if not paper_id or paper_id in self.seen_paper_ids:
                continue

            venue = paper.get("venue", "")
            citation_count = paper.get("citationCount", 0)

            # 跳过引用数过低的论文
            if citation_count < min_citations:
                continue

            # 判断tier
            tier = None
            if any(v in venue for v in self.TIER2_VENUES):
                if citation_count >= tier2_threshold:
                    tier = 2
                else:
                    tier = 3  # 顶刊但引用数不够tier2阈值，降级为tier3
            elif any(v in venue for v in self.TIER3_VENUES):
                tier = 3

            if tier is not None:
                paper["tier"] = tier
                self.seen_paper_ids.add(paper_id)
                filtered.append(paper)

        return filtered

    def collect_papers(
        self,
        target_count: int = 1000,
        tier2_min_citations: int = 50,
        tier3_min_citations: int = 5,
    ) -> List[Dict]:
        """批量收集论文"""
        print(f"开始收集论文，目标: {target_count}篇")
        print(f"Tier 2阈值: 引用>{tier2_min_citations}, Tier 3阈值: 引用>{tier3_min_citations}")
        print(f"搜索查询数: {len(self.SEARCH_QUERIES)}")
        print("=" * 80)

        all_papers = []

        for query in tqdm(self.SEARCH_QUERIES, desc="搜索进度"):
            if len(all_papers) >= target_count:
                print(f"\n已达到目标数量 {target_count}，停止搜索")
                break

            # 搜索论文
            papers = self.search_semantic_scholar(
                query=query,
                year_filter="2022-",  # 2022年至今
                limit=100,
            )

            # 过滤并打tier标签
            filtered = self.filter_by_venue_and_citations(
                papers,
                min_citations=tier3_min_citations,
                tier2_threshold=tier2_min_citations,
            )

            all_papers.extend(filtered)

            print(f"  筛选后: {len(filtered)}篇 (累计: {len(all_papers)}篇, "
                  f"Tier2: {sum(1 for p in all_papers if p.get('tier')==2)}, "
                  f"Tier3: {sum(1 for p in all_papers if p.get('tier')==3)})")

        print("=" * 80)
        print(f"收集完成: 共{len(all_papers)}篇论文")
        print(f"  Tier 2: {sum(1 for p in all_papers if p.get('tier')==2)}篇")
        print(f"  Tier 3: {sum(1 for p in all_papers if p.get('tier')==3)}篇")

        self.papers_cache = all_papers
        return all_papers

    def save_papers_json(self, filename: str = "papers_raw.json"):
        """保存原始论文JSON（用于调试和增量更新）"""
        output_path = self.output_dir / filename
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(self.papers_cache, f, indent=2, ensure_ascii=False)
        print(f"原始论文数据已保存到: {output_path}")

    def build_chromadb(
        self,
        collection_name: str = "scrnaseq_papers",
        embedding_model: str = "text-embedding-3-large",
        use_openai: bool = True,
    ):
        """构建ChromaDB向量数据库"""
        if not self.papers_cache:
            print("Error: 没有论文数据可以建库，请先运行collect_papers()")
            return

        print(f"\n构建ChromaDB向量数据库...")
        print(f"  Collection: {collection_name}")
        print(f"  Embedding模型: {embedding_model if use_openai else 'default (sentence-transformers)'}")
        print(f"  论文数量: {len(self.papers_cache)}")

        # 初始化ChromaDB client
        client = chromadb.PersistentClient(
            path=str(self.output_dir),
            settings=Settings(anonymized_telemetry=False),
        )

        # 删除已存在的collection（避免重复）
        try:
            client.delete_collection(name=collection_name)
            print(f"  已删除旧collection: {collection_name}")
        except Exception:
            pass

        # 创建新collection
        if use_openai and self.openai_api_key:
            # 使用OpenAI embedding function
            from chromadb.utils.embedding_functions import OpenAIEmbeddingFunction

            embedding_fn = OpenAIEmbeddingFunction(
                api_key=self.openai_api_key,
                api_base=self.openai_base_url,
                model_name=embedding_model,
            )
            collection = client.create_collection(
                name=collection_name,
                embedding_function=embedding_fn,
                metadata={"description": "Single-cell papers Tier 2/3"},
            )
        else:
            # 使用默认embedding（sentence-transformers）
            collection = client.create_collection(
                name=collection_name,
                metadata={"description": "Single-cell papers Tier 2/3"},
            )

        # 准备数据
        documents = []
        metadatas = []
        ids = []

        for paper in tqdm(self.papers_cache, desc="准备embedding数据"):
            paper_id = paper.get("paperId")
            title = paper.get("title", "No title")
            abstract = paper.get("abstract", "")

            # 文档内容：标题 + 摘要
            doc_text = f"{title}. {abstract}" if abstract else title
            documents.append(doc_text)

            # Metadata
            authors = paper.get("authors", [])
            author_names = ", ".join([a.get("name", "") for a in authors[:3]])  # 只取前3个作者

            metadatas.append({
                "title": title,
                "authors": author_names,
                "venue": paper.get("venue", ""),
                "year": paper.get("year", 0),
                "citations": paper.get("citationCount", 0),
                "tier": paper.get("tier", 3),
                "paper_id": paper_id,
                "publication_date": paper.get("publicationDate", ""),
            })

            ids.append(paper_id)

        # 批量添加到ChromaDB（分批，避免单次请求过大）
        batch_size = 100
        for i in tqdm(range(0, len(documents), batch_size), desc="写入ChromaDB"):
            batch_docs = documents[i:i+batch_size]
            batch_metas = metadatas[i:i+batch_size]
            batch_ids = ids[i:i+batch_size]

            collection.add(
                documents=batch_docs,
                metadatas=batch_metas,
                ids=batch_ids,
            )

            # 避免OpenAI API rate limit
            if use_openai:
                time.sleep(0.5)

        print(f"✓ ChromaDB构建完成")
        print(f"  存储路径: {self.output_dir}")
        print(f"  Collection: {collection_name}")
        print(f"  文档数: {collection.count()}")

        return collection

    def test_retrieval(self, collection_name: str = "scrnaseq_papers", n_results: int = 5):
        """测试检索效果"""
        client = chromadb.PersistentClient(path=str(self.output_dir))
        collection = client.get_collection(name=collection_name)

        test_queries = [
            "compositional bias disease classification single cell",
            "batch correction integration scRNA-seq",
            "trajectory inference RNA velocity",
            "spatial transcriptomics deconvolution",
        ]

        print(f"\n测试检索效果 (top-{n_results}):")
        print("=" * 80)

        for query in test_queries:
            print(f"\nQuery: {query}")
            results = collection.query(
                query_texts=[query],
                n_results=n_results,
            )

            for i, (doc, meta) in enumerate(zip(results['documents'][0], results['metadatas'][0])):
                print(f"  [{i+1}] {meta['title']}")
                print(f"      {meta['venue']} {meta['year']}, {meta['citations']} citations, Tier {meta['tier']}")
                print(f"      {doc[:150]}...")
            print()


def main():
    import argparse
    parser = argparse.ArgumentParser(description="构建Tier 2/3论文向量数据库")
    parser.add_argument("--target-count", type=int, default=1000, help="目标论文数量")
    parser.add_argument("--tier2-citations", type=int, default=50, help="Tier 2最低引用数")
    parser.add_argument("--tier3-citations", type=int, default=5, help="Tier 3最低引用数")
    parser.add_argument("--skip-collect", action="store_true", help="跳过收集，直接从papers_raw.json加载")
    parser.add_argument("--embedding-model", default="text-embedding-3-large", help="OpenAI embedding模型")
    parser.add_argument("--use-local-embedding", action="store_true", help="使用本地sentence-transformers而非OpenAI")
    parser.add_argument("--test-only", action="store_true", help="仅测试检索，不重新构建")
    args = parser.parse_args()

    builder = PaperDatabaseBuilder()

    if args.test_only:
        print("测试模式：仅运行检索测试")
        builder.test_retrieval()
        return

    # 步骤1: 收集论文
    if args.skip_collect:
        print("跳过收集步骤，从缓存加载...")
        cache_file = builder.output_dir / "papers_raw.json"
        if cache_file.exists():
            with open(cache_file, "r") as f:
                builder.papers_cache = json.load(f)
            print(f"从 {cache_file} 加载了 {len(builder.papers_cache)} 篇论文")
        else:
            print(f"Error: 缓存文件 {cache_file} 不存在")
            return
    else:
        builder.collect_papers(
            target_count=args.target_count,
            tier2_min_citations=args.tier2_citations,
            tier3_min_citations=args.tier3_citations,
        )
        builder.save_papers_json()

    # 步骤2: 构建ChromaDB
    builder.build_chromadb(
        embedding_model=args.embedding_model,
        use_openai=not args.use_local_embedding,
    )

    # 步骤3: 测试检索
    builder.test_retrieval()

    print("\n✓ 全部完成！")
    print(f"  论文库路径: {builder.output_dir}")
    print(f"  可通过 domain_knowledge.py 中的 search_papers() 方法检索")


if __name__ == "__main__":
    main()
