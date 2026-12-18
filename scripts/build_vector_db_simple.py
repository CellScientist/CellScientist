#!/usr/bin/env python
"""
向量库构建脚本 - 简化版，使用本地bge-m3模型

直接使用sentence-transformers加载本地模型，生成embedding后手动添加到ChromaDB，
避免ChromaDB的默认embedding function下载模型到系统盘。
"""

import os
import sys
import json
from pathlib import Path
from typing import List, Dict
from tqdm import tqdm

# 设置缓存路径到项目目录
PROJECT_ROOT = Path(__file__).parent.parent
CACHE_DIR = PROJECT_ROOT / ".cache"
os.environ["HF_HOME"] = str(CACHE_DIR / "huggingface")
os.environ["TRANSFORMERS_CACHE"] = str(CACHE_DIR / "huggingface")
os.environ["HF_HUB_OFFLINE"] = "1"  # 强制离线模式
os.environ["TRANSFORMERS_OFFLINE"] = "1"


def _embedding_source(model_name: str) -> tuple[str, bool]:
    """Resolve a model name or deployment-specific local model directory."""
    configured = os.environ.get("AI_SCIENTIST_EMBEDDING_MODEL_PATH", "").strip()
    if configured:
        return str(Path(configured).expanduser()), True
    candidate = Path(model_name).expanduser()
    if candidate.exists():
        return str(candidate), True
    return model_name, False


def _load_embedding_model(model_name: str):
    source, local_files_only = _embedding_source(model_name)
    print(f"  模型来源: {source}")
    return SentenceTransformer(source, local_files_only=local_files_only)

try:
    import chromadb
    from chromadb.config import Settings
except ImportError:
    print("Error: chromadb not installed. Run: pip install chromadb")
    sys.exit(1)

try:
    from sentence_transformers import SentenceTransformer
except ImportError:
    print("Error: sentence-transformers not installed. Run: pip install sentence-transformers")
    sys.exit(1)


def build_vector_db_local(
    papers_json: str = "knowledge_base/papers_db/papers_raw.json",
    db_path: str = "knowledge_base/papers_db",
    collection_name: str = "scrnaseq_papers",
    model_name: str = "BAAI/bge-m3",
    batch_size: int = 32,
):
    """使用本地模型构建向量数据库"""

    # 确保路径是绝对路径
    if not Path(papers_json).is_absolute():
        papers_json = PROJECT_ROOT / papers_json
    if not Path(db_path).is_absolute():
        db_path = PROJECT_ROOT / db_path

    papers_json = Path(papers_json)
    db_path = Path(db_path)

    print(f"=== 向量库构建（本地模型）===")
    print(f"论文数据: {papers_json}")
    print(f"数据库路径: {db_path}")
    print(f"Embedding模型: {model_name}")
    print(f"缓存目录: {CACHE_DIR}")
    print()

    # 加载论文数据
    print("加载论文数据...")
    if not papers_json.exists():
        print(f"Error: 论文数据文件不存在: {papers_json}")
        sys.exit(1)

    with open(papers_json) as f:
        papers = json.load(f)
    print(f"✓ 加载了 {len(papers)} 篇论文")
    print()

    # 加载embedding模型
    print(f"加载本地embedding模型: {model_name}")

    try:
        model = _load_embedding_model(model_name)
        print(f"✓ 模型加载成功 (embedding维度: {model.get_sentence_embedding_dimension()})")
    except Exception as e:
        print(f"✗ 模型加载失败: {e}")
        sys.exit(1)
    print()

    # 准备文档和metadata
    print("准备文档数据...")
    documents = []
    metadatas = []
    ids = []

    for paper in tqdm(papers, desc="处理论文"):
        paper_id = paper.get("paperId")
        if not paper_id:
            continue

        title = paper.get("title", "No title")
        abstract = paper.get("abstract", "")
        doc_text = f"{title}. {abstract}" if abstract else title

        authors = paper.get("authors", [])
        author_names = ", ".join([a.get("name", "") for a in authors[:3]])

        documents.append(doc_text)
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

    print(f"✓ 准备了 {len(documents)} 个文档")
    print()

    # 生成embeddings
    print(f"生成embeddings（批次大小: {batch_size}）...")
    embeddings = []
    for i in tqdm(range(0, len(documents), batch_size), desc="Embedding进度"):
        batch = documents[i:i+batch_size]
        batch_embeddings = model.encode(batch, show_progress_bar=False)
        embeddings.extend(batch_embeddings.tolist())
    print(f"✓ 生成了 {len(embeddings)} 个embedding向量")
    print()

    # 创建ChromaDB collection
    print("创建ChromaDB数据库...")
    db_path.mkdir(parents=True, exist_ok=True)

    client = chromadb.PersistentClient(
        path=str(db_path),
        settings=Settings(anonymized_telemetry=False),
    )

    # 删除旧collection
    try:
        client.delete_collection(name=collection_name)
        print(f"  已删除旧collection: {collection_name}")
    except Exception:
        pass

    # 创建新collection（不指定embedding function，手动提供embeddings）
    collection = client.create_collection(
        name=collection_name,
        metadata={"description": "Single-cell papers Tier 2/3", "model": model_name},
    )
    print(f"✓ Collection创建成功: {collection_name}")
    print()

    # 批量添加到数据库
    print(f"写入数据库（批次大小: {batch_size}）...")
    for i in tqdm(range(0, len(documents), batch_size), desc="写入进度"):
        batch_docs = documents[i:i+batch_size]
        batch_metas = metadatas[i:i+batch_size]
        batch_ids = ids[i:i+batch_size]
        batch_embeddings = embeddings[i:i+batch_size]

        collection.add(
            documents=batch_docs,
            metadatas=batch_metas,
            ids=batch_ids,
            embeddings=batch_embeddings,
        )

    print(f"✓ 写入完成")
    print()

    # 验证
    count = collection.count()
    print(f"=== 构建完成 ===")
    print(f"数据库路径: {db_path}")
    print(f"Collection: {collection_name}")
    print(f"文档数量: {count}")
    print()

    return collection


def test_retrieval(
    db_path: str = "knowledge_base/papers_db",
    collection_name: str = "scrnaseq_papers",
    n_results: int = 5,
):
    """测试检索效果"""

    if not Path(db_path).is_absolute():
        db_path = PROJECT_ROOT / db_path

    print(f"=== 测试检索 ===")
    print(f"数据库路径: {db_path}")

    # 加载模型（用于query embedding）
    model = _load_embedding_model(os.environ.get("AI_SCIENTIST_EMBEDDING_MODEL", "BAAI/bge-m3"))

    client = chromadb.PersistentClient(path=str(db_path))
    collection = client.get_collection(name=collection_name)

    test_queries = [
        "compositional bias disease classification single cell",
        "batch correction integration scRNA-seq",
        "trajectory inference RNA velocity",
        "spatial transcriptomics deconvolution",
    ]

    for query in test_queries:
        print(f"\nQuery: {query}")

        # 生成query embedding
        query_embedding = model.encode([query])[0].tolist()

        # 检索
        results = collection.query(
            query_embeddings=[query_embedding],
            n_results=n_results,
        )

        for i, (doc, meta) in enumerate(zip(results['documents'][0], results['metadatas'][0])):
            print(f"  [{i+1}] {meta['title']}")
            print(f"      {meta['venue']} {meta['year']}, {meta['citations']} citations, Tier {meta['tier']}")
        print()


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="构建向量数据库（本地模型）")
    parser.add_argument("--papers-json", default="knowledge_base/papers_db/papers_raw.json")
    parser.add_argument("--db-path", default="knowledge_base/papers_db")
    parser.add_argument("--collection-name", default="scrnaseq_papers")
    parser.add_argument("--model-name", default=os.environ.get("AI_SCIENTIST_EMBEDDING_MODEL", "BAAI/bge-m3"))
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--test-only", action="store_true", help="仅测试检索")
    args = parser.parse_args()

    if args.test_only:
        test_retrieval(db_path=args.db_path, collection_name=args.collection_name)
    else:
        build_vector_db_local(
            papers_json=args.papers_json,
            db_path=args.db_path,
            collection_name=args.collection_name,
            model_name=args.model_name,
            batch_size=args.batch_size,
        )
        print("\n测试检索效果...")
        test_retrieval(db_path=args.db_path, collection_name=args.collection_name)
