"""
医学知识库

功能：
1. 文档向量化和存储
2. 语义检索
3. 知识库管理

Windows兼容：优先使用Milvus Lite，不可用时自动降级到内存向量检索
"""
import json
import pickle
from pathlib import Path
from typing import List, Dict, Any, Optional
from loguru import logger
import numpy as np
from sentence_transformers import SentenceTransformer

MILVUS_AVAILABLE = False
try:
    from pymilvus import MilvusClient
    MILVUS_AVAILABLE = True
except Exception:
    logger.warning("Milvus Lite not available on this platform, using in-memory vector search")


class InMemoryVectorStore:
    """内存向量存储（Milvus Lite不可用时的降级方案）"""

    def __init__(self, db_path: str, embedding_dim: int):
        self.db_path = db_path
        self.embedding_dim = embedding_dim
        self.vectors = []
        self.contents = []
        self.metadatas = []
        self._next_id = 0
        self._load_from_disk()

    def _persist_path(self):
        return Path(self.db_path).with_suffix('.pkl')

    def _load_from_disk(self):
        p = self._persist_path()
        if p.exists():
            try:
                with open(p, 'rb') as f:
                    data = pickle.load(f)
                self.vectors = data.get('vectors', [])
                self.contents = data.get('contents', [])
                self.metadatas = data.get('metadatas', [])
                self._next_id = data.get('next_id', 0)
                logger.info(f"Loaded {len(self.vectors)} vectors from {p}")
            except Exception as e:
                logger.warning(f"Failed to load vector store: {e}")

    def _save_to_disk(self):
        p = self._persist_path()
        p.parent.mkdir(parents=True, exist_ok=True)
        with open(p, 'wb') as f:
            pickle.dump({
                'vectors': self.vectors,
                'contents': self.contents,
                'metadatas': self.metadatas,
                'next_id': self._next_id,
            }, f)
        logger.debug(f"Saved {len(self.vectors)} vectors to {p}")

    def insert(self, data: List[Dict[str, Any]]):
        for item in data:
            self.vectors.append(item['vector'])
            self.contents.append(item['content'])
            self.metadatas.append(item['metadata'])
            self._next_id += 1
        self._save_to_disk()

    def search(self, query_vector: List[float], top_k: int = 5, filter_expr: Optional[str] = None) -> List[List[Dict]]:
        if not self.vectors:
            return [[]]

        vectors_np = np.array(self.vectors, dtype=np.float32)
        query_np = np.array(query_vector, dtype=np.float32)

        norms = np.linalg.norm(vectors_np, axis=1, keepdims=True)
        norms = np.where(norms == 0, 1, norms)
        vectors_normed = vectors_np / norms

        query_norm = np.linalg.norm(query_np)
        if query_norm == 0:
            return [[]]
        query_normed = query_np / query_norm

        similarities = np.dot(vectors_normed, query_normed)

        results = []
        for idx in np.argsort(-similarities):
            metadata_str = self.metadatas[idx]

            if filter_expr and not self._match_filter(metadata_str, filter_expr):
                continue

            distance = 1 - similarities[idx]
            results.append({
                "id": idx,
                "distance": float(distance),
                "entity": {
                    "content": self.contents[idx],
                    "metadata": metadata_str,
                }
            })
            if len(results) >= top_k:
                break

        return [results]

    def _match_filter(self, metadata_str: str, filter_expr: str) -> bool:
        try:
            if 'like' in filter_expr:
                import re
                match = re.search(r'\\"(\w+)\\".*?\\"(\w+)\\"', filter_expr)
                if match:
                    key = match.group(1)
                    value = match.group(2)
                    return f'"{key}": "{value}"' in metadata_str
            return True
        except Exception:
            return True

    def has_collection(self) -> bool:
        return len(self.vectors) > 0

    def count(self) -> int:
        return len(self.vectors)


class MedicalKnowledgeBase:
    """医学知识库"""

    _instance = None

    def __new__(cls, *args, **kwargs):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(
        self,
        db_path: str = "./knowledge/data/milvus_lite.db",
        collection_name: str = "medical_knowledge",
        embedding_model: str = "BAAI/bge-small-zh-v1.5"
    ):
        if hasattr(self, '_initialized'):
            return

        self.db_path = db_path
        self.collection_name = collection_name

        Path(db_path).parent.mkdir(parents=True, exist_ok=True)

        local_model_path = Path.home() / ".cache" / "huggingface" / "hub" / "models--BAAI--bge-small-zh-v1.5" / "snapshots"

        if local_model_path.exists():
            snapshots = sorted(local_model_path.iterdir(), key=lambda p: p.stat().st_mtime, reverse=True)
            if snapshots:
                model_path = str(snapshots[0])
                logger.info(f"Loading embedding model from local cache: {model_path}")
                self.embedding_model = SentenceTransformer(model_path, device='cpu')
            else:
                logger.info(f"Loading embedding model: {embedding_model}")
                self.embedding_model = SentenceTransformer(embedding_model, device='cpu')
        else:
            logger.info(f"Loading embedding model: {embedding_model}")
            self.embedding_model = SentenceTransformer(embedding_model, device='cpu')

        self.embedding_dim = self.embedding_model.get_sentence_embedding_dimension()
        logger.info(f"Embedding model loaded (dimension={self.embedding_dim})")

        if MILVUS_AVAILABLE:
            try:
                logger.info(f"Connecting to Milvus Lite: {db_path}")
                self.milvus_client = MilvusClient(db_path)
                if not self.milvus_client.has_collection(collection_name):
                    logger.info(f"Creating collection: {collection_name}")
                    self.milvus_client.create_collection(
                        collection_name=collection_name,
                        dimension=self.embedding_dim,
                        metric_type="COSINE",
                        auto_id=True
                    )
                else:
                    logger.info(f"Collection already exists: {collection_name}")
                self._use_milvus = True
                logger.info("Using Milvus Lite as vector store")
            except Exception as e:
                logger.warning(f"Milvus Lite failed: {e}, falling back to in-memory store")
                self.milvus_client = InMemoryVectorStore(db_path, self.embedding_dim)
                self._use_milvus = False
                logger.info("Using in-memory vector store (Windows compatible)")
        else:
            self.milvus_client = InMemoryVectorStore(db_path, self.embedding_dim)
            self._use_milvus = False
            logger.info("Using in-memory vector store (Milvus Lite not available)")

        self._initialized = True

    def _chunk_text(self, text: str, chunk_size: int = 1024, overlap: int = 100) -> List[str]:
        if len(text) <= chunk_size:
            return [text]

        chunks = []
        start = 0
        while start < len(text):
            end = start + chunk_size
            chunk = text[start:end]
            chunks.append(chunk)
            start = end - overlap

        return chunks

    def add_documents(self, documents: List[Dict[str, Any]], chunk_size: int = 1024) -> int:
        if not documents:
            logger.warning("No documents to add")
            return 0

        logger.info(f"Adding {len(documents)} documents to knowledge base (chunk_size={chunk_size})...")

        all_chunks = []
        for doc in documents:
            chunks = self._chunk_text(doc["content"], chunk_size=chunk_size)
            for i, chunk in enumerate(chunks):
                metadata = doc.get("metadata", {}).copy()
                metadata["doc_id"] = doc["id"]
                metadata["chunk_id"] = i
                metadata["total_chunks"] = len(chunks)

                all_chunks.append({
                    "content": chunk,
                    "metadata": metadata
                })

        logger.info(f"Split into {len(all_chunks)} chunks")

        contents = [chunk["content"] for chunk in all_chunks]
        vectors = self.embedding_model.encode(contents, show_progress_bar=True)

        data = []
        for i, chunk in enumerate(all_chunks):
            data.append({
                "vector": vectors[i].tolist(),
                "content": chunk["content"],
                "metadata": json.dumps(chunk["metadata"], ensure_ascii=False)
            })

        if self._use_milvus:
            self.milvus_client.insert(self.collection_name, data)
        else:
            self.milvus_client.insert(data)

        logger.info(f"Successfully added {len(data)} chunks")
        return len(data)

    def search(
        self,
        query: str,
        top_k: int = 5,
        filter_type: Optional[str] = None
    ) -> List[Dict[str, Any]]:
        logger.debug(f"Searching for: {query} (top_k={top_k}, filter_type={filter_type})")

        query_vector = self.embedding_model.encode([query])[0]

        filter_expr = None
        if filter_type:
            filter_expr = f'metadata like "%\\"type\\": \\"{filter_type}\\"%"'

        try:
            if self._use_milvus:
                results = self.milvus_client.search(
                    collection_name=self.collection_name,
                    data=[query_vector.tolist()],
                    limit=top_k,
                    filter=filter_expr,
                    output_fields=["content", "metadata"]
                )
            else:
                results = self.milvus_client.search(
                    query_vector=query_vector.tolist(),
                    top_k=top_k,
                    filter_expr=filter_expr
                )
        except Exception as e:
            logger.error(f"Search failed: {e}")
            return []

        documents = []
        for hits in results:
            for hit in hits:
                try:
                    documents.append({
                        "id": hit["id"],
                        "content": hit["entity"]["content"],
                        "metadata": json.loads(hit["entity"]["metadata"]),
                        "score": 1 - hit["distance"]
                    })
                except Exception as e:
                    logger.warning(f"Failed to parse result: {e}")
                    continue

        logger.debug(f"Found {len(documents)} documents")
        return documents

    def delete_collection(self):
        if self._use_milvus:
            if self.milvus_client.has_collection(self.collection_name):
                self.milvus_client.drop_collection(self.collection_name)
                logger.info(f"Deleted collection: {self.collection_name}")
        else:
            self.milvus_client.vectors = []
            self.milvus_client.contents = []
            self.milvus_client.metadatas = []
            p = self.milvus_client._persist_path()
            if p.exists():
                p.unlink()
            logger.info("Deleted in-memory collection")

    def count_documents(self) -> int:
        try:
            if self._use_milvus:
                stats = self.milvus_client.describe_collection(self.collection_name)
                return stats.get("num_entities", 0)
            else:
                return self.milvus_client.count()
        except Exception as e:
            logger.warning(f"Failed to count documents: {e}")
            return 0
