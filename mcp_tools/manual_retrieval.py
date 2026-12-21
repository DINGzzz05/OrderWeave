"""Page-aware retrieval for the TechManualQA pilot and independently supplied manuals."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import logging
import re
import subprocess
import threading
import time
import unicodedata
from pathlib import Path
from typing import TYPE_CHECKING

from mcp_tools.hybrid_retrieval import BM25Index, CANDIDATE_K, reciprocal_rank_fusion

if TYPE_CHECKING:
    from mcp_tools.dashscope_embedding import DashScopeManualEmbedding

logger = logging.getLogger(__name__)

DATA_ROOT = Path(__file__).resolve().parents[1] / "evaluation" / "data" / "techmanualqa"
QA_FILE = "TechManualQA_700.jsonl"
VEHICLE_MANUALS = ("ford_mach_e.pdf", "tesla_model_s.pdf")
MODES = ("bm25", "dense", "hybrid")
CORPORA = ("manuals", "preview")
MANUAL_TOOL = "search_product_manual"


def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as file:
        return [json.loads(line) for line in file if line.strip()]


def qa_page(row: dict) -> int | None:
    page = str(row.get("gt_page_number", ""))
    return int(page) if page.isascii() and page.isdecimal() and int(page) > 0 else None


def normalize_text(text: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def preview_passages(questions: list[dict], doc_ids: set[str]) -> list[dict]:
    """Expose licensed answer excerpts as an inspectable demo, outside the benchmark corpus."""
    passages = []
    seen = set()
    for row in questions:
        doc_id, page = row["doc_id"], qa_page(row)
        if doc_id not in doc_ids or page is None or row["category"] == "Unanswerable":
            continue
        content = row["gt_answer_snippet"].replace("\\n", "\n").strip()
        key = (doc_id, page, normalize_text(content))
        if not content or key in seen:
            continue
        seen.add(key)
        passages.append({"evidence_id": row["question_id"], "doc_id": doc_id, "page": page,
                         "title": doc_id.removesuffix(".pdf").replace("_", " "),
                         "content": content, "source_kind": "benchmark_excerpt"})
    return passages


def pdf_pages(path: Path) -> list[str]:
    """Keep physical PDF page numbers, including any blank pages."""
    text = subprocess.check_output(["pdftotext", "-layout", "-enc", "UTF-8", str(path), "-"],
                                   encoding="utf-8", timeout=180)
    return text.removesuffix("\f").split("\f")


def page_chunks(text: str, max_words: int = 180, overlap: int = 30) -> list[str]:
    if max_words <= overlap or overlap < 0:
        raise ValueError("Chunk length must exceed the non-negative overlap")
    # Join line wraps and keep paragraphs/sentences as preferred chunk boundaries.
    text = re.sub(r"(?<=\w)-\s*\n\s*(?=\w)", "", text)
    units = re.split(r"\n\s*\n|(?<=[.!?])\s+(?=[A-Z])", text.strip())
    words, ends = [], []
    for unit in units:
        words.extend(unit.split())
        ends.append(len(words))
    chunks = []
    start = 0
    while start < len(words):
        limit = min(start + max_words, len(words))
        end = max((end for end in ends if start + max_words // 2 <= end <= limit), default=limit)
        chunks.append(" ".join(words[start:end]))
        if end >= len(words):
            break
        start = max(start + 1, end - overlap)
    return chunks


def manual_passages(path: Path, pages: list[str]) -> list[dict]:
    title = path.stem.replace("_", " ")
    return [
        {"evidence_id": f"{path.stem}:p{page}:{number}", "doc_id": path.name, "page": page,
         "title": title, "content": chunk, "source_kind": "manual_pdf"}
        for page, text in enumerate(pages, 1)
        for number, chunk in enumerate(page_chunks(text), 1)
    ]


class ManualReranker:
    """Share a single local Qwen worker across manual searches in this process."""

    def __init__(self):
        self._lock = threading.Lock()
        self._worker = None
        self._retry_after = 0.0

    def score(self, query, items):
        from mcp_tools.qwen_reranker import QwenReranker

        with self._lock:
            if time.monotonic() < self._retry_after:
                raise RuntimeError("Manual reranker cooling down")
            if self._worker is None:
                self._worker = QwenReranker(instruction=(
                    "Given a product support question, retrieve passages from the product manual "
                    "that directly answer the question, even when the languages differ."))
            try:
                return self._worker.score(query, items)
            except Exception:
                self._worker.close()
                self._worker = None
                self._retry_after = time.monotonic() + 60
                raise


MANUAL_RERANKER = ManualReranker()
LEXICAL_POOL = ThreadPoolExecutor(max_workers=4, thread_name_prefix="manual-bm25")
RRF_CANDIDATES = 10


class ManualRetriever:
    def __init__(self, passages: list[dict], cache_dir: Path, mode: str, *, collection=None,
                 cloud_embedding: DashScopeManualEmbedding | None = None, reranker=None):
        self.reranker = reranker
        if mode not in MODES or not passages:
            raise ValueError("Provide passages and choose bm25, dense or hybrid")
        self.passages = passages
        # Chroma scalar metadata cannot represent the complete heading/page lists.
        self.provenance = {
            row["evidence_id"]: {field: row[field] for field in ("source_pages", "heading_path", "element_types")
                                 if field in row}
            for row in passages
        }
        self.positions = {}
        for i, row in enumerate(passages):
            self.positions.setdefault(row["doc_id"], []).append(i)
        self.mode = mode
        self.bm25 = BM25Index(passages) if mode != "dense" else None
        self.collection = collection
        self.cloud_embedding = cloud_embedding
        self.encoder = self.vectors = None
        if mode != "bm25" and collection is None:
            import numpy as np
            from chromadb.utils.embedding_functions import ONNXMiniLM_L6_V2

            self.encoder = ONNXMiniLM_L6_V2()
            # Exact cosine search is a reproducible dense baseline for this corpus size.
            content = [f"{row['title']}\n{row['content']}" for row in passages]
            digest = hashlib.sha256(json.dumps(content, ensure_ascii=False).encode()).hexdigest()[:20]
            cache = cache_dir / f"minilm-{digest}.npy"
            if cache.is_file():
                self.vectors = np.load(cache, allow_pickle=False)
            else:
                self.vectors = np.asarray(self.encoder(content), dtype=np.float32)
                cache_dir.mkdir(parents=True, exist_ok=True)
                from tempfile import NamedTemporaryFile

                with NamedTemporaryFile(dir=cache_dir, delete=False) as file:
                    np.save(file, self.vectors, allow_pickle=False)
                    staged = Path(file.name)
                staged.replace(cache)

    def search(self, query: str, top_k: int = 5, doc_id: str | None = None, *, keywords=None) -> list[dict]:
        if not query.strip() or top_k < 1:
            raise ValueError("Provide a non-empty query and a positive top_k")
        positions = self.positions.get(doc_id, []) if doc_id is not None else list(range(len(self.passages)))
        if not positions:
            return []
        recall_k = max(top_k, CANDIDATE_K) if self.mode == "hybrid" else top_k
        pending = None
        if self.bm25 is not None:
            allowed = {self.passages[i]["evidence_id"] for i in positions}
            if self.mode == "bm25":
                return self.bm25.search(keywords or query, recall_k, allowed)
            pending = LEXICAL_POOL.submit(self.bm25.search, keywords or query, recall_k, allowed)
        try:
            dense = self._dense(query, positions, doc_id, recall_k)
        except Exception as exc:
            lexical = pending.result() if pending else []
            if self.mode != "hybrid" or not lexical:
                raise
            logger.warning("Manual dense retrieval failed, using filtered BM25: %s", type(exc).__name__)
            return [dict(item, degraded=True) for item in lexical[:top_k]]
        if self.mode != "hybrid":
            return dense
        lexical = pending.result()
        if self.reranker is None:
            return reciprocal_rank_fusion(dense, lexical, top_k)

        from mcp_tools.qwen_reranker import validate_scores
        candidates = reciprocal_rank_fusion(dense, lexical, max(top_k, RRF_CANDIDATES))
        if not candidates:
            return []
        try:
            scores = validate_scores(self.reranker.score(query, candidates), len(candidates))
        except Exception as exc:
            logger.warning("Manual rerank failed, using RRF order: %s", type(exc).__name__)
            return [dict(item, degraded=True, reranked=False) for item in candidates[:top_k]]
        # Python's stable sort preserves RRF order for equal scores.
        order = sorted(range(len(candidates)), key=lambda i: -scores[i])
        return [dict(candidates[i], score=scores[i], rerank_score=scores[i], reranked=True,
                     rrf_rank=i + 1) for i in order[:top_k]]

    def _dense(self, query, positions, doc_id, recall_k):
        if self.collection is not None and hasattr(self.collection, "search") and not hasattr(self.collection, "query"):
            return self.collection.search(query, doc_id, recall_k)
        if self.collection is not None:
            text = query.strip()
            query_input = ({"query_embeddings": self.cloud_embedding([text])} if self.cloud_embedding is not None
                           else {"query_texts": [text]})
            result = self.collection.query(
                **query_input, n_results=min(recall_k, len(positions)),
                where={"doc_id": doc_id} if doc_id is not None else None,
                include=["documents", "metadatas", "distances"],
            )
            dense = [
                {**metadata, **self.provenance.get(key, {}), "evidence_id": key, "content": content, "score": 1 - distance,
                 "dense_score": 1 - distance, "retrieval_mode": "dense"}
                for key, content, metadata, distance in zip(
                    result["ids"][0], result["documents"][0], result["metadatas"][0], result["distances"][0],
                )
            ]
            return dense
        import numpy as np

        query_vector = np.asarray(self.encoder([query.strip()])[0], dtype=np.float32)
        scores = self.vectors[positions] @ query_vector
        order = np.argsort(-scores, kind="stable")[:recall_k]
        dense = [{**self.passages[positions[i]], "score": float(scores[i]), "dense_score": float(scores[i]),
                  "retrieval_mode": "dense"} for i in order]
        return dense


def manual_collection(passages: list[dict], host: str, port: int, *, build: bool = False,
                      cloud_embedding: DashScopeManualEmbedding | None = None):
    from core.pg_storage import enabled
    if enabled():
        from mcp_tools.pg_manual import ManualIndex
        if not passages or any(r.get("source_kind") != "manual_pdf" for r in passages):
            raise ValueError("Expected manual PDF passages")
        return ManualIndex(passages, cloud_embedding, build)
    import chromadb
    from chromadb.utils.embedding_functions import ONNXMiniLM_L6_V2

    if not passages or any(row.get("source_kind") != "manual_pdf" for row in passages):
        raise ValueError("Chroma requires independent manual PDF passages")
    # Keep each corpus revision addressable so readers can finish against the previous index.
    digest = hashlib.sha256(json.dumps(passages, ensure_ascii=False, sort_keys=True).encode()).hexdigest()[:24]
    index_tag = cloud_embedding.index_tag if cloud_embedding is not None else "minilm"
    name = f"orderweave-manuals-{index_tag}-{digest}"
    client = chromadb.HttpClient(host=host, port=port, settings=chromadb.Settings(anonymized_telemetry=False))
    encoder = cloud_embedding if cloud_embedding is not None else ONNXMiniLM_L6_V2()
    # Cloud vectors are encoded explicitly on both paths. Keep Chroma's implicit encoder disabled.
    collection_encoder = None if cloud_embedding is not None else encoder
    if build:
        collection = client.get_or_create_collection(
            name, embedding_function=collection_encoder, metadata={"hnsw:space": "cosine"},
        )
        if collection.count() != len(passages):
            for start in range(0, len(passages), 128):
                rows = passages[start:start + 128]
                if cloud_embedding is not None:
                    ids = [row["evidence_id"] for row in rows]
                    existing = set(collection.get(ids=ids, include=[])["ids"])
                    rows = [row for row in rows if row["evidence_id"] not in existing]
                    if not rows:
                        continue
                collection.upsert(
                    ids=[row["evidence_id"] for row in rows],
                    documents=[row["content"] for row in rows],
                    metadatas=[{key: row[key] for key in ("doc_id", "page", "title", "source_kind")} for row in rows],
                    embeddings=encoder([f"{row['title']}\n{row['content']}" for row in rows]),
                )
                logger.info("Manual index %s: checked %d/%d fragments", name, min(start + 128, len(passages)),
                            len(passages))
    else:
        collection = client.get_collection(name, embedding_function=collection_encoder)
    if collection.count() != len(passages):
        raise RuntimeError(f"Manual Chroma collection {name} is incomplete")
    return collection


def manual_tool(path: Path, *, cloud_embedding: DashScopeManualEmbedding | None = None,
                chroma_host: str = "127.0.0.1", chroma_port: int = 8002):
    from mcp_tools.dashscope_embedding import manual_embedding_from_env

    passages = read_jsonl(path)
    if not passages or any(item.get("source_kind") != "manual_pdf" for item in passages):
        raise ValueError("The Agent tool requires independent manual passages. Preview excerpts are for inspection.")
    if cloud_embedding is None:
        cloud_embedding = manual_embedding_from_env()
    collection = manual_collection(passages, chroma_host, chroma_port, cloud_embedding=cloud_embedding)
    retriever = ManualRetriever(passages, path.parent / "vectors", "hybrid", collection=collection,
                                cloud_embedding=cloud_embedding, reranker=MANUAL_RERANKER)

    from mcp_tools.manual_pipeline import make_manual_spec
    return make_manual_spec(path, passages, retriever)
