"""Standalone local interface for comparing product manual RRF settings."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from functools import lru_cache
from hashlib import sha256
import json
import logging
from os import getenv
from pathlib import Path
import sqlite3
from core import pg_storage
from threading import Lock

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, ConfigDict, Field

from evaluation.harness.techmanualqa import aligned_questions
from mcp_tools.dashscope_embedding import manual_embedding_from_env
from mcp_tools.hybrid_retrieval import CANDIDATE_K, RRF_CONSTANT, reciprocal_rank_fusion
from mcp_tools.manual_retrieval import (
    DATA_ROOT, QA_FILE, ManualRetriever, manual_collection, pdf_pages, qa_page, read_jsonl,
)

TOP_K = 5
ORDER = "hit5 DESC, mrr DESC, hit1 DESC, id ASC"
logger = logging.getLogger(__name__)
app = FastAPI(title="OrderWeave RRF Lab")
lock = Lock()


class Settings(BaseModel):
    model_config = ConfigDict(extra="forbid")
    constant: int = Field(RRF_CONSTANT, ge=1, le=150, strict=True)
    bm25_percent: int = Field(50, ge=0, le=100, strict=True)
    candidate_k: int = Field(CANDIDATE_K, ge=5, le=50, strict=True)


class Benchmark:
    def __init__(self, root: Path):
        self.root = root
        corpus = root / "manuals_chunks.jsonl"
        corpus_bytes = corpus.read_bytes()
        self.passages = [json.loads(line) for line in corpus_bytes.splitlines() if line.strip()]
        if not self.passages or any(row.get("source_kind") != "manual_pdf" for row in self.passages):
            raise ValueError("评测需要从完整 PDF 导入的手册索引")
        doc_ids = sorted({row["doc_id"] for row in self.passages})
        by_doc = [root / "pdfs" / doc_id for doc_id in doc_ids]
        with ThreadPoolExecutor(max_workers=4) as pool:
            source_pages = dict(zip(doc_ids, pool.map(pdf_pages, by_doc)))
        reference = read_jsonl(root / QA_FILE)
        questions, self.coverage = aligned_questions(reference, source_pages)
        self.manifest = [
            (row["doc_id"], row["question_id"], row["question_text"], qa_page(row)) for row in questions
        ]
        signature = sha256()
        self.cloud_embedding = manual_embedding_from_env()
        signature.update(b"rrf-lab-v2")
        signature.update(getattr(self.cloud_embedding, "index_tag", "minilm").encode())
        signature.update(corpus_bytes)
        signature.update(json.dumps(self.manifest, ensure_ascii=False).encode())
        self.key = signature.hexdigest()
        self.manual_count = len(doc_ids)
        self.total_questions = len(reference)
        self.lexical = ManualRetriever(self.passages, root / "vectors", "bm25")
        self.dense = None

    @lru_cache(maxsize=24)
    def recall(self, channel: str, depth: int) -> list[list[dict]]:
        if channel == "bm25":
            retriever = self.lexical
        else:
            if self.dense is None:
                collection = manual_collection(
                    self.passages, getenv("CHROMA_HOST", "127.0.0.1"), int(getenv("CHROMA_PORT", "8002")),
                    cloud_embedding=self.cloud_embedding,
                )
                self.dense = ManualRetriever(self.passages, self.root / "vectors", "dense", collection=collection,
                                             cloud_embedding=self.cloud_embedding)
            retriever = self.dense
        return [
            [{"evidence_id": hit["evidence_id"], "pages": hit.get("source_pages") or [hit["page"]]}
             for hit in retriever.search(question, depth, doc_id)]
            for doc_id, _, question, _ in self.manifest
        ]

    def score(self, settings: Settings) -> dict:
        size = len(self.manifest)
        lexical = self.recall("bm25", settings.candidate_k) if settings.bm25_percent else [[]] * size
        dense = self.recall("dense", settings.candidate_k) if settings.bm25_percent < 100 else [[]] * size
        hit1 = hit5 = 0
        reciprocal_ranks = []
        for (_, _, _, gold_page), dense_hits, lexical_hits in zip(self.manifest, dense, lexical):
            hits = reciprocal_rank_fusion(
                dense_hits, lexical_hits, TOP_K, constant=settings.constant,
                # Scale weights to sum to 2 so the 50/50 baseline uses the original weights of 1 and 1.
                dense_weight=(100 - settings.bm25_percent) / 50, bm25_weight=settings.bm25_percent / 50,
            )
            rank = next((i for i, hit in enumerate(hits, 1) if gold_page in hit["pages"]), None)
            hit1 += rank == 1
            hit5 += rank is not None
            reciprocal_ranks.append(1 / rank if rank else 0)
        return {**settings.model_dump(), "hit5": hit5, "hit1": hit1, "mrr": sum(reciprocal_ranks) / size}


@lru_cache(maxsize=1)
def benchmark() -> Benchmark:
    return Benchmark(DATA_ROOT)


def leaderboard(bench: Benchmark, result: dict | None = None) -> list[dict]:
    with closing(pg_storage.connect(bench.root / "rrf_lab.sqlite3")) as conn, conn:
        conn.row_factory = sqlite3.Row
        conn.execute("""
            CREATE TABLE IF NOT EXISTS results (
                id INTEGER PRIMARY KEY, benchmark TEXT NOT NULL, constant INTEGER NOT NULL,
                bm25_percent INTEGER NOT NULL, candidate_k INTEGER NOT NULL,
                hit5 INTEGER NOT NULL, hit1 INTEGER NOT NULL, mrr REAL NOT NULL,
                UNIQUE(benchmark, constant, bm25_percent, candidate_k)
            )
        """)
        if result is not None:
            conn.execute("""
                INSERT INTO results (benchmark, constant, bm25_percent, candidate_k, hit5, hit1, mrr)
                VALUES (:benchmark, :constant, :bm25_percent, :candidate_k, :hit5, :hit1, :mrr)
                ON CONFLICT(benchmark, constant, bm25_percent, candidate_k) DO NOTHING
            """, {**result, "benchmark": bench.key})
            conn.execute(f"""
                DELETE FROM results WHERE benchmark = ? AND id NOT IN (
                    SELECT id FROM results WHERE benchmark = ? ORDER BY {ORDER} LIMIT 3
                )
            """, (bench.key, bench.key))
        rows = conn.execute(f"""
            SELECT constant, bm25_percent, candidate_k, hit5, hit1, mrr FROM results
            WHERE benchmark = ? ORDER BY {ORDER} LIMIT 3
        """, (bench.key,))
        return [dict(row) for row in rows]


@app.get("/", include_in_schema=False)
def page():
    return FileResponse(Path(__file__).with_name("rrf_lab.html"), headers={"Cache-Control": "no-store"})


@app.get("/api/benchmark")
def benchmark_info():
    with lock:
        try:
            bench = benchmark()
            return {
                "questions": len(bench.manifest), "total_questions": bench.total_questions,
                "manuals": bench.manual_count, "top_k": TOP_K, "defaults": Settings().model_dump(),
                "leaderboard": leaderboard(bench),
            }
        except Exception as error:
            logger.exception("Could not prepare the RRF benchmark")
            raise HTTPException(503, "评测数据暂不可用，请检查完整手册、索引和 pdftotext。") from error


@app.post("/api/benchmark")
def run_benchmark(settings: Settings):
    with lock:
        try:
            bench = benchmark()
            result = bench.score(settings)
            return {"result": result, "leaderboard": leaderboard(bench, result), "questions": len(bench.manifest)}
        except Exception as error:
            logger.exception("RRF benchmark failed")
            raise HTTPException(503, "测试未完成，请检查 Chroma 是否在线并已导入手册索引。") from error


if __name__ == "__main__":
    from dotenv import load_dotenv
    import uvicorn

    load_dotenv(Path(__file__).resolve().parents[1] / ".env")
    uvicorn.run(app, host="127.0.0.1", port=int(getenv("ORDERWEAVE_RRF_PORT", "8011")))
