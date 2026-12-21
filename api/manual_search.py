"""Read-only product manual search exposed by the Web console."""
from functools import lru_cache
from os import getenv
from pathlib import Path
from typing import Literal

from fastapi import APIRouter, HTTPException, Query

from mcp_tools.dashscope_embedding import manual_embedding_from_env
from mcp_tools.manual_retrieval import DATA_ROOT, MANUAL_RERANKER, ManualRetriever, manual_collection, read_jsonl

router = APIRouter(prefix="/api/web/manuals", tags=["Product manuals"])


@lru_cache(maxsize=6)
def _retriever(path: Path, modified_ns: int, mode: str) -> ManualRetriever:
    passages = read_jsonl(path)
    collection = None
    cloud_embedding = None
    if path.name == "manuals_chunks.jsonl" and mode != "bm25":
        cloud_embedding = manual_embedding_from_env()
        collection = manual_collection(passages, getenv("CHROMA_HOST", "127.0.0.1"),
                                       int(getenv("CHROMA_PORT", "8002")), cloud_embedding=cloud_embedding)
    return ManualRetriever(passages, path.parent / "vectors", mode, collection=collection,
                           cloud_embedding=cloud_embedding,
                           reranker=MANUAL_RERANKER if mode == "hybrid" and collection is not None else None)


@router.get("/search")
def search_manuals(
    q: str = Query(min_length=1, max_length=2000),
    doc_id: str | None = None,
    corpus: Literal["manuals", "preview"] = "manuals",
    mode: Literal["bm25", "dense", "hybrid"] | None = None,
    top_k: int = Query(5, ge=1, le=20),
):
    mode = mode or ("hybrid" if corpus == "manuals" else "bm25")
    path = DATA_ROOT / f"{corpus}_chunks.jsonl"
    if not q.strip():
        raise HTTPException(422, "Provide a search query")
    if not path.is_file():
        raise HTTPException(404, f"The {corpus} corpus has not been prepared")
    retriever = _retriever(path, path.stat().st_mtime_ns, mode)
    return {"corpus": corpus, "mode": mode, "hits": retriever.search(q, top_k, doc_id)}
