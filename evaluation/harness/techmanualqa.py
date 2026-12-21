"""Import the public TechManualQA release, inspect evidence, and benchmark retrieval."""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import logging
import subprocess
import sys
from pathlib import Path
from os import getenv
from tempfile import NamedTemporaryFile
from urllib.request import Request, urlopen
from zipfile import ZipFile

from mcp_tools.dashscope_embedding import manual_embedding_from_env
from mcp_tools.manual_retrieval import (
    CORPORA, DATA_ROOT, MANUAL_RERANKER, MODES, QA_FILE, VEHICLE_MANUALS, ManualRetriever,
    manual_collection, manual_passages, normalize_text, pdf_pages, preview_passages, qa_page, read_jsonl,
)

RECORD = "https://zenodo.org/records/17410809"
ARCHIVE = "TechManualQA_700.zip"
ARCHIVE_MD5 = "cbd7984bd8506777d3d805c7acff4e4f"


def download(root: Path) -> None:
    root.mkdir(parents=True, exist_ok=True)
    archive = root / ARCHIVE
    if archive.exists():
        data = archive.read_bytes()
    else:
        request = Request(f"{RECORD}/files/{ARCHIVE}?download=1", headers={"User-Agent": "OrderWeave research/1.0"})
        with urlopen(request, timeout=30) as response:
            data = response.read(1_000_001)
    if hashlib.md5(data, usedforsecurity=False).hexdigest() != ARCHIVE_MD5:
        raise ValueError("TechManualQA archive does not match the publisher's checksum")
    if not archive.exists():
        archive.write_bytes(data)
    with ZipFile(io.BytesIO(data)) as zip_file:
        for source, target in ((QA_FILE, QA_FILE), ("README.md", "DATASET.md"), ("LICENSE", "LICENSE")):
            (root / target).write_bytes(zip_file.read(f"TechManualQA_700/{source}"))


def write_jsonl(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8") as file:
        for row in rows:
            file.write(json.dumps(row, ensure_ascii=False) + "\n")


def aligned_questions(questions: list[dict], source_pages: dict[str, list[str]]) -> tuple[list[dict], dict]:
    # Verify the supplied edition and physical page numbering using each gold excerpt.
    scoped = [row for row in questions if row["doc_id"] in source_pages]
    answerable = [row for row in scoped if row["category"] != "Unanswerable" and qa_page(row) is not None]
    normalized_pages = {doc: [normalize_text(text) for text in pages] for doc, pages in source_pages.items()}
    aligned = []
    mismatches = []
    for row in answerable:
        page = qa_page(row)
        quote = normalize_text(row["gt_answer_snippet"].replace("\\n", " "))
        pages = normalized_pages[row["doc_id"]]
        if page <= len(pages) and quote and quote in pages[page - 1]:
            aligned.append(row)
        else:
            mismatches.append(row["question_id"])
    if not aligned:
        raise ValueError("No reference excerpts match the supplied PDF pages. Check the source editions and page numbering.")
    return aligned, {
        "questions_with_page_labels": len(answerable), "scored_aligned_questions": len(aligned),
        "page_or_edition_mismatches": mismatches,
        "unanswerable_not_scored": sum(row["category"] == "Unanswerable" for row in scoped),
    }


def evaluate(questions: list[dict], passages: list[dict], source_pages: dict[str, list[str]],
             cache_dir: Path, modes: list[str], top_k: int) -> dict:
    if any(row["source_kind"] != "manual_pdf" for row in passages):
        raise ValueError("Scoring requires independent manual text")
    aligned, summary = aligned_questions(questions, source_pages)
    summary["modes"] = {}
    for mode in modes:
        retriever = ManualRetriever(passages, cache_dir, mode)
        matches = []
        for row in aligned:
            hits = retriever.search(row["question_text"], top_k, row["doc_id"])
            pages = [hit.get("source_pages") or [hit["page"]] for hit in hits]
            rank = next((index for index, source in enumerate(pages, 1) if qa_page(row) in source), None)
            matches.append({"question_id": row["question_id"], "gold_page": qa_page(row),
                            "rank": rank, "retrieved_pages": pages})
        summary["modes"][mode] = {
            "hit_at_k": sum(item["rank"] is not None for item in matches) / len(matches),
            "mrr_at_k": sum(1 / item["rank"] for item in matches if item["rank"]) / len(matches),
            "top_k_chunks": top_k, "results": matches,
        }
    return summary


def structured_passages(root: Path, files: list[Path]) -> list[dict]:
    """Run Docling outside the Chroma environment and reject partial imports."""
    python = root / "docling-env" / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python")
    interpreter = getenv("DOCLING_PYTHON") or (str(python.resolve()) if python.is_file() else sys.executable)
    with NamedTemporaryFile(dir=root, suffix=".jsonl", delete=False) as handle:
        output = Path(handle.name).resolve()
    try:
        cmd = [interpreter, "-m", "evaluation.harness.docling_pilot", "chunk", "--recursive",
               "--root", str(root.resolve()), "--pdf-dir", str(files[0].parent.resolve()),
               "--output", str(output)]
        for file in files:
            cmd.extend(["--doc", file.name])
        subprocess.run(cmd, check=True, cwd=Path(__file__).resolve().parents[2])
        rows = read_jsonl(output)
        if {r["doc_id"] for r in rows} != {file.name for file in files}:
            raise ValueError("Incomplete structured manual corpus")
        if len({r["evidence_id"] for r in rows}) != len(rows):
            raise ValueError("Duplicate structured evidence IDs")
        return rows
    finally:
        output.unlink(missing_ok=True)


def main() -> None:
    from dotenv import load_dotenv

    load_dotenv()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("download", "preview", "index", "index-existing", "search", "evaluate"))
    parser.add_argument("--root", type=Path, default=DATA_ROOT)
    parser.add_argument("--chunking", choices=("structured_recursive", "window"), default="structured_recursive")
    parser.add_argument("--pdf-dir", type=Path, help="Local folder containing permitted source PDFs, named as in doc_id")
    parser.add_argument("--doc", action="append", help="Filter by doc_id, repeat to select multiple manuals")
    parser.add_argument("--query")
    parser.add_argument("--corpus", choices=CORPORA, default="manuals")
    parser.add_argument("--mode", choices=(*MODES, "all"))
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--chroma-host", default=getenv("CHROMA_HOST", "127.0.0.1"))
    parser.add_argument("--chroma-port", type=int, default=getenv("CHROMA_PORT", "8002"))
    args = parser.parse_args()
    if not args.mode:
        args.mode = "hybrid" if args.action == "search" and args.corpus == "manuals" else "bm25"
    root = args.root
    if args.action == "index-existing":
        logging.basicConfig(level=logging.INFO)
        logging.getLogger("httpx").setLevel(logging.WARNING)
        path = Path(getenv("RETAIL_MANUAL_CORPUS_PATH") or root / "manuals_chunks.jsonl")
        passages = read_jsonl(path)
        collection = manual_collection(passages, args.chroma_host, args.chroma_port, build=True,
                                       cloud_embedding=manual_embedding_from_env())
        from mcp_tools.manual_pipeline import parent_store
        parent_store(path.parent, passages)
        print(f"{collection.count()} chunks in manual index {collection.name}")
        return
    if args.top_k < 1:
        parser.error("--top-k must be positive")
    if args.action == "download":
        download(root)
        print(f"{len(read_jsonl(root / QA_FILE))} questions in {root / QA_FILE}")
        return
    if args.action == "search":
        if not args.query or len(args.doc or []) > 1 or args.mode == "all":
            parser.error("search requires --query, one retrieval mode and at most one --doc")
        passages = read_jsonl(root / f"{args.corpus}_chunks.jsonl")
        collection = None
        cloud_embedding = None
        if args.corpus == "manuals" and args.mode != "bm25":
            cloud_embedding = manual_embedding_from_env()
            collection = manual_collection(passages, args.chroma_host, args.chroma_port,
                                           cloud_embedding=cloud_embedding)
        retriever = ManualRetriever(passages, root / "vectors", args.mode, collection=collection,
                                    cloud_embedding=cloud_embedding,
                                    reranker=MANUAL_RERANKER if args.mode == "hybrid" and collection is not None else None)
        print(json.dumps(retriever.search(args.query, args.top_k, (args.doc or [None])[0]), ensure_ascii=True, indent=2))
        return

    questions = read_jsonl(root / QA_FILE)
    if args.action == "preview":
        docs = set(args.doc or VEHICLE_MANUALS)
        cases = [row for row in questions if row["doc_id"] in docs]
        if not cases:
            parser.error("No questions have the requested document ids")
        passages = preview_passages(cases, docs)
        write_jsonl(root / "preview_chunks.jsonl", passages)
        write_jsonl(root / "preview_questions.jsonl", cases)
        print(f"{len(cases)} questions, {len(passages)} preview excerpts; benchmark scoring is disabled for preview")
        return

    if args.corpus == "preview":
        parser.error("index and evaluate require independent PDF manuals")

    files = sorted((args.pdf_dir or root / "pdfs").glob("*.pdf"))
    known_ids = {row["doc_id"] for row in questions}
    files = [path for path in files if path.name in known_ids and (not args.doc or path.name in args.doc)]
    if not files:
        parser.error("Supply a local source PDF named as in the dataset (for example, ford_mach_e.pdf)")
    source_pages = {path.name: pdf_pages(path) for path in files}
    if args.chunking == "structured_recursive":
        passages = structured_passages(root, files)
    else:
        passages = [row for path in files for row in manual_passages(path, source_pages[path.name])]
    if not passages:
        parser.error("No text extracted; image-only pages need OCR before indexing")
    if args.action == "index":
        if args.doc and (root / "manuals_chunks.jsonl").exists():
            previous = read_jsonl(root / "manuals_chunks.jsonl")
            selected = set(source_pages)
            passages = [r for r in previous if r["doc_id"] not in selected] + passages
        collection = manual_collection(passages, args.chroma_host, args.chroma_port, build=True,
                                       cloud_embedding=manual_embedding_from_env())
        with NamedTemporaryFile(dir=root, delete=False) as file:
            staged = Path(file.name)
        try:
            write_jsonl(staged, passages)
            from mcp_tools.manual_pipeline import parent_store
            parent_store(root, passages)
            staged.replace(root / "manuals_chunks.jsonl")
        finally:
            staged.unlink(missing_ok=True)
        print(f"{len(source_pages)} manuals, {sum(map(len, source_pages.values()))} PDF pages, "
              f"{len(passages)} chunks in manual index {collection.name}")
    else:
        report = evaluate(questions, passages, source_pages, root / "vectors", list(MODES) if args.mode == "all" else [args.mode], args.top_k)
        path = root / "retrieval_report.json"
        path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(path)


if __name__ == "__main__":
    main()
