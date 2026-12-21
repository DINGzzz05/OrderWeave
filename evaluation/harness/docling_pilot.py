"""Compare Docling HybridChunker with the existing PDF chunks on the same manuals."""
import argparse
from collections import Counter
from collections.abc import Iterable
from itertools import groupby
import json
from os import getenv
from pathlib import Path
import re

from evaluation.harness.techmanualqa import aligned_questions, write_jsonl
from mcp_tools.manual_retrieval import (
    DATA_ROOT, QA_FILE, ManualRetriever, manual_collection, normalize_text, pdf_pages, qa_page, read_jsonl,
)

DEFAULT_DOCS = ("dewalt_saw.pdf", "dji_mavic_pro.pdf")
CHUNKS = "docling_pilot_chunks.jsonl"
RECURSIVE_CHUNKS = "structured_recursive_chunks.jsonl"
TOP_K = 5
TOKEN_LIMIT = 256
QWEN_TOKENIZER = Path(__file__).resolve().parents[2] / "data/models/qwen3-embedding-0.6b/tokenizer.json"


class ManualTokenizer:
    """Count the exact title + passage text without padding, truncation or special tokens."""

    def __init__(self, path: Path = QWEN_TOKENIZER):
        from tokenizers import Tokenizer
        if not path.is_file():
            raise FileNotFoundError(f"Missing Qwen3-Embedding tokenizer: {path}")
        self.tokenizer = Tokenizer.from_file(str(path))
        self.tokenizer.no_truncation()
        self.tokenizer.no_padding()

    def encode(self, text):
        return self.tokenizer.encode(text, add_special_tokens=False).ids

    def heading(self, text):
        offsets = self.tokenizer.encode(text, add_special_tokens=False).offsets
        return text[:offsets[63][1]] if len(offsets) > 64 else text

BOUNDARIES = (r"\n\s*\n", r"\n", r"(?<=[.!?])\s+", r"\s+")


def _pack(parts: Iterable[str], fits, separator: str) -> Iterable[str]:
    current = ""
    for part in parts:
        if not part:
            continue
        combined = separator.join((current, part)) if current else part
        if current and not fits(combined):
            yield current
            current = part
        else:
            current = combined
    if current:
        yield current


def _recursive_parts(text: str, fits, boundaries: tuple[str, ...] = BOUNDARIES) -> Iterable[str]:
    if not text:
        return
    if fits(text):
        yield text
        return
    if not boundaries:
        middle = len(text) // 2
        if middle == 0:
            raise ValueError("A single character exceeds the embedding budget")
        yield from _recursive_parts(text[:middle], fits, ())
        yield from _recursive_parts(text[middle:], fits, ())
        return
    pattern, *remaining = boundaries
    parts = (
        piece
        for part in re.split(pattern, text)
        for piece in _recursive_parts(part.strip(), fits, tuple(remaining))
    )
    yield from _pack(parts, fits, "\n" if pattern.startswith(r"\n") else " ")


def _docling_blocks(document, chunker) -> Iterable[tuple[tuple, tuple, str]]:
    for chunk in chunker.chunk(dl_doc=document):
        pages = tuple(sorted({prov.page_no for item in chunk.meta.doc_items for prov in item.prov}))
        if not pages or not chunk.text.strip():
            continue
        headings = tuple(chunk.meta.headings or ())
        elements = tuple(sorted({item.label.value for item in chunk.meta.doc_items}))
        yield (pages, headings), elements, chunk.text.strip()


def _structured_recursive(document, chunker, tokenizer, title: str) -> Iterable[dict]:
    # Pack consecutive Docling elements by section and page so citations stay precise.
    for (pages, headings), group in groupby(_docling_blocks(document, chunker), key=lambda row: row[0]):
        heading = " > ".join(headings)
        heading = tokenizer.heading(heading)
        prefix = f"{heading}\n\n" if heading else ""

        def fits(body: str) -> bool:
            return len(tokenizer.encode(f"{title}\n{prefix}{body}")) <= TOKEN_LIMIT

        blocks = list(group)
        elements = sorted({label for _, labels, _ in blocks for label in labels})
        parts = (part for _, _, text in blocks for part in _recursive_parts(text, fits))
        for body in _pack(parts, fits, "\n\n"):
            yield {
                "page": pages[0], "source_pages": list(pages), "heading_path": list(headings),
                "element_types": elements, "content": prefix + body,
            }


def missing_page_passages(path: Path, rows: list[dict], tokenizer) -> Iterable[dict]:
    """Recover text on figure-only pages when Docling emitted no text element."""
    covered = {p for row in rows for p in row["source_pages"]}
    title = path.stem.replace("_", " ")

    def fits(text):
        return len(tokenizer.encode(f"{title}\n{text}")) <= TOKEN_LIMIT

    for page, raw in enumerate(pdf_pages(path), 1):
        if page in covered or not raw.strip():
            continue
        for number, text in enumerate(_recursive_parts(raw.strip(), fits), 1):
            yield {"doc_id": path.name, "title": title, "page": page, "source_pages": [page],
                   "heading_path": [], "element_types": ["page_text_fallback"], "content": text,
                   "evidence_id": f"{path.stem}:structured-recursive:p{page}:{number}", "source_kind": "manual_pdf"}


def chunk_manuals(root: Path, docs: list[str], tokenizer_path: Path, artifacts: Path | None,
                  *, recursive: bool = False, pdf_dir: Path | None = None) -> Iterable[dict]:
    from docling.chunking import HybridChunker
    from docling.datamodel.accelerator_options import AcceleratorOptions
    from docling.datamodel.base_models import InputFormat
    from docling.datamodel.pipeline_options import PdfPipelineOptions
    from docling.document_converter import DocumentConverter, PdfFormatOption
    from docling_core.transforms.chunker.hierarchical_chunker import HierarchicalChunker
    from docling_core.transforms.chunker.tokenizer.huggingface import HuggingFaceTokenizer
    from transformers import PreTrainedTokenizerFast

    if recursive:
        tokenizer = ManualTokenizer(tokenizer_path)
        chunker = HierarchicalChunker(merge_list_items=False)
    else:
        tokenizer = PreTrainedTokenizerFast(tokenizer_file=str(tokenizer_path))
        chunker = HybridChunker(tokenizer=HuggingFaceTokenizer(tokenizer=tokenizer, max_tokens=248))
    options = PdfPipelineOptions(
        do_ocr=False, do_table_structure=True, artifacts_path=artifacts,
        accelerator_options=AcceleratorOptions(device="cpu", num_threads=4),
    )
    converter = DocumentConverter(format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=options)})
    for doc_id in docs:
        print(f"Parsing {doc_id}", flush=True)
        path = (pdf_dir or root / "pdfs") / doc_id
        document = converter.convert(path).document
        title = path.stem.replace("_", " ")
        if recursive:
            rows = list(_structured_recursive(document, chunker, tokenizer, title))
            if not rows:
                raise ValueError(f"Docling found no text chunks with page provenance in {doc_id}")
            for number, row in enumerate(rows, 1):
                yield {**row, "evidence_id": f"{path.stem}:structured-recursive:{number}",
                       "doc_id": doc_id, "title": title, "source_kind": "manual_pdf"}
            yield from missing_page_passages(path, rows, tokenizer)
            print(f"{doc_id}: {len(rows)} Docling chunks plus any recovered pages", flush=True)
            continue
        emitted = 0
        for number, chunk in enumerate(chunker.chunk(dl_doc=document), 1):
            pages = sorted({prov.page_no for item in chunk.meta.doc_items for prov in item.prov})
            if not pages or not chunk.text.strip():
                continue
            emitted += 1
            yield {
                "evidence_id": f"{path.stem}:docling:{number}", "doc_id": doc_id,
                "page": pages[0], "source_pages": pages, "heading_path": chunk.meta.headings or [],
                "element_types": sorted({item.label.value for item in chunk.meta.doc_items}),
                "title": path.stem.replace("_", " "), "content": chunker.contextualize(chunk),
                "source_kind": "manual_pdf",
            }
        if not emitted:
            raise ValueError(f"Docling found no text chunks with page provenance in {doc_id}")
        print(f"{doc_id}: {emitted} chunks", flush=True)


def hits_for_strategy(passages: list[dict], collection, questions: list[dict], root: Path) -> dict:
    by_id = {row["evidence_id"]: row for row in passages}
    retriever = ManualRetriever(passages, root / "vectors", "hybrid", collection=collection)
    rows = []
    for row in questions:
        hits = retriever.search(row["question_text"], TOP_K, row["doc_id"])
        gold = qa_page(row)
        quote = normalize_text(row["gt_answer_snippet"].replace("\\n", " "))
        sources = [by_id[hit["evidence_id"]] for hit in hits]
        pages = [source.get("source_pages", [source["page"]]) for source in sources]
        rank = next((i for i, page_numbers in enumerate(pages, 1) if gold in page_numbers), None)
        quote_hit = any(quote in normalize_text(source["content"]) for source in sources)
        rows.append({"question_id": row["question_id"], "gold_pdf_page": gold,
                     "hit_pages_by_chunk": pages, "gold_page_chunk_rank": rank,
                     "verbatim_evidence_found": quote_hit})
    return {
        "chunks": len(passages),
        "chunks_by_manual": dict(Counter(row["doc_id"] for row in passages)),
        "cross_page_chunks": sum(len(row.get("source_pages", [row["page"]])) > 1 for row in passages),
        "hit1": sum(row["gold_page_chunk_rank"] == 1 for row in rows),
        "hit5": sum(row["gold_page_chunk_rank"] is not None for row in rows),
        "mrr_at_5_chunks": sum(1 / row["gold_page_chunk_rank"] for row in rows if row["gold_page_chunk_rank"]) / len(rows),
        "verbatim_evidence_hit5": sum(row["verbatim_evidence_found"] for row in rows),
        "results": rows,
    }


def compare(root: Path, host: str, port: int, *, recursive: bool = False, offline: bool = False) -> dict:
    strategy = "structured_recursive" if recursive else "docling"
    candidate = read_jsonl(root / (RECURSIVE_CHUNKS if recursive else CHUNKS))
    docs = {row["doc_id"] for row in candidate}
    # The live corpus now uses recursive splitting. Recreate the window baseline from source.
    from mcp_tools.manual_retrieval import manual_passages
    complete = [row for doc in sorted(docs) for row in manual_passages(
        root / "pdfs" / doc, pdf_pages(root / "pdfs" / doc))]
    baseline = [row for row in complete if row["doc_id"] in docs]
    if {row["doc_id"] for row in baseline} != docs:
        raise ValueError("Each pilot manual must exist in the original index")
    questions, coverage = aligned_questions(
        read_jsonl(root / QA_FILE), {doc: pdf_pages(root / "pdfs" / doc) for doc in sorted(docs)},
    )
    corpora = {"baseline": baseline, strategy: candidate}
    if recursive and (root / CHUNKS).is_file():
        previous = [row for row in read_jsonl(root / CHUNKS) if row["doc_id"] in docs]
        if {row["doc_id"] for row in previous} == docs:
            corpora["docling"] = previous
    report = {
        "manuals": sorted(docs), "top_k_chunks": TOP_K, "coverage": coverage,
        "retrieval": "BM25 + exact MiniLM cosine + RRF" if offline else "BM25 + Chroma MiniLM + RRF",
    }
    for name, passages in corpora.items():
        print(f"Evaluating {name}: {len(passages)} chunks, {len(questions)} questions", flush=True)
        collection = None if offline else manual_collection(passages, host, port, build=True)
        report[name] = hits_for_strategy(passages, collection, questions, root)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("chunk", "compare"))
    parser.add_argument("--root", type=Path, default=DATA_ROOT)
    parser.add_argument("--doc", action="append")
    parser.add_argument("--tokenizer", type=Path, default=QWEN_TOKENIZER)
    parser.add_argument("--artifacts", type=Path)
    parser.add_argument("--pdf-dir", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--recursive", action="store_true", help="Pack Docling sections with recursive token splitting.")
    parser.add_argument("--offline", action="store_true", help="Compare all strategies with exact local cosine search.")
    args = parser.parse_args()
    if args.action == "chunk":
        selected = args.doc or DEFAULT_DOCS
        models = args.root / "docling-models"
        artifacts = args.artifacts or (models if models.is_dir() else None)
        rows = list(chunk_manuals(args.root, selected, args.tokenizer, artifacts,
                                  recursive=args.recursive, pdf_dir=args.pdf_dir))
        write_jsonl(args.output or args.root / (RECURSIVE_CHUNKS if args.recursive else CHUNKS), rows)
        return
    report = compare(args.root, getenv("CHROMA_HOST", "127.0.0.1"), int(getenv("CHROMA_PORT", "8002")),
                     recursive=args.recursive, offline=args.offline)
    experiment = "structured_recursive" if args.recursive else "docling_pilot"
    backend = "_offline" if args.offline else ""
    output = args.root / f"{experiment}{backend}_report.json"
    output.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({name: {key: value for key, value in report[name].items() if key != "results"}
                      for name in ("baseline", "docling", "structured_recursive") if name in report},
                     ensure_ascii=True, indent=2))
    print(output)


if __name__ == "__main__":
    main()
