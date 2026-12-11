"""PDF ingestion: parse -> validate -> section chunking with a context header -> embed -> Chroma.

Performs validation and anomaly counts per document, structure-aware (parent section)
chunking, a deterministic context line per chunk, and an index version stored with
the collection so query and index embeddings always come from the same model.
"""

from __future__ import annotations
import hashlib
import re
from dataclasses import dataclass
from pathlib import Path

from pypdf import PdfReader

HEADING = re.compile(r"^(\d{1,2})\.\s+([A-Z][^\n]{2,80})$")
DOC_ID = re.compile(r"(?:Policy|Document) ID:\s*([A-Z0-9-]+)")
MAX_CHARS = 1400


@dataclass
class ChunkRecord:
    chunk_id: str
    doc_id: str
    title: str
    section: str
    page: str
    source_file: str
    text: str
    acl: str = "public"


def parse_pdf(path: Path) -> list[tuple[int, str]]:
    reader = PdfReader(str(path))
    return [(i + 1, (p.extract_text() or "")) for i, p in enumerate(reader.pages)]


def chunk_document(path: Path) -> tuple[list[ChunkRecord], dict]:
    """Split a policy PDF on numbered section headings. One chunk per section."""
    pages = parse_pdf(path)
    lines: list[tuple[int, str]] = [(pno, ln.strip()) for pno, txt in pages for ln in txt.splitlines() if ln.strip()]
    report = {
        "file": path.name,
        "pages": len(pages),
        "chars": sum(len(txt) for _, txt in pages),
        "issues": []
    }

    if not lines:
        report["issues"].append("no extractable text (scanned PDF? needs OCR)")
        return [], report

    title = lines[0][1]
    meta_line = next((l for _, l in lines[:4] if 'ID:' in l), "")
    m = DOC_ID.search(meta_line)
    doc_id = m.group(1) if m else re.sub(r"\W+", "-", path.stem).upper()
    sections: list[dict] = []
    for pno, line in lines[1:]:
        if line == meta_line:
            continue
        h = HEADING.match(line)
        if h:
            sections.append({
                "num": h.group(1),
                "heading": h.group(2),
                "page": pno,
                "body": []
            })
        elif sections:
            sections[-1]["body"].append(line)
    chunks: list[ChunkRecord] = []
    for s in sections:
        body = " ".join(s["body"])
        body = re.sub(r"\s+", " ", body).strip()
        if len(body) < 40:
            report["issues"].append(f"section {s['num']} is too short ({len(body)} chars)")
            continue
        header = f"[{title} | {doc_id} | Section {s['num']}: {s['heading']}]"
        parts = [body] if len(body) <= MAX_CHARS else _split(body)
        for j, part in enumerate(parts):
            cid = f"{doc_id}#s{s['num']}" + (f".{j + 1}" if len(parts) > 1 else "")
            chunks.append(ChunkRecord(
                chunk_id=cid,
                doc_id=doc_id,
                title=title,
                section=f"{s['num']}. {s['heading']}",
                page=s["page"],
                source_file=path.name,
                text=f"{header}\n{part}"
            ))
    if not sections:
        report["issues"].append("no numbered sections found")
    report["chunks"] = len(chunks)
    return chunks, report


def _split(text: str) -> list[str]:
    """Sentence-packed split with one-sentence overlap for long sections."""
    sents = re.split(r"(?<=[.!?])\s+", text)
    out, cur = [], []
    for s in sents:
        if cur and len(" ".join(cur + [s])) > MAX_CHARS:
            out.append(" ".join(cur))
            cur = cur[-1:]
        cur.append(s)
    if cur:
        out.append(" ".join(cur))
    return out


def dedupe(chunks: list[ChunkRecord]) -> tuple[list[ChunkRecord], int]:
    seen, out = set(), []
    for c in chunks:
        h = hashlib.sha1(c.text.split("\n", 1)[-1].encode()).hexdigest()
        if h not in seen:
            seen.add(h)
            out.append(c)
    return out, len(chunks) - len(out)


def build_index(pdf_dir: Path, chroma_dir: Path, collection: str, embed_model: str, base_url: str) -> dict:
    """Parse every PDF, embed with Ollama, and (re)write one Chroma collection."""
    import chromadb
    from langchain_ollama import OllamaEmbeddings

    all_chunks, reports = [], []
    for pdf in sorted(pdf_dir.glob("*.pdf")):
        chunks, rep = chunk_document(pdf)
        all_chunks += chunks
        reports.append(rep)
    all_chunks, dupes = dedupe(all_chunks)
    if not all_chunks:
        raise RuntimeError("no chunks produced; check the PDFs")
    emb = OllamaEmbeddings(model=embed_model, base_url=base_url)
    # nomic-embed-text is trained with task prefixes; documents and queries use different ones.
    vectors = emb.embed_documents([f'search_document: {c.text}' for c in all_chunks])
    client = chromadb.PersistentClient(path=str(chroma_dir))
    try:
        client.delete_collection(name=collection)
    except Exception:
        pass
    col_metadata = {
        "hnsw:space": "cosine",
        "embed_model": embed_model,
        "index_version": collection
    }
    col = client.create_collection(name=collection, metadata=col_metadata)
    col.add(ids=[c.chunk_id for c in all_chunks], embeddings=vectors, documents=[c.text for c in all_chunks],
            metadatas=[{"doc_id": c.doc_id, "title": c.title, "section": c.section, "page": c.page,
                        "source_file": c.source_file, "acl": c.acl} for c in all_chunks])
    return {
        "chunks": len(all_chunks),
        "duplicates_removed": dupes,
        "dim": len(vectors[0]),
        "documents": reports
    }
