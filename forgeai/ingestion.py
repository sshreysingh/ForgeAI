"""Document ingestion, inventory extraction, and configurable chunking."""

from __future__ import annotations

import csv
import json
import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

from pypdf import PdfReader

from forgeai.schemas import DocumentInventory, DocumentSummary

SUPPORTED_EXTENSIONS = {".pdf", ".txt", ".md", ".csv", ".json"}

STOPWORDS = {
    "the", "and", "for", "with", "that", "this", "from", "are", "was", "were",
    "will", "shall", "must", "have", "has", "not", "but", "can", "may", "any",
    "all", "per", "into", "their", "they", "you", "your", "our", "such", "than",
    "more", "less", "under", "within", "upon", "only", "also", "when", "where",
}


@dataclass
class RawDocument:
    filename: str
    path: Path
    file_type: str
    pages: list[tuple[str, str]]  # list of (section_label, text)
    headings_or_columns: list[str] = field(default_factory=list)
    page_or_row_count: int = 0

    @property
    def full_text(self) -> str:
        return "\n\n".join(text for _, text in self.pages if text.strip())


@dataclass
class TextChunk:
    chunk_id: str
    filename: str
    section: str
    text: str


def _extract_headings(text: str) -> list[str]:
    headings: list[str] = []
    for line in text.splitlines():
        s = line.strip()
        if not s or len(s) > 90:
            continue
        if s.startswith("#"):
            headings.append(s.lstrip("# ").strip())
        elif re.match(r"^(?:Section|Article|Chapter|\d+\.(?:\d+\.)?)\s+[A-Z]", s):
            headings.append(s)
        elif s.isupper() and 4 <= len(s) <= 65 and any(c.isalpha() for c in s):
            headings.append(s.title())
    # Deduplicate while preserving order
    seen: set[str] = set()
    out: list[str] = []
    for h in headings:
        key = h.lower()
        if key not in seen:
            seen.add(key)
            out.append(h)
    return out[:25]


def _extract_key_terms(text: str, top_n: int = 12) -> list[str]:
    tokens = re.findall(r"[a-zA-Z][a-zA-Z0-9_-]{2,}", text.lower())
    counts = Counter(t for t in tokens if t not in STOPWORDS)
    return [word for word, _ in counts.most_common(top_n)]


def load_documents(docs_dir: str | Path) -> list[RawDocument]:
    """Load all supported documents from a directory (recursively sorted)."""
    root = Path(docs_dir)
    if not root.exists() or not root.is_dir():
        raise FileNotFoundError(f"Document folder not found: {root}")

    docs: list[RawDocument] = []
    files = sorted(
        p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
    )
    if not files:
        raise ValueError(f"No supported documents ({', '.join(sorted(SUPPORTED_EXTENSIONS))}) in {root}")

    for path in files:
        rel_name = path.relative_to(root).as_posix()
        ext = path.suffix.lower()
        if ext == ".pdf":
            reader = PdfReader(str(path))
            pages: list[tuple[str, str]] = []
            for idx, page in enumerate(reader.pages, start=1):
                txt = (page.extract_text() or "").strip()
                if txt:
                    pages.append((f"page_{idx}", txt))
            combined = "\n".join(t for _, t in pages)
            docs.append(
                RawDocument(
                    filename=rel_name,
                    path=path,
                    file_type="pdf",
                    pages=pages,
                    headings_or_columns=_extract_headings(combined),
                    page_or_row_count=len(reader.pages),
                )
            )
        elif ext in {".txt", ".md"}:
            txt = path.read_text(encoding="utf-8", errors="replace").strip()
            docs.append(
                RawDocument(
                    filename=rel_name,
                    path=path,
                    file_type=ext.lstrip("."),
                    pages=[("full", txt)] if txt else [],
                    headings_or_columns=_extract_headings(txt),
                    page_or_row_count=max(1, len(txt.splitlines())),
                )
            )
        elif ext == ".csv":
            with path.open("r", encoding="utf-8", errors="replace", newline="") as f:
                reader = csv.DictReader(f)
                cols = list(reader.fieldnames or [])
                rows = list(reader)
            row_lines: list[str] = []
            for idx, row in enumerate(rows, start=1):
                pairs = [f"{k}: {v}" for k, v in row.items() if v is not None and str(v).strip() != ""]
                row_lines.append(f"Row {idx} | " + " ; ".join(pairs))
            # Group into blocks of ~10 rows per section for clean chunking
            pages = []
            batch_size = 10
            for start in range(0, len(row_lines), batch_size):
                end = min(len(row_lines), start + batch_size)
                pages.append((f"rows_{start + 1}_{end}", "\n".join(row_lines[start:end])))
            docs.append(
                RawDocument(
                    filename=rel_name,
                    path=path,
                    file_type="csv",
                    pages=pages,
                    headings_or_columns=cols,
                    page_or_row_count=len(rows),
                )
            )
        elif ext == ".json":
            raw = json.loads(path.read_text(encoding="utf-8", errors="replace"))
            pretty = json.dumps(raw, indent=2)
            cols = list(raw.keys()) if isinstance(raw, dict) else []
            docs.append(
                RawDocument(
                    filename=rel_name,
                    path=path,
                    file_type="json",
                    pages=[("json", pretty)],
                    headings_or_columns=[str(c) for c in cols[:20]],
                    page_or_row_count=len(raw) if isinstance(raw, (list, dict)) else 1,
                )
            )
    return docs


def build_inventory(docs_dir: str | Path, docs: list[RawDocument] | None = None) -> DocumentInventory:
    """Create a structured summary inventory of all documents in docs_dir."""
    loaded = docs if docs is not None else load_documents(docs_dir)
    summaries: list[DocumentSummary] = []
    for doc in loaded:
        full = doc.full_text
        summaries.append(
            DocumentSummary(
                filename=doc.filename,
                file_type=doc.file_type,
                char_count=len(full),
                page_or_row_count=doc.page_or_row_count,
                headings_or_columns=doc.headings_or_columns,
                preview=full[:700],
                key_terms=_extract_key_terms(full),
            )
        )
    return DocumentInventory(
        docs_dir=str(Path(docs_dir).resolve()),
        total_files=len(summaries),
        documents=summaries,
    )


def chunk_documents(
    docs: list[RawDocument],
    chunk_size: int = 550,
    chunk_overlap: int = 100,
) -> list[TextChunk]:
    """Chunk documents into overlapping passages, preserving CSV row integrity."""
    overlap = min(chunk_overlap, max(0, chunk_size // 2))
    chunks: list[TextChunk] = []

    for doc in docs:
        chunk_idx = 0
        if doc.file_type == "csv":
            # Keep CSV rows intact inside chunks
            all_rows: list[tuple[str, str]] = []
            for sec, text in doc.pages:
                for line in text.splitlines():
                    if line.strip():
                        all_rows.append((sec, line))
            header = "Columns: " + ", ".join(doc.headings_or_columns)
            buf: list[str] = [header]
            buf_len = len(header)
            cur_sec = "rows"
            for sec, row_line in all_rows:
                cur_sec = sec
                if buf_len + len(row_line) + 1 > chunk_size and len(buf) > 1:
                    chunk_idx += 1
                    chunks.append(
                        TextChunk(
                            chunk_id=f"{doc.filename}#c{chunk_idx}",
                            filename=doc.filename,
                            section=cur_sec,
                            text="\n".join(buf),
                        )
                    )
                    # Keep 1 row overlap for boundary queries
                    tail = buf[-1:] if overlap > 0 else []
                    buf = [header] + tail
                    buf_len = sum(len(x) + 1 for x in buf)
                buf.append(row_line)
                buf_len += len(row_line) + 1
            if len(buf) > 1:
                chunk_idx += 1
                chunks.append(
                    TextChunk(
                        chunk_id=f"{doc.filename}#c{chunk_idx}",
                        filename=doc.filename,
                        section=cur_sec,
                        text="\n".join(buf),
                    )
                )
            continue

        # Text / PDF / Markdown / JSON chunking on paragraph/sentence boundaries
        for section, page_text in doc.pages:
            clean = re.sub(r"\n{3,}", "\n\n", page_text.strip())
            if not clean:
                continue
            start = 0
            n = len(clean)
            while start < n:
                end = min(n, start + chunk_size)
                if end < n:
                    # Prefer breaking at newline or sentence end within last 25% of window
                    window = clean[start:end]
                    min_break = int(len(window) * 0.65)
                    split_pos = max(
                        window.rfind("\n\n"),
                        window.rfind("\n"),
                        window.rfind(". "),
                    )
                    if split_pos >= min_break:
                        end = start + split_pos + 1
                piece = clean[start:end].strip()
                if piece:
                    chunk_idx += 1
                    chunks.append(
                        TextChunk(
                            chunk_id=f"{doc.filename}#c{chunk_idx}",
                            filename=doc.filename,
                            section=section,
                            text=piece,
                        )
                    )
                if end >= n:
                    break
                next_start = max(start + 1, end - overlap)
                start = next_start

    return chunks
