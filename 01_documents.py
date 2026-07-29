"""
01_documents.py
---------------
Stage 1 of the RAG pipeline: DOCUMENT LOADING.

Responsible for reading raw source documents from the local `data/` folder
and returning them as a list of plain-text records that later stages
(preprocessing, chunking, embeddings, etc.) can consume.

Supported formats: .txt, .md, .pdf

Run directly to see a demo of this stage:
    python 01_documents.py
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import List

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")


@dataclass
class RawDocument:
    """A single raw document loaded from disk, before any cleaning."""

    doc_id: str
    source: str
    text: str
    metadata: dict = field(default_factory=dict)


def _read_txt(path: str) -> str:
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        return f.read()


def _read_pdf(path: str) -> str:
    try:
        from pypdf import PdfReader
    except ImportError as exc:
        raise ImportError(
            "pypdf is required to read PDF files. Install it with `pip install pypdf`."
        ) from exc

    reader = PdfReader(path)
    pages_text = []
    for page in reader.pages:
        pages_text.append(page.extract_text() or "")
    return "\n".join(pages_text)


def load_documents(data_dir: str = DATA_DIR) -> List[RawDocument]:
    """
    Load every supported document found in `data_dir`.

    Returns
    -------
    List[RawDocument]
        One RawDocument per file found. Unsupported file types are skipped.
    """
    if not os.path.isdir(data_dir):
        raise FileNotFoundError(
            f"Data directory not found: {data_dir}. "
            "Create it and place your source documents (.txt, .md, .pdf) inside."
        )

    documents: List[RawDocument] = []

    for filename in sorted(os.listdir(data_dir)):
        full_path = os.path.join(data_dir, filename)
        if not os.path.isfile(full_path):
            continue

        extension = os.path.splitext(filename)[1].lower()

        try:
            if extension in (".txt", ".md"):
                text = _read_txt(full_path)
            elif extension == ".pdf":
                text = _read_pdf(full_path)
            else:
                # Unsupported file type: skip silently, this is expected
                # for things like .gitkeep or other stray files.
                continue
        except Exception as exc:
            print(f"[01_documents] Failed to read '{filename}': {exc}")
            continue

        if not text.strip():
            print(f"[01_documents] Skipping empty document: {filename}")
            continue

        documents.append(
            RawDocument(
                doc_id=filename,
                source=full_path,
                text=text,
                metadata={"filename": filename, "extension": extension},
            )
        )

    return documents


def load_documents_from_uploads(uploaded_files) -> List[RawDocument]:
    """
    Load documents from a list of Streamlit `UploadedFile` objects.

    This is used by streamlit_app.py so users can upload documents through
    the browser instead of only reading from the local `data/` folder.
    """
    documents: List[RawDocument] = []

    for uploaded_file in uploaded_files:
        filename = uploaded_file.name
        extension = os.path.splitext(filename)[1].lower()
        raw_bytes = uploaded_file.getvalue()

        try:
            if extension in (".txt", ".md"):
                text = raw_bytes.decode("utf-8", errors="ignore")
            elif extension == ".pdf":
                import io

                from pypdf import PdfReader

                reader = PdfReader(io.BytesIO(raw_bytes))
                text = "\n".join((page.extract_text() or "") for page in reader.pages)
            else:
                print(f"[01_documents] Unsupported uploaded file type: {filename}")
                continue
        except Exception as exc:
            print(f"[01_documents] Failed to read uploaded file '{filename}': {exc}")
            continue

        if not text.strip():
            continue

        documents.append(
            RawDocument(
                doc_id=filename,
                source=f"upload://{filename}",
                text=text,
                metadata={"filename": filename, "extension": extension},
            )
        )

    return documents


if __name__ == "__main__":
    docs = load_documents()
    print(f"Loaded {len(docs)} document(s) from '{DATA_DIR}':")
    for doc in docs:
        preview = doc.text[:120].replace("\n", " ")
        print(f"  - {doc.doc_id} ({len(doc.text)} chars): {preview}...")
