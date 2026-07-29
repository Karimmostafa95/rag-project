"""
05_create_chroma_store.py
--------------------------
Stage 5 of the RAG pipeline: VECTOR STORE (ChromaDB).

Takes chunks + their embeddings and persists them into a local ChromaDB
collection on disk, so later stages can query it for context retrieval
without recomputing embeddings every time.

Run directly to build/rebuild the persistent Chroma store from everything
currently in data/:
    python 05_create_chroma_store.py
"""

from __future__ import annotations

import importlib.util
import sys
import os
from typing import List, Optional

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))

CHROMA_PERSIST_DIR = os.path.join(_THIS_DIR, "chroma_store")
CHROMA_COLLECTION_NAME = "rag_documents"


def _import_module_from_file(module_name: str, filename: str):
    path = os.path.join(_THIS_DIR, filename)
    spec = importlib.util.spec_from_file_location(module_name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module  # required so dataclasses can resolve cls.__module__
    spec.loader.exec_module(module)
    return module


_vector_module = _import_module_from_file("vector_stage", "04_vector_representation.py")
_chunking_module = _import_module_from_file("chunking_stage", "03_chunking.py")
_preprocessing_module = _import_module_from_file("preprocessing_stage", "02_preprocessing.py")
_documents_module = _import_module_from_file("documents_stage", "01_documents.py")
Chunk = _chunking_module.Chunk


def get_chroma_client(persist_dir: str = CHROMA_PERSIST_DIR):
    """Create (or open) a persistent Chroma client stored on disk."""
    import chromadb

    os.makedirs(persist_dir, exist_ok=True)
    return chromadb.PersistentClient(path=persist_dir)


def get_or_create_collection(client, collection_name: str = CHROMA_COLLECTION_NAME):
    """Get the collection if it exists, otherwise create it."""
    return client.get_or_create_collection(
        name=collection_name,
        metadata={"hnsw:space": "cosine"},
    )


def reset_collection(client, collection_name: str = CHROMA_COLLECTION_NAME):
    """Delete the collection if present and recreate it empty."""
    try:
        client.delete_collection(collection_name)
    except Exception:
        pass  # collection did not exist yet, nothing to delete
    return get_or_create_collection(client, collection_name)


def build_store(
    chunks: List[Chunk],
    persist_dir: str = CHROMA_PERSIST_DIR,
    collection_name: str = CHROMA_COLLECTION_NAME,
    rebuild: bool = True,
):
    """
    Embed every chunk and upsert it into the Chroma collection.

    Parameters
    ----------
    chunks : list of Chunk
        Chunks produced by 03_chunking.py.
    persist_dir : str
        Where the Chroma database is stored on disk.
    collection_name : str
        Name of the Chroma collection to write to.
    rebuild : bool
        If True, wipes any existing collection first (clean rebuild).
        If False, upserts into the existing collection.

    Returns
    -------
    The Chroma collection object.
    """
    client = get_chroma_client(persist_dir)
    collection = (
        reset_collection(client, collection_name)
        if rebuild
        else get_or_create_collection(client, collection_name)
    )

    if not chunks:
        return collection

    embeddings = _vector_module.embed_chunks(chunks)
    ids = [chunk.chunk_id for chunk in chunks]
    documents = [chunk.text for chunk in chunks]
    metadatas = [
        {**chunk.metadata, "doc_id": chunk.doc_id, "source": chunk.source}
        for chunk in chunks
    ]

    collection.upsert(
        ids=ids,
        embeddings=embeddings,
        documents=documents,
        metadatas=metadatas,
    )

    return collection


def load_collection(
    persist_dir: str = CHROMA_PERSIST_DIR,
    collection_name: str = CHROMA_COLLECTION_NAME,
):
    """Open the existing persisted collection for querying (read-only use)."""
    client = get_chroma_client(persist_dir)
    return get_or_create_collection(client, collection_name)


if __name__ == "__main__":
    raw_docs = _documents_module.load_documents()
    cleaned_docs = _preprocessing_module.preprocess_documents(raw_docs)
    chunks = _chunking_module.chunk_documents(cleaned_docs)

    if not chunks:
        print("No documents found in data/. Add .txt, .md, or .pdf files and re-run.")
    else:
        collection = build_store(chunks, rebuild=True)
        print(
            f"Chroma store built at '{CHROMA_PERSIST_DIR}' "
            f"with collection '{CHROMA_COLLECTION_NAME}'."
        )
        print(f"Total chunks stored: {collection.count()}")
