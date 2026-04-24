"""
ingestion.py - Document ingestion pipeline
Handles: PDF loading → Chunking → Embedding → ChromaDB storage
"""
import os
import hashlib
from typing import List

from config import config

# Lazy imports for langchain components
def _import_langchain_components():
    """Import langchain components only when needed."""
    try:
        from langchain_community.document_loaders import PyPDFLoader
        from langchain.text_splitter import RecursiveCharacterTextSplitter
        from langchain_community.embeddings import HuggingFaceEmbeddings
        from langchain_chroma import Chroma
        from langchain_core.documents import Document
        return PyPDFLoader, RecursiveCharacterTextSplitter, HuggingFaceEmbeddings, Chroma, Document
    except ImportError:
        return None, None, None, None, None


# ── Embedding model (singleton) ───────────────────────────────────────────────
def get_embeddings():
    """Return a cached HuggingFace embedding model."""
    if os.getenv("LLM_PROVIDER", "").lower() == "mock":
        return None  # Mock mode doesn't need real embeddings
    return HuggingFaceEmbeddings(
        model_name=config.EMBEDDING_MODEL,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )


# ── Vector store (singleton) ──────────────────────────────────────────────────
def get_vector_store(embeddings=None):
    """Return a ChromaDB vector store backed by the embedding model."""
    if os.getenv("LLM_PROVIDER", "").lower() == "mock":
        return None  # Mock mode doesn't need real vector store
    if embeddings is None:
        embeddings = get_embeddings()
    return Chroma(
        collection_name=config.CHROMA_COLLECTION_NAME,
        embedding_function=embeddings,
        persist_directory=config.CHROMA_PERSIST_DIR,
    )


# ── Chunking ──────────────────────────────────────────────────────────────────
def chunk_documents(documents):
    """
    Split documents into overlapping chunks using RecursiveCharacterTextSplitter.
    """
    if os.getenv("LLM_PROVIDER", "").lower() == "mock":
        # Mock chunking - just return the documents as-is
        return documents

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=config.CHUNK_SIZE,
        chunk_overlap=config.CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " ", ""],
        length_function=len,
    )
    chunks = splitter.split_documents(documents)

    # Enrich metadata
    for i, chunk in enumerate(chunks):
        chunk.metadata["chunk_index"] = i
        chunk.metadata["chunk_hash"] = hashlib.md5(
            chunk.page_content.encode()
        ).hexdigest()[:8]

    return chunks


# ── Ingestion entry-point ─────────────────────────────────────────────────────
def ingest_pdf(pdf_path: str, verbose: bool = True) -> int:
    """
    Full ingestion pipeline for a single PDF file.

    Returns the number of chunks stored.
    """
    if os.getenv("LLM_PROVIDER", "").lower() == "mock":
        # Mock ingestion - just pretend we processed the PDF
        if verbose:
            print(f"[Mock Ingestion] Simulating PDF processing: {pdf_path}")
            print("[Mock Ingestion] Mock chunks created: 5")
        return 5

    if not os.path.exists(pdf_path):
        raise FileNotFoundError(f"PDF not found: {pdf_path}")

    if verbose:
        print(f"[Ingestion] Loading: {pdf_path}")

    # 1. Load PDF
    loader = PyPDFLoader(pdf_path)
    pages = loader.load()

    if verbose:
        print(f"[Ingestion] Pages loaded: {len(pages)}")

    # 2. Chunk
    chunks = chunk_documents(pages)

    if verbose:
        print(f"[Ingestion] Chunks created: {len(chunks)}")

    # 3. Embed + Store
    embeddings = get_embeddings()
    vector_store = get_vector_store(embeddings)

    # Avoid re-inserting duplicates by checking existing IDs
    existing = vector_store.get()
    existing_hashes = set()
    if existing and existing.get("metadatas"):
        for meta in existing["metadatas"]:
            if meta and "chunk_hash" in meta:
                existing_hashes.add(meta["chunk_hash"])

    new_chunks = [
        c for c in chunks if c.metadata.get("chunk_hash") not in existing_hashes
    ]

    if new_chunks:
        vector_store.add_documents(new_chunks)
        if verbose:
            print(f"[Ingestion] New chunks stored: {len(new_chunks)}")
    else:
        if verbose:
            print("[Ingestion] All chunks already exist — skipping.")

    return len(new_chunks)


def ingest_multiple_pdfs(pdf_paths: List[str], verbose: bool = True) -> int:
    """Ingest multiple PDFs and return total chunks stored."""
    if os.getenv("LLM_PROVIDER", "").lower() == "mock":
        # Mock ingestion for multiple PDFs
        total = len(pdf_paths) * 5  # 5 mock chunks per PDF
        if verbose:
            print(f"[Mock Ingestion] Simulating {len(pdf_paths)} PDFs, total mock chunks: {total}")
        return total

    total = 0
    for path in pdf_paths:
        total += ingest_pdf(path, verbose=verbose)
    return total


def clear_knowledge_base() -> None:
    """Delete and recreate the ChromaDB collection (full reset)."""
    if os.getenv("LLM_PROVIDER", "").lower() == "mock":
        print("[Mock Ingestion] Knowledge base cleared (simulated).")
        return

    embeddings = get_embeddings()
    vector_store = get_vector_store(embeddings)
    vector_store.delete_collection()
    print("[Ingestion] Knowledge base cleared.")


def get_collection_stats() -> dict:
    """Return basic stats about the current collection."""
    if os.getenv("LLM_PROVIDER", "").lower() == "mock":
        return {
            "total_chunks": 6,  # Mock number of chunks
            "collection_name": config.CHROMA_COLLECTION_NAME,
            "persist_dir": config.CHROMA_PERSIST_DIR,
        }

    vector_store = get_vector_store()
    data = vector_store.get()
    return {
        "total_chunks": len(data.get("ids", [])),
        "collection_name": config.CHROMA_COLLECTION_NAME,
        "persist_dir": config.CHROMA_PERSIST_DIR,
    }
