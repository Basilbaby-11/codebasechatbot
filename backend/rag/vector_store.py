"""
rag/vector_store.py — FAISS vector store management.

Handles building, saving, and loading FAISS vector stores for
efficient similarity search over code embeddings.
"""

import logging
import os
from pathlib import Path
from typing import Optional

from langchain.schema import Document
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings

logger = logging.getLogger(__name__)

BATCH_SIZE = 100  # Documents per batch for memory efficiency


class VectorStoreManager:
    """
    Manages a FAISS vector store for a single codebase session.
    Supports batch building, persistence, and similarity search.
    """

    def __init__(self, embeddings: HuggingFaceEmbeddings):
        self.embeddings = embeddings
        self.store: Optional[FAISS] = None

    def build(self, chunks: list[Document], persist_path: Optional[str] = None) -> FAISS:
        """
        Build FAISS index from document chunks in batches.
        Optionally saves to disk for reuse.
        """
        if not chunks:
            raise ValueError("Cannot build vector store from empty chunks")

        logger.info(f"Building FAISS index from {len(chunks)} chunks...")

        # Process in batches to avoid memory issues
        self.store = None
        for i in range(0, len(chunks), BATCH_SIZE):
            batch = chunks[i: i + BATCH_SIZE]
            logger.info(
                f"  Embedding batch {i // BATCH_SIZE + 1}/"
                f"{(len(chunks) + BATCH_SIZE - 1) // BATCH_SIZE} "
                f"({len(batch)} chunks)..."
            )

            if self.store is None:
                self.store = FAISS.from_documents(batch, self.embeddings)
            else:
                batch_store = FAISS.from_documents(batch, self.embeddings)
                self.store.merge_from(batch_store)

        logger.info("✅ FAISS index built successfully")

        if persist_path:
            self.save(persist_path)

        return self.store

    def save(self, path: str):
        """Persist vector store to disk."""
        if not self.store:
            raise RuntimeError("No vector store to save")
        Path(path).mkdir(parents=True, exist_ok=True)
        self.store.save_local(path)
        logger.info(f"💾 Vector store saved to {path}")

    def load(self, path: str) -> FAISS:
        """Load a persisted vector store from disk."""
        if not Path(path).exists():
            raise FileNotFoundError(f"Vector store not found at: {path}")
        self.store = FAISS.load_local(
            path,
            self.embeddings,
            allow_dangerous_deserialization=True,
        )
        logger.info(f"📂 Vector store loaded from {path}")
        return self.store

    def similarity_search(
        self,
        query: str,
        k: int = 4,
        score_threshold: float = 0.0,
    ) -> list[Document]:
        """
        Search for documents similar to the query.
        Returns top-k results.
        """
        if not self.store:
            raise RuntimeError("Vector store not initialized")

        if score_threshold > 0:
            results = self.store.similarity_search_with_relevance_scores(
                query, k=k
            )
            return [doc for doc, score in results if score >= score_threshold]

        return self.store.similarity_search(query, k=k)

    def as_retriever(self, k: int = 4):
        """Return a LangChain retriever interface."""
        if not self.store:
            raise RuntimeError("Vector store not initialized")
        return self.store.as_retriever(
            search_type="similarity",
            search_kwargs={"k": k},
        )
