"""
rag/embeddings.py — Embedding model management.

Uses HuggingFaceEmbeddings (sentence-transformers) for local, 
free embeddings with no API calls required.
"""

import logging
from typing import Optional
from langchain_community.embeddings import HuggingFaceEmbeddings

logger = logging.getLogger(__name__)

# ─── Model Configuration ──────────────────────────────────────────────────────

DEFAULT_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
# Alternatives (larger, more accurate):
# "sentence-transformers/all-mpnet-base-v2"   — better accuracy, slower
# "sentence-transformers/multi-qa-MiniLM-L6-cos-v1" — tuned for Q&A

MODEL_KWARGS = {
    "device": "cpu",  # Use "cuda" if GPU available
}

ENCODE_KWARGS = {
    "normalize_embeddings": True,  # Normalize for cosine similarity
    "batch_size": 32,
}


class EmbeddingManager:
    """
    Singleton manager for the HuggingFace embedding model.
    Loads once and reuses across all sessions to save memory.
    """

    _instance: Optional["EmbeddingManager"] = None

    def __init__(self, model_name: str = DEFAULT_MODEL):
        self.model_name = model_name
        self._embeddings: Optional[HuggingFaceEmbeddings] = None
        self._load()

    @classmethod
    def get_instance(cls, model_name: str = DEFAULT_MODEL) -> "EmbeddingManager":
        """Return singleton instance, creating if needed."""
        if cls._instance is None:
            logger.info(f"Loading embedding model: {model_name}")
            cls._instance = cls(model_name)
        return cls._instance

    def _load(self):
        """Load the sentence-transformer model."""
        try:
            self._embeddings = HuggingFaceEmbeddings(
                model_name=self.model_name,
                model_kwargs=MODEL_KWARGS,
                encode_kwargs=ENCODE_KWARGS,
            )
            # Warm-up call to ensure model is loaded
            _ = self._embeddings.embed_query("hello world")
            logger.info(f"✅ Embedding model ready: {self.model_name}")
        except Exception as e:
            logger.error(f"❌ Failed to load embedding model: {e}")
            raise RuntimeError(f"Cannot load embeddings model '{self.model_name}': {e}") from e

    @property
    def embeddings(self) -> HuggingFaceEmbeddings:
        """Return the underlying LangChain embeddings object."""
        if self._embeddings is None:
            self._load()
        return self._embeddings

    def embed_query(self, text: str) -> list[float]:
        """Embed a single query string."""
        return self._embeddings.embed_query(text)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Embed a batch of documents."""
        return self._embeddings.embed_documents(texts)
