# =============================================================================
# RAG Agent — Embedding Provider
# =============================================================================
# Local sentence-transformers embeddings via LlamaIndex.
# =============================================================================

from __future__ import annotations

from llama_index.embeddings.huggingface import HuggingFaceEmbedding

from src.config import settings


class EmbeddingProvider:
    """Provides the embedding model used for vectorization."""

    def __init__(self) -> None:
        self.model = HuggingFaceEmbedding(
            model_name=settings.embedding_model,
        )

    def get(self) -> HuggingFaceEmbedding:
        """Return the embedding model instance."""
        return self.model