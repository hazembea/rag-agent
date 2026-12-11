# =============================================================================
# RAG Agent — Vector Store (ChromaDB)
# =============================================================================

from __future__ import annotations

from pathlib import Path
from typing import List

import chromadb
from llama_index.core import VectorStoreIndex, StorageContext
from llama_index.core.schema import TextNode
from llama_index.vector_stores.chroma import ChromaVectorStore

from src.config import settings
from src.embeddings.provider import EmbeddingProvider


class VectorStore:
    """ChromaDB-backed vector store with persistence."""

    def __init__(self) -> None:
        self.persist_dir = Path(settings.chroma_persist_dir)
        self.persist_dir.mkdir(parents=True, exist_ok=True)

        self._client = chromadb.PersistentClient(path=str(self.persist_dir))

        # Get or create collection by NAME (not UUID) to avoid mismatch
        try:
            self._collection = self._client.get_or_create_collection(
                settings.collection_name
            )
        except Exception:
            # If collection exists but is corrupted, delete and recreate
            try:
                self._client.delete_collection(settings.collection_name)
            except Exception:
                pass
            self._collection = self._client.create_collection(
                settings.collection_name
            )

        self._vector_store = ChromaVectorStore(
            chroma_collection=self._collection
        )
        self._storage_context = StorageContext.from_defaults(
            vector_store=self._vector_store
        )
        self._index = None

        # Get embedding model directly
        self._embed_model = EmbeddingProvider().get()

    def build_index(self, nodes: List[TextNode]) -> VectorStoreIndex:
        """Build (or rebuild) the vector index from text nodes."""
        self._index = VectorStoreIndex(
            nodes=nodes,
            storage_context=self._storage_context,
            embed_model=self._embed_model,
        )
        return self._index

    def insert_nodes(self, nodes: List[TextNode]) -> None:
        """Insert additional nodes into an existing index."""
        if self._index is None:
            self._index = self.build_index(nodes)
        else:
            for node in nodes:
                self._index.insert_nodes([node])

    def as_query_engine(self, similarity_top_k: int = 5):
        """Return a query engine for the index."""
        if self._index is None:
            # Create empty index instead of loading from ChromaDB (avoids UUID mismatch)
            self._index = VectorStoreIndex(
                nodes=[],
                storage_context=self._storage_context,
                embed_model=self._embed_model,
            )
        return self._index.as_query_engine(
            similarity_top_k=similarity_top_k
        )

    def get_collection_count(self) -> int:
        """Return the number of documents in the collection."""
        try:
            return self._collection.count()
        except Exception:
            return 0

    def reset(self) -> None:
        """Delete all data in the collection."""
        try:
            self._client.delete_collection(settings.collection_name)
        except Exception:
            pass
        self._collection = self._client.create_collection(
            settings.collection_name
        )
        self._vector_store = ChromaVectorStore(
            chroma_collection=self._collection
        )
        self._storage_context = StorageContext.from_defaults(
            vector_store=self._vector_store
        )
        self._index = None