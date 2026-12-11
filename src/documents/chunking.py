# =============================================================================
# RAG Agent — Chunking
# =============================================================================
# Smart text chunking with metadata preservation.
# =============================================================================

from __future__ import annotations

from typing import List

from llama_index.core import Document
from llama_index.core.node_parser import SentenceSplitter
from llama_index.core.schema import TextNode


class Chunker:
    """Split documents into overlapping chunks while preserving metadata."""

    def __init__(
        self,
        chunk_size: int = 512,
        chunk_overlap: int = 50,
    ) -> None:
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self._splitter = SentenceSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )

    def chunk(self, documents: List[Document]) -> List[TextNode]:
        """Split documents into chunks.

        Args:
            documents: List of LlamaIndex Document objects.

        Returns:
            List of TextNode objects with embedded metadata.
        """
        nodes = self._splitter.get_nodes_from_documents(documents)
        return nodes

    def chunk_single(self, document: Document) -> List[TextNode]:
        """Split a single document into chunks."""
        return self.chunk([document])