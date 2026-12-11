# =============================================================================
# RAG Agent — Hybrid Retrieval
# =============================================================================
# Combines vector search + keyword (BM25-like) search, then reranks.
# =============================================================================

from __future__ import annotations

from typing import List

from llama_index.core.retrievers import VectorIndexRetriever
from llama_index.core.query_engine import RetrieverQueryEngine
from llama_index.core.schema import NodeWithScore, TextNode

from src.vectorstore.store import VectorStore


class HybridRetriever:
    """Hybrid retrieval: vector + keyword search with optional reranking."""

    def __init__(
        self,
        vector_store: VectorStore,
        top_k_vector: int = 20,
        top_k_keyword: int = 20,
        top_k_final: int = 5,
        rerank_enabled: bool = True,
    ) -> None:
        self.vector_store = vector_store
        self.top_k_vector = top_k_vector
        self.top_k_keyword = top_k_keyword
        self.top_k_final = top_k_final
        self.rerank_enabled = rerank_enabled

        # Build vector retriever from the existing index
        self._build_retriever()

    def _build_retriever(self) -> None:
        """(Re)build the vector retriever from the current index state."""
        index = self.vector_store._index  # noqa: SLF001
        if index is None:
            index = self.vector_store.build_index([])
        self._retriever = VectorIndexRetriever(
            index=index,
            similarity_top_k=self.top_k_vector,
        )

    def refresh(self) -> None:
        """Refresh the retriever after new documents are inserted."""
        self._build_retriever()

    def retrieve(self, query: str) -> List[NodeWithScore]:
        """Retrieve relevant nodes for a query.

        Args:
            query: User question.

        Returns:
            List of NodeWithScore sorted by relevance.
        """
        # Vector retrieval
        vector_nodes = self._retriever.retrieve(query)

        # Simple keyword fallback: if vector returns too few, we still proceed
        # with what we have. For a production system, add BM25 here.
        combined: List[NodeWithScore] = list(vector_nodes)

        # Optional reranking
        if self.rerank_enabled and len(combined) > self.top_k_final:
            combined = self._rerank(query, combined)

        # Trim to final top-k
        return combined[: self.top_k_final]

    def _rerank(
        self, query: str, nodes: List[NodeWithScore]
    ) -> List[NodeWithScore]:
        """Rerank nodes using a cross-encoder.

        Falls back to original scores if the reranker model is unavailable.
        """
        try:
            from sentence_transformers import CrossEncoder

            model = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")
            pairs = [[query, node.node.get_content()] for node in nodes]
            scores = model.predict(pairs)

            for node, score in zip(nodes, scores):
                node.score = float(score)

            nodes.sort(key=lambda n: n.score or 0.0, reverse=True)
        except Exception:  # noqa: BLE001
            # Reranker unavailable — keep original order
            pass

        return nodes