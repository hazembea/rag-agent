# =============================================================================
# RAG Agent — Reranker (standalone)
# =============================================================================
# Reusable cross-encoder reranking for evaluation and retrieval.
# =============================================================================

from __future__ import annotations

from typing import List

from llama_index.core.schema import NodeWithScore


class Reranker:
    """Cross-encoder based reranker."""

    def __init__(self, model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2") -> None:
        self.model_name = model_name
        self._model = None

    def _load(self):
        if self._model is None:
            from sentence_transformers import CrossEncoder

            self._model = CrossEncoder(self.model_name)
        return self._model

    def rerank(
        self,
        query: str,
        nodes: List[NodeWithScore],
        top_k: int | None = None,
    ) -> List[NodeWithScore]:
        """Rerank nodes by relevance to the query.

        Args:
            query: The user question.
            nodes: Candidate nodes with initial scores.
            top_k: Return only top-k after reranking.

        Returns:
            Reranked list of NodeWithScore.
        """
        if not nodes:
            return []

        try:
            model = self._load()
            pairs = [[query, node.node.get_content()] for node in nodes]
            scores = model.predict(pairs)

            for node, score in zip(nodes, scores):
                node.score = float(score)

            nodes.sort(key=lambda n: n.score or 0.0, reverse=True)
        except Exception:  # noqa: BLE001
            # Keep original order if reranker fails
            pass

        if top_k is not None:
            nodes = nodes[:top_k]

        return nodes