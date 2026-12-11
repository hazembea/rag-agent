# =============================================================================
# RAG Agent — Unit Tests
# =============================================================================

from __future__ import annotations

from src.documents.chunking import Chunker
from src.retrieval.reranker import Reranker


def test_chunker_creates_nodes():
    """Chunker should split a document into nodes."""
    from llama_index.core import Document

    doc = Document(
        text="This is a test document. " * 20,
        metadata={"file_name": "test.pdf", "file_type": ".pdf"},
    )
    chunker = Chunker(chunk_size=50, chunk_overlap=5)
    nodes = chunker.chunk([doc])

    assert len(nodes) > 1, "Should create multiple chunks"
    assert all(hasattr(n, "metadata") for n in nodes)


def test_reranker_orders_by_score():
    """Reranker should reorder nodes by relevance score."""
    from llama_index.core.schema import NodeWithScore, TextNode

    node_a = NodeWithScore(
        node=TextNode(text="python programming language", metadata={}),
        score=0.1,
    )
    node_b = NodeWithScore(
        node=TextNode(text="cooking recipes and food", metadata={}),
        score=0.2,
    )

    reranker = Reranker()
    results = reranker.rerank(
        query="python programming",
        nodes=[node_a, node_b],
        top_k=2,
    )

    assert len(results) == 2
    # After reranking, the python-related node should rank higher
    assert results[0].node.get_content() == "python programming language"


def test_reranker_respects_top_k():
    """Reranker should limit results to top_k."""
    from llama_index.core.schema import NodeWithScore, TextNode

    nodes = [
        NodeWithScore(node=TextNode(text=f"doc {i}", metadata={}), score=float(i))
        for i in range(5)
    ]

    reranker = Reranker()
    results = reranker.rerank(query="test", nodes=nodes, top_k=2)

    assert len(results) == 2