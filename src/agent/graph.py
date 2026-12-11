# =============================================================================
# RAG Agent — Agent Core
# =============================================================================
# Simple RAG: retrieve -> format context with citations -> answer via LLM.
# =============================================================================

from __future__ import annotations

from typing import List, Optional

from llama_index.core import Settings as LlamaSettings
from llama_index.core.base.llms.types import ChatMessage, MessageRole

from src.config import settings
from src.embeddings.provider import EmbeddingProvider
from src.llms.nvidia_nim import NVIDIAOpenAILLM
from src.retrieval.hybrid import HybridRetriever
from src.vectorstore.store import VectorStore


class RAGAgent:
    """RAG Agent: retrieves documents, formats context with citations, answers via LLM."""

    def __init__(self) -> None:
        self.settings = settings
        self.vector_store = VectorStore()
        self.embedding_provider = EmbeddingProvider()

        # Configure global LlamaIndex settings for LLM only
        LlamaSettings.llm = NVIDIAOpenAILLM()

        self.retriever = HybridRetriever(
            vector_store=self.vector_store,
            top_k_vector=settings.top_k_vector,
            top_k_keyword=settings.top_k_keyword,
            top_k_final=settings.top_k_final,
            rerank_enabled=settings.rerank_enabled,
        )

    async def answer(self, question: str) -> str:
        """Answer a user question using RAG with citations.
        Falls back to normal chat when no documents are indexed.

        Args:
            question: The user's question.

        Returns:
            Answer string with inline citations (if documents exist).
        """
        nodes = self.retriever.retrieve(question)

        if not nodes:
            # Normal chat fallback — no documents indexed yet
            system_prompt = (
                "You are a helpful assistant. Answer the user's question "
                "naturally. If they ask about documents, let them know they "
                "can upload PDF, MD, TXT, DOCX, or PPTX files so you can "
                "answer from those documents with citations. "
                "Answer in the same language as the user's question."
            )
            messages = [
                ChatMessage(role=MessageRole.SYSTEM, content=system_prompt),
                ChatMessage(role=MessageRole.USER, content=question),
            ]
            response = await LlamaSettings.llm.achat(messages)
            return str(response.message.content or "")

        # Build context with source citations
        context_parts: List[str] = []
        for node in nodes:
            content = node.node.get_content()
            meta = node.node.metadata or {}
            source = meta.get("file_name", "unknown")
            page = meta.get("page_label", meta.get("page", "N/A"))
            context_parts.append(
                f"[Source: {source} | Page: {page}]\n{content}"
            )

        context = "\n\n---\n\n".join(context_parts)

        system_prompt = (
            "You are a helpful assistant that answers questions based ONLY on the "
            "provided document context. Always cite your sources by mentioning the "
            "file name and page number when available. If the answer is not in the "
            "context, say you don't know based on the provided documents. "
            "Answer in the same language as the user's question."
        )

        user_prompt = (
            f"Context from documents:\n{context}\n\n"
            f"Question: {question}\n\n"
            f"Please answer based on the context above and cite your sources."
        )

        messages = [
            ChatMessage(role=MessageRole.SYSTEM, content=system_prompt),
            ChatMessage(role=MessageRole.USER, content=user_prompt),
        ]

        response = await LlamaSettings.llm.achat(messages)
        return str(response.message.content or "")

    def answer_sync(self, question: str) -> str:
        """Synchronous wrapper for answer()."""
        import asyncio

        return asyncio.run(self.answer(question))

    def get_retriever(self) -> HybridRetriever:
        """Return the underlying retriever (for evaluation)."""
        return self.retriever

    def get_vector_store(self) -> VectorStore:
        """Return the underlying vector store."""
        return self.vector_store