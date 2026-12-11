# =============================================================================
# RAG Agent — Chainlit GUI
# =============================================================================
# Chat interface with file upload, RAG answers, and source citations.
# =============================================================================

from __future__ import annotations

import asyncio
import shutil
from pathlib import Path
from typing import List

import chainlit as cl
from llama_index.core import Document

from src.agent.graph import RAGAgent
from src.config import settings
from src.documents.chunking import Chunker
from src.documents.loader import DocumentLoader
from src.embeddings.provider import EmbeddingProvider
from src.vectorstore.store import VectorStore


# ---------------------------------------------------------------------------
# Global agent instance (initialized on first chat start)
# ---------------------------------------------------------------------------
_agent: RAGAgent | None = None
_vector_store: VectorStore | None = None


def get_agent() -> RAGAgent:
    global _agent
    if _agent is None:
        _agent = RAGAgent()
    return _agent


def get_vector_store() -> VectorStore:
    global _vector_store
    if _vector_store is None:
        _vector_store = VectorStore()
    return _vector_store


# ---------------------------------------------------------------------------
# Chainlit events
# ---------------------------------------------------------------------------

@cl.on_chat_start
async def on_chat_start():
    """Initialize the chat session."""
    agent = get_agent()
    vs = get_vector_store()

    doc_count = vs.get_collection_count()
    await cl.Message(
        content=(
            f"👋 **Welcome to the RAG Agent!**\n\n"
            f"Upload PDF, MD, TXT, DOCX, or PPTX files, then ask questions.\n"
            f"I'll answer using your documents with source citations.\n\n"
            f"📊 Vector store: **{doc_count}** documents indexed.\n\n"
            f"💡 Try uploading a file first, then ask something about it."
        ),
        author="RAG Agent",
    ).send()


@cl.on_message
async def on_message(message: cl.Message):
    """Handle incoming chat messages and file uploads."""

    agent = get_agent()
    vs = get_vector_store()

    # --- Handle file uploads ---
    if message.elements:
        for element in message.elements:
            if element.type == "file" and element.path:
                await _process_uploaded_file(element.path, vs, agent)

        doc_count = vs.get_collection_count()
        await cl.Message(
            content=(
                f"✅ File(s) processed and indexed.\n"
                f"📊 Total documents in store: **{doc_count}**\n\n"
                f"You can now ask questions about your uploaded files."
            ),
            author="RAG Agent",
        ).send()
        return

    # --- Handle text question ---
    if not message.content or not message.content.strip():
        await cl.Message(
            content="Please ask a question or upload a document.",
            author="RAG Agent",
        ).send()
        return

    question = message.content.strip()

    # Show thinking step
    async with cl.Step(name="Retrieving", type="tool") as step:
        step.input = question
        try:
            answer = await agent.answer(question)
            step.output = "Retrieved and generated answer."
        except Exception as exc:  # noqa: BLE001
            step.output = f"Error: {exc}"
            answer = f"❌ Error processing your question: {exc}"

    await cl.Message(
        content=answer,
        author="RAG Agent",
    ).send()


# ---------------------------------------------------------------------------
# File processing
# ---------------------------------------------------------------------------

async def _process_uploaded_file(
    file_path: str,
    vector_store: VectorStore,
    agent: RAGAgent,
) -> None:
    """Load, chunk, embed, and index a single uploaded file.

    Chainlit saves uploaded files to a temp location. We copy them to
    ./data/uploads/ so they persist, then load, chunk, and index them.
    """
    try:
        source_path = Path(file_path)
        if not source_path.exists():
            await cl.Message(
                content=f"❌ File not found: {source_path.name}",
                author="RAG Agent",
            ).send()
            return

        # Persist the file to ./data/uploads/ so it survives restarts
        uploads_dir = Path("./data/uploads")
        uploads_dir.mkdir(parents=True, exist_ok=True)
        dest_path = uploads_dir / source_path.name

        if not dest_path.exists():
            shutil.copy2(str(source_path), str(dest_path))

        # Load the document
        loader = DocumentLoader(data_dir="./data/uploads")
        documents = loader.load_single(str(dest_path))

        if not documents:
            await cl.Message(
                content=f"⚠️ No content extracted from {source_path.name}",
                author="RAG Agent",
            ).send()
            return

        # Chunk into smaller pieces
        chunker = Chunker(chunk_size=512, chunk_overlap=50)
        nodes = chunker.chunk(documents)

        # Add to vector store
        vs_count_before = vector_store.get_collection_count()
        vector_store.insert_nodes(nodes)
        vs_count_after = vector_store.get_collection_count()

        # Refresh the agent's retriever so it sees new data immediately
        agent.retriever.refresh()

        await cl.Message(
            content=(
                f"📄 **{source_path.name}** indexed successfully.\n"
                f"• Chunks added: {len(nodes)}\n"
                f"• Total documents in store: {vs_count_after}"
            ),
            author="RAG Agent",
        ).send()

    except Exception as exc:  # noqa: BLE001
        await cl.Message(
            content=f"❌ Failed to process {Path(file_path).name}: {exc}",
            author="RAG Agent",
        ).send()


# ---------------------------------------------------------------------------
# Entrypoint for `chainlit run main.py`
# ---------------------------------------------------------------------------

def run() -> None:
    """Called by main.py — Chainlit discovers this module automatically."""
    pass