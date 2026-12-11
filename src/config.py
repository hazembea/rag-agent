# =============================================================================
# RAG Agent — Configuration (Pydantic Settings)
# =============================================================================

from __future__ import annotations

from pydantic import Field
from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    """Application settings loaded from environment variables."""

    # --- NVIDIA NIM API (OpenAI-compatible) ---
    openai_base_url: str = Field(
        default="https://integrate.api.nvidia.com/v1",
        description="NVIDIA NIM API base URL",
    )
    nvidia_api_key: str = Field(
        default="",
        description="NVIDIA API key",
    )
    model: str = Field(
        default="nvidia/nemotron-3-ultra-550b-a55b",
        description="LLM model name",
    )

    # --- Embedding ---
    embedding_model: str = Field(
        default="sentence-transformers/all-MiniLM-L6-v2",
        description="HuggingFace sentence-transformers model",
    )

    # --- Vector database ---
    vector_db: str = Field(default="chroma", description="chroma or qdrant")
    chroma_persist_dir: str = Field(
        default="./chroma_db", description="ChromaDB persistence directory"
    )
    collection_name: str = Field(
        default="rag_documents", description="Vector store collection name"
    )

    # --- Retrieval ---
    top_k_vector: int = Field(default=20, description="Vector search top-k")
    top_k_keyword: int = Field(default=20, description="Keyword search top-k")
    top_k_final: int = Field(default=5, description="Final top-k after rerank")
    rerank_enabled: bool = Field(default=True, description="Enable reranking")
    rerank_model: str = Field(
        default="cross-encoder/ms-marco-MiniLM-L-6-v2",
        description="Cross-encoder reranker model",
    )

    # --- Chainlit ---
    chainlit_host: str = Field(default="0.0.0.0", description="Chainlit host")
    chainlit_port: int = Field(default=8000, description="Chainlit port")

    # --- Evaluation ---
    eval_recall_at: int = Field(default=5, description="Recall@k for evaluation")
    eval_threshold: float = Field(
        default=0.85, description="Recall@k threshold (e.g., 0.85 = 85%)"
    )

    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"
        case_sensitive = False
        extra = "ignore"


settings = Settings()