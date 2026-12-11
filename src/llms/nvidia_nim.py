# =============================================================================
# RAG Agent — NVIDIA NIM LLM Wrapper
# =============================================================================
# Custom LLM that calls NVIDIA NIM API (OpenAI-compatible) without
# validating against OpenAI's model list.
# =============================================================================

from __future__ import annotations

from typing import Any, AsyncGenerator, Optional, Sequence

from llama_index.core.llms.llm import LLM
from llama_index.core.base.llms.types import (
    ChatMessage,
    ChatResponse,
    CompletionResponse,
    LLMMetadata,
    MessageRole,
)
from llama_index.core.llms.callbacks import llm_chat_callback, llm_completion_callback
from openai import AsyncOpenAI

from src.config import settings


class NVIDIAOpenAILLM(LLM):
    """Wrapper around NVIDIA NIM API (OpenAI-compatible endpoint)."""

    def __init__(
        self,
        model: str = settings.model,
        api_base: str = settings.openai_base_url,
        api_key: str = settings.nvidia_api_key,
        temperature: float = 0.1,
        max_tokens: Optional[int] = None,
    ) -> None:
        super().__init__()
        self._model = model
        self._client = AsyncOpenAI(
            base_url=api_base,
            api_key=api_key,
        )
        self._temperature = temperature
        self._max_tokens = max_tokens or 4096

    @property
    def metadata(self) -> LLMMetadata:
        return LLMMetadata(
            model_name=self._model,
            temperature=self._temperature,
            max_tokens=self._max_tokens,
            is_chat_model=True,
        )

    # ------------------------------------------------------------------
    # Chat
    # ------------------------------------------------------------------
    @llm_chat_callback()
    def chat(self, messages: Sequence[ChatMessage], **kwargs: Any) -> ChatResponse:
        import asyncio

        return asyncio.run(self.achat(messages, **kwargs))

    @llm_chat_callback()
    async def achat(
        self,
        messages: Sequence[ChatMessage],
        **kwargs: Any,
    ) -> ChatResponse:
        openai_messages = [
            {
                "role": m.role.value if hasattr(m.role, "value") else str(m.role),
                "content": m.content or "",
            }
            for m in messages
        ]

        response = await self._client.chat.completions.create(
            model=self._model,
            messages=openai_messages,
            temperature=self._temperature,
            max_tokens=self._max_tokens,
        )

        content = response.choices[0].message.content or ""
        return ChatResponse(
            message=ChatMessage(role=MessageRole.ASSISTANT, content=content),
            raw=response,
        )

    # ------------------------------------------------------------------
    # Completion
    # ------------------------------------------------------------------
    @llm_completion_callback()
    def complete(self, prompt: str, **kwargs: Any) -> CompletionResponse:
        import asyncio

        return asyncio.run(self.acomplete(prompt, **kwargs))

    @llm_completion_callback()
    async def acomplete(
        self,
        prompt: str,
        **kwargs: Any,
    ) -> CompletionResponse:
        response = await self._client.chat.completions.create(
            model=self._model,
            messages=[{"role": "user", "content": prompt}],
            temperature=self._temperature,
            max_tokens=self._max_tokens,
        )
        content = response.choices[0].message.content or ""
        return CompletionResponse(text=content, raw=response)

    # ------------------------------------------------------------------
    # Streaming Chat
    # ------------------------------------------------------------------
    @llm_chat_callback()
    def stream_chat(
        self, messages: Sequence[ChatMessage], **kwargs: Any
    ) -> Any:
        import asyncio

        return asyncio.run(self.astream_chat(messages, **kwargs))

    @llm_chat_callback()
    async def astream_chat(
        self,
        messages: Sequence[ChatMessage],
        **kwargs: Any,
    ) -> AsyncGenerator[ChatResponse, None]:
        openai_messages = [
            {
                "role": m.role.value if hasattr(m.role, "value") else str(m.role),
                "content": m.content or "",
            }
            for m in messages
        ]

        response = await self._client.chat.completions.create(
            model=self._model,
            messages=openai_messages,
            temperature=self._temperature,
            max_tokens=self._max_tokens,
            stream=True,
        )

        async for chunk in response:
            delta = chunk.choices[0].delta
            content = delta.content or ""
            yield ChatResponse(
                message=ChatMessage(role=MessageRole.ASSISTANT, content=content),
                delta=content,
                raw=chunk,
            )

    # ------------------------------------------------------------------
    # Streaming Completion
    # ------------------------------------------------------------------
    @llm_completion_callback()
    def stream_complete(
        self, prompt: str, **kwargs: Any
    ) -> Any:
        import asyncio

        return asyncio.run(self.astream_complete(prompt, **kwargs))

    @llm_completion_callback()
    async def astream_complete(
        self,
        prompt: str,
        **kwargs: Any,
    ) -> AsyncGenerator[CompletionResponse, None]:
        response = await self._client.chat.completions.create(
            model=self._model,
            messages=[{"role": "user", "content": prompt}],
            temperature=self._temperature,
            max_tokens=self._max_tokens,
            stream=True,
        )

        async for chunk in response:
            delta = chunk.choices[0].delta
            content = delta.content or ""
            yield CompletionResponse(text=content, delta=content, raw=chunk)