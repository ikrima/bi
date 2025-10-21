"""
Unified LLM client for OpenAI and Anthropic
"""
from typing import Optional, List, Dict, Any
from openai import AsyncOpenAI
from anthropic import AsyncAnthropic
from .config import get_settings

settings = get_settings()


class LLMClient:
    """Unified interface for different LLM providers"""

    def __init__(self):
        self.openai = AsyncOpenAI(api_key=settings.OPENAI_API_KEY)
        self.anthropic = AsyncAnthropic(api_key=settings.ANTHROPIC_API_KEY)

    async def chat_completion(
        self,
        messages: List[Dict[str, str]],
        provider: str = "openai",
        model: Optional[str] = None,
        temperature: float = 0.7,
        max_tokens: int = 1000,
        **kwargs
    ) -> str:
        """
        Get chat completion from specified provider

        Args:
            messages: List of message dicts with 'role' and 'content'
            provider: 'openai' or 'anthropic'
            model: Model name (uses default if not specified)
            temperature: Sampling temperature
            max_tokens: Maximum tokens to generate

        Returns:
            Generated text response
        """
        if provider == "openai":
            return await self._openai_completion(messages, model, temperature, max_tokens, **kwargs)
        elif provider == "anthropic":
            return await self._anthropic_completion(messages, model, temperature, max_tokens, **kwargs)
        else:
            raise ValueError(f"Unknown provider: {provider}")

    async def _openai_completion(
        self,
        messages: List[Dict[str, str]],
        model: Optional[str],
        temperature: float,
        max_tokens: int,
        **kwargs
    ) -> str:
        """OpenAI completion"""
        response = await self.openai.chat.completions.create(
            model=model or settings.OPENAI_MODEL,
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
            **kwargs
        )
        return response.choices[0].message.content

    async def _anthropic_completion(
        self,
        messages: List[Dict[str, str]],
        model: Optional[str],
        temperature: float,
        max_tokens: int,
        **kwargs
    ) -> str:
        """Anthropic completion"""
        # Convert OpenAI-style messages to Anthropic format
        system_message = None
        anthropic_messages = []

        for msg in messages:
            if msg["role"] == "system":
                system_message = msg["content"]
            else:
                anthropic_messages.append({
                    "role": msg["role"],
                    "content": msg["content"]
                })

        response = await self.anthropic.messages.create(
            model=model or settings.ANTHROPIC_MODEL,
            system=system_message,
            messages=anthropic_messages,
            temperature=temperature,
            max_tokens=max_tokens,
            **kwargs
        )
        return response.content[0].text

    async def generate_embedding(
        self,
        text: str,
        model: Optional[str] = None
    ) -> List[float]:
        """
        Generate embedding vector for text

        Args:
            text: Text to embed
            model: Embedding model name

        Returns:
            Embedding vector
        """
        response = await self.openai.embeddings.create(
            model=model or settings.EMBEDDING_MODEL,
            input=text
        )
        return response.data[0].embedding

    async def generate_embeddings_batch(
        self,
        texts: List[str],
        model: Optional[str] = None
    ) -> List[List[float]]:
        """
        Generate embeddings for multiple texts

        Args:
            texts: List of texts to embed
            model: Embedding model name

        Returns:
            List of embedding vectors
        """
        response = await self.openai.embeddings.create(
            model=model or settings.EMBEDDING_MODEL,
            input=texts
        )
        return [item.embedding for item in response.data]


# Global client instance
llm_client = LLMClient()
