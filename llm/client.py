"""Unified OpenAI-compatible LLM client (supports vLLM, Ollama, OpenAI, and graceful offline fallback).

Mirrors `CIcode-main/llm/client.py`.
"""
from __future__ import annotations

from typing import Dict, List, Optional

from config import Settings

try:
    from openai import OpenAI
except ImportError:
    OpenAI = None  # type: ignore


class LLMClient:
    """Thin wrapper over any OpenAI-compatible chat completions server."""

    def __init__(self, cfg: Settings):
        self.cfg = cfg
        self._client = None
        if cfg.llm_enabled and OpenAI is not None:
            self._client = OpenAI(
                base_url=cfg.llm_base_url,
                api_key=cfg.llm_api_key,
                timeout=cfg.llm_timeout,
                max_retries=0,
            )

    def complete(
        self,
        messages: List[Dict[str, str]],
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
    ) -> Optional[str]:
        """Return assistant text, or `None` if LLM is disabled or unreachable."""
        if self._client is None:
            return None
        try:
            resp = self._client.chat.completions.create(
                model=self.cfg.llm_model,
                messages=messages,
                temperature=self.cfg.llm_temperature if temperature is None else temperature,
                max_tokens=self.cfg.llm_max_tokens if max_tokens is None else max_tokens,
            )
            content = resp.choices[0].message.content
            return content.strip() if content else None
        except Exception:
            return None
