"""LLM backends. The classifier and responder only need two operations:

* complete_json(system, user, schema) -> dict     (one short structured answer)
* stream_text(system, user)        -> AsyncIterator[str]

Providers:
  anthropic - Claude (paid API).                       ANTHROPIC_API_KEY
  ollama    - local models on your machine, free.     needs the Ollama app running
  groq      - hosted open models, free tier.          GROQ_API_KEY
  openai    - any other OpenAI-compatible server.     OPENAI_BASE_URL, OPENAI_API_KEY
"""

from __future__ import annotations

import json
import logging
import os
import re
from collections.abc import AsyncIterator
from dataclasses import dataclass
from typing import Protocol

logger = logging.getLogger("standup-agent")


class LLMBackend(Protocol):
    name: str
    classifier_model: str
    reply_model: str

    async def complete_json(self, system: str, user: str, schema: dict) -> dict: ...

    def stream_text(self, system: str, user: str, max_tokens: int = 300) -> AsyncIterator[str]: ...


# --------------------------------------------------------------------------- Claude


@dataclass
class AnthropicBackend:
    classifier_model: str = "claude-haiku-5-5"
    reply_model: str = "claude-sonnet-5-5"
    name: str = "anthropic"

    def __post_init__(self) -> None:
        import anthropic

        self.client = anthropic.AsyncAnthropic()

    async def complete_json(self, system: str, user: str, schema: dict) -> dict:
        resp = await self.client.messages.create(
            model=self.classifier_model,
            max_tokens=256,
            # Latency matters more than depth here: low effort, no thinking.
            thinking={"type": "disabled"},
            output_config={"effort": "low", "format": {"type": "json_schema", "schema": schema}},
            system=[{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}],
            messages=[{"role": "user", "content": user}],
        )
        if resp.stop_reason == "refusal":
            raise RuntimeError("classifier refused")
        text = next((b.text for b in resp.content if b.type == "text"), "{}")
        return json.loads(text)

    async def stream_text(
        self, system: str, user: str, max_tokens: int = 300
    ) -> AsyncIterator[str]:
        async with self.client.beta.messages.stream(
            model=self.reply_model,
            max_tokens=max_tokens,
            # Spoken replies are short; low effort and no thinking keep latency down.
            thinking={"type": "between_tools"},
            output_config={"effort": "low"},
            # Server-side fallback: if the model declines, the API retries on a fallback model.
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",
            system=[{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}],
            messages=[{"role": "user", "content": user}],
        ) as stream:
            async for chunk in stream.text_stream:
                yield chunk


# --------------------------------------------------------------------------- OpenAI-compatible

_JSON_BLOCK = re.compile(r"\{.*\}", re.S)


@dataclass
class OpenAICompatBackend:
    """Ollama, Groq, or any server speaking the OpenAI chat-completions API."""

    name: str
    base_url: str
    api_key: str
    classifier_model: str
    reply_model: str

    def __post_init__(self) -> None:
        import openai

        self.client = openai.AsyncOpenAI(base_url=self.base_url, api_key=self.api_key)

    async def complete_json(self, system: str, user: str, schema: dict) -> dict:
        keys = ", ".join(schema.get("properties", {}))
        resp = await self.client.chat.completions.create(
            model=self.classifier_model,
            temperature=0,
            max_tokens=200,
            response_format={"type": "json_object"},
            messages=[
                {
                    "role": "system",
                    "content": f"{system}\n\nRespond with ONE JSON object with exactly these "
                    f"keys: {keys}. No other text.\nJSON schema: {json.dumps(schema)}",
                },
                {"role": "user", "content": user},
            ],
        )
        text = resp.choices[0].message.content or "{}"
        m = _JSON_BLOCK.search(text)  # small models sometimes wrap JSON in prose
        return json.loads(m.group(0) if m else text)

    async def stream_text(
        self, system: str, user: str, max_tokens: int = 300
    ) -> AsyncIterator[str]:
        stream = await self.client.chat.completions.create(
            model=self.reply_model,
            temperature=0.4,
            max_tokens=max_tokens,
            stream=True,
            messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
        )
        async for chunk in stream:
            if chunk.choices and chunk.choices[0].delta.content:
                yield chunk.choices[0].delta.content

    async def warmup(self) -> None:
        """Ollama loads a model on first use (several seconds); do that before the call."""
        await self.client.chat.completions.create(
            model=self.reply_model, max_tokens=1, messages=[{"role": "user", "content": "hi"}]
        )


# --------------------------------------------------------------------------- factory

PROVIDER_DEFAULTS = {
    # provider: (classifier model, reply model)
    "anthropic": ("claude-haiku-5-5", "claude-sonnet-5-5"),
    "ollama": ("qwen2.5:3b", "qwen2.5:3b"),
    "groq": ("llama-3.1-8b-instant", "llama-3.3-70b-versatile"),
    "openai": ("", ""),
}


def _model_override(var: str, provider: str) -> str | None:
    """Env override, ignoring Claude model names left over when switching away from Claude."""
    value = (os.getenv(var) or "").strip()
    if value.startswith("claude-") and provider != "anthropic":
        logger.warning("ignoring %s=%s: not a %s model", var, value, provider)
        return None
    return value or None


def make_backend(provider: str | None = None) -> LLMBackend | None:
    """Build the configured backend, or None if it has no credentials (rules-only mode)."""
    provider = (provider or os.getenv("LLM_PROVIDER", "anthropic")).lower()
    if provider not in PROVIDER_DEFAULTS:
        raise ValueError(f"LLM_PROVIDER must be one of {sorted(PROVIDER_DEFAULTS)}")
    d_cls, d_reply = PROVIDER_DEFAULTS[provider]
    cls_model = _model_override("CLASSIFIER_MODEL", provider) or d_cls
    reply_model = _model_override("REPLY_MODEL", provider) or d_reply

    if provider == "anthropic":
        if not (os.getenv("ANTHROPIC_API_KEY") or os.getenv("ANTHROPIC_AUTH_TOKEN")):
            return None
        return AnthropicBackend(cls_model, reply_model)
    if provider == "ollama":
        base = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434/v1")
        return OpenAICompatBackend("ollama", base, "ollama", cls_model, reply_model)
    if provider == "groq":
        key = os.getenv("GROQ_API_KEY")
        if not key:
            return None
        return OpenAICompatBackend(
            "groq", "https://api.groq.com/openai/v1", key, cls_model, reply_model
        )
    base, key = os.getenv("OPENAI_BASE_URL"), os.getenv("OPENAI_API_KEY", "none")
    if not base or not cls_model:
        raise ValueError("provider 'openai' needs OPENAI_BASE_URL, CLASSIFIER_MODEL, REPLY_MODEL")
    return OpenAICompatBackend("openai", base, key, cls_model, reply_model)
