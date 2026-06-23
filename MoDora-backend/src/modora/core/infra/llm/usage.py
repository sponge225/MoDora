from __future__ import annotations

import contextvars
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, Iterator


@dataclass
class TokenUsage:
    prompt_tokens: int = 0
    completion_tokens: int = 0
    embedding_input_tokens: int = 0
    embedding_output_tokens: int = 0
    embedding_query_input_tokens: int = 0
    embedding_index_input_tokens: int = 0

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens

    def as_dict(self) -> dict[str, int]:
        return {
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.total_tokens,
            "embedding_input_tokens": self.embedding_input_tokens,
            "embedding_output_tokens": self.embedding_output_tokens,
            "embedding_query_input_tokens": self.embedding_query_input_tokens,
            "embedding_index_input_tokens": self.embedding_index_input_tokens,
        }


_current_usage: contextvars.ContextVar[TokenUsage | None] = contextvars.ContextVar(
    "modora_llm_token_usage",
    default=None,
)


def get_current_usage() -> TokenUsage | None:
    return _current_usage.get()


@contextmanager
def track_token_usage() -> Iterator[TokenUsage]:
    usage = TokenUsage()
    token = _current_usage.set(usage)
    try:
        yield usage
    finally:
        _current_usage.reset(token)


def add_usage(
    prompt_tokens: int = 0,
    completion_tokens: int = 0,
    *,
    source: str | None = None,
) -> None:
    usage = _current_usage.get()
    if usage is None:
        return
    prompt_tokens = int(prompt_tokens or 0)
    completion_tokens = int(completion_tokens or 0)
    usage.prompt_tokens += prompt_tokens
    usage.completion_tokens += completion_tokens
    if source and source.startswith("embedding"):
        usage.embedding_input_tokens += prompt_tokens
        usage.embedding_output_tokens += completion_tokens
        if source == "embedding_query":
            usage.embedding_query_input_tokens += prompt_tokens
        elif source == "embedding_index":
            usage.embedding_index_input_tokens += prompt_tokens


def usage_from_response(response: Any) -> tuple[int, int] | None:
    raw_usage = getattr(response, "usage", None)
    if raw_usage is None and isinstance(response, dict):
        raw_usage = response.get("usage")
    if raw_usage is None:
        return None

    if isinstance(raw_usage, dict):
        prompt = raw_usage.get("prompt_tokens") or raw_usage.get("input_tokens") or 0
        completion = (
            raw_usage.get("completion_tokens")
            or raw_usage.get("output_tokens")
            or 0
        )
        return int(prompt or 0), int(completion or 0)

    prompt = (
        getattr(raw_usage, "prompt_tokens", None)
        or getattr(raw_usage, "input_tokens", None)
        or 0
    )
    completion = (
        getattr(raw_usage, "completion_tokens", None)
        or getattr(raw_usage, "output_tokens", None)
        or 0
    )
    return int(prompt or 0), int(completion or 0)


def estimate_text_tokens(text: str) -> int:
    if not text:
        return 0
    try:
        import tiktoken

        enc = tiktoken.get_encoding("cl100k_base")
        return len(enc.encode(str(text)))
    except Exception:
        return max(1, len(str(text)) // 4)
