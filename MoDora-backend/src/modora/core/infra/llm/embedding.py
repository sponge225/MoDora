from __future__ import annotations

import asyncio
import logging
import random
from typing import List, Union

import httpx

from modora.core.infra.llm.base import _build_headers, _normalize_endpoint, _post_json
from modora.core.infra.llm.usage import (
    add_usage,
    estimate_text_tokens,
    usage_from_response,
)
from modora.core.settings import Settings

logger = logging.getLogger(__name__)


class AsyncEmbeddingClient:
    def __init__(self, settings: Settings | None = None):
        self.settings = settings or Settings()
        self.embedding_api_key = self.settings.embedding_api_key
        self.embedding_api_base = self.settings.embedding_api_base
        self.embedding_model_name = (
            self.settings.embedding_model_name or "text-embedding-3-large"
        )
        self.max_attempts = max(1, int(self.settings.remote_llm_max_attempts or 1))
        self.base_delay_s = max(0.0, float(self.settings.remote_llm_base_delay_s or 0.0))
        self.max_delay_s = max(
            self.base_delay_s, float(self.settings.remote_llm_max_delay_s or 0.0)
        )

    def _uses_multimodal_endpoint(self) -> bool:
        model = (self.embedding_model_name or "").lower()
        return "embedding-vision" in model or "multimodal" in model

    @staticmethod
    def _is_retryable_error(exc: Exception) -> bool:
        if isinstance(exc, (httpx.ConnectError, httpx.ReadTimeout, httpx.TimeoutException)):
            return True
        if isinstance(exc, httpx.TransportError):
            return True
        if isinstance(exc, httpx.HTTPStatusError):
            status_code = exc.response.status_code if exc.response is not None else None
            return status_code == 429 or (
                status_code is not None and 500 <= status_code < 600
            )
        return False

    @staticmethod
    def _status_code(exc: Exception) -> int | None:
        response = getattr(exc, "response", None)
        return getattr(response, "status_code", None)

    @staticmethod
    def _retry_after_seconds(exc: Exception) -> float | None:
        response = getattr(exc, "response", None)
        headers = getattr(response, "headers", None)
        if not headers:
            return None
        retry_after = headers.get("retry-after") or headers.get("Retry-After")
        if not retry_after:
            return None
        try:
            return max(0.0, float(retry_after))
        except ValueError:
            return None

    async def _post_json_with_retry(
        self,
        url: str,
        *,
        payload: dict,
        headers: dict[str, str],
        timeout: float,
        batch_size: int,
    ) -> dict:
        last_error: Exception | None = None
        for attempt in range(1, self.max_attempts + 1):
            try:
                return await _post_json(
                    url, payload=payload, headers=headers, timeout=timeout
                )
            except Exception as e:
                last_error = e
                retryable = self._is_retryable_error(e)
                status_code = self._status_code(e)
                if not retryable or attempt >= self.max_attempts:
                    break

                retry_after_s = self._retry_after_seconds(e)
                if retry_after_s is None:
                    jitter_s = random.uniform(0.0, 0.5)
                    retry_after_s = min(
                        self.max_delay_s,
                        self.base_delay_s * (2 ** (attempt - 1)) + jitter_s,
                    )
                logger.warning(
                    "Embedding call failed, retrying "
                    f"(attempt={attempt}/{self.max_attempts}, "
                    f"sleep_s={retry_after_s:.2f}, "
                    f"status_code={status_code}, "
                    f"batch_size={batch_size}, "
                    f"model={self.embedding_model_name}, "
                    f"error={e})"
                )
                await asyncio.sleep(retry_after_s)

        logger.error(
            "Embedding call failed after retries "
            f"(max_attempts={self.max_attempts}, "
            f"status_code={self._status_code(last_error) if last_error else None}, "
            f"batch_size={batch_size}, "
            f"model={self.embedding_model_name}, "
            f"error={last_error if last_error else 'unknown error'})"
        )
        if last_error is not None:
            raise last_error
        raise RuntimeError("Embedding call failed")

    async def embed(
        self,
        text: Union[str, List[str]],
        *,
        source: str | None = None,
    ) -> List[List[float]]:
        if isinstance(text, str):
            text = [text]

        if not self.embedding_api_base:
            raise ValueError("Embedding API base URL not configured")
        if not self.embedding_api_key:
            raise ValueError("Embedding API key not configured")

        headers = _build_headers(self.embedding_api_key)

        try:
            if self._uses_multimodal_endpoint():
                url = _normalize_endpoint(
                    self.embedding_api_base, "embeddings/multimodal"
                )
                embeddings: List[List[float]] = []
                for item in text:
                    payload = {
                        "model": self.embedding_model_name,
                        "input": [{"type": "text", "text": item}],
                    }
                    data = await self._post_json_with_retry(
                        url,
                        payload=payload,
                        headers=headers,
                        timeout=60.0,
                        batch_size=1,
                    )
                    embedding = (
                        data.get("data", {}).get("embedding")
                        if isinstance(data.get("data"), dict)
                        else None
                    )
                    if not isinstance(embedding, list):
                        raise ValueError(
                            f"Unexpected multimodal embedding API response format: {data}"
                        )
                    embeddings.append(embedding)

                add_usage(
                    sum(estimate_text_tokens(item) for item in text),
                    0,
                    source=source,
                )
                return embeddings

            url = _normalize_endpoint(self.embedding_api_base, "embeddings")
            payload = {
                "model": self.embedding_model_name,
                "input": text,
            }
            data = await self._post_json_with_retry(
                url,
                payload=payload,
                headers=headers,
                timeout=60.0,
                batch_size=len(text),
            )
            if "data" not in data:
                raise ValueError(f"Unexpected embedding API response format: {data}")

            usage = usage_from_response(data)
            if usage is None:
                add_usage(
                    sum(estimate_text_tokens(item) for item in text),
                    0,
                    source=source,
                )
            else:
                add_usage(*usage, source=source)

            results = sorted(data["data"], key=lambda x: x["index"])
            return [item["embedding"] for item in results]

        except Exception as e:
            logger.error(f"Failed to get embeddings: {e}")
            raise

    async def get_embedding(
        self,
        text: Union[str, List[str]],
        *,
        source: str | None = None,
    ) -> List[List[float]]:
        return await self.embed(text, source=source)
