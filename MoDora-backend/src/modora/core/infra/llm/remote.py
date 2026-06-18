from __future__ import annotations

import asyncio
from contextlib import contextmanager
from contextvars import ContextVar
import logging
import random
import threading
from collections.abc import Iterator
from openai import (
    APIConnectionError,
    APITimeoutError,
    APIStatusError,
    AsyncOpenAI,
    RateLimitError,
)
from modora.core.settings import Settings
from modora.core.infra.llm.base import BaseAsyncLLMClient
from modora.core.infra.llm.usage import (
    add_usage,
    estimate_text_tokens,
    usage_from_response,
)


_query_llm_semaphore: ContextVar[asyncio.Semaphore | None] = ContextVar(
    "modora_query_llm_semaphore",
    default=None,
)
_query_llm_id: ContextVar[str] = ContextVar("modora_query_llm_id", default="-")
_query_llm_timing: ContextVar[dict[str, object] | None] = ContextVar(
    "modora_query_llm_timing",
    default=None,
)


def _new_timing(query_id: str) -> dict[str, object]:
    return {
        "query_id": query_id,
        "calls": 0,
        "attempts": 0,
        "successes": 0,
        "failures": 0,
        "retries": 0,
        "global_wait_s": 0.0,
        "query_wait_s": 0.0,
        "api_s": 0.0,
        "retry_sleep_s": 0.0,
        "prompt_chars": 0,
        "image_count": 0,
        "content_chars": 0,
        "last_status_code": None,
    }


def _inc_timing(key: str, value: int = 1) -> None:
    stats = _query_llm_timing.get()
    if stats is None:
        return
    stats[key] = int(stats.get(key, 0) or 0) + value


def _add_timing(key: str, value: float) -> None:
    stats = _query_llm_timing.get()
    if stats is None:
        return
    stats[key] = float(stats.get(key, 0.0) or 0.0) + float(value)


def _set_timing(key: str, value: object) -> None:
    stats = _query_llm_timing.get()
    if stats is not None:
        stats[key] = value


def get_remote_llm_timing() -> dict[str, object]:
    stats = _query_llm_timing.get()
    return dict(stats) if stats is not None else {}


@contextmanager
def remote_llm_query_scope(
    max_concurrency: int | None = 1, query_id: str = "-"
) -> Iterator[dict[str, object]]:
    """Limit remote LLM calls inside one QA query without serializing all queries."""
    query_id = query_id or "-"
    sem = (
        asyncio.Semaphore(max(1, int(max_concurrency)))
        if max_concurrency is not None
        else None
    )
    stats = _new_timing(query_id)
    sem_token = _query_llm_semaphore.set(sem)
    id_token = _query_llm_id.set(query_id)
    timing_token = _query_llm_timing.set(stats)
    try:
        yield stats
    finally:
        _query_llm_timing.reset(timing_token)
        _query_llm_id.reset(id_token)
        _query_llm_semaphore.reset(sem_token)


class AsyncRemoteLLMClient(BaseAsyncLLMClient):
    """Asynchronous remote LLM client, inherited from BaseAsyncLLMClient.

    Specifically used for calling remote OpenAI compatible interfaces (e.g., Gemini, GPT, etc.).
    """

    _semaphores: dict[int, threading.BoundedSemaphore] = {}
    _semaphores_lock = threading.Lock()

    def __init__(self, settings: Settings | None = None, instance_id: str | None = None):
        """Initialize remote client.

        Args:
            settings: Configuration object. If None, default configuration is loaded.
            instance_id: Optional specific model instance ID to use.
        """
        super().__init__(settings, instance_id=instance_id)
        self._init_client()

    def _init_client(self):
        """Initialize OpenAI async client instance based on configuration."""
        # Use explicit instance if provided
        if self.instance_id:
            instance = self.settings.resolve_model_instance(self.instance_id)
            if instance and instance.type == "remote":
                self.api_key = instance.api_key
                self.base_url = instance.base_url
                self.model = instance.model or "gemini-2.5-flash"
            else:
                self.api_key = None
                self.base_url = None
                self.model = "gemini-2.5-flash"
        else:
            # Fallback (though global fields are mostly gone)
            self.api_key = getattr(self.settings, "api_key", None)
            self.base_url = getattr(self.settings, "api_base", None)
            self.model = getattr(self.settings, "api_model", "gemini-2.5-flash")

        if self.api_key and self.base_url:
            self.client = AsyncOpenAI(
                api_key=self.api_key,
                base_url=self.base_url,
                max_retries=0,
            )
        else:
            self.client = None

        self.max_attempts = max(1, int(self.settings.remote_llm_max_attempts or 1))
        self.base_delay_s = max(0.0, float(self.settings.remote_llm_base_delay_s or 0.0))
        self.max_delay_s = max(
            self.base_delay_s, float(self.settings.remote_llm_max_delay_s or 0.0)
        )

    @staticmethod
    def _is_retryable_error(exc: Exception) -> bool:
        if isinstance(exc, (APIConnectionError, APITimeoutError, RateLimitError)):
            return True
        if isinstance(exc, APIStatusError):
            return exc.status_code == 429 or 500 <= exc.status_code < 600
        return False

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

    def _semaphore(self) -> threading.BoundedSemaphore | None:
        if self.settings.remote_llm_max_concurrency is None:
            return None
        limit = max(1, int(self.settings.remote_llm_max_concurrency))
        with self._semaphores_lock:
            sem = self._semaphores.get(limit)
            if sem is None:
                sem = threading.BoundedSemaphore(limit)
                self._semaphores[limit] = sem
            return sem

    def _trace_enabled(self) -> bool:
        return bool(getattr(self.settings, "query_trace_logging", True))

    async def aclose(self) -> None:
        if self.client is None:
            return
        try:
            await self.client.close()
        except RuntimeError as e:
            if "Event loop is closed" not in str(e):
                raise
        finally:
            self.client = None

    async def _create_completion_with_global_limit(
        self,
        messages: list[dict],
        *,
        request_id: str,
        attempt: int,
        prompt_chars: int,
        image_count: int,
    ) -> object:
        sem = self._semaphore()
        logger = logging.getLogger(__name__)
        query_id = _query_llm_id.get()
        if sem is None:
            _inc_timing("attempts")
            request_t0 = asyncio.get_running_loop().time()
            if self._trace_enabled():
                logger.info(
                    "remote llm request started "
                    f"(query_id={query_id}, request_id={request_id}, attempt={attempt}, "
                    f"wait_s=0.00, prompt_chars={prompt_chars}, "
                    f"image_count={image_count}, model={self.model}, "
                    "global_limit=unlimited)"
                )
            try:
                return await self.client.chat.completions.create(
                    model=self.model,
                    messages=messages,
                    max_completion_tokens=16384,
                )
            finally:
                elapsed_s = asyncio.get_running_loop().time() - request_t0
                _add_timing("api_s", elapsed_s)
                if self._trace_enabled():
                    logger.info(
                        "remote llm request finished or failed "
                        f"(query_id={query_id}, request_id={request_id}, "
                        f"attempt={attempt}, elapsed_s={elapsed_s:.2f})"
                    )

        wait_t0 = asyncio.get_running_loop().time()
        if self._trace_enabled():
            logger.info(
                "remote llm waiting "
                f"(query_id={query_id}, request_id={request_id}, attempt={attempt}, "
                f"global_limit={self.settings.remote_llm_max_concurrency})"
            )
        await asyncio.to_thread(sem.acquire)
        wait_s = asyncio.get_running_loop().time() - wait_t0
        _inc_timing("attempts")
        _add_timing("global_wait_s", wait_s)
        try:
            request_t0 = asyncio.get_running_loop().time()
            if self._trace_enabled():
                logger.info(
                    "remote llm request started "
                    f"(query_id={query_id}, request_id={request_id}, attempt={attempt}, "
                    f"wait_s={wait_s:.2f}, prompt_chars={prompt_chars}, "
                    f"image_count={image_count}, model={self.model})"
                )
            return await self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                max_completion_tokens=16384,  # Increase token limit to support long text generation
            )
        finally:
            elapsed_s = asyncio.get_running_loop().time() - request_t0
            _add_timing("api_s", elapsed_s)
            if self._trace_enabled():
                logger.info(
                    "remote llm request finished or failed "
                    f"(query_id={query_id}, request_id={request_id}, "
                    f"attempt={attempt}, elapsed_s={elapsed_s:.2f})"
                )
            sem.release()

    async def _create_completion(
        self,
        messages: list[dict],
        *,
        request_id: str,
        attempt: int,
        prompt_chars: int,
        image_count: int,
    ) -> object:
        query_sem = _query_llm_semaphore.get()
        if query_sem is None:
            return await self._create_completion_with_global_limit(
                messages,
                request_id=request_id,
                attempt=attempt,
                prompt_chars=prompt_chars,
                image_count=image_count,
            )

        wait_t0 = asyncio.get_running_loop().time()
        async with query_sem:
            query_wait_s = asyncio.get_running_loop().time() - wait_t0
            _add_timing("query_wait_s", query_wait_s)
            return await self._create_completion_with_global_limit(
                messages,
                request_id=request_id,
                attempt=attempt,
                prompt_chars=prompt_chars,
                image_count=image_count,
            )

    async def _call_llm(
        self, prompt: str, base64_image: str | list[str] | None = None
    ) -> str:
        """Implement abstract method to call remote LLM interface.

        Supports sending text prompt and multiple Base64 encoded images.

        Args:
            prompt: Prompt text.
            base64_image: Base64 encoded string(s) of image(s).

        Returns:
            Text response content generated by the model.
        """
        if not self.client:
            logging.getLogger(__name__).error(
                "Remote LLM client not initialized (missing api_key or api_base)"
            )
            return ""

        logger = logging.getLogger(__name__)
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                ],
            }
        ]

        image_count = 0
        if base64_image:
            if isinstance(base64_image, str):
                base64_image = [base64_image]

            if getattr(self.settings, "strip_llm_images", False):
                valid_image_count = sum(
                    1
                    for img in base64_image
                    if isinstance(img, str) and len(img) > 100 and " " not in img
                )
                if valid_image_count:
                    logger.info(
                        "LLM image input stripped before remote request "
                        f"(images={valid_image_count}, model={self.model}, "
                        f"instance_id={self.instance_id})"
                    )
            else:
                for img in base64_image:
                    # Only process if img looks like Base64 (no spaces and sufficient length)
                    if isinstance(img, str) and len(img) > 100 and " " not in img:
                        img = img.strip()
                        padding = len(img) % 4
                        if padding > 0:
                            img += "=" * (4 - padding)

                        messages[0]["content"].append(
                            {
                                "type": "image_url",
                                "image_url": {"url": f"data:image/jpeg;base64,{img}"},
                            }
                        )
                        image_count += 1

        last_error: Exception | None = None
        request_id = f"{id(self):x}-{random.randrange(16**6):06x}"
        prompt_chars = len(prompt or "")
        _inc_timing("calls")
        _inc_timing("prompt_chars", prompt_chars)
        _inc_timing("image_count", image_count)

        for attempt in range(1, self.max_attempts + 1):
            try:
                # Call Chat Completion of OpenAI compatible interface
                response = await self._create_completion(
                    messages,
                    request_id=request_id,
                    attempt=attempt,
                    prompt_chars=prompt_chars,
                    image_count=image_count,
                )
                content = response.choices[0].message.content or ""
                usage = usage_from_response(response)
                if usage is None:
                    logger.warning(
                        "Token usage missing from remote LLM API response; "
                        "using estimated token counts "
                        f"(query_id={_query_llm_id.get()}, request_id={request_id}, "
                        f"model={self.model})"
                    )
                    add_usage(estimate_text_tokens(prompt), estimate_text_tokens(content))
                else:
                    add_usage(*usage)
                _inc_timing("successes")
                _inc_timing("content_chars", len(content))
                if self._trace_enabled():
                    logger.info(
                        "remote llm response parsed "
                        f"(query_id={_query_llm_id.get()}, request_id={request_id}, "
                        f"attempt={attempt}, content_chars={len(content)})"
                    )
                return content
            except Exception as e:
                last_error = e
                retryable = self._is_retryable_error(e)
                status_code = getattr(e, "status_code", None)
                _set_timing("last_status_code", status_code)
                if not retryable or attempt >= self.max_attempts:
                    break

                retry_after_s = self._retry_after_seconds(e)
                if retry_after_s is None:
                    jitter_s = random.uniform(0.0, 0.5)
                    retry_after_s = min(
                        self.max_delay_s,
                        self.base_delay_s * (2 ** (attempt - 1)) + jitter_s,
                    )
                _inc_timing("retries")
                _add_timing("retry_sleep_s", retry_after_s)
                logger.warning(
                    "Remote LLM call failed, retrying "
                    f"(attempt={attempt}/{self.max_attempts}, "
                    f"sleep_s={retry_after_s:.2f}, "
                    f"status_code={status_code}, "
                    f"max_concurrency={self.settings.remote_llm_max_concurrency}, "
                    f"error={e})"
                )
                await asyncio.sleep(retry_after_s)

        _inc_timing("failures")
        logger.error(
            "Remote LLM call failed after retries "
            f"(max_attempts={self.max_attempts}, "
            f"status_code={getattr(last_error, 'status_code', None)}, "
            f"error={last_error if last_error else 'unknown error'})"
        )
        return ""
