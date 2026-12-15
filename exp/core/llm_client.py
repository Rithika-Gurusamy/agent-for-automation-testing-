"""Reusable asynchronous Ollama reasoning client and shared Ollama utilities.

Provides structured conversation support (system/user/assistant), configurable
temperature and token limits, timeout and connection error handling, JSON/Pydantic
response validation, and secret-safe error reporting.
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
import time
from dataclasses import dataclass
from typing import Any, Literal, Mapping, Optional, Sequence, Type, TypeVar, Union

import httpx
import ollama
from pydantic import BaseModel, ValidationError

from core.config import (
    AppConfig,
    OllamaAuthType,
    OllamaConfig,
    configure_logging,
    redact_secrets,
)
from core.schemas import (
    AIClientError,
    ChatMessage,
    LLMGenerationOptions,
    LLMResponse,
)

T = TypeVar("T", bound=BaseModel)

_CODE_FENCE_RE = re.compile(r"^```(?:json)?\s*\n?(.*?)\n?```$", re.DOTALL | re.IGNORECASE)


class LLMClientError(AIClientError):
    """Base exception for reasoning LLM errors."""


class LLMTimeoutError(LLMClientError):
    """Raised when an Ollama reasoning request exceeds its configured timeout."""


class LLMConnectionError(LLMClientError):
    """Raised when the Ollama endpoint cannot be reached."""


class LLMAuthenticationError(LLMClientError):
    """Raised when Ollama rejects authentication credentials."""


class LLMModelNotFoundError(LLMClientError):
    """Raised when the configured Ollama model is unavailable on the server."""


class LLMResponseFormatError(LLMClientError):
    """Raised when the model returns empty, malformed, or schema-invalid output."""


@dataclass(frozen=True)
class OllamaErrorClasses:
    """Mapping of domain-specific exception types for shared Ollama error handling."""

    base: Type[AIClientError]
    timeout: Type[AIClientError]
    connection: Type[AIClientError]
    authentication: Type[AIClientError]
    model_not_found: Type[AIClientError]
    response_format: Type[AIClientError]


_LLM_ERROR_CLASSES = OllamaErrorClasses(
    base=LLMClientError,
    timeout=LLMTimeoutError,
    connection=LLMConnectionError,
    authentication=LLMAuthenticationError,
    model_not_found=LLMModelNotFoundError,
    response_format=LLMResponseFormatError,
)


def build_ollama_async_client(
    ollama_config: OllamaConfig,
    *,
    timeout: Optional[float] = None,
) -> ollama.AsyncClient:
    """Create an official ``ollama.AsyncClient`` configured for local or hosted auth."""
    effective_timeout = timeout if timeout is not None else ollama_config.timeout
    headers: dict[str, str] = {}

    if ollama_config.auth_type == OllamaAuthType.BEARER and ollama_config.api_key is not None:
        headers["Authorization"] = f"Bearer {ollama_config.api_key.get_secret_value()}"

    client = ollama.AsyncClient(
        host=ollama_config.host,
        timeout=effective_timeout,
        headers=headers or None,
    )

    # Guard against ollama.AsyncClient inheriting an ambient OLLAMA_API_KEY
    # from process env when the configured endpoint uses unauthenticated local mode.
    if ollama_config.auth_type == OllamaAuthType.NONE:
        http_client = getattr(client, "_client", None)
        if http_client is not None and hasattr(http_client, "headers"):
            http_client.headers.pop("authorization", None)

    return client


async def close_ollama_async_client(client: Any) -> None:
    """Close underlying httpx AsyncClient transport if present."""
    http_client = getattr(client, "_client", None)
    if http_client is not None and hasattr(http_client, "aclose"):
        await http_client.aclose()


def extract_json_payload(raw_text: str) -> Any:
    """Safely parse a JSON payload from model output without executing any code."""
    if not isinstance(raw_text, str) or not raw_text.strip():
        raise ValueError("Model returned an empty response when JSON was expected.")

    candidate = raw_text.strip()
    fence_match = _CODE_FENCE_RE.match(candidate)
    if fence_match:
        candidate = fence_match.group(1).strip()

    try:
        return json.loads(candidate)
    except json.JSONDecodeError as first_err:
        # Attempt strict extraction of the outermost JSON object if surrounded by prose.
        start = candidate.find("{")
        end = candidate.rfind("}")
        if start != -1 and end > start:
            try:
                return json.loads(candidate[start : end + 1])
            except json.JSONDecodeError:
                pass
        raise ValueError(f"Malformed JSON in model response: {first_err}") from first_err


def extract_chat_response_fields(response: Any) -> tuple[str, dict[str, Any]]:
    """Extract content text and metadata from an Ollama response object or dict."""
    if response is None:
        raise ValueError("Ollama returned None response.")

    if isinstance(response, Mapping):
        message = response.get("message") or {}
        content = message.get("content") if isinstance(message, Mapping) else getattr(message, "content", None)
        meta = {
            "model": response.get("model"),
            "prompt_tokens": response.get("prompt_eval_count"),
            "completion_tokens": response.get("eval_count"),
            "total_duration_ns": response.get("total_duration"),
            "done_reason": response.get("done_reason"),
        }
    else:
        message = getattr(response, "message", None)
        content = getattr(message, "content", None) if message is not None else None
        meta = {
            "model": getattr(response, "model", None),
            "prompt_tokens": getattr(response, "prompt_eval_count", None),
            "completion_tokens": getattr(response, "eval_count", None),
            "total_duration_ns": getattr(response, "total_duration", None),
            "done_reason": getattr(response, "done_reason", None),
        }

    if not isinstance(content, str) or not content.strip():
        raise ValueError("Ollama response did not contain non-empty message content.")

    return content, meta


def translate_ollama_exception(
    exc: BaseException,
    *,
    secrets: Sequence[str],
    model: str,
    host: str,
    timeout: float,
    error_classes: OllamaErrorClasses,
) -> AIClientError:
    """Translate low-level timeout, network, and Ollama errors into safe domain exceptions."""
    safe_msg = redact_secrets(str(exc), secrets)

    if isinstance(exc, (asyncio.TimeoutError, TimeoutError, httpx.TimeoutException)):
        return error_classes.timeout(
            f"Ollama request to '{host}' using model '{model}' timed out after {timeout:.1f}s."
        )

    if isinstance(
        exc,
        (httpx.ConnectError, httpx.NetworkError, ConnectionError, OSError, ollama.RequestError),
    ):
        return error_classes.connection(
            f"Failed to connect to Ollama endpoint '{host}': {safe_msg}"
        )

    if isinstance(exc, ollama.ResponseError):
        status = getattr(exc, "status_code", None)
        lowered = safe_msg.lower()
        if status in (401, 403) or "unauthorized" in lowered or "forbidden" in lowered:
            return error_classes.authentication(
                f"Authentication failed for Ollama endpoint '{host}' (HTTP {status}). "
                "Verify OLLAMA_API_KEY configuration."
            )
        if status == 404 or "not found" in lowered:
            return error_classes.model_not_found(
                f"Ollama model '{model}' was not found at '{host}': {safe_msg}"
            )
        return error_classes.base(
            f"Ollama API error (HTTP {status}) from '{host}': {safe_msg}"
        )

    return error_classes.base(f"Unexpected Ollama client error: {safe_msg}")


def _resolve_ollama_config_and_secrets(
    config: Union[AppConfig, OllamaConfig],
    secrets: Optional[Sequence[str]] = None,
) -> tuple[OllamaConfig, list[str]]:
    if isinstance(config, AppConfig):
        resolved_secrets = list(config.get_secret_values())
        if secrets:
            resolved_secrets.extend(s for s in secrets if s)
        return config.ollama, resolved_secrets

    resolved_secrets = [s for s in (secrets or ()) if s]
    if config.api_key is not None:
        key_val = config.api_key.get_secret_value()
        if key_val:
            resolved_secrets.append(key_val)
    return config, resolved_secrets


class LLMClient:
    """Reusable asynchronous Ollama reasoning client."""

    def __init__(
        self,
        config: Union[AppConfig, OllamaConfig],
        *,
        client: Optional[Any] = None,
        secrets: Optional[Sequence[str]] = None,
        logger: Optional[logging.Logger] = None,
    ) -> None:
        self._config, self._secrets = _resolve_ollama_config_and_secrets(config, secrets)
        self._owns_client = client is None
        self._client = client or build_ollama_async_client(self._config)
        self._logger = logger or configure_logging(
            config if isinstance(config, AppConfig) else None
        )

    @property
    def model(self) -> str:
        """Configured reasoning model name."""
        return self._config.model

    @property
    def host(self) -> str:
        """Configured Ollama endpoint URL."""
        return self._config.host

    async def __aenter__(self) -> "LLMClient":
        return self

    async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        await self.close()

    async def close(self) -> None:
        """Close the underlying client if owned by this instance."""
        if self._owns_client:
            await close_ollama_async_client(self._client)

    async def health_check(
        self,
        *,
        verify_model: bool = False,
        timeout: Optional[float] = None,
    ) -> bool:
        """Check Ollama endpoint connectivity and optionally verify OLLAMA_MODEL access."""
        effective_timeout = timeout if timeout is not None else min(self._config.timeout, 15.0)
        try:
            listing = await asyncio.wait_for(self._client.list(), timeout=effective_timeout)
        except Exception as exc:
            raise translate_ollama_exception(
                exc,
                secrets=self._secrets,
                model=self._config.model,
                host=self._config.host,
                timeout=effective_timeout,
                error_classes=_LLM_ERROR_CLASSES,
            ) from exc

        if not verify_model:
            return True

        models_seq = (
            listing.get("models", [])
            if isinstance(listing, Mapping)
            else getattr(listing, "models", [])
        ) or []
        available_names: set[str] = set()
        for item in models_seq:
            name = (
                item.get("model") or item.get("name")
                if isinstance(item, Mapping)
                else (getattr(item, "model", None) or getattr(item, "name", None))
            )
            if isinstance(name, str) and name:
                available_names.add(name)

        configured = self._config.model
        if configured in available_names or f"{configured}:latest" in available_names:
            return True

        # Hosted endpoints (e.g. ollama.com with ':cloud' tags) may not include the
        # tag verbatim in /api/tags, so verify accessibility directly on the model.
        try:
            await asyncio.wait_for(
                self._client.chat(
                    model=configured,
                    messages=[{"role": "user", "content": "ping"}],
                    options={"num_predict": 8},
                    stream=False,
                ),
                timeout=effective_timeout,
            )
            return True
        except Exception as exc:
            raise translate_ollama_exception(
                exc,
                secrets=self._secrets,
                model=configured,
                host=self._config.host,
                timeout=effective_timeout,
                error_classes=_LLM_ERROR_CLASSES,
            ) from exc

    async def chat(
        self,
        messages: Sequence[Union[ChatMessage, Mapping[str, Any]]],
        *,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        top_p: Optional[float] = None,
        stop: Optional[list[str]] = None,
        timeout: Optional[float] = None,
        think: Optional[bool] = None,
        response_format: Optional[Union[Literal["json"], dict[str, Any], Type[BaseModel]]] = None,
    ) -> LLMResponse:
        """Send a structured conversation to the Ollama reasoning model."""
        if not messages:
            raise LLMClientError("At least one conversation message is required.")

        try:
            validated_messages = [
                msg if isinstance(msg, ChatMessage) else ChatMessage.model_validate(msg)
                for msg in messages
            ]
            gen_options = LLMGenerationOptions(
                temperature=temperature if temperature is not None else self._config.temperature,
                max_tokens=max_tokens if max_tokens is not None else self._config.max_tokens,
                top_p=top_p,
                stop=stop,
            )
        except ValidationError as exc:
            raise LLMClientError(f"Invalid chat request payload: {exc}") from exc

        effective_timeout = timeout if timeout is not None else self._config.timeout
        if effective_timeout <= 0:
            raise LLMClientError("Timeout must be greater than 0 seconds.")

        ollama_format: Optional[Union[Literal["json"], dict[str, Any]]] = None
        pydantic_schema_model: Optional[Type[BaseModel]] = None

        if response_format == "json":
            ollama_format = "json"
        elif isinstance(response_format, dict):
            ollama_format = response_format
        elif isinstance(response_format, type) and issubclass(response_format, BaseModel):
            pydantic_schema_model = response_format
            ollama_format = response_format.model_json_schema()
        elif response_format is not None:
            raise LLMClientError(f"Unsupported response_format: {response_format!r}")

        payload_messages = [
            msg.model_dump(mode="json", exclude_none=True) for msg in validated_messages
        ]

        start_time = time.monotonic()
        self._logger.debug(
            "Sending chat request to Ollama model=%s host=%s messages=%d structured=%s",
            self._config.model,
            self._config.host,
            len(payload_messages),
            ollama_format is not None,
        )

        try:
            chat_kwargs: dict[str, Any] = {
                "model": self._config.model,
                "messages": payload_messages,
                "format": ollama_format,
                "options": gen_options.to_ollama_options(),
                "stream": False,
            }
            if think is not None:
                chat_kwargs["think"] = think

            try:
                raw_response = await asyncio.wait_for(
                    self._client.chat(**chat_kwargs),
                    timeout=effective_timeout,
                )
            except TypeError:
                # Test mocks or older client signatures that don't accept `think`
                chat_kwargs.pop("think", None)
                raw_response = await asyncio.wait_for(
                    self._client.chat(**chat_kwargs),
                    timeout=effective_timeout,
                )
            except ollama.ResponseError as err:
                if "think" in chat_kwargs and "think" in str(err).lower():
                    chat_kwargs.pop("think", None)
                    raw_response = await asyncio.wait_for(
                        self._client.chat(**chat_kwargs),
                        timeout=effective_timeout,
                    )
                else:
                    raise
        except Exception as exc:
            raise translate_ollama_exception(
                exc,
                secrets=self._secrets,
                model=self._config.model,
                host=self._config.host,
                timeout=effective_timeout,
                error_classes=_LLM_ERROR_CLASSES,
            ) from exc

        try:
            content, meta = extract_chat_response_fields(raw_response)
        except ValueError as exc:
            raise LLMResponseFormatError(str(exc)) from exc

        parsed_json: Optional[Any] = None
        if ollama_format is not None:
            try:
                parsed_json = extract_json_payload(content)
                if pydantic_schema_model is not None:
                    validated = pydantic_schema_model.model_validate(parsed_json)
                    parsed_json = validated.model_dump()
            except (ValueError, ValidationError) as exc:
                raise LLMResponseFormatError(
                    f"Model response failed structured validation: {redact_secrets(str(exc), self._secrets)}"
                ) from exc

        duration_ms = (
            meta["total_duration_ns"] / 1_000_000.0
            if isinstance(meta.get("total_duration_ns"), (int, float))
            else (time.monotonic() - start_time) * 1000.0
        )

        return LLMResponse(
            content=content,
            model=meta.get("model") or self._config.model,
            parsed_json=parsed_json,
            prompt_tokens=meta.get("prompt_tokens"),
            completion_tokens=meta.get("completion_tokens"),
            total_duration_ms=duration_ms,
            done_reason=meta.get("done_reason"),
        )

    async def chat_structured(
        self,
        messages: Sequence[Union[ChatMessage, Mapping[str, Any]]],
        response_model: Type[T],
        *,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        timeout: Optional[float] = None,
        think: Optional[bool] = None,
    ) -> T:
        """Send a chat request and return a validated Pydantic model instance."""
        response = await self.chat(
            messages,
            temperature=temperature,
            max_tokens=max_tokens,
            timeout=timeout,
            think=think,
            response_format=response_model,
        )
        try:
            return response_model.model_validate(response.parsed_json)
        except ValidationError as exc:
            raise LLMResponseFormatError(
                f"Structured output validation failed for {response_model.__name__}: {exc}"
            ) from exc
