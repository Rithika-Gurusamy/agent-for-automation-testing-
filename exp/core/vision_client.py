"""Reusable asynchronous Ollama vision client for conditional fallback analysis.

Only invoked when DOM/accessibility-tree perception is insufficient. Accepts
screenshots (bytes, Path, base64, or data URI), queries the configured vision
model, validates structured JSON observations with Pydantic, and evaluates
confidence against VISION_CONFIDENCE_THRESHOLD.
"""

from __future__ import annotations

import asyncio
import base64
import binascii
import logging
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence, Union

from pydantic import ValidationError

from core.config import (
    AppConfig,
    OllamaConfig,
    VisionConfig,
    configure_logging,
    redact_secrets,
)
from core.llm_client import (
    OllamaErrorClasses,
    build_ollama_async_client,
    close_ollama_async_client,
    extract_chat_response_fields,
    extract_json_payload,
    translate_ollama_exception,
)
from core.schemas import (
    AIClientError,
    LLMGenerationOptions,
    VisionObservation,
)

_IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp")

_VISION_SYSTEM_PROMPT = """You are a precise webpage visual inspection assistant.
Analyze the provided browser screenshot and identify interactive UI elements accurately.

Return ONLY valid JSON matching the requested schema. Never output Python code,
Playwright scripts, CSS selectors, or prose outside JSON.

Focus on identifying:
- Visible buttons (element_type: "button")
- Visible text fields / inputs (element_type: "text_field")
- Visible dropdowns / select controls (element_type: "dropdown")
- Other interactive elements such as links, checkboxes, radio buttons, menu items, icons, or modals

For each element, provide a clear visible label, element_type, location_hint,
confidence between 0.0 and 1.0, and whether it appears enabled.
Also provide an overall page_summary, overall confidence (0.0 to 1.0),
any blocking_ui (e.g., modal dialog, cookie banner, error banner), and whether
needs_retry should be true if the page appears to still be loading or blank."""


class VisionClientError(AIClientError):
    """Base exception for vision fallback errors."""


class VisionDisabledError(VisionClientError):
    """Raised when vision analysis is called while VISION_ENABLED=false."""


class VisionInputError(VisionClientError):
    """Raised when the provided screenshot input is missing, empty, or invalid."""


class VisionTimeoutError(VisionClientError):
    """Raised when a vision model request exceeds VISION_TIMEOUT."""


class VisionConnectionError(VisionClientError):
    """Raised when the Ollama endpoint for vision requests cannot be reached."""


class VisionAuthenticationError(VisionClientError):
    """Raised when the Ollama endpoint rejects authentication credentials."""


class VisionModelUnavailableError(VisionClientError):
    """Raised when the configured VISION_MODEL is missing or unavailable."""


class VisionResponseError(VisionClientError):
    """Raised when the vision model returns malformed or schema-invalid output."""


class VisionLowConfidenceError(VisionClientError):
    """Raised when require_confidence_threshold=True and observation confidence is too low."""

    def __init__(self, observation: VisionObservation, threshold: float) -> None:
        self.observation = observation
        self.threshold = threshold
        super().__init__(
            f"Vision observation confidence {observation.confidence:.2f} "
            f"is below configured threshold {threshold:.2f}."
        )


_VISION_ERROR_CLASSES = OllamaErrorClasses(
    base=VisionClientError,
    timeout=VisionTimeoutError,
    connection=VisionConnectionError,
    authentication=VisionAuthenticationError,
    model_not_found=VisionModelUnavailableError,
    response_format=VisionResponseError,
)


def _prepare_image_base64(screenshot: Union[bytes, Path, str]) -> str:
    """Validate screenshot input and normalize it to a base64-encoded string."""
    if isinstance(screenshot, bytes):
        if not screenshot:
            raise VisionInputError("Screenshot bytes cannot be empty.")
        return base64.b64encode(screenshot).decode("ascii")

    if isinstance(screenshot, Path):
        if not screenshot.is_file():
            raise VisionInputError(f"Screenshot file does not exist: {screenshot}")
        data = screenshot.read_bytes()
        if not data:
            raise VisionInputError(f"Screenshot file is empty: {screenshot}")
        return base64.b64encode(data).decode("ascii")

    if isinstance(screenshot, str):
        raw = screenshot.strip()
        if not raw:
            raise VisionInputError("Screenshot string cannot be empty.")

        if raw.startswith("data:") and ";base64," in raw:
            _, _, b64_part = raw.partition(";base64,")
            raw = b64_part.strip()

        # If string looks like a path (and isn't huge base64), check filesystem first.
        if len(raw) < 512 and "\n" not in raw:
            candidate_path = Path(raw)
            try:
                if candidate_path.is_file():
                    data = candidate_path.read_bytes()
                    if not data:
                        raise VisionInputError(f"Screenshot file is empty: {candidate_path}")
                    return base64.b64encode(data).decode("ascii")
            except OSError:
                pass
            if raw.lower().endswith(_IMAGE_EXTENSIONS):
                raise VisionInputError(f"Screenshot file does not exist: {raw}")

        try:
            decoded = base64.b64decode(raw, validate=True)
        except (binascii.Error, ValueError) as exc:
            raise VisionInputError(
                "Invalid screenshot input: expected bytes, existing image file path, or valid base64 data."
            ) from exc

        if not decoded:
            raise VisionInputError("Decoded screenshot base64 payload is empty.")
        return base64.b64encode(decoded).decode("ascii")

    raise VisionInputError(f"Unsupported screenshot input type: {type(screenshot).__name__}")


class VisionClient:
    """Reusable asynchronous Ollama vision client for screenshot understanding."""

    def __init__(
        self,
        config: Union[AppConfig, VisionConfig],
        *,
        ollama_config: Optional[OllamaConfig] = None,
        client: Optional[Any] = None,
        secrets: Optional[Sequence[str]] = None,
        logger: Optional[logging.Logger] = None,
    ) -> None:
        if isinstance(config, AppConfig):
            self._vision_config = config.vision
            self._ollama_config = ollama_config or config.ollama
            resolved_secrets = list(config.get_secret_values())
        else:
            if ollama_config is None:
                raise ValueError(
                    "ollama_config is required when constructing VisionClient from VisionConfig."
                )
            self._vision_config = config
            self._ollama_config = ollama_config
            resolved_secrets = []
            if ollama_config.api_key is not None:
                key_val = ollama_config.api_key.get_secret_value()
                if key_val:
                    resolved_secrets.append(key_val)

        if secrets:
            resolved_secrets.extend(s for s in secrets if s)

        self._secrets = resolved_secrets
        self._owns_client = client is None
        self._client = client or build_ollama_async_client(
            self._ollama_config,
            timeout=self._vision_config.timeout,
        )
        self._logger = logger or configure_logging(
            config if isinstance(config, AppConfig) else None
        )

    @property
    def is_enabled(self) -> bool:
        """Whether vision fallback is enabled in configuration."""
        return self._vision_config.enabled

    @property
    def model(self) -> Optional[str]:
        """Configured vision model name."""
        return self._vision_config.model

    @property
    def confidence_threshold(self) -> float:
        """Configured minimum confidence threshold."""
        return self._vision_config.confidence_threshold

    @property
    def max_recovery_attempts(self) -> int:
        """Configured maximum vision recovery attempts."""
        return self._vision_config.max_recovery_attempts

    async def __aenter__(self) -> "VisionClient":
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
        verify_model: bool = True,
        timeout: Optional[float] = None,
    ) -> bool:
        """Verify Ollama endpoint connectivity and optionally confirm VISION_MODEL availability."""
        if not self._vision_config.enabled:
            raise VisionDisabledError("Vision fallback is disabled (VISION_ENABLED=false).")
        if not self._vision_config.model:
            raise VisionModelUnavailableError("VISION_MODEL is not configured.")

        effective_timeout = timeout if timeout is not None else min(self._vision_config.timeout, 10.0)
        try:
            listing = await asyncio.wait_for(self._client.list(), timeout=effective_timeout)
        except Exception as exc:
            raise translate_ollama_exception(
                exc,
                secrets=self._secrets,
                model=self._vision_config.model,
                host=self._ollama_config.host,
                timeout=effective_timeout,
                error_classes=_VISION_ERROR_CLASSES,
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
            name = item.get("model") or item.get("name") if isinstance(item, Mapping) else (
                getattr(item, "model", None) or getattr(item, "name", None)
            )
            if isinstance(name, str) and name:
                available_names.add(name)

        if available_names and self._vision_config.model not in available_names:
            # Also allow matching without ':latest' tag if user omitted tag.
            configured = self._vision_config.model
            if f"{configured}:latest" not in available_names:
                raise VisionModelUnavailableError(
                    f"Configured VISION_MODEL '{configured}' is not available on '{self._ollama_config.host}'."
                )

        return True

    async def analyze_screenshot(
        self,
        screenshot: Union[bytes, Path, str],
        *,
        instruction: Optional[str] = None,
        context: Optional[str] = None,
        timeout: Optional[float] = None,
        min_confidence: Optional[float] = None,
        require_confidence_threshold: bool = False,
        temperature: float = 0.0,
        max_tokens: int = 1536,
    ) -> VisionObservation:
        """Inspect a webpage screenshot and return validated structured observations."""
        if not self._vision_config.enabled:
            raise VisionDisabledError("Vision analysis requested while VISION_ENABLED=false.")

        if not self._vision_config.model:
            raise VisionModelUnavailableError("VISION_MODEL is not configured.")

        effective_timeout = timeout if timeout is not None else self._vision_config.timeout
        if effective_timeout <= 0:
            raise VisionClientError("Vision timeout must be greater than 0 seconds.")

        threshold = (
            min_confidence
            if min_confidence is not None
            else self._vision_config.confidence_threshold
        )
        if not (0.0 <= threshold <= 1.0):
            raise VisionClientError("min_confidence must be between 0.0 and 1.0.")

        image_b64 = _prepare_image_base64(screenshot)

        prompt_parts = [
            "Inspect this browser screenshot and extract visible interactive elements "
            "(buttons, text fields, dropdowns, links, checkboxes, radio buttons, menu items, modals)."
        ]
        if instruction:
            prompt_parts.append(f"Current user objective: {instruction.strip()}")
        if context:
            prompt_parts.append(f"Page context: {context.strip()}")

        messages = [
            {"role": "system", "content": _VISION_SYSTEM_PROMPT},
            {"role": "user", "content": "\n\n".join(prompt_parts), "images": [image_b64]},
        ]

        gen_options = LLMGenerationOptions(temperature=temperature, max_tokens=max_tokens)

        self._logger.info(
            "Running vision fallback analysis with model=%s host=%s",
            self._vision_config.model,
            self._ollama_config.host,
        )

        try:
            raw_response = await asyncio.wait_for(
                self._client.chat(
                    model=self._vision_config.model,
                    messages=messages,
                    format=VisionObservation.json_schema_for_llm(),
                    options=gen_options.to_ollama_options(),
                    stream=False,
                ),
                timeout=effective_timeout,
            )
        except Exception as exc:
            raise translate_ollama_exception(
                exc,
                secrets=self._secrets,
                model=self._vision_config.model,
                host=self._ollama_config.host,
                timeout=effective_timeout,
                error_classes=_VISION_ERROR_CLASSES,
            ) from exc

        try:
            raw_content, _ = extract_chat_response_fields(raw_response)
            parsed = extract_json_payload(raw_content)
            observation = VisionObservation.model_validate(parsed)
        except (ValueError, ValidationError) as exc:
            raise VisionResponseError(
                f"Vision model returned invalid structured observation: "
                f"{redact_secrets(str(exc), self._secrets)}"
            ) from exc

        meets_threshold = observation.confidence >= threshold
        observation = observation.model_copy(
            update={"meets_threshold": meets_threshold, "raw_response": raw_content}
        )

        if not meets_threshold:
            self._logger.warning(
                "Vision confidence %.2f is below threshold %.2f",
                observation.confidence,
                threshold,
            )
            if require_confidence_threshold:
                raise VisionLowConfidenceError(observation, threshold)

        return observation
