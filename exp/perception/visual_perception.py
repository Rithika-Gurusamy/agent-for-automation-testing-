"""Conditional visual understanding component using screenshot fallback.

Invoked only when DOM and accessibility inspection cannot confidently identify
interactive elements or a required target. Visual hints are explicitly marked
as unverified estimates and checked against VISION_CONFIDENCE_THRESHOLD.
"""

from __future__ import annotations

import logging
from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict, Field

from browser.browser_controller import BrowserController
from core.config import configure_logging
from core.schemas import ElementKind, VisionObservation
from core.vision_client import VisionClient, VisionClientError, VisionDisabledError


class VisualElementHint(BaseModel):
    """Unverified interactive element estimate produced from a screenshot."""

    model_config = ConfigDict(extra="forbid")

    visual_ref_id: str = Field(min_length=1)
    element_type: ElementKind
    label: str
    description: Optional[str] = None
    location_hint: Optional[str] = None
    approximate_position: Optional[dict[str, float]] = None
    confidence: float = Field(ge=0.0, le=1.0)
    is_enabled: bool = True
    suggested_action: Optional[str] = None
    is_verified: Literal[False] = False


class VisualPerceptionResult(BaseModel):
    """Structured output of conditional visual perception fallback."""

    model_config = ConfigDict(extra="forbid")

    used: bool = False
    reason: str = ""
    screenshot_captured: bool = False
    screenshot_bytes: Optional[bytes] = Field(default=None, exclude=True)
    screenshot_bytes_len: int = 0
    page_summary: str = ""
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    confidence_threshold: float = Field(default=0.6, ge=0.0, le=1.0)
    meets_threshold: bool = False
    needs_retry: bool = False
    blocking_ui: Optional[str] = None
    hints: list[VisualElementHint] = Field(default_factory=list)
    observation: Optional[VisionObservation] = None

class VisualPerception:
    """Captures a screenshot on demand and queries VisionClient for visual hints."""

    def __init__(
        self,
        vision_client: Optional[VisionClient] = None,
        *,
        logger: Optional[logging.Logger] = None,
    ) -> None:
        self._vision_client = vision_client
        self._logger = logger or configure_logging()

    @property
    def is_available(self) -> bool:
        """Return True if a VisionClient is configured and VISION_ENABLED=true."""
        return self._vision_client is not None and self._vision_client.is_enabled

    @property
    def confidence_threshold(self) -> float:
        """Return configured confidence threshold, or 0.6 default if no client."""
        if self._vision_client is None:
            return 0.6
        return self._vision_client.confidence_threshold

    async def inspect(
        self,
        browser: BrowserController,
        *,
        instruction: Optional[str] = None,
        context: Optional[str] = None,
    ) -> VisualPerceptionResult:
        """Capture a screenshot and obtain unverified visual element hints."""
        if self._vision_client is None:
            return VisualPerceptionResult(
                used=False,
                reason="VisionClient is not configured.",
                confidence_threshold=0.6,
            )

        if not self._vision_client.is_enabled:
            return VisualPerceptionResult(
                used=False,
                reason="Vision fallback is disabled (VISION_ENABLED=false).",
                confidence_threshold=self._vision_client.confidence_threshold,
            )

        screenshot = await browser.take_screenshot(full_page=False)
        threshold = self._vision_client.confidence_threshold

        try:
            obs = await self._vision_client.analyze_screenshot(
                screenshot,
                instruction=instruction,
                context=context,
                require_confidence_threshold=False,
            )
        except VisionDisabledError as exc:
            return VisualPerceptionResult(
                used=False,
                reason=str(exc),
                screenshot_captured=True,
                screenshot_bytes=screenshot,
                screenshot_bytes_len=len(screenshot),
                confidence_threshold=threshold,
            )
        except VisionClientError as exc:
            self._logger.warning("Visual perception fallback failed: %s", exc)
            return VisualPerceptionResult(
                used=True,
                reason=f"Vision analysis failed: {exc}",
                screenshot_captured=True,
                screenshot_bytes=screenshot,
                screenshot_bytes_len=len(screenshot),
                confidence=0.0,
                confidence_threshold=threshold,
                meets_threshold=False,
                needs_retry=True,
            )

        hints: list[VisualElementHint] = []
        for idx, elem in enumerate(obs.elements, start=1):
            approx_pos: Optional[dict[str, float]] = None
            if elem.bounding_box is not None:
                bb = elem.bounding_box
                approx_pos = {
                    "x": bb.x,
                    "y": bb.y,
                    "width": bb.width,
                    "height": bb.height,
                    "center_x": round(bb.x + (bb.width / 2.0), 2),
                    "center_y": round(bb.y + (bb.height / 2.0), 2),
                }

            hints.append(
                VisualElementHint(
                    visual_ref_id=f"v{idx}",
                    element_type=elem.element_type,
                    label=elem.label,
                    description=elem.description,
                    location_hint=elem.location_hint,
                    approximate_position=approx_pos,
                    confidence=elem.confidence,
                    is_enabled=elem.is_enabled,
                    suggested_action=elem.suggested_action,
                    is_verified=False,
                )
            )

        return VisualPerceptionResult(
            used=True,
            reason="Visual fallback analysis completed.",
            screenshot_captured=True,
            screenshot_bytes=screenshot,
            screenshot_bytes_len=len(screenshot),
            page_summary=obs.page_summary,
            confidence=obs.confidence,
            confidence_threshold=threshold,
            meets_threshold=obs.meets_threshold,
            needs_retry=obs.needs_retry,
            blocking_ui=obs.blocking_ui,
            hints=hints,
            observation=obs,
        )
