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

