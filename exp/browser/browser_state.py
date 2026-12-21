"""Structured browser state, navigation security policy, and browser exceptions.

Keeps session metadata, tab tracking, dialog history, dynamic DOM snapshots,
and URL allowlist rules without exposing cookies or passwords to the LLM.
"""

from __future__ import annotations

import urllib.parse
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Optional

from pydantic import BaseModel, ConfigDict, Field


class BrowserError(RuntimeError):
    """Base exception for all BrowserController failures."""


class BrowserLaunchError(BrowserError):
    """Raised when Chromium fails to launch or initialize a context/page."""


class BrowserCrashError(BrowserError):
    """Raised when the browser process disconnects or a page crashes."""


class PageClosedError(BrowserError):
    """Raised when an operation is attempted on a closed or unavailable page."""


class BrowserTimeoutError(BrowserError):
    """Raised when a navigation, wait, or element interaction exceeds timeout."""


class UnauthorizedNavigationError(BrowserError):
    """Raised when navigation targets an unauthorized external origin or unsafe scheme."""


class ElementNotFoundError(BrowserError):
    """Raised when no visible element matches the provided dynamic reference."""


class AmbiguousElementError(BrowserError):
    """Raised when multiple visible elements match a reference without disambiguation."""

    def __init__(self, message: str, candidates: Optional[list[dict[str, Any]]] = None) -> None:
        self.candidates = candidates or []
        super().__init__(message)


class DetachedElementError(BrowserError):
    """Raised when a previously referenced DOM element is detached or stale."""


class ActionValidationError(BrowserError):
    """Raised when a browser action request contains invalid parameters."""


class ConfirmationRequiredError(BrowserError):
    """Raised when a destructive dialog or operation lacks human confirmation."""


class DialogType(str, Enum):
    """Browser native dialog types."""

    ALERT = "alert"
    CONFIRM = "confirm"
    PROMPT = "prompt"
    BEFOREUNLOAD = "beforeunload"


class DialogRecord(BaseModel):
    """Audit record of a native browser dialog encountered during execution."""

    model_config = ConfigDict(extra="forbid")

    dialog_type: DialogType
    message: str
    default_value: Optional[str] = None
    handled_action: str
    accepted: bool
    timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class TabInfo(BaseModel):
    """Non-sensitive metadata for an open browser tab."""

    model_config = ConfigDict(extra="forbid")

    index: int = Field(ge=0)
    url: str
    title: str = ""
    is_active: bool = False
    is_closed: bool = False


class DOMElementSnapshot(BaseModel):
    """Dynamic interactive element captured from the active webpage DOM."""

    model_config = ConfigDict(extra="forbid")

    ref_id: str = Field(min_length=1)
    tag: str
    role: Optional[str] = None
    accessible_name: Optional[str] = None
    label: Optional[str] = None
    placeholder: Optional[str] = None
    text: Optional[str] = None
    input_type: Optional[str] = None
    is_visible: bool = True
    is_enabled: bool = True
    is_checked: Optional[bool] = None
    selected_value: Optional[str] = None
    options: list[str] = Field(default_factory=list)
    attributes: dict[str, Any] = Field(default_factory=dict)
    context_hint: Optional[str] = None
    dom_path: str = Field(min_length=1)
    bounding_box: Optional[dict[str, float]] = None

    def summary_dict(self) -> dict[str, Any]:
        """Return a compact, non-sensitive summary suitable for LLM perception."""
        data: dict[str, Any] = {
            "ref_id": self.ref_id,
            "tag": self.tag,
            "role": self.role,
            "name": self.accessible_name or self.label or self.text or self.placeholder,
            "enabled": self.is_enabled,
        }
        if self.placeholder:
            data["placeholder"] = self.placeholder
        if self.input_type:
            data["input_type"] = self.input_type
        if self.is_checked is not None:
            data["checked"] = self.is_checked
        if self.options:
            data["options"] = self.options[:25]
        return data


class BrowserState(BaseModel):
    """Current non-sensitive browser session state."""

    model_config = ConfigDict(extra="forbid")

    is_launched: bool = False
    is_connected: bool = False
    current_url: str = ""
    page_title: str = ""
    active_tab_index: int = 0
    tabs: list[TabInfo] = Field(default_factory=list)
    recent_dialogs: list[DialogRecord] = Field(default_factory=list)
    indexed_element_count: int = 0
    last_error: Optional[str] = None


class ActionExecutionResult(BaseModel):
    """Structured result returned by controlled BrowserController methods."""

    model_config = ConfigDict(extra="forbid")

    success: bool
    action: str
    url: str = ""
    page_title: str = ""
    message: str = ""
    details: dict[str, Any] = Field(default_factory=dict)


def _normalize_origin(raw_url: str) -> tuple[str, str, int]:
    """Return (scheme, hostname, port) for an http/https URL."""
    parsed = urllib.parse.urlsplit(raw_url.strip())
    scheme = parsed.scheme.lower()
    if scheme not in {"http", "https"} or not parsed.hostname:
        raise UnauthorizedNavigationError(
            f"Unsupported or invalid URL '{raw_url}'. Only http:// and https:// URLs are permitted."
        )
    hostname = parsed.hostname.lower()
    try:
        port = parsed.port
    except ValueError as exc:
        raise UnauthorizedNavigationError(f"Invalid port in URL '{raw_url}': {exc}") from exc
    if port is None:
        port = 443 if scheme == "https" else 80
    return scheme, hostname, port


class NavigationPolicy:
    """Enforces navigation strictly to user-authorized origins and safe URL schemes."""

    def __init__(
        self,
        authorized_urls: Optional[list[str]] = None,
        *,
        allow_subdomains: bool = False,
    ) -> None:
        self._allow_subdomains = allow_subdomains
        self._allowed_origins: list[tuple[str, str, int]] = []
        for url in authorized_urls or []:
            if url and url.strip():
                self.add_authorized_url(url)

    @property
    def has_restrictions(self) -> bool:
        """Return True when one or more authorized origins are configured."""
        return len(self._allowed_origins) > 0

    @property
    def allowed_origins(self) -> list[str]:
        """Return formatted origin strings permitted by this policy."""
        return [f"{s}://{h}:{p}" for s, h, p in self._allowed_origins]

    def add_authorized_url(self, url: str) -> None:
        """Authorize the origin of ``url`` for navigation."""
        origin = _normalize_origin(url)
        if origin not in self._allowed_origins:
            self._allowed_origins.append(origin)

    def is_url_allowed(self, target_url: str) -> bool:
        """Return True if ``target_url`` is permitted by the navigation policy."""
        cleaned = (target_url or "").strip()
        if not cleaned:
            return False

        parsed = urllib.parse.urlsplit(cleaned)
        scheme = parsed.scheme.lower()
        if scheme not in {"http", "https"}:
            return False

        if not self._allowed_origins:
            return False

        try:
            target_scheme, target_host, target_port = _normalize_origin(cleaned)
        except UnauthorizedNavigationError:
            return False

        for allowed_scheme, allowed_host, allowed_port in self._allowed_origins:
            if target_scheme != allowed_scheme or target_port != allowed_port:
                continue
            if target_host == allowed_host:
                return True
            if self._allow_subdomains and target_host.endswith(f".{allowed_host}"):
                return True
        return False

    def validate_url(self, target_url: str) -> str:
        """Validate ``target_url`` and return a cleaned URL or raise UnauthorizedNavigationError."""
        cleaned = (target_url or "").strip()
        if not cleaned:
            raise UnauthorizedNavigationError("Navigation URL cannot be empty.")

        parsed = urllib.parse.urlsplit(cleaned)
        scheme = parsed.scheme.lower()
        if scheme not in {"http", "https"}:
            raise UnauthorizedNavigationError(
                f"Blocked navigation to disallowed URL scheme '{scheme or 'none'}': '{cleaned}'."
            )

        if not self._allowed_origins:
            raise UnauthorizedNavigationError(
                "No authorized target origin is configured. Set NAVFORMS_URL or pass authorized_urls."
            )

        if not self.is_url_allowed(cleaned):
            raise UnauthorizedNavigationError(
                f"Navigation blocked: '{cleaned}' is outside the authorized origins "
                f"({', '.join(self.allowed_origins)})."
            )

        return cleaned
