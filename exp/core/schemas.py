"""Pydantic schemas for structured LLM conversations and vision observations.

All model inputs and outputs are strictly validated through Pydantic models.
Model outputs are never executed as code.
"""

from __future__ import annotations

from enum import Enum
from typing import Any, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class AIClientError(RuntimeError):
    """Base exception for LLM and Vision client failures."""


class MessageRole(str, Enum):
    """Supported conversation roles."""

    SYSTEM = "system"
    USER = "user"
    ASSISTANT = "assistant"


class ChatMessage(BaseModel):
    """Validated conversation message for Ollama chat calls."""

    model_config = ConfigDict(extra="forbid")

    role: MessageRole
    content: str
    images: Optional[list[str]] = None

    @field_validator("content")
    @classmethod
    def _validate_content(cls, value: str, info: Any) -> str:
        # Allow empty text only when images are attached; normalize whitespace-only checks.
        return value

    @model_validator(mode="after")
    def _ensure_non_empty_message(self) -> "ChatMessage":
        has_text = bool(self.content and self.content.strip())
        has_images = bool(self.images)
        if not has_text and not has_images:
            raise ValueError("ChatMessage must contain non-empty content or at least one image.")
        return self


class LLMGenerationOptions(BaseModel):
    """Configurable generation options passed to Ollama."""

    model_config = ConfigDict(extra="forbid")

    temperature: float = Field(default=0.1, ge=0.0, le=2.0)
    max_tokens: Optional[int] = Field(default=1024, gt=0)
    top_p: Optional[float] = Field(default=None, gt=0.0, le=1.0)
    stop: Optional[list[str]] = None

    def to_ollama_options(self) -> dict[str, Any]:
        """Convert options into Ollama's expected ``options`` mapping."""
        opts: dict[str, Any] = {"temperature": self.temperature}
        if self.max_tokens is not None:
            opts["num_predict"] = self.max_tokens
        if self.top_p is not None:
            opts["top_p"] = self.top_p
        if self.stop:
            opts["stop"] = self.stop
        return opts


class LLMResponse(BaseModel):
    """Structured response returned by ``LLMClient``."""

    model_config = ConfigDict(extra="forbid")

    content: str
    model: str
    parsed_json: Optional[Any] = None
    prompt_tokens: Optional[int] = None
    completion_tokens: Optional[int] = None
    total_duration_ms: Optional[float] = None
    done_reason: Optional[str] = None


class ElementKind(str, Enum):
    """Interactive UI element categories recognized by vision fallback."""

    BUTTON = "button"
    TEXT_FIELD = "text_field"
    DROPDOWN = "dropdown"
    LINK = "link"
    CHECKBOX = "checkbox"
    RADIO = "radio"
    MENU_ITEM = "menu_item"
    ICON = "icon"
    MODAL = "modal"
    OTHER = "other"


_ELEMENT_KIND_ALIASES: dict[str, ElementKind] = {
    "button": ElementKind.BUTTON,
    "btn": ElementKind.BUTTON,
    "submit": ElementKind.BUTTON,
    "text_field": ElementKind.TEXT_FIELD,
    "textfield": ElementKind.TEXT_FIELD,
    "text_input": ElementKind.TEXT_FIELD,
    "input": ElementKind.TEXT_FIELD,
    "textbox": ElementKind.TEXT_FIELD,
    "textarea": ElementKind.TEXT_FIELD,
    "search_box": ElementKind.TEXT_FIELD,
    "dropdown": ElementKind.DROPDOWN,
    "select": ElementKind.DROPDOWN,
    "combobox": ElementKind.DROPDOWN,
    "link": ElementKind.LINK,
    "anchor": ElementKind.LINK,
    "checkbox": ElementKind.CHECKBOX,
    "radio": ElementKind.RADIO,
    "menu_item": ElementKind.MENU_ITEM,
    "menuitem": ElementKind.MENU_ITEM,
    "icon": ElementKind.ICON,
    "modal": ElementKind.MODAL,
    "dialog": ElementKind.MODAL,
    "other": ElementKind.OTHER,
}


class BoundingBox(BaseModel):
    """Optional element coordinates in pixels or normalized viewport units."""

    model_config = ConfigDict(extra="forbid")

    x: float = Field(ge=0.0)
    y: float = Field(ge=0.0)
    width: float = Field(ge=0.0)
    height: float = Field(ge=0.0)


class VisionElement(BaseModel):
    """Single interactive element identified in a webpage screenshot."""

    model_config = ConfigDict(extra="forbid")

    element_type: ElementKind
    label: str = Field(min_length=1)
    description: Optional[str] = None
    location_hint: Optional[str] = None
    bounding_box: Optional[BoundingBox] = None
    confidence: float = Field(default=0.7, ge=0.0, le=1.0)
    is_enabled: bool = True
    suggested_action: Optional[str] = None

    @field_validator("element_type", mode="before")
    @classmethod
    def _normalize_element_type(cls, value: Any) -> ElementKind:
        if isinstance(value, ElementKind):
            return value
        if isinstance(value, str):
            key = value.strip().lower().replace("-", "_").replace(" ", "_")
            if key in _ELEMENT_KIND_ALIASES:
                return _ELEMENT_KIND_ALIASES[key]
        raise ValueError(f"Unsupported element_type: {value!r}")

    @field_validator("label")
    @classmethod
    def _strip_label(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("VisionElement.label must not be empty.")
        return stripped


class VisionObservation(BaseModel):
    """Structured webpage understanding output produced by ``VisionClient``."""

    model_config = ConfigDict(extra="forbid")

    page_summary: str = Field(min_length=1)
    confidence: float = Field(ge=0.0, le=1.0)
    elements: list[VisionElement] = Field(default_factory=list)
    buttons: list[VisionElement] = Field(default_factory=list)
    text_fields: list[VisionElement] = Field(default_factory=list)
    dropdowns: list[VisionElement] = Field(default_factory=list)
    other_interactive_elements: list[VisionElement] = Field(default_factory=list)
    blocking_ui: Optional[str] = None
    needs_retry: bool = False
    meets_threshold: bool = True
    raw_response: Optional[str] = None

    @field_validator("page_summary")
    @classmethod
    def _strip_summary(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("VisionObservation.page_summary must not be empty.")
        return stripped

    @model_validator(mode="after")
    def _synchronize_element_lists(self) -> "VisionObservation":
        """Ensure ``elements`` and typed element buckets remain consistent."""
        if not self.elements and (
            self.buttons or self.text_fields or self.dropdowns or self.other_interactive_elements
        ):
            self.elements = [
                *self.buttons,
                *self.text_fields,
                *self.dropdowns,
                *self.other_interactive_elements,
            ]
        elif self.elements and not (
            self.buttons or self.text_fields or self.dropdowns or self.other_interactive_elements
        ):
            buttons: list[VisionElement] = []
            text_fields: list[VisionElement] = []
            dropdowns: list[VisionElement] = []
            others: list[VisionElement] = []
            for elem in self.elements:
                if elem.element_type == ElementKind.BUTTON:
                    buttons.append(elem)
                elif elem.element_type == ElementKind.TEXT_FIELD:
                    text_fields.append(elem)
                elif elem.element_type == ElementKind.DROPDOWN:
                    dropdowns.append(elem)
                else:
                    others.append(elem)
            self.buttons = buttons
            self.text_fields = text_fields
            self.dropdowns = dropdowns
            self.other_interactive_elements = others
        return self

    @classmethod
    def json_schema_for_llm(cls) -> dict[str, Any]:
        """Return JSON schema excluding client-annotated metadata fields."""
        schema = cls.model_json_schema()
        properties = schema.get("properties", {})
        properties.pop("meets_threshold", None)
        properties.pop("raw_response", None)
        if "required" in schema:
            schema["required"] = [
                field
                for field in schema["required"]
                if field not in {"meets_threshold", "raw_response"}
            ]
        return schema
