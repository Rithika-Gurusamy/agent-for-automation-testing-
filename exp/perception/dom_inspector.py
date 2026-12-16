"""DOM inspection component for compact, visible, interactive webpage extraction.

Collects page metadata, bounded visible text, and categorized interactive
elements while ignoring hidden/irrelevant nodes and never reading passwords.
"""

from __future__ import annotations

import hashlib
import json
from typing import Optional

from pydantic import BaseModel, ConfigDict, Field

from browser.browser_controller import BrowserController
from browser.browser_state import DOMElementSnapshot



class DOMInspectionResult(BaseModel):
    

    model_config = ConfigDict(extra="forbid")

    page_title: str = ""
    current_url: str = ""
    visible_text: str = ""
    elements: list[DOMElementSnapshot] = Field(default_factory=list)
    buttons: list[DOMElementSnapshot] = Field(default_factory=list)
    links: list[DOMElementSnapshot] = Field(default_factory=list)
    input_fields: list[DOMElementSnapshot] = Field(default_factory=list)
    textareas: list[DOMElementSnapshot] = Field(default_factory=list)
    select_elements: list[DOMElementSnapshot] = Field(default_factory=list)
    checkboxes: list[DOMElementSnapshot] = Field(default_factory=list)
    radio_buttons: list[DOMElementSnapshot] = Field(default_factory=list)
    other_elements: list[DOMElementSnapshot] = Field(default_factory=list)
    dom_fingerprint: str = ""
    total_elements_captured: int = 0
    truncated: bool = False


def compute_dom_fingerprint(
    url: str,
    title: str,
    elements: list[DOMElementSnapshot],
) -> str:
    """Compute a stable fingerprint for detecting page or DOM state changes."""
    signature_items = [
        (
            el.ref_id,
            el.tag,
            el.role or "",
            el.accessible_name or el.label or el.placeholder or el.text or "",
            el.is_enabled,
            el.is_checked,
            el.selected_value or "",
        )
        for el in elements[:100]
    ]
    payload = json.dumps(
        {"url": url, "title": title, "elements": signature_items},
        sort_keys=True,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]

class DOMInspector:
    """Extracts compact, categorized DOM observations through BrowserController."""

    def __init__(
        self,
        *,
        max_text_chars: int = 2500,
        max_elements: int = 80,
    ) -> None:
        self._max_text_chars = max_text_chars
        self._max_elements = max_elements

    async def inspect(
        self,
        browser: BrowserController,
        *,
        max_text_chars: Optional[int] = None,
        max_elements: Optional[int] = None,
    ) -> DOMInspectionResult:
        """Inspect visible text and interactive DOM elements on the active page."""
        text_limit = max_text_chars if max_text_chars is not None else self._max_text_chars
        elem_limit = max_elements if max_elements is not None else self._max_elements

        state = await browser.get_state()
        visible_text = await browser.extract_visible_text(max_chars=text_limit)
        captured = await browser.capture_interactive_elements()

        total_captured = len(captured)
        truncated = total_captured > elem_limit
        elements = captured[:elem_limit]

        buttons: list[DOMElementSnapshot] = []
        links: list[DOMElementSnapshot] = []
        input_fields: list[DOMElementSnapshot] = []
        textareas: list[DOMElementSnapshot] = []
        select_elements: list[DOMElementSnapshot] = []
        checkboxes: list[DOMElementSnapshot] = []
        radio_buttons: list[DOMElementSnapshot] = []
        other_elements: list[DOMElementSnapshot] = []

        for elem in elements:
            role = (elem.role or "").lower()
            tag = elem.tag.lower()
            input_type = (elem.input_type or "").lower()

            if tag == "select" or role == "combobox":
                select_elements.append(elem)
            elif tag == "textarea":
                textareas.append(elem)
            elif input_type == "checkbox" or role == "checkbox":
                checkboxes.append(elem)
            elif input_type == "radio" or role == "radio":
                radio_buttons.append(elem)
            elif tag == "a" or role == "link":
                links.append(elem)
            elif (
                tag == "button"
                or role == "button"
                or (tag == "input" and input_type in {"submit", "button", "reset"})
            ):
                buttons.append(elem)
            elif tag == "input" or role in {"textbox", "searchbox", "spinbutton"}:
                input_fields.append(elem)
            else:
                other_elements.append(elem)

        fingerprint = compute_dom_fingerprint(state.current_url, state.page_title, elements)

        return DOMInspectionResult(
            page_title=state.page_title,
            current_url=state.current_url,
            visible_text=visible_text,
            elements=elements,
            buttons=buttons,
            links=links,
            input_fields=input_fields,
            textareas=textareas,
            select_elements=select_elements,
            checkboxes=checkboxes,
            radio_buttons=radio_buttons,
            other_elements=other_elements,
            dom_fingerprint=fingerprint,
            total_elements_captured=total_captured,
            truncated=truncated,
        )
