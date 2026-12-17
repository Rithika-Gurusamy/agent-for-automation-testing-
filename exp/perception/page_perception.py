"""Unified Webpage Perception Engine combining DOM, Accessibility, and Vision.

Follows a DOM-first and accessibility-tree strategy, generates compact
observations with dynamic element references, retries dynamic DOM renders
when confidence is insufficient, and triggers vision fallback selectively.
"""

from __future__ import annotations

import asyncio
import logging
import uuid
from typing import Any, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field

from perception.accessibility_inspector import AccessibilityInspectionResult, AccessibilityInspector
from browser.browser_actions import ElementReference
from browser.browser_controller import BrowserController
from browser.browser_state import DOMElementSnapshot
from core.config import configure_logging
from perception.dom_inspector import DOMInspectionResult, DOMInspector
from core.schemas import ElementKind
from perception.visual_perception import VisualPerception, VisualPerceptionResult


class PerceivedElement(BaseModel):
    """Unified representation of an interactive element from DOM, AX, or Vision."""

    model_config = ConfigDict(extra="forbid")

    ref_id: str = Field(min_length=1)
    source: Literal["dom_and_accessibility", "dom", "accessibility", "vision_unverified"]
    category: str
    tag: Optional[str] = None
    role: Optional[str] = None
    name: Optional[str] = None
    label: Optional[str] = None
    placeholder: Optional[str] = None
    text: Optional[str] = None
    description: str
    states: list[str] = Field(default_factory=list)
    attributes: dict[str, Any] = Field(default_factory=dict)
    context_hint: Optional[str] = None
    element_reference: Optional[ElementReference] = None
    approximate_position: Optional[dict[str, float]] = None
    confidence: float = Field(ge=0.0, le=1.0)
    is_verified: bool = True


class PerceptionConfidence(BaseModel):
    """Confidence breakdown for a webpage observation (never proof of action success)."""

    model_config = ConfigDict(extra="forbid")

    dom_confidence: float = Field(ge=0.0, le=1.0)
    accessibility_confidence: float = Field(ge=0.0, le=1.0)
    vision_confidence: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    overall_confidence: float = Field(ge=0.0, le=1.0)
    vision_threshold: float = Field(ge=0.0, le=1.0)
    meets_threshold: bool
    requires_reconsideration: bool = False


class PageObservation(BaseModel):
    """Compact, structured perception output consumed by the autonomous agent."""

    model_config = ConfigDict(extra="forbid")

    observation_id: str
    page_title: str
    current_url: str
    page_fingerprint: str
    references_refreshed: bool = True
    visible_text: str = ""
    interactive_elements: list[PerceivedElement] = Field(default_factory=list)
    element_references: dict[str, ElementReference] = Field(default_factory=dict)
    element_descriptions: list[str] = Field(default_factory=list)
    accessibility_summary: list[str] = Field(default_factory=list)
    relevant_attributes: dict[str, dict[str, Any]] = Field(default_factory=dict)
    available_actions: list[str] = Field(default_factory=list)
    confidence_scores: PerceptionConfidence
    screenshot_available: bool = False
    screenshot_bytes: Optional[bytes] = Field(default=None, exclude=True)
    vision_used: bool = False
    blocking_ui: Optional[str] = None
    recommended_next_step: Literal[
        "proceed", "retry_dom", "use_vision_fallback", "reconsider_or_stop"
    ] = "proceed"
    warnings: list[str] = Field(default_factory=list)

    def to_prompt_context(self, *, max_elements: int = 120) -> str:
        """Format a compact, token-efficient summary for LLM planning prompts."""
        lines = [
            f"URL: {self.current_url}",
            f"Title: {self.page_title or '(untitled)'}",
            (
                f"Confidence: overall={self.confidence_scores.overall_confidence:.2f} "
                f"(dom={self.confidence_scores.dom_confidence:.2f}, "
                f"ax={self.confidence_scores.accessibility_confidence:.2f}"
                + (
                    f", vision={self.confidence_scores.vision_confidence:.2f}"
                    if self.confidence_scores.vision_confidence is not None
                    else ""
                )
                + f", threshold={self.confidence_scores.vision_threshold:.2f}, "
                f"recommended={self.recommended_next_step})"
            ),
            f"Available Actions: {', '.join(self.available_actions)}",
        ]
        if self.blocking_ui:
            lines.append(f"Blocking UI Detected: {self.blocking_ui}")
        if self.warnings:
            lines.append("Warnings: " + "; ".join(self.warnings))

        lines.append("")
        lines.append("Interactive Elements:")
        for desc in self.element_descriptions[:max_elements]:
            lines.append(f"- {desc}")
        if len(self.element_descriptions) > max_elements:
            lines.append(
                f"- ... ({len(self.element_descriptions) - max_elements} additional elements omitted)"
            )

        if self.visible_text:
            lines.append("")
            lines.append("Visible Text Excerpt:")
            lines.append(self.visible_text[:2400])

        return "\n".join(lines)


def _categorize_dom_element(elem: DOMElementSnapshot) -> str:
    tag = elem.tag.lower()
    role = (elem.role or "").lower()
    input_type = (elem.input_type or "").lower()
    if tag == "select" or role == "combobox":
        return "select"
    if tag == "textarea":
        return "textarea"
    if input_type == "checkbox" or role == "checkbox":
        return "checkbox"
    if input_type == "radio" or role == "radio":
        return "radio"
    if tag == "a" or role == "link":
        return "link"
    if tag == "button" or role == "button" or (tag == "input" and input_type in {"submit", "button", "reset"}):
        return "button"
    if tag == "input" or role in {"textbox", "searchbox", "spinbutton"}:
        return "text_field"
    return "other"


def _categorize_vision_kind(kind: ElementKind) -> str:
    if kind == ElementKind.BUTTON:
        return "button"
    if kind == ElementKind.TEXT_FIELD:
        return "text_field"
    if kind == ElementKind.DROPDOWN:
        return "select"
    if kind == ElementKind.LINK:
        return "link"
    if kind == ElementKind.CHECKBOX:
        return "checkbox"
    if kind == ElementKind.RADIO:
        return "radio"
    return "other"


def _build_element_states(elem: DOMElementSnapshot) -> list[str]:
    states = ["enabled" if elem.is_enabled else "disabled"]
    if elem.is_checked is True:
        states.append("checked")
    elif elem.is_checked is False:
        states.append("unchecked")
    if elem.attributes.get("required"):
        states.append("required")
    if elem.attributes.get("readonly"):
        states.append("readonly")
    if "expanded" in elem.attributes:
        states.append("expanded" if elem.attributes["expanded"] else "collapsed")
    return states


def _format_element_description(
    *,
    ref_id: str,
    category: str,
    role: Optional[str],
    name: Optional[str],
    placeholder: Optional[str],
    states: list[str],
    context_hint: Optional[str],
    options: list[str],
    is_verified: bool,
    location_hint: Optional[str] = None,
    current_value: Optional[str] = None,
    selected_value: Optional[str] = None,
    column_name: Optional[str] = None,
) -> str:
    role_or_cat = role or category
    label_part = f"'{name}'" if name else "(unlabelled)"
    meta_parts = list(states)
    if current_value:
        meta_parts.append(f"value='{current_value}'")
    if selected_value:
        meta_parts.append(f"selected='{selected_value}'")
    if placeholder and placeholder != name:
        meta_parts.append(f"placeholder='{placeholder}'")
    if context_hint:
        meta_parts.append(f"in='{context_hint}'")
    if column_name and column_name != name:
        meta_parts.append(f"col='{column_name}'")
    if options:
        meta_parts.append(f"options={options[:5]}")
    if location_hint:
        meta_parts.append(f"at='{location_hint}'")
    if not is_verified:
        meta_parts.append("unverified-visual-hint")
    return f"[{ref_id}] {role_or_cat} {label_part} ({', '.join(meta_parts)})"


def _target_hint_matches(
    target_hint: str,
    dom_result: DOMInspectionResult,
    ax_result: AccessibilityInspectionResult,
) -> bool:
    needle = " ".join(target_hint.split()).strip().lower()
    if not needle:
        return True

    for elem in dom_result.elements:
        fields = [
            elem.accessible_name,
            elem.label,
            elem.placeholder,
            elem.text,
            elem.context_hint,
        ]
        for field in fields:
            if field and needle in " ".join(field.split()).lower():
                return True

    for node in ax_result.interactive_nodes:
        if node.name and needle in " ".join(node.name.split()).lower():
            return True

    return False


def _compute_dom_ax_confidence(
    dom_result: DOMInspectionResult,
    ax_result: AccessibilityInspectionResult,
    *,
    target_hint: Optional[str],
) -> tuple[float, float, list[str]]:
    """Estimate DOM and accessibility confidence without overclaiming certainty."""
    warnings: list[str] = []
    elements = dom_result.elements
    ax_interactive = ax_result.interactive_nodes

    if not elements:
        if dom_result.visible_text.strip():
            warnings.append(
                "Page has visible text but zero interactive DOM elements were detected."
            )
            dom_conf = 0.25
        else:
            warnings.append("Page appears blank or still rendering (no visible text or DOM controls).")
            dom_conf = 0.15
    else:
        named_count = sum(
            1
            for e in elements
            if (e.accessible_name or e.label or e.placeholder or e.text)
        )
        named_ratio = named_count / len(elements)
        dom_conf = round(0.45 + 0.50 * named_ratio, 3)
        if named_ratio < 0.5:
            warnings.append(
                f"Only {named_count}/{len(elements)} interactive DOM elements have clear labels or names."
            )

    if not ax_interactive:
        ax_conf = 0.25 if elements else 0.15
    else:
        linked = sum(1 for n in ax_interactive if n.ref_id is not None)
        link_ratio = linked / len(ax_interactive)
        ax_conf = round(0.45 + 0.50 * link_ratio, 3)

    if target_hint and not _target_hint_matches(target_hint, dom_result, ax_result):
        warnings.append(
            f"Target hint '{target_hint}' was not found among DOM or accessibility elements."
        )
        dom_conf = min(dom_conf, 0.35)
        ax_conf = min(ax_conf, 0.35)

    return dom_conf, ax_conf, warnings


class PagePerceptionEngine:
    """Combines DOM, Accessibility, and selective Vision perception into PageObservation."""

    def __init__(
        self,
        *,
        dom_inspector: Optional[DOMInspector] = None,
        accessibility_inspector: Optional[AccessibilityInspector] = None,
        visual_perception: Optional[VisualPerception] = None,
        confidence_threshold: Optional[float] = None,
        retry_delay_seconds: float = 0.25,
        logger: Optional[logging.Logger] = None,
    ) -> None:
        self._dom = dom_inspector or DOMInspector()
        self._ax = accessibility_inspector or AccessibilityInspector()
        self._visual = visual_perception or VisualPerception()
        self._threshold = (
            confidence_threshold
            if confidence_threshold is not None
            else self._visual.confidence_threshold
        )
        self._retry_delay_seconds = retry_delay_seconds
        self._logger = logger or configure_logging()

    async def observe(
        self,
        browser: BrowserController,
        *,
        instruction: Optional[str] = None,
        target_hint: Optional[str] = None,
        allow_vision_fallback: bool = True,
        force_vision: bool = False,
        retry_on_low_confidence: bool = True,
    ) -> PageObservation:
        """Observe the active page using DOM-first, AX-linked, and conditional Vision perception."""
        dom_result = await self._dom.inspect(browser)
        ax_result = await self._ax.inspect(
            browser,
            dom_elements=dom_result.elements,
            page_fingerprint=dom_result.dom_fingerprint,
        )

        dom_conf, ax_conf, warnings = _compute_dom_ax_confidence(
            dom_result,
            ax_result,
            target_hint=target_hint,
        )
        structural_conf = max(dom_conf, ax_conf)

        # Retry DOM+AX inspection once if page appears incomplete or target isn't visible yet
        if retry_on_low_confidence and structural_conf < self._threshold:
            self._logger.info(
                "Initial DOM/AX confidence %.2f < threshold %.2f; retrying DOM inspection after brief wait.",
                structural_conf,
                self._threshold,
            )
            await asyncio.sleep(self._retry_delay_seconds)
            dom_result = await self._dom.inspect(browser)
            ax_result = await self._ax.inspect(
                browser,
                dom_elements=dom_result.elements,
                page_fingerprint=dom_result.dom_fingerprint,
            )
            dom_conf, ax_conf, warnings = _compute_dom_ax_confidence(
                dom_result,
                ax_result,
                target_hint=target_hint,
            )
            structural_conf = max(dom_conf, ax_conf)

        # Trigger Vision fallback ONLY when required (low DOM/AX confidence or explicit force_vision)
        visual_result: Optional[VisualPerceptionResult] = None
        should_use_vision = force_vision or (
            allow_vision_fallback and structural_conf < self._threshold
        )

        if should_use_vision and self._visual.is_available:
            context_text = (
                f"URL: {dom_result.current_url} | Title: {dom_result.page_title} | "
                f"DOM interactive count: {len(dom_result.elements)}"
            )
            visual_result = await self._visual.inspect(
                browser,
                instruction=instruction or target_hint,
                context=context_text,
            )
            if visual_result.used and not visual_result.meets_threshold:
                warnings.append(
                    f"Vision confidence {visual_result.confidence:.2f} is below threshold {self._threshold:.2f}."
                )
        elif should_use_vision and not self._visual.is_available:
            warnings.append("Vision fallback requested, but VisionClient is disabled or unavailable.")

        # Build unified PerceivedElement list & lookup maps
        perceived: list[PerceivedElement] = []
        element_refs: dict[str, ElementReference] = {}
        descriptions: list[str] = []
        relevant_attrs: dict[str, dict[str, Any]] = {}

        ax_linked_refs = set(ax_result.reference_map.keys())
        for elem in dom_result.elements:
            category = _categorize_dom_element(elem)
            display_name = elem.accessible_name or elem.label or elem.text or elem.placeholder
            states = _build_element_states(elem)
            source: Literal["dom_and_accessibility", "dom"] = (
                "dom_and_accessibility" if elem.ref_id in ax_linked_refs else "dom"
            )
            elem_conf = 0.95 if source == "dom_and_accessibility" and display_name else (
                0.85 if display_name else 0.55
            )

            attrs = dict(elem.attributes)
            if elem.input_type:
                attrs["input_type"] = elem.input_type
            if elem.selected_value is not None:
                attrs["selected_value"] = elem.selected_value
            if elem.options:
                attrs["options"] = elem.options[:25]

            desc = _format_element_description(
                ref_id=elem.ref_id,
                category=category,
                role=elem.role,
                name=display_name,
                placeholder=elem.placeholder,
                states=states,
                context_hint=elem.context_hint,
                options=elem.options,
                is_verified=True,
                current_value=attrs.get("current_value"),
                selected_value=elem.selected_value,
                column_name=attrs.get("column"),
            )
            ref_obj = ElementReference(ref_id=elem.ref_id)

            perceived.append(
                PerceivedElement(
                    ref_id=elem.ref_id,
                    source=source,
                    category=category,
                    tag=elem.tag,
                    role=elem.role,
                    name=display_name,
                    label=elem.label,
                    placeholder=elem.placeholder,
                    text=elem.text,
                    description=desc,
                    states=states,
                    attributes=attrs,
                    context_hint=elem.context_hint,
                    element_reference=ref_obj,
                    approximate_position=elem.bounding_box,
                    confidence=elem_conf,
                    is_verified=True,
                )
            )
            element_refs[elem.ref_id] = ref_obj
            descriptions.append(desc)
            if attrs:
                relevant_attrs[elem.ref_id] = attrs

        # Append unverified visual hints (strictly marked is_verified=False)
        vision_conf: Optional[float] = None
        blocking_ui: Optional[str] = None
        if visual_result and visual_result.used:
            vision_conf = visual_result.confidence
            blocking_ui = visual_result.blocking_ui
            for hint in visual_result.hints:
                v_cat = _categorize_vision_kind(hint.element_type)
                v_states = ["enabled" if hint.is_enabled else "disabled"]
                v_desc = _format_element_description(
                    ref_id=hint.visual_ref_id,
                    category=v_cat,
                    role=hint.element_type.value,
                    name=hint.label,
                    placeholder=None,
                    states=v_states,
                    context_hint=hint.location_hint,
                    options=[],
                    is_verified=False,
                    location_hint=hint.location_hint,
                )
                perceived.append(
                    PerceivedElement(
                        ref_id=hint.visual_ref_id,
                        source="vision_unverified",
                        category=v_cat,
                        role=hint.element_type.value,
                        name=hint.label,
                        description=v_desc,
                        states=v_states,
                        attributes={"suggested_action": hint.suggested_action}
                        if hint.suggested_action
                        else {},
                        context_hint=hint.location_hint,
                        element_reference=None,  # Never auto-bind unverified vision guess to ElementReference
                        approximate_position=hint.approximate_position,
                        confidence=hint.confidence,
                        is_verified=False,
                    )
                )
                descriptions.append(v_desc)

        # Compute overall confidence and recommendation
        if vision_conf is not None and structural_conf < self._threshold:
            overall = round(max(structural_conf, vision_conf * 0.9), 3)
        else:
            overall = round(structural_conf, 3)

        meets_threshold = overall >= self._threshold
        requires_reconsideration = not meets_threshold

        if meets_threshold:
            recommended: Literal[
                "proceed", "retry_dom", "use_vision_fallback", "reconsider_or_stop"
            ] = "proceed"
        else:
            recommended = "reconsider_or_stop"
            warnings.append(
                f"Overall perception confidence ({overall:.2f}) is below threshold ({self._threshold:.2f}). "
                "Reconsider action, gather more context, or stop rather than act blindly."
            )

        available_actions = _determine_available_actions(
            dom_result,
            has_visual_coordinates=any(
                el.source == "vision_unverified" and el.approximate_position is not None
                for el in perceived
            ),
        )

        return PageObservation(
            observation_id=uuid.uuid4().hex[:12],
            page_title=dom_result.page_title,
            current_url=dom_result.current_url,
            page_fingerprint=dom_result.dom_fingerprint,
            references_refreshed=ax_result.references_refreshed,
            visible_text=dom_result.visible_text,
            interactive_elements=perceived,
            element_references=element_refs,
            element_descriptions=descriptions,
            accessibility_summary=ax_result.summary_lines,
            relevant_attributes=relevant_attrs,
            available_actions=available_actions,
            confidence_scores=PerceptionConfidence(
                dom_confidence=dom_conf,
                accessibility_confidence=ax_conf,
                vision_confidence=vision_conf,
                overall_confidence=overall,
                vision_threshold=self._threshold,
                meets_threshold=meets_threshold,
                requires_reconsideration=requires_reconsideration,
            ),
            screenshot_available=bool(visual_result and visual_result.screenshot_captured),
            screenshot_bytes=visual_result.screenshot_bytes if visual_result else None,
            vision_used=bool(visual_result and visual_result.used),
            blocking_ui=blocking_ui,
            recommended_next_step=recommended,
            warnings=warnings,
        )


def _determine_available_actions(
    dom_result: DOMInspectionResult,
    *,
    has_visual_coordinates: bool,
) -> list[str]:
    actions = ["navigate", "scroll", "wait", "go_back", "reload"]
    if dom_result.buttons or dom_result.links or dom_result.other_elements:
        actions.append("click")
        actions.append("press")
    if dom_result.input_fields or dom_result.textareas:
        actions.append("fill")
        if "press" not in actions:
            actions.append("press")
    if dom_result.select_elements:
        actions.append("select_option")
    if dom_result.checkboxes or dom_result.radio_buttons:
        actions.extend(["check", "uncheck"])
    if has_visual_coordinates:
        actions.append("click_coordinates_fallback")
    return actions
