"""Accessibility tree inspection and dynamic semantic reference linking.

Parses Playwright ARIA snapshots into structured semantic nodes, matches them
to active DOM element references, and detects when page changes require
refreshing references.
"""

from __future__ import annotations

import re
from typing import Optional

from pydantic import BaseModel, ConfigDict, Field

from browser.browser_controller import BrowserController
from browser.browser_state import DOMElementSnapshot

_ARIA_LINE_RE = re.compile(
    r"^(?P<indent>\s*)-\s+(?P<role>[a-zA-Z0-9_-]+)"
    r'(?:\s+"(?P<name>(?:[^"\\]|\\.)*)")?'
    r"(?P<attrs>(?:\s+\[[^\]]+\])*)"
    r"(?::(?:\s+(?P<inline>.*))?)?$"
)
_ATTR_BRACKET_RE = re.compile(r"\[([^\]]+)\]")

_INTERACTIVE_ROLES = frozenset(
    {
        "button",
        "link",
        "textbox",
        "searchbox",
        "combobox",
        "checkbox",
        "radio",
        "menuitem",
        "tab",
        "switch",
        "option",
        "spinbutton",
        "slider",
    }
)


class AccessibilityNode(BaseModel):
    """Single parsed semantic node from the webpage accessibility tree."""

    model_config = ConfigDict(extra="forbid")

    role: str
    name: Optional[str] = None
    states: list[str] = Field(default_factory=list)
    level: Optional[int] = None
    depth: int = Field(default=0, ge=0)
    is_interactive: bool = False
    ref_id: Optional[str] = None
    summary_line: str = ""


class AccessibilityInspectionResult(BaseModel):
    """Structured accessibility snapshot linked to temporary element references."""

    model_config = ConfigDict(extra="forbid")

    raw_snapshot: str = ""
    nodes: list[AccessibilityNode] = Field(default_factory=list)
    interactive_nodes: list[AccessibilityNode] = Field(default_factory=list)
    summary_lines: list[str] = Field(default_factory=list)
    reference_map: dict[str, str] = Field(default_factory=dict)
    page_fingerprint: str = ""
    references_refreshed: bool = True


def parse_aria_snapshot(raw_snapshot: str) -> list[AccessibilityNode]:
    """Parse Playwright's YAML-like ``aria_snapshot()`` text into structured nodes."""
    if not raw_snapshot or not raw_snapshot.strip():
        return []

    nodes: list[AccessibilityNode] = []
    for raw_line in raw_snapshot.splitlines():
        match = _ARIA_LINE_RE.match(raw_line)
        if not match:
            continue

        indent = match.group("indent") or ""
        depth = len(indent) // 2
        role = match.group("role").strip().lower()
        raw_name = match.group("name")
        name = raw_name.replace('\\"', '"').strip() if raw_name else None
        if not name and match.group("inline"):
            inline_text = match.group("inline").strip().strip('"')
            if inline_text:
                name = inline_text

        attrs_str = match.group("attrs") or ""
        states: list[str] = []
        level: Optional[int] = None
        for attr in _ATTR_BRACKET_RE.findall(attrs_str):
            cleaned_attr = attr.strip().lower()
            if cleaned_attr.startswith("level="):
                try:
                    level = int(cleaned_attr.split("=", 1)[1])
                except ValueError:
                    pass
            elif cleaned_attr:
                states.append(cleaned_attr)

        is_interactive = role in _INTERACTIVE_ROLES
        summary = f"{role}: {name}" if name else role
        if states:
            summary = f"{summary} [{', '.join(states)}]"

        nodes.append(
            AccessibilityNode(
                role=role,
                name=name,
                states=states,
                level=level,
                depth=depth,
                is_interactive=is_interactive,
                summary_line=summary,
            )
        )

    return nodes


def _normalize_text(value: Optional[str]) -> str:
    if not value:
        return ""
    return " ".join(value.split()).strip().lower()


def _link_nodes_to_dom(
    nodes: list[AccessibilityNode],
    dom_elements: list[DOMElementSnapshot],
) -> tuple[list[AccessibilityNode], dict[str, str]]:
    """Attach matching DOM ``ref_id`` references to interactive accessibility nodes."""
    used_refs: set[str] = set()
    linked_nodes: list[AccessibilityNode] = []
    ref_map: dict[str, str] = {}

    for node in nodes:
        matched_ref: Optional[str] = None
        if node.is_interactive:
            target_role = node.role.lower()
            target_name = _normalize_text(node.name)

            # Pass 1: exact role + name match
            for elem in dom_elements:
                if elem.ref_id in used_refs:
                    continue
                elem_role = (elem.role or "").lower()
                if elem_role != target_role:
                    continue
                candidates = [
                    _normalize_text(elem.accessible_name),
                    _normalize_text(elem.label),
                    _normalize_text(elem.text),
                    _normalize_text(elem.placeholder),
                ]
                if target_name and target_name in candidates:
                    matched_ref = elem.ref_id
                    break
                if not target_name and not any(candidates):
                    matched_ref = elem.ref_id
                    break

            # Pass 2: fallback substring match on same role when exact name differs slightly
            if matched_ref is None and target_name:
                for elem in dom_elements:
                    if elem.ref_id in used_refs:
                        continue
                    elem_role = (elem.role or "").lower()
                    if elem_role != target_role:
                        continue
                    elem_name = _normalize_text(
                        elem.accessible_name or elem.label or elem.text or elem.placeholder
                    )
                    if elem_name and (target_name in elem_name or elem_name in target_name):
                        matched_ref = elem.ref_id
                        break

        if matched_ref is not None:
            used_refs.add(matched_ref)
            ref_map[matched_ref] = f"{node.role}: {node.name}" if node.name else node.role
            updated = node.model_copy(
                update={
                    "ref_id": matched_ref,
                    "summary_line": f"[{matched_ref}] {node.summary_line}",
                }
            )
            linked_nodes.append(updated)
        else:
            linked_nodes.append(node)

    return linked_nodes, ref_map


class AccessibilityInspector:
    """Extracts and tracks accessibility roles and temporary element references."""

    def __init__(self, *, max_raw_chars: int = 4000, max_summary_lines: int = 60) -> None:
        self._max_raw_chars = max_raw_chars
        self._max_summary_lines = max_summary_lines
        self._last_fingerprint: Optional[str] = None

    def reset(self) -> None:
        """Clear tracked page fingerprint."""
        self._last_fingerprint = None

    async def inspect(
        self,
        browser: BrowserController,
        *,
        dom_elements: Optional[list[DOMElementSnapshot]] = None,
        page_fingerprint: str = "",
    ) -> AccessibilityInspectionResult:
        """Extract ARIA snapshot and link interactive roles to DOM element references."""
        raw_snapshot = await browser.get_aria_snapshot()
        parsed_nodes = parse_aria_snapshot(raw_snapshot)

        elements = dom_elements if dom_elements is not None else await browser.capture_interactive_elements()
        linked_nodes, ref_map = _link_nodes_to_dom(parsed_nodes, elements)

        interactive_nodes = [n for n in linked_nodes if n.is_interactive]
        summary_lines = [n.summary_line for n in interactive_nodes[: self._max_summary_lines]]
        if not summary_lines:
            summary_lines = [
                n.summary_line
                for n in linked_nodes[: self._max_summary_lines]
                if n.name or n.role in {"heading", "navigation", "main", "dialog", "alert"}
            ]

        refreshed = page_fingerprint != self._last_fingerprint
        self._last_fingerprint = page_fingerprint

        capped_raw = (
            raw_snapshot[: self._max_raw_chars]
            if len(raw_snapshot) > self._max_raw_chars
            else raw_snapshot
        )

        return AccessibilityInspectionResult(
            raw_snapshot=capped_raw,
            nodes=linked_nodes,
            interactive_nodes=interactive_nodes,
            summary_lines=summary_lines,
            reference_map=ref_map,
            page_fingerprint=page_fingerprint,
            references_refreshed=refreshed,
        )
