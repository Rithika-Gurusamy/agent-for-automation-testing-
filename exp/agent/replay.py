"""Playwright step recording, canonicalization, and JSON replay utilities.

Converts verified LLM-planned actions (which may use ephemeral ``ref_id``s such
as ``'e12'``) into stable semantic ``ElementReference`` JSON steps suitable for
deterministic Playwright-only replay without future LLM token usage.
"""

from __future__ import annotations

import json
from typing import Any, Optional, Sequence, Union

from agent.action_registry import ActionName, PlannedAction
from browser.browser_actions import ElementReference
from perception.page_perception import PageObservation, PerceivedElement

# Actions that should not be persisted into cached Playwright replay scripts
_NON_RECORDABLE_ACTIONS = frozenset({ActionName.SCREENSHOT})


def _norm(val: Optional[str]) -> str:
    return " ".join((val or "").split()).strip()


def _str_matches(haystack: Optional[str], needle: str, *, exact: bool, case_insensitive_exact: bool = False) -> bool:
    h = _norm(haystack)
    n = _norm(needle)
    if not h or not n:
        return False
    if exact:
        return h.lower() == n.lower() if case_insensitive_exact else h == n
    return n.lower() in h.lower()


def _element_matches_candidate(
    el: PerceivedElement,
    cand: dict[str, Any],
    *,
    case_insensitive_exact: bool = False,
) -> bool:
    if el.source == "vision_unverified":
        return False
    exact = bool(cand.get("exact", False))
    container_text = cand.get("container_text")
    if container_text:
        if not el.context_hint or _norm(container_text).lower() not in _norm(el.context_hint).lower():
            return False

    if "role" in cand and cand["role"]:
        if (el.role or "").lower() != str(cand["role"]).lower():
            return False

    name_fields = (
        el.name,
        el.label,
        el.text,
        el.placeholder,
        str(el.attributes.get("column")) if el.attributes.get("column") else None,
        str(el.attributes.get("title")) if el.attributes.get("title") else None,
    )

    if "name" in cand and cand["name"]:
        needle = str(cand["name"])
        return any(
            _str_matches(val, needle, exact=exact, case_insensitive_exact=case_insensitive_exact)
            for val in name_fields
        )
    if "label" in cand and cand["label"]:
        needle = str(cand["label"])
        return any(
            _str_matches(val, needle, exact=exact, case_insensitive_exact=case_insensitive_exact)
            for val in (el.label, el.name)
        )
    if "placeholder" in cand and cand["placeholder"]:
        return _str_matches(
            el.placeholder, str(cand["placeholder"]), exact=exact, case_insensitive_exact=case_insensitive_exact
        )
    if "text" in cand and cand["text"]:
        needle = str(cand["text"])
        return any(
            _str_matches(val, needle, exact=exact, case_insensitive_exact=case_insensitive_exact)
            for val in name_fields
        )
    return bool(cand.get("role"))


def match_elements_in_observation(
    ref: ElementReference,
    observation: PageObservation,
) -> list[PerceivedElement]:
    """Resolve a semantic ``ElementReference`` against live DOM/AX ``PageObservation`` elements.

    Used both to disambiguate elements during replay step recording and as a
    deterministic DOM-snapshot fallback when Playwright's native ARIA locators
    cannot see custom SPA wrappers (e.g., ``ng-select``, sibling ``<label>``, or
    table column icons indexed via ``<th>`` headers).
    """
    valid_elements = [
        el
        for el in observation.interactive_elements
        if el.source != "vision_unverified" and el.ref_id in observation.element_references
    ]
    cand = ref.model_dump(exclude_none=True, exclude_defaults=True)

    # First check exact match (case-sensitive when ref.exact=True, else prefer case-insensitive exact)
    if ref.exact:
        matches = [el for el in valid_elements if _element_matches_candidate(el, cand)]
        if not matches:
            matches = [
                el
                for el in valid_elements
                if _element_matches_candidate(el, cand, case_insensitive_exact=True)
            ]
    else:
        exact_cand = {**cand, "exact": True}
        matches = [
            el
            for el in valid_elements
            if _element_matches_candidate(el, exact_cand, case_insensitive_exact=True)
        ]
        if not matches:
            matches = [el for el in valid_elements if _element_matches_candidate(el, cand)]

    if ref.index is not None:
        return [matches[ref.index]] if 0 <= ref.index < len(matches) else []
    return matches


def _build_semantic_target_dict(
    matched_el: PerceivedElement,
    all_elements: Sequence[PerceivedElement],
) -> Optional[dict[str, Any]]:
    """Convert an observed DOM/AX element into a stable semantic ElementReference dict."""
    # Prefer explicit placeholder when display name merely fell back to placeholder
    placeholder_only_name = (
        matched_el.placeholder
        and not matched_el.label
        and not matched_el.text
        and matched_el.name == matched_el.placeholder
    )
    fallback_attr_name = (
        str(matched_el.attributes.get("title") or "").strip()
        or str(matched_el.attributes.get("column") or "").strip()
        or None
    )

    if placeholder_only_name:
        candidate: dict[str, Any] = {"placeholder": matched_el.placeholder}
    elif matched_el.role and (matched_el.name or matched_el.text or fallback_attr_name):
        candidate = {
            "role": matched_el.role,
            "name": matched_el.name or matched_el.text or fallback_attr_name,
        }
    elif matched_el.label:
        candidate = {"label": matched_el.label}
    elif matched_el.placeholder:
        candidate = {"placeholder": matched_el.placeholder}
    elif matched_el.text or fallback_attr_name:
        candidate = {"text": matched_el.text or fallback_attr_name}
    elif matched_el.role:
        candidate = {"role": matched_el.role}
    else:
        return None

    matches = [el for el in all_elements if _element_matches_candidate(el, candidate)]
    if len(matches) > 1 and matched_el.context_hint:
        with_container = {**candidate, "container_text": matched_el.context_hint}
        c_matches = [el for el in all_elements if _element_matches_candidate(el, with_container)]
        if matched_el in c_matches and len(c_matches) < len(matches):
            candidate = with_container
            matches = c_matches

    if len(matches) > 1:
        with_exact = {**candidate, "exact": True}
        e_matches = [el for el in all_elements if _element_matches_candidate(el, with_exact)]
        if matched_el in e_matches and len(e_matches) < len(matches):
            candidate = with_exact
            matches = e_matches

    if len(matches) > 1 and matched_el in matches:
        candidate["index"] = matches.index(matched_el)

    # Guarantee ElementReference schema validity before persisting
    validated = ElementReference.model_validate(candidate)
    return validated.model_dump(exclude_none=True, exclude_defaults=True)


def _canonicalize_target(
    raw_target: Union[str, dict[str, Any]],
    observation: Optional[PageObservation],
) -> tuple[Optional[Union[str, dict[str, Any]]], Optional[dict[str, float]], bool]:
    """Return ``(semantic_target, fallback_coordinates, is_cacheable)``."""
    try:
        ref = ElementReference.from_input(raw_target)
    except Exception:
        # Check if raw_target matches an unverified visual hint ref_id
        if observation is not None and isinstance(raw_target, str):
            vis = next(
                (
                    el
                    for el in observation.interactive_elements
                    if el.ref_id == raw_target.strip() and el.source == "vision_unverified"
                ),
                None,
            )
            if vis and vis.approximate_position:
                pos = vis.approximate_position
                coords = {
                    "x": float(pos.get("center_x", pos.get("x", 0.0))),
                    "y": float(pos.get("center_y", pos.get("y", 0.0))),
                }
                return None, coords, True
        return None, None, False

    if ref.ref_id is None:
        return ref.model_dump(exclude_none=True, exclude_defaults=True), None, True

    if observation is None:
        return None, None, False

    matched_el = next(
        (el for el in observation.interactive_elements if el.ref_id == ref.ref_id),
        None,
    )
    if matched_el is None:
        return None, None, False

    if matched_el.source == "vision_unverified":
        if matched_el.approximate_position:
            pos = matched_el.approximate_position
            coords = {
                "x": float(pos.get("center_x", pos.get("x", 0.0))),
                "y": float(pos.get("center_y", pos.get("y", 0.0))),
            }
            return None, coords, True
        return None, None, False

    semantic = _build_semantic_target_dict(matched_el, observation.interactive_elements)
    if semantic is None:
        return None, None, False
    return semantic, None, True


def canonicalize_action_for_replay(
    planned: PlannedAction,
    observation: Optional[PageObservation],
    outcome: Optional[Any] = None,
) -> tuple[Optional[dict[str, Any]], bool]:
    """Convert a verified action into a self-contained Playwright step dict.

    Returns ``(step_dict_or_none, cacheable)``.
    ``cacheable=False`` indicates an interactive ``ASK_USER`` prompt occurred
    so the flow cannot be replayed unattended.
    """
    if planned.action in _NON_RECORDABLE_ACTIONS:
        return None, True

    if planned.action == ActionName.ASK_USER:
        return None, False

    params = dict(planned.parameters)
    if planned.action == ActionName.FILL and params.get("credential_field") in {"email", "password"}:
        params.pop("value", None)

    if "target" in params and params["target"] is not None:
        semantic_target, coords, target_ok = _canonicalize_target(params["target"], observation)
        if not target_ok:
            return None, False
        if semantic_target is not None:
            params["target"] = semantic_target
        elif coords is not None and planned.action == ActionName.CLICK:
            params.pop("target", None)
            params["coordinates"] = coords
        else:
            return None, False

    step_dict = {
        "action": planned.action.value,
        "parameters": params,
        "reason": planned.reason,
        "expected_result": planned.expected_result,
    }

    # Validate final replay step against PlannedAction schema before storing
    try:
        PlannedAction.model_validate(step_dict)
    except Exception:
        return None, False

    return step_dict, True


def serialize_playwright_steps(steps: Sequence[dict[str, Any]]) -> str:
    """Serialize recorded Playwright action steps to compact JSON for spreadsheet storage."""
    return json.dumps(list(steps), ensure_ascii=False, separators=(",", ":"))


def parse_playwright_steps_json(raw: Optional[str]) -> Optional[list[dict[str, Any]]]:
    """Parse and schema-validate Playwright JSON steps stored in a spreadsheet cell."""
    cleaned = (raw or "").strip()
    if not cleaned:
        return None
    try:
        parsed = json.loads(cleaned)
    except Exception:
        return None

    if isinstance(parsed, dict) and isinstance(parsed.get("steps"), list):
        items = parsed["steps"]
    elif isinstance(parsed, list):
        items = parsed
    else:
        return None

    if not items:
        return None

    validated: list[dict[str, Any]] = []
    for item in items:
        if not isinstance(item, dict):
            return None
        try:
            action = PlannedAction.model_validate(item)
        except Exception:
            return None
        if action.action == ActionName.ASK_USER:
            return None
        validated.append(
            {
                "action": action.action.value,
                "parameters": dict(action.parameters),
                "reason": action.reason,
                "expected_result": action.expected_result,
            }
        )

    return validated or None
