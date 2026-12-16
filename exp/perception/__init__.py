"""Module 3: Webpage Perception Engine (DOM, Accessibility, and Visual fallback)."""

from perception.accessibility_inspector import (
    AccessibilityInspectionResult,
    AccessibilityInspector,
    AccessibilityNode,
    parse_aria_snapshot,
)
from perception.dom_inspector import DOMInspectionResult, DOMInspector, compute_dom_fingerprint
from perception.page_perception import (
    PageObservation,
    PagePerceptionEngine,
    PerceivedElement,
    PerceptionConfidence,
)
from perception.visual_perception import (
    VisualElementHint,
    VisualPerception,
    VisualPerceptionResult,
)

__all__ = [
    "AccessibilityInspectionResult",
    "AccessibilityInspector",
    "AccessibilityNode",
    "DOMInspectionResult",
    "DOMInspector",
    "PageObservation",
    "PagePerceptionEngine",
    "PerceivedElement",
    "PerceptionConfidence",
    "VisualElementHint",
    "VisualPerception",
    "VisualPerceptionResult",
    "compute_dom_fingerprint",
    "parse_aria_snapshot",
]
