"""Controlled Action Registry and mandatory destructive-action safety checks.

Defines every action the autonomous LLM planner is allowed to request,
strictly validates parameters via Pydantic, and enforces human confirmation
for destructive, irreversible, financial, or external actions regardless of
model flags.
"""

from __future__ import annotations

import re
from enum import Enum
from typing import Any, Literal, Optional, Type, Union

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from browser.browser_actions import ElementReference, ScrollDirection
from browser.browser_state import NavigationPolicy
from perception.page_perception import PageObservation


class ActionName(str, Enum):
    """Controlled action names supported by the autonomous agent."""

    NAVIGATE = "NAVIGATE"
    CLICK = "CLICK"
    FILL = "FILL"
    SELECT = "SELECT"
    CHECK = "CHECK"
    UNCHECK = "UNCHECK"
    PRESS = "PRESS"
    SCROLL = "SCROLL"
    WAIT = "WAIT"
    SCREENSHOT = "SCREENSHOT"
    GO_BACK = "GO_BACK"
    RELOAD = "RELOAD"
    VERIFY = "VERIFY"
    ASK_USER = "ASK_USER"
    FINISH = "FINISH"


# ---------------------------------------------------------------------------
# Strongly-typed parameter schemas per controlled action
# ---------------------------------------------------------------------------


class NavigateParams(BaseModel):
    model_config = ConfigDict(extra="forbid")
    url: str = Field(min_length=1)


class TargetParams(BaseModel):
    model_config = ConfigDict(extra="forbid")
    target: Union[str, dict[str, Any]]

    def to_element_reference(self) -> ElementReference:
        return ElementReference.from_input(self.target)


class ClickParams(BaseModel):
    model_config = ConfigDict(extra="forbid")
    target: Optional[Union[str, dict[str, Any]]] = None
    coordinates: Optional[dict[str, float]] = None

    @model_validator(mode="after")
    def _validate_target_or_coords(self) -> "ClickParams":
        if self.target is None and self.coordinates is None:
            raise ValueError("CLICK requires 'target' (preferred) or visual 'coordinates'.")
        if self.coordinates is not None:
            if "x" not in self.coordinates or "y" not in self.coordinates:
                raise ValueError("CLICK coordinates must contain 'x' and 'y'.")
        return self


class FillParams(BaseModel):
    model_config = ConfigDict(extra="forbid")
    target: Union[str, dict[str, Any]]
    value: Optional[str] = None
    credential_field: Optional[Literal["email", "password"]] = None

    @model_validator(mode="after")
    def _validate_value_or_credential(self) -> "FillParams":
        if self.value is None and self.credential_field is None:
            raise ValueError("FILL requires either 'value' or 'credential_field' ('email'|'password').")
        return self


class SelectParams(BaseModel):
    model_config = ConfigDict(extra="forbid")
    target: Union[str, dict[str, Any]]
    value: str = Field(min_length=1)


class PressParams(BaseModel):
    model_config = ConfigDict(extra="forbid")
    target: Optional[Union[str, dict[str, Any]]] = None
    key: str = Field(min_length=1)


class ScrollParams(BaseModel):
    model_config = ConfigDict(extra="forbid")
    direction: ScrollDirection

    @field_validator("direction", mode="before")
    @classmethod
    def _coerce(cls, v: Any) -> ScrollDirection:
        return ScrollDirection.coerce(v)


class WaitParams(BaseModel):
    model_config = ConfigDict(extra="forbid")
    seconds: float = Field(default=1.0, gt=0.0, le=30.0)


class ScreenshotParams(BaseModel):
    model_config = ConfigDict(extra="forbid")
    full_page: bool = False
    reason: Optional[str] = None


class EmptyParams(BaseModel):
    model_config = ConfigDict(extra="forbid")


class VerifyParams(BaseModel):
    model_config = ConfigDict(extra="forbid")
    assertion: str = Field(min_length=1)
    expected_text: Optional[str] = None
    expected_url_contains: Optional[str] = None


class AskUserParams(BaseModel):
    model_config = ConfigDict(extra="forbid")
    question: str = Field(min_length=1)


class FinishParams(BaseModel):
    model_config = ConfigDict(extra="forbid")
    summary: str = Field(min_length=1)
    outcome: Literal["success", "partial", "blocked"] = "success"


class PlannedAction(BaseModel):
    """Structured single-step action returned by the LLM reasoning model."""

    model_config = ConfigDict(extra="forbid")

    action: ActionName
    parameters: dict[str, Any] = Field(default_factory=dict)
    reason: str = Field(min_length=1)
    expected_result: str = Field(min_length=1)
    plan_update: Optional[list[str]] = None
    remaining_objectives: Optional[list[str]] = None
    discoveries: Optional[list[str]] = None
    requires_confirmation: bool = False

    @model_validator(mode="before")
    @classmethod
    def _default_finish_metadata(cls, data: Any) -> Any:
        if isinstance(data, dict):
            raw_action = str(data.get("action") or "").strip().upper()
            if raw_action == ActionName.FINISH.value:
                params = data.get("parameters") or {}
                summary = params.get("summary") if isinstance(params, dict) else None
                if not data.get("reason") and isinstance(summary, str) and summary.strip():
                    data = {**data, "reason": summary.strip()}
                if not data.get("expected_result"):
                    data = {**data, "expected_result": "Task completed."}
        return data

    @field_validator("action", mode="before")
    @classmethod
    def _normalize_action(cls, value: Any) -> Any:
        if isinstance(value, ActionName):
            return value
        if isinstance(value, str):
            return value.strip().upper()
        return value


class SafetyAssessment(BaseModel):
    """Result of independent Python-side safety evaluation for an action."""

    model_config = ConfigDict(extra="forbid")

    requires_confirmation: bool = False
    blocked_out_of_scope: bool = False
    category: Optional[str] = None
    reason: str = ""


_PARAM_MODEL_MAP: dict[ActionName, Type[BaseModel]] = {
    ActionName.NAVIGATE: NavigateParams,
    ActionName.CLICK: ClickParams,
    ActionName.FILL: FillParams,
    ActionName.SELECT: SelectParams,
    ActionName.CHECK: TargetParams,
    ActionName.UNCHECK: TargetParams,
    ActionName.PRESS: PressParams,
    ActionName.SCROLL: ScrollParams,
    ActionName.WAIT: WaitParams,
    ActionName.SCREENSHOT: ScreenshotParams,
    ActionName.GO_BACK: EmptyParams,
    ActionName.RELOAD: EmptyParams,
    ActionName.VERIFY: VerifyParams,
    ActionName.ASK_USER: AskUserParams,
    ActionName.FINISH: FinishParams,
}

_SAFETY_RULES: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "destructive_deletion",
        re.compile(
            r"\b(delete|remove|destroy|purge|erase|drop|truncate|wipe|trash|permanently\s+delete)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "irreversible_change",
        re.compile(
            r"\b(irreversible|deactivate\s+account|close\s+account|terminate|revoke|reset\s+all|cancel\s+subscription)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "financial_transaction",
        re.compile(
            r"\b(pay\s+now|checkout|purchase|place\s+order|submit\s+payment|charge\s+card|wire\s+transfer|refund|billing\s+charge)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "external_communication",
        re.compile(
            r"\b(send\s+email|send\s+message|publish\s+publicly|broadcast|post\s+tweet|invite\s+all)\b",
            re.IGNORECASE,
        ),
    ),
)


class ActionRegistry:
    """Validates LLM-planned actions and enforces safety policies."""

    @staticmethod
    def supported_actions() -> list[str]:
        return [a.value for a in ActionName]

    @staticmethod
    def describe_for_prompt() -> str:
        """Return concise schema guidance for all 15 controlled actions."""
        return (
            "Supported Actions (choose EXACTLY ONE per step, return JSON):\n"
            "- NAVIGATE: {url: str}\n"
            "- CLICK: {target: str | {ref_id?, role?, name?, label?, text?, container_text?, index?}, coordinates?: {x, y}}\n"
            "- FILL: {target: str | {...}, value?: str, credential_field?: 'email'|'password'}\n"
            "- SELECT: {target: str | {...}, value: str}\n"
            "- CHECK: {target: str | {...}}\n"
            "- UNCHECK: {target: str | {...}}\n"
            "- PRESS: {key: str, target?: str | {...}}\n"
            "- SCROLL: {direction: 'up'|'down'|'left'|'right'|'top'|'bottom'}\n"
            "- WAIT: {seconds: float (0 < seconds <= 30)}\n"
            "- SCREENSHOT: {full_page?: bool, reason?: str}\n"
            "- GO_BACK: {}\n"
            "- RELOAD: {}\n"
            "- VERIFY: {assertion: str, expected_text?: str, expected_url_contains?: str}\n"
            "- ASK_USER: {question: str}\n"
            "- FINISH: {summary: str, outcome: 'success'|'partial'|'blocked'}\n"
        )

    @staticmethod
    def validate_parameters(planned: PlannedAction) -> BaseModel:
        """Validate ``planned.parameters`` against the action's strict Pydantic schema."""
        model_cls = _PARAM_MODEL_MAP[planned.action]
        return model_cls.model_validate(planned.parameters)

    @staticmethod
    def assess_safety(
        planned: PlannedAction,
        observation: Optional[PageObservation] = None,
        navigation_policy: Optional[NavigationPolicy] = None,
    ) -> SafetyAssessment:
        """Independently check if an action requires human confirmation or is out of scope."""
        # 1. Scope check for NAVIGATE
        if planned.action == ActionName.NAVIGATE and navigation_policy is not None:
            url = str(planned.parameters.get("url") or "").strip()
            if navigation_policy.has_restrictions and not navigation_policy.is_url_allowed(url):
                return SafetyAssessment(
                    requires_confirmation=True,
                    blocked_out_of_scope=True,
                    category="out_of_scope_navigation",
                    reason=f"Navigation target '{url}' is outside authorized scope.",
                )

        # 2. Only evaluate action execution risks on mutating actions (never block VERIFY/FINISH/ASK_USER/WAIT/SCROLL)
        if planned.action in {
            ActionName.VERIFY,
            ActionName.FINISH,
            ActionName.ASK_USER,
            ActionName.WAIT,
            ActionName.SCROLL,
            ActionName.SCREENSHOT,
            ActionName.GO_BACK,
            ActionName.RELOAD,
        }:
            return SafetyAssessment(requires_confirmation=False)

        # Gather target element text/label/context from observation if ref_id is used
        text_fragments: list[str] = [planned.reason, planned.expected_result]
        target = planned.parameters.get("target")
        if isinstance(target, str):
            text_fragments.append(target)
            if observation is not None:
                for el in observation.interactive_elements:
                    if el.ref_id == target:
                        text_fragments.extend(
                            p for p in (el.name, el.label, el.text, el.context_hint) if p
                        )
        elif isinstance(target, dict):
            for k in ("ref_id", "name", "label", "text", "container_text"):
                val = target.get(k)
                if isinstance(val, str):
                    text_fragments.append(val)
                    if k == "ref_id" and observation is not None:
                        for el in observation.interactive_elements:
                            if el.ref_id == val:
                                text_fragments.extend(
                                    p for p in (el.name, el.label, el.text, el.context_hint) if p
                                )

        combined = " ".join(text_fragments)
        for category, pattern in _SAFETY_RULES:
            match = pattern.search(combined)
            if match:
                return SafetyAssessment(
                    requires_confirmation=True,
                    category=category,
                    reason=(
                        f"Action '{planned.action.value}' matched safety policy '{category}' "
                        f"(trigger: {match.group(0)!r}). Human confirmation is required."
                    ),
                )

        if planned.requires_confirmation:
            return SafetyAssessment(
                requires_confirmation=True,
                category="model_flagged",
                reason="Planner flagged this action as requiring human confirmation.",
            )

        return SafetyAssessment(requires_confirmation=False)
