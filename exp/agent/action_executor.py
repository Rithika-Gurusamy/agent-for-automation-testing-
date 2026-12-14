"""Controlled Action Executor bridging validated PlannedActions to BrowserController.

Enforces ActionRegistry validation and independent safety confirmations before
invoking BrowserController methods. Never executes model-generated code and
never leaks passwords in logs or outcomes.
"""

from __future__ import annotations

import inspect
import logging
from typing import Any, Awaitable, Callable, Optional, Union

from pydantic import BaseModel, ConfigDict

from agent.action_registry import (
    ActionName,
    ActionRegistry,
    AskUserParams,
    ClickParams,
    FillParams,
    FinishParams,
    NavigateParams,
    PlannedAction,
    PressParams,
    ScreenshotParams,
    ScrollParams,
    SelectParams,
    TargetParams,
    VerifyParams,
    WaitParams,
)
from agent.agent_memory import AgentMemory
from agent.replay import match_elements_in_observation
from browser.browser_actions import ElementReference
from browser.browser_controller import BrowserController
from browser.browser_state import (
    AmbiguousElementError,
    BrowserError,
    ConfirmationRequiredError,
    ElementNotFoundError,
    UnauthorizedNavigationError,
)
from core.config import configure_logging, redact_secrets
from perception.page_perception import PageObservation, PerceivedElement


class SafetyConfirmationRequest(BaseModel):
    """Prompt payload presented to a human before a destructive/sensitive action."""

    model_config = ConfigDict(extra="forbid")

    action: str
    category: str
    reason: str
    url: str
    parameters: dict[str, Any]


ConfirmationCallback = Callable[[SafetyConfirmationRequest], Union[bool, Awaitable[bool]]]


class ActionExecutionOutcome(BaseModel):
    """Structured result of executing one PlannedAction."""

    model_config = ConfigDict(extra="forbid")

    success: bool
    action: ActionName
    executed_message: str = ""
    error: Optional[str] = None
    error_type: Optional[str] = None
    before_url: str = ""
    after_url: str = ""
    screenshot_captured: bool = False
    is_secret_input: bool = False
    confirmation_rejected: bool = False
    needs_user_input: bool = False
    user_question: Optional[str] = None
    is_finish: bool = False
    finish_summary: Optional[str] = None
    finish_outcome: Optional[str] = None
    resolved_target_ref: Optional[ElementReference] = None


def _resolve_target_reference(
    raw_target: Union[str, dict[str, Any]],
    observation: PageObservation,
) -> tuple[Optional[ElementReference], Optional[PerceivedElement]]:
    """Map an action target to a verified ElementReference or an unverified visual hint."""
    if isinstance(raw_target, str):
        cleaned = raw_target.strip()
        if cleaned in observation.element_references:
            matched_el = next(
                (el for el in observation.interactive_elements if el.ref_id == cleaned), None
            )
            return observation.element_references[cleaned], matched_el

        matched_visual = next(
            (
                el
                for el in observation.interactive_elements
                if el.ref_id == cleaned and el.source == "vision_unverified"
            ),
            None,
        )
        if matched_visual is not None:
            return None, matched_visual

    ref = ElementReference.from_input(raw_target)
    if ref.ref_id and ref.ref_id in observation.element_references:
        matched_el = next(
            (el for el in observation.interactive_elements if el.ref_id == ref.ref_id), None
        )
        return observation.element_references[ref.ref_id], matched_el
    return ref, None


class ActionExecutor:
    """Validates, authorizes, and executes controlled actions on BrowserController."""

    def __init__(
        self,
        browser: BrowserController,
        *,
        confirmation_callback: Optional[ConfirmationCallback] = None,
        secrets: Optional[list[str]] = None,
        logger: Optional[logging.Logger] = None,
    ) -> None:
        self._browser = browser
        self._confirmation_callback = confirmation_callback
        self._secrets = [s for s in (secrets or ()) if s]
        self._logger = logger or configure_logging()

    async def _call_with_observation_fallback(
        self,
        ref: ElementReference,
        observation: PageObservation,
        action_fn: Callable[[ElementReference], Awaitable[Any]],
    ) -> tuple[Any, ElementReference, Optional[PerceivedElement]]:
        """Execute a browser action, falling back to live PageObservation DOM matching if Playwright ARIA locators miss."""
        is_nameless_indexed = (
            ref.ref_id is None
            and ref.index is not None
            and not any((ref.name, ref.label, ref.placeholder, ref.text))
        )
        if is_nameless_indexed:
            obs_matches = match_elements_in_observation(ref, observation)
            if len(obs_matches) == 1:
                matched_el = obs_matches[0]
                obs_ref = observation.element_references[matched_el.ref_id]
                res = await action_fn(obs_ref)
                return res, obs_ref, matched_el

        try:
            res = await action_fn(ref)
            return res, ref, None
        except ElementNotFoundError as exc:
            if ref.ref_id is not None:
                raise
            obs_matches = match_elements_in_observation(ref, observation)
            if len(obs_matches) == 1:
                matched_el = obs_matches[0]
                obs_ref = observation.element_references[matched_el.ref_id]
                res = await action_fn(obs_ref)
                return res, obs_ref, matched_el
            if len(obs_matches) > 1:
                raise AmbiguousElementError(
                    f"Ambiguous target {ref.describe()}: matched {len(obs_matches)} observed elements.",
                    candidates=[{"ref_id": m.ref_id, "description": m.description} for m in obs_matches],
                ) from exc
            raise

    async def execute(
        self,
        planned: PlannedAction,
        observation: PageObservation,
        memory: AgentMemory,
    ) -> ActionExecutionOutcome:
        """Validate, check safety policies, and execute one PlannedAction."""
        before_url = observation.current_url

        # 1. Strict schema validation of action parameters
        try:
            params = ActionRegistry.validate_parameters(planned)
        except Exception as exc:
            return ActionExecutionOutcome(
                success=False,
                action=planned.action,
                error=f"Invalid parameters for {planned.action.value}: {exc}",
                error_type="ActionValidationError",
                before_url=before_url,
                after_url=before_url,
            )

        # 2. Independent Python-side safety & scope enforcement
        safety = ActionRegistry.assess_safety(
            planned,
            observation=observation,
            navigation_policy=self._browser.navigation_policy,
        )
        if safety.blocked_out_of_scope:
            return ActionExecutionOutcome(
                success=False,
                action=planned.action,
                error=safety.reason,
                error_type=UnauthorizedNavigationError.__name__,
                before_url=before_url,
                after_url=before_url,
            )

        if safety.requires_confirmation:
            approved = False
            if self._confirmation_callback is not None:
                req = SafetyConfirmationRequest(
                    action=planned.action.value,
                    category=safety.category or "confirmation_required",
                    reason=safety.reason,
                    url=before_url,
                    parameters=planned.parameters,
                )
                try:
                    res = self._confirmation_callback(req)
                    approved = bool(await res if inspect.isawaitable(res) else res)
                except Exception as exc:
                    self._logger.warning("Confirmation callback raised error: %s", exc)
                    approved = False

            if not approved:
                return ActionExecutionOutcome(
                    success=False,
                    action=planned.action,
                    error=safety.reason + " User did not confirm execution.",
                    error_type=ConfirmationRequiredError.__name__,
                    before_url=before_url,
                    after_url=before_url,
                    confirmation_rejected=True,
                )

        # 3. Non-browser meta-actions
        if planned.action == ActionName.FINISH:
            assert isinstance(params, FinishParams)
            return ActionExecutionOutcome(
                success=True,
                action=planned.action,
                executed_message=params.summary,
                before_url=before_url,
                after_url=before_url,
                is_finish=True,
                finish_summary=params.summary,
                finish_outcome=params.outcome,
            )

        if planned.action == ActionName.ASK_USER:
            assert isinstance(params, AskUserParams)
            return ActionExecutionOutcome(
                success=True,
                action=planned.action,
                executed_message=params.question,
                before_url=before_url,
                after_url=before_url,
                needs_user_input=True,
                user_question=params.question,
            )

        if planned.action == ActionName.VERIFY:
            assert isinstance(params, VerifyParams)
            return ActionExecutionOutcome(
                success=True,
                action=planned.action,
                executed_message=f"Verifying assertion: {params.assertion}",
                before_url=before_url,
                after_url=before_url,
            )

        # 4. Controlled BrowserController execution
        resolved_ref: Optional[ElementReference] = None
        try:
            if planned.action == ActionName.NAVIGATE:
                assert isinstance(params, NavigateParams)
                res = await self._browser.navigate(params.url)
                msg = res.message

            elif planned.action == ActionName.CLICK:
                assert isinstance(params, ClickParams)
                if params.target is not None:
                    resolved_ref, visual_el = _resolve_target_reference(params.target, observation)
                    if resolved_ref is not None:
                        res, resolved_ref, _ = await self._call_with_observation_fallback(
                            resolved_ref, observation, self._browser.click
                        )
                        msg = res.message
                    elif visual_el is not None and visual_el.approximate_position is not None:
                        pos = visual_el.approximate_position
                        cx = pos.get("center_x", pos.get("x", 0.0))
                        cy = pos.get("center_y", pos.get("y", 0.0))
                        res = await self._browser.click_coordinates(
                            cx, cy, description=visual_el.label if hasattr(visual_el, "label") else (visual_el.name or "visual hint")
                        )
                        msg = res.message
                    else:
                        return ActionExecutionOutcome(
                            success=False,
                            action=planned.action,
                            error=f"Visual hint {params.target!r} lacks coordinates and semantic locator.",
                            error_type="ElementNotFoundError",
                            before_url=before_url,
                            after_url=before_url,
                        )
                else:
                    assert params.coordinates is not None
                    res = await self._browser.click_coordinates(
                        params.coordinates["x"],
                        params.coordinates["y"],
                        description=planned.reason,
                    )
                    msg = res.message

            elif planned.action == ActionName.FILL:
                assert isinstance(params, FillParams)
                resolved_ref, matched_el = _resolve_target_reference(params.target, observation)
                if resolved_ref is None:
                    return ActionExecutionOutcome(
                        success=False,
                        action=planned.action,
                        error=f"FILL requires a verified DOM/semantic target, got unverified {params.target!r}.",
                        error_type="ElementNotFoundError",
                        before_url=before_url,
                        after_url=before_url,
                    )
                is_pw_field = bool(
                    params.credential_field == "password"
                    or (
                        matched_el is not None
                        and (
                            matched_el.attributes.get("input_type") == "password"
                            or "password" in " ".join(p for p in (matched_el.name, matched_el.label) if p).lower()
                        )
                    )
                )
                if params.credential_field is not None:
                    cred_field = params.credential_field
                    res, resolved_ref, matched_obs_el = await self._call_with_observation_fallback(
                        resolved_ref,
                        observation,
                        lambda r: self._browser.fill_configured_credential(r, cred_field),
                    )
                else:
                    assert params.value is not None
                    fill_val = params.value
                    res, resolved_ref, matched_obs_el = await self._call_with_observation_fallback(
                        resolved_ref,
                        observation,
                        lambda r: self._browser.fill(r, fill_val, is_secret=is_pw_field),
                    )
                if matched_obs_el is not None and not is_pw_field:
                    is_pw_field = bool(
                        matched_obs_el.attributes.get("input_type") == "password"
                        or "password"
                        in " ".join(p for p in (matched_obs_el.name, matched_obs_el.label) if p).lower()
                    )
                msg = res.message
                after_url = await self._browser.get_current_url()
                return ActionExecutionOutcome(
                    success=True,
                    action=planned.action,
                    executed_message=redact_secrets(msg, self._secrets),
                    before_url=before_url,
                    after_url=after_url,
                    is_secret_input=is_pw_field,
                    resolved_target_ref=resolved_ref,
                )

            elif planned.action == ActionName.SELECT:
                assert isinstance(params, SelectParams)
                resolved_ref, _ = _resolve_target_reference(params.target, observation)
                if resolved_ref is None:
                    return ActionExecutionOutcome(
                        success=False,
                        action=planned.action,
                        error=f"SELECT requires a verified DOM/semantic target, got {params.target!r}.",
                        error_type="ElementNotFoundError",
                        before_url=before_url,
                        after_url=before_url,
                    )
                sel_val = params.value
                res, resolved_ref, _ = await self._call_with_observation_fallback(
                    resolved_ref,
                    observation,
                    lambda r: self._browser.select_option(r, sel_val),
                )
                msg = res.message

            elif planned.action == ActionName.CHECK:
                assert isinstance(params, TargetParams)
                resolved_ref, _ = _resolve_target_reference(params.target, observation)
                if resolved_ref is None:
                    return ActionExecutionOutcome(
                        success=False,
                        action=planned.action,
                        error=f"CHECK requires a verified DOM/semantic target, got {params.target!r}.",
                        error_type="ElementNotFoundError",
                        before_url=before_url,
                        after_url=before_url,
                    )
                res, resolved_ref, _ = await self._call_with_observation_fallback(
                    resolved_ref, observation, self._browser.check
                )
                msg = res.message

            elif planned.action == ActionName.UNCHECK:
                assert isinstance(params, TargetParams)
                resolved_ref, _ = _resolve_target_reference(params.target, observation)
                if resolved_ref is None:
                    return ActionExecutionOutcome(
                        success=False,
                        action=planned.action,
                        error=f"UNCHECK requires a verified DOM/semantic target, got {params.target!r}.",
                        error_type="ElementNotFoundError",
                        before_url=before_url,
                        after_url=before_url,
                    )
                res, resolved_ref, _ = await self._call_with_observation_fallback(
                    resolved_ref, observation, self._browser.uncheck
                )
                msg = res.message

            elif planned.action == ActionName.PRESS:
                assert isinstance(params, PressParams)
                if params.target is not None:
                    resolved_ref, _ = _resolve_target_reference(params.target, observation)
                press_key = params.key
                if resolved_ref is not None:
                    res, resolved_ref, _ = await self._call_with_observation_fallback(
                        resolved_ref,
                        observation,
                        lambda r: self._browser.press(r, press_key),
                    )
                else:
                    res = await self._browser.press(None, press_key)
                msg = res.message

            elif planned.action == ActionName.SCROLL:
                assert isinstance(params, ScrollParams)
                res = await self._browser.scroll(params.direction)
                msg = res.message

            elif planned.action == ActionName.WAIT:
                assert isinstance(params, WaitParams)
                res = await self._browser.wait(params.seconds)
                msg = res.message

            elif planned.action == ActionName.SCREENSHOT:
                assert isinstance(params, ScreenshotParams)
                shot = await self._browser.take_screenshot(full_page=params.full_page)
                after_url = await self._browser.get_current_url()
                return ActionExecutionOutcome(
                    success=True,
                    action=planned.action,
                    executed_message=f"Captured screenshot ({len(shot)} bytes).",
                    before_url=before_url,
                    after_url=after_url,
                    screenshot_captured=True,
                )

            elif planned.action == ActionName.GO_BACK:
                res = await self._browser.go_back()
                msg = res.message

            elif planned.action == ActionName.RELOAD:
                res = await self._browser.reload()
                msg = res.message

            else:
                return ActionExecutionOutcome(
                    success=False,
                    action=planned.action,
                    error=f"Unsupported action {planned.action.value}",
                    error_type="ActionValidationError",
                    before_url=before_url,
                    after_url=before_url,
                )

            after_url = await self._browser.get_current_url()
            return ActionExecutionOutcome(
                success=True,
                action=planned.action,
                executed_message=redact_secrets(msg, self._secrets),
                before_url=before_url,
                after_url=after_url,
                resolved_target_ref=resolved_ref,
            )

        except BrowserError as exc:
            safe_err = redact_secrets(str(exc), self._secrets)
            try:
                current_url = await self._browser.get_current_url()
            except Exception:
                current_url = before_url
            return ActionExecutionOutcome(
                success=False,
                action=planned.action,
                error=safe_err,
                error_type=type(exc).__name__,
                before_url=before_url,
                after_url=current_url,
                resolved_target_ref=resolved_ref,
            )
