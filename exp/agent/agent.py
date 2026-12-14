"""Core Autonomous AI Browser Agent implementing OBSERVE -> REASON -> ACT -> VERIFY.

Coordinates perception, incremental planning, controlled execution, verification,
bounded recovery, session memory, reusable automatic login, and safety checks.
"""

from __future__ import annotations

import asyncio
import inspect
import logging
from datetime import datetime, timezone
from typing import Any, Awaitable, Callable, Literal, Optional, Sequence, Union

from pydantic import BaseModel, ConfigDict, Field

from agent.action_executor import (
    ActionExecutionOutcome,
    ActionExecutor,
    ConfirmationCallback,
)
from agent.action_registry import ActionName, PlannedAction
from agent.agent_memory import AgentMemory
from browser.browser_controller import BrowserController
from core.config import AppConfig, configure_logging, redact_secrets
from core.llm_client import LLMClient
from perception.page_perception import PageObservation, PagePerceptionEngine, PerceivedElement
from agent.planner import AgentPlanner, PlannerError
from agent.recovery import RecoveryManager
from agent.replay import canonicalize_action_for_replay
from agent.verification import ActionVerifier, VerificationResult

UserInputCallback = Callable[[str], Union[str, Awaitable[str]]]


class AgentEvent(BaseModel):
    """Progress event emitted by AutonomousAgent for terminal reporting."""

    model_config = ConfigDict(extra="forbid")

    event_type: str
    step_number: int = 0
    message: str
    details: dict[str, Any] = Field(default_factory=dict)
    timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


AgentEventCallback = Callable[[AgentEvent], Union[None, Awaitable[None]]]


class AgentRunResult(BaseModel):
    """Final structured outcome of an autonomous agent run."""

    model_config = ConfigDict(extra="forbid")

    status: Literal[
        "completed",
        "partial",
        "blocked",
        "needs_user_input",
        "max_steps_reached",
        "failed",
    ]
    objective: str
    summary: str
    final_url: str = ""
    steps_executed: int = 0
    memory: AgentMemory
    last_observation: Optional[PageObservation] = None
    error: Optional[str] = None


def detect_login_form(
    observation: PageObservation,
) -> Optional[tuple[Optional[PerceivedElement], PerceivedElement, Optional[PerceivedElement]]]:
    """Identify (username/email field, password field, submit button) if a login form is visible."""
    password_field: Optional[PerceivedElement] = None
    for el in observation.interactive_elements:
        input_type = str(el.attributes.get("input_type") or "").lower()
        name_text = " ".join(
            p for p in (el.name, el.label, el.placeholder) if p
        ).lower()
        if input_type == "password" or (el.category == "text_field" and "password" in name_text):
            password_field = el
            break

    if password_field is None:
        return None

    username_field: Optional[PerceivedElement] = None
    for el in observation.interactive_elements:
        if el.ref_id == password_field.ref_id:
            continue
        if el.category != "text_field":
            continue
        input_type = str(el.attributes.get("input_type") or "").lower()
        name_text = " ".join(
            p for p in (el.name, el.label, el.placeholder) if p
        ).lower()
        if input_type == "email" or any(
            kw in name_text for kw in ("email", "user", "login", "account")
        ):
            username_field = el
            break

    if username_field is None:
        # Fallback to first non-password text field on the login form
        username_field = next(
            (
                el
                for el in observation.interactive_elements
                if el.category == "text_field" and el.ref_id != password_field.ref_id
            ),
            None,
        )

    submit_button: Optional[PerceivedElement] = None
    for el in observation.interactive_elements:
        if el.category != "button":
            continue
        btn_text = " ".join(p for p in (el.name, el.text, el.label) if p).lower()
        if any(kw in btn_text for kw in ("sign in", "log in", "login", "submit", "continue")):
            submit_button = el
            break

    return username_field, password_field, submit_button


class AutonomousAgent:
    """Autonomous browser agent coordinating Modules 1, 2, 3, and 4."""

    def __init__(
        self,
        config: AppConfig,
        *,
        browser: Optional[BrowserController] = None,
        llm_client: Optional[LLMClient] = None,
        perception: Optional[PagePerceptionEngine] = None,
        planner: Optional[AgentPlanner] = None,
        verifier: Optional[ActionVerifier] = None,
        recovery_manager: Optional[RecoveryManager] = None,
        confirmation_callback: Optional[ConfirmationCallback] = None,
        user_input_callback: Optional[UserInputCallback] = None,
        event_callback: Optional[AgentEventCallback] = None,
        max_steps: int = 25,
        logger: Optional[logging.Logger] = None,
    ) -> None:
        self._config = config
        self._secrets = config.get_secret_values()
        self._logger = logger or configure_logging(config)
        self._owns_browser = browser is None
        self._owns_llm = llm_client is None

        self._browser = browser or BrowserController(config, logger=self._logger)
        self._llm = llm_client or LLMClient(config, logger=self._logger)
        self._perception = perception or PagePerceptionEngine(
            confidence_threshold=config.vision.confidence_threshold,
            logger=self._logger,
        )
        self._planner = planner or AgentPlanner(self._llm, logger=self._logger)
        self._executor = ActionExecutor(
            self._browser,
            confirmation_callback=confirmation_callback,
            secrets=self._secrets,
            logger=self._logger,
        )
        self._verifier = verifier or ActionVerifier()
        self._recovery = recovery_manager or RecoveryManager(
            max_vision_recovery_attempts=config.vision.max_recovery_attempts,
            logger=self._logger,
        )
        self._user_input_callback = user_input_callback
        self._event_callback = event_callback
        self._max_steps = max(1, max_steps)

    async def __aenter__(self) -> "AutonomousAgent":
        return self

    async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        await self.close()

    async def close(self) -> None:
        """Close owned browser and LLM client resources cleanly."""
        if self._owns_browser:
            await self._browser.close()
        if self._owns_llm:
            await self._llm.close()

    def _record_verified_step(
        self,
        memory: AgentMemory,
        *,
        step_number: int,
        planned: PlannedAction,
        before_obs: PageObservation,
        after_obs: PageObservation,
        verification: VerificationResult,
        outcome: ActionExecutionOutcome,
    ) -> None:
        safe_params = dict(planned.parameters)
        if outcome.is_secret_input and "value" in safe_params:
            safe_params["value"] = "***REDACTED***"
        memory.record_completed_step(
            step_number=step_number,
            action=planned.action.value,
            parameters=safe_params,
            reason=planned.reason,
            expected_result=planned.expected_result,
            verified=True,
            verification_summary=verification.observed_outcome,
            url_before=before_obs.current_url,
            url_after=after_obs.current_url,
            secrets=self._secrets,
        )
        replay_step, cacheable = canonicalize_action_for_replay(
            planned,
            before_obs,
            outcome,
        )
        memory.add_replay_step(replay_step, cacheable=cacheable)

    async def _ensure_started_on_initial_url(
        self,
        objective: str,
        memory: AgentMemory,
        *,
        start_url: Optional[str],
    ) -> Optional[AgentRunResult]:
        """Launch browser if needed and open initial target URL when at about:blank."""
        if not self._browser.is_running:
            await self._browser.launch()

        target_start = start_url or self._config.navforms.url
        current_url = await self._browser.get_current_url()
        if not current_url or current_url == "about:blank":
            if not target_start:
                if self._user_input_callback is None:
                    return AgentRunResult(
                        status="needs_user_input",
                        objective=objective,
                        summary="Target URL (NAVFORMS_URL) is missing. Please provide the website URL.",
                        final_url="",
                        steps_executed=0,
                        memory=memory,
                        error="No target URL configured and no interactive input available.",
                    )
                entered_url = self._user_input_callback(
                    "Target URL (NAVFORMS_URL) is not configured. Enter the website URL to open"
                )
                if inspect.isawaitable(entered_url):
                    entered_url = await entered_url
                target_start = str(entered_url).strip()
                if not target_start:
                    return AgentRunResult(
                        status="blocked",
                        objective=objective,
                        summary="No target URL provided; cannot proceed.",
                        final_url="",
                        steps_executed=0,
                        memory=memory,
                        error="Missing target URL.",
                    )
                self._browser.navigation_policy.add_authorized_url(target_start)

            await self._emit("navigate_start", f"Opening initial URL: {target_start}")
            await self._browser.navigate(target_start)
        return None

    async def _emit(
        self,
        event_type: str,
        message: str,
        *,
        step_number: int = 0,
        details: Optional[dict[str, Any]] = None,
    ) -> None:
        self._logger.info("[Step %d | %s] %s", step_number, event_type, message)
        if self._event_callback is not None:
            evt = AgentEvent(
                event_type=event_type,
                step_number=step_number,
                message=message,
                details=details or {},
            )
            res = self._event_callback(evt)
            if inspect.isawaitable(res):
                await res

    async def authenticate_if_required(
        self,
        memory: AgentMemory,
        *,
        step_offset: int = 0,
    ) -> tuple[bool, Optional[PageObservation], Optional[str]]:
        """Detect a login form via perception and perform verified protected login."""
        obs = await self._perception.observe(self._browser, instruction="Check authentication state")
        login_parts = detect_login_form(obs)
        if login_parts is None:
            return True, obs, None

        if not self._config.navforms.has_credentials():
            return (
                False,
                obs,
                "Website requires authentication, but NAVFORMS_EMAIL / NAVFORMS_PASSWORD are not configured.",
            )

        email_el, pw_el, submit_el = login_parts
        if email_el is None or submit_el is None:
            return (
                False,
                obs,
                "Detected password field, but could not identify complete login form controls.",
            )

        await self._emit(
            "auto_login",
            f"Detected login form at {obs.current_url}; entering protected credentials.",
            step_number=step_offset,
        )

        # Fill email and password via ActionExecutor + ActionVerifier (no raw password sent to LLM)
        login_actions = [
            PlannedAction(
                action=ActionName.FILL,
                parameters={"target": email_el.ref_id, "credential_field": "email"},
                reason="Enter configured login email.",
                expected_result="Email field populated.",
            ),
            PlannedAction(
                action=ActionName.FILL,
                parameters={"target": pw_el.ref_id, "credential_field": "password"},
                reason="Enter configured login password safely.",
                expected_result="Password field populated.",
            ),
            PlannedAction(
                action=ActionName.CLICK,
                parameters={"target": submit_el.ref_id},
                reason="Submit login form.",
                expected_result="Authenticate and navigate past login page.",
            ),
        ]

        current_obs = obs
        for idx, planned in enumerate(login_actions, start=1):
            step_num = step_offset + idx
            action_desc = (
                "Entering email."
                if planned.parameters.get("credential_field") == "email"
                else (
                    "Entering password."
                    if planned.parameters.get("credential_field") == "password"
                    else "Clicking Login."
                )
            )
            await self._emit(
                "action",
                action_desc,
                step_number=step_num,
                details={"action": planned.action.value},
            )
            dialogs_before = len((await self._browser.get_state()).recent_dialogs)
            outcome = await self._executor.execute(planned, current_obs, memory)
            if not outcome.success:
                memory.record_failure(
                    step_number=step_num,
                    action=planned.action.value,
                    parameters=planned.parameters,
                    error=outcome.error or "Login step failed",
                    url=current_obs.current_url,
                    secrets=self._secrets,
                )
                return False, current_obs, outcome.error

            after_obs = await self._perception.observe(
                self._browser, instruction="Verify login step result"
            )
            verification = await self._verifier.verify(
                planned,
                outcome,
                current_obs,
                after_obs,
                self._browser,
                dialogs_before_count=dialogs_before,
            )
            if not verification.passed:
                memory.record_failure(
                    step_number=step_num,
                    action=planned.action.value,
                    parameters=planned.parameters,
                    error=verification.observed_outcome,
                    url=current_obs.current_url,
                    secrets=self._secrets,
                )
                return False, after_obs, verification.observed_outcome

            self._record_verified_step(
                memory,
                step_number=step_num,
                planned=planned,
                before_obs=current_obs,
                after_obs=after_obs,
                verification=verification,
                outcome=outcome,
            )
            current_obs = after_obs

        # Verify login actually transitioned past the login form
        if detect_login_form(current_obs) is not None:
            return (
                False,
                current_obs,
                "Login form is still present after submission; authentication did not succeed.",
            )

        await self._emit(
            "verify_ok",
            f"Login successful; landed on {current_obs.current_url}",
            step_number=step_offset + len(login_actions),
            details={"url": current_obs.current_url},
        )
        memory.update_plan(discoveries=[f"Authenticated successfully; landed on {current_obs.current_url}"])
        return True, current_obs, None

    async def run(
        self,
        objective: str,
        *,
        start_url: Optional[str] = None,
        auto_login: bool = False,
        close_browser_on_exit: bool = False,
    ) -> AgentRunResult:
        """Execute an autonomous OBSERVE -> REASON -> ACT -> VERIFY loop for ``objective``."""
        if not objective or not objective.strip():
            raise ValueError("Objective must be a non-empty natural-language instruction.")

        # Never send raw configured secrets (even if pasted by user) into LLM prompts or memory
        objective = redact_secrets(objective.strip(), self._secrets)
        memory = AgentMemory(objective=objective)
        last_observation: Optional[PageObservation] = None
        last_feedback: Optional[str] = None
        step_counter = 0

        try:
            init_failure = await self._ensure_started_on_initial_url(
                objective, memory, start_url=start_url
            )
            if init_failure is not None:
                return init_failure

            if auto_login:
                logged_in, auth_obs, auth_err = await self.authenticate_if_required(memory, step_offset=0)
                last_observation = auth_obs
                step_counter = len(memory.completed_actions)
                if not logged_in:
                    return AgentRunResult(
                        status="blocked",
                        objective=objective,
                        summary=auth_err or "Automatic login failed.",
                        final_url=auth_obs.current_url if auth_obs else "",
                        steps_executed=step_counter,
                        memory=memory,
                        last_observation=auth_obs,
                        error=auth_err,
                    )

            for _ in range(self._max_steps):
                step_counter += 1

                # 1. OBSERVE
                obs = await self._perception.observe(self._browser, instruction=objective)
                last_observation = obs
                memory.record_observation(
                    step_number=step_counter,
                    observation_id=obs.observation_id,
                    url=obs.current_url,
                    title=obs.page_title,
                    fingerprint=obs.page_fingerprint,
                    summary=obs.visible_text[:200],
                )
                await self._emit(
                    "observe",
                    f"Observed {obs.current_url} ({len(obs.interactive_elements)} elements, confidence={obs.confidence_scores.overall_confidence:.2f})",
                    step_number=step_counter,
                    details={
                        "url": obs.current_url,
                        "is_sensitive_auth": detect_login_form(obs) is not None,
                    },
                )

                # 2. REASON
                try:
                    planned = await self._planner.plan_next_action(
                        objective,
                        obs,
                        memory,
                        last_feedback=last_feedback,
                        credentials_available=self._config.navforms.has_credentials(),
                    )
                except PlannerError as exc:
                    return AgentRunResult(
                        status="failed",
                        objective=objective,
                        summary=f"Planner failed to decide next action: {exc}",
                        final_url=obs.current_url,
                        steps_executed=step_counter - 1,
                        memory=memory,
                        last_observation=obs,
                        error=str(exc),
                    )

                memory.update_plan(
                    plan=planned.plan_update,
                    remaining=planned.remaining_objectives,
                    discoveries=planned.discoveries,
                )
                last_feedback = None

                await self._emit(
                    "reason",
                    f"Selected {planned.action.value}: {planned.reason}",
                    step_number=step_counter,
                    details={"action": planned.action.value, "expected": planned.expected_result},
                )

                # Handle ASK_USER
                if planned.action == ActionName.ASK_USER:
                    outcome = await self._executor.execute(planned, obs, memory)
                    question = outcome.user_question or "Clarification requested by agent."
                    if self._user_input_callback is None:
                        return AgentRunResult(
                            status="needs_user_input",
                            objective=objective,
                            summary=question,
                            final_url=obs.current_url,
                            steps_executed=step_counter,
                            memory=memory,
                            last_observation=obs,
                        )
                    answer = self._user_input_callback(question)
                    if inspect.isawaitable(answer):
                        answer = await answer
                    memory.user_inputs[question] = str(answer)
                    memory.record_completed_step(
                        step_number=step_counter,
                        action=planned.action.value,
                        parameters=planned.parameters,
                        reason=planned.reason,
                        expected_result=planned.expected_result,
                        verified=True,
                        verification_summary=f"User answered: {answer!r}",
                        url_before=obs.current_url,
                        url_after=obs.current_url,
                        secrets=self._secrets,
                    )
                    memory.add_replay_step(None, cacheable=False)
                    continue

                # Handle FINISH
                if planned.action == ActionName.FINISH:
                    outcome = await self._executor.execute(planned, obs, memory)
                    final_status: Literal["completed", "partial", "blocked"] = "completed"
                    if outcome.finish_outcome == "blocked":
                        final_status = "blocked"
                    elif outcome.finish_outcome == "partial":
                        final_status = "partial"
                    if final_status == "completed":
                        finish_replay, cacheable = canonicalize_action_for_replay(
                            planned,
                            obs,
                            outcome,
                        )
                        memory.add_replay_step(finish_replay, cacheable=cacheable)
                    else:
                        memory.add_replay_step(None, cacheable=False)
                    await self._emit(
                        "finish",
                        f"Agent finished ({final_status}): {outcome.finish_summary}",
                        step_number=step_counter,
                    )
                    return AgentRunResult(
                        status=final_status,
                        objective=objective,
                        summary=outcome.finish_summary or "Completed.",
                        final_url=obs.current_url,
                        steps_executed=step_counter,
                        memory=memory,
                        last_observation=obs,
                    )

                # 3. ACT
                await self._emit(
                    "action",
                    f"Executing {planned.action.value}: {planned.reason}",
                    step_number=step_counter,
                    details={"action": planned.action.value, "url": obs.current_url},
                )
                memory.register_action_attempt(
                    planned.action.value, planned.parameters, obs.current_url
                )
                dialogs_before = len((await self._browser.get_state()).recent_dialogs)
                outcome = await self._executor.execute(planned, obs, memory)

                if not outcome.success:
                    # If SELECT opened a combobox and only failed finding an option, record that open click
                    if (
                        planned.action == ActionName.SELECT
                        and "was not found after opening" in (outcome.error or "").lower()
                        and planned.parameters.get("target") is not None
                    ):
                        open_click = PlannedAction(
                            action=ActionName.CLICK,
                            parameters={"target": planned.parameters["target"]},
                            reason=f"Open dropdown for: {planned.reason}",
                            expected_result="Dropdown options become visible.",
                        )
                        open_step, cacheable = canonicalize_action_for_replay(
                            open_click, obs, outcome
                        )
                        memory.add_replay_step(open_step, cacheable=cacheable)

                    recovery = await self._recovery.handle_failure(
                        step_number=step_counter,
                        planned=planned,
                        before_obs=obs,
                        outcome=outcome,
                        verification=None,
                        browser=self._browser,
                        perception=self._perception,
                        memory=memory,
                        secrets=self._secrets,
                    )
                    await self._emit(
                        "recovery",
                        f"Execution failed ({recovery.strategy}): {recovery.reason}",
                        step_number=step_counter,
                        details={"url": obs.current_url, "error": recovery.reason},
                    )
                    if not recovery.should_retry:
                        return AgentRunResult(
                            status="blocked",
                            objective=objective,
                            summary=recovery.reason,
                            final_url=recovery.updated_observation.current_url
                            if recovery.updated_observation
                            else outcome.after_url,
                            steps_executed=step_counter,
                            memory=memory,
                            last_observation=recovery.updated_observation or obs,
                            error=recovery.reason,
                        )
                    last_feedback = recovery.feedback_for_planner
                    continue

                # 4. VERIFY (settle briefly after clicks/presses, then re-observe latest state)
                if planned.action in {ActionName.CLICK, ActionName.PRESS, ActionName.SELECT}:
                    await self._browser.wait_for_settle(delay_seconds=0.25)
                after_obs = await self._perception.observe(
                    self._browser,
                    instruction=objective,
                    force_vision=(planned.action == ActionName.SCREENSHOT),
                )
                last_observation = after_obs
                verification = await self._verifier.verify(
                    planned,
                    outcome,
                    obs,
                    after_obs,
                    self._browser,
                    dialogs_before_count=dialogs_before,
                )

                if not verification.passed:
                    recovery = await self._recovery.handle_failure(
                        step_number=step_counter,
                        planned=planned,
                        before_obs=obs,
                        outcome=outcome,
                        verification=verification,
                        browser=self._browser,
                        perception=self._perception,
                        memory=memory,
                        secrets=self._secrets,
                    )
                    await self._emit(
                        "verify_failed",
                        f"Verification failed ({recovery.strategy}): {verification.observed_outcome}",
                        step_number=step_counter,
                        details={"url": after_obs.current_url, "error": verification.observed_outcome},
                    )
                    if not recovery.should_retry:
                        return AgentRunResult(
                            status="blocked",
                            objective=objective,
                            summary=recovery.reason,
                            final_url=after_obs.current_url,
                            steps_executed=step_counter,
                            memory=memory,
                            last_observation=recovery.updated_observation or after_obs,
                            error=recovery.reason,
                        )
                    last_feedback = recovery.feedback_for_planner
                    continue

                # Verified success
                self._record_verified_step(
                    memory,
                    step_number=step_counter,
                    planned=planned,
                    before_obs=obs,
                    after_obs=after_obs,
                    verification=verification,
                    outcome=outcome,
                )
                await self._emit(
                    "verify_ok",
                    f"Verified {planned.action.value}: {verification.observed_outcome}",
                    step_number=step_counter,
                    details={
                        "action": planned.action.value,
                        "url_before": obs.current_url,
                        "url_after": after_obs.current_url,
                        "is_sensitive_auth": detect_login_form(after_obs) is not None,
                    },
                )

            return AgentRunResult(
                status="max_steps_reached",
                objective=objective,
                summary=f"Stopped after reaching max_steps={self._max_steps} without FINISH.",
                final_url=last_observation.current_url if last_observation else "",
                steps_executed=step_counter,
                memory=memory,
                last_observation=last_observation,
            )
        finally:
            if close_browser_on_exit and self._owns_browser:
                await self._browser.close()

    async def _try_open_option_combobox_for_replay(
        self,
        planned: PlannedAction,
        obs: PageObservation,
        memory: AgentMemory,
    ) -> Optional[PageObservation]:
        """If a recorded CLICK(option) lacked its dropdown-open step, open the named combobox."""
        target = planned.parameters.get("target")
        if not isinstance(target, dict) or str(target.get("role") or "").lower() != "option":
            return None
        hint_text = " ".join(
            p for p in (planned.reason, planned.expected_result) if p
        ).lower()
        if not hint_text:
            return None

        candidates = []
        for el in obs.interactive_elements:
            if (el.role or "").lower() not in {"combobox", "select"}:
                continue
            label_name = " ".join((el.name or el.label or "").split()).strip()
            if label_name and label_name.lower() in hint_text:
                candidates.append(el)

        if len(candidates) != 1 or candidates[0].ref_id not in obs.element_references:
            return None

        combo = candidates[0]
        open_action = PlannedAction(
            action=ActionName.CLICK,
            parameters={"target": combo.ref_id},
            reason=f"Open '{combo.name or combo.label}' dropdown before selecting option.",
            expected_result="Dropdown options become visible.",
        )
        open_outcome = await self._executor.execute(open_action, obs, memory)
        if not open_outcome.success:
            return None
        await self._browser.wait_for_settle(delay_seconds=0.3)
        return await self._perception.observe(
            self._browser,
            instruction=memory.objective,
            allow_vision_fallback=False,
            retry_on_low_confidence=False,
        )

    async def replay(
        self,
        objective: str,
        replay_steps: Sequence[dict[str, Any]],
        *,
        start_url: Optional[str] = None,
        close_browser_on_exit: bool = False,
    ) -> AgentRunResult:
        """Deterministically replay saved Playwright JSON steps without any LLM calls."""
        if not replay_steps:
            raise ValueError("replay_steps must be non-empty.")

        safe_objective = redact_secrets((objective or "").strip(), self._secrets)
        memory = AgentMemory(objective=safe_objective, recorded_steps=list(replay_steps))
        last_observation: Optional[PageObservation] = None
        last_completed_action: Optional[PlannedAction] = None
        step_counter = 0

        try:
            init_failure = await self._ensure_started_on_initial_url(
                safe_objective, memory, start_url=start_url
            )
            if init_failure is not None:
                return init_failure

            total_steps = len(replay_steps)
            for idx, raw_step in enumerate(replay_steps, start=1):
                step_counter = idx
                try:
                    planned = PlannedAction.model_validate(raw_step)
                except Exception as exc:
                    err_msg = f"Invalid saved Playwright step {idx}/{total_steps}: {exc}"
                    return AgentRunResult(
                        status="failed",
                        objective=safe_objective,
                        summary=err_msg,
                        final_url=last_observation.current_url if last_observation else "",
                        steps_executed=idx - 1,
                        memory=memory,
                        last_observation=last_observation,
                        error=err_msg,
                    )

                if planned.action == ActionName.ASK_USER:
                    err_msg = f"Saved step {idx} requires ASK_USER and cannot replay unattended."
                    return AgentRunResult(
                        status="blocked",
                        objective=safe_objective,
                        summary=err_msg,
                        final_url=last_observation.current_url if last_observation else "",
                        steps_executed=idx - 1,
                        memory=memory,
                        last_observation=last_observation,
                        error=err_msg,
                    )

                obs = await self._perception.observe(
                    self._browser,
                    instruction=safe_objective,
                    allow_vision_fallback=False,
                    retry_on_low_confidence=True,
                )
                last_observation = obs
                memory.record_observation(
                    step_number=step_counter,
                    observation_id=obs.observation_id,
                    url=obs.current_url,
                    title=obs.page_title,
                    fingerprint=obs.page_fingerprint,
                    summary=obs.visible_text[:200],
                )

                if planned.action == ActionName.FINISH:
                    outcome = await self._executor.execute(planned, obs, memory)
                    final_status: Literal["completed", "partial", "blocked"] = "completed"
                    if outcome.finish_outcome == "blocked":
                        final_status = "blocked"
                    elif outcome.finish_outcome == "partial":
                        final_status = "partial"
                    await self._emit(
                        "finish",
                        f"Playwright replay finished ({final_status}): {outcome.finish_summary}",
                        step_number=step_counter,
                    )
                    return AgentRunResult(
                        status=final_status,
                        objective=safe_objective,
                        summary=outcome.finish_summary or "Playwright replay completed.",
                        final_url=obs.current_url,
                        steps_executed=step_counter,
                        memory=memory,
                        last_observation=obs,
                    )

                await self._emit(
                    "action",
                    f"Replay [{idx}/{total_steps}] {planned.action.value}: {planned.reason}",
                    step_number=step_counter,
                    details={"action": planned.action.value, "url": obs.current_url},
                )

                dialogs_before = len((await self._browser.get_state()).recent_dialogs)
                outcome = await self._executor.execute(planned, obs, memory)

                # If CLICK(option X) immediately follows SELECT(value=X), SELECT already closed the dropdown
                raw_target = planned.parameters.get("target")
                is_redundant_option_click = (
                    not outcome.success
                    and outcome.error_type == "ElementNotFoundError"
                    and planned.action == ActionName.CLICK
                    and isinstance(raw_target, dict)
                    and str(raw_target.get("role") or "").lower() == "option"
                    and last_completed_action is not None
                    and last_completed_action.action == ActionName.SELECT
                    and str(last_completed_action.parameters.get("value") or "").strip().lower()
                    == str(raw_target.get("name") or "").strip().lower()
                )
                if is_redundant_option_click:
                    note = f"Option {raw_target.get('name')!r} already selected by preceding SELECT step."
                    memory.record_completed_step(
                        step_number=step_counter,
                        action=planned.action.value,
                        parameters=dict(planned.parameters),
                        reason=planned.reason,
                        expected_result=planned.expected_result,
                        verified=True,
                        verification_summary=note,
                        url_before=obs.current_url,
                        url_after=obs.current_url,
                        secrets=self._secrets,
                    )
                    await self._emit(
                        "verify_ok",
                        f"Replay [{idx}/{total_steps}] Verified CLICK: {note}",
                        step_number=step_counter,
                        details={"action": planned.action.value, "url_before": obs.current_url, "url_after": obs.current_url},
                    )
                    last_completed_action = planned
                    continue

                # If an orphaned CLICK(option) missed its dropdown-open step, open the named combobox once
                if (
                    not outcome.success
                    and outcome.error_type == "ElementNotFoundError"
                    and planned.action == ActionName.CLICK
                ):
                    opened_obs = await self._try_open_option_combobox_for_replay(
                        planned, obs, memory
                    )
                    if opened_obs is not None:
                        obs = opened_obs
                        last_observation = obs
                        dialogs_before = len((await self._browser.get_state()).recent_dialogs)
                        outcome = await self._executor.execute(planned, obs, memory)

                # Retry transiently missing/detached SPA elements briefly without any LLM calls
                if not outcome.success and outcome.error_type in {
                    "ElementNotFoundError",
                    "DetachedElementError",
                }:
                    for settle_delay in (0.5, 1.0, 1.5, 1.5):
                        await asyncio.sleep(settle_delay)
                        await self._browser.wait_for_settle(delay_seconds=0.25)
                        obs = await self._perception.observe(
                            self._browser,
                            instruction=safe_objective,
                            allow_vision_fallback=False,
                            retry_on_low_confidence=False,
                        )
                        last_observation = obs
                        dialogs_before = len((await self._browser.get_state()).recent_dialogs)
                        outcome = await self._executor.execute(planned, obs, memory)
                        if outcome.success or outcome.error_type not in {
                            "ElementNotFoundError",
                            "DetachedElementError",
                        }:
                            break

                if not outcome.success:
                    err = outcome.error or f"Playwright step {idx} ({planned.action.value}) failed."
                    memory.record_failure(
                        step_number=step_counter,
                        action=planned.action.value,
                        parameters=planned.parameters,
                        error=err,
                        url=obs.current_url,
                        secrets=self._secrets,
                    )
                    await self._emit(
                        "verify_failed",
                        f"Replay step {idx}/{total_steps} failed: {err}",
                        step_number=step_counter,
                        details={"url": obs.current_url, "error": err},
                    )
                    return AgentRunResult(
                        status="blocked",
                        objective=safe_objective,
                        summary=f"Playwright replay failed at step {idx}/{total_steps}: {err}",
                        final_url=outcome.after_url or obs.current_url,
                        steps_executed=step_counter,
                        memory=memory,
                        last_observation=obs,
                        error=err,
                    )

                if planned.action in {ActionName.CLICK, ActionName.PRESS, ActionName.SELECT}:
                    await self._browser.wait_for_settle(delay_seconds=0.25)

                after_obs = await self._perception.observe(
                    self._browser,
                    instruction=safe_objective,
                    allow_vision_fallback=False,
                    retry_on_low_confidence=True,
                )
                last_observation = after_obs
                verification = await self._verifier.verify(
                    planned,
                    outcome,
                    obs,
                    after_obs,
                    self._browser,
                    dialogs_before_count=dialogs_before,
                )

                if (
                    not verification.passed
                    and (
                        (
                            "no_observable_state_change" in verification.unexpected_changes
                            and planned.action in {ActionName.CLICK, ActionName.PRESS}
                        )
                        or planned.action == ActionName.VERIFY
                    )
                ):
                    await asyncio.sleep(1.5 if planned.action == ActionName.VERIFY else 0.45)
                    after_obs = await self._perception.observe(
                        self._browser,
                        instruction=safe_objective,
                        allow_vision_fallback=False,
                        retry_on_low_confidence=False,
                    )
                    last_observation = after_obs
                    verification = await self._verifier.verify(
                        planned,
                        outcome,
                        obs,
                        after_obs,
                        self._browser,
                        dialogs_before_count=dialogs_before,
                    )

                # Post-FILL PRESS(Enter/Tab) on an auto-filtering input may emit no extra DOM change
                if (
                    not verification.passed
                    and planned.action == ActionName.PRESS
                    and verification.unexpected_changes == ["no_observable_state_change"]
                    and last_completed_action is not None
                    and last_completed_action.action == ActionName.FILL
                    and str(planned.parameters.get("key") or "").lower() in {"enter", "tab"}
                ):
                    await asyncio.sleep(0.5)
                    after_obs = await self._perception.observe(
                        self._browser,
                        instruction=safe_objective,
                        allow_vision_fallback=False,
                        retry_on_low_confidence=False,
                    )
                    last_observation = after_obs
                    verification = VerificationResult(
                        passed=True,
                        action=planned.action,
                        expected_result=planned.expected_result,
                        observed_outcome="Key press executed cleanly after prior input.",
                        evidence=["Prior FILL already triggered input update; post-fill PRESS accepted."],
                        confidence=0.85,
                    )

                if not verification.passed:
                    memory.record_failure(
                        step_number=step_counter,
                        action=planned.action.value,
                        parameters=planned.parameters,
                        error=verification.observed_outcome,
                        url=after_obs.current_url,
                        secrets=self._secrets,
                    )
                    await self._emit(
                        "verify_failed",
                        f"Replay verification failed at step {idx}/{total_steps}: {verification.observed_outcome}",
                        step_number=step_counter,
                        details={"url": after_obs.current_url, "error": verification.observed_outcome},
                    )
                    return AgentRunResult(
                        status="blocked",
                        objective=safe_objective,
                        summary=(
                            f"Playwright replay verification failed at step {idx}/{total_steps}: "
                            f"{verification.observed_outcome}"
                        ),
                        final_url=after_obs.current_url,
                        steps_executed=step_counter,
                        memory=memory,
                        last_observation=after_obs,
                        error=verification.observed_outcome,
                    )

                safe_params = dict(planned.parameters)
                if outcome.is_secret_input and "value" in safe_params:
                    safe_params["value"] = "***REDACTED***"
                memory.record_completed_step(
                    step_number=step_counter,
                    action=planned.action.value,
                    parameters=safe_params,
                    reason=planned.reason,
                    expected_result=planned.expected_result,
                    verified=True,
                    verification_summary=verification.observed_outcome,
                    url_before=obs.current_url,
                    url_after=after_obs.current_url,
                    secrets=self._secrets,
                )
                last_completed_action = planned
                await self._emit(
                    "verify_ok",
                    f"Replay [{idx}/{total_steps}] Verified {planned.action.value}: {verification.observed_outcome}",
                    step_number=step_counter,
                    details={"action": planned.action.value, "url_before": obs.current_url, "url_after": after_obs.current_url},
                )

            final_url = last_observation.current_url if last_observation else await self._browser.get_current_url()
            summary = f"Replayed {len(replay_steps)} Playwright step(s) successfully without LLM calls."
            await self._emit("finish", f"Playwright replay finished (completed): {summary}", step_number=step_counter)
            return AgentRunResult(
                status="completed",
                objective=safe_objective,
                summary=summary,
                final_url=final_url,
                steps_executed=step_counter,
                memory=memory,
                last_observation=last_observation,
            )
        finally:
            if close_browser_on_exit and self._owns_browser:
                await self._browser.close()
