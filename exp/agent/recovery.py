"""Bounded recovery manager for failed actions, unexpected states, and closures.

Respects VISION_MAX_RECOVERY_ATTEMPTS and retry bounds so the agent never
loops endlessly or marks unverified actions as successful.
"""

from __future__ import annotations

import logging
from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict

from agent.action_executor import ActionExecutionOutcome
from agent.action_registry import PlannedAction
from agent.agent_memory import AgentMemory
from browser.browser_controller import BrowserController
from core.config import configure_logging
from perception.page_perception import PageObservation, PagePerceptionEngine
from agent.verification import VerificationResult


class RecoveryDecision(BaseModel):
    """Structured guidance produced after an execution or verification failure."""

    model_config = ConfigDict(extra="forbid")

    should_retry: bool
    strategy: Literal[
        "reobserve_and_replan",
        "retry_after_wait",
        "vision_fallback",
        "recover_closed_page",
        "abort_blocked",
    ]
    reason: str
    feedback_for_planner: str
    updated_observation: Optional[PageObservation] = None


class RecoveryManager:
    """Coordinates bounded recovery when actions or verifications fail."""

    def __init__(
        self,
        *,
        max_vision_recovery_attempts: int = 2,
        max_consecutive_failures: int = 4,
        max_identical_action_attempts: int = 2,
        logger: Optional[logging.Logger] = None,
    ) -> None:
        self._max_vision_recovery_attempts = max(0, max_vision_recovery_attempts)
        self._max_consecutive_failures = max(1, max_consecutive_failures)
        self._max_identical_action_attempts = max(1, max_identical_action_attempts)
        self._logger = logger or configure_logging()

    async def handle_failure(
        self,
        *,
        step_number: int,
        planned: PlannedAction,
        before_obs: PageObservation,
        outcome: ActionExecutionOutcome,
        verification: Optional[VerificationResult],
        browser: BrowserController,
        perception: PagePerceptionEngine,
        memory: AgentMemory,
        secrets: list[str],
    ) -> RecoveryDecision:
        """Analyze a failure, re-observe the page, and decide next recovery strategy."""
        error_msg = (
            verification.observed_outcome
            if verification is not None and not verification.passed
            else (outcome.error or "Unknown failure")
        )
        memory.record_failure(
            step_number=step_number,
            action=planned.action.value,
            parameters=planned.parameters,
            error=error_msg,
            url=before_obs.current_url,
            recovery_attempted=True,
            secrets=secrets,
        )

        # 1. Hard stops: browser crash or out-of-scope block
        if outcome.error_type == "BrowserCrashError":
            return RecoveryDecision(
                should_retry=False,
                strategy="abort_blocked",
                reason="Browser crashed or disconnected unexpectedly.",
                feedback_for_planner="Browser process disconnected; cannot continue.",
            )

        if outcome.confirmation_rejected:
            return RecoveryDecision(
                should_retry=True,
                strategy="reobserve_and_replan",
                reason="Human declined confirmation for destructive/sensitive action.",
                feedback_for_planner=(
                    f"Action {planned.action.value} was NOT executed because human confirmation was declined. "
                    "Do NOT retry that destructive action; choose a safe alternative or FINISH(outcome='blocked')."
                ),
                updated_observation=before_obs,
            )

        if outcome.error_type == "UnauthorizedNavigationError":
            return RecoveryDecision(
                should_retry=True,
                strategy="reobserve_and_replan",
                reason="Navigation blocked outside authorized origins.",
                feedback_for_planner=(
                    f"Navigation was blocked by security policy: {error_msg}. "
                    "Stay within the authorized website or FINISH(outcome='blocked')."
                ),
                updated_observation=before_obs,
            )

        # 2. Enforce bounded consecutive failure cap
        if memory.consecutive_failures >= self._max_consecutive_failures:
            return RecoveryDecision(
                should_retry=False,
                strategy="abort_blocked",
                reason=(
                    f"Reached maximum consecutive failure limit ({self._max_consecutive_failures}). "
                    f"Last error: {error_msg}"
                ),
                feedback_for_planner="Aborting due to repeated consecutive failures.",
            )

        # 3. Unexpected page closure recovery
        if outcome.error_type == "PageClosedError":
            try:
                await browser.recover_page()
                new_obs = await perception.observe(
                    browser,
                    instruction=memory.objective,
                    allow_vision_fallback=False,
                )
                return RecoveryDecision(
                    should_retry=True,
                    strategy="recover_closed_page",
                    reason="Recovered from unexpected page closure by opening a fresh page.",
                    feedback_for_planner=(
                        "Previous page closed unexpectedly and a fresh page was opened. "
                        "Inspect the current URL and resume from here."
                    ),
                    updated_observation=new_obs,
                )
            except Exception as rec_exc:
                return RecoveryDecision(
                    should_retry=False,
                    strategy="abort_blocked",
                    reason=f"Failed to recover closed page: {rec_exc}",
                    feedback_for_planner="Page recovery failed.",
                )

        # 4. Re-observe current page to detect unexpected state transitions
        use_vision = (
            outcome.error_type in {"ElementNotFoundError", "DetachedElementError"}
            and memory.vision_recovery_attempts < self._max_vision_recovery_attempts
        )
        if use_vision:
            memory.vision_recovery_attempts += 1

        try:
            fresh_obs = await perception.observe(
                browser,
                instruction=memory.objective,
                allow_vision_fallback=use_vision,
                force_vision=use_vision,
                retry_on_low_confidence=True,
            )
        except Exception as obs_exc:
            return RecoveryDecision(
                should_retry=False,
                strategy="abort_blocked",
                reason=f"Could not re-observe page during recovery: {obs_exc}",
                feedback_for_planner="Perception failed during recovery.",
            )

        state_changed_note = ""
        if fresh_obs.current_url != before_obs.current_url:
            state_changed_note = (
                f" Page URL changed unexpectedly from {before_obs.current_url} to {fresh_obs.current_url}."
            )
        elif fresh_obs.page_fingerprint != before_obs.page_fingerprint:
            state_changed_note = " Page DOM changed since the failed attempt; element references were refreshed."

        # Check identical action repeat cap
        sig = AgentMemory.signature_for(
            planned.action.value, planned.parameters, before_obs.current_url
        )
        attempts = memory.action_attempt_counts.get(sig, 1)
        repeat_warning = ""
        if attempts >= self._max_identical_action_attempts:
            repeat_warning = (
                f" You have already tried this exact {planned.action.value} action {attempts} times here; "
                "you MUST choose a different element, strategy (e.g., container_text/scroll/navigate), "
                "or FINISH(outcome='blocked') if the goal cannot proceed."
            )

        feedback = (
            f"Previous step {planned.action.value} failed or did not verify: {error_msg}."
            f"{state_changed_note}{repeat_warning}"
        )
        strategy: Literal["vision_fallback", "reobserve_and_replan"] = (
            "vision_fallback" if fresh_obs.vision_used else "reobserve_and_replan"
        )

        self._logger.info("Recovery strategy=%s: %s", strategy, feedback)
        return RecoveryDecision(
            should_retry=True,
            strategy=strategy,
            reason=error_msg,
            feedback_for_planner=feedback,
            updated_observation=fresh_obs,
        )
