"""Session-scoped task memory for the autonomous browser agent.

Maintains completed actions, failed attempts, observation summaries,
incremental plans, discoveries, and bounded retry counters without a database
and without storing raw secrets.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from typing import Any, Iterable, Optional

from pydantic import BaseModel, ConfigDict, Field

from core.config import REDACTED_PLACEHOLDER, redact_secrets


def _sanitize_mapping(data: dict[str, Any], secrets: Iterable[str]) -> dict[str, Any]:
    secret_list = [s for s in secrets if s]
    sanitized: dict[str, Any] = {}
    for k, v in data.items():
        if k.lower() in {"password", "api_key", "secret", "token"}:
            sanitized[k] = REDACTED_PLACEHOLDER
        elif isinstance(v, str):
            sanitized[k] = redact_secrets(v, secret_list)
        elif isinstance(v, dict):
            sanitized[k] = _sanitize_mapping(v, secret_list)
        else:
            sanitized[k] = v
    return sanitized


class CompletedStepRecord(BaseModel):
    """Audit record of a verified executed action."""

    model_config = ConfigDict(extra="forbid")

    step_number: int = Field(ge=0)
    action: str
    parameters: dict[str, Any] = Field(default_factory=dict)
    reason: str
    expected_result: str
    verified: bool
    verification_summary: str
    url_before: str = ""
    url_after: str = ""
    timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class FailedAttemptRecord(BaseModel):
    """Audit record of a failed or unverified action attempt."""

    model_config = ConfigDict(extra="forbid")

    step_number: int = Field(ge=0)
    action: str
    parameters: dict[str, Any] = Field(default_factory=dict)
    error: str
    recovery_attempted: bool = False
    url: str = ""
    timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class ObservationSnapshot(BaseModel):
    """Compact snapshot of a prior page observation stored in memory."""

    model_config = ConfigDict(extra="forbid")

    step_number: int = Field(ge=0)
    observation_id: str
    url: str
    title: str
    fingerprint: str
    summary: str


class AgentMemory(BaseModel):
    """Session-scoped memory persisted across one autonomous task execution."""

    model_config = ConfigDict(extra="forbid")

    objective: str
    current_plan: list[str] = Field(default_factory=list)
    remaining_objectives: list[str] = Field(default_factory=list)
    completed_actions: list[CompletedStepRecord] = Field(default_factory=list)
    failed_actions: list[FailedAttemptRecord] = Field(default_factory=list)
    previous_observations: list[ObservationSnapshot] = Field(default_factory=list)
    discoveries: list[str] = Field(default_factory=list)
    user_inputs: dict[str, str] = Field(default_factory=dict)
    consecutive_failures: int = 0
    vision_recovery_attempts: int = 0
    action_attempt_counts: dict[str, int] = Field(default_factory=dict)
    recorded_steps: list[dict[str, Any]] = Field(default_factory=list)
    replay_cacheable: bool = True

    def add_replay_step(self, step: Optional[dict[str, Any]], *, cacheable: bool = True) -> None:
        """Append a canonicalized Playwright replay step unless trace is marked non-cacheable."""
        if not cacheable:
            self.replay_cacheable = False
            self.recorded_steps.clear()
            return
        if step is not None and self.replay_cacheable:
            self.recorded_steps.append(step)

    @staticmethod
    def signature_for(action: str, parameters: dict[str, Any], url: str) -> str:
        """Compute a deterministic signature to prevent endless identical retries."""
        return f"{action}|{url}|{json.dumps(parameters, sort_keys=True, default=str)}"

    def register_action_attempt(self, action: str, parameters: dict[str, Any], url: str) -> int:
        """Increment and return the attempt count for an identical action at the same URL."""
        sig = self.signature_for(action, parameters, url)
        count = self.action_attempt_counts.get(sig, 0) + 1
        self.action_attempt_counts[sig] = count
        return count

    def record_completed_step(
        self,
        *,
        step_number: int,
        action: str,
        parameters: dict[str, Any],
        reason: str,
        expected_result: str,
        verified: bool,
        verification_summary: str,
        url_before: str,
        url_after: str,
        secrets: Iterable[str] = (),
    ) -> None:
        self.completed_actions.append(
            CompletedStepRecord(
                step_number=step_number,
                action=action,
                parameters=_sanitize_mapping(parameters, secrets),
                reason=reason,
                expected_result=expected_result,
                verified=verified,
                verification_summary=verification_summary,
                url_before=url_before,
                url_after=url_after,
            )
        )
        if verified:
            self.consecutive_failures = 0

    def record_failure(
        self,
        *,
        step_number: int,
        action: str,
        parameters: dict[str, Any],
        error: str,
        url: str,
        recovery_attempted: bool = False,
        secrets: Iterable[str] = (),
    ) -> None:
        secret_list = [s for s in secrets if s]
        self.failed_actions.append(
            FailedAttemptRecord(
                step_number=step_number,
                action=action,
                parameters=_sanitize_mapping(parameters, secret_list),
                error=redact_secrets(error, secret_list),
                recovery_attempted=recovery_attempted,
                url=url,
            )
        )
        self.consecutive_failures += 1

    def record_observation(
        self,
        *,
        step_number: int,
        observation_id: str,
        url: str,
        title: str,
        fingerprint: str,
        summary: str,
        max_history: int = 15,
    ) -> None:
        self.previous_observations.append(
            ObservationSnapshot(
                step_number=step_number,
                observation_id=observation_id,
                url=url,
                title=title,
                fingerprint=fingerprint,
                summary=summary,
            )
        )
        if len(self.previous_observations) > max_history:
            self.previous_observations = self.previous_observations[-max_history:]

    def update_plan(
        self,
        *,
        plan: Optional[list[str]] = None,
        remaining: Optional[list[str]] = None,
        discoveries: Optional[list[str]] = None,
    ) -> None:
        if plan is not None:
            self.current_plan = [p for p in plan if p and p.strip()]
        if remaining is not None:
            self.remaining_objectives = [r for r in remaining if r and r.strip()]
        if discoveries:
            for item in discoveries:
                cleaned = item.strip()
                if cleaned and cleaned not in self.discoveries:
                    self.discoveries.append(cleaned)

    def to_prompt_summary(self, *, max_recent_actions: int = 8) -> str:
        """Return a concise summary of task progress for the reasoning model."""
        lines = [f"Objective: {self.objective}"]

        if self.current_plan:
            lines.append("Current Plan: " + " -> ".join(self.current_plan))
        if self.remaining_objectives:
            lines.append("Remaining Objectives: " + "; ".join(self.remaining_objectives))
        if self.discoveries:
            lines.append("Discoveries: " + "; ".join(self.discoveries[-10:]))
        if self.user_inputs:
            lines.append(
                "User Clarifications: "
                + "; ".join(f"{q}: {a}" for q, a in self.user_inputs.items())
            )

        if self.completed_actions:
            lines.append("Recent Completed Actions:")
            for rec in self.completed_actions[-max_recent_actions:]:
                status = "VERIFIED" if rec.verified else "UNVERIFIED"
                lines.append(
                    f"  - Step {rec.step_number} [{status}] {rec.action}({rec.parameters}): "
                    f"{rec.verification_summary}"
                )

        if self.failed_actions:
            lines.append("Recent Failed Attempts:")
            for fail in self.failed_actions[-5:]:
                lines.append(
                    f"  - Step {fail.step_number} {fail.action}({fail.parameters}) failed: {fail.error}"
                )

        return "\n".join(lines)
