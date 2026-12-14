"""Incremental autonomous planner powered by LLMClient and Pydantic validation.

Prompts the reasoning model with the user's objective, task memory, and the
latest PageObservation to select exactly one next validated PlannedAction.
"""

from __future__ import annotations

import logging
from typing import Optional

from agent.action_registry import ActionRegistry, PlannedAction
from agent.agent_memory import AgentMemory
from core.config import configure_logging
from core.llm_client import LLMClient, LLMClientError, LLMResponseFormatError
from perception.page_perception import PageObservation
from core.schemas import ChatMessage, MessageRole


class PlannerError(RuntimeError):
    """Raised when the reasoning planner cannot produce a valid next action."""


_PLANNER_SYSTEM_PROMPT = f"""You are an autonomous AI browser agent operating a real web browser.
Your job is to achieve the user's natural-language objective incrementally.

CRITICAL RULES:
1. Never output Python code, Playwright scripts, CSS selectors, or XPath expressions.
2. Select EXACTLY ONE next action per turn as valid JSON matching the PlannedAction schema.
3. Always reason from the LATEST webpage observation provided to you.
4. Prefer dynamic element references (`ref_id` like "e1") from Interactive Elements when available.
   If multiple similar buttons/links exist (e.g., multiple "Duplicate" buttons), disambiguate using:
   `{{"role": "button", "name": "Duplicate", "container_text": "<row or card name>"}}` or the specific `ref_id`.
5. Never ask for or invent passwords. If a login form requires configured credentials, use:
   `FILL` with `{{"target": "<ref_id>", "credential_field": "email"}}` and
   `FILL` with `{{"target": "<ref_id>", "credential_field": "password"}}`.
6. Never assume an action succeeded until you observe the updated webpage state.
7. If perception confidence is low or `recommended_next_step` is "reconsider_or_stop",
   gather more context (e.g., SCROLL, WAIT, SCREENSHOT) or FINISH with outcome="blocked" if stuck.
8. Only choose `FINISH` with outcome="success" after verifying that the objective has been achieved.
9. Do NOT repeat `SCREENSHOT` in a loop; you cannot directly view raw PNG bytes unless visual hints are returned. Prefer `CLICK`, `FILL`, `SELECT`, `SCROLL`, or `WAIT` on DOM `ref_id`s.
10. When selecting an option in a custom dropdown (`combobox`), prefer `SELECT` with `target` and `value`; if the dropdown is already open and lists options, `CLICK` the matching option directly.

REQUIRED OUTPUT JSON FORMAT (return ONLY this JSON object, no extra top-level keys):
{{
  "action": "<ONE OF THE SUPPORTED ACTIONS>",
  "parameters": {{ ... }},
  "reason": "<why this step is needed>",
  "expected_result": "<observable outcome expected after this step>"
}}
Optional keys: "plan_update" (list of strings), "remaining_objectives" (list of strings), "discoveries" (list of strings), "requires_confirmation" (boolean).

{ActionRegistry.describe_for_prompt()}"""


class AgentPlanner:
    """Incremental single-step planner wrapping ``LLMClient``."""

    def __init__(
        self,
        llm_client: LLMClient,
        *,
        max_format_retries: int = 2,
        logger: Optional[logging.Logger] = None,
    ) -> None:
        self._llm = llm_client
        self._max_format_retries = max(0, max_format_retries)
        self._logger = logger or configure_logging()

    async def plan_next_action(
        self,
        objective: str,
        observation: PageObservation,
        memory: AgentMemory,
        *,
        last_feedback: Optional[str] = None,
        credentials_available: bool = False,
    ) -> PlannedAction:
        """Ask the reasoning model for the single next structured action."""
        user_sections = [
            f"User Objective: {objective}",
            f"Configured Login Credentials Available: {'yes' if credentials_available else 'no'}",
            "",
            "=== Task Memory ===",
            memory.to_prompt_summary(),
            "",
            "=== Latest Webpage Observation ===",
            observation.to_prompt_context(),
        ]
        if last_feedback:
            user_sections.extend(
                [
                    "",
                    "=== Feedback From Previous Step ===",
                    last_feedback,
                ]
            )

        user_sections.append(
            "\nSelect the single best next action (or FINISH/ASK_USER) as JSON."
        )

        messages: list[ChatMessage] = [
            ChatMessage(role=MessageRole.SYSTEM, content=_PLANNER_SYSTEM_PROMPT),
            ChatMessage(role=MessageRole.USER, content="\n".join(user_sections)),
        ]

        attempts = 0
        while True:
            try:
                planned = await self._llm.chat_structured(
                    messages,
                    PlannedAction,
                    max_tokens=4096,
                    think=False,
                )
                # Validate action-specific parameters immediately so malformed
                # tool payloads trigger format retry rather than blind execution.
                ActionRegistry.validate_parameters(planned)
                return planned
            except LLMResponseFormatError as exc:
                if attempts >= self._max_format_retries:
                    raise PlannerError(
                        f"Planner received invalid structured action after {attempts + 1} attempt(s): {exc}"
                    ) from exc
                attempts += 1
                self._logger.warning(
                    "Planner output failed validation (retrying %d/%d): %s",
                    attempts,
                    self._max_format_retries,
                    exc,
                )
                messages.append(
                    ChatMessage(
                        role=MessageRole.USER,
                        content=(
                            f"Your previous JSON response was invalid: {exc}. "
                            "Return ONLY valid JSON matching PlannedAction and its action parameter schema."
                        ),
                    )
                )
            except Exception as exc:
                if isinstance(exc, LLMClientError):
                    raise PlannerError(f"LLM planner communication failed: {exc}") from exc
                # Parameter validation error from ActionRegistry.validate_parameters
                if attempts >= self._max_format_retries:
                    raise PlannerError(
                        f"Planner produced invalid action parameters: {exc}"
                    ) from exc
                attempts += 1
                messages.append(
                    ChatMessage(
                        role=MessageRole.USER,
                        content=(
                            f"Invalid action parameters: {exc}. "
                            "Fix the `parameters` object and return valid PlannedAction JSON."
                        ),
                    )
                )
