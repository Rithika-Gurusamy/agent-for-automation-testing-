"""Action outcome verification using DOM state, URLs, dialogs, and visible messages.

Ensures actions are never assumed successful merely because a browser call
returned without throwing an exception.
"""

from __future__ import annotations

import re
import urllib.parse
from typing import Optional

from pydantic import BaseModel, ConfigDict, Field

from agent.action_executor import ActionExecutionOutcome
from agent.action_registry import ActionName, PlannedAction, VerifyParams
from browser.browser_controller import BrowserController
from perception.page_perception import PageObservation

_ERROR_BANNER_RE = re.compile(
    r"\b(invalid\s+(?:email|password|credentials|login)|incorrect\s+password|"
    r"authentication\s+failed|login\s+failed|unauthorized|access\s+denied|"
    r"something\s+went\s+wrong|error\s+occurred)\b",
    re.IGNORECASE,
)


class VerificationResult(BaseModel):
    """Structured post-action verification outcome."""

    model_config = ConfigDict(extra="forbid")

    passed: bool
    action: ActionName
    expected_result: str
    observed_outcome: str
    evidence: list[str] = Field(default_factory=list)
    unexpected_changes: list[str] = Field(default_factory=list)
    confidence: float = Field(default=0.8, ge=0.0, le=1.0)


def _newly_appeared_error_text(before_text: str, after_text: str) -> Optional[str]:
    before_matches = {m.group(0).lower() for m in _ERROR_BANNER_RE.finditer(before_text or "")}
    for m in _ERROR_BANNER_RE.finditer(after_text or ""):
        if m.group(0).lower() not in before_matches:
            return m.group(0)
    return None


class ActionVerifier:
    """Verifies that executed browser actions achieved their expected state changes."""

    async def verify(
        self,
        planned: PlannedAction,
        outcome: ActionExecutionOutcome,
        before_obs: PageObservation,
        after_obs: PageObservation,
        browser: BrowserController,
        *,
        dialogs_before_count: int = 0,
    ) -> VerificationResult:
        """Compare pre- and post-action browser observations against expected results."""
        if not outcome.success:
            return VerificationResult(
                passed=False,
                action=planned.action,
                expected_result=planned.expected_result,
                observed_outcome=outcome.error or "Action execution failed.",
                evidence=[],
                confidence=0.95,
            )

        evidence: list[str] = []
        unexpected: list[str] = []

        url_changed = before_obs.current_url != after_obs.current_url
        fp_changed = before_obs.page_fingerprint != after_obs.page_fingerprint
        text_changed = before_obs.visible_text != after_obs.visible_text

        if url_changed:
            evidence.append(f"URL changed: {before_obs.current_url} -> {after_obs.current_url}")
        if fp_changed:
            evidence.append("Interactive DOM state changed.")
        if text_changed:
            evidence.append("Visible page text updated.")

        state = await browser.get_state()
        new_dialogs = state.recent_dialogs[dialogs_before_count:]
        if new_dialogs:
            evidence.append(
                "Dialogs handled: "
                + "; ".join(f"{d.dialog_type.value}({d.handled_action})" for d in new_dialogs)
            )
            if any(
                d.handled_action == "dismissed_requires_confirmation"
                and not d.accepted
                for d in new_dialogs
            ):
                unexpected.append("A confirmation dialog was dismissed without user approval.")

        new_err = _newly_appeared_error_text(before_obs.visible_text, after_obs.visible_text)
        if new_err:
            unexpected.append(f"Detected error message on page: {new_err!r}")

        # 1. NAVIGATE / GO_BACK / RELOAD
        if planned.action in {ActionName.NAVIGATE, ActionName.GO_BACK, ActionName.RELOAD}:
            if after_obs.current_url.startswith("chrome-error://"):
                return VerificationResult(
                    passed=False,
                    action=planned.action,
                    expected_result=planned.expected_result,
                    observed_outcome=f"Browser landed on error page: {after_obs.current_url}",
                    evidence=evidence,
                    unexpected_changes=["chrome-error page"],
                    confidence=0.95,
                )
            if planned.action == ActionName.NAVIGATE:
                target_url = str(planned.parameters.get("url") or "")
                req_parsed = urllib.parse.urlsplit(target_url)
                got_parsed = urllib.parse.urlsplit(after_obs.current_url)
                if req_parsed.netloc and got_parsed.netloc != req_parsed.netloc:
                    unexpected.append(
                        f"Redirected to unexpected host {got_parsed.netloc!r} instead of {req_parsed.netloc!r}."
                    )
                evidence.append(f"Loaded URL: {after_obs.current_url}")
            return VerificationResult(
                passed=not unexpected,
                action=planned.action,
                expected_result=planned.expected_result,
                observed_outcome=f"Page loaded at {after_obs.current_url} ({after_obs.page_title}).",
                evidence=evidence,
                unexpected_changes=unexpected,
                confidence=0.9,
            )

        # 2. FILL
        if planned.action == ActionName.FILL:
            if outcome.resolved_target_ref is not None:
                try:
                    info = await browser.get_element_value(outcome.resolved_target_ref)
                except Exception as exc:
                    return VerificationResult(
                        passed=False,
                        action=planned.action,
                        expected_result=planned.expected_result,
                        observed_outcome=f"Could not inspect filled field after FILL: {exc}",
                        evidence=evidence,
                        confidence=0.8,
                    )

                cred_field = planned.parameters.get("credential_field")
                if cred_field == "password" or info.get("is_password"):
                    if info.get("has_non_empty_value"):
                        evidence.append("Password field contains non-empty masked value.")
                        return VerificationResult(
                            passed=True,
                            action=planned.action,
                            expected_result=planned.expected_result,
                            observed_outcome="Protected password field populated.",
                            evidence=evidence,
                            confidence=0.95,
                        )
                    return VerificationResult(
                        passed=False,
                        action=planned.action,
                        expected_result=planned.expected_result,
                        observed_outcome="Password field remained empty after FILL.",
                        evidence=evidence,
                        confidence=0.95,
                    )

                expected_val = planned.parameters.get("value")
                actual_val = info.get("value")
                if cred_field == "email" and info.get("has_non_empty_value"):
                    evidence.append(f"Email field value verified: {actual_val!r}")
                    return VerificationResult(
                        passed=True,
                        action=planned.action,
                        expected_result=planned.expected_result,
                        observed_outcome=f"Field populated with {actual_val!r}.",
                        evidence=evidence,
                        confidence=0.95,
                    )
                if expected_val is not None and (
                    actual_val == expected_val
                    or (isinstance(actual_val, str) and actual_val.strip() == expected_val.strip())
                ):
                    evidence.append(f"Field value verified exact match: {actual_val!r}")
                    return VerificationResult(
                        passed=True,
                        action=planned.action,
                        expected_result=planned.expected_result,
                        observed_outcome=f"Field contains {actual_val!r}.",
                        evidence=evidence,
                        confidence=0.95,
                    )
                return VerificationResult(
                    passed=False,
                    action=planned.action,
                    expected_result=planned.expected_result,
                    observed_outcome=f"Field value mismatch: expected {expected_val!r}, got {actual_val!r}.",
                    evidence=evidence,
                    confidence=0.9,
                )

        # 3. SELECT
        if planned.action == ActionName.SELECT:
            target_val = str(planned.parameters.get("value") or "")
            matched = False
            for el in after_obs.interactive_elements:
                sel_val = el.attributes.get("selected_value")
                if sel_val and target_val.lower() in str(sel_val).lower():
                    matched = True
                    evidence.append(f"Select element '{el.name}' now has selected_value={sel_val!r}.")
                    break
            if not matched and outcome.resolved_target_ref is not None:
                try:
                    info = await browser.get_element_value(outcome.resolved_target_ref)
                    val_str = str(info.get("value") or "")
                    txt_str = str(info.get("inner_text") or "")
                    if val_str and target_val.lower() in val_str.lower():
                        matched = True
                        evidence.append(f"Select element value is {val_str!r}.")
                    elif txt_str and target_val.lower() in txt_str.lower():
                        matched = True
                        evidence.append(f"Dropdown displays selected text {txt_str!r}.")
                    elif info.get("value"):
                        matched = True
                        evidence.append(f"Select element value is {info.get('value')!r}.")
                except Exception:
                    pass
            if not matched and target_val.lower() in after_obs.visible_text.lower():
                matched = True
                evidence.append(f"Selected option {target_val!r} visible on page.")
            return VerificationResult(
                passed=matched and not unexpected,
                action=planned.action,
                expected_result=planned.expected_result,
                observed_outcome="Dropdown selection updated." if matched else "Could not confirm dropdown selection.",
                evidence=evidence,
                unexpected_changes=unexpected,
                confidence=0.9 if matched else 0.5,
            )

        # 4. CHECK / UNCHECK
        if planned.action in {ActionName.CHECK, ActionName.UNCHECK}:
            want_checked = planned.action == ActionName.CHECK
            if outcome.resolved_target_ref is not None:
                try:
                    info = await browser.get_element_value(outcome.resolved_target_ref)
                    actual_checked = info.get("checked")
                    if actual_checked is want_checked:
                        evidence.append(f"Checkbox/radio state verified: checked={actual_checked}")
                        return VerificationResult(
                            passed=True,
                            action=planned.action,
                            expected_result=planned.expected_result,
                            observed_outcome=f"Control state is checked={actual_checked}.",
                            evidence=evidence,
                            confidence=0.95,
                        )
                    return VerificationResult(
                        passed=False,
                        action=planned.action,
                        expected_result=planned.expected_result,
                        observed_outcome=f"Expected checked={want_checked}, observed checked={actual_checked}.",
                        evidence=evidence,
                        confidence=0.95,
                    )
                except Exception as exc:
                    unexpected.append(f"State check error: {exc}")

        # 5. VERIFY
        if planned.action == ActionName.VERIFY:
            params = VerifyParams.model_validate(planned.parameters)
            checks_passed = True
            details: list[str] = []

            if params.expected_url_contains:
                if params.expected_url_contains.lower() in after_obs.current_url.lower():
                    details.append(f"URL contains {params.expected_url_contains!r}")
                else:
                    checks_passed = False
                    unexpected.append(
                        f"URL {after_obs.current_url!r} does not contain {params.expected_url_contains!r}"
                    )

            if params.expected_text:
                needle = " ".join(params.expected_text.split()).lower()
                haystack = " ".join(
                    (after_obs.visible_text + " " + " ".join(after_obs.element_descriptions)).split()
                ).lower()
                found = needle in haystack
                if not found:
                    try:
                        full_text = await browser.extract_visible_text(max_chars=25000)
                        found = needle in " ".join(full_text.split()).lower()
                    except Exception:
                        found = False
                if found:
                    details.append(f"Observed expected text {params.expected_text!r}")
                else:
                    checks_passed = False
                    unexpected.append(f"Expected text {params.expected_text!r} not found on page.")

            if not params.expected_text and not params.expected_url_contains:
                details.append(f"Current state inspected: {after_obs.page_title} ({after_obs.current_url})")

            outcome_parts = details + ([] if checks_passed and not new_err else unexpected)
            return VerificationResult(
                passed=checks_passed and not new_err,
                action=planned.action,
                expected_result=planned.expected_result,
                observed_outcome="; ".join(outcome_parts) if outcome_parts else "Verification check completed.",
                evidence=details + evidence,
                unexpected_changes=unexpected,
                confidence=0.9 if checks_passed else 0.85,
            )

        # 6. CLICK / PRESS
        if planned.action in {ActionName.CLICK, ActionName.PRESS}:
            if new_err:
                return VerificationResult(
                    passed=False,
                    action=planned.action,
                    expected_result=planned.expected_result,
                    observed_outcome=f"Action triggered an error message on page: {new_err!r}",
                    evidence=evidence,
                    unexpected_changes=unexpected,
                    confidence=0.9,
                )

            if url_changed or fp_changed or text_changed or new_dialogs:
                return VerificationResult(
                    passed=not unexpected,
                    action=planned.action,
                    expected_result=planned.expected_result,
                    observed_outcome="; ".join(evidence) if evidence else "Page state updated.",
                    evidence=evidence,
                    unexpected_changes=unexpected,
                    confidence=0.88,
                )

            return VerificationResult(
                passed=False,
                action=planned.action,
                expected_result=planned.expected_result,
                observed_outcome="Action executed, but no URL, DOM, dialog, or visible text change was observed.",
                evidence=evidence,
                unexpected_changes=["no_observable_state_change"],
                confidence=0.75,
            )

        # 7. SCROLL / WAIT / SCREENSHOT
        return VerificationResult(
            passed=True,
            action=planned.action,
            expected_result=planned.expected_result,
            observed_outcome=outcome.executed_message or "Action completed.",
            evidence=evidence or [outcome.executed_message],
            confidence=0.9,
        )
