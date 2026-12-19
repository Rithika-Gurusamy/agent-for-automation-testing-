"""Task report generation and checkpoint screenshot evidence management.

Saves per-task checkpoint screenshots (skipping sensitive auth pages where
appropriate) and writes structured JSON and human-readable Markdown reports.
"""

from __future__ import annotations

import re
import uuid
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Any, Iterable, Optional

from pydantic import BaseModel, ConfigDict, Field

from agent.agent import AgentRunResult
from browser.browser_controller import BrowserController
from reporting.terminal_logger import sanitize_terminal_text


class ReportStatus(str, Enum):
    """Normalized final task statuses."""

    SUCCESS = "SUCCESS"
    PARTIAL_SUCCESS = "PARTIAL_SUCCESS"
    FAILED = "FAILED"
    BLOCKED = "BLOCKED"


class ScreenshotEvidence(BaseModel):
    """Metadata for a checkpoint screenshot saved (or safely skipped) during a task."""

    model_config = ConfigDict(extra="forbid")

    checkpoint: str
    path: Optional[str] = None
    url: str = ""
    note: str = ""
    timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class TaskReport(BaseModel):
    """Complete secret-safe execution report for a single task run."""

    model_config = ConfigDict(extra="forbid")

    task_id: str
    instruction: str
    started_at: datetime
    ended_at: datetime
    duration_seconds: float = Field(ge=0.0)
    status: ReportStatus
    summary: str
    final_url: str = ""
    execution_mode: str = "llm_agent"
    actions_performed: list[dict[str, Any]] = Field(default_factory=list)
    verified_actions: list[dict[str, Any]] = Field(default_factory=list)
    failed_actions: list[dict[str, Any]] = Field(default_factory=list)
    recovery_attempts: int = Field(default=0, ge=0)
    vision_recovery_attempts: int = Field(default=0, ge=0)
    screenshots: list[ScreenshotEvidence] = Field(default_factory=list)
    discoveries: list[str] = Field(default_factory=list)
    recorded_steps: list[dict[str, Any]] = Field(default_factory=list, exclude=True)
    error: Optional[str] = None


def map_agent_status(result: AgentRunResult) -> ReportStatus:
    """Translate ``AgentRunResult.status`` into ``ReportStatus``."""
    if result.status == "completed":
        return ReportStatus.SUCCESS
    if result.status == "blocked":
        return ReportStatus.BLOCKED
    if result.status in {"partial", "needs_user_input"}:
        return ReportStatus.PARTIAL_SUCCESS
    if result.status == "max_steps_reached":
        return (
            ReportStatus.PARTIAL_SUCCESS
            if result.memory.completed_actions
            else ReportStatus.FAILED
        )
    return ReportStatus.FAILED


def _slugify(text: str, *, max_len: int = 28) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9]+", "_", text.strip().lower()).strip("_")
    return (cleaned[:max_len] or "task").strip("_")


def new_task_id(instruction: str, *, secrets: Iterable[str] = ()) -> str:
    """Create a unique task identifier combining timestamp, secret-safe slug, and short UUID."""
    ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    safe_instruction = sanitize_terminal_text(instruction, secrets)
    return f"{ts}_{_slugify(safe_instruction)}_{uuid.uuid4().hex[:6]}"


class ScreenshotEvidenceManager:
    """Organizes unique checkpoint screenshots per task without exposing credentials."""

    def __init__(
        self,
        task_id: str,
        *,
        base_dir: Path = Path("screenshots"),
    ) -> None:
        self._task_id = task_id
        self._task_dir = Path(base_dir) / task_id
        self._counter = 0
        self._records: list[ScreenshotEvidence] = []

    @property
    def task_dir(self) -> Path:
        return self._task_dir

    @property
    def records(self) -> list[ScreenshotEvidence]:
        return list(self._records)

    async def capture_checkpoint(
        self,
        browser: BrowserController,
        *,
        checkpoint: str,
        current_url: str = "",
        sensitive_page: bool = False,
        note: str = "",
    ) -> ScreenshotEvidence:
        """Capture and save a uniquely named PNG screenshot for a meaningful checkpoint."""
        self._counter += 1
        safe_cp = _slugify(checkpoint, max_len=24)

        if sensitive_page:
            rec = ScreenshotEvidence(
                checkpoint=checkpoint,
                path=None,
                url=current_url,
                note=note or "Skipped screenshot on sensitive authentication page.",
            )
            self._records.append(rec)
            return rec

        filename = f"{self._counter:02d}_{safe_cp}_{uuid.uuid4().hex[:6]}.png"
        out_path = self._task_dir / filename
        try:
            await browser.take_screenshot(path=out_path)
            url_val = current_url or await browser.get_current_url()
            rec = ScreenshotEvidence(
                checkpoint=checkpoint,
                path=str(out_path),
                url=url_val,
                note=note or f"Captured {checkpoint} checkpoint.",
            )
        except Exception as exc:
            rec = ScreenshotEvidence(
                checkpoint=checkpoint,
                path=None,
                url=current_url,
                note=f"Screenshot unavailable: {exc}",
            )
        self._records.append(rec)
        return rec


class ReportGenerator:
    """Builds and persists JSON and Markdown task execution reports."""

    def __init__(
        self,
        *,
        reports_dir: Path = Path("reports"),
        secrets: Optional[Iterable[str]] = None,
    ) -> None:
        self._reports_dir = Path(reports_dir)
        self._secrets = [s for s in (secrets or ()) if s]

    def _sanitize(self, text: str) -> str:
        return sanitize_terminal_text(text, self._secrets)

    def build_report(
        self,
        *,
        task_id: str,
        instruction: str,
        started_at: datetime,
        ended_at: datetime,
        result: Optional[AgentRunResult] = None,
        screenshots: Optional[list[ScreenshotEvidence]] = None,
        override_status: Optional[ReportStatus] = None,
        override_summary: Optional[str] = None,
        override_error: Optional[str] = None,
        execution_mode: str = "llm_agent",
    ) -> TaskReport:
        """Construct a validated, secret-safe ``TaskReport``."""
        duration = max(0.0, (ended_at - started_at).total_seconds())

        if result is not None:
            status = override_status or map_agent_status(result)
            summary = self._sanitize(override_summary or result.summary)
            final_url = self._sanitize(result.final_url)
            error = self._sanitize(override_error or result.error or "") or None
            discoveries = [self._sanitize(d) for d in result.memory.discoveries]
            recorded_steps = (
                list(result.memory.recorded_steps)
                if result.memory.replay_cacheable
                else []
            )

            verified_actions = [
                {
                    "step": rec.step_number,
                    "action": rec.action,
                    "parameters": rec.parameters,
                    "reason": self._sanitize(rec.reason),
                    "expected_result": self._sanitize(rec.expected_result),
                    "verification_summary": self._sanitize(rec.verification_summary),
                    "url_before": self._sanitize(rec.url_before),
                    "url_after": self._sanitize(rec.url_after),
                    "timestamp": rec.timestamp.isoformat(),
                }
                for rec in result.memory.completed_actions
                if rec.verified
            ]
            all_completed = [
                {
                    "step": rec.step_number,
                    "action": rec.action,
                    "parameters": rec.parameters,
                    "reason": self._sanitize(rec.reason),
                    "verified": rec.verified,
                    "verification_summary": self._sanitize(rec.verification_summary),
                    "url_after": self._sanitize(rec.url_after),
                }
                for rec in result.memory.completed_actions
            ]
            failed_actions = [
                {
                    "step": f.step_number,
                    "action": f.action,
                    "parameters": f.parameters,
                    "error": self._sanitize(f.error),
                    "recovery_attempted": f.recovery_attempted,
                    "url": self._sanitize(f.url),
                    "timestamp": f.timestamp.isoformat(),
                }
                for f in result.memory.failed_actions
            ]
            recovery_attempts = sum(
                1 for f in result.memory.failed_actions if f.recovery_attempted
            )
            vision_recovery = result.memory.vision_recovery_attempts
        else:
            status = override_status or ReportStatus.FAILED
            summary = self._sanitize(override_summary or "Task failed before completion.")
            final_url = ""
            error = self._sanitize(override_error or "") or None
            discoveries = []
            verified_actions = []
            all_completed = []
            failed_actions = []
            recovery_attempts = 0
            vision_recovery = 0
            recorded_steps = []

        return TaskReport(
            task_id=task_id,
            instruction=self._sanitize(instruction),
            started_at=started_at,
            ended_at=ended_at,
            duration_seconds=round(duration, 3),
            status=status,
            summary=summary,
            final_url=final_url,
            execution_mode=execution_mode,
            actions_performed=all_completed,
            verified_actions=verified_actions,
            failed_actions=failed_actions,
            recovery_attempts=recovery_attempts,
            vision_recovery_attempts=vision_recovery,
            screenshots=screenshots or [],
            discoveries=discoveries,
            recorded_steps=recorded_steps,
            error=error,
        )

    def render_markdown(self, report: TaskReport) -> str:
        """Render a readable Markdown execution report."""
        lines = [
            f"# Task Execution Report: {report.task_id}",
            "",
            f"- **Status:** `{report.status.value}`",
            f"- **Instruction:** {report.instruction}",
            f"- **Started At:** {report.started_at.isoformat()}",
            f"- **Ended At:** {report.ended_at.isoformat()}",
            f"- **Duration:** {report.duration_seconds:.2f}s",
            f"- **Final URL:** {report.final_url or '(none)'}",
            f"- **Recovery Attempts:** {report.recovery_attempts} (vision: {report.vision_recovery_attempts})",
            "",
            "## Summary",
            "",
            report.summary,
        ]

        if report.error:
            lines.extend(["", "## Error", "", report.error])

        if report.discoveries:
            lines.extend(["", "## Discoveries", ""])
            for item in report.discoveries:
                lines.append(f"- {item}")

        lines.extend(["", "## Actions Performed & Verified", ""])
        if report.verified_actions:
            for act in report.verified_actions:
                lines.append(
                    f"- **Step {act['step']} `{act['action']}`** — {act['verification_summary']} "
                    f"(`{act['url_after']}`)"
                )
        else:
            lines.append("- None")

        lines.extend(["", "## Failed Actions", ""])
        if report.failed_actions:
            for fail in report.failed_actions:
                lines.append(
                    f"- **Step {fail['step']} `{fail['action']}`** — {fail['error']} "
                    f"(recovery_attempted={fail['recovery_attempted']})"
                )
        else:
            lines.append("- None")

        lines.extend(["", "## Screenshot Evidence", ""])
        if report.screenshots:
            for shot in report.screenshots:
                path_label = shot.path if shot.path else "(skipped/unavailable)"
                lines.append(
                    f"- **{shot.checkpoint}**: `{path_label}` — {shot.note} (`{shot.url}`)"
                )
        else:
            lines.append("- None")

        lines.append("")
        return "\n".join(lines)

    def save_report(self, report: TaskReport) -> tuple[Path, Path]:
        """Write JSON and Markdown reports to ``reports/`` and return their paths."""
        self._reports_dir.mkdir(parents=True, exist_ok=True)
        json_path = self._reports_dir / f"{report.task_id}_report.json"
        md_path = self._reports_dir / f"{report.task_id}_report.md"

        json_path.write_text(report.model_dump_json(indent=2), encoding="utf-8")
        md_path.write_text(self.render_markdown(report), encoding="utf-8")
        return json_path, md_path
