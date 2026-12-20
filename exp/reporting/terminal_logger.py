"""Structured Rich terminal logger and interactive confirmation prompts.

Formats live agent execution logs cleanly while strictly scrubbing passwords,
API keys, bearer tokens, and session cookies from all terminal output.
"""

from __future__ import annotations

import re
import sys
import time
from pathlib import Path
from typing import TYPE_CHECKING, Iterable, Optional

from rich.console import Console
from rich.markup import escape
from rich.panel import Panel
from rich.table import Table

from agent.action_executor import SafetyConfirmationRequest
from agent.agent import AgentEvent
from browser.browser_state import DialogRecord
from core.config import AppConfig, REDACTED_PLACEHOLDER, redact_secrets

if TYPE_CHECKING:
    from reporting.report_generator import TaskReport
    from reporting.spreadsheet_runner import BatchExecutionResult

_BEARER_RE = re.compile(r"(Authorization\s*:\s*Bearer\s+)[^\s\"']+", re.IGNORECASE)
_COOKIE_HEADER_RE = re.compile(r"((?:Set-)?Cookie\s*:\s*)[^\r\n]+", re.IGNORECASE)
_SESSION_KV_RE = re.compile(
    r"\b(session|sid|token|api[_-]?key|password)=([^\s;,&\"']+)",
    re.IGNORECASE,
)


def sanitize_terminal_text(text: str, secrets: Iterable[str] = ()) -> str:
    """Scrub configured secrets, bearer tokens, and cookie values from output text."""
    if not text:
        return text
    cleaned = redact_secrets(text, secrets)
    cleaned = _BEARER_RE.sub(rf"\1{REDACTED_PLACEHOLDER}", cleaned)
    cleaned = _COOKIE_HEADER_RE.sub(rf"\1{REDACTED_PLACEHOLDER}", cleaned)
    cleaned = _SESSION_KV_RE.sub(rf"\1={REDACTED_PLACEHOLDER}", cleaned)
    return cleaned


class TerminalLogger:
    """Rich-powered terminal interface for live progress, prompts, and summaries."""

    def __init__(
        self,
        *,
        console: Optional[Console] = None,
        secrets: Optional[Iterable[str]] = None,
    ) -> None:
        self._console = console or Console()
        self._secrets: list[str] = [s for s in (secrets or ()) if s]

    @property
    def console(self) -> Console:
        return self._console

    def update_secrets(self, secrets: Iterable[str]) -> None:
        self._secrets = [s for s in secrets if s]

    def sanitize(self, text: str) -> str:
        return sanitize_terminal_text(text, self._secrets)

    def print_startup_banner(self, config: AppConfig) -> None:
        """Display the required startup banner and non-sensitive configuration summary."""
        vision_label = "Enabled" if config.vision.enabled else "Disabled"
        mode_label = "Headless" if config.navforms.headless else "Headed"

        self._console.print("========================================")
        self._console.print("       AUTONOMOUS BROWSER AGENT")
        self._console.print("========================================")
        self._console.print()
        self._console.print(f"AI Model: {escape(config.ollama.model)}")
        self._console.print(f"Vision: {vision_label}")
        self._console.print(f"Browser: {escape(config.navforms.browser_display_name)}")
        self._console.print(f"Mode: {mode_label}")
        self._console.print()

    def _log(self, tag: str, style: str, message: str) -> None:
        safe = escape(self.sanitize(message))
        self._console.print(f"[{style}][{tag}][/{style}] {safe}")
        file_obj = getattr(self._console, "file", None)
        if file_obj is not None and hasattr(file_obj, "flush"):
            file_obj.flush()

    def info(self, message: str) -> None:
        self._log("INFO", "bold cyan", message)

    def observe(self, message: str) -> None:
        self._log("OBSERVE", "bold blue", message)

    def reason(self, message: str) -> None:
        self._log("REASON", "bold magenta", message)

    def action(self, message: str) -> None:
        self._log("ACTION", "bold yellow", message)

    def verify(self, message: str) -> None:
        self._log("VERIFY", "bold green", message)

    def recovery(self, message: str) -> None:
        self._log("RECOVERY", "bold dark_orange", message)

    def warn(self, message: str) -> None:
        self._log("WARN", "yellow", message)

    def error(self, message: str) -> None:
        self._log("ERROR", "bold red", message)

    def handle_agent_event(self, event: AgentEvent) -> None:
        """Route structured AutonomousAgent events to tagged Rich terminal output."""
        etype = event.event_type
        if etype == "observe":
            self.observe(event.message)
        elif etype == "reason":
            self.reason(event.message)
        elif etype == "action":
            self.action(event.message)
        elif etype == "verify_ok":
            self.verify(event.message)
        elif etype in {"verify_failed", "recovery"}:
            self.recovery(event.message)
        elif etype in {"navigate_start", "auto_login", "finish"}:
            self.info(event.message)
        else:
            self.info(event.message)

    def prompt_instruction(self) -> str:
        """Prompt the user for a natural-language instruction, capturing multi-line pastes cleanly."""
        first_line = self._console.input("Enter your instruction: ")
        lines = [first_line]

        # Support explicit multi-line block with """ ... """
        if first_line.strip() == '"""':
            lines = []
            while True:
                next_line = self._console.input("... ")
                if next_line.strip() == '"""':
                    break
                lines.append(next_line)
            return "\n".join(lines).strip()

        # On interactive Windows TTYs, drain any remaining lines from a multi-line paste
        if sys.stdin is not None and sys.stdin.isatty() and sys.platform == "win32":
            try:
                import msvcrt

                while True:
                    # Wait briefly for remaining pasted characters in the console buffer
                    has_more = False
                    deadline = time.monotonic() + 0.08
                    while time.monotonic() < deadline:
                        if msvcrt.kbhit():
                            has_more = True
                            break
                        time.sleep(0.01)
                    if not has_more:
                        break
                    lines.append(input())
            except Exception:
                pass

        return "\n".join(line.strip() for line in lines if line.strip()).strip()

    def prompt_confirmation(self, req: SafetyConfirmationRequest) -> bool:
        """Ask the user to approve or reject a destructive/sensitive action."""
        self.warn(
            f"Confirmation required ({req.category}) on {req.url}: {req.reason}"
        )
        answer = self._console.input(
            f"Allow {escape(req.action)}? [y/N]: "
        ).strip().lower()
        return answer in {"y", "yes"}

    def prompt_dialog_confirmation(self, dialog: DialogRecord) -> bool:
        """Ask the user whether to accept a browser confirm/prompt/beforeunload dialog."""
        self.warn(
            f"Browser {dialog.dialog_type.value} dialog: {dialog.message}"
        )
        answer = self._console.input("Accept browser dialog? [y/N]: ").strip().lower()
        return answer in {"y", "yes"}

    def prompt_user_input(self, question: str) -> str:
        """Ask the user a clarification question requested via ASK_USER."""
        safe_q = escape(self.sanitize(question))
        return self._console.input(f"[bold cyan][INPUT][/bold cyan] {safe_q}: ").strip()

    def print_report_summary(
        self,
        report: "TaskReport",
        json_path: Path,
        md_path: Path,
    ) -> None:
        """Render a concise Rich summary table and saved report file paths."""
        status_style = {
            "SUCCESS": "bold green",
            "PARTIAL_SUCCESS": "bold yellow",
            "BLOCKED": "bold dark_orange",
            "FAILED": "bold red",
        }.get(report.status.value, "white")

        table = Table(show_header=False, box=None, padding=(0, 1))
        table.add_row("Task ID:", escape(report.task_id))
        table.add_row("Status:", f"[{status_style}]{report.status.value}[/{status_style}]")
        table.add_row("Duration:", f"{report.duration_seconds:.2f}s")
        table.add_row("Verified Actions:", str(len(report.verified_actions)))
        table.add_row("Failed Actions:", str(len(report.failed_actions)))
        table.add_row("Recovery Attempts:", str(report.recovery_attempts))
        table.add_row(
            "Screenshots Saved:",
            str(sum(1 for s in report.screenshots if s.path is not None)),
        )
        table.add_row("Final URL:", escape(self.sanitize(report.final_url or "(none)")))
        table.add_row("Summary:", escape(self.sanitize(report.summary)))
        table.add_row("JSON Report:", escape(str(json_path)))
        table.add_row("Markdown Report:", escape(str(md_path)))

        self._console.print()
        self._console.print(Panel(table, title="Task Execution Report", expand=False))

    def print_batch_summary(self, batch: "BatchExecutionResult") -> None:
        """Render a Rich summary table for a batch spreadsheet execution."""
        table = Table(title=f"Batch Execution Results ({escape(batch.sheet_name)})")
        table.add_column("Row", justify="right", style="cyan")
        table.add_column("Feature", style="white")
        table.add_column("Test Case", style="white")
        table.add_column("Mode", style="magenta")
        table.add_column("Result", style="bold")
        table.add_column("Duration", justify="right")

        style_map = {
            "SUCCESS": "green",
            "PARTIAL_SUCCESS": "yellow",
            "BLOCKED": "dark_orange",
            "FAILED": "red",
        }
        for item in batch.outcomes:
            st = item.status.value
            color = style_map.get(st, "white")
            table.add_row(
                str(item.row_number),
                escape(item.feature or "-"),
                escape(item.title or "-"),
                escape(item.execution_mode),
                f"[{color}]{st}[/{color}]",
                f"{item.duration_seconds:.1f}s",
            )

        self._console.print()
        self._console.print(table)
        self._console.print(
            f"[bold]Totals:[/bold] {batch.total_cases} cases "
            f"(Playwright Replay={batch.replayed_count}, AI Agent={batch.llm_count}) | "
            f"[green]SUCCESS={batch.succeeded}[/green] | "
            f"[yellow]PARTIAL={batch.partial_success}[/yellow] | "
            f"[dark_orange]BLOCKED={batch.blocked}[/dark_orange] | "
            f"[red]FAILED={batch.failed}[/red]"
        )
        self._console.print(f"[bold]Updated Spreadsheet:[/bold] {escape(batch.output_path)}")
