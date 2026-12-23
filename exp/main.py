"""Entry point and application integration for the Autonomous AI Browser Agent.

Connects Module 1 (Configuration, LLMClient, VisionClient), Module 2
(BrowserController), Module 3 (PagePerceptionEngine), Module 4
(AutonomousAgent), and Module 5 (TerminalLogger, ReportGenerator,
ScreenshotEvidenceManager).
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional, Sequence

from rich.console import Console

from agent.agent import AgentEvent, AgentRunResult, AutonomousAgent, detect_login_form
from browser.browser_controller import BrowserController
from core.config import AppConfig, ConfigurationError, configure_logging, load_config
from core.llm_client import LLMClient, LLMClientError
from perception.page_perception import PagePerceptionEngine
from reporting import (
    BatchExecutionResult,
    BatchSpreadsheetRunner,
    ReportGenerator,
    ReportStatus,
    ScreenshotEvidenceManager,
    SpreadsheetError,
    TaskReport,
    TerminalLogger,
    parse_row_filter,
)
from reporting.report_generator import new_task_id
from core.vision_client import VisionClient
from perception.visual_perception import VisualPerception


# ==============================================================================
# TARGET SPREADSHEET TO RUN WITH `python main.py`
# Paste the filename (or path) of the .ods / .xlsx / .csv file you want to run
# (placed in `exp/` or `testcases/`). Set to "" to auto-detect instead.
# ==============================================================================
BATCH_FILE = "agent-testcases.ods"


class BrowserAgentApplication:
    """High-level terminal application orchestrating Modules 1-5."""

    def __init__(
        self,
        config: AppConfig,
        *,
        llm_client: Optional[LLMClient] = None,
        vision_client: Optional[VisionClient] = None,
        browser: Optional[BrowserController] = None,
        console: Optional[Console] = None,
        reports_dir: Path = Path("reports"),
        screenshots_dir: Path = Path("screenshots"),
        max_steps: int = 40,
    ) -> None:
        self._config = config
        self._secrets = config.get_secret_values()
        self._app_logger = configure_logging(config, level=logging.WARNING)
        self._terminal = TerminalLogger(console=console, secrets=self._secrets)
        self._report_gen = ReportGenerator(reports_dir=reports_dir, secrets=self._secrets)
        self._screenshots_dir = Path(screenshots_dir)
        self._max_steps = max_steps

        self._owns_llm = llm_client is None
        self._owns_vision = vision_client is None
        self._owns_browser = browser is None
        self._task_count = 0
        self._connectivity_verified = False

        self._llm = llm_client or LLMClient(config, logger=self._app_logger)
        self._vision = vision_client or VisionClient(config, logger=self._app_logger)
        self._browser = browser or BrowserController(
            config,
            dialog_confirmation_callback=self._terminal.prompt_dialog_confirmation,
            logger=self._app_logger,
        )
        self._perception = PagePerceptionEngine(
            visual_perception=VisualPerception(self._vision, logger=self._app_logger),
            confidence_threshold=config.vision.confidence_threshold,
            logger=self._app_logger,
        )

    @property
    def terminal(self) -> TerminalLogger:
        return self._terminal

    @property
    def browser(self) -> BrowserController:
        return self._browser

    @property
    def connectivity_verified(self) -> bool:
        return self._connectivity_verified

    async def __aenter__(self) -> "BrowserAgentApplication":
        return self

    async def __aexit__(self, exc_type, exc, tb) -> None:
        await self.close()

    async def close(self) -> None:
        """Close owned browser, LLM, and vision clients gracefully."""
        if self._owns_browser:
            await self._browser.close()
        if self._owns_llm:
            await self._llm.close()
        if self._owns_vision:
            await self._vision.close()

    async def check_connectivity(self) -> bool:
        """Verify connection to the configured Ollama endpoint and configured model."""
        self._terminal.info("Connecting to Ollama.")
        await self._llm.health_check(verify_model=True)
        self._connectivity_verified = True
        self._terminal.info(
            f"Model connection successful (model={self._config.ollama.model}, host={self._config.ollama.host})."
        )
        return True

    async def _run_agent_session(
        self,
        instruction: str,
        *,
        execution_mode: str,
        require_llm: bool,
        replay_steps: Optional[Sequence[dict[str, object]]] = None,
        start_url: Optional[str] = None,
        auto_login: bool = False,
    ) -> tuple[TaskReport, Path, Path]:
        """Shared runner for both autonomous LLM instructions and Playwright-only replays."""
        safe_instruction = self._terminal.sanitize(instruction)
        task_id = new_task_id(safe_instruction, secrets=self._secrets)
        started_at = datetime.now(timezone.utc)
        evidence_mgr = ScreenshotEvidenceManager(task_id, base_dir=self._screenshots_dir)
        is_sensitive_page = False
        captured_initial = False
        nav_checkpoints = 0

        self._terminal.info(
            "Initializing Playwright replay." if replay_steps is not None else "Initializing agent."
        )
        if require_llm and not self._connectivity_verified:
            try:
                await self.check_connectivity()
            except LLMClientError as exc:
                err_msg = self._terminal.sanitize(str(exc))
                self._terminal.error(
                    f"Configured Ollama model '{self._config.ollama.model}' is unavailable: {err_msg}"
                )
                ended_at = datetime.now(timezone.utc)
                report = self._report_gen.build_report(
                    task_id=task_id,
                    instruction=safe_instruction,
                    started_at=started_at,
                    ended_at=ended_at,
                    result=None,
                    screenshots=[],
                    override_status=ReportStatus.FAILED,
                    override_summary=f"Model connectivity check failed for '{self._config.ollama.model}'.",
                    override_error=err_msg,
                    execution_mode=execution_mode,
                )
                json_path, md_path = self._report_gen.save_report(report)
                self._terminal.print_report_summary(report, json_path, md_path)
                return report, json_path, md_path

        if not self._browser.is_running:
            browser_label = (
                f"desktop {self._browser.browser_display_name}"
                if self._browser.browser_channel == "chrome"
                else self._browser.browser_display_name
            )
            self._terminal.info(f"Launching {browser_label}.")
            await self._browser.launch()
        elif self._task_count > 0:
            self._terminal.info("Opening a fresh browser tab for the new instruction.")
            await self._browser.start_fresh_session()

        self._task_count += 1

        async def _on_agent_event(event: AgentEvent) -> None:
            nonlocal is_sensitive_page, captured_initial, nav_checkpoints
            self._terminal.handle_agent_event(event)

            if event.event_type == "observe":
                is_sensitive_page = bool(event.details.get("is_sensitive_auth", False))
                if not captured_initial:
                    captured_initial = True
                    await evidence_mgr.capture_checkpoint(
                        self._browser,
                        checkpoint="initial",
                        current_url=str(event.details.get("url") or ""),
                        sensitive_page=is_sensitive_page,
                    )

            elif event.event_type == "verify_ok":
                url_before = str(event.details.get("url_before") or "")
                url_after = str(event.details.get("url_after") or "")
                dest_sensitive = bool(event.details.get("is_sensitive_auth", False))
                if url_after and url_after != url_before and nav_checkpoints < 8:
                    nav_checkpoints += 1
                    await evidence_mgr.capture_checkpoint(
                        self._browser,
                        checkpoint="navigation",
                        current_url=url_after,
                        sensitive_page=dest_sensitive,
                    )

            elif event.event_type in {"recovery", "verify_failed"}:
                await evidence_mgr.capture_checkpoint(
                    self._browser,
                    checkpoint="failure",
                    current_url=str(event.details.get("url") or ""),
                    sensitive_page=is_sensitive_page,
                    note=event.message,
                )

        agent = AutonomousAgent(
            self._config,
            browser=self._browser,
            llm_client=self._llm,
            perception=self._perception,
            confirmation_callback=self._terminal.prompt_confirmation,
            user_input_callback=self._terminal.prompt_user_input,
            event_callback=_on_agent_event,
            max_steps=self._max_steps,
            logger=self._app_logger,
        )

        result: Optional[AgentRunResult] = None
        override_status: Optional[ReportStatus] = None
        override_summary: Optional[str] = None
        override_error: Optional[str] = None

        try:
            if replay_steps is not None:
                result = await agent.replay(
                    safe_instruction,
                    replay_steps,
                    start_url=start_url,
                    close_browser_on_exit=False,
                )
            else:
                result = await agent.run(
                    safe_instruction,
                    start_url=start_url,
                    auto_login=auto_login,
                    close_browser_on_exit=False,
                )
            if self._browser.is_running:
                final_sensitive = (
                    result.last_observation is not None
                    and detect_login_form(result.last_observation) is not None
                )
                await evidence_mgr.capture_checkpoint(
                    self._browser,
                    checkpoint="final",
                    current_url=result.final_url,
                    sensitive_page=final_sensitive,
                )

            if result.status == "completed":
                self._terminal.info("Task completed.")
            elif result.status == "blocked":
                self._terminal.warn(f"Task blocked: {result.summary}")
            elif result.status == "partial":
                self._terminal.warn(f"Task partially completed: {result.summary}")
            else:
                self._terminal.error(f"Task ended with status {result.status}: {result.summary}")

        except (KeyboardInterrupt, asyncio.CancelledError):
            override_status = ReportStatus.PARTIAL_SUCCESS
            override_summary = "Task interrupted by user."
            override_error = "Interrupted by user."
            self._terminal.warn("Task interrupted by user.")
        except Exception as exc:
            safe_err = self._terminal.sanitize(str(exc))
            override_status = ReportStatus.FAILED
            override_summary = f"Task failed with unexpected error: {safe_err}"
            override_error = safe_err
            self._terminal.error(override_summary)

        ended_at = datetime.now(timezone.utc)
        report = self._report_gen.build_report(
            task_id=task_id,
            instruction=safe_instruction,
            started_at=started_at,
            ended_at=ended_at,
            result=result,
            screenshots=evidence_mgr.records,
            override_status=override_status,
            override_summary=override_summary,
            override_error=override_error,
            execution_mode=execution_mode,
        )
        json_path, md_path = self._report_gen.save_report(report)
        self._terminal.print_report_summary(report, json_path, md_path)
        return report, json_path, md_path

    async def execute_instruction(
        self,
        instruction: str,
        *,
        start_url: Optional[str] = None,
        auto_login: bool = False,
    ) -> tuple[TaskReport, Path, Path]:
        """Run a single natural-language instruction via LLM agent and save reports."""
        return await self._run_agent_session(
            instruction,
            execution_mode="llm_agent",
            require_llm=True,
            replay_steps=None,
            start_url=start_url,
            auto_login=auto_login,
        )

    async def replay_steps(
        self,
        instruction: str,
        replay_steps: Sequence[dict[str, object]],
        *,
        start_url: Optional[str] = None,
    ) -> tuple[TaskReport, Path, Path]:
        """Deterministically replay saved Playwright JSON steps with zero LLM calls."""
        return await self._run_agent_session(
            instruction,
            execution_mode="playwright_replay",
            require_llm=False,
            replay_steps=replay_steps,
            start_url=start_url,
            auto_login=False,
        )

    def cleanup_screenshots_dir(self) -> int:
        """Delete the screenshots directory and return the count of removed files."""
        if not self._screenshots_dir.exists():
            return 0
        removed = sum(1 for p in self._screenshots_dir.rglob("*") if p.is_file())
        shutil.rmtree(self._screenshots_dir, ignore_errors=True)
        return removed

    async def execute_batch(
        self,
        spreadsheet_path: Path,
        *,
        output_path: Optional[Path] = None,
        sheet_name: Optional[str] = None,
        row_filter: Optional[set[int]] = None,
        limit: Optional[int] = None,
        start_url: Optional[str] = None,
        auto_login: bool = False,
        cleanup_screenshots: bool = True,
    ) -> BatchExecutionResult:
        """Execute all instructions in a spreadsheet and update Result, Summary & Playwright Steps."""
        runner = BatchSpreadsheetRunner(self, secrets=self._secrets)
        try:
            batch_result = await runner.run_file(
                spreadsheet_path,
                output_path=output_path,
                sheet_name=sheet_name,
                row_filter=row_filter,
                limit=limit,
                start_url=start_url,
                auto_login=auto_login,
            )
        finally:
            if cleanup_screenshots:
                removed = self.cleanup_screenshots_dir()
                if removed > 0:
                    self._terminal.info(
                        f"Cleaned up screenshots folder ({removed} file(s) removed)."
                    )

        self._terminal.print_batch_summary(batch_result)
        return batch_result

    async def run_interactive(
        self,
        *,
        start_url: Optional[str] = None,
        auto_login: bool = False,
    ) -> None:
        """Run the interactive terminal prompt loop until user exits or interrupts."""
        self._terminal.print_startup_banner(self._config)
        self._terminal.info("Type an instruction, or type 'exit' to quit.")

        while True:
            try:
                instruction = self._terminal.prompt_instruction()
            except (EOFError, KeyboardInterrupt):
                self._terminal.info("Exiting application.")
                break

            if not instruction:
                continue
            if instruction.lower() in {"exit", "quit", "q"}:
                self._terminal.info("Closing browser and exiting.")
                break

            try:
                lower_cmd = instruction.lower()
                batch_candidate: Optional[str] = None
                if lower_cmd.startswith("batch "):
                    batch_candidate = instruction[6:].strip().strip('"').strip("'")
                elif Path(instruction.strip('"').strip("'")).suffix.lower() in {".ods", ".xlsx", ".xlsm", ".csv"}:
                    cand = instruction.strip('"').strip("'")
                    if Path(cand).is_file():
                        batch_candidate = cand

                if batch_candidate is not None:
                    await self.execute_batch(
                        Path(batch_candidate),
                        start_url=start_url,
                        auto_login=auto_login,
                    )
                else:
                    await self.execute_instruction(
                        instruction,
                        start_url=start_url,
                        auto_login=auto_login,
                    )
            except SpreadsheetError as exc:
                self._terminal.error(str(exc))
            except KeyboardInterrupt:
                self._terminal.warn("Execution interrupted.")
                break


_SPREADSHEET_EXTENSIONS = (".xlsx", ".xlsm", ".ods", ".csv")


def find_workspace_spreadsheets(directory: Path = Path(".")) -> list[Path]:
    """Return non-temporary spreadsheet files in ``directory/testcases`` and ``directory``."""
    found: list[Path] = []
    seen: set[Path] = set()
    for search_dir in (directory / "testcases", directory):
        if not search_dir.is_dir():
            continue
        for entry in sorted(search_dir.iterdir(), key=lambda p: p.name.lower()):
            if not entry.is_file():
                continue
            if entry.name.startswith(("~$", ".~", ".")):
                continue
            if entry.suffix.lower() in _SPREADSHEET_EXTENSIONS:
                resolved = entry.resolve()
                if resolved not in seen:
                    seen.add(resolved)
                    found.append(entry)
    return found


def resolve_batch_file(target: str, base_dir: Path = Path(".")) -> Path:
    """Resolve a configured spreadsheet filename or path in ``base_dir`` or ``base_dir/testcases``."""
    cleaned = str(target or "").strip().strip('"').strip("'")
    if not cleaned:
        raise SpreadsheetError("BATCH_FILE is empty.")

    candidate = Path(cleaned)
    search_candidates: list[Path] = []
    if candidate.is_absolute():
        search_candidates.append(candidate)
    else:
        search_candidates.append(base_dir / candidate)
        if candidate.parent == Path("."):
            search_candidates.append(base_dir / "testcases" / candidate)

    for path in search_candidates:
        if path.is_file():
            if path.suffix.lower() not in _SPREADSHEET_EXTENSIONS:
                supported = ", ".join(_SPREADSHEET_EXTENSIONS)
                raise SpreadsheetError(
                    f"Configured BATCH_FILE '{cleaned}' does not have a supported extension ({supported})."
                )
            return path

    available = find_workspace_spreadsheets(base_dir)
    hint = (
        " Available spreadsheets: " + ", ".join(p.name for p in available) + "."
        if available
        else ""
    )
    raise SpreadsheetError(
        f"Configured BATCH_FILE '{cleaned}' was not found in '{base_dir}' or '{base_dir / 'testcases'}'.{hint}"
    )


def _display_relative_path(path: Path, base_dir: Path) -> str:
    try:
        return str(path.relative_to(base_dir))
    except ValueError:
        return path.name


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Autonomous AI Browser Agent powered by Playwright and Ollama."
    )
    parser.add_argument(
        "-i",
        "--instruction",
        type=str,
        default=None,
        help="Run a single natural-language instruction and exit.",
    )
    parser.add_argument(
        "--batch",
        "--excel",
        "--spreadsheet",
        dest="batch",
        type=str,
        default=None,
        help="Path to a .ods, .xlsx, or .csv spreadsheet of instructions to execute in batch.",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Optional output path for updated batch spreadsheet (defaults to updating --batch in place).",
    )
    parser.add_argument(
        "--sheet",
        type=str,
        default=None,
        help="Optional worksheet name for --batch execution.",
    )
    parser.add_argument(
        "--rows",
        type=str,
        default=None,
        help="Optional 1-based row filter for --batch (e.g. '2,3' or '6-10').",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional maximum number of batch test cases to run.",
    )
    parser.add_argument(
        "--url",
        type=str,
        default=None,
        help="Optional starting URL (defaults to NAVFORMS_URL).",
    )
    parser.add_argument(
        "--auto-login",
        action="store_true",
        help="Automatically authenticate when a login page is detected before the task.",
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=40,
        help="Maximum observe-reason-act-verify steps per task (default: 40).",
    )
    parser.add_argument(
        "--env-file",
        type=str,
        default=None,
        help="Optional path to a .env configuration file.",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Validate configuration and check Ollama connectivity, then exit.",
    )
    parser.add_argument(
        "--interactive",
        action="store_true",
        help="Force interactive prompt mode even if a spreadsheet exists in the folder.",
    )
    parser.add_argument(
        "--keep-screenshots",
        action="store_true",
        help="Keep the screenshots folder after a batch spreadsheet run completes.",
    )
    return parser


async def _run_batch_cli(
    app: BrowserAgentApplication,
    sheet_path: Path,
    args: argparse.Namespace,
) -> int:
    try:
        row_filter = parse_row_filter(args.rows)
        batch_res = await app.execute_batch(
            sheet_path,
            output_path=Path(args.output) if args.output else None,
            sheet_name=args.sheet,
            row_filter=row_filter,
            limit=args.limit,
            start_url=args.url,
            auto_login=args.auto_login,
            cleanup_screenshots=not args.keep_screenshots,
        )
        return 0 if (batch_res.failed == 0 and batch_res.blocked == 0) else 1
    except (SpreadsheetError, LLMClientError) as exc:
        app.terminal.error(str(exc))
        return 1


async def async_main(argv: Optional[Sequence[str]] = None) -> int:
    """Async CLI entry point."""
    parser = _build_arg_parser()
    args = parser.parse_args(argv)
    console = Console()

    try:
        use_override = bool(args.env_file) or Path(".env").is_file()
        config = load_config(env_path=args.env_file, override=use_override)
    except ConfigurationError as exc:
        console.print(f"[bold red][ERROR][/bold red] Configuration error: {exc}")
        return 1

    async with BrowserAgentApplication(config, console=console, max_steps=args.max_steps) as app:
        if args.check:
            app.terminal.print_startup_banner(config)
            try:
                await app.check_connectivity()
                return 0
            except LLMClientError as exc:
                app.terminal.error(str(exc))
                return 1

        if args.batch:
            app.terminal.print_startup_banner(config)
            return await _run_batch_cli(app, Path(args.batch), args)

        if args.instruction:
            app.terminal.print_startup_banner(config)
            report, _, _ = await app.execute_instruction(
                args.instruction,
                start_url=args.url,
                auto_login=args.auto_login,
            )
            return 0 if report.status in {ReportStatus.SUCCESS, ReportStatus.PARTIAL_SUCCESS} else 1

        if not args.interactive:
            cwd = Path.cwd()
            configured_batch = (BATCH_FILE or "").strip()
            if configured_batch:
                app.terminal.print_startup_banner(config)
                try:
                    chosen_sheet = resolve_batch_file(configured_batch, cwd)
                except SpreadsheetError as exc:
                    app.terminal.error(str(exc))
                    return 1
                rel_display = _display_relative_path(chosen_sheet, cwd)
                app.terminal.info(
                    f"Using configured spreadsheet '{rel_display}' (BATCH_FILE in main.py)."
                )
                return await _run_batch_cli(app, chosen_sheet, args)

            spreadsheets = find_workspace_spreadsheets(cwd)
            if len(spreadsheets) == 1:
                chosen_sheet = spreadsheets[0]
                rel_display = _display_relative_path(chosen_sheet, cwd)
                app.terminal.print_startup_banner(config)
                app.terminal.info(
                    f"Detected spreadsheet '{rel_display}'. Starting batch execution."
                )
                return await _run_batch_cli(app, chosen_sheet, args)
            elif len(spreadsheets) > 1:
                app.terminal.print_startup_banner(config)
                app.terminal.info("Multiple spreadsheets found in folder:")
                for idx, sp in enumerate(spreadsheets, start=1):
                    app.terminal.console.print(f"  {idx}. {_display_relative_path(sp, cwd)}")
                try:
                    choice = app.terminal.console.input(
                        "Enter spreadsheet number to run (or press Enter for interactive mode): "
                    ).strip()
                except (EOFError, KeyboardInterrupt):
                    return 0
                if choice.lower() in {"exit", "quit", "q"}:
                    return 0
                if choice.isdigit() and 1 <= int(choice) <= len(spreadsheets):
                    return await _run_batch_cli(app, spreadsheets[int(choice) - 1], args)

        await app.run_interactive(start_url=args.url, auto_login=args.auto_login)
        return 0


def main() -> int:
    """Synchronous CLI wrapper."""
    try:
        return asyncio.run(async_main())
    except KeyboardInterrupt:
        print("\nInterrupted. Exiting.")
        return 130


if __name__ == "__main__":
    sys.exit(main())
