"""Tests for batch spreadsheet execution (.ods, .xlsx, .csv) and Result/Summary updates."""

from __future__ import annotations

import csv
import io
import json
import shutil
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Thread
from typing import Any

import openpyxl
import pytest
from rich.console import Console

from agent.replay import parse_playwright_steps_json
from core.config import load_config
from core.llm_client import LLMClient
from main import BrowserAgentApplication, resolve_batch_file
from reporting.spreadsheet_runner import (
    BatchSpreadsheetRunner,
    SpreadsheetError,
    load_spreadsheet_cases,
    parse_row_filter,
    save_spreadsheet_updates,
)


def _start_batch_mock_site() -> tuple[ThreadingHTTPServer, str]:
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def do_GET(self) -> None:
            if self.path == "/login":
                html = """<!doctype html><html><head><title>Login</title></head><body>
                <form method="POST" action="/login">
                  <label for="em">Email</label><input id="em" name="email" type="email" />
                  <label for="pw">Password</label><input id="pw" name="password" type="password" />
                  <button type="submit">Log in</button>
                </form></body></html>"""
            elif self.path == "/done":
                html = "<!doctype html><html><head><title>Dashboard</title></head><body><h1>Success! Logged In</h1></body></html>"
            else:
                html = "<!doctype html><html><head><title>404</title></head><body>Not found</body></html>"
            body = html.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            _ = self.rfile.read(length)
            self.send_response(303)
            self.send_header("Location", "/done")
            self.end_headers()

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    port = server.server_address[1]
    Thread(target=server.serve_forever, daemon=True).start()
    return server, f"http://127.0.0.1:{port}"


def test_parse_row_filter() -> None:
    assert parse_row_filter(None) is None
    assert parse_row_filter("2, 4-6, 9") == {2, 4, 5, 6, 9}
    with pytest.raises(SpreadsheetError):
        parse_row_filter("6-2")
    with pytest.raises(SpreadsheetError):
        parse_row_filter("abc")


def test_load_uploaded_ods_copy_and_update_in_place(tmp_path: Path) -> None:
    uploaded = Path(
        r"C:\Users\eng1024\.gemini\antigravity\brain\77a0326b-b0b7-4013-89c4-bffd4b7c8fb2\.user_uploaded\media_1797183816211_5b68032b.ods"
    )
    if not uploaded.is_file():
        pytest.skip("Uploaded agent-testcases.ods not present on disk")

    ods_copy = tmp_path / "agent-testcases-copy.ods"
    shutil.copy2(uploaded, ods_copy)

    layout, cases = load_spreadsheet_cases(ods_copy)
    assert layout.sheet_name == "Sheet1"
    assert layout.has_header is False
    assert layout.instruction_col == 2
    assert layout.result_col == 3
    assert layout.summary_col == 4
    # Must skip empty row 1, empty row 4, and section header row 5 ('FASTLANE')
    row_nums = [c.row_number for c in cases]
    assert 1 not in row_nums
    assert 4 not in row_nums
    assert 5 not in row_nums
    assert row_nums[0] == 2
    assert cases[0].feature == "Enquiry Form"
    assert cases[0].title == "Submit Enquiry Form"
    assert len(cases) == 19

    # Write updates back into .ods and re-read to verify integrity
    save_spreadsheet_updates(
        ods_copy,
        ods_copy,
        layout,
        {
            (0, layout.result_col): "Result",
            (0, layout.summary_col): "Summary",
            (1, layout.result_col): "SUCCESS",
            (1, layout.summary_col): "Enquiry form submitted successfully.",
            (5, layout.result_col): "FAILED",
            (5, layout.summary_col): "Element not found.",
        },
    )

    from reporting.spreadsheet_runner import _read_ods_rows

    _, updated_rows = _read_ods_rows(ods_copy, "Sheet1")
    assert updated_rows[0][3:5] == ["Result", "Summary"]
    assert updated_rows[1][3:5] == ["SUCCESS", "Enquiry form submitted successfully."]
    assert updated_rows[5][3:5] == ["FAILED", "Element not found."]
    # Original instruction text remains intact
    assert "Submit Enquiry Form" in updated_rows[1][1]


def test_xlsx_and_csv_roundtrip_and_row_filtering(tmp_path: Path) -> None:
    # 1. XLSX
    xlsx_path = tmp_path / "cases.xlsx"
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "Tests"
    ws.append(["Module", "Test Case", "Instruction"])
    ws.append(["Auth", "Valid login", "1. Open login page.\n2. Log in."])
    ws.append(["Forms", "Create form", "1. Navigate to My Forms.\n2. Create a form."])
    ws.append(["Forms", "Delete form", "1. Navigate to My Forms.\n2. Delete form."])
    wb.save(xlsx_path)

    layout, cases = load_spreadsheet_cases(xlsx_path, sheet_name="Tests", row_filter={2, 4})
    assert layout.has_header is True
    assert [c.row_number for c in cases] == [2, 4]
    assert layout.result_col == 3
    assert layout.summary_col == 4

    save_spreadsheet_updates(
        xlsx_path,
        xlsx_path,
        layout,
        {
            (0, layout.result_col): "Result",
            (0, layout.summary_col): "Summary",
            (1, layout.result_col): "SUCCESS",
            (1, layout.summary_col): "Logged in.",
        },
    )
    wb2 = openpyxl.load_workbook(xlsx_path)
    ws2 = wb2["Tests"]
    assert ws2.cell(1, 4).value == "Result"
    assert ws2.cell(1, 5).value == "Summary"
    assert ws2.cell(2, 4).value == "SUCCESS"
    assert ws2.cell(2, 5).value == "Logged in."
    wb2.close()

    # 2. CSV
    csv_path = tmp_path / "cases.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["Feature", "Instruction", "Result", "Summary"])
        w.writerow(["Login", "1. Open site and log in.", "", ""])

    csv_layout, csv_cases = load_spreadsheet_cases(csv_path)
    assert csv_layout.result_col == 2
    assert csv_layout.summary_col == 3
    assert len(csv_cases) == 1
    save_spreadsheet_updates(
        csv_path,
        csv_path,
        csv_layout,
        {(1, 2): "BLOCKED", (1, 3): "Missing credentials"},
    )
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.reader(f))
    assert rows[1][2:] == ["BLOCKED", "Missing credentials"]


@pytest.mark.asyncio
async def test_batch_runner_executes_cases_and_masks_passwords_in_xlsx(tmp_path: Path) -> None:
    server, base_url = _start_batch_mock_site()
    try:
        xlsx_path = tmp_path / "batch_run.xlsx"
        wb = openpyxl.Workbook()
        ws = wb.active
        ws.title = "Suite"
        ws.append(["Feature", "Title", "Instruction"])
        ws.append(
            [
                "Login",
                "Row 2 login",
                "1. Open site.\n2. Enter 'admin@fastlane.com' in Email.\n3. Enter 'Fastlane$12345' in Password.\n4. Click Log in.",
            ]
        )
        ws.append(
            [
                "Missing",
                "Row 3 missing button",
                "1. Open site.\n2. Click 'Nonexistent Action Button'.",
            ]
        )
        wb.save(xlsx_path)

        cfg = load_config(
            env={
                "NAVFORMS_URL": f"{base_url}/login",
                "OLLAMA_MODEL": "glm-5.3-flash:cloud",
                "NAVFORMS_HEADLESS": "true",
                "VISION_ENABLED": "false",
            }
        )

        class _BatchLLM:
            async def list(self) -> Any:
                return {"models": [{"model": "glm-5.3-flash:cloud"}]}

            async def chat(self, **kwargs: Any) -> Any:
                prompt = "\n".join(str(m.get("content", "")) for m in kwargs["messages"] if m.get("role") == "user")
                if "Row 3 missing button" in prompt or "Nonexistent Action Button" in prompt:
                    return {
                        "model": "mock",
                        "message": {
                            "content": json.dumps(
                                {
                                    "action": "CLICK",
                                    "parameters": {"target": {"role": "button", "name": "Nonexistent Action Button"}},
                                    "reason": "Try clicking missing button",
                                    "expected_result": "Page updates",
                                }
                            )
                        },
                    }
                if "Title: Dashboard" in prompt:
                    return {
                        "model": "mock",
                        "message": {
                            "content": json.dumps(
                                {
                                    "action": "FINISH",
                                    "parameters": {"summary": "Logged in as admin@fastlane.com.", "outcome": "success"},
                                    "reason": "Dashboard loaded",
                                    "expected_result": "Done",
                                }
                            )
                        },
                    }
                if "Field contains 'admin@fastlane.com'" not in prompt:
                    return {
                        "model": "mock",
                        "message": {
                            "content": json.dumps(
                                {
                                    "action": "FILL",
                                    "parameters": {"target": {"label": "Email"}, "value": "admin@fastlane.com"},
                                    "reason": "Enter email",
                                    "expected_result": "Email filled",
                                }
                            )
                        },
                    }
                if "Protected password field populated" not in prompt:
                    return {
                        "model": "mock",
                        "message": {
                            "content": json.dumps(
                                {
                                    "action": "FILL",
                                    "parameters": {"target": {"label": "Password"}, "value": "Fastlane$12345"},
                                    "reason": "Enter password",
                                    "expected_result": "Password filled",
                                }
                            )
                        },
                    }
                return {
                    "model": "mock",
                    "message": {
                        "content": json.dumps(
                            {
                                "action": "CLICK",
                                "parameters": {"target": {"role": "button", "name": "Log in"}},
                                "reason": "Submit login",
                                "expected_result": "Dashboard loads",
                            }
                        )
                    },
                }

        buf = io.StringIO()
        console = Console(file=buf, force_terminal=False, width=120)
        app = BrowserAgentApplication(
            cfg,
            llm_client=LLMClient(cfg, client=_BatchLLM()),
            console=console,
            reports_dir=tmp_path / "reports",
            screenshots_dir=tmp_path / "screenshots",
            max_steps=10,
        )

        out_xlsx = tmp_path / "batch_out.xlsx"
        async with app:
            batch_res = await app.execute_batch(xlsx_path, output_path=out_xlsx)

        assert batch_res.total_cases == 2
        assert batch_res.succeeded == 1
        assert batch_res.blocked == 1
        assert out_xlsx.is_file()
        # Batch cleanup removes screenshots directory automatically once the sheet completes
        assert not (tmp_path / "screenshots").exists()

        # Verify updated spreadsheet cells
        wb_out = openpyxl.load_workbook(out_xlsx)
        ws_out = wb_out["Suite"]
        assert ws_out.cell(1, 4).value == "Result"
        assert ws_out.cell(1, 5).value == "Summary"
        assert ws_out.cell(1, 6).value == "Playwright Steps"
        assert ws_out.cell(1, 7).value == "Playwright Result"
        assert ws_out.cell(2, 4).value == "SUCCESS"
        original_row2_summary = str(ws_out.cell(2, 5).value)
        assert "Logged in as admin@fastlane.com" in original_row2_summary
        row2_steps = parse_playwright_steps_json(str(ws_out.cell(2, 6).value or ""))
        assert row2_steps is not None and len(row2_steps) >= 3
        assert not (ws_out.cell(2, 7).value or "")
        assert ws_out.cell(3, 4).value == "BLOCKED"
        assert not (ws_out.cell(3, 6).value or "")
        assert "Fastlane$12345" not in original_row2_summary
        wb_out.close()

        # Verify password never leaked into terminal logs or JSON reports
        assert "Fastlane$12345" not in buf.getvalue()
        rep_json = Path(batch_res.outcomes[0].json_report).read_text(encoding="utf-8")
        assert "Fastlane$12345" not in rep_json.split('"instruction"', 1)[-1].split('"started_at"', 1)[-1]

        # Re-run the updated workbook: Row 2 (SUCCESS + Playwright Steps) MUST replay with 0 LLM calls,
        # while Row 3 (BLOCKED) still uses the LLM.
        class _ReplayVerifyingLLM:
            def __init__(self) -> None:
                self.calls: list[str] = []

            async def list(self) -> Any:
                return {"models": [{"model": "glm-5.3-flash:cloud"}]}

            async def chat(self, **kwargs: Any) -> Any:
                prompt = "\n".join(str(m.get("content", "")) for m in kwargs["messages"] if m.get("role") == "user")
                self.calls.append(prompt)
                if "admin@fastlane.com" in prompt:
                    raise AssertionError("LLM must NOT be called for Row 2 when Playwright Replay applies!")
                return {
                    "model": "mock",
                    "message": {
                        "content": json.dumps(
                            {
                                "action": "CLICK",
                                "parameters": {"target": {"role": "button", "name": "Nonexistent Action Button"}},
                                "reason": "Try clicking missing button",
                                "expected_result": "Page updates",
                            }
                        )
                    },
                }

        replay_llm = _ReplayVerifyingLLM()
        app2 = BrowserAgentApplication(
            cfg,
            llm_client=LLMClient(cfg, client=replay_llm),
            console=Console(file=io.StringIO(), force_terminal=False, width=120),
            reports_dir=tmp_path / "reports2",
            screenshots_dir=tmp_path / "screenshots2",
            max_steps=10,
        )
        async with app2:
            rerun_res = await app2.execute_batch(out_xlsx)

        assert rerun_res.replayed_count == 1
        assert rerun_res.llm_count == 1
        assert rerun_res.outcomes[0].execution_mode == "Playwright Replay"
        assert rerun_res.outcomes[0].status.value == "SUCCESS"
        assert rerun_res.outcomes[1].execution_mode == "AI Agent"
        assert replay_llm.calls and all("Nonexistent Action Button" in c for c in replay_llm.calls)
        assert not (tmp_path / "screenshots2").exists()

        # Verify Playwright Replay updated Playwright Result without altering AI Agent's Result or Summary
        wb_replayed = openpyxl.load_workbook(out_xlsx)
        ws_replayed = wb_replayed["Suite"]
        assert ws_replayed.cell(2, 4).value == "SUCCESS"
        assert ws_replayed.cell(2, 5).value == original_row2_summary
        assert ws_replayed.cell(2, 7).value == "SUCCESS"
        wb_replayed.close()
    finally:
        server.shutdown()
        server.server_close()


def test_resolve_batch_file_prefers_selected_filename(tmp_path: Path) -> None:
    """Verify BATCH_FILE resolution picks the named file even when multiple spreadsheets exist."""
    sheet_a = tmp_path / "suite_a.ods"
    sheet_b = tmp_path / "suite_b.xlsx"
    nested_dir = tmp_path / "testcases"
    nested_dir.mkdir()
    sheet_c = nested_dir / "suite_c.csv"

    sheet_a.write_bytes(b"a")
    sheet_b.write_bytes(b"b")
    sheet_c.write_text("Instruction\nOpen home\n", encoding="utf-8")

    assert resolve_batch_file("suite_b.xlsx", tmp_path) == sheet_b
    assert resolve_batch_file('"suite_c.csv"', tmp_path) == sheet_c

    with pytest.raises(SpreadsheetError, match="not found"):
        resolve_batch_file("missing_suite.ods", tmp_path)
