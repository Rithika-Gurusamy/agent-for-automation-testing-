"""End-to-End tests for Module 5 Terminal Interface, Reporting, and Integration.

Covers TEST 1 through TEST 7 against a local mock web application, plus
`python main.py` CLI startup/exit, live Rich logging, secret redaction,
checkpoint screenshot management, and JSON/Markdown report generation.
"""

from __future__ import annotations

import io
import json
import os
import subprocess
import sys
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Thread
from typing import Any, Callable

import pytest
from rich.console import Console

from core.config import REDACTED_PLACEHOLDER, load_config
from core.llm_client import LLMClient
from main import BrowserAgentApplication
from reporting import ReportStatus


def _start_e2e_mock_site() -> tuple[ThreadingHTTPServer, str, dict[str, Any]]:
    """Local stateful website supporting landing, login, forms, form editing, and no-op button."""
    state: dict[str, Any] = {
        "email": "e2e@example.com",
        "password": "e2e-top-secret-password",
        "api_key": "sk-e2e-hosted-api-secret",
        "session": "e2e-session-cookie-val",
        "forms": [
            {"id": 1, "name": "Booking Form", "status": "Active", "copies": 0},
            {"id": 2, "name": "Contact Form", "status": "Draft", "copies": 0},
        ],
    }

    class E2EHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def _send_html(self, html: str, *, status: int = 200, cookie: str | None = None) -> None:
            body = html.encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            if cookie:
                self.send_header("Set-Cookie", cookie)
            self.end_headers()
            self.wfile.write(body)

        def _authed(self) -> bool:
            return f"sid={state['session']}" in self.headers.get("Cookie", "")

        def do_GET(self) -> None:
            if self.path == "/":
                self._send_html(
                    """<!doctype html>
<html>
<head><title>E2E Portal Home</title></head>
<body>
  <header><a href="/login">Go to Login</a></header>
  <main><h1>Welcome to E2E Portal</h1></main>
</body>
</html>"""
                )
                return

            if self.path == "/login":
                self._send_html(
                    """<!doctype html>
<html>
<head><title>E2E Login</title></head>
<body>
  <main>
    <h1>Sign In</h1>
    <form method="POST" action="/login">
      <label for="email">Email</label>
      <input id="email" name="email" type="email" />
      <label for="password">Password</label>
      <input id="password" name="password" type="password" />
      <button type="submit">Sign In</button>
    </form>
  </main>
</body>
</html>"""
                )
                return

            if not self._authed():
                self.send_response(302)
                self.send_header("Location", "/login")
                self.end_headers()
                return

            if self.path == "/dashboard":
                self._send_html(
                    """<!doctype html>
<html>
<head><title>E2E Dashboard</title></head>
<body>
  <nav>
    <a href="/dashboard">Dashboard</a>
    <a href="/forms">My Forms</a>
  </nav>
  <main>
    <h1>Workspace Overview</h1>
    <button id="noop-btn" type="button" onclick="window.__noopClicks = (window.__noopClicks || 0) + 1;">Refresh Widget</button>
    <button id="real-btn" type="button" onclick="document.getElementById('widget-status').textContent='Widget Updated';">Sync Now</button>
    <div id="widget-status">Idle</div>
  </main>
</body>
</html>"""
                )
                return

            if self.path == "/forms":
                rows = "\n".join(
                    f"""<tr>
                      <td>{f['name']}</td>
                      <td>{f['status']}</td>
                      <td>
                        <button type="button" onclick="dup({f['id']})">Duplicate</button>
                        <a href="/forms/edit?id={f['id']}">Open</a>
                      </td>
                    </tr>"""
                    for f in state["forms"]
                )
                self._send_html(
                    f"""<!doctype html>
<html>
<head><title>My Forms</title></head>
<body>
  <nav>
    <a href="/dashboard">Dashboard</a>
    <a href="/forms">My Forms</a>
  </nav>
  <main>
    <h1>My Forms</h1>
    <table><tbody>{rows}</tbody></table>
  </main>
  <script>
    async function dup(id) {{
      await fetch('/api/dup?id=' + id, {{ method: 'POST' }});
      window.location.reload();
    }}
  </script>
</body>
</html>"""
                )
                return

            if self.path.startswith("/forms/edit"):
                self._send_html(
                    """<!doctype html>
<html>
<head><title>Edit Booking Form</title></head>
<body>
  <nav><a href="/forms">My Forms</a></nav>
  <main>
    <h1>Booking Form Settings</h1>
    <form method="POST" action="/forms/edit">
      <label for="notes">Booking Instructions</label>
      <input id="notes" name="notes" type="text" placeholder="Enter instructions" />
      <label for="visibility">Visibility</label>
      <select id="visibility" name="visibility">
        <option value="Private">Private</option>
        <option value="Public">Public</option>
      </select>
      <button type="submit">Update Form</button>
    </form>
    <div id="save-banner"></div>
  </main>
</body>
</html>"""
                )
                return

            self.send_response(404)
            self.end_headers()

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length).decode("utf-8")
            data = urllib.parse.parse_qs(raw)

            if self.path == "/login":
                email = (data.get("email") or [""])[0]
                pw = (data.get("password") or [""])[0]
                if email == state["email"] and pw == state["password"]:
                    self.send_response(303)
                    self.send_header("Location", "/dashboard")
                    self.send_header("Set-Cookie", f"sid={state['session']}; Path=/; HttpOnly")
                    self.end_headers()
                    return
                self.send_response(303)
                self.send_header("Location", "/login")
                self.end_headers()
                return

            if not self._authed():
                self.send_response(401)
                self.end_headers()
                return

            if self.path.startswith("/api/dup"):
                qs = urllib.parse.parse_qs(urllib.parse.urlsplit(self.path).query)
                fid = int((qs.get("id") or ["1"])[0])
                src = next((f for f in state["forms"] if f["id"] == fid), state["forms"][0])
                new_id = max(f["id"] for f in state["forms"]) + 1
                state["forms"].append(
                    {
                        "id": new_id,
                        "name": f"Copy of {src['name']}",
                        "status": "Draft",
                        "copies": 0,
                    }
                )
                body = json.dumps({"ok": True}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return

            if self.path == "/forms/edit":
                self._send_html(
                    """<!doctype html>
<html>
<head><title>Booking Form Saved</title></head>
<body>
  <nav><a href="/forms">My Forms</a></nav>
  <main><h1>Booking Form Saved</h1><p>Changes saved successfully.</p></main>
</body>
</html>"""
                )
                return

            self.send_response(404)
            self.end_headers()

    server = ThreadingHTTPServer(("127.0.0.1", 0), E2EHandler)
    port = server.server_address[1]
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, f"http://127.0.0.1:{port}", state


class _ScriptedLLM:
    def __init__(self, fn: Callable[[str], dict[str, Any]]) -> None:
        self._fn = fn

    async def chat(self, **kwargs: Any) -> Any:
        msgs = kwargs.get("messages", [])
        prompt = "\n".join(str(m.get("content", "")) for m in msgs if m.get("role") == "user")
        return {"model": kwargs.get("model", "mock"), "message": {"content": json.dumps(self._fn(prompt))}}

    async def list(self) -> Any:
        return {"models": [{"model": "qwen2.5:7b"}]}


@pytest.fixture()
def e2e_site():
    server, base_url, state = _start_e2e_mock_site()
    try:
        yield base_url, state
    finally:
        server.shutdown()
        server.server_close()


def _build_app(
    base_url: str,
    state: dict[str, Any],
    decide_fn: Callable[[str], dict[str, Any]],
    tmp_path: Path,
) -> tuple[BrowserAgentApplication, io.StringIO]:
    cfg = load_config(
        env={
            "NAVFORMS_URL": base_url,
            "NAVFORMS_EMAIL": state["email"],
            "NAVFORMS_PASSWORD": state["password"],
            "OLLAMA_HOST": "http://127.0.0.1:11434",
            "OLLAMA_API_KEY": state["api_key"],
            "OLLAMA_MODEL": "qwen2.5:7b",
            "NAVFORMS_HEADLESS": "true",
            "VISION_ENABLED": "false",
        }
    )
    buf = io.StringIO()
    console = Console(file=buf, force_terminal=False, width=120)
    llm = LLMClient(cfg, client=_ScriptedLLM(decide_fn))
    app = BrowserAgentApplication(
        cfg,
        llm_client=llm,
        console=console,
        reports_dir=tmp_path / "reports",
        screenshots_dir=tmp_path / "screenshots",
        max_steps=15,
    )
    return app, buf


@pytest.mark.asyncio
async def test_e2e_1_to_4_title_login_navigation_and_form_interaction(
    e2e_site,
    tmp_path: Path,
) -> None:
    base_url, state = e2e_site

    # TEST 1: Open website and identify its page title
    def decide_t1(prompt: str) -> dict[str, Any]:
        if "Title: E2E Portal Home" in prompt:
            return {
                "action": "FINISH",
                "parameters": {"summary": "Identified page title: E2E Portal Home", "outcome": "success"},
                "reason": "Observed page title in perception.",
                "expected_result": "Report title.",
            }
        return {"action": "WAIT", "parameters": {"seconds": 0.2}, "reason": "Wait", "expected_result": "Loaded"}

    app1, buf1 = _build_app(base_url, state, decide_t1, tmp_path)
    async with app1:
        report1, json1, md1 = await app1.execute_instruction("Open the website and identify its page title.")
    assert report1.status == ReportStatus.SUCCESS
    assert "E2E Portal Home" in report1.summary
    assert json1.is_file() and md1.is_file()
    assert state["password"] not in buf1.getvalue()
    assert state["api_key"] not in buf1.getvalue()

    # TEST 2 + TEST 3 + TEST 4: Navigate to login, authenticate, go to My Forms, open & edit Booking Form
    def decide_t234(prompt: str) -> dict[str, Any]:
        if "Title: E2E Portal Home" in prompt:
            return {
                "action": "CLICK",
                "parameters": {"target": {"role": "link", "name": "Go to Login"}},
                "reason": "Navigate to login page.",
                "expected_result": "Login page opens.",
            }
        if "Title: E2E Login" in prompt:
            if "credential_field': 'email'" not in prompt:
                return {
                    "action": "FILL",
                    "parameters": {"target": {"label": "Email"}, "credential_field": "email"},
                    "reason": "Fill email.",
                    "expected_result": "Email filled.",
                }
            if "Protected password field populated" not in prompt:
                return {
                    "action": "FILL",
                    "parameters": {"target": {"label": "Password"}, "credential_field": "password"},
                    "reason": "Fill password securely.",
                    "expected_result": "Password filled.",
                }
            return {
                "action": "CLICK",
                "parameters": {"target": {"role": "button", "name": "Sign In"}},
                "reason": "Submit login.",
                "expected_result": "Dashboard loads.",
            }
        if "Title: E2E Dashboard" in prompt:
            return {
                "action": "CLICK",
                "parameters": {"target": {"role": "link", "name": "My Forms"}},
                "reason": "Navigate to My Forms.",
                "expected_result": "My Forms loads.",
            }
        if "Title: My Forms" in prompt:
            return {
                "action": "CLICK",
                "parameters": {"target": {"role": "link", "name": "Open", "container_text": "Booking Form"}},
                "reason": "Open Booking Form for editing.",
                "expected_result": "Edit Booking Form opens.",
            }
        if "Title: Edit Booking Form" in prompt:
            if "Field contains 'Arrive 15m early'" not in prompt:
                return {
                    "action": "FILL",
                    "parameters": {"target": {"label": "Booking Instructions"}, "value": "Arrive 15m early"},
                    "reason": "Enter booking instructions.",
                    "expected_result": "Instructions populated.",
                }
            if "selected_value='Public'" not in prompt and "Public" not in prompt.split("Recent Completed Actions:")[-1]:
                return {
                    "action": "SELECT",
                    "parameters": {"target": {"label": "Visibility"}, "value": "Public"},
                    "reason": "Set visibility to Public.",
                    "expected_result": "Visibility set to Public.",
                }
            return {
                "action": "CLICK",
                "parameters": {"target": {"role": "button", "name": "Update Form"}},
                "reason": "Save Booking Form changes.",
                "expected_result": "Booking Form Saved page appears.",
            }
        if "Title: Booking Form Saved" in prompt:
            return {
                "action": "FINISH",
                "parameters": {
                    "summary": "Authenticated, navigated to My Forms, updated Booking Form, and verified save.",
                    "outcome": "success",
                },
                "reason": "Booking Form Saved confirmation observed.",
                "expected_result": "Done.",
            }
        return {"action": "FINISH", "parameters": {"summary": "Unexpected", "outcome": "blocked"}, "reason": "Stop", "expected_result": "Stop"}

    app2, buf2 = _build_app(base_url, state, decide_t234, tmp_path)
    async with app2:
        report2, json2, md2 = await app2.execute_instruction(
            "Go to login, authenticate, navigate to My Forms, open the Booking Form, set instructions and visibility to Public, and save."
        )

    assert report2.status == ReportStatus.SUCCESS
    assert len(report2.verified_actions) >= 7
    assert any(s.checkpoint == "navigation" and s.path for s in report2.screenshots)
    # Sensitive login page must NOT have a saved screenshot file
    login_shots = [s for s in report2.screenshots if s.url.endswith("/login") and s.path is not None]
    assert login_shots == []
    # Secrets and session cookies must never appear in logs or report files
    all_output = buf2.getvalue() + json2.read_text(encoding="utf-8") + md2.read_text(encoding="utf-8")
    assert state["password"] not in all_output
    assert state["api_key"] not in all_output
    assert state["session"] not in all_output


@pytest.mark.asyncio
async def test_e2e_5_to_7_missing_ambiguous_unverified_recovery_and_multistep_task(
    e2e_site,
    tmp_path: Path,
) -> None:
    base_url, state = e2e_site

    # TEST 5: Missing element stops honestly with BLOCKED report and failure screenshot
    def decide_missing(_prompt: str) -> dict[str, Any]:
        return {
            "action": "CLICK",
            "parameters": {"target": {"role": "button", "name": "Missing Button XYZ"}},
            "reason": "Click missing control.",
            "expected_result": "Action happens.",
        }

    app_missing, _ = _build_app(base_url, state, decide_missing, tmp_path)
    async with app_missing:
        rep_missing, _, _ = await app_missing.execute_instruction(
            "Click Missing Button XYZ",
            start_url=f"{base_url}/login",
            auto_login=True,
        )
    assert rep_missing.status == ReportStatus.BLOCKED
    assert len(rep_missing.failed_actions) >= 1
    assert rep_missing.recovery_attempts >= 1
    assert any(s.checkpoint == "failure" and s.path for s in rep_missing.screenshots)

    # TEST 6 & TEST 7: Recover when action produces no expected result + ambiguous element + multi-step duplicate
    def decide_recover_and_duplicate(prompt: str) -> dict[str, Any]:
        if "Title: E2E Dashboard" in prompt:
            if "Widget Updated" in prompt:
                return {
                    "action": "CLICK",
                    "parameters": {"target": {"role": "link", "name": "My Forms"}},
                    "reason": "Navigate to My Forms.",
                    "expected_result": "My Forms opens.",
                }
            if "no URL, DOM, dialog, or visible text change was observed" in prompt:
                return {
                    "action": "CLICK",
                    "parameters": {"target": {"role": "button", "name": "Sync Now"}},
                    "reason": "Refresh Widget produced no observable change; use Sync Now instead.",
                    "expected_result": "Widget Updated appears.",
                }
            return {
                "action": "CLICK",
                "parameters": {"target": {"role": "button", "name": "Refresh Widget"}},
                "reason": "Try refreshing widget first.",
                "expected_result": "Widget state updates.",
            }

        if "Title: My Forms" in prompt:
            if "Copy of Booking Form" in prompt:
                return {
                    "action": "FINISH",
                    "parameters": {
                        "summary": "Recovered from no-op and ambiguous controls, duplicated Booking Form, and verified Copy of Booking Form.",
                        "outcome": "success",
                    },
                    "reason": "Copy of Booking Form is present in DOM.",
                    "expected_result": "Complete.",
                }
            if "Ambiguous target" in prompt:
                return {
                    "action": "CLICK",
                    "parameters": {
                        "target": {"role": "button", "name": "Duplicate", "container_text": "Booking Form"}
                    },
                    "reason": "Disambiguate Duplicate button using Booking Form row.",
                    "expected_result": "Copy of Booking Form created.",
                }
            return {
                "action": "CLICK",
                "parameters": {"target": "Duplicate"},
                "reason": "Click Duplicate.",
                "expected_result": "Form duplicated.",
            }

        return {"action": "FINISH", "parameters": {"summary": "Blocked", "outcome": "blocked"}, "reason": "Stop", "expected_result": "Stop"}

    app_rec, buf_rec = _build_app(base_url, state, decide_recover_and_duplicate, tmp_path)
    async with app_rec:
        rep_rec, json_rec, md_rec = await app_rec.execute_instruction(
            "Sync dashboard widget, go to My Forms, duplicate Booking Form, and verify the duplicate.",
            start_url=f"{base_url}/login",
            auto_login=True,
        )

    assert rep_rec.status == ReportStatus.SUCCESS
    assert rep_rec.recovery_attempts == 2  # 1 no-op click recovery + 1 ambiguity recovery
    assert any(f["name"] == "Copy of Booking Form" for f in state["forms"])
    assert "[OBSERVE]" in buf_rec.getvalue()
    assert "[REASON]" in buf_rec.getvalue()
    assert "[ACTION]" in buf_rec.getvalue()
    assert "[VERIFY]" in buf_rec.getvalue()
    assert "[RECOVERY]" in buf_rec.getvalue()
    assert json_rec.is_file() and md_rec.is_file()


def test_cli_python_main_banner_and_clean_exit(tmp_path: Path) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text(
        "\n".join(
            [
                "NAVFORMS_URL=https://example.com",
                "OLLAMA_HOST=http://127.0.0.1:11434",
                "OLLAMA_MODEL=qwen2.5:7b",
                "NAVFORMS_HEADLESS=true",
                "VISION_ENABLED=false",
            ]
        ),
        encoding="utf-8",
    )

    proc = subprocess.run(
        [sys.executable, "main.py", "--env-file", str(env_file)],
        input="exit\n",
        text=True,
        capture_output=True,
        cwd=Path(__file__).resolve().parent.parent,
        timeout=20,
        env={**os.environ, "PYTHONIOENCODING": "utf-8"},
    )
    assert proc.returncode == 0
    assert "AUTONOMOUS BROWSER AGENT" in proc.stdout
    assert "AI Model: qwen2.5:7b" in proc.stdout
    assert "Vision: Disabled" in proc.stdout
    assert "Browser: Chromium" in proc.stdout
    assert "Mode: Headless" in proc.stdout
    assert "Enter your instruction:" in proc.stdout
    assert REDACTED_PLACEHOLDER not in proc.stderr
