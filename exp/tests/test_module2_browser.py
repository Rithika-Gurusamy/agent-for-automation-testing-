"""Tests for Module 2 BrowserController against a local mock HTML web application."""

from __future__ import annotations

import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Thread
from typing import Any

import pytest

from browser.browser_actions import BrowserAction, BrowserActionType, ElementReference, ScrollDirection
from browser.browser_controller import BrowserController
from browser.browser_state import (
    ActionValidationError,
    AmbiguousElementError,
    BrowserCrashError,
    BrowserTimeoutError,
    DetachedElementError,
    ElementNotFoundError,
    PageClosedError,
    UnauthorizedNavigationError,
)
from core.config import load_config


def _start_mock_webapp() -> tuple[ThreadingHTTPServer, str]:
    """Spin up a stateful local HTML app with login, cookies, forms, dialogs, and popups."""
    app_state = {
        "forms": [
            {"id": 1, "name": "Booking Form", "status": "Active"},
            {"id": 2, "name": "Feedback Form", "status": "Draft"},
        ],
        "session_token": "sess-cookie-xyz-789",
    }

    class MockWebAppHandler(BaseHTTPRequestHandler):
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

        def _is_authenticated(self) -> bool:
            cookie_header = self.headers.get("Cookie", "")
            return f"session={app_state['session_token']}" in cookie_header

        def do_GET(self) -> None:
            if self.path == "/" or self.path == "/login":
                self._send_html(
                    """<!doctype html>
<html>
<head><title>NavForms Login</title></head>
<body>
  <main>
    <h1>Sign in to NavForms</h1>
    <form method="POST" action="/login">
      <label for="email">Email Address</label>
      <input id="email" name="email" type="email" placeholder="you@example.com" />

      <label for="password">Password</label>
      <input id="password" name="password" type="password" placeholder="Enter password" />

      <label><input id="remember" type="checkbox" name="remember" /> Remember me</label>
      <button type="submit">Sign In</button>
    </form>
  </main>
</body>
</html>"""
                )
                return

            if self.path == "/forms":
                if not self._is_authenticated():
                    self.send_response(302)
                    self.send_header("Location", "/login")
                    self.end_headers()
                    return

                rows_html = "\n".join(
                    f"""
                    <tr data-form-id="{form['id']}">
                      <td>{form['name']}</td>
                      <td>{form['status']}</td>
                      <td>
                        <button type="button" onclick="duplicateForm({form['id']})">Duplicate</button>
                        <button type="button" onclick="deleteForm({form['id']})">Delete</button>
                      </td>
                    </tr>
                    """
                    for form in app_state["forms"]
                )
                self._send_html(
                    f"""<!doctype html>
<html>
<head><title>My Forms</title></head>
<body style="min-height: 2000px;">
  <nav>
    <a href="/forms">My Forms</a>
    <a href="/popup" target="_blank">Open Preview Tab</a>
    <a href="https://untrusted.example.org/phish" target="_blank">Untrusted External Popup</a>
  </nav>
  <main>
    <h1>My Forms</h1>
    <label for="status-filter">Status Filter</label>
    <select id="status-filter" name="status">
      <option value="all">All</option>
      <option value="active">Active</option>
      <option value="draft">Draft</option>
    </select>

    <input id="search-input" placeholder="Search forms..." onkeydown="if(event.key==='Enter') document.getElementById('search-status').textContent='Searched: ' + this.value;" />
    <div id="search-status"></div>

    <table>
      <thead><tr><th>Name</th><th>Status</th><th>Actions</th></tr></thead>
      <tbody id="forms-body">{rows_html}</tbody>
    </table>

    <div id="dynamic-zone">
      <button id="vanish-btn" type="button" onclick="this.remove()">Vanish On Click</button>
    </div>

    <div id="dialog-result"></div>
    <button type="button" onclick="alert('Saved successfully'); document.getElementById('dialog-result').textContent='alert-ok';">Show Alert</button>
    <button type="button" onclick="const ok = confirm('Delete everything?'); document.getElementById('dialog-result').textContent = ok ? 'confirmed-delete' : 'cancelled-delete';">Trigger Confirm</button>
  </main>
  <script>
    async function duplicateForm(id) {{
      await fetch('/api/duplicate?id=' + id, {{ method: 'POST' }});
      window.location.reload();
    }}
    function deleteForm(id) {{
      if (confirm('Permanently delete form #' + id + '?')) {{
        document.getElementById('dialog-result').textContent = 'deleted-' + id;
      }} else {{
        document.getElementById('dialog-result').textContent = 'delete-cancelled-' + id;
      }}
    }}
  </script>
</body>
</html>"""
                )
                return

            if self.path == "/popup":
                self._send_html(
                    "<!doctype html><html><head><title>Form Preview</title></head>"
                    "<body><h1>Preview Page</h1><button>Close Preview</button></body></html>"
                )
                return

            if self.path == "/redirect-outside":
                self.send_response(302)
                self.send_header("Location", "https://example.org/outside")
                self.end_headers()
                return

            self.send_response(404)
            self.end_headers()

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            _ = self.rfile.read(length)
            if self.path == "/login":
                self.send_response(303)
                self.send_header("Location", "/forms")
                self.send_header(
                    "Set-Cookie",
                    f"session={app_state['session_token']}; Path=/; HttpOnly",
                )
                self.end_headers()
                return

            if self.path.startswith("/api/duplicate"):
                if not self._is_authenticated():
                    self.send_response(401)
                    self.end_headers()
                    return
                next_id = len(app_state["forms"]) + 1
                app_state["forms"].append(
                    {"id": next_id, "name": "Copy of Booking Form", "status": "Draft"}
                )
                body = json.dumps({"ok": True}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return

            self.send_response(404)
            self.end_headers()

    server = ThreadingHTTPServer(("127.0.0.1", 0), MockWebAppHandler)
    port = server.server_address[1]
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, f"http://127.0.0.1:{port}"


@pytest.fixture()
def mock_webapp():
    server, base_url = _start_mock_webapp()
    try:
        yield base_url
    finally:
        server.shutdown()
        server.server_close()


@pytest.mark.asyncio
async def test_browser_lifecycle_login_session_and_interactions(
    mock_webapp: str,
    tmp_path: Path,
) -> None:
    secret_pw = "super-secret-login-pw"
    cfg = load_config(
        env={
            "NAVFORMS_URL": mock_webapp,
            "NAVFORMS_EMAIL": "bot@example.com",
            "NAVFORMS_PASSWORD": secret_pw,
            "OLLAMA_MODEL": "qwen2.5:7b",
            "VISION_ENABLED": "false",
            "NAVFORMS_HEADLESS": "true",
            "NAVFORMS_SLOW_MO": "0",
        }
    )

    async with BrowserController(cfg) as browser:
        assert browser.is_running is True

        nav_res = await browser.navigate(f"{mock_webapp}/login")
        assert nav_res.success is True
        assert nav_res.page_title == "NavForms Login"
        assert (await browser.get_current_url()).endswith("/login")

        # Verify dynamic DOM indexing + ARIA snapshot without exposing password/cookies
        elements = await browser.capture_interactive_elements()
        assert len(elements) >= 4
        aria = await browser.get_aria_snapshot()
        assert "Sign In" in aria

        # Fill using label / placeholder / configured credential (secret masked!)
        await browser.fill_configured_credential({"label": "Email Address"}, "email")
        pw_res = await browser.fill_configured_credential({"placeholder": "Enter password"}, "password")
        assert secret_pw not in pw_res.message
        assert "***REDACTED***" in pw_res.message

        await browser.check({"label": "Remember me"})
        await browser.uncheck({"label": "Remember me"})
        await browser.check({"label": "Remember me"})

        # Click Sign In and verify session cookie persists onto /forms
        await browser.click({"role": "button", "name": "Sign In"})
        await browser.wait(0.2)
        assert (await browser.get_current_url()).endswith("/forms")

        state = await browser.get_state()
        assert state.page_title == "My Forms"
        assert "cookie" not in repr(state).lower()
        assert secret_pw not in repr(state)

        # Select dropdown option, press Enter in search box, scroll, reload, go_back
        sel_res = await browser.select_option({"label": "Status Filter"}, "Active")
        assert sel_res.success is True

        await browser.fill({"placeholder": "Search forms..."}, "booking")
        await browser.press({"placeholder": "Search forms..."}, "Enter")
        await browser.scroll(ScrollDirection.DOWN)
        await browser.scroll("top")

        shot_path = tmp_path / "forms.png"
        png_bytes = await browser.take_screenshot(path=shot_path)
        assert png_bytes.startswith(b"\x89PNG")
        assert shot_path.is_file()

        await browser.reload()
        assert (await browser.get_current_url()).endswith("/forms")

        await browser.go_back()
        assert (await browser.get_current_url()).endswith("/login")

    assert browser.is_running is False


@pytest.mark.asyncio
async def test_ambiguity_detection_and_dynamic_ref_disambiguation(mock_webapp: str) -> None:
    async with BrowserController(authorized_urls=[mock_webapp], headless=True) as browser:
        await browser.navigate(f"{mock_webapp}/forms")
        # Wait: /forms redirects to /login without session cookie, so let's log in first
        await browser.fill({"label": "Email Address"}, "user@example.com")
        await browser.fill({"label": "Password"}, "pw", is_secret=True)
        await browser.click("Sign In")
        await browser.wait(0.2)

        # Both "Booking Form" and "Feedback Form" rows have a "Duplicate" button -> MUST detect ambiguity!
        with pytest.raises(AmbiguousElementError) as exc_info:
            await browser.click("Duplicate")
        assert len(exc_info.value.candidates) == 2

        # Disambiguate dynamically using container_text (no hardcoded CSS selector)
        await browser.click(
            ElementReference(role="button", name="Duplicate", container_text="Booking Form")
        )
        await browser.wait(0.3)

        # Verify duplicate row appeared on reload via dynamic capture
        elements = await browser.capture_interactive_elements()
        # Now there should be 3 rows (3 Duplicate buttons)
        dup_buttons = [e for e in elements if e.text == "Duplicate"]
        assert len(dup_buttons) == 3

        # Click via dynamically generated ref_id
        vanish_btn = next(e for e in elements if e.text == "Vanish On Click")
        await browser.click(vanish_btn.ref_id)

        # Attempting to click that same ref_id again must detect detachment
        with pytest.raises(DetachedElementError):
            await browser.click(vanish_btn.ref_id)

        # Unknown ref_id raises ElementNotFoundError
        with pytest.raises(ElementNotFoundError):
            await browser.click("e9999")


@pytest.mark.asyncio
async def test_security_navigation_policy_dialogs_and_popups(mock_webapp: str) -> None:
    # 1. Default without confirmation callback: confirm() dialogs MUST be dismissed safely
    async with BrowserController(authorized_urls=[mock_webapp], headless=True) as browser:
        await browser.navigate(f"{mock_webapp}/login")
        await browser.fill({"label": "Email Address"}, "user@example.com")
        await browser.fill({"label": "Password"}, "pw", is_secret=True)
        await browser.click("Sign In")
        await browser.wait(0.2)

        # Unauthorized external navigation is blocked before leaving origin
        with pytest.raises(UnauthorizedNavigationError):
            await browser.navigate("https://evil.example.com/steal")
        with pytest.raises(UnauthorizedNavigationError):
            await browser.navigate("javascript:alert(1)")
        with pytest.raises(UnauthorizedNavigationError):
            await browser.navigate(f"{mock_webapp}/redirect-outside")

        # Alert is accepted and recorded
        await browser.click("Show Alert")
        await browser.wait(0.1)
        # Confirm without callback is safely dismissed (NOT auto-accepted!)
        await browser.click("Trigger Confirm")
        await browser.wait(0.1)

        state = await browser.get_state()
        assert len(state.recent_dialogs) == 2
        assert state.recent_dialogs[0].accepted is True
        assert state.recent_dialogs[1].accepted is False
        assert state.recent_dialogs[1].handled_action == "dismissed_requires_confirmation"

        # Authorized popup tab opens and becomes active; can switch back
        await browser.click("Open Preview Tab")
        await browser.wait(0.2)
        popup_state = await browser.get_state()
        assert popup_state.current_url.endswith("/popup")
        assert len(popup_state.tabs) == 2

        await browser.switch_to_tab(0)
        assert (await browser.get_current_url()).endswith("/forms")

        # Unauthorized popup tab is automatically closed by popup security policy
        await browser.click("Untrusted External Popup")
        await browser.wait(0.4)
        after_blocked_popup = await browser.get_state()
        assert after_blocked_popup.current_url.endswith("/forms")

    # 2. With confirmation callback approving confirm dialog
    approved_prompts: list[str] = []

    async def confirm_cb(dialog) -> bool:
        approved_prompts.append(dialog.message)
        return True

    async with BrowserController(
        authorized_urls=[mock_webapp],
        headless=True,
        dialog_confirmation_callback=confirm_cb,
    ) as confirmed_browser:
        await confirmed_browser.navigate(f"{mock_webapp}/login")
        await confirmed_browser.fill({"label": "Email Address"}, "u@example.com")
        await confirmed_browser.fill({"label": "Password"}, "pw", is_secret=True)
        await confirmed_browser.click("Sign In")
        await confirmed_browser.wait(0.2)
        await confirmed_browser.click("Trigger Confirm")
        await confirmed_browser.wait(0.1)

        assert approved_prompts == ["Delete everything?"]
        st = await confirmed_browser.get_state()
        assert st.recent_dialogs[-1].accepted is True
        assert st.recent_dialogs[-1].handled_action == "accepted_confirmed"


@pytest.mark.asyncio
async def test_timeouts_unexpected_page_close_and_crash_errors(mock_webapp: str) -> None:
    browser = BrowserController(
        authorized_urls=[mock_webapp],
        headless=True,
        default_timeout_ms=400.0,
    )

    # Operating before launch returns BrowserCrashError
    with pytest.raises(BrowserCrashError):
        await browser.get_current_url()

    await browser.launch()
    try:
        await browser.navigate(f"{mock_webapp}/login")

        # Missing element times out / raises ElementNotFoundError cleanly
        with pytest.raises(ElementNotFoundError):
            await browser.click("Nonexistent Button")

        # Action validation rejects invalid waits/directions
        with pytest.raises(ActionValidationError):
            await browser.wait(999)
        with pytest.raises(ActionValidationError):
            await browser.scroll("diagonal")

        # Execute action dispatch works cleanly
        res = await browser.execute_action(
            BrowserAction(action=BrowserActionType.GET_CURRENT_URL)
        )
        assert isinstance(res, str) and res.endswith("/login")

        # Simulate unexpected page closure
        assert browser._active_page is not None
        await browser._active_page.close()
        with pytest.raises(PageClosedError):
            await browser.click("Sign In")

        # Recover page inside same BrowserContext
        recovered = await browser.recover_page()
        assert recovered.is_connected is True

        # Simulate Playwright timeout on slow locator wait
        assert browser._active_page is not None
        await browser._active_page.set_content("<button disabled>Disabled</button>")
        with pytest.raises(BrowserTimeoutError):
            await browser.click("Disabled")

        # Simulate browser crash / disconnect
        assert browser._browser is not None
        await browser._browser.close()
        with pytest.raises(BrowserCrashError):
            await browser.navigate(f"{mock_webapp}/login")
    finally:
        await browser.close()
