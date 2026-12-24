"""Tests for Module 3 Webpage Perception Engine across multiple HTML layouts."""

from __future__ import annotations

import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Thread
from typing import Any

import pytest

from perception.accessibility_inspector import AccessibilityInspector
from browser.browser_controller import BrowserController
from core.config import load_config
from perception.dom_inspector import DOMInspector
from perception.page_perception import PagePerceptionEngine
from core.vision_client import VisionClient
from perception.visual_perception import VisualPerception


def _start_multi_layout_site() -> tuple[ThreadingHTTPServer, str]:
    """Serve multiple distinct local HTML pages for perception testing."""

    class MultiLayoutHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def _send_html(self, html: str) -> None:
            body = html.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            if self.path == "/login":
                self._send_html(
                    """<!doctype html>
<html>
<head><title>Portal Login</title></head>
<body>
  <main>
    <h1>Welcome Back</h1>
    <form>
      <input type="hidden" name="csrf" value="secret-csrf-token" />
      <label for="email">Email</label>
      <input id="email" name="email" type="email" placeholder="name@company.com" required />

      <label for="pw">Password</label>
      <input id="pw" name="password" type="password" value="never-leak-this-password" required />

      <label><input id="rem" type="checkbox" /> Remember me</label>
      <button type="submit">Login</button>
      <button type="button" disabled>SSO Login</button>
    </form>
    <div style="display: none;">
      <button>Hidden Display None Button</button>
      <span>Secret Hidden Text</span>
    </div>
    <div style="visibility: hidden;">
      <a href="/secret">Hidden Visibility Link</a>
    </div>
  </main>
</body>
</html>"""
                )
                return

            if self.path == "/dashboard":
                self._send_html(
                    """<!doctype html>
<html>
<head><title>Forms Workspace</title></head>
<body>
  <aside>
    <nav aria-label="Main Menu">
      <a href="/dashboard">My Forms</a>
      <a href="/templates">Templates</a>
      <a href="/settings">Settings</a>
    </nav>
  </aside>
  <main>
    <h1>My Forms</h1>
    <section aria-label="Toolbar">
      <input type="search" aria-label="Search forms" placeholder="Filter by title" />
      <label for="status">Status</label>
      <select id="status" name="status">
        <option value="all">All</option>
        <option value="active">Active</option>
        <option value="draft">Draft</option>
      </select>
      <label><input type="radio" name="view" value="list" checked /> List View</label>
      <label><input type="radio" name="view" value="grid" /> Grid View</label>
      <button type="button" aria-expanded="false">More Filters</button>
    </section>

    <section aria-label="Notes">
      <label for="notes">Quick Notes</label>
      <textarea id="notes" placeholder="Add workspace note"></textarea>
    </section>

    <table>
      <tbody>
        <tr>
          <td>Booking Form</td>
          <td>Active</td>
          <td><button type="button">Duplicate</button></td>
        </tr>
        <tr>
          <td>Contact Form</td>
          <td>Draft</td>
          <td><button type="button">Duplicate</button></td>
        </tr>
      </tbody>
    </table>
  </main>
</body>
</html>"""
                )
                return

            if self.path == "/dynamic":
                self._send_html(
                    """<!doctype html>
<html>
<head><title>Dynamic Async Page</title></head>
<body>
  <main id="root">
    <p id="loading">Loading workspace controls...</p>
  </main>
  <script>
    setTimeout(() => {
      const root = document.getElementById('root');
      root.innerHTML = `
        <h1>Forms Ready</h1>
        <label for="title">Form Title</label>
        <input id="title" type="text" placeholder="Enter form name" />
        <button type="button" onclick="document.getElementById('out').textContent='created'">Create New Form</button>
        <div id="out"></div>
      `;
    }, 150);
  </script>
</body>
</html>"""
                )
                return

            if self.path == "/canvas":
                self._send_html(
                    """<!doctype html>
<html>
<head><title>Visual Canvas App</title></head>
<body style="margin: 0;">
  <p>Interactive canvas workspace below</p>
  <canvas id="ui-canvas" width="400" height="200" style="border: 1px solid #333;"></canvas>
  <div id="canvas-clicked">none</div>
  <script>
    const c = document.getElementById('ui-canvas');
    const ctx = c.getContext('2d');
    ctx.fillStyle = '#0066cc';
    ctx.fillRect(100, 50, 120, 40);
    ctx.fillStyle = '#ffffff';
    ctx.fillText('Launch Form', 120, 75);
    c.addEventListener('click', (e) => {
      document.getElementById('canvas-clicked').textContent = 'clicked:' + Math.round(e.clientX) + ',' + Math.round(e.clientY);
    });
  </script>
</body>
</html>"""
                )
                return

            self.send_response(404)
            self.end_headers()

    server = ThreadingHTTPServer(("127.0.0.1", 0), MultiLayoutHandler)
    port = server.server_address[1]
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, f"http://127.0.0.1:{port}"


class _FakeVisionSDKClient:
    def __init__(self, payload: dict[str, Any]) -> None:
        self.calls: list[dict[str, Any]] = []
        self._payload = payload

    async def chat(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        return {"model": kwargs["model"], "message": {"content": json.dumps(self._payload)}}

    async def list(self) -> Any:
        return {"models": [{"model": "qwen2.5vl:7b"}]}


@pytest.fixture()
def multi_layout_site():
    server, base_url = _start_multi_layout_site()
    try:
        yield base_url
    finally:
        server.shutdown()
        server.server_close()


@pytest.mark.asyncio
async def test_login_and_dashboard_perception_and_ref_refresh(multi_layout_site: str) -> None:
    cfg = load_config(
        env={
            "NAVFORMS_URL": multi_layout_site,
            "OLLAMA_MODEL": "qwen2.5:7b",
            "VISION_ENABLED": "true",
            "VISION_MODEL": "qwen2.5vl:7b",
            "VISION_CONFIDENCE_THRESHOLD": "0.65",
        }
    )
    fake_sdk = _FakeVisionSDKClient({"page_summary": "unused", "confidence": 0.9, "elements": []})
    vision_client = VisionClient(cfg, client=fake_sdk)
    engine = PagePerceptionEngine(
        dom_inspector=DOMInspector(),
        accessibility_inspector=AccessibilityInspector(),
        visual_perception=VisualPerception(vision_client),
    )

    async with BrowserController(cfg, headless=True) as browser:
        # 1. Login page
        await browser.navigate(f"{multi_layout_site}/login")
        login_obs = await engine.observe(browser, instruction="Log in to portal")

        assert login_obs.page_title == "Portal Login"
        assert login_obs.current_url.endswith("/login")
        assert login_obs.references_refreshed is True
        assert login_obs.vision_used is False  # DOM-first skips unnecessary vision calls
        assert login_obs.screenshot_available is False
        assert len(fake_sdk.calls) == 0

        # Hidden elements and password values must NEVER be exposed
        all_names = [e.name for e in login_obs.interactive_elements]
        assert "Hidden Display None Button" not in all_names
        assert "Hidden Visibility Link" not in all_names
        assert "Hidden Display None Button" not in login_obs.visible_text
        assert "Secret Hidden Text" not in login_obs.visible_text
        assert "never-leak-this-password" not in repr(login_obs)
        assert "secret-csrf-token" not in repr(login_obs)

        # Accessibility summary identifies semantic roles
        ax_joined = "\n".join(login_obs.accessibility_summary)
        assert "textbox: Email" in ax_joined
        assert "textbox: Password" in ax_joined
        assert "button: Login" in ax_joined

        # Usable dynamic element references work directly in BrowserController
        email_el = next(e for e in login_obs.interactive_elements if e.name == "Email")
        assert email_el.is_verified is True
        assert email_el.ref_id in login_obs.element_references
        await browser.fill(login_obs.element_references[email_el.ref_id], "alice@company.com")

        # 2. Unfamiliar multi-section dashboard layout
        await browser.navigate(f"{multi_layout_site}/dashboard")
        dash_obs = await engine.observe(browser, instruction="Find Booking Form")

        assert dash_obs.page_title == "Forms Workspace"
        assert dash_obs.references_refreshed is True
        assert dash_obs.vision_used is False

        categories = {e.category for e in dash_obs.interactive_elements}
        assert {"link", "text_field", "select", "radio", "button", "textarea"}.issubset(categories)
        assert "select_option" in dash_obs.available_actions
        assert "check" in dash_obs.available_actions

        # Duplicate buttons preserve distinct row context_hints
        dup_elems = [e for e in dash_obs.interactive_elements if e.name == "Duplicate"]
        assert len(dup_elems) == 2
        assert {e.context_hint for e in dup_elems} == {"Booking Form", "Contact Form"}

        # Compact prompt context works cleanly
        prompt_ctx = dash_obs.to_prompt_context()
        assert "Forms Workspace" in prompt_ctx
        assert "Booking Form" in prompt_ctx

        # Observing the same unchanged page reports references_refreshed=False
        repeat_obs = await engine.observe(browser)
        assert repeat_obs.references_refreshed is False
        assert repeat_obs.page_fingerprint == dash_obs.page_fingerprint


@pytest.mark.asyncio
async def test_dynamic_page_retries_dom_before_proceeding(multi_layout_site: str) -> None:
    engine = PagePerceptionEngine(
        confidence_threshold=0.65,
        retry_delay_seconds=0.25,
    )

    async with BrowserController(authorized_urls=[multi_layout_site], headless=True) as browser:
        await browser.navigate(f"{multi_layout_site}/dynamic")
        obs = await engine.observe(
            browser,
            target_hint="Create New Form",
            allow_vision_fallback=False,
            retry_on_low_confidence=True,
        )

        assert obs.confidence_scores.meets_threshold is True
        assert obs.recommended_next_step == "proceed"
        names = [e.name for e in obs.interactive_elements]
        assert "Create New Form" in names
        assert "Form Title" in names

        create_btn = next(e for e in obs.interactive_elements if e.name == "Create New Form")
        await browser.click(obs.element_references[create_btn.ref_id])
        text_after = await browser.extract_visible_text()
        assert "created" in text_after


@pytest.mark.asyncio
async def test_visual_fallback_coordinates_and_low_confidence_handling(
    multi_layout_site: str,
) -> None:
    # 1. Confident visual observation provides unverified coordinate fallback
    high_conf_cfg = load_config(
        env={
            "NAVFORMS_URL": multi_layout_site,
            "OLLAMA_MODEL": "qwen2.5:7b",
            "VISION_ENABLED": "true",
            "VISION_MODEL": "qwen2.5vl:7b",
            "VISION_CONFIDENCE_THRESHOLD": "0.65",
        }
    )
    high_conf_sdk = _FakeVisionSDKClient(
        {
            "page_summary": "Canvas workspace showing Launch Form button.",
            "confidence": 0.91,
            "elements": [
                {
                    "element_type": "button",
                    "label": "Launch Form",
                    "location_hint": "upper canvas area",
                    "bounding_box": {"x": 100, "y": 50, "width": 120, "height": 40},
                    "confidence": 0.92,
                    "is_enabled": True,
                    "suggested_action": "click",
                }
            ],
        }
    )
    engine_high = PagePerceptionEngine(
        visual_perception=VisualPerception(VisionClient(high_conf_cfg, client=high_conf_sdk)),
        retry_delay_seconds=0.05,
    )

    async with BrowserController(high_conf_cfg, headless=True) as browser:
        await browser.navigate(f"{multi_layout_site}/canvas")
        obs = await engine_high.observe(browser, instruction="Click Launch Form")

        assert obs.vision_used is True
        assert obs.screenshot_available is True
        assert obs.confidence_scores.vision_confidence == pytest.approx(0.91)
        assert obs.confidence_scores.meets_threshold is True
        assert "click_coordinates_fallback" in obs.available_actions

        visual_hints = [e for e in obs.interactive_elements if e.source == "vision_unverified"]
        assert len(visual_hints) == 1
        hint = visual_hints[0]
        assert hint.is_verified is False
        assert hint.ref_id not in obs.element_references
        assert hint.approximate_position is not None
        assert hint.approximate_position["center_x"] == pytest.approx(160.0)
        assert hint.approximate_position["center_y"] == pytest.approx(70.0)

        # Fallback coordinate click works when no semantic locator exists
        await browser.click_coordinates(
            hint.approximate_position["center_x"],
            hint.approximate_position["center_y"],
            description=hint.label,
        )
        assert "clicked:" in await browser.extract_visible_text()

    # 2. Insufficient confidence triggers reconsider_or_stop
    low_conf_sdk = _FakeVisionSDKClient(
        {
            "page_summary": "Unclear canvas graphics",
            "confidence": 0.35,
            "elements": [],
            "needs_retry": True,
        }
    )
    engine_low = PagePerceptionEngine(
        visual_perception=VisualPerception(VisionClient(high_conf_cfg, client=low_conf_sdk)),
        retry_delay_seconds=0.05,
    )

    async with BrowserController(high_conf_cfg, headless=True) as browser:
        await browser.navigate(f"{multi_layout_site}/canvas")
        low_obs = await engine_low.observe(browser, instruction="Click Launch Form")

        assert low_obs.vision_used is True
        assert low_obs.confidence_scores.meets_threshold is False
        assert low_obs.confidence_scores.requires_reconsideration is True
        assert low_obs.recommended_next_step == "reconsider_or_stop"
        assert any("below threshold" in w.lower() for w in low_obs.warnings)
