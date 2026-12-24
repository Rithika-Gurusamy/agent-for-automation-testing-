"""Tests for PART 1 configuration fixes, Chrome channel enforcement, and SPA comboboxes."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import ollama
import pytest

from agent.agent import AutonomousAgent
from browser.browser_controller import BrowserController
from browser.browser_state import BrowserLaunchError
from core.config import ConfigurationError, load_config
from core.llm_client import LLMClient, LLMModelNotFoundError


def test_browser_channel_config_and_no_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    cfg_headed = load_config(
        env={
            "NAVFORMS_URL": "https://test.navforms.com/#/auth/login",
            "OLLAMA_MODEL": "glm-5.3-flash:cloud",
            "NAVFORMS_HEADLESS": "false",
            "NAVFORMS_SLOW_MO": "80",
            "VISION_ENABLED": "false",
        }
    )
    assert cfg_headed.navforms.browser_channel == "chrome"
    assert cfg_headed.navforms.browser_display_name == "Google Chrome"
    assert cfg_headed.navforms.slow_mo == 80

    with pytest.raises(ConfigurationError, match="NAVFORMS_BROWSER_CHANNEL"):
        load_config(
            env={
                "OLLAMA_MODEL": "glm-5.3-flash:cloud",
                "NAVFORMS_BROWSER_CHANNEL": "safari",
                "VISION_ENABLED": "false",
            }
        )


@pytest.mark.asyncio
async def test_chrome_channel_does_not_fallback_to_chromium(monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = load_config(
        env={
            "NAVFORMS_URL": "https://test.navforms.com/#/auth/login",
            "OLLAMA_MODEL": "glm-5.3-flash:cloud",
            "NAVFORMS_HEADLESS": "true",
            "NAVFORMS_BROWSER_CHANNEL": "chrome",
            "VISION_ENABLED": "false",
        }
    )

    class _FakeChromiumType:
        async def launch(self, **kwargs: Any) -> Any:
            assert kwargs.get("channel") == "chrome"
            raise RuntimeError("Chrome binary not installed at channel path")

    class _FakePlaywright:
        chromium = _FakeChromiumType()

        async def stop(self) -> None:
            return

    class _FakePlaywrightCM:
        async def start(self) -> _FakePlaywright:
            return _FakePlaywright()

    monkeypatch.setattr("browser.browser_controller.async_playwright", lambda: _FakePlaywrightCM())

    browser = BrowserController(cfg)
    with pytest.raises(BrowserLaunchError, match="Google Chrome"):
        await browser.launch()


@pytest.mark.asyncio
async def test_health_check_verifies_exact_model_without_substitution() -> None:
    cfg = load_config(
        env={
            "OLLAMA_HOST": "https://ollama.com",
            "OLLAMA_API_KEY": "sk-test",
            "OLLAMA_MODEL": "missing-model:cloud",
            "VISION_ENABLED": "false",
        }
    )

    class _FakeClient:
        async def list(self) -> Any:
            return {"models": [{"model": "qwen2.5:7b"}]}

        async def chat(self, **kwargs: Any) -> Any:
            raise ollama.ResponseError(
                f"model '{kwargs['model']}' not found", status_code=404
            )

    llm = LLMClient(cfg, client=_FakeClient())
    with pytest.raises(LLMModelNotFoundError, match="missing-model:cloud"):
        await llm.health_check(verify_model=True)


@pytest.mark.asyncio
async def test_missing_target_url_prompts_user_instead_of_example_com() -> None:
    cfg = load_config(
        env={
            "OLLAMA_MODEL": "glm-5.3-flash:cloud",
            "VISION_ENABLED": "false",
        }
    )
    assert cfg.navforms.url is None

    prompts: list[str] = []

    class _FakeLLM:
        async def chat(self, **kwargs: Any) -> Any:
            return {"model": "mock", "message": {"content": "{}"}}

        async def list(self) -> Any:
            return {"models": [{"model": "glm-5.3-flash:cloud"}]}

    async with AutonomousAgent(
        cfg,
        llm_client=LLMClient(cfg, client=_FakeLLM()),
        user_input_callback=lambda q: prompts.append(q) or "",
    ) as agent:
        res = await agent.run("Open the website")

    assert res.status == "blocked"
    assert len(prompts) == 1
    assert "NAVFORMS_URL" in prompts[0]


@pytest.mark.asyncio
async def test_custom_combobox_select_option_closes_panel_on_click() -> None:
    async with BrowserController(authorized_urls=["http://127.0.0.1"], headless=True) as browser:
        page = browser._require_active_page()
        await page.set_content(
            """
            <div class="field-wrap">
              <label>Vehicle Type</label>
              <div id="combo" role="combobox" aria-expanded="false" onclick="openMenu()">Select Vehicle</div>
            </div>
            <div id="menu" style="display:none;">
              <div role="option" onclick="pick('Car')">Car</div>
              <div role="option" onclick="pick('Bike')">Bike</div>
            </div>
            <script>
              function openMenu() {
                document.getElementById('combo').setAttribute('aria-expanded', 'true');
                document.getElementById('menu').style.display = 'block';
              }
              function pick(val) {
                document.getElementById('combo').textContent = val;
                document.getElementById('combo').setAttribute('aria-expanded', 'false');
                document.getElementById('menu').style.display = 'none';
              }
            </script>
            """
        )
        elements = await browser.capture_interactive_elements()
        combo_el = next(e for e in elements if e.role == "combobox")
        assert combo_el.accessible_name == "Vehicle Type"
        res = await browser.select_option(combo_el.ref_id, "Bike")
        assert res.success is True
        assert res.details["selected"] == ["Bike"]
        val_info = await browser.get_element_value(combo_el.ref_id)
        assert val_info["inner_text"] == "Bike"


def test_instruction_secret_scrubbing_and_multiline_prompt() -> None:
    import io
    from rich.console import Console
    from reporting.report_generator import new_task_id
    from reporting.terminal_logger import TerminalLogger

    secret_pw = "Karthi$12345"
    tid = new_task_id(f"3. Type '{secret_pw}' in Password", secrets=[secret_pw])
    assert "karthi" not in tid.lower()

    # Verify """ ... """ multiline prompt block
    console = Console(file=io.StringIO(), force_terminal=False)
    tl = TerminalLogger(console=console, secrets=[secret_pw])
    inputs = iter(['"""', "1. Open site", f"2. Enter {secret_pw}", '"""'])
    monkey_orig = console.input
    console.input = lambda *_a, **_kw: next(inputs)  # type: ignore[method-assign]
    try:
        captured = tl.prompt_instruction()
    finally:
        console.input = monkey_orig  # type: ignore[method-assign]
    assert "1. Open site" in captured
    assert "2. Enter" in captured
    assert secret_pw not in tl.sanitize(captured)


@pytest.mark.asyncio
async def test_fresh_session_between_tasks_and_table_icon_labeling(tmp_path: Path) -> None:
    import io
    import json
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    from threading import Thread
    from rich.console import Console
    from main import BrowserAgentApplication

    class _Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def do_GET(self) -> None:
            if self.path == "/start":
                html = """<!doctype html><html><head><title>Start Page</title></head><body>
                <a href="/end">Go To End</a>
                <table>
                  <thead><tr><th>#</th><th>FORM NAME</th><th>SUBMISSION LIST</th></tr></thead>
                  <tbody>
                    <tr>
                      <td>1</td>
                      <td>Enquiry</td>
                      <td><span style="cursor:pointer" onclick="window.location='/submissions'">#icon</span></td>
                    </tr>
                  </tbody>
                </table></body></html>"""
            elif self.path == "/end":
                html = "<!doctype html><html><head><title>End Page</title></head><body><h1>Thank You!</h1></body></html>"
            else:
                html = "<!doctype html><html><head><title>Submissions</title></head><body><h1>Submission List</h1></body></html>"
            body = html.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    port = server.server_address[1]
    base_url = f"http://127.0.0.1:{port}"
    Thread(target=server.serve_forever, daemon=True).start()

    seen_start_urls: list[str] = []

    class _LLM:
        async def list(self) -> Any:
            return {"models": [{"model": "glm-5.3-flash:cloud"}]}

        async def chat(self, **kwargs: Any) -> Any:
            prompt = "\n".join(str(m.get("content", "")) for m in kwargs["messages"] if m.get("role") == "user")
            if "Title: Start Page" in prompt:
                seen_start_urls.append("Start Page")
                if "Go To End" in prompt and "Task 1" in prompt:
                    return {"model": "m", "message": {"content": json.dumps({
                        "action": "CLICK",
                        "parameters": {"target": {"role": "link", "name": "Go To End"}},
                        "reason": "Go to end",
                        "expected_result": "End page loads",
                    })}}
                return {"model": "m", "message": {"content": json.dumps({
                    "action": "FINISH",
                    "parameters": {"summary": "Started fresh on Start Page", "outcome": "success"},
                    "reason": "Start Page confirmed",
                    "expected_result": "Done",
                })}}
            return {"model": "m", "message": {"content": json.dumps({
                "action": "FINISH",
                "parameters": {"summary": "Reached End Page", "outcome": "success"},
                "reason": "End Page confirmed",
                "expected_result": "Done",
            })}}

    try:
        cfg = load_config(
            env={
                "NAVFORMS_URL": f"{base_url}/start",
                "OLLAMA_MODEL": "glm-5.3-flash:cloud",
                "NAVFORMS_HEADLESS": "true",
                "VISION_ENABLED": "false",
            }
        )
        # Verify table icon labeling directly
        async with BrowserController(cfg) as br:
            await br.navigate(f"{base_url}/start")
            els = await br.capture_interactive_elements()
            icon_el = next(e for e in els if e.tag == "span")
            assert icon_el.context_hint == "Enquiry"
            assert icon_el.attributes.get("column") == "SUBMISSION LIST"

        # Verify sequential instructions in BrowserAgentApplication each start on /start
        console = Console(file=io.StringIO(), force_terminal=False)
        app = BrowserAgentApplication(
            cfg,
            llm_client=LLMClient(cfg, client=_LLM()),
            console=console,
            reports_dir=tmp_path / "reports",
            screenshots_dir=tmp_path / "screenshots",
        )
        async with app:
            r1, _, _ = await app.execute_instruction("Task 1: go to end")
            assert r1.final_url.endswith("/end")
            r2, _, _ = await app.execute_instruction("Task 2: verify starts fresh")
            assert r2.final_url.endswith("/start")
            assert seen_start_urls == ["Start Page", "Start Page"]
    finally:
        server.shutdown()
        server.server_close()
