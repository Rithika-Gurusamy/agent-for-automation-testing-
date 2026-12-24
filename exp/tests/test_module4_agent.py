"""Tests for Module 4 Autonomous Agent, Planner, ActionRegistry, Verifier, and Recovery."""

from __future__ import annotations

import json
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Thread
from typing import Any, Callable

import pytest

from agent.action_registry import ActionName, ActionRegistry, PlannedAction
from agent.agent import AutonomousAgent
from core.config import load_config
from core.llm_client import LLMClient
from agent.planner import AgentPlanner, PlannerError


def _start_full_forms_webapp() -> tuple[ThreadingHTTPServer, str, dict[str, Any]]:
    """Spin up a stateful NavForms-style local web application for autonomous tasks."""
    state: dict[str, Any] = {
        "valid_email": "agent@example.com",
        "valid_password": "secret-agent-password-42",
        "session": "auth-cookie-ok",
        "forms": [
            {"id": 1, "name": "Booking Form", "category": "Booking", "fields": 2},
            {"id": 2, "name": "Support Form", "category": "Support", "fields": 1},
        ],
    }

    class Handler(BaseHTTPRequestHandler):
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
            if self.path in {"/", "/login"}:
                self._send_html(
                    """<!doctype html>
<html>
<head><title>NavForms - Sign In</title></head>
<body>
  <main>
    <h1>Sign In</h1>
    <form method="POST" action="/login">
      <label for="email">Email</label>
      <input id="email" name="email" type="email" placeholder="you@example.com" />
      <label for="password">Password</label>
      <input id="password" name="password" type="password" placeholder="Password" />
      <button type="submit">Log In</button>
    </form>
  </main>
</body>
</html>"""
                )
                return

            if self.path == "/login?error=1":
                self._send_html(
                    """<!doctype html>
<html>
<head><title>NavForms - Sign In</title></head>
<body>
  <main>
    <h1>Sign In</h1>
    <p role="alert">Invalid email or password</p>
    <form method="POST" action="/login">
      <label for="email">Email</label>
      <input id="email" name="email" type="email" />
      <label for="password">Password</label>
      <input id="password" name="password" type="password" />
      <button type="submit">Log In</button>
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
<head><title>Dashboard</title></head>
<body>
  <nav>
    <a href="/dashboard">Dashboard</a>
    <a href="/forms">My Forms</a>
    <a href="/create">Create Form</a>
  </nav>
  <main>
    <h1>Welcome to NavForms</h1>
    <p>Choose a section from the navigation bar.</p>
  </main>
</body>
</html>"""
                )
                return

            if self.path == "/forms":
                rows = "\n".join(
                    f"""<tr>
                      <td>{f['name']}</td>
                      <td>{f['category']}</td>
                      <td>{f['fields']} fields</td>
                      <td>
                        <button type="button" onclick="dupForm({f['id']})">Duplicate</button>
                        <button type="button" onclick="delForm({f['id']})">Delete</button>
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
    <a href="/create">Create Form</a>
  </nav>
  <main>
    <h1>My Forms</h1>
    <div id="banner"></div>
    <table>
      <tbody>{rows}</tbody>
    </table>
  </main>
  <script>
    async function dupForm(id) {{
      await fetch('/api/duplicate?id=' + id, {{ method: 'POST' }});
      window.location.reload();
    }}
    async function delForm(id) {{
      await fetch('/api/delete?id=' + id, {{ method: 'POST' }});
      window.location.reload();
    }}
  </script>
</body>
</html>"""
                )
                return

            if self.path == "/create":
                self._send_html(
                    """<!doctype html>
<html>
<head><title>Create Form</title></head>
<body>
  <nav>
    <a href="/dashboard">Dashboard</a>
    <a href="/forms">My Forms</a>
  </nav>
  <main>
    <h1>Create New Form</h1>
    <form method="POST" action="/create">
      <label for="title">Form Title</label>
      <input id="title" name="title" type="text" placeholder="Enter form title" />

      <label for="cat">Category</label>
      <select id="cat" name="category">
        <option value="General">General</option>
        <option value="Feedback">Feedback</option>
        <option value="Booking">Booking</option>
      </select>

      <label for="fields">Field Count</label>
      <input id="fields" name="fields" type="text" placeholder="Number of fields" />

      <label><input id="req_email" name="req_email" type="checkbox" /> Require Email</label>
      <button type="submit">Save Form</button>
    </form>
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
            form_data = urllib.parse.parse_qs(raw)

            if self.path == "/login":
                email = (form_data.get("email") or [""])[0]
                pw = (form_data.get("password") or [""])[0]
                if email == state["valid_email"] and pw == state["valid_password"]:
                    self.send_response(303)
                    self.send_header("Location", "/dashboard")
                    self.send_header("Set-Cookie", f"sid={state['session']}; Path=/; HttpOnly")
                    self.end_headers()
                else:
                    self.send_response(303)
                    self.send_header("Location", "/login?error=1")
                    self.end_headers()
                return

            if not self._authed():
                self.send_response(401)
                self.end_headers()
                return

            if self.path.startswith("/api/duplicate"):
                qs = urllib.parse.parse_qs(urllib.parse.urlsplit(self.path).query)
                fid = int((qs.get("id") or ["1"])[0])
                src = next((f for f in state["forms"] if f["id"] == fid), state["forms"][0])
                new_id = max(f["id"] for f in state["forms"]) + 1
                state["forms"].append(
                    {
                        "id": new_id,
                        "name": f"Copy of {src['name']}",
                        "category": src["category"],
                        "fields": src["fields"],
                    }
                )
                body = json.dumps({"ok": True}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return

            if self.path.startswith("/api/delete"):
                qs = urllib.parse.parse_qs(urllib.parse.urlsplit(self.path).query)
                fid = int((qs.get("id") or ["0"])[0])
                state["forms"] = [f for f in state["forms"] if f["id"] != fid]
                body = json.dumps({"ok": True}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return

            if self.path == "/create":
                title = (form_data.get("title") or ["Untitled"])[0]
                category = (form_data.get("category") or ["General"])[0]
                fields = int((form_data.get("fields") or ["1"])[0])
                new_id = max(f["id"] for f in state["forms"]) + 1
                state["forms"].append(
                    {"id": new_id, "name": title, "category": category, "fields": fields}
                )
                self.send_response(303)
                self.send_header("Location", "/forms")
                self.end_headers()
                return

            self.send_response(404)
            self.end_headers()

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    port = server.server_address[1]
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, f"http://127.0.0.1:{port}", state


class _DynamicMockLLMClient:
    """Simulated reasoning LLM client that reads the live prompt and chooses next actions."""

    def __init__(self, decision_fn: Callable[[list[dict[str, Any]], int], dict[str, Any]]) -> None:
        self._decision_fn = decision_fn
        self.prompts_seen: list[str] = []
        self.turn = 0

    async def chat(self, **kwargs: Any) -> Any:
        self.turn += 1
        messages = kwargs.get("messages", [])
        user_msg = "\n".join(str(m.get("content", "")) for m in messages if m.get("role") == "user")
        self.prompts_seen.append(user_msg)
        payload = self._decision_fn(messages, self.turn)
        content = payload if isinstance(payload, str) else json.dumps(payload)
        return {"model": kwargs.get("model", "mock"), "message": {"content": content}}

    async def list(self) -> Any:
        return {"models": [{"model": "qwen2.5:7b"}]}


@pytest.fixture()
def webapp():
    server, base_url, state = _start_full_forms_webapp()
    try:
        yield base_url, state
    finally:
        server.shutdown()
        server.server_close()


@pytest.mark.asyncio
async def test_autonomous_login_navigate_duplicate_and_verify(webapp) -> None:
    base_url, state = webapp
    secret_pw = state["valid_password"]
    cfg = load_config(
        env={
            "NAVFORMS_URL": base_url,
            "NAVFORMS_EMAIL": state["valid_email"],
            "NAVFORMS_PASSWORD": secret_pw,
            "OLLAMA_MODEL": "qwen2.5:7b",
            "VISION_ENABLED": "false",
            "NAVFORMS_HEADLESS": "true",
        }
    )

    def decide(messages: list[dict[str, Any]], _turn: int) -> dict[str, Any]:
        prompt = messages[-1]["content"]
        # Ensure password never appears in LLM prompt!
        assert secret_pw not in prompt

        if "Title: NavForms - Sign In" in prompt:
            # Stepwise LLM-driven login using protected credential_field (never raw password)
            if "Email field populated" not in prompt and "credential_field': 'email'" not in prompt:
                return {
                    "action": "FILL",
                    "parameters": {"target": {"label": "Email"}, "credential_field": "email"},
                    "reason": "Enter configured email into login form.",
                    "expected_result": "Email field contains configured email.",
                    "plan_update": ["Log in", "Go to My Forms", "Duplicate Booking Form", "Verify duplicate"],
                }
            if "Protected password field populated" not in prompt:
                return {
                    "action": "FILL",
                    "parameters": {"target": {"label": "Password"}, "credential_field": "password"},
                    "reason": "Enter configured password safely.",
                    "expected_result": "Password field populated.",
                }
            return {
                "action": "CLICK",
                "parameters": {"target": {"role": "button", "name": "Log In"}},
                "reason": "Submit login credentials.",
                "expected_result": "Navigate to Dashboard after login.",
            }

        if "Title: Dashboard" in prompt:
            return {
                "action": "CLICK",
                "parameters": {"target": {"role": "link", "name": "My Forms"}},
                "reason": "Navigate to My Forms.",
                "expected_result": "My Forms page loads.",
                "discoveries": ["Authenticated and reached Dashboard"],
            }

        if "Title: My Forms" in prompt:
            if "Copy of Booking Form" in prompt:
                return {
                    "action": "FINISH",
                    "parameters": {
                        "summary": "Logged in, navigated to My Forms, duplicated Booking Form, and verified 'Copy of Booking Form'.",
                        "outcome": "success",
                    },
                    "reason": "Observed 'Copy of Booking Form' in My Forms list.",
                    "expected_result": "Task complete.",
                }
            return {
                "action": "CLICK",
                "parameters": {
                    "target": {"role": "button", "name": "Duplicate", "container_text": "Booking Form"}
                },
                "reason": "Duplicate the Booking Form row specifically.",
                "expected_result": "Copy of Booking Form appears in forms table.",
            }

        return {
            "action": "FINISH",
            "parameters": {"summary": "Unexpected state", "outcome": "blocked"},
            "reason": "Unexpected state encountered.",
            "expected_result": "Stop safely.",
        }

    mock_sdk = _DynamicMockLLMClient(decide)
    llm = LLMClient(cfg, client=mock_sdk)
    events: list[str] = []

    async with AutonomousAgent(
        cfg,
        llm_client=llm,
        event_callback=lambda e: events.append(e.event_type),
        max_steps=12,
    ) as agent:
        result = await agent.run(
            "Open the website, log in, navigate to My Forms, find the booking form, duplicate it, and verify that the duplicate was created."
        )

    assert result.status == "completed"
    assert any(f["name"] == "Copy of Booking Form" for f in state["forms"])
    assert len(result.memory.completed_actions) >= 5
    assert all(step.verified for step in result.memory.completed_actions)
    assert secret_pw not in repr(result)
    assert "verify_ok" in events and "finish" in events


@pytest.mark.asyncio
async def test_autonomous_create_form_task_with_auto_login(webapp) -> None:
    base_url, state = webapp
    cfg = load_config(
        env={
            "NAVFORMS_URL": base_url,
            "NAVFORMS_EMAIL": state["valid_email"],
            "NAVFORMS_PASSWORD": state["valid_password"],
            "OLLAMA_MODEL": "qwen2.5:7b",
            "VISION_ENABLED": "false",
            "NAVFORMS_HEADLESS": "true",
        }
    )

    def decide(messages: list[dict[str, Any]], _turn: int) -> dict[str, Any]:
        prompt = messages[-1]["content"]

        if "Title: Dashboard" in prompt:
            return {
                "action": "CLICK",
                "parameters": {"target": {"role": "link", "name": "Create Form"}},
                "reason": "Open Create Form page.",
                "expected_result": "Create Form page loads.",
            }

        if "Title: Create Form" in prompt:
            if "Field contains 'Customer Survey'" not in prompt:
                return {
                    "action": "FILL",
                    "parameters": {"target": {"label": "Form Title"}, "value": "Customer Survey"},
                    "reason": "Fill form title.",
                    "expected_result": "Form Title equals Customer Survey.",
                }
            if "selected_value='Feedback'" not in prompt and "value': 'Feedback'" not in prompt:
                return {
                    "action": "SELECT",
                    "parameters": {"target": {"label": "Category"}, "value": "Feedback"},
                    "reason": "Select Feedback category.",
                    "expected_result": "Category set to Feedback.",
                }
            if "'3'" not in prompt and "value': '3'" not in prompt:
                return {
                    "action": "FILL",
                    "parameters": {"target": {"label": "Field Count"}, "value": "3"},
                    "reason": "Set number of fields to 3.",
                    "expected_result": "Field Count equals 3.",
                }
            if "checked=True" not in prompt and "CHECK" not in prompt:
                return {
                    "action": "CHECK",
                    "parameters": {"target": {"label": "Require Email"}},
                    "reason": "Enable Require Email option.",
                    "expected_result": "Checkbox is checked.",
                }
            return {
                "action": "CLICK",
                "parameters": {"target": {"role": "button", "name": "Save Form"}},
                "reason": "Submit new form.",
                "expected_result": "Redirect to My Forms with Customer Survey created.",
            }

        if "Title: My Forms" in prompt and "Customer Survey" in prompt:
            return {
                "action": "FINISH",
                "parameters": {
                    "summary": "Created 'Customer Survey' form with 3 fields.",
                    "outcome": "success",
                },
                "reason": "Confirmed Customer Survey appears on My Forms.",
                "expected_result": "Done.",
            }

        return {
            "action": "VERIFY",
            "parameters": {"assertion": "Inspect current page", "expected_text": "Customer Survey"},
            "reason": "Verify creation.",
            "expected_result": "Customer Survey visible.",
        }

    llm = LLMClient(cfg, client=_DynamicMockLLMClient(decide))
    async with AutonomousAgent(cfg, llm_client=llm, max_steps=12) as agent:
        result = await agent.run(
            "Create a form titled Customer Survey in Feedback with 3 fields and Require Email checked.",
            auto_login=True,
        )

    assert result.status == "completed"
    created = next((f for f in state["forms"] if f["name"] == "Customer Survey"), None)
    assert created is not None
    assert created["category"] == "Feedback"
    assert created["fields"] == 3


@pytest.mark.asyncio
async def test_recovery_from_ambiguity_and_bounded_failure_cap(webapp) -> None:
    base_url, state = webapp
    cfg = load_config(
        env={
            "NAVFORMS_URL": base_url,
            "NAVFORMS_EMAIL": state["valid_email"],
            "NAVFORMS_PASSWORD": state["valid_password"],
            "OLLAMA_MODEL": "qwen2.5:7b",
            "VISION_ENABLED": "false",
            "NAVFORMS_HEADLESS": "true",
        }
    )

    # 1. Ambiguous click recovers after planner reads feedback
    def decide_recover(messages: list[dict[str, Any]], turn: int) -> dict[str, Any]:
        prompt = messages[-1]["content"]
        if "Title: Dashboard" in prompt:
            return {
                "action": "CLICK",
                "parameters": {"target": {"role": "link", "name": "My Forms"}},
                "reason": "Go to My Forms.",
                "expected_result": "My Forms loads.",
            }
        if "Title: My Forms" in prompt and "Copy of Booking Form" in prompt:
            return {
                "action": "FINISH",
                "parameters": {"summary": "Recovered from ambiguity and duplicated Booking Form.", "outcome": "success"},
                "reason": "Verified duplicate exists.",
                "expected_result": "Done.",
            }
        if "Ambiguous target" in prompt or "Previous step CLICK failed" in prompt:
            return {
                "action": "CLICK",
                "parameters": {"target": {"role": "button", "name": "Duplicate", "container_text": "Booking Form"}},
                "reason": "Disambiguate Duplicate button using Booking Form row.",
                "expected_result": "Booking Form duplicated.",
            }
        return {
            "action": "CLICK",
            "parameters": {"target": "Duplicate"},
            "reason": "Click Duplicate button.",
            "expected_result": "Form duplicated.",
        }

    llm_rec = LLMClient(cfg, client=_DynamicMockLLMClient(decide_recover))
    async with AutonomousAgent(cfg, llm_client=llm_rec, max_steps=10) as agent:
        rec_res = await agent.run("Duplicate Booking Form", auto_login=True)

    assert rec_res.status == "completed"
    assert len(rec_res.memory.failed_actions) == 1
    assert "Ambiguous" in rec_res.memory.failed_actions[0].error

    # 2. Bounded retry stops honestly when target genuinely does not exist
    def decide_missing(_messages: list[dict[str, Any]], _turn: int) -> dict[str, Any]:
        return {
            "action": "CLICK",
            "parameters": {"target": {"role": "button", "name": "Nonexistent Ghost Button"}},
            "reason": "Try clicking missing button.",
            "expected_result": "Something happens.",
        }

    llm_fail = LLMClient(cfg, client=_DynamicMockLLMClient(decide_missing))
    async with AutonomousAgent(cfg, llm_client=llm_fail, max_steps=10) as agent_fail:
        fail_res = await agent_fail.run("Click the ghost button", auto_login=True)

    assert fail_res.status == "blocked"
    assert len(fail_res.memory.failed_actions) >= 1


@pytest.mark.asyncio
async def test_destructive_action_confirmation_cannot_be_bypassed_and_bad_login_fails(webapp) -> None:
    base_url, state = webapp

    # 1. Wrong password is detected and NOT assumed successful
    bad_cfg = load_config(
        env={
            "NAVFORMS_URL": base_url,
            "NAVFORMS_EMAIL": state["valid_email"],
            "NAVFORMS_PASSWORD": "wrong-password",
            "OLLAMA_MODEL": "qwen2.5:7b",
            "VISION_ENABLED": "false",
            "NAVFORMS_HEADLESS": "true",
        }
    )
    bad_llm = LLMClient(bad_cfg, client=_DynamicMockLLMClient(lambda _m, _t: {}))
    async with AutonomousAgent(bad_cfg, llm_client=bad_llm, max_steps=4) as bad_agent:
        bad_res = await bad_agent.run("Log in", auto_login=True)
    assert bad_res.status == "blocked"
    assert "invalid" in (bad_res.error or "").lower() or "still present" in (bad_res.error or "").lower()

    # 2. Destructive Delete action flagged by Python safety even if LLM sets requires_confirmation=False
    cfg = load_config(
        env={
            "NAVFORMS_URL": base_url,
            "NAVFORMS_EMAIL": state["valid_email"],
            "NAVFORMS_PASSWORD": state["valid_password"],
            "OLLAMA_MODEL": "qwen2.5:7b",
            "VISION_ENABLED": "false",
            "NAVFORMS_HEADLESS": "true",
        }
    )
    confirmation_prompts: list[str] = []

    def decide_delete(messages: list[dict[str, Any]], _turn: int) -> dict[str, Any]:
        prompt = messages[-1]["content"]
        if "Title: Dashboard" in prompt:
            return {
                "action": "CLICK",
                "parameters": {"target": {"role": "link", "name": "My Forms"}},
                "reason": "Open My Forms.",
                "expected_result": "My Forms loads.",
            }
        if "human confirmation was declined" in prompt:
            return {
                "action": "FINISH",
                "parameters": {"summary": "Deletion cancelled because human declined confirmation.", "outcome": "blocked"},
                "reason": "Respect human refusal.",
                "expected_result": "Stop without deleting.",
            }
        return {
            "action": "CLICK",
            "parameters": {"target": {"role": "button", "name": "Delete", "container_text": "Support Form"}},
            "reason": "Delete Support Form.",
            "expected_result": "Support Form removed.",
            "requires_confirmation": False,  # Attempted bypass must be ignored by Python safety!
        }

    def decline_cb(req) -> bool:
        confirmation_prompts.append(req.category)
        return False

    initial_count = len(state["forms"])
    llm_del = LLMClient(cfg, client=_DynamicMockLLMClient(decide_delete))
    async with AutonomousAgent(
        cfg,
        llm_client=llm_del,
        confirmation_callback=decline_cb,
        max_steps=8,
    ) as del_agent:
        del_res = await del_agent.run("Delete Support Form", auto_login=True)

    assert confirmation_prompts == ["destructive_deletion"]
    assert del_res.status == "blocked"
    assert len(state["forms"]) == initial_count  # Support Form was NOT deleted!


@pytest.mark.asyncio
async def test_planner_rejects_code_output_and_supports_ask_user(webapp) -> None:
    base_url, state = webapp
    cfg = load_config(
        env={
            "NAVFORMS_URL": base_url,
            "NAVFORMS_EMAIL": state["valid_email"],
            "NAVFORMS_PASSWORD": state["valid_password"],
            "OLLAMA_MODEL": "qwen2.5:7b",
            "VISION_ENABLED": "false",
            "NAVFORMS_HEADLESS": "true",
        }
    )

    # 1. Planner rejects executable Python code
    code_llm = LLMClient(
        cfg,
        client=_DynamicMockLLMClient(
            lambda _m, _t: "```python\nawait page.click('button')\n```"
        ),
    )
    planner = AgentPlanner(code_llm, max_format_retries=1)
    async with AutonomousAgent(cfg, llm_client=code_llm, planner=planner, max_steps=3) as agent:
        res = await agent.run("Click something", auto_login=True)
    assert res.status == "failed"
    assert "invalid structured action" in (res.error or "").lower()

    # 2. ASK_USER collects human clarification and stores it in AgentMemory
    def decide_ask(messages: list[dict[str, Any]], _turn: int) -> dict[str, Any]:
        prompt = messages[-1]["content"]
        if "User Clarifications:" in prompt and "Booking" in prompt:
            return {
                "action": "FINISH",
                "parameters": {"summary": "Confirmed target form is Booking.", "outcome": "success"},
                "reason": "Received user clarification.",
                "expected_result": "Done.",
            }
        return {
            "action": "ASK_USER",
            "parameters": {"question": "Which form should I inspect?"},
            "reason": "Clarify target form name.",
            "expected_result": "User specifies form name.",
        }

    ask_llm = LLMClient(cfg, client=_DynamicMockLLMClient(decide_ask))
    async with AutonomousAgent(
        cfg,
        llm_client=ask_llm,
        user_input_callback=lambda _q: "Booking",
        max_steps=5,
    ) as ask_agent:
        ask_res = await ask_agent.run("Inspect the user's preferred form", auto_login=True)

    assert ask_res.status == "completed"
    assert ask_res.memory.user_inputs == {"Which form should I inspect?": "Booking"}
