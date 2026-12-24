"""Tests for Module 1 LLMClient, VisionClient, and Pydantic response validation."""

from __future__ import annotations

import asyncio
import base64
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Thread
from typing import Any

import httpx
import ollama
import pytest
from pydantic import BaseModel, Field

from core.config import AppConfig, load_config
from core.llm_client import (
    LLMAuthenticationError,
    LLMClient,
    LLMClientError,
    LLMConnectionError,
    LLMModelNotFoundError,
    LLMResponseFormatError,
    LLMTimeoutError,
)
from core.schemas import ChatMessage, ElementKind, MessageRole, VisionObservation
from core.vision_client import (
    VisionAuthenticationError,
    VisionClient,
    VisionConnectionError,
    VisionDisabledError,
    VisionInputError,
    VisionLowConfidenceError,
    VisionModelUnavailableError,
    VisionResponseError,
    VisionTimeoutError,
)


def _make_config(**overrides: str) -> AppConfig:
    env = {
        "NAVFORMS_URL": "https://navforms.example.com",
        "NAVFORMS_EMAIL": "agent@example.com",
        "NAVFORMS_PASSWORD": "navforms-secret-password",
        "OLLAMA_HOST": "http://127.0.0.1:11434",
        "OLLAMA_API_KEY": "",
        "OLLAMA_MODEL": "qwen2.5:7b",
        "NAVFORMS_HEADLESS": "true",
        "NAVFORMS_SLOW_MO": "0",
        "VISION_ENABLED": "true",
        "VISION_PROVIDER": "ollama",
        "VISION_MODEL": "qwen2.5vl:7b",
        "VISION_CONFIDENCE_THRESHOLD": "0.65",
        "VISION_TIMEOUT": "5",
        "VISION_MAX_RECOVERY_ATTEMPTS": "2",
    }
    env.update(overrides)
    return load_config(env=env)


class _DummyStructuredDecision(BaseModel):
    action: str
    target_label: str
    confidence: float = Field(ge=0.0, le=1.0)


class _FakeOllamaSDKClient:
    """In-memory mock matching ``ollama.AsyncClient`` interface."""

    def __init__(self, *, handler=None, list_handler=None) -> None:
        self.calls: list[dict[str, Any]] = []
        self._handler = handler
        self._list_handler = list_handler

    async def chat(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        if self._handler is None:
            return {"model": kwargs["model"], "message": {"role": "assistant", "content": "ok"}}
        result = self._handler(kwargs)
        if asyncio.iscoroutine(result):
            return await result
        return result

    async def list(self) -> Any:
        if self._list_handler is None:
            return {"models": [{"model": "qwen2.5:7b"}, {"model": "qwen2.5vl:7b"}]}
        result = self._list_handler()
        if asyncio.iscoroutine(result):
            return await result
        return result


# ---------------------------------------------------------------------------
# LLMClient unit tests
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_llm_client_conversation_and_options() -> None:
    cfg = _make_config()
    fake = _FakeOllamaSDKClient(
        handler=lambda kw: {
            "model": kw["model"],
            "message": {"role": "assistant", "content": "I will inspect the page first."},
            "prompt_eval_count": 42,
            "eval_count": 12,
            "total_duration": 15_000_000,
            "done_reason": "stop",
        }
    )
    client = LLMClient(cfg, client=fake)

    messages = [
        ChatMessage(role=MessageRole.SYSTEM, content="You are an autonomous browser agent."),
        {"role": "user", "content": "Open My Forms"},
        ChatMessage(role=MessageRole.ASSISTANT, content="Checking navigation menu."),
        {"role": "user", "content": "Proceed"},
    ]

    resp = await client.chat(
        messages,
        temperature=0.25,
        max_tokens=256,
        top_p=0.9,
        stop=["DONE"],
    )

    assert resp.content == "I will inspect the page first."
    assert resp.model == "qwen2.5:7b"
    assert resp.prompt_tokens == 42
    assert resp.completion_tokens == 12
    assert resp.total_duration_ms == pytest.approx(15.0)
    assert resp.done_reason == "stop"

    sent = fake.calls[0]
    assert sent["model"] == "qwen2.5:7b"
    assert [m["role"] for m in sent["messages"]] == ["system", "user", "assistant", "user"]
    assert sent["options"] == {
        "temperature": 0.25,
        "num_predict": 256,
        "top_p": 0.9,
        "stop": ["DONE"],
    }


@pytest.mark.asyncio
async def test_llm_client_structured_json_and_pydantic_validation() -> None:
    cfg = _make_config()
    fenced_json = '```json\n{"action": "click", "target_label": "Duplicate", "confidence": 0.92}\n```'
    fake = _FakeOllamaSDKClient(
        handler=lambda kw: {"model": kw["model"], "message": {"content": fenced_json}}
    )
    client = LLMClient(cfg, client=fake)

    decision = await client.chat_structured(
        [{"role": "user", "content": "Pick next action"}],
        _DummyStructuredDecision,
    )
    assert decision.action == "click"
    assert decision.target_label == "Duplicate"
    assert decision.confidence == 0.92
    assert isinstance(fake.calls[0]["format"], dict)
    assert "properties" in fake.calls[0]["format"]

    # Plain "json" mode also parses JSON cleanly
    json_resp = await client.chat(
        [{"role": "user", "content": "Return JSON"}],
        response_format="json",
    )
    assert json_resp.parsed_json == {
        "action": "click",
        "target_label": "Duplicate",
        "confidence": 0.92,
    }
    assert fake.calls[1]["format"] == "json"


@pytest.mark.asyncio
async def test_llm_client_rejects_malformed_or_code_responses() -> None:
    cfg = _make_config()

    # Model attempts to output executable Python/Playwright code instead of JSON
    code_payload = "```python\nawait page.click('#duplicate')\n```"
    fake_code = _FakeOllamaSDKClient(
        handler=lambda kw: {"model": kw["model"], "message": {"content": code_payload}}
    )
    client_code = LLMClient(cfg, client=fake_code)
    with pytest.raises(LLMResponseFormatError):
        await client_code.chat_structured(
            [{"role": "user", "content": "Click duplicate"}],
            _DummyStructuredDecision,
        )

    # Empty response content
    fake_empty = _FakeOllamaSDKClient(
        handler=lambda kw: {"model": kw["model"], "message": {"content": "   "}}
    )
    client_empty = LLMClient(cfg, client=fake_empty)
    with pytest.raises(LLMResponseFormatError):
        await client_empty.chat([{"role": "user", "content": "Hello"}])

    # Invalid message list rejected before calling Ollama
    with pytest.raises(LLMClientError):
        await client_empty.chat([])


@pytest.mark.asyncio
async def test_llm_client_handles_timeouts_connections_and_api_errors() -> None:
    secret_key = "sk-very-secret-test-key"
    cfg = _make_config(
        OLLAMA_HOST="https://ollama.com",
        OLLAMA_API_KEY=secret_key,
    )

    # Timeout
    async def slow_handler(_kw: dict[str, Any]) -> Any:
        await asyncio.sleep(0.3)
        return {"message": {"content": "late"}}

    timeout_client = LLMClient(cfg, client=_FakeOllamaSDKClient(handler=slow_handler))
    with pytest.raises(LLMTimeoutError, match="timed out"):
        await timeout_client.chat([{"role": "user", "content": "hi"}], timeout=0.05)

    # Connection error with secret redaction
    def conn_err(_kw: dict[str, Any]) -> Any:
        raise httpx.ConnectError(f"cannot connect using {secret_key}")

    conn_client = LLMClient(cfg, client=_FakeOllamaSDKClient(handler=conn_err))
    with pytest.raises(LLMConnectionError) as exc_info:
        await conn_client.chat([{"role": "user", "content": "hi"}])
    assert secret_key not in str(exc_info.value)

    # 401 Auth error
    def auth_err(_kw: dict[str, Any]) -> Any:
        raise ollama.ResponseError("unauthorized", status_code=401)

    auth_client = LLMClient(cfg, client=_FakeOllamaSDKClient(handler=auth_err))
    with pytest.raises(LLMAuthenticationError, match="Authentication failed"):
        await auth_client.chat([{"role": "user", "content": "hi"}])

    # 404 Model not found
    def not_found_err(_kw: dict[str, Any]) -> Any:
        raise ollama.ResponseError("model 'qwen2.5:7b' not found", status_code=404)

    missing_client = LLMClient(cfg, client=_FakeOllamaSDKClient(handler=not_found_err))
    with pytest.raises(LLMModelNotFoundError, match="not found"):
        await missing_client.chat([{"role": "user", "content": "hi"}])


# ---------------------------------------------------------------------------
# VisionClient unit tests
# ---------------------------------------------------------------------------


def _sample_png_bytes() -> bytes:
    # Minimal valid PNG header + IEND chunk bytes for testing
    return (
        b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01"
        b"\x08\x06\x00\x00\x00\x1f\x15c4\x00\x00\x00\x0bIDATx\x9cc`\x00\x00\x00\x02\x00\x01"
        b"\xe2!\xbc3\x00\x00\x00\x00IEND\xaeB`\x82"
    )


@pytest.mark.asyncio
async def test_vision_client_analyzes_screenshot_and_categorizes_elements(tmp_path: Path) -> None:
    cfg = _make_config(VISION_CONFIDENCE_THRESHOLD="0.65")
    observation_payload = {
        "page_summary": "NavForms dashboard showing My Forms list and Duplicate action.",
        "confidence": 0.88,
        "elements": [
            {
                "element_type": "button",
                "label": "Duplicate",
                "location_hint": "booking form row menu",
                "confidence": 0.91,
                "is_enabled": True,
                "suggested_action": "click",
            },
            {
                "element_type": "textbox",
                "label": "Search forms",
                "location_hint": "top bar",
                "confidence": 0.85,
                "is_enabled": True,
                "suggested_action": "fill",
            },
            {
                "element_type": "select",
                "label": "Filter by status",
                "location_hint": "toolbar",
                "confidence": 0.80,
                "is_enabled": True,
                "suggested_action": "select",
            },
            {
                "element_type": "link",
                "label": "My Forms",
                "location_hint": "left sidebar",
                "confidence": 0.95,
                "is_enabled": True,
                "suggested_action": "click",
            },
        ],
        "blocking_ui": None,
        "needs_retry": False,
    }

    fake = _FakeOllamaSDKClient(
        handler=lambda kw: {
            "model": kw["model"],
            "message": {"content": json.dumps(observation_payload)},
        }
    )
    vision = VisionClient(cfg, client=fake)

    # Test with bytes, Path, and data URI inputs
    png_bytes = _sample_png_bytes()
    obs_bytes = await vision.analyze_screenshot(png_bytes, instruction="Find booking form")
    assert isinstance(obs_bytes, VisionObservation)
    assert obs_bytes.meets_threshold is True
    assert obs_bytes.confidence == pytest.approx(0.88)
    assert len(obs_bytes.buttons) == 1
    assert obs_bytes.buttons[0].label == "Duplicate"
    assert len(obs_bytes.text_fields) == 1
    assert obs_bytes.text_fields[0].element_type == ElementKind.TEXT_FIELD
    assert len(obs_bytes.dropdowns) == 1
    assert obs_bytes.dropdowns[0].element_type == ElementKind.DROPDOWN
    assert len(obs_bytes.other_interactive_elements) == 1

    img_path = tmp_path / "screen.png"
    img_path.write_bytes(png_bytes)
    obs_path = await vision.analyze_screenshot(img_path)
    assert obs_path.page_summary.startswith("NavForms")

    b64_uri = "data:image/png;base64," + base64.b64encode(png_bytes).decode("ascii")
    obs_uri = await vision.analyze_screenshot(b64_uri)
    assert obs_uri.meets_threshold is True

    # Confirm VISION_MODEL was used, not OLLAMA_MODEL
    assert fake.calls[0]["model"] == "qwen2.5vl:7b"
    assert fake.calls[0]["messages"][1]["images"][0] == base64.b64encode(png_bytes).decode("ascii")


@pytest.mark.asyncio
async def test_vision_client_confidence_threshold_and_disabled_state() -> None:
    low_conf_payload = {
        "page_summary": "Blurry loading state",
        "confidence": 0.35,
        "elements": [],
        "needs_retry": True,
    }
    cfg = _make_config(VISION_CONFIDENCE_THRESHOLD="0.7")
    fake = _FakeOllamaSDKClient(
        handler=lambda kw: {
            "model": kw["model"],
            "message": {"content": json.dumps(low_conf_payload)},
        }
    )
    vision = VisionClient(cfg, client=fake)

    obs = await vision.analyze_screenshot(_sample_png_bytes())
    assert obs.meets_threshold is False
    assert obs.needs_retry is True

    with pytest.raises(VisionLowConfidenceError) as exc_info:
        await vision.analyze_screenshot(_sample_png_bytes(), require_confidence_threshold=True)
    assert exc_info.value.observation.confidence == pytest.approx(0.35)

    disabled_cfg = _make_config(VISION_ENABLED="false", VISION_MODEL="")
    disabled_vision = VisionClient(disabled_cfg, client=fake)
    with pytest.raises(VisionDisabledError):
        await disabled_vision.analyze_screenshot(_sample_png_bytes())


@pytest.mark.asyncio
async def test_vision_client_input_and_error_handling(tmp_path: Path) -> None:
    cfg = _make_config()
    vision = VisionClient(cfg, client=_FakeOllamaSDKClient())

    with pytest.raises(VisionInputError):
        await vision.analyze_screenshot(b"")
    with pytest.raises(VisionInputError):
        await vision.analyze_screenshot(tmp_path / "does_not_exist.png")
    with pytest.raises(VisionInputError):
        await vision.analyze_screenshot("not_valid_base64!!!")

    # Malformed vision JSON rejected
    bad_json_vision = VisionClient(
        cfg,
        client=_FakeOllamaSDKClient(
            handler=lambda kw: {"model": kw["model"], "message": {"content": "not json"}}
        ),
    )
    with pytest.raises(VisionResponseError):
        await bad_json_vision.analyze_screenshot(_sample_png_bytes())

    # Timeout
    async def slow_vision(_kw: dict[str, Any]) -> Any:
        await asyncio.sleep(0.3)
        return {"message": {"content": "{}"}}

    timeout_vision = VisionClient(cfg, client=_FakeOllamaSDKClient(handler=slow_vision))
    with pytest.raises(VisionTimeoutError):
        await timeout_vision.analyze_screenshot(_sample_png_bytes(), timeout=0.05)

    # Model unavailable via health_check list()
    missing_model_vision = VisionClient(
        cfg,
        client=_FakeOllamaSDKClient(
            list_handler=lambda: {"models": [{"model": "qwen2.5:7b"}]}
        ),
    )
    with pytest.raises(VisionModelUnavailableError):
        await missing_model_vision.health_check(verify_model=True)

    # Connection error & auth error
    conn_vision = VisionClient(
        cfg,
        client=_FakeOllamaSDKClient(handler=lambda _kw: (_ for _ in ()).throw(httpx.ConnectError("down"))),
    )
    with pytest.raises(VisionConnectionError):
        await conn_vision.analyze_screenshot(_sample_png_bytes())

    auth_vision = VisionClient(
        cfg,
        client=_FakeOllamaSDKClient(
            handler=lambda _kw: (_ for _ in ()).throw(ollama.ResponseError("forbidden", status_code=403))
        ),
    )
    with pytest.raises(VisionAuthenticationError):
        await auth_vision.analyze_screenshot(_sample_png_bytes())


# ---------------------------------------------------------------------------
# End-to-end real official ollama.AsyncClient over local HTTP test server
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_real_ollama_async_client_http_roundtrip() -> None:
    """Exercise official ollama.AsyncClient against a real local HTTP server."""
    captured_requests: list[tuple[str, dict[str, str], dict[str, Any]]] = []

    class _MockOllamaHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def do_GET(self) -> None:
            if self.path == "/api/tags":
                body = json.dumps(
                    {"models": [{"name": "qwen2.5:7b"}, {"name": "qwen2.5vl:7b"}]}
                ).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            self.send_response(404)
            self.end_headers()

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length).decode("utf-8")
            payload = json.loads(raw)
            headers_lower = {k.lower(): v for k, v in self.headers.items()}
            captured_requests.append((self.path, headers_lower, payload))

            if self.path == "/api/chat":
                if payload.get("model") == "qwen2.5vl:7b":
                    content = json.dumps(
                        {
                            "page_summary": "Login page with email, password, and Sign In button.",
                            "confidence": 0.94,
                            "elements": [
                                {
                                    "element_type": "text_field",
                                    "label": "Email",
                                    "confidence": 0.95,
                                    "is_enabled": True,
                                },
                                {
                                    "element_type": "button",
                                    "label": "Sign In",
                                    "confidence": 0.97,
                                    "is_enabled": True,
                                },
                            ],
                        }
                    )
                else:
                    content = json.dumps(
                        {"action": "navigate", "target_label": "My Forms", "confidence": 0.9}
                    )
                resp_body = json.dumps(
                    {
                        "model": payload["model"],
                        "created_at": "2026-12-11T00:00:00Z",
                        "message": {"role": "assistant", "content": content},
                        "done": True,
                        "done_reason": "stop",
                        "prompt_eval_count": 20,
                        "eval_count": 10,
                    }
                ).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(resp_body)))
                self.end_headers()
                self.wfile.write(resp_body)
                return

            self.send_response(404)
            self.end_headers()

    server = ThreadingHTTPServer(("127.0.0.1", 0), _MockOllamaHandler)
    port = server.server_address[1]
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()

    try:
        cfg = _make_config(
            OLLAMA_HOST=f"http://127.0.0.1:{port}",
            OLLAMA_API_KEY="",
        )
        async with LLMClient(cfg) as llm, VisionClient(cfg) as vision:
            assert await llm.health_check() is True
            assert await vision.health_check(verify_model=True) is True

            decision = await llm.chat_structured(
                [{"role": "user", "content": "Go to My Forms"}],
                _DummyStructuredDecision,
            )
            assert decision.action == "navigate"
            assert decision.target_label == "My Forms"

            obs = await vision.analyze_screenshot(_sample_png_bytes(), instruction="Inspect login")
            assert obs.meets_threshold is True
            assert len(obs.buttons) == 1
            assert obs.buttons[0].label == "Sign In"
            assert len(obs.text_fields) == 1
            assert obs.text_fields[0].label == "Email"

        assert len(captured_requests) == 2
        assert "authorization" not in captured_requests[0][1]
        assert captured_requests[0][2]["model"] == "qwen2.5:7b"
        assert captured_requests[1][2]["model"] == "qwen2.5vl:7b"

        # Verify Bearer header transmission when OLLAMA_API_KEY is configured
        auth_cfg = _make_config(
            OLLAMA_HOST=f"http://127.0.0.1:{port}",
            OLLAMA_API_KEY="bearer-token-roundtrip-check",
        )
        async with LLMClient(auth_cfg) as authed_llm:
            await authed_llm.chat([{"role": "user", "content": "Ping"}])
        assert captured_requests[2][1].get("authorization") == "Bearer bearer-token-roundtrip-check"
    finally:
        server.shutdown()
        server.server_close()
