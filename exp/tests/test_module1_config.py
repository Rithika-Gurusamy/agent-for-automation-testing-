"""Tests for Module 1 configuration loading, validation, endpoint resolution, and secret masking."""

from __future__ import annotations

import io
import logging
from pathlib import Path

import pytest

from core.config import (
    REDACTED_PLACEHOLDER,
    ConfigurationError,
    OllamaAuthType,
    OllamaDeploymentType,
    SecretRedactingFilter,
    configure_logging,
    load_config,
    redact_secrets,
    resolve_ollama_endpoint,
)
from core.llm_client import build_ollama_async_client


def _base_env(**overrides: str) -> dict[str, str]:
    env = {
        "NAVFORMS_URL": "https://navforms.example.com",
        "NAVFORMS_EMAIL": "agent@example.com",
        "NAVFORMS_PASSWORD": "super-secret-password-123",
        "OLLAMA_HOST": "http://127.0.0.1:11434",
        "OLLAMA_API_KEY": "",
        "OLLAMA_MODEL": "qwen2.5:7b",
        "NAVFORMS_HEADLESS": "true",
        "NAVFORMS_SLOW_MO": "50",
        "VISION_ENABLED": "true",
        "VISION_PROVIDER": "ollama",
        "VISION_MODEL": "qwen2.5vl:7b",
        "VISION_CONFIDENCE_THRESHOLD": "0.7",
        "VISION_TIMEOUT": "30",
        "VISION_MAX_RECOVERY_ATTEMPTS": "3",
    }
    env.update(overrides)
    return env


def test_load_config_from_dotenv_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text(
        "\n".join(
            [
                "NAVFORMS_URL=https://forms.example.org/",
                "NAVFORMS_EMAIL=tester@example.org",
                "NAVFORMS_PASSWORD=my-dotenv-password",
                "OLLAMA_HOST=http://localhost:11434",
                "OLLAMA_MODEL=llama3.2",
                "NAVFORMS_HEADLESS=false",
                "NAVFORMS_SLOW_MO=100",
                "VISION_ENABLED=true",
                "VISION_PROVIDER=ollama",
                "VISION_MODEL=llava:7b",
                "VISION_CONFIDENCE_THRESHOLD=0.75",
                "VISION_TIMEOUT=25",
                "VISION_MAX_RECOVERY_ATTEMPTS=4",
            ]
        ),
        encoding="utf-8",
    )

    for key in list(_base_env().keys()):
        monkeypatch.delenv(key, raising=False)

    cfg = load_config(env_path=env_file, override=True)

    assert cfg.navforms.url == "https://forms.example.org"
    assert cfg.navforms.email == "tester@example.org"
    assert cfg.navforms.headless is False
    assert cfg.navforms.slow_mo == 100
    assert cfg.navforms.get_credentials() == ("tester@example.org", "my-dotenv-password")

    assert cfg.ollama.host == "http://localhost:11434"
    assert cfg.ollama.model == "llama3.2"
    assert cfg.ollama.deployment_type == OllamaDeploymentType.LOCAL
    assert cfg.ollama.auth_type == OllamaAuthType.NONE

    assert cfg.vision.enabled is True
    assert cfg.vision.provider == "ollama"
    assert cfg.vision.model == "llava:7b"
    assert cfg.vision.confidence_threshold == 0.75
    assert cfg.vision.timeout == 25.0
    assert cfg.vision.max_recovery_attempts == 4


def test_local_vs_hosted_endpoint_resolution(monkeypatch: pytest.MonkeyPatch) -> None:
    local_ep = resolve_ollama_endpoint(None, None)
    assert local_ep.base_url == "http://127.0.0.1:11434"
    assert local_ep.deployment_type == OllamaDeploymentType.LOCAL
    assert local_ep.auth_type == OllamaAuthType.NONE

    hosted_ep = resolve_ollama_endpoint("ollama.com", "sk-hosted-secret")
    assert hosted_ep.base_url == "https://ollama.com"
    assert hosted_ep.deployment_type == OllamaDeploymentType.HOSTED
    assert hosted_ep.auth_type == OllamaAuthType.BEARER

    remote_https_ep = resolve_ollama_endpoint("https://ollama.mycompany.com/", "sk-remote")
    assert remote_https_ep.base_url == "https://ollama.mycompany.com"
    assert remote_https_ep.deployment_type == OllamaDeploymentType.HOSTED
    assert remote_https_ep.auth_type == OllamaAuthType.BEARER

    # Verify hosted endpoint sets Bearer header while local unauthenticated endpoint
    # does NOT inherit an ambient OLLAMA_API_KEY from process env.
    monkeypatch.setenv("OLLAMA_API_KEY", "ambient-should-not-leak-to-local")
    local_cfg = load_config(env=_base_env(OLLAMA_HOST="http://127.0.0.1:11434", OLLAMA_API_KEY=""))
    local_client = build_ollama_async_client(local_cfg.ollama)
    assert "authorization" not in local_client._client.headers

    hosted_cfg = load_config(
        env=_base_env(OLLAMA_HOST="https://ollama.com", OLLAMA_API_KEY="hosted-key-xyz")
    )
    hosted_client = build_ollama_async_client(hosted_cfg.ollama)
    assert hosted_client._client.headers.get("authorization") == "Bearer hosted-key-xyz"


def test_hosted_endpoint_requires_api_key() -> None:
    with pytest.raises(ConfigurationError, match="OLLAMA_API_KEY is required"):
        load_config(env=_base_env(OLLAMA_HOST="https://ollama.com", OLLAMA_API_KEY=""))

    with pytest.raises(ConfigurationError, match="OLLAMA_API_KEY is required"):
        load_config(env=_base_env(OLLAMA_HOST="https://remote-ollama.example.com", OLLAMA_API_KEY=""))


@pytest.mark.parametrize(
    ("overrides", "expected_error"),
    [
        ({"OLLAMA_MODEL": ""}, "OLLAMA_MODEL"),
        ({"VISION_ENABLED": "true", "VISION_MODEL": ""}, "VISION_MODEL"),
        ({"VISION_ENABLED": "maybe"}, "VISION_ENABLED"),
        ({"VISION_PROVIDER": "unknown_provider"}, "VISION_PROVIDER"),
        ({"VISION_CONFIDENCE_THRESHOLD": "1.5"}, "VISION_CONFIDENCE_THRESHOLD"),
        ({"VISION_CONFIDENCE_THRESHOLD": "-0.2"}, "VISION_CONFIDENCE_THRESHOLD"),
        ({"VISION_TIMEOUT": "0"}, "VISION_TIMEOUT"),
        ({"VISION_MAX_RECOVERY_ATTEMPTS": "-1"}, "VISION_MAX_RECOVERY_ATTEMPTS"),
        ({"NAVFORMS_URL": "not-a-valid-url"}, "NAVFORMS_URL"),
        ({"NAVFORMS_URL": "ftp://example.com"}, "NAVFORMS_URL"),
        ({"NAVFORMS_EMAIL": "only-email@example.com", "NAVFORMS_PASSWORD": ""}, "NAVFORMS_PASSWORD"),
        ({"NAVFORMS_EMAIL": "", "NAVFORMS_PASSWORD": "only-password"}, "NAVFORMS_EMAIL"),
        ({"NAVFORMS_HEADLESS": "not-a-bool"}, "NAVFORMS_HEADLESS"),
        ({"NAVFORMS_SLOW_MO": "-10"}, "NAVFORMS_SLOW_MO"),
        ({"OLLAMA_HOST": "ftp://localhost:11434"}, "OLLAMA_HOST"),
    ],
)
def test_invalid_configuration_raises_meaningful_error(
    overrides: dict[str, str], expected_error: str
) -> None:
    with pytest.raises(ConfigurationError, match=expected_error):
        load_config(env=_base_env(**overrides))


def test_vision_model_not_required_when_vision_disabled() -> None:
    cfg = load_config(env=_base_env(VISION_ENABLED="false", VISION_MODEL=""))
    assert cfg.vision.enabled is False
    assert cfg.vision.model is None


def test_require_navforms_credentials_validation() -> None:
    with pytest.raises(ConfigurationError, match="NAVFORMS_URL"):
        load_config(
            env=_base_env(NAVFORMS_URL="", NAVFORMS_EMAIL="", NAVFORMS_PASSWORD=""),
            require_navforms=True,
        )


def test_secrets_are_never_exposed_in_repr_summary_or_logs() -> None:
    password = "ultra-secret-navforms-password-999"
    api_key = "sk-ollama-hosted-secret-888"

    cfg = load_config(
        env=_base_env(
            NAVFORMS_PASSWORD=password,
            OLLAMA_HOST="https://ollama.com",
            OLLAMA_API_KEY=api_key,
        )
    )

    assert password not in repr(cfg)
    assert api_key not in repr(cfg)
    assert password not in str(cfg)
    assert api_key not in str(cfg)

    summary_text = repr(cfg.safe_summary())
    assert password not in summary_text
    assert api_key not in summary_text
    assert cfg.safe_summary()["navforms_password"] == "[SET]"
    assert cfg.safe_summary()["ollama_api_key"] == "[SET]"

    # Test log redaction filter
    stream = io.StringIO()
    logger = logging.getLogger("test_secret_logger")
    logger.handlers.clear()
    logger.propagate = False
    handler = logging.StreamHandler(stream)
    handler.addFilter(SecretRedactingFilter(cfg.get_secret_values()))
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)

    logger.info("Connecting with key=%s and pass=%s", api_key, password)
    logger.error(f"Error payload leaked {api_key} / {password}")

    log_output = stream.getvalue()
    assert password not in log_output
    assert api_key not in log_output
    assert REDACTED_PLACEHOLDER in log_output

    # Ensure configure_logging attaches redactor cleanly
    app_logger = configure_logging(cfg, logger_name="test_app_logger_redaction")
    assert any(
        isinstance(f, SecretRedactingFilter)
        for h in app_logger.handlers
        for f in h.filters
    )
    assert redact_secrets(f"token={api_key}", cfg.get_secret_values()) == f"token={REDACTED_PLACEHOLDER}"
