"""Configuration management, endpoint resolution, and secret protection.

Loads environment variables using python-dotenv, validates required settings
with Pydantic, determines Ollama endpoint and authentication rules for local
vs. hosted deployments, and ensures credentials are never exposed in logs.
"""

from __future__ import annotations

import ipaddress
import logging
import os
import urllib.parse
from enum import Enum
from pathlib import Path
from typing import Any, Iterable, Mapping, Optional, Union

from dotenv import load_dotenv
from pydantic import BaseModel, ConfigDict, Field, SecretStr, ValidationError

REDACTED_PLACEHOLDER = "***REDACTED***"
DEFAULT_OLLAMA_HOST = "http://127.0.0.1:11434"
DEFAULT_OLLAMA_TIMEOUT = 60.0
DEFAULT_OLLAMA_TEMPERATURE = 0.1
DEFAULT_OLLAMA_MAX_TOKENS = 4096

_LOCAL_HOSTNAMES = frozenset({"localhost", "127.0.0.1", "::1", "0.0.0.0", "host.docker.internal"})
_KNOWN_HOSTED_DOMAINS = ("ollama.com", "api.ollama.com")
_SUPPORTED_VISION_PROVIDERS = frozenset({"ollama"})
_SUPPORTED_BROWSER_CHANNELS = frozenset({"chrome", "msedge", "chromium", "bundled"})
_TRUTHY_VALUES = frozenset({"1", "true", "yes", "on"})
_FALSY_VALUES = frozenset({"0", "false", "no", "off"})


class ConfigurationError(ValueError):
    """Raised when application configuration is missing or invalid."""


class OllamaDeploymentType(str, Enum):
    """Supported Ollama deployment topologies."""

    LOCAL = "local"
    HOSTED = "hosted"


class OllamaAuthType(str, Enum):
    """Authentication strategies for Ollama endpoints."""

    NONE = "none"
    BEARER = "bearer"


class OllamaEndpointConfig(BaseModel):
    """Resolved Ollama endpoint URL and authentication mechanism."""

    model_config = ConfigDict(frozen=True)

    raw_host: str
    base_url: str
    deployment_type: OllamaDeploymentType
    auth_type: OllamaAuthType


class NavFormsConfig(BaseModel):
    """Target website credentials and Playwright launch options."""

    model_config = ConfigDict(frozen=True)

    url: Optional[str] = None
    email: Optional[str] = None
    password: Optional[SecretStr] = None
    headless: bool = True
    slow_mo: int = Field(default=0, ge=0)
    browser_channel: Optional[str] = None

    @property
    def browser_display_name(self) -> str:
        """Human-readable browser name reflecting the active Playwright channel."""
        if self.browser_channel == "chrome":
            return "Google Chrome"
        if self.browser_channel:
            return f"Chromium ({self.browser_channel})"
        return "Chromium"

    def has_credentials(self) -> bool:
        """Return True when both email and password are configured."""
        return bool(self.email and self.password and self.password.get_secret_value())

    def get_credentials(self) -> tuple[str, str]:
        """Return (email, password) strictly for browser login execution.

        Raises ConfigurationError if credentials are not configured.
        """
        if not self.has_credentials() or self.password is None or self.email is None:
            raise ConfigurationError(
                "NavForms credentials are not configured. Set both NAVFORMS_EMAIL and NAVFORMS_PASSWORD."
            )
        return self.email, self.password.get_secret_value()


class OllamaConfig(BaseModel):
    """Configuration for the Ollama reasoning client."""

    model_config = ConfigDict(frozen=True)

    host: str
    raw_host: Optional[str] = None
    api_key: Optional[SecretStr] = None
    model: str = Field(min_length=1)
    deployment_type: OllamaDeploymentType
    auth_type: OllamaAuthType
    timeout: float = Field(default=DEFAULT_OLLAMA_TIMEOUT, gt=0.0)
    temperature: float = Field(default=DEFAULT_OLLAMA_TEMPERATURE, ge=0.0, le=2.0)
    max_tokens: int = Field(default=DEFAULT_OLLAMA_MAX_TOKENS, gt=0)
    endpoint: OllamaEndpointConfig


class VisionConfig(BaseModel):
    """Configuration for the conditional vision fallback client."""

    model_config = ConfigDict(frozen=True)

    enabled: bool = True
    provider: str = "ollama"
    model: Optional[str] = None
    confidence_threshold: float = Field(default=0.6, ge=0.0, le=1.0)
    timeout: float = Field(default=45.0, gt=0.0)
    max_recovery_attempts: int = Field(default=2, ge=0)


class AppConfig(BaseModel):
    """Top-level validated application configuration."""

    model_config = ConfigDict(frozen=True)

    navforms: NavFormsConfig
    ollama: OllamaConfig
    vision: VisionConfig

    def get_secret_values(self) -> list[str]:
        """Return non-empty secret strings solely for log/error redaction."""
        secrets: list[str] = []
        if self.navforms.password is not None:
            val = self.navforms.password.get_secret_value()
            if val:
                secrets.append(val)
        if self.ollama.api_key is not None:
            val = self.ollama.api_key.get_secret_value()
            if val:
                secrets.append(val)
        return secrets

    def safe_summary(self) -> dict[str, Any]:
        """Return a credential-free configuration summary safe for terminal logging."""
        return {
            "navforms_url": self.navforms.url or "[NOT SET]",
            "navforms_email": self.navforms.email or "[NOT SET]",
            "navforms_password": "[SET]" if self.navforms.password else "[NOT SET]",
            "navforms_headless": self.navforms.headless,
            "navforms_slow_mo": self.navforms.slow_mo,
            "navforms_browser_channel": self.navforms.browser_channel or "chromium",
            "ollama_host": self.ollama.host,
            "ollama_deployment": self.ollama.deployment_type.value,
            "ollama_auth": self.ollama.auth_type.value,
            "ollama_api_key": "[SET]" if self.ollama.api_key else "[NOT SET]",
            "ollama_model": self.ollama.model,
            "vision_enabled": self.vision.enabled,
            "vision_provider": self.vision.provider,
            "vision_model": self.vision.model or "[NOT SET]",
            "vision_confidence_threshold": self.vision.confidence_threshold,
            "vision_timeout": self.vision.timeout,
            "vision_max_recovery_attempts": self.vision.max_recovery_attempts,
        }


def redact_secrets(text: str, secrets: Iterable[str]) -> str:
    """Scrub all occurrences of configured secrets from text."""
    if not text:
        return text
    sanitized = text
    for secret in secrets:
        if secret:
            sanitized = sanitized.replace(secret, REDACTED_PLACEHOLDER)
    return sanitized


class SecretRedactingFilter(logging.Filter):
    """Logging filter that scrubs known secret values from log records."""

    def __init__(self, secrets: Optional[Iterable[str]] = None) -> None:
        super().__init__()
        self._secrets: list[str] = [s for s in (secrets or ()) if s]

    def update_secrets(self, secrets: Iterable[str]) -> None:
        """Update the list of secrets redacted by this filter."""
        self._secrets = [s for s in secrets if s]

    def filter(self, record: logging.LogRecord) -> bool:
        if not self._secrets:
            return True

        if isinstance(record.msg, str):
            record.msg = redact_secrets(record.msg, self._secrets)

        if record.args:
            if isinstance(record.args, tuple):
                record.args = tuple(
                    redact_secrets(arg, self._secrets) if isinstance(arg, str) else arg
                    for arg in record.args
                )
            elif isinstance(record.args, dict):
                record.args = {
                    k: redact_secrets(v, self._secrets) if isinstance(v, str) else v
                    for k, v in record.args.items()
                }

        if record.exc_text and isinstance(record.exc_text, str):
            record.exc_text = redact_secrets(record.exc_text, self._secrets)

        return True


def configure_logging(
    config: Optional[AppConfig] = None,
    *,
    level: int = logging.INFO,
    logger_name: str = "browser_agent",
) -> logging.Logger:
    """Configure a logger with secret redaction enabled."""
    logger = logging.getLogger(logger_name)
    logger.setLevel(level)

    secrets = config.get_secret_values() if config is not None else []
    redactor = SecretRedactingFilter(secrets)

    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(
            logging.Formatter("%(asctime)s | %(levelname)-8s | %(name)s | %(message)s")
        )
        handler.addFilter(redactor)
        logger.addHandler(handler)
    else:
        for handler in logger.handlers:
            existing = [f for f in handler.filters if isinstance(f, SecretRedactingFilter)]
            if existing:
                for f in existing:
                    f.update_secrets(secrets)
            else:
                handler.addFilter(redactor)

    return logger


def _clean_env_value(raw: Optional[str]) -> Optional[str]:
    if raw is None:
        return None
    stripped = raw.strip()
    return stripped if stripped else None


def _parse_bool(raw: Optional[str], var_name: str, default: bool) -> bool:
    cleaned = _clean_env_value(raw)
    if cleaned is None:
        return default
    lowered = cleaned.lower()
    if lowered in _TRUTHY_VALUES:
        return True
    if lowered in _FALSY_VALUES:
        return False
    raise ConfigurationError(
        f"Invalid boolean value for {var_name}: '{cleaned}'. Expected true/false (or 1/0, yes/no)."
    )


def _parse_int(
    raw: Optional[str],
    var_name: str,
    default: int,
    *,
    min_value: Optional[int] = None,
) -> int:
    cleaned = _clean_env_value(raw)
    if cleaned is None:
        return default
    try:
        value = int(cleaned)
    except ValueError as exc:
        raise ConfigurationError(
            f"Invalid integer value for {var_name}: '{cleaned}'."
        ) from exc
    if min_value is not None and value < min_value:
        raise ConfigurationError(
            f"Invalid value for {var_name}: {value}. Must be >= {min_value}."
        )
    return value


def _parse_float(
    raw: Optional[str],
    var_name: str,
    default: float,
    *,
    min_value: Optional[float] = None,
    max_value: Optional[float] = None,
    exclusive_min: bool = False,
) -> float:
    cleaned = _clean_env_value(raw)
    if cleaned is None:
        return default
    try:
        value = float(cleaned)
    except ValueError as exc:
        raise ConfigurationError(
            f"Invalid numeric value for {var_name}: '{cleaned}'."
        ) from exc

    if min_value is not None:
        if exclusive_min and value <= min_value:
            raise ConfigurationError(
                f"Invalid value for {var_name}: {value}. Must be > {min_value}."
            )
        if not exclusive_min and value < min_value:
            raise ConfigurationError(
                f"Invalid value for {var_name}: {value}. Must be >= {min_value}."
            )
    if max_value is not None and value > max_value:
        raise ConfigurationError(
            f"Invalid value for {var_name}: {value}. Must be <= {max_value}."
        )
    return value


def _validate_http_url(raw_url: str, var_name: str) -> str:
    parsed = urllib.parse.urlsplit(raw_url)
    if parsed.scheme.lower() not in {"http", "https"} or not parsed.netloc:
        raise ConfigurationError(
            f"Invalid URL for {var_name}: '{raw_url}'. Expected an http:// or https:// URL."
        )
    return raw_url.rstrip("/")


def _is_known_hosted_domain(hostname: str) -> bool:
    lowered = hostname.lower()
    return any(lowered == domain or lowered.endswith(f".{domain}") for domain in _KNOWN_HOSTED_DOMAINS)


def _is_local_hostname(hostname: str) -> bool:
    lowered = hostname.lower()
    if lowered in _LOCAL_HOSTNAMES:
        return True
    try:
        ip = ipaddress.ip_address(lowered)
        return ip.is_loopback
    except ValueError:
        return False


def resolve_ollama_endpoint(
    raw_host: Optional[str],
    api_key: Optional[str],
) -> OllamaEndpointConfig:
    """Resolve endpoint URL, deployment type, and auth strategy for Ollama.

    Local endpoints (localhost / loopback) default to unauthenticated HTTP,
    while hosted Ollama endpoints (e.g. https://ollama.com or remote HTTPS)
    require an OLLAMA_API_KEY and use Bearer authentication.
    """
    cleaned_host = _clean_env_value(raw_host)
    cleaned_key = _clean_env_value(api_key)

    if cleaned_host is None:
        normalized_url = DEFAULT_OLLAMA_HOST
        deployment = OllamaDeploymentType.LOCAL
        auth = OllamaAuthType.BEARER if cleaned_key else OllamaAuthType.NONE
        return OllamaEndpointConfig(
            raw_host=DEFAULT_OLLAMA_HOST,
            base_url=normalized_url,
            deployment_type=deployment,
            auth_type=auth,
        )

    if "://" in cleaned_host:
        scheme, _, remainder = cleaned_host.partition("://")
        scheme = scheme.lower()
        if scheme not in {"http", "https"}:
            raise ConfigurationError(
                f"Invalid OLLAMA_HOST scheme '{scheme}'. Only http and https are supported."
            )
        if not remainder or remainder.startswith("/"):
            raise ConfigurationError(
                f"Invalid OLLAMA_HOST '{cleaned_host}': missing hostname."
            )
        candidate = f"{scheme}://{remainder}"
    else:
        host_only = cleaned_host.split("/")[0].split(":")[0].strip("[]").lower()
        if _is_known_hosted_domain(host_only):
            scheme = "https"
            default_port = None
        else:
            scheme = "http"
            default_port = 11434 if ":" not in cleaned_host.split("/")[0].lstrip("[") else None
        candidate = f"{scheme}://{cleaned_host}"
        if default_port is not None:
            parsed_tmp = urllib.parse.urlsplit(candidate)
            if parsed_tmp.port is None and parsed_tmp.hostname:
                host_part = parsed_tmp.hostname
                try:
                    if isinstance(ipaddress.ip_address(host_part), ipaddress.IPv6Address):
                        host_part = f"[{host_part}]"
                except ValueError:
                    pass
                path_part = parsed_tmp.path.rstrip("/")
                candidate = f"{scheme}://{host_part}:{default_port}{path_part}"

    try:
        parsed = urllib.parse.urlsplit(candidate)
        port = parsed.port  # Validates range 0..65535
    except ValueError as exc:
        raise ConfigurationError(
            f"Invalid OLLAMA_HOST '{cleaned_host}': {exc}"
        ) from exc

    hostname = parsed.hostname
    if not hostname:
        raise ConfigurationError(
            f"Invalid OLLAMA_HOST '{cleaned_host}': could not determine hostname."
        )

    is_local = _is_local_hostname(hostname)
    is_hosted_domain = _is_known_hosted_domain(hostname)
    is_hosted = is_hosted_domain or (parsed.scheme == "https" and not is_local)

    deployment = OllamaDeploymentType.HOSTED if is_hosted else OllamaDeploymentType.LOCAL

    if deployment == OllamaDeploymentType.HOSTED and not cleaned_key:
        raise ConfigurationError(
            f"OLLAMA_API_KEY is required when connecting to hosted Ollama endpoint '{cleaned_host}'."
        )

    auth = OllamaAuthType.BEARER if cleaned_key else OllamaAuthType.NONE

    host_fmt = hostname
    try:
        if isinstance(ipaddress.ip_address(hostname), ipaddress.IPv6Address):
            host_fmt = f"[{hostname}]"
    except ValueError:
        pass

    netloc = f"{host_fmt}:{port}" if port is not None else host_fmt
    clean_path = parsed.path.rstrip("/")
    base_url = f"{parsed.scheme}://{netloc}{clean_path}"

    return OllamaEndpointConfig(
        raw_host=cleaned_host,
        base_url=base_url,
        deployment_type=deployment,
        auth_type=auth,
    )


def load_config(
    env_path: Optional[Union[str, Path]] = None,
    *,
    override: bool = False,
    require_navforms: bool = False,
    env: Optional[Mapping[str, str]] = None,
) -> AppConfig:
    """Load, validate, and return the application configuration.

    Args:
        env_path: Optional path to a .env file. Ignored when ``env`` is supplied.
        override: Whether .env values overwrite existing process environment variables.
        require_navforms: When True, requires NAVFORMS_URL, NAVFORMS_EMAIL, and NAVFORMS_PASSWORD.
        env: Optional mapping used instead of ``os.environ`` (primarily for deterministic testing).

    Raises:
        ConfigurationError: If required values are missing or any setting is invalid.
    """
    if env is None:
        if env_path is not None:
            path_obj = Path(env_path)
            if not path_obj.is_file():
                raise ConfigurationError(f"Environment file not found: {path_obj}")
            load_dotenv(dotenv_path=path_obj, override=override)
        else:
            load_dotenv(override=override)
        source: Mapping[str, str] = os.environ
    else:
        source = env

    # 1. NavForms target & browser configuration
    raw_url = _clean_env_value(source.get("NAVFORMS_URL"))
    navforms_url = _validate_http_url(raw_url, "NAVFORMS_URL") if raw_url else None
    navforms_email = _clean_env_value(source.get("NAVFORMS_EMAIL"))
    navforms_password_raw = _clean_env_value(source.get("NAVFORMS_PASSWORD"))

    if bool(navforms_email) != bool(navforms_password_raw):
        raise ConfigurationError(
            "Incomplete NavForms credentials: both NAVFORMS_EMAIL and NAVFORMS_PASSWORD must be provided together."
        )

    if require_navforms:
        missing = []
        if not navforms_url:
            missing.append("NAVFORMS_URL")
        if not navforms_email:
            missing.append("NAVFORMS_EMAIL")
        if not navforms_password_raw:
            missing.append("NAVFORMS_PASSWORD")
        if missing:
            raise ConfigurationError(
                f"Missing required NavForms configuration: {', '.join(missing)}."
            )

    navforms_headless = _parse_bool(source.get("NAVFORMS_HEADLESS"), "NAVFORMS_HEADLESS", True)
    navforms_slow_mo = _parse_int(
        source.get("NAVFORMS_SLOW_MO"), "NAVFORMS_SLOW_MO", 0, min_value=0
    )
    raw_channel = _clean_env_value(source.get("NAVFORMS_BROWSER_CHANNEL"))
    if raw_channel is None:
        navforms_browser_channel: Optional[str] = None if navforms_headless else "chrome"
    else:
        lowered_channel = raw_channel.lower()
        if lowered_channel not in _SUPPORTED_BROWSER_CHANNELS:
            raise ConfigurationError(
                f"Unsupported NAVFORMS_BROWSER_CHANNEL '{raw_channel}'. "
                f"Supported values: {', '.join(sorted(_SUPPORTED_BROWSER_CHANNELS))}."
            )
        navforms_browser_channel = (
            None if lowered_channel in {"chromium", "bundled"} else lowered_channel
        )

    # 2. Ollama reasoning configuration
    raw_ollama_host = _clean_env_value(source.get("OLLAMA_HOST"))
    raw_ollama_key = _clean_env_value(source.get("OLLAMA_API_KEY"))
    ollama_model = _clean_env_value(source.get("OLLAMA_MODEL"))
    if not ollama_model:
        raise ConfigurationError(
            "Missing required configuration: OLLAMA_MODEL must be set to a valid Ollama model name."
        )

    endpoint = resolve_ollama_endpoint(raw_ollama_host, raw_ollama_key)

    # 3. Vision fallback configuration
    vision_enabled = _parse_bool(source.get("VISION_ENABLED"), "VISION_ENABLED", True)
    vision_provider = (_clean_env_value(source.get("VISION_PROVIDER")) or "ollama").lower()
    if vision_provider not in _SUPPORTED_VISION_PROVIDERS:
        raise ConfigurationError(
            f"Unsupported VISION_PROVIDER '{vision_provider}'. "
            f"Supported providers: {', '.join(sorted(_SUPPORTED_VISION_PROVIDERS))}."
        )

    vision_model = _clean_env_value(source.get("VISION_MODEL"))
    if vision_enabled and not vision_model:
        raise ConfigurationError(
            "Missing required configuration: VISION_MODEL must be set when VISION_ENABLED=true."
        )

    vision_confidence = _parse_float(
        source.get("VISION_CONFIDENCE_THRESHOLD"),
        "VISION_CONFIDENCE_THRESHOLD",
        0.6,
        min_value=0.0,
        max_value=1.0,
    )
    vision_timeout = _parse_float(
        source.get("VISION_TIMEOUT"),
        "VISION_TIMEOUT",
        45.0,
        min_value=0.0,
        exclusive_min=True,
    )
    vision_max_recovery = _parse_int(
        source.get("VISION_MAX_RECOVERY_ATTEMPTS"),
        "VISION_MAX_RECOVERY_ATTEMPTS",
        2,
        min_value=0,
    )

    try:
        return AppConfig(
            navforms=NavFormsConfig(
                url=navforms_url,
                email=navforms_email,
                password=SecretStr(navforms_password_raw) if navforms_password_raw else None,
                headless=navforms_headless,
                slow_mo=navforms_slow_mo,
                browser_channel=navforms_browser_channel,
            ),
            ollama=OllamaConfig(
                host=endpoint.base_url,
                raw_host=raw_ollama_host,
                api_key=SecretStr(raw_ollama_key) if raw_ollama_key else None,
                model=ollama_model,
                deployment_type=endpoint.deployment_type,
                auth_type=endpoint.auth_type,
                endpoint=endpoint,
            ),
            vision=VisionConfig(
                enabled=vision_enabled,
                provider=vision_provider,
                model=vision_model,
                confidence_threshold=vision_confidence,
                timeout=vision_timeout,
                max_recovery_attempts=vision_max_recovery,
            ),
        )
    except ValidationError as exc:
        raise ConfigurationError(f"Invalid configuration: {exc}") from exc
