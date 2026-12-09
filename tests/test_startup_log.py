"""FOSS-744: logs report the Cognito pool and client ids as set/unset or a label, never their values."""

from __future__ import annotations

import logging
from types import SimpleNamespace

import pytest

from outline_mcp.moneta import http

POOL_ID = "ap-southeast-1_PoolValue"
CLIENT_ID = "cognito-client-id-value"
LOGGER_NAME = "fastmcp.outline_mcp.moneta"


@pytest.fixture
def startup_log(caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch) -> pytest.LogCaptureFixture:
    monkeypatch.setattr(logging.getLogger("fastmcp"), "propagate", True)
    monkeypatch.setattr(http, "OutlineCognitoProvider", lambda **_: SimpleNamespace())
    monkeypatch.setattr(http, "OutlineIssuerProvider", lambda **_: SimpleNamespace())
    monkeypatch.setattr(http, "build_oauth_storage", lambda: None)
    monkeypatch.setattr(http, "_mcp_with", lambda provider: provider)
    monkeypatch.setenv("OIDC_CLIENT_ID", CLIENT_ID)
    monkeypatch.setenv("MCP_BASE_URL", "https://mcp.example.test")
    monkeypatch.setenv("MCP_JWT_SIGNING_KEY", "k" * 64)
    caplog.set_level(logging.INFO, logger=LOGGER_NAME)
    return caplog


def _provider_line(caplog: pytest.LogCaptureFixture, prefix: str) -> str:
    lines = [r.getMessage() for r in caplog.records if r.name == LOGGER_NAME and r.getMessage().startswith(prefix)]
    assert len(lines) == 1
    return lines[0]


def test_cognito_startup_line_hides_pool_and_client_ids(
    startup_log: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("OIDC_ISSUER_URL", raising=False)
    monkeypatch.setenv("COGNITO_USER_POOL_ID", POOL_ID)
    monkeypatch.setenv("COGNITO_AWS_REGION", "ap-southeast-1")
    http.get_cognito_http_mcp()
    line = _provider_line(startup_log, "Cognito provider:")
    assert "pool=set" in line
    assert "client_id=set" in line
    assert "region=ap-southeast-1" in line
    assert POOL_ID not in startup_log.text
    assert CLIENT_ID not in startup_log.text


def test_issuer_startup_line_hides_the_client_id(
    startup_log: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    for key in ("COGNITO_USER_POOL_ID", "COGNITO_AWS_REGION", "OIDC_CLIENT_SECRET"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("OIDC_ISSUER_URL", "https://broker.example.test/")
    http.get_cognito_http_mcp()
    line = _provider_line(startup_log, "Issuer provider:")
    assert "client_id=set" in line
    assert CLIENT_ID not in startup_log.text


def test_presence_reports_set_or_unset() -> None:
    assert http._presence(CLIENT_ID) == "set"
    assert http._presence("") == "unset"
    assert http._presence(None) == "unset"


def test_session_lines_label_the_upstream_client_id(monkeypatch: pytest.MonkeyPatch) -> None:
    from outline_mcp.moneta import session_log

    monkeypatch.setenv("OIDC_CLIENT_ID", CLIENT_ID)
    line = session_log.describe_identity({}, client_id=CLIENT_ID, extra={"reason": "x"})
    assert "client_id=upstream" in line
    assert CLIENT_ID not in line
    assert "client_id=dcr-client-1" in session_log.describe_identity({}, client_id="dcr-client-1")
    assert session_log.loggable_client_id(None) is None


def test_without_an_upstream_client_id_nothing_is_relabelled(monkeypatch: pytest.MonkeyPatch) -> None:
    from outline_mcp.moneta import session_log

    monkeypatch.delenv("OIDC_CLIENT_ID", raising=False)
    assert session_log.loggable_client_id("") == ""
    assert session_log.loggable_client_id("dcr-client-1") == "dcr-client-1"


@pytest.fixture
def configured_fastmcp_logging(monkeypatch: pytest.MonkeyPatch):
    names = ("fastmcp", "uvicorn", "uvicorn.error")
    saved = {
        name: (logging.getLogger(name).handlers[:], logging.getLogger(name).level, logging.getLogger(name).propagate)
        for name in names
    }
    monkeypatch.setenv("OIDC_CLIENT_ID", CLIENT_ID)
    monkeypatch.setenv("COGNITO_USER_POOL_ID", POOL_ID)
    http._configure_logging()
    yield logging.getLogger("fastmcp").handlers[0]
    for name, (handlers, level, propagate) in saved.items():
        target = logging.getLogger(name)
        target.handlers = handlers
        target.setLevel(level)
        target.propagate = propagate


def test_library_log_lines_are_redacted(configured_fastmcp_logging: logging.Handler) -> None:
    record = logging.LogRecord(
        "fastmcp.server.auth.providers.jwt",
        logging.INFO,
        __file__,
        1,
        "Bearer token rejected for client %s: token expired",
        (CLIENT_ID,),
        None,
    )
    line = configured_fastmcp_logging.format(record)
    assert "Bearer token rejected for client upstream: token expired" in line
    assert CLIENT_ID not in line


def test_exception_text_is_redacted(configured_fastmcp_logging: logging.Handler) -> None:
    config_url = f"https://cognito-idp.ap-southeast-1.amazonaws.com/{POOL_ID}/.well-known/openid-configuration"
    try:
        raise RuntimeError(f"unreachable: {config_url}")
    except RuntimeError:
        import sys

        record = logging.LogRecord(
            "fastmcp.server.auth.oidc_proxy",
            logging.ERROR,
            __file__,
            1,
            "Unable to get OIDC configuration for config url: %s",
            (config_url,),
            sys.exc_info(),
        )
    line = configured_fastmcp_logging.format(record)
    assert POOL_ID not in line
    assert line.count("<pool>") == 2


async def test_an_expired_cognito_token_rejection_does_not_print_the_client_id(
    configured_fastmcp_logging: logging.StreamHandler,
) -> None:
    import io

    from fastmcp.server.auth.providers.aws import AWSCognitoTokenVerifier
    from fastmcp.server.auth.providers.jwt import RSAKeyPair

    keys = RSAKeyPair.generate()
    verifier = AWSCognitoTokenVerifier(public_key=keys.public_key, algorithm="RS256", audience=CLIENT_ID)
    token = keys.create_token(
        subject="sub-1",
        audience=CLIENT_ID,
        additional_claims={"client_id": CLIENT_ID, "token_use": "access"},
        expires_in_seconds=-60,
    )
    stream = io.StringIO()
    configured_fastmcp_logging.setStream(stream)
    assert await verifier.verify_token(token) is None
    err = stream.getvalue()
    assert "token expired" in err
    assert CLIENT_ID not in err


def test_run_configures_redacting_logging_before_building_the_provider(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[str] = []
    served: dict = {}
    monkeypatch.setattr(http, "_configure_logging", lambda: calls.append("logging"))
    monkeypatch.setattr(http, "validate_env", lambda: calls.append("validate"))
    monkeypatch.setattr(
        http, "get_cognito_http_mcp", lambda: calls.append("provider") or SimpleNamespace(http_app=lambda **_: None)
    )
    monkeypatch.setattr(http, "get_http_mcp", lambda: SimpleNamespace(http_app=lambda **_: None))
    monkeypatch.setattr(http, "build_app", lambda *_: "app")
    monkeypatch.setattr(http.uvicorn, "run", lambda app, **kwargs: served.update(kwargs))
    monkeypatch.setenv("MCP_BASE_URL", "https://mcp.example.test")
    http.run()
    assert calls == ["logging", "validate", "provider"]
    assert served["log_config"] is None


def test_a_provider_startup_failure_exits_with_the_ids_redacted(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OIDC_CLIENT_ID", CLIENT_ID)
    monkeypatch.setenv("COGNITO_USER_POOL_ID", POOL_ID)
    url = f"https://cognito-idp.ap-southeast-1.amazonaws.com/{POOL_ID}/.well-known/openid-configuration"

    def failing_provider():
        raise RuntimeError(f"Client error '503' for url '{url}' (client {CLIENT_ID})")

    monkeypatch.setattr(http, "get_cognito_http_mcp", failing_provider)
    with pytest.raises(SystemExit) as exited:
        http._oauth_http_app()
    message = str(exited.value.code)
    assert "OAuth provider setup failed: RuntimeError" in message
    assert POOL_ID not in message
    assert CLIENT_ID not in message
