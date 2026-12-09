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
