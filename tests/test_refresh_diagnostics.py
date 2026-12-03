"""FOSS-870: every rejected bearer and refresh token is logged with its reason.

Each rejection names why it failed and carries the ``jti`` prefix or token hash
that joins it to the line that issued or rotated the token, never an email or a
token value.
"""

from __future__ import annotations

import logging
import time

import httpx
import jwt
import pytest
from fastmcp.server.auth.jwt_issuer import JWTIssuer
from fastmcp.server.auth.oauth_proxy.models import JTIMapping
from fastmcp.server.auth.providers.aws import AWSCognitoProvider

from outline_mcp.moneta import bearer, cognito, session_log
from tests import test_refresh_logging as refresh_logging
from tests.test_refresh_logging import (
    CLIENT_ID,
    LOGGER_NAME,
    TOKEN_ENDPOINT,
    _assert_no_secrets,
    _client,
    _id_token,
    _refresh,
    _sealed_refresh_jwt,
    _seed,
    _token_set,
    _upstream_client,
)

provider = refresh_logging.provider


@pytest.fixture
def session_log_lines(caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch) -> pytest.LogCaptureFixture:
    monkeypatch.setattr(logging.getLogger("fastmcp"), "propagate", True)
    caplog.set_level(logging.INFO, logger=LOGGER_NAME)
    return caplog


def _lines(caplog: pytest.LogCaptureFixture, prefix: str) -> list[str]:
    messages = (r.getMessage() for r in caplog.records if r.name == LOGGER_NAME)
    return [message for message in messages if message.startswith(prefix)]


def _fields(line: str) -> dict[str, str]:
    return dict(pair.split("=", 1) for pair in line.split(": ", 1)[1].split(" "))


def _claims_unverified(token: str) -> dict:
    return jwt.decode(token, options={"verify_signature": False})


def _cognito_refresh_response() -> httpx.Response:
    body = {
        "access_token": jwt.encode({"exp": int(time.time()) + 3600, "sub": "user-sub"}, "k" * 32),
        "id_token": _id_token(),
        "refresh_token": "upstream-rotated-refresh",
        "token_type": "Bearer",
        "expires_in": 3600,
    }
    return httpx.Response(200, json=body, request=httpx.Request("POST", TOKEN_ENDPOINT))


def _access_token(provider, jti: str = "jti-access", expires_in: int = 3600) -> str:
    return provider.jwt_issuer.issue_access_token(
        client_id=CLIENT_ID,
        scopes=["openid"],
        jti=jti,
        expires_in=expires_in,
        upstream_claims={"id_token": _id_token()},
    )


def test_our_token_hash_matches_fastmcps_refresh_store_key():
    from fastmcp.server.auth.oauth_proxy.models import _hash_token

    token = "a.refresh.token"
    assert session_log.fingerprint(token) == _hash_token(token)[:8]


def test_a_correctly_signed_expired_token_is_named_expired():
    issuer = JWTIssuer(issuer="https://a", audience="https://a", signing_key=b"k" * 32)
    token = issuer.issue_access_token(client_id="c", scopes=[], jti="expired-jti", expires_in=-10)

    verdict = bearer.classify(issuer, token, time.time())

    assert verdict.reason == "expired"
    assert verdict.fields()["access_jti"] == "expired-"


def test_an_expired_token_signed_with_another_key_never_has_its_claims_read():
    issuer = JWTIssuer(issuer="https://a", audience="https://a", signing_key=b"k" * 32)
    other = JWTIssuer(issuer="https://a", audience="https://a", signing_key=b"z" * 32)
    token = other.issue_access_token(client_id="c", scopes=[], jti="forged-jti", expires_in=-10)

    verdict = bearer.classify(issuer, token, time.time())

    assert verdict.reason == "bad_signature_or_malformed"
    assert verdict.claims == {}


@pytest.mark.parametrize(
    ("bearer_kind", "reason"),
    [
        ("expired", "expired"),
        ("refresh", "wrong_token_use"),
        ("foreign", "bad_signature_or_malformed"),
        ("not-a-token", "bad_signature_or_malformed"),
        ("...", "bad_signature_or_malformed"),
        ("a.b", "bad_signature_or_malformed"),
    ],
)
async def test_every_bearer_rejection_names_its_reason(provider, session_log_lines, bearer_kind, reason):
    tokens = {
        "expired": _access_token(provider, jti="jti-expired", expires_in=-10),
        "refresh": _sealed_refresh_jwt(provider),
        "foreign": jwt.encode({"jti": "x", "exp": time.time() + 60}, "k" * 32),
    }
    token = tokens.get(bearer_kind, bearer_kind)

    assert await provider.load_access_token(token) is None

    [line] = _lines(session_log_lines, f"{cognito.SESSION_BEARER_REJECTED}: ")
    assert _fields(line)["reason"] == reason
    _assert_no_secrets(session_log_lines, token)


async def test_a_classifier_failure_still_answers_401_as_unclassified(provider, session_log_lines, monkeypatch):
    def broken(*_args, **_kwargs):
        raise RuntimeError("classifier bug")

    monkeypatch.setattr(cognito, "classify", broken)

    assert await provider.load_access_token("not-a-token") is None

    [line] = _lines(session_log_lines, f"{cognito.SESSION_BEARER_REJECTED}: ")
    assert _fields(line)["reason"] == "unclassified"
    [note] = _lines(session_log_lines, "MCP session token not classified: ")
    assert "error=RuntimeError" in note


async def test_a_verified_bearer_without_a_jti_mapping_is_named_jti_unknown(provider, session_log_lines):
    token = _access_token(provider, jti="jti-unmapped")

    assert await provider.load_access_token(token) is None

    [line] = _lines(session_log_lines, f"{cognito.SESSION_REJECTED}: ")
    assert _fields(line)["reason"] == "jti_unknown"
    assert _fields(line)["access_jti"] == "jti-unma"
    _assert_no_secrets(session_log_lines, token)


async def test_a_verified_bearer_whose_session_is_gone_is_named_session_missing(provider, session_log_lines):
    token = _access_token(provider, jti="jti-orphan")
    await provider._jti_mapping_store.put(
        key="jti-orphan", value=JTIMapping(jti="jti-orphan", upstream_token_id="gone", created_at=time.time())
    )

    assert await provider.load_access_token(token) is None

    [line] = _lines(session_log_lines, f"{cognito.SESSION_REJECTED}: ")
    assert _fields(line)["reason"] == "session_missing"


async def test_a_rotation_logs_the_hashes_a_late_predecessor_is_refused_with(provider, session_log_lines, monkeypatch):
    monkeypatch.setattr(
        AWSCognitoProvider, "_create_upstream_oauth_client", _upstream_client(_cognito_refresh_response())
    )
    predecessor = await _seed(provider, _token_set(), refresh=True)

    rotated = await provider.exchange_refresh_token(_client(), _refresh(predecessor), ["openid"])
    assert await provider.load_refresh_token(_client(), predecessor) is None

    [rotation] = _lines(session_log_lines, f"{cognito.SESSION_ROTATED}: ")
    [unknown] = _lines(session_log_lines, f"{cognito.SESSION_REFRESH_TOKEN_UNKNOWN}: ")
    assert _fields(rotation)["predecessor"] == session_log.fingerprint(predecessor)
    assert _fields(rotation)["refresh"] == session_log.fingerprint(rotated.refresh_token)
    assert _fields(rotation)["access_jti"] == _claims_unverified(rotated.access_token)["jti"][:8]
    assert _fields(unknown)["token_hash"] == _fields(rotation)["predecessor"]
    assert _fields(unknown)["reason"] == "not_stored"
    assert "redeem" not in session_log_lines.text
    _assert_no_secrets(session_log_lines, predecessor, rotated.access_token, rotated.refresh_token)


async def test_a_refresh_token_from_another_client_is_named_client_mismatch(provider, session_log_lines):
    other_clients = provider.jwt_issuer.issue_refresh_token(
        client_id="another-client", scopes=["openid"], jti="jti-other", expires_in=3600
    )

    assert await provider.load_refresh_token(_client(), other_clients) is None

    [unknown] = _lines(session_log_lines, f"{cognito.SESSION_REFRESH_TOKEN_UNKNOWN}: ")
    assert _fields(unknown)["reason"] == "client_mismatch"


async def test_a_forged_refresh_token_is_reported_without_its_claims(provider, session_log_lines):
    forged = jwt.encode({"jti": "forged", "token_use": "refresh", "client_id": CLIENT_ID}, "k" * 32)

    assert await provider.load_refresh_token(_client(), forged) is None

    [unknown] = _lines(session_log_lines, f"{cognito.SESSION_REFRESH_TOKEN_UNKNOWN}: ")
    assert _fields(unknown)["reason"] == "bad_signature_or_malformed"
    assert _fields(unknown)["refresh_jti"] == "-"


async def test_a_revoked_refresh_token_is_logged(provider, session_log_lines):
    refresh_jwt = _sealed_refresh_jwt(provider)

    await provider.revoke_token(_refresh(refresh_jwt))

    [line] = _lines(session_log_lines, f"{cognito.SESSION_REVOKED}: ")
    assert _fields(line)["token_use"] == "refresh"
    assert _fields(line)["token_hash"] == session_log.fingerprint(refresh_jwt)
    _assert_no_secrets(session_log_lines, refresh_jwt)
