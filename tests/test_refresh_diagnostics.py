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
from fastmcp.server.auth.auth import AccessToken
from fastmcp.server.auth.jwt_issuer import JWTIssuer
from fastmcp.server.auth.oauth_proxy.models import ClientCode, JTIMapping
from fastmcp.server.auth.providers.aws import AWSCognitoProvider
from mcp.server.auth.provider import AuthorizationCode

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
REDIRECT_URI = str(_client().redirect_uris[0])


@pytest.fixture
def session_log_lines(caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch) -> pytest.LogCaptureFixture:
    monkeypatch.setattr(logging.getLogger("fastmcp"), "propagate", True)
    caplog.set_level(logging.INFO, logger=LOGGER_NAME)
    return caplog


def _records(caplog: pytest.LogCaptureFixture, prefix: str) -> list[logging.LogRecord]:
    provider_records = (r for r in caplog.records if r.name == LOGGER_NAME)
    return [record for record in provider_records if record.getMessage().startswith(prefix)]


def _lines(caplog: pytest.LogCaptureFixture, prefix: str) -> list[str]:
    return [record.getMessage() for record in _records(caplog, prefix)]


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


async def _sign_in(provider) -> dict:
    """The real authorization-code exchange, with the Cognito tokens the mPass bridge leaves behind."""
    idp_tokens = _cognito_refresh_response().json()
    await provider._code_store.put(
        key="code-1",
        value=ClientCode(
            code="code-1",
            client_id=CLIENT_ID,
            redirect_uri=REDIRECT_URI,
            code_challenge=None,
            code_challenge_method="S256",
            scopes=["openid"],
            idp_tokens=idp_tokens,
            expires_at=time.time() + 300,
            created_at=time.time(),
        ),
        ttl=300,
    )
    code = AuthorizationCode(
        code="code-1",
        scopes=["openid"],
        expires_at=time.time() + 300,
        client_id=CLIENT_ID,
        code_challenge="unused",
        redirect_uri=REDIRECT_URI,
        redirect_uri_provided_explicitly=True,
    )
    tokens = await provider.exchange_authorization_code(_client(), code)
    return tokens.model_dump()


def _issuer(**overrides: str) -> JWTIssuer:
    return JWTIssuer(**{"issuer": "https://a", "audience": "https://a", "signing_key": b"k" * 32, **overrides})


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


@pytest.mark.parametrize(
    ("signed_by", "reason"),
    [
        ({"issuer": "https://other"}, "wrong_issuer"),
        ({"audience": "https://other"}, "wrong_audience"),
    ],
)
def test_a_correctly_signed_token_for_another_issuer_or_audience_is_named(signed_by, reason):
    token = _issuer(**signed_by).issue_access_token(client_id="c", scopes=[], jti="other-jti", expires_in=60)

    verdict = bearer.classify(_issuer(), token, time.time())

    assert verdict.reason == reason
    assert verdict.fields()["access_jti"] == "other-jt"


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
        ("foreign", "bad_signature_or_malformed"),
        ("not-a-token", "bad_signature_or_malformed"),
        ("...", "bad_signature_or_malformed"),
        ("a.b", "bad_signature_or_malformed"),
    ],
)
async def test_every_bearer_rejection_names_its_reason(provider, session_log_lines, bearer_kind, reason):
    tokens = {
        "expired": _access_token(provider, jti="jti-expired", expires_in=-10),
        "foreign": jwt.encode({"jti": "x", "exp": time.time() + 60}, "k" * 32),
    }
    token = tokens.get(bearer_kind, bearer_kind)

    assert await provider.load_access_token(token) is None

    [line] = _lines(session_log_lines, f"{cognito.SESSION_BEARER_REJECTED}: ")
    assert _fields(line)["reason"] == reason
    _assert_no_secrets(session_log_lines, token)


async def test_the_revocation_probe_of_a_refresh_token_is_logged_only_at_debug(provider, session_log_lines):
    refresh_jwt = _sealed_refresh_jwt(provider)
    session_log_lines.set_level(logging.DEBUG, logger=LOGGER_NAME)

    assert await provider.load_access_token(refresh_jwt) is None

    [record] = _records(session_log_lines, f"{cognito.SESSION_BEARER_REJECTED}: ")
    assert record.levelno == logging.DEBUG
    assert _fields(record.getMessage())["reason"] == "wrong_token_use"
    _assert_no_secrets(session_log_lines, refresh_jwt)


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


async def test_issuance_logs_the_refresh_hash_its_rotation_names_as_predecessor(
    provider, session_log_lines, monkeypatch
):
    monkeypatch.setattr(
        AWSCognitoProvider, "_create_upstream_oauth_client", _upstream_client(_cognito_refresh_response())
    )
    signed_in = await _sign_in(provider)

    rotated = await provider.exchange_refresh_token(_client(), _refresh(signed_in["refresh_token"]), ["openid"])

    [issued] = _lines(session_log_lines, f"{cognito.SESSION_ISSUED}: ")
    [rotation] = _lines(session_log_lines, f"{cognito.SESSION_ROTATED}: ")
    assert _fields(issued)["refresh"] == session_log.fingerprint(signed_in["refresh_token"])
    assert _fields(rotation)["predecessor"] == _fields(issued)["refresh"]
    assert _fields(issued)["access_jti"] == _claims_unverified(signed_in["access_token"])["jti"][:8]
    _assert_no_secrets(
        session_log_lines,
        signed_in["access_token"],
        signed_in["refresh_token"],
        rotated.access_token,
        rotated.refresh_token,
    )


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


async def test_a_revoked_refresh_token_is_logged_at_info_once_revoked(provider, session_log_lines):
    refresh_jwt = _sealed_refresh_jwt(provider)

    await provider.revoke_token(_refresh(refresh_jwt))

    [record] = _records(session_log_lines, f"{cognito.SESSION_REVOKED}: ")
    assert record.levelno == logging.INFO
    assert _fields(record.getMessage())["token_use"] == "refresh"
    assert _fields(record.getMessage())["token_hash"] == session_log.fingerprint(refresh_jwt)
    _assert_no_secrets(session_log_lines, refresh_jwt)


async def test_a_revoked_access_token_carries_no_hash_of_the_upstream_token(provider, session_log_lines):
    upstream_access = AccessToken(token="upstream-cognito-access", client_id="cognito-client", scopes=["openid"])

    await provider.revoke_token(upstream_access)

    [line] = _lines(session_log_lines, f"{cognito.SESSION_REVOKED}: ")
    assert _fields(line) == {"token_use": "access", "client_id": "cognito-client"}


async def test_a_failed_revocation_is_logged_as_failed_and_reraised(provider, session_log_lines, monkeypatch):
    class StoreDown(Exception):
        pass

    async def refuse(*_args, **_kwargs):
        raise StoreDown

    refresh_jwt = _sealed_refresh_jwt(provider)
    monkeypatch.setattr(provider._refresh_token_store, "delete", refuse)

    with pytest.raises(StoreDown):
        await provider.revoke_token(_refresh(refresh_jwt))

    assert _lines(session_log_lines, f"{cognito.SESSION_REVOKED}: ") == []
    [line] = _lines(session_log_lines, f"{cognito.SESSION_REVOKE_FAILED}: ")
    assert _fields(line)["error"] == "StoreDown"
    assert _fields(line)["token_hash"] == session_log.fingerprint(refresh_jwt)
