"""FOSS-521: an identity with no verified email is refused before any Outline call."""

from __future__ import annotations

import pytest

from outline_mcp.client import OutlineClientError
from outline_mcp.moneta import apitoken
from outline_mcp.moneta.client import is_synthetic_identity
from outline_mcp.moneta.cognito import ACCESS_TOKEN_CLAIM, ID_TOKEN_KEY, UPSTREAM_CLAIMS_KEY
from outline_mcp.outline_client import OutlineClient

DOMAIN = "askii.ai"
MPASS_ID = "1020010"


def _token(email: str | None, username: str = MPASS_ID):
    upstream: dict = {ID_TOKEN_KEY: "idtok", "cognito:username": username, ACCESS_TOKEN_CLAIM: "acc.tok.jwt"}
    if email is not None:
        upstream["email"] = email

    class _Tok:
        claims = {UPSTREAM_CLAIMS_KEY: upstream}

    return _Tok()


@pytest.fixture
def cognito_request(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("MCP_OAUTH_STORAGE_URL", raising=False)
    monkeypatch.setenv("OUTLINE_INTERNAL_BASE_URL", "http://outline:3000")
    monkeypatch.setenv("DEFAULT_EMAIL_DOMAIN", DOMAIN)
    apitoken._memory_cache.clear()
    minted: list[str] = []

    async def _fake_mint(email: str, url: str, proof=None) -> str:
        minted.append(email)
        return "ol_api_minted"

    monkeypatch.setattr(apitoken, "_mint", _fake_mint)

    def sign_in(email: str | None, username: str = MPASS_ID) -> list[str]:
        monkeypatch.setattr(apitoken, "stored_access_token", lambda: _token(email, username))
        return minted

    yield sign_in
    apitoken._memory_cache.clear()


@pytest.mark.parametrize(
    "identity",
    [
        MPASS_ID,
        f"{MPASS_ID}@{DOMAIN}",
        f"{MPASS_ID}@ASKII.AI",
        f" {MPASS_ID}@{DOMAIN} ",
    ],
)
def test_synthetic_identities(identity: str) -> None:
    assert is_synthetic_identity(identity, DOMAIN)


@pytest.mark.parametrize(
    ("identity", "domain"),
    [
        ("alice@example.com", DOMAIN),
        (f"alice@{DOMAIN}", DOMAIN),
        (f"{MPASS_ID}@example.com", DOMAIN),
        (f"{MPASS_ID}@sub.{DOMAIN}", DOMAIN),
        ("١٢٣@" + DOMAIN, DOMAIN),
        (f"{MPASS_ID}@{DOMAIN}", ""),
        (f"{MPASS_ID}@{DOMAIN}", None),
    ],
)
def test_real_or_unclassifiable_identities_pass(identity: str, domain: str | None) -> None:
    assert not is_synthetic_identity(identity, domain)


@pytest.mark.parametrize("identity", [f"{MPASS_ID}@", f"@{DOMAIN}", "@"])
def test_malformed_addresses_are_refused(identity: str) -> None:
    assert is_synthetic_identity(identity, DOMAIN)
    assert is_synthetic_identity(identity, None)


def test_the_callers_own_synthetic_address_is_refused_whatever_its_shape() -> None:
    assert is_synthetic_identity(f"fed_abc@{DOMAIN}", DOMAIN, "fed_ABC")
    assert not is_synthetic_identity(f"fed_abc@{DOMAIN}", DOMAIN, "someone_else")
    assert not is_synthetic_identity("fed_abc@example.com", DOMAIN, "fed_abc")


def test_a_bare_identity_is_synthetic_without_a_configured_domain() -> None:
    assert is_synthetic_identity(MPASS_ID, None)
    assert is_synthetic_identity(MPASS_ID, "")


@pytest.mark.parametrize("email", [f"{MPASS_ID}@{DOMAIN}", None])
async def test_build_refuses_a_synthetic_identity_without_minting(cognito_request, email: str | None) -> None:
    minted = cognito_request(email)
    with pytest.raises(apitoken.UnverifiedIdentityError, match="Verify your email in the portal"):
        await apitoken.build_outline_client()
    assert minted == []
    assert apitoken._memory_cache == {}


async def test_build_refuses_a_synthetic_identity_even_with_a_cached_key(cognito_request) -> None:
    minted = cognito_request(f"{MPASS_ID}@{DOMAIN}")
    apitoken._cache_set(f"{MPASS_ID}@{DOMAIN}", "ol_api_cached_before_the_guard")
    with pytest.raises(apitoken.UnverifiedIdentityError):
        await apitoken.build_outline_client()
    assert minted == []


async def test_the_refusal_is_an_outline_client_error(cognito_request) -> None:
    cognito_request(None)
    with pytest.raises(OutlineClientError):
        await apitoken.build_outline_client()


async def test_build_refuses_a_non_numeric_username_synthetic_address(cognito_request) -> None:
    minted = cognito_request(f"fed_abc@{DOMAIN}", username="fed_abc")
    with pytest.raises(apitoken.UnverifiedIdentityError):
        await apitoken.build_outline_client()
    assert minted == []


@pytest.mark.parametrize("email", ["alice@example.com", f"alice@{DOMAIN}"])
async def test_build_mints_for_a_verified_identity(cognito_request, email: str) -> None:
    minted = cognito_request(email)
    client = await apitoken.build_outline_client()
    assert isinstance(client, OutlineClient)
    assert minted == [email]


async def test_without_a_configured_domain_only_bare_identities_are_refused(
    cognito_request, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("DEFAULT_EMAIL_DOMAIN")
    minted = cognito_request(f"{MPASS_ID}@{DOMAIN}")
    assert isinstance(await apitoken.build_outline_client(), OutlineClient)
    assert minted == [f"{MPASS_ID}@{DOMAIN}"]
    cognito_request(None)
    with pytest.raises(apitoken.UnverifiedIdentityError):
        await apitoken.build_outline_client()


async def test_the_non_cognito_path_is_untouched(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DEFAULT_EMAIL_DOMAIN", DOMAIN)

    class _NoUpstream:
        claims: dict = {}

    monkeypatch.setattr(apitoken, "stored_access_token", lambda: _NoUpstream())
    assert await apitoken.build_outline_client() is None
