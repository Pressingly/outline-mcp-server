"""Identity resolution for the Cognito path (Moneta fork).

Resolves the SSO identity (email, or ``cognito:username``) captured from the
user's Cognito **id_token** by
:class:`outline_mcp.moneta.cognito.OutlineCognitoProvider`.
:mod:`outline_mcp.moneta.apitoken` uses that identity two ways: as the
``X-Auth-Request-Email`` injected to bootstrap a per-user ``ol_api_`` key on
Outline's ``fwd:`` APP path, and as the cache key for that minted key.

Why not the id_token Bearer: Outline's ``parseAuthentication``
(``server/middlewares/authentication.ts``) extracts ``Authorization: Bearer``
*before* it consults ``X-Auth-Request-Email``, and an external Cognito JWT fails
Outline's token checks → 401. The mint call therefore sends only the identity
header (no Authorization) to reach the ``fwd:<email>`` path; steady-state calls
then use the minted key as a Bearer.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from fastmcp.server.auth.auth import AccessToken
from fastmcp.server.dependencies import get_access_token
from fastmcp.utilities.logging import get_logger

from outline_mcp.moneta.cognito import (
    ACCESS_TOKEN_CLAIM,
    COGNITO_USERNAME_CLAIM,
    EMAIL_CLAIM,
    ID_TOKEN_KEY,
    UPSTREAM_CLAIMS_KEY,
)

logger = get_logger(__name__)


def stored_access_token() -> AccessToken | None:
    """Validated token for the in-flight HTTP request, or ``None`` in stdio mode.

    ``get_access_token()`` raises ``RuntimeError`` outside an HTTP request scope.
    """
    try:
        return get_access_token()
    except RuntimeError:
        return None


def identity_email_for(claims: dict[str, Any] | None) -> str | None:
    """Return the SSO identity to inject as ``X-Auth-Request-Email``, or ``None``.

    ``None`` means this is *not* the Cognito path (no upstream id_token) — the
    stdio / ``x-outline-api-key`` header modes keep their own credential.

    Prefers a real, email-shaped ``email`` claim; federated users often carry a
    placeholder or absent email, so falls back to ``cognito:username`` (Outline
    appends ``@DEFAULT_EMAIL_DOMAIN`` to non-email-shaped values, matching what
    oauth2-proxy would forward).
    """
    if not claims:
        return None
    upstream = claims.get(UPSTREAM_CLAIMS_KEY)
    if not isinstance(upstream, dict):
        return None
    if not isinstance(upstream.get(ID_TOKEN_KEY), str) or not upstream.get(ID_TOKEN_KEY):
        return None
    email = upstream.get(EMAIL_CLAIM)
    if isinstance(email, str) and "@" in email:
        return email
    username = upstream.get(COGNITO_USERNAME_CLAIM)
    if isinstance(username, str) and username:
        return username
    return None


def is_synthetic_identity(identity: str, default_email_domain: str | None, cognito_username: str | None = None) -> bool:
    """Whether ``identity`` is a platform user with no verified email address.

    mpass-auth-proxy gives an unverified user ``<cognito:username>@<DEFAULT_EMAIL_DOMAIN>``
    (the mPass id, all digits), and Outline appends that domain to a value without
    ``@``, so both are synthetic, as is a malformed address. In that domain only the
    caller's own username or an all-digits local part counts: the domain can also be
    a real mail domain, and its real mailboxes must keep working.
    """
    local, at, domain = identity.strip().lower().rpartition("@")
    if not (at and local and domain):
        return True
    expected_domain = (default_email_domain or "").strip().lower()
    if not expected_domain or domain != expected_domain:
        return False
    own_synthetic = bool(cognito_username) and local == cognito_username.strip().lower()
    return own_synthetic or (local.isascii() and local.isdigit())


def request_identity() -> str | None:
    """SSO identity of the in-flight request, or ``None`` off the Cognito path.

    The same identity :func:`outline_mcp.moneta.apitoken.build_outline_client`
    mints the request's Outline key for, so anything scoped by it follows the
    credential Outline actually authorises.
    """
    stored = stored_access_token()
    if stored is None:
        return None
    return identity_email_for(stored.claims)


def upstream_access_token_for(claims: dict[str, Any] | None) -> str | None:
    """Return the raw upstream Cognito access token from the request's claims.

    ``None`` on the non-Cognito path, or when the upstream token response carries
    no ``access_token`` (the resolve path re-reads it live from the stored token
    set every request, so a pre-existing session is not starved). The mint
    forwards this as ``X-Auth-Request-Access-Token`` so Outline's ``fwd:`` path
    can verify it and bind the forwarded identity to it (FOSS-836), plus apply
    its corporate-ID gate when ``SMB_CORPORATE_ID`` is set — the same header
    oauth2-proxy sets on the browser path. Only present on the per-request
    resolve path (see ``cognito._resolve_upstream_claims``), never in the
    client-facing token.
    """
    if not claims:
        return None
    upstream = claims.get(UPSTREAM_CLAIMS_KEY)
    if not isinstance(upstream, dict):
        return None
    access_token = upstream.get(ACCESS_TOKEN_CLAIM)
    if isinstance(access_token, str) and access_token:
        return access_token
    return None


@dataclass(frozen=True)
class MintProof:
    """What Outline binds the mint's ``X-Auth-Request-Email`` to (FOSS-836).

    ``username`` is the id token's ``cognito:username``, sent as
    ``X-Auth-Request-Preferred-Username``; Outline requires it to equal the
    ``username`` claim of ``access_token``, the verified Cognito access token
    sent as ``X-Auth-Request-Access-Token``.
    """

    username: str
    access_token: str = field(repr=False)


def _upstream_text(claims: dict[str, Any] | None, key: str) -> str | None:
    if not claims:
        return None
    upstream = claims.get(UPSTREAM_CLAIMS_KEY)
    if not isinstance(upstream, dict):
        return None
    value = upstream.get(key)
    return value if isinstance(value, str) and value else None


def cognito_username_for(claims: dict[str, Any] | None) -> str | None:
    return _upstream_text(claims, COGNITO_USERNAME_CLAIM)


def mint_proof_for(claims: dict[str, Any] | None) -> MintProof | None:
    """The username and access token the mint must carry, or ``None`` when either is missing."""
    username = cognito_username_for(claims)
    access_token = upstream_access_token_for(claims)
    if username is None or access_token is None:
        return None
    return MintProof(username=username, access_token=access_token)
