"""Name why a FastMCP-issued token failed its JWT checks.

FastMCP logs a rejected bearer only at DEBUG, so a 401 burst reads as one
``Auth error returned: invalid_token`` line per request with no reason and no
token identity. :func:`classify` runs the issuer's own public
:meth:`JWTIssuer.verify_token` and, only once the signature has verified, reads
the claims to say which check failed: the token expired (and how long ago), was
the other token type, or came from another issuer or audience. A token whose
signature or encoding fails is reported as such and its claims are never read.

``verify_token`` raises a bare :class:`JoseError` for its claim checks, which run
after the signature check, and a :class:`JoseError` subclass for a bad signature
or a token that does not decode. That distinction is what keeps a forged token's
claims out of the log; ``tests/test_refresh_diagnostics.py`` pins it.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import jwt
from fastmcp.server.auth.jwt_issuer import JWTIssuer
from joserfc.errors import JoseError

JTI_PREFIX_LENGTH = 8
VERIFIED = "verified"
BAD_SIGNATURE_OR_MALFORMED = "bad_signature_or_malformed"
CLAIMS_REJECTED = "claims_rejected"
UNCLASSIFIED = "unclassified"
WRONG_TOKEN_USE = "wrong_token_use"


def jti_prefix(claims: dict[str, Any]) -> str | None:
    """The ``jti`` prefix FastMCP prints as ``access_jti=`` / ``refresh_jti=`` when it issues a token."""
    jti = claims.get("jti")
    return jti[:JTI_PREFIX_LENGTH] if isinstance(jti, str) else None


@dataclass(frozen=True)
class BearerVerdict:
    reason: str
    token_use: str
    claims: dict[str, Any]
    now: float

    def fields(self) -> dict[str, object]:
        return {
            "reason": self.reason,
            f"{self.token_use}_jti": jti_prefix(self.claims),
            "token_use": self.claims.get("token_use"),
            "client_id": self.claims.get("client_id"),
            "issued_ago": _seconds_since(self.claims.get("iat"), self.now),
            "since_exp": _seconds_since(self.claims.get("exp"), self.now),
        }


def unclassified(token_use: str, now: float) -> BearerVerdict:
    return BearerVerdict(reason=UNCLASSIFIED, token_use=token_use, claims={}, now=now)


def classify(issuer: JWTIssuer, token: str, now: float, token_use: str = "access") -> BearerVerdict:
    try:
        claims = dict(issuer.verify_token(token, expected_token_use=token_use))
    except JoseError as exc:
        return _rejected(exc, issuer, token, now, token_use)
    except (ValueError, TypeError):
        return _malformed(token_use, now)
    return BearerVerdict(reason=VERIFIED, token_use=token_use, claims=claims, now=now)


def _rejected(exc: JoseError, issuer: JWTIssuer, token: str, now: float, token_use: str) -> BearerVerdict:
    if not _signature_verified(exc):
        return _malformed(token_use, now)
    claims = _unverified_claims(token)
    reason = claim_failure(claims, issuer, now, token_use) or CLAIMS_REJECTED
    return BearerVerdict(reason=reason, token_use=token_use, claims=claims, now=now)


def _malformed(token_use: str, now: float) -> BearerVerdict:
    return BearerVerdict(reason=BAD_SIGNATURE_OR_MALFORMED, token_use=token_use, claims={}, now=now)


def _signature_verified(exc: JoseError) -> bool:
    return type(exc) is JoseError


def _unverified_claims(token: str) -> dict[str, Any]:
    try:
        return jwt.decode(token, options={"verify_signature": False})
    except jwt.PyJWTError:
        return {}


def claim_failure(claims: dict[str, Any], issuer: JWTIssuer, now: float, token_use: str = "access") -> str | None:
    """The first check :meth:`JWTIssuer.verify_token` would fail, in its own order."""
    if claims.get("token_use", "access") != token_use:
        return WRONG_TOKEN_USE
    exp = claims.get("exp")
    if isinstance(exp, (int, float)) and exp < now:
        return "expired"
    if claims.get("iss") != issuer.issuer:
        return "wrong_issuer"
    if claims.get("aud") != issuer.audience:
        return "wrong_audience"
    return None


def _seconds_since(moment: Any, now: float) -> str | None:
    if not isinstance(moment, (int, float)) or isinstance(moment, bool):
        return None
    return f"{int(now - moment)}s"
