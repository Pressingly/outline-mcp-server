"""Upstream sign-in through an OIDC issuer instead of a Cognito pool (FOSS-891).

On customer clusters, users sign in through Moneta's central broker (foss-signin-broker), not a Cognito pool. The
broker is an OIDC issuer of its own: it re-signs the mPass identity with its own key, for the deployment's client
(``fd-<deployment id>``). Setting ``OIDC_ISSUER_URL`` to the broker's origin, instead of ``COGNITO_USER_POOL_ID``,
runs the same provider against it:

* discovery and JWKS come from ``<issuer>/.well-known/openid-configuration``;
* an upstream access token must carry ``aud == OIDC_CLIENT_ID`` and ``token_use == "access"``. The broker's tokens
  have no Cognito ``client_id`` claim and no ``scope``: every one is an ``openid`` sign-in;
* there is no client secret. The code and refresh grants go out as a public client (``client_id`` in the body,
  PKCE), which the broker accepts only for the MCP callback Fleet registered for this host.

Everything else (identity from the id_token, the API-key mint, the refresh and session logging) is
:class:`~outline_mcp.moneta.cognito.OutlineCognitoProvider`'s, unchanged.
"""

from __future__ import annotations

import os

from fastmcp.server.auth.auth import AccessToken
from fastmcp.server.auth.oidc_proxy import DEFAULT_OIDC_DISCOVERY_TIMEOUT_SECONDS, OIDCProxy
from fastmcp.server.auth.providers.jwt import JWTVerifier
from key_value.aio.protocols import AsyncKeyValue

from outline_mcp.moneta.cognito import COGNITO_USERNAME_CLAIM, OutlineCognitoProvider

ISSUER_ENV = "OIDC_ISSUER_URL"
COGNITO_POOL_ENV = "COGNITO_USER_POOL_ID"
# The broker's tokens carry no scope claim; each one is an OIDC sign-in.
ISSUER_SCOPE = "openid"


def configured_issuer() -> str:
    """``OIDC_ISSUER_URL`` without a trailing slash, or ``""``."""
    return os.getenv(ISSUER_ENV, "").strip().rstrip("/")


def issuer_mode() -> bool:
    return bool(configured_issuer())


def platform_mode() -> bool:
    """True when the fork's OAuth server runs: against a Cognito pool or an OIDC issuer."""
    return bool(os.getenv(COGNITO_POOL_ENV, "").strip()) or issuer_mode()


def issuer_env_problems() -> list[str]:
    """Why the issuer-mode environment cannot start, by variable name only."""
    problems = []
    if os.getenv(COGNITO_POOL_ENV, "").strip():
        problems.append(f"{ISSUER_ENV} and {COGNITO_POOL_ENV} are both set: choose one upstream")
    if not configured_issuer().startswith("https://"):
        problems.append(f"{ISSUER_ENV} must be an https origin")
    if os.getenv("OIDC_CLIENT_SECRET", "").strip():
        problems.append(f"OIDC_CLIENT_SECRET is set: {ISSUER_ENV} signs in as a public client (PKCE, no secret)")
    if not os.getenv("MCP_JWT_SIGNING_KEY", "").strip():
        problems.append(
            f"MCP_JWT_SIGNING_KEY is required with {ISSUER_ENV} (there is no client secret to derive it from)"
        )
    return problems


class IssuerTokenVerifier(JWTVerifier):
    """Verifies the issuer's access token and filters its claims to the Cognito verifier's shape
    (``sub``, ``username``, ``cognito:groups``), so the provider's identity code reads both alike."""

    def __init__(self, *, client_id: str, required_scopes: list[str] | None = None, **kwargs):
        self._required = set(required_scopes or [])
        super().__init__(audience=client_id, **kwargs)

    async def verify_token(self, token: str) -> AccessToken | None:
        verified = await super().verify_token(token)
        if verified is None:
            return None
        claims = verified.claims or {}
        if claims.get("token_use") != "access":
            self.logger.debug("Token validation failed: token_use is not access")
            return None
        scopes = verified.scopes or [ISSUER_SCOPE]
        if not self._required.issubset(scopes):
            self.logger.debug("Token validation failed: missing required scopes")
            return None
        return AccessToken(
            token=verified.token,
            client_id=verified.client_id,
            scopes=scopes,
            expires_at=verified.expires_at,
            claims={
                "sub": claims.get("sub"),
                "username": claims.get(COGNITO_USERNAME_CLAIM),
                "cognito:groups": [],
            },
        )


class OutlineIssuerProvider(OutlineCognitoProvider):
    """:class:`OutlineCognitoProvider`, built from an OIDC issuer's discovery instead of a Cognito pool."""

    def __init__(
        self,
        *,
        issuer: str,
        client_id: str,
        base_url: str,
        redirect_path: str = "/auth/callback",
        allowed_client_redirect_uris: list[str] | None = None,
        client_storage: AsyncKeyValue | None = None,
        jwt_signing_key: str | bytes | None = None,
        fastmcp_access_token_expiry_seconds: int | None = None,
        timeout_seconds: int | None = DEFAULT_OIDC_DISCOVERY_TIMEOUT_SECONDS,
    ):
        # AWSCognitoProvider.__init__ derives its discovery URL from a pool; skip it and build OIDCProxy directly.
        # These are what the Cognito provider sets before discovery (get_token_verifier reads client_id).
        self.user_pool_id = ""
        self.aws_region = ""
        self.client_id = client_id
        OIDCProxy.__init__(
            self,
            config_url=f"{issuer.rstrip('/')}/.well-known/openid-configuration",
            client_id=client_id,
            client_secret=None,
            timeout_seconds=timeout_seconds,
            algorithm="RS256",
            required_scopes=[ISSUER_SCOPE],
            base_url=base_url,
            redirect_path=redirect_path,
            allowed_client_redirect_uris=allowed_client_redirect_uris,
            client_storage=client_storage,
            jwt_signing_key=jwt_signing_key,
            token_endpoint_auth_method="none",
            # As the Cognito path: the issuer does not echo RFC 8707 resource indicators.
            forward_resource=False,
            fastmcp_access_token_expiry_seconds=fastmcp_access_token_expiry_seconds,
        )

    def get_token_verifier(
        self,
        *,
        algorithm: str | None = None,
        audience: str | None = None,
        required_scopes: list[str] | None = None,
        timeout_seconds: int | None = None,
    ) -> IssuerTokenVerifier:
        return IssuerTokenVerifier(
            issuer=str(self.oidc_config.issuer),
            client_id=audience or self.client_id,
            algorithm=algorithm or "RS256",
            jwks_uri=str(self.oidc_config.jwks_uri),
            required_scopes=required_scopes,
        )
