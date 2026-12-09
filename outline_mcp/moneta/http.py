"""Cognito HTTP server for the devstack (Moneta fork).

``outline_mcp.__main__``'s http mode delegates here when :func:`enabled` is true
(``COGNITO_USER_POOL_ID`` set). FastMCP's ``AWSCognitoProvider`` is the sole auth
layer: it turns the service into a full OAuth 2.0 authorization server (DCR shim +
RFC 8414/9728 discovery + ``/authorize`` / ``/auth/callback`` / ``/token`` proxied
to Cognito), so MCP clients (Claude Desktop, Cursor) OAuth automatically. The
validated Cognito access token is JWKS-verified per request; the captured
**id_token** is used to mint a per-user Outline API key (see
:mod:`outline_mcp.moneta.apitoken`).

The ``/mcp`` router carries ``strip-auth-headers,security-headers`` only — NOT
mpass-auth — so this provider, not oauth2-proxy, authenticates the inbound leg.

JSON logging is duplicated here (not imported from ``outline_mcp.__main__``) on
purpose: keeping the fork self-contained avoids import cycles and recurring merge
conflicts on the upstream entrypoint.
"""

from __future__ import annotations

import json
import logging
import os
import sys
from contextlib import asynccontextmanager
from datetime import datetime, timezone

import uvicorn
from fastmcp import FastMCP
from fastmcp.server.middleware.logging import StructuredLoggingMiddleware
from mcp.types import Icon
from starlette.applications import Starlette
from starlette.middleware.cors import CORSMiddleware
from starlette.requests import Request
from starlette.responses import JSONResponse
from starlette.routing import Mount, Route

from outline_mcp.moneta.apitoken import close_steady_state_client
from outline_mcp.moneta.cognito import OutlineCognitoProvider
from outline_mcp.moneta.edge import edge_secret_startup_error
from outline_mcp.moneta.header_route import HEADER_API_URL_ENV, HeaderKeyGate, internal_route_enabled
from outline_mcp.moneta.issuer import (
    ISSUER_ENV,
    OutlineIssuerProvider,
    configured_issuer,
    issuer_env_problems,
    issuer_mode,
    platform_mode,
)
from outline_mcp.moneta.redact import Redactor
from outline_mcp.moneta.storage import build_oauth_storage
from outline_mcp.server import INSTRUCTIONS, get_http_mcp
from outline_mcp.tools import register_tools

logger = logging.getLogger("fastmcp.outline_mcp.moneta")

_DEFAULT_HTTP_PORT = 8213


def enabled() -> bool:
    """True when the Cognito HTTP path should handle ``http`` mode: ``COGNITO_USER_POOL_ID`` or, FOSS-891,
    ``OIDC_ISSUER_URL`` (see :mod:`outline_mcp.moneta.issuer`)."""
    on = platform_mode()
    logger.debug(
        "Cognito http mode %s (COGNITO_USER_POOL_ID %s, %s %s)",
        "enabled" if on else "disabled",
        "set" if os.getenv("COGNITO_USER_POOL_ID", "").strip() else "unset",
        ISSUER_ENV,
        "set" if issuer_mode() else "unset",
    )
    if not on and internal_route_enabled():
        logger.warning(
            "%s is set but neither COGNITO_USER_POOL_ID nor %s is: the gated /http/api-key route is not served, "
            "so header-mode calls keep OUTLINE_API_URL.",
            HEADER_API_URL_ENV,
            ISSUER_ENV,
        )
    return on


def _allowed_client_redirect_uris() -> list[str] | None:
    """Parse MCP_ALLOWED_CLIENT_REDIRECT_URIS (comma-separated; fnmatch wildcards).

    Unset/empty → None (allow all), matching penpot-mcp's behaviour so SMBs
    can deploy with any MCP client without pre-configuring callback URLs.
    """
    raw = os.getenv("MCP_ALLOWED_CLIENT_REDIRECT_URIS", "").strip()
    if not raw:
        logger.warning(
            "MCP_ALLOWED_CLIENT_REDIRECT_URIS is unset — dynamic client registration "
            "accepts any redirect_uri. Set an allow-list for hardened deployments."
        )
        return None
    allowed = [uri.strip() for uri in raw.split(",") if uri.strip()]
    return allowed or None


def _required_scopes() -> list[str]:
    """OAuth scopes requested upstream from Cognito (space- or comma-separated).

    Default is ``openid`` only — Cognito puts ``email`` / ``cognito:username`` in
    the id_token of the auth-code flow with just ``openid``, which is all the
    Outline identity relay needs. Requesting ``email`` / ``profile`` against a
    client that doesn't enable them fails with ``invalid_scope``. Opt in via
    MCP_OIDC_SCOPES.
    """
    raw = os.getenv("MCP_OIDC_SCOPES", "").strip()
    if not raw:
        return ["openid"]
    scopes = [s.strip() for s in raw.replace(",", " ").split() if s.strip()]
    return scopes or ["openid"]


def _client_access_token_ttl() -> int:
    """Lifetime (seconds) for the FastMCP-issued client access token.

    Decoupled from the upstream Cognito token's ~1h lifetime. mpass-auth-proxy
    reports an inflated 7-day ``expires_in`` that ``cognito._correct_expires_in``
    rewrites down to the real ~1h so OAuthProxy transparently refreshes the
    *upstream* token on time. Left at that value the *client* token would also be
    hourly, forcing the MCP client through an hourly refresh grant (and exposing
    it to FastMCP's per-exchange refresh-token rotation). Setting this longer keeps
    the client token alive across the hourly upstream refresh, while server-side
    reactive refresh keeps the upstream token fresh. Trade: a larger client-token
    revocation window. Default 24h; override via ``MCP_ACCESS_TOKEN_TTL_SECONDS``.
    """
    raw = os.getenv("MCP_ACCESS_TOKEN_TTL_SECONDS", "").strip()
    if not raw:
        return 86400
    try:
        value = int(raw)
    except ValueError:
        logger.warning("MCP_ACCESS_TOKEN_TTL_SECONDS=%r is not an int; using default 86400", raw)
        return 86400
    if value <= 0:
        logger.warning("MCP_ACCESS_TOKEN_TTL_SECONDS=%d must be positive; using default 86400", value)
        return 86400
    return value


def _presence(value: str | None) -> str:
    """``set`` or ``unset``: how startup logs report an identifier that must not reach them."""
    return "set" if value else "unset"


def get_cognito_http_mcp() -> FastMCP:
    """Build the FastMCP instance whose sole auth layer is the Cognito provider."""
    client_secret = os.getenv("OIDC_CLIENT_SECRET", "")
    jwt_signing_key = os.getenv("MCP_JWT_SIGNING_KEY") or None
    if issuer_mode():
        return _mcp_with(_issuer_provider(jwt_signing_key))

    provider = OutlineCognitoProvider(
        user_pool_id=os.environ["COGNITO_USER_POOL_ID"],
        aws_region=os.environ["COGNITO_AWS_REGION"],
        client_id=os.environ["OIDC_CLIENT_ID"],
        client_secret=client_secret,
        base_url=os.environ["MCP_BASE_URL"],
        redirect_path="/auth/callback",
        required_scopes=_required_scopes(),
        allowed_client_redirect_uris=_allowed_client_redirect_uris(),
        # Cognito User Pools don't honor RFC 8707 Resource Indicators; forwarding
        # `resource` on /authorize without it echoed on /token makes Cognito return
        # invalid_grant. MCP clients still send it to FastMCP; we don't pass it on.
        forward_resource=False,
        # None → FastMCP keeps its encrypted-file default (see moneta.storage).
        client_storage=build_oauth_storage(),
        jwt_signing_key=jwt_signing_key,
        # Decouple the client token lifetime from the upstream ~1h so the client
        # isn't forced through an hourly refresh grant (see _client_access_token_ttl
        # and cognito._true_expires_in). Upstream stays fresh via reactive refresh.
        fastmcp_access_token_expiry_seconds=_client_access_token_ttl(),
    )

    # AWSCognitoProvider fetches the authorization_endpoint from Cognito's OIDC
    # discovery, which points at Cognito's hosted UI. In deployments where an
    # auth proxy (e.g. mpass-auth-proxy) sits in front of Cognito and provides
    # the actual login page, override the authorize redirect so users land on
    # the proxy instead of raw Cognito.
    upstream_auth_url = os.getenv("COGNITO_UPSTREAM_AUTH_URL", "").strip()
    if upstream_auth_url:
        provider._upstream_authorization_endpoint = upstream_auth_url
    upstream_token_url = os.getenv("COGNITO_UPSTREAM_TOKEN_URL", "").strip()
    if upstream_token_url:
        provider._upstream_token_endpoint = upstream_token_url
    logger.info(
        "Cognito provider: pool=%s region=%s client_id=%s base_url=%s scopes=%s secret=%s signing_key=%s "
        "storage=%s outline_public=%s outline_internal=%s outline_header=%s",
        _presence(os.environ["COGNITO_USER_POOL_ID"]),
        os.environ["COGNITO_AWS_REGION"],
        _presence(os.environ["OIDC_CLIENT_ID"]),
        os.environ["MCP_BASE_URL"],
        _required_scopes(),
        _presence(client_secret),
        _presence(jwt_signing_key),
        "valkey" if os.getenv("MCP_OAUTH_STORAGE_URL", "").strip() else "file",
        os.getenv("OUTLINE_API_URL", "<unset>"),
        os.getenv("OUTLINE_INTERNAL_BASE_URL", "<unset>"),
        os.getenv(HEADER_API_URL_ENV, "<unset: OUTLINE_API_URL>"),
    )
    return _mcp_with(provider)


def _issuer_provider(jwt_signing_key: str | None) -> OutlineIssuerProvider:
    """FOSS-891: the same provider against an OIDC issuer (the central broker), as a public PKCE client."""
    provider = OutlineIssuerProvider(
        issuer=configured_issuer(),
        client_id=os.environ["OIDC_CLIENT_ID"],
        base_url=os.environ["MCP_BASE_URL"],
        redirect_path="/auth/callback",
        allowed_client_redirect_uris=_allowed_client_redirect_uris(),
        client_storage=build_oauth_storage(),
        jwt_signing_key=jwt_signing_key,
        fastmcp_access_token_expiry_seconds=_client_access_token_ttl(),
    )
    logger.info(
        "Issuer provider: issuer=%s client_id=%s base_url=%s storage=%s outline_public=%s outline_internal=%s "
        "outline_header=%s",
        configured_issuer(),
        _presence(os.environ["OIDC_CLIENT_ID"]),
        os.environ["MCP_BASE_URL"],
        "valkey" if os.getenv("MCP_OAUTH_STORAGE_URL", "").strip() else "file",
        os.getenv("OUTLINE_API_URL", "<unset>"),
        os.getenv("OUTLINE_INTERNAL_BASE_URL", "<unset>"),
        os.getenv(HEADER_API_URL_ENV, "<unset: OUTLINE_API_URL>"),
    )
    return provider


def _mcp_with(provider: OutlineCognitoProvider) -> FastMCP:
    mcp = FastMCP(
        "Outline MCP Server (Cognito http)",
        instructions=INSTRUCTIONS,
        icons=[Icon(src="https://www.getoutline.com/favicon.ico", alt="Outline MCP Server")],
        website_url="https://www.getoutline.com",
        auth=provider,
    )
    mcp.add_middleware(StructuredLoggingMiddleware(include_payloads=False))
    register_tools(mcp)
    return mcp


class _JSONFormatter(logging.Formatter):
    """JSON log formatter (duplicated from upstream __main__ to avoid coupling), with ids redacted."""

    def __init__(self, redact: Redactor) -> None:
        super().__init__()
        self._redact = redact

    def format(self, record: logging.LogRecord) -> str:
        log_entry = {
            "timestamp": datetime.fromtimestamp(record.created, tz=timezone.utc).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        if record.exc_info and record.exc_info[1]:
            log_entry["error"] = {
                "type": type(record.exc_info[1]).__name__,
                "message": str(record.exc_info[1]),
            }
        return self._redact(json.dumps(log_entry))


_VALID_LOG_LEVELS: dict[str, int] = {
    "DEBUG": logging.DEBUG,
    "INFO": logging.INFO,
    "WARNING": logging.WARNING,
    "ERROR": logging.ERROR,
    "CRITICAL": logging.CRITICAL,
}


def _resolve_log_level() -> int:
    raw = os.getenv("MCP_LOG_LEVEL", "").strip().upper()
    return _VALID_LOG_LEVELS.get(raw, logging.INFO)


def _configure_logging() -> None:
    level = _resolve_log_level()
    redact = Redactor.from_env()
    for name in ("fastmcp", "uvicorn", "uvicorn.error"):
        target = logging.getLogger(name)
        for handler in target.handlers[:]:
            target.removeHandler(handler)
        handler = logging.StreamHandler(sys.stderr)
        handler.setFormatter(_JSONFormatter(redact))
        target.addHandler(handler)
        target.setLevel(level)
        target.propagate = False


def _resolve_http_port() -> int:
    raw = os.getenv("MCP_HTTP_PORT", "").strip()
    if not raw:
        return _DEFAULT_HTTP_PORT
    try:
        port = int(raw)
    except ValueError:
        logger.warning("MCP_HTTP_PORT=%r is not an integer; using default %d", raw, _DEFAULT_HTTP_PORT)
        return _DEFAULT_HTTP_PORT
    if not (1 <= port <= 65535):
        logger.warning("MCP_HTTP_PORT=%d is out of range; using default %d", port, _DEFAULT_HTTP_PORT)
        return _DEFAULT_HTTP_PORT
    return port


def _resolve_cors_origins() -> list[str]:
    raw = os.getenv("MCP_ALLOWED_ORIGINS", "").strip()
    if raw:
        origins = [o.strip() for o in raw.split(",") if o.strip()]
        if origins:
            return origins
    return ["*"]


def validate_env() -> None:
    """Fail fast if the Cognito HTTP env contract isn't satisfied."""
    upstream = (ISSUER_ENV,) if issuer_mode() else ("COGNITO_USER_POOL_ID", "COGNITO_AWS_REGION")
    required = ("MCP_BASE_URL", *upstream, "OIDC_CLIENT_ID", "OUTLINE_INTERNAL_BASE_URL")
    missing = [name for name in required if not os.getenv(name, "").strip()]
    if missing:
        raise ValueError("Cognito http mode is missing required env vars: " + ", ".join(missing))
    if issuer_mode() and (problems := issuer_env_problems()):
        raise ValueError("Cognito http mode with an OIDC issuer: " + "; ".join(problems))
    # AWSCognitoProvider needs entropy for FastMCP-issued JWTs: a confidential
    # client supplies OIDC_CLIENT_SECRET (FastMCP derives the key from it); a
    # public/PKCE client must supply MCP_JWT_SIGNING_KEY explicitly.
    if not os.getenv("OIDC_CLIENT_SECRET", "").strip() and not os.getenv("MCP_JWT_SIGNING_KEY", "").strip():
        raise ValueError(
            "Cognito http mode requires OIDC_CLIENT_SECRET (confidential client) "
            "or MCP_JWT_SIGNING_KEY (public/PKCE client)."
        )
    if os.getenv("MCP_ENV", "").strip().lower() == "production" and not os.getenv("MCP_OAUTH_STORAGE_URL", "").strip():
        logger.warning(
            "MCP_OAUTH_STORAGE_URL is unset in production — OAuth state lives on "
            "the container filesystem and is lost on recreation. Point it at a "
            "Valkey/Redis URL (e.g. redis://valkey:6379/14)."
        )
    edge_error = edge_secret_startup_error()
    if edge_error:
        logger.error(edge_error)


async def healthz(_request: Request) -> JSONResponse:
    return JSONResponse({"status": "ok"})


def build_app(cognito_app: Starlette, header_app: Starlette) -> Starlette:
    """The served app: health check, the gated header route, and Cognito OAuth."""

    @asynccontextmanager
    async def lifespan(app):
        async with cognito_app.lifespan(cognito_app):
            async with header_app.lifespan(header_app):
                try:
                    yield
                finally:
                    await close_steady_state_client()

    app = Starlette(
        routes=[
            Route("/healthz", healthz, methods=["GET"]),
            # Per-request x-outline-api-key mode stays available alongside Cognito;
            # the gate answers 401 for a key Outline rejects and 403 to proxied callers.
            Mount("/http/api-key", app=HeaderKeyGate(header_app)),
            # AWSCognitoProvider publishes /.well-known/* on the mounted app.
            Mount("/", app=cognito_app),
        ],
        lifespan=lifespan,
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=_resolve_cors_origins(),
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    return app


def _oauth_http_app():
    """The OAuth app; a startup failure exits with the Cognito ids redacted, since a traceback bypasses logging."""
    try:
        return get_cognito_http_mcp().http_app(stateless_http=True)
    except Exception as error:  # noqa: BLE001 — any discovery or config failure ends startup
        sys.exit(Redactor.from_env()(f"outline-mcp: OAuth provider setup failed: {type(error).__name__}: {error}"))


def run() -> None:
    """Validate env, build the Starlette app, and serve it with uvicorn.

    Logging is configured first so the provider's construction-time lines
    (OIDC discovery) already go through the redacting formatter.
    """
    _configure_logging()
    validate_env()

    app = build_app(
        _oauth_http_app(),
        get_http_mcp().http_app(stateless_http=True),
    )

    port = _resolve_http_port()
    logger.info("Starting Cognito HTTP server on :%d (/mcp, /http/api-key/mcp, GET /healthz)", port)
    logger.info(
        "%s: register this callback URL for the upstream client: %s/auth/callback",
        ISSUER_ENV if issuer_mode() else "Cognito",
        os.environ["MCP_BASE_URL"].strip().rstrip("/"),
    )
    uvicorn.run(app, host="0.0.0.0", port=port, log_level="info", access_log=False, log_config=None)
