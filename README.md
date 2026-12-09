# Outline MCP Server

A [Model Context Protocol](https://modelcontextprotocol.io) server that exposes
an [Outline](https://www.getoutline.com) wiki / knowledge base to any
MCP-compatible client (Claude Desktop, Claude Code, Cursor, MCP Inspector, …).

Built on [FastMCP v3](https://gofastmcp.com). The server is a thin wrapper over
Outline's HTTP API — searching, reading, navigating, editing, organizing
documents and collections, comments, attachments, and batch operations.

## Transports

| Mode | Command | Auth |
|---|---|---|
| stdio | `outline-mcp-server stdio` | `OUTLINE_API_KEY` env var |
| streamable-HTTP | `outline-mcp-server http` | per-request `x-outline-api-key` header |

## Configuration

| Variable | Required for | Purpose |
|---|---|---|
| `OUTLINE_API_KEY` | stdio | Outline API key (Settings → API). |
| `OUTLINE_API_URL` | all | Outline API base URL, e.g. `https://app.getoutline.com/api`. |
| `OUTLINE_HEADER_INTERNAL_BASE_URL` | optional | Outline base URL for `x-outline-api-key` calls, e.g. `http://outline:3000` inside the bundle. Unset keeps `OUTLINE_API_URL`. Honoured only on the Cognito-mode `/http/api-key` route, after its key gate (upstream http mode keeps `OUTLINE_API_URL`). Set it only where that route is not publicly routed; while it is set, a header-key request carrying `X-Forwarded-For`, `X-Forwarded-Host`, `X-Real-IP` or `Forwarded` is refused wherever header mode runs (403 on the gated route), so its callers (the in-bundle access-agent) must never send those headers. Document links still use `OUTLINE_API_URL`. |
| `OUTLINE_READ_ONLY` | optional | `true` to register read-only tools only. |
| `OUTLINE_DISABLE_AI_TOOLS` | optional | `true` to skip the AI `ask_ai_about_documents` tool. |
| `OUTLINE_ENABLE_DELETE` | optional | Opt-in. Defaults to **false** — `delete_document`, `delete_collection` and `batch_delete_documents` are not registered unless this is `true`. |
| `OUTLINE_ENABLE_BATCH_OPS` | optional | Opt-in. Defaults to **false** — the wide-blast-radius bulk writes `batch_archive_documents`, `batch_move_documents`, `batch_update_documents` and `batch_create_documents` are not registered unless this is `true`. `batch_delete_documents` is a delete and stays gated by `OUTLINE_ENABLE_DELETE`. |
| `OUTLINE_VERIFY_SSL` | optional | `false` to skip TLS verification (self-signed certs). |
| `MCP_HTTP_PORT` | http | Listener port (default `8213`). |
| `MCP_ALLOWED_ORIGINS` | http | Comma-separated CORS allow-list (default `*`). |
| `MCP_LOG_LEVEL` | optional | `DEBUG` / `INFO` / `WARNING` / `ERROR`. |

## Moneta OAuth server (fork)

With `COGNITO_USER_POOL_ID` set, `http` mode runs this server as an MCP OAuth authorization server in front of a
Cognito pool (`outline_mcp/moneta/http.py`). On Moneta customer clusters (FOSS-891), set `OIDC_ISSUER_URL` instead:
the same server signs users in through that OIDC issuer (Moneta's central sign-in broker).

| Variable | Purpose |
|---|---|
| `OIDC_ISSUER_URL` | The issuer's https origin; discovery and JWKS come from `<issuer>/.well-known/openid-configuration`. Not with `COGNITO_USER_POOL_ID`. |
| `OIDC_CLIENT_ID` | The issuer's client for this deployment. Upstream access tokens must carry it as `aud`, with `token_use=access`. |
| `MCP_JWT_SIGNING_KEY` | Required: the server is a public client of the issuer (PKCE, no `OIDC_CLIENT_SECRET`, which is refused). |
| `DEFAULT_EMAIL_DOMAIN` | Both modes. The platform's synthetic email domain, e.g. `askii.ai`. A sign-in as `<cognito:username>@<domain>` or `<digits-only id>@<domain>`, which has no verified email, is refused before any Outline call, so it never creates an Outline account. A sign-in with no `@`, or a malformed address, is refused whether or not this is set. Leave it unset where the SSO has no synthetic domain. |
| `MCP_BASE_URL`, `OUTLINE_INTERNAL_BASE_URL`, `MCP_OAUTH_STORAGE_URL`, `MCP_ALLOWED_CLIENT_REDIRECT_URIS` | As in Cognito mode. The issuer must allow `<MCP_BASE_URL>/auth/callback` as a redirect. |

## Quick start

```bash
uv pip install -e ".[dev]"

# stdio
OUTLINE_API_KEY=ol_api_... OUTLINE_API_URL=https://app.getoutline.com/api \
  outline-mcp-server stdio

# streamable-HTTP (per-request x-outline-api-key header)
OUTLINE_API_URL=https://app.getoutline.com/api outline-mcp-server http
```

Claude Code (stdio):

```bash
claude mcp add outline -- uvx outline-mcp-server stdio
```

## Development

```bash
uv pip install -e ".[dev]"
ruff check outline_mcp/
ruff format outline_mcp/
pytest
```

## Credits

The Outline API tool implementations are ported (MIT) from
[`Vortiago/mcp-outline`](https://github.com/Vortiago/mcp-outline) and rebuilt on
FastMCP v3. See [`LICENSE`](./LICENSE).
