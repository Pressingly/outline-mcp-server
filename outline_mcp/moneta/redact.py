"""Keep the Cognito app client id and user pool id out of every log line (FOSS-744).

FastMCP's own loggers print them too: the JWT verifier names the token's
``client_id`` when it rejects an expired Cognito token, the OAuth proxy names
clients that send ``OIDC_CLIENT_ID`` without registering, and discovery errors
carry the pool's issuer URL. Redacting the formatted line covers all of them.
"""

from __future__ import annotations

import os
from collections.abc import Mapping

UPSTREAM_CLIENT_LABEL = "upstream"
POOL_LABEL = "<pool>"


class Redactor:
    """Replaces each configured value with its label; empty values are ignored."""

    def __init__(self, labels: Mapping[str, str]) -> None:
        self._pairs = tuple((value, label) for value, label in labels.items() if value)

    def __call__(self, text: str) -> str:
        for value, label in self._pairs:
            text = text.replace(value, label)
        return text

    @classmethod
    def from_env(cls) -> Redactor:
        return cls(
            {
                os.getenv("OIDC_CLIENT_ID", "").strip(): UPSTREAM_CLIENT_LABEL,
                os.getenv("COGNITO_USER_POOL_ID", "").strip(): POOL_LABEL,
            }
        )
