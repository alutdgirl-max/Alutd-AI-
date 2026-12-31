"""
auth/middleware.py
------------------
Blanket authentication: every request must carry a valid backend access
token, except a small allowlist (API docs, static files, health check).

Enforcing it here — rather than per-endpoint — guarantees that any
endpoint, including ones added later, is protected by default. The
verified user is stashed on request.state.auth_user so route handlers
(via require_user) can read it without re-verifying.
"""

from fastapi import Request
from fastapi.responses import JSONResponse
from starlette.middleware.base import BaseHTTPMiddleware

from .dependencies import authenticate
from .jwks import TokenError

# Paths reachable without a token. Static mounts and docs must stay open.
_PUBLIC_EXACT = {"/", "/favicon.ico"}
_PUBLIC_PREFIXES = (
    "/docs",
    "/redoc",
    "/openapi.json",
    "/static",
    "/videos",
    "/images",
)


def _is_public(path: str) -> bool:
    return path in _PUBLIC_EXACT or path.startswith(_PUBLIC_PREFIXES)


class AuthMiddleware(BaseHTTPMiddleware):
    async def dispatch(self, request: Request, call_next):
        # Let CORS preflight and public paths through untouched.
        if request.method == "OPTIONS" or _is_public(request.url.path):
            return await call_next(request)

        try:
            request.state.auth_user = authenticate(request.headers.get("authorization"))
        except TokenError as e:
            return JSONResponse(status_code=401, content={"detail": str(e)})

        return await call_next(request)
