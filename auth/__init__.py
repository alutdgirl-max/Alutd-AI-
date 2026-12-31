"""
auth/__init__.py
----------------
JWT authentication for the AI server.

Mobile clients send the same backend-issued access token they already
use for the main API. This package verifies that token against the
backend's JWKS and exposes the authenticated user.

Public API:
  from auth import AuthUser, require_user, get_bearer_token

  @app.post("/try-on")
  async def try_on(user: AuthUser = Depends(require_user)):
      user.user_id  # verified `sub` claim
      user.token    # raw token, to forward to backend APIs

Module map:
  config.py    — JWKS URL, issuer/audience, and claim rules
  jwks.py      — cached JWKS client + RS256 verification
  dependencies.py — FastAPI dependencies (require_user, get_bearer_token)
"""

from .dependencies import AuthUser, authenticate, get_bearer_token, require_user
from .middleware import AuthMiddleware

__all__ = ["AuthUser", "require_user", "get_bearer_token", "authenticate", "AuthMiddleware"]
