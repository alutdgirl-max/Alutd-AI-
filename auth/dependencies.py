"""
auth/dependencies.py
--------------------
FastAPI dependencies that turn a verified token into an authenticated
user. Endpoints depend on `require_user`; the resulting AuthUser carries
the verified id and the raw token to forward to backend APIs.
"""

from dataclasses import dataclass
from typing import Optional

from fastapi import Header, HTTPException, Request

from .jwks import TokenError, verify_access_token


@dataclass(frozen=True)
class AuthUser:
    """The authenticated caller behind a verified access token."""

    user_id: str          # verified `sub` claim
    email: Optional[str]   # `email` claim, if present
    token: str             # raw token — forward to backend APIs as-is


def parse_bearer_token(authorization: Optional[str]) -> str:
    """Extract the raw token from an Authorization header value.

    Pure helper (no FastAPI machinery) shared by the dependency and the
    middleware. Raises TokenError with a client-safe message.
    """
    if not authorization:
        raise TokenError("Authorization header is required. Format: 'Bearer <token>'.")
    scheme, _, token = authorization.partition(" ")
    if scheme.lower() != "bearer" or not token.strip():
        raise TokenError("Authorization header must be 'Bearer <token>'.")
    return token.strip()


def authenticate(authorization: Optional[str]) -> AuthUser:
    """Verify a raw Authorization header value into an AuthUser (raises TokenError)."""
    token = parse_bearer_token(authorization)
    claims = verify_access_token(token)
    return AuthUser(user_id=claims["sub"], email=claims.get("email"), token=token)


def get_bearer_token(authorization: Optional[str] = Header(None)) -> str:
    """FastAPI dependency: raw bearer token, or 401."""
    try:
        return parse_bearer_token(authorization)
    except TokenError as e:
        raise HTTPException(status_code=401, detail=str(e))


def require_user(request: Request, authorization: Optional[str] = Header(None)) -> AuthUser:
    """Return the authenticated user for a route.

    Reuses the user the auth middleware already verified for this request
    (avoiding a second JWKS lookup); falls back to verifying the header
    directly if the middleware didn't run. Raises 401 on any bad token.
    """
    cached = getattr(request.state, "auth_user", None)
    if isinstance(cached, AuthUser):
        return cached
    try:
        return authenticate(authorization)
    except TokenError as e:
        raise HTTPException(status_code=401, detail=str(e))
