"""
auth/jwks.py
------------
Fetches the backend's public keys (JWKS) and verifies access tokens.

PyJWKClient handles fetching and caching the key set and selecting the
right key by the token's `kid` header. We layer the backend's specific
claim rules on top of the standard signature/exp/iss/aud checks.
"""

import jwt
from jwt import PyJWKClient

from .config import (
    AUDIENCE,
    EXPECTED_TOKEN_TYPE,
    ISSUER,
    JWKS_CACHE_SECONDS,
    JWKS_URL,
    SIGNING_ALGORITHM,
)


class TokenError(Exception):
    """Raised when a token is missing, malformed, or fails verification.

    Carries a client-safe reason; the dependency layer maps it to 401.
    """


# One shared client so the JWKS is fetched once and cached, not per request.
_jwk_client = PyJWKClient(JWKS_URL, cache_keys=True, lifespan=JWKS_CACHE_SECONDS)


def verify_access_token(token: str) -> dict:
    """Verify an RS256 access token and return its validated claims.

    Checks signature (via JWKS `kid` lookup), `alg`, `iss`, `aud`, `exp`,
    and the backend's custom `typ = access`. Raises TokenError on any
    failure with a message safe to return to the client.
    """
    try:
        signing_key = _jwk_client.get_signing_key_from_jwt(token)
    except Exception as e:
        # Covers unknown kid, unreachable JWKS, malformed header.
        # Log the real cause — the client only sees a safe message.
        print(f"[auth] JWKS key lookup failed (url={JWKS_URL}): {type(e).__name__}: {e}")
        raise TokenError("Unable to resolve signing key for token.")

    try:
        claims = jwt.decode(
            token,
            signing_key.key,
            algorithms=[SIGNING_ALGORITHM],
            issuer=ISSUER,
            audience=AUDIENCE,
            options={"require": ["exp", "iss", "aud", "sub"]},
        )
    except jwt.ExpiredSignatureError:
        raise TokenError("Token has expired.")
    except jwt.InvalidAudienceError:
        raise TokenError("Token audience is not authorized for this server.")
    except jwt.InvalidIssuerError:
        raise TokenError("Token issuer is not trusted.")
    except jwt.InvalidTokenError:
        raise TokenError("Token is invalid.")

    # Custom claim the backend adds — not validated by jwt.decode.
    if claims.get("typ") != EXPECTED_TOKEN_TYPE:
        raise TokenError("Token is not an access token.")

    if not claims.get("sub"):
        raise TokenError("Token is missing a subject (user id).")

    return claims
