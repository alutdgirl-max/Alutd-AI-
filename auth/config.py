"""
auth/config.py
--------------
JWT verification settings. Values come from the backend contract and can
be overridden via environment variables for staging/production.
"""

import os

from dotenv import find_dotenv, load_dotenv

load_dotenv(find_dotenv())

# Where the backend publishes its RS256 public keys.
JWKS_URL = os.getenv(
    "JWT_JWKS_URL",
    "https://api-dev.alutd.com/api/.well-known/jwks.json",
)

# Required claim values (per the backend token contract).
ISSUER = os.getenv("JWT_ISSUER", "alutd-backend")
AUDIENCE = os.getenv("JWT_AUDIENCE", "alutd-ai-server")
SIGNING_ALGORITHM = "RS256"
EXPECTED_TOKEN_TYPE = "access"  # the custom `typ` claim, not the JOSE header

# How long to trust a fetched JWKS key set before refetching (seconds).
JWKS_CACHE_SECONDS = int(os.getenv("JWT_JWKS_CACHE_SECONDS", "3600"))
