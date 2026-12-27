"""FastAPI dependency injection utilities."""

from __future__ import annotations

import hashlib
import hmac
import os

from fastapi import Depends, HTTPException, Security, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from sqlalchemy.ext.asyncio import AsyncSession

from api.auth import api_key_prefix, decode_access_token, get_api_keys_by_prefix, verify_api_key
from api.database import get_db
from api.rate_limit import check_rate_limit
from api.security import (
    caller_can_access,
    get_owner_id,
    is_admin_caller,
    is_admin_claims,
)

__all__ = [
    "caller_can_access",
    "get_admin",
    "get_api_key",
    "get_owner_id",
    "is_admin_caller",
    "require_rate_limit",
]

security = HTTPBearer()


def _admin_bootstrap_token() -> str | None:
    """Optional bootstrap admin token configured via ``ADMIN_API_KEY``."""
    token = os.environ.get("ADMIN_API_KEY", "").strip()
    return token or None


def _jwt_subject(payload: dict, token: str) -> str:
    """Return a stable rate-limit subject for a JWT.

    Older tokens only carry a subset of claims; fall back to a hash of the
    token itself so ``require_rate_limit`` never KeyErrors on a missing ``id``.
    """
    for key in ("id", "sub", "api_key_id"):
        value = payload.get(key)
        if isinstance(value, (str, int)) and str(value).strip():
            return str(value)
    return "jwt:" + hashlib.sha256(token.encode("utf-8")).hexdigest()[:32]


async def get_api_key(
    credentials: HTTPAuthorizationCredentials = Security(security),
    db: AsyncSession = Depends(get_db),
) -> dict:
    """Dependency: validate Bearer token and return caller info.

    Supports:
      * raw API keys (reval_*) looked up by prefix + bcrypt verification,
      * JWT tokens carrying role/scope claims,
      * an optional bootstrap admin token from ``ADMIN_API_KEY``.

    Raises 401 if invalid.
    """
    token = credentials.credentials

    bootstrap = _admin_bootstrap_token()
    if bootstrap and hmac.compare_digest(token, bootstrap):
        return {
            "id": "env-admin",
            "name": "Environment admin",
            "rate_limit_per_hour": 1000,
            "request_count": 0,
            "auth_type": "env_admin",
            "is_admin": True,
        }

    if token.startswith("reval_"):
        # API key auth. bcrypt hashing is non-deterministic, so the stored
        # key_prefix gives an indexed candidate set; only those rows are
        # bcrypt-verified (previously every active row was verified per
        # request, an unauthenticated O(N) bcrypt amplifier).
        candidates = await get_api_keys_by_prefix(db, api_key_prefix(token))

        for api_key in candidates:
            if verify_api_key(token, api_key.key_hash):
                return {
                    "id": str(api_key.id),
                    "name": api_key.name,
                    "rate_limit_per_hour": api_key.rate_limit_per_hour,
                    "request_count": api_key.request_count,
                    "auth_type": "api_key",
                    "is_admin": bool(getattr(api_key, "is_admin", False)),
                }

        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid API key",
        )

    # JWT auth
    payload = decode_access_token(token)
    if payload is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid authentication token",
        )
    data = dict(payload)
    data["auth_type"] = "jwt"
    data["is_admin"] = is_admin_claims(payload)
    data["id"] = _jwt_subject(payload, token)
    role_limit = data.get("rate_limit_per_hour")
    if not isinstance(role_limit, int) or isinstance(role_limit, bool) or role_limit <= 0:
        data["rate_limit_per_hour"] = 100
    return data


async def get_admin(api_key_data: dict = Depends(get_api_key)) -> dict:
    """Dependency: require an authenticated administrator credential.

    Raw API keys (unless explicitly flagged ``is_admin``) and JWTs without an
    admin role/scope are rejected with 403.
    """
    if not api_key_data.get("is_admin"):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Admin privileges required",
        )
    return api_key_data


async def require_rate_limit(
    api_key_data: dict = Depends(get_api_key),
) -> dict:
    """Dependency: check rate limit and return API key data."""
    rate_limit = api_key_data.get("rate_limit_per_hour", 100)
    if not isinstance(rate_limit, int) or isinstance(rate_limit, bool) or rate_limit <= 0:
        rate_limit = 100
    await check_rate_limit(str(api_key_data["id"]), rate_limit)
    return api_key_data
