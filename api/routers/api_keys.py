"""API key management endpoints (admin only).

POST /v1/keys create a new API key
DELETE /v1/keys/{key_id} revoke an API key
"""

from __future__ import annotations

import uuid
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from api.auth import api_key_prefix, generate_api_key, hash_api_key
from api.database import APIKey, get_db
from api.deps import get_admin

router = APIRouter()

# Upper bound for per-key rate limits (defensive against absurd values).
MAX_RATE_LIMIT_PER_HOUR = 1_000_000


@router.post("/v1/keys")
async def create_api_key(
    body: dict[str, Any],
    db: AsyncSession = Depends(get_db),
    admin_data: dict = Depends(get_admin),
) -> dict[str, Any]:
    """Create a new API key (admin only).

    Request body:
        name: str human-readable name for the key
        rate_limit_per_hour: int (optional, default 100)
        is_admin: bool (optional, default false)

    Returns the plain key once. Store it immediately.
    """
    if not isinstance(body, dict):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Request body must be a JSON object",
        )
    name = body.get("name", "Unnamed Key")
    rate_limit = body.get("rate_limit_per_hour", 100)
    is_admin = body.get("is_admin", False)

    if not isinstance(name, str) or not name.strip() or len(name.strip()) > 100:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="'name' is required and must be a non-empty string (max 100 chars)",
        )
    if (
        not isinstance(rate_limit, int)
        or isinstance(rate_limit, bool)
        or rate_limit < 1
        or rate_limit > MAX_RATE_LIMIT_PER_HOUR
    ):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=(
                "'rate_limit_per_hour' must be an integer between 1 and "
                f"{MAX_RATE_LIMIT_PER_HOUR}"
            ),
        )
    if not isinstance(is_admin, bool):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="'is_admin' must be a boolean",
        )

    plain_key = generate_api_key()
    key_hash = hash_api_key(plain_key)

    api_key = APIKey(
        key_hash=key_hash,
        key_prefix=api_key_prefix(plain_key),
        name=name.strip(),
        rate_limit_per_hour=rate_limit,
        is_admin=is_admin,
    )
    db.add(api_key)
    await db.commit()
    await db.refresh(api_key)

    return {
        "id": str(api_key.id),
        "key": plain_key,
        "name": api_key.name,
        "is_admin": bool(api_key.is_admin),
        "rate_limit_per_hour": api_key.rate_limit_per_hour,
        "created_at": api_key.created_at.isoformat() if api_key.created_at else None,
        "warning": "Save this key it will not be shown again.",
    }


@router.delete("/v1/keys/{key_id}")
async def revoke_api_key(
    key_id: str,
    db: AsyncSession = Depends(get_db),
    admin_data: dict = Depends(get_admin),
) -> dict[str, str]:
    """Revoke (deactivate) an API key."""
    try:
        uid = uuid.UUID(key_id)
    except ValueError:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid key ID format",
        )

    result = await db.execute(select(APIKey).where(APIKey.id == uid))
    api_key = result.scalar_one_or_none()

    if api_key is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="API key not found",
        )

    # SQLAlchemy instruments the attribute as ``Column[bool]``; assigning a
    # plain bool is correct at runtime and is what the ORM expects.
    api_key.is_active = False  # type: ignore[assignment]
    await db.commit()

    return {"status": "revoked", "id": key_id}
