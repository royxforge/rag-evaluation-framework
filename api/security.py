"""Security helpers shared by the API layer."""

from __future__ import annotations

import ipaddress
import socket
import uuid
from typing import Any
from urllib.parse import urlsplit

# Admin role names accepted in JWT claims / scopes.
_ADMIN_ROLES = {"admin", "administrator"}


def is_admin_claims(payload: Any) -> bool:
    """Return True only when a JWT payload explicitly carries admin rights."""
    if not isinstance(payload, dict):
        return False
    if payload.get("is_admin") is True or payload.get("admin") is True:
        return True
    role = payload.get("role")
    if isinstance(role, str) and role.strip().lower() in _ADMIN_ROLES:
        return True
    scopes = payload.get("scopes", payload.get("scope"))
    if isinstance(scopes, str):
        scopes = scopes.replace(",", " ").split()
    if isinstance(scopes, (list, tuple, set)):
        return any(str(scope).strip().lower() in _ADMIN_ROLES for scope in scopes)
    return False


def get_owner_id(api_key_data: dict) -> uuid.UUID | None:
    """Return the API key UUID that owns resources for this caller, if any.

    Only real API-key callers have an owning ``api_keys`` row; JWTs may carry
    an ``api_key_id`` claim, and env-admin callers have no row at all.
    """
    if not isinstance(api_key_data, dict):
        return None
    if api_key_data.get("auth_type") == "api_key":
        raw = api_key_data.get("id")
    else:
        raw = api_key_data.get("api_key_id")
    if isinstance(raw, str):
        try:
            return uuid.UUID(raw)
        except ValueError:
            return None
    return None


def is_admin_caller(api_key_data: dict) -> bool:
    """Return True if caller has global (all-tenant) visibility."""
    return bool(isinstance(api_key_data, dict) and api_key_data.get("is_admin"))


def caller_can_access(api_key_data: dict, owner_id: uuid.UUID | None) -> bool:
    """Return True if caller may read a resource owned by ``owner_id``."""
    if is_admin_caller(api_key_data):
        return True
    caller_owner = get_owner_id(api_key_data)
    if caller_owner is None:
        return False
    return owner_id is not None and str(caller_owner) == str(owner_id)


def _is_public_ip(ip: str) -> bool:
    """Return True only for globally routable IP addresses."""
    try:
        addr = ipaddress.ip_address(ip.split("%", 1)[0])
    except ValueError:
        return False
    # ``is_global`` rejects private, loopback, link-local, reserved,
    # multicast, unspecified and shared (CGNAT) ranges.
    return bool(addr.is_global)


def validate_outbound_url(url: str, *, allow_ports: tuple[int, ...] = (80, 443)) -> str:
    """Validate a user-supplied outbound URL against SSRF.

    Requires http(s), no embedded credentials, an allowed port, and a host
    that resolves only to globally routable IP addresses. Raises
    ``ValueError`` with a client-safe message otherwise.

    Note: DNS is resolved here and again by the HTTP client; callers should
    also disable redirects (and re-validate any redirect target) to avoid
    redirect-based bypasses.
    """
    if not isinstance(url, str) or not url.strip():
        raise ValueError("URL must be a non-empty string")
    url = url.strip()
    if len(url) > 2048:
        raise ValueError("URL is too long")
    if any(ch.isspace() for ch in url):
        raise ValueError("URL must not contain whitespace")

    parts = urlsplit(url)
    if parts.scheme.lower() not in ("http", "https"):
        raise ValueError("URL scheme must be http or https")
    if parts.username or parts.password:
        raise ValueError("URL must not contain embedded credentials")
    host = parts.hostname
    if not host:
        raise ValueError("URL must include a hostname")
    try:
        port = parts.port
    except ValueError:
        raise ValueError("URL has an invalid port") from None
    if port is None:
        port = 443 if parts.scheme.lower() == "https" else 80
    if port not in allow_ports:
        raise ValueError("URL port is not allowed")

    try:
        infos = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
    except (socket.gaierror, UnicodeError):
        raise ValueError("URL hostname could not be resolved") from None
    if not infos:
        raise ValueError("URL hostname could not be resolved")
    seen: set[str] = set()
    for info in infos:
        addr = str(info[4][0])
        if addr in seen:
            continue
        seen.add(addr)
        if not _is_public_ip(addr):
            raise ValueError("URL must resolve to a public IP address")
    return url
