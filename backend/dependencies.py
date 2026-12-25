"""FastAPI dependencies for cookie and bearer authentication."""

from __future__ import annotations

import logging
from collections import Counter
from collections.abc import AsyncIterator
from dataclasses import dataclass

from fastapi import Cookie, Depends, HTTPException, Request, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from src.stock_screener import db, jwt_auth

from .security import resolve_client_ip

logger = logging.getLogger(__name__)
_bearer = HTTPBearer(auto_error=False)
SESSION_COOKIE = "tse_session"


@dataclass(frozen=True)
class CurrentUser:
    """The authenticated identity used by request handlers."""

    id: int
    username: str
    token_version: int
    can_send_alerts: bool = False


def _unauthorized(detail: str = "Invalid or expired access token") -> HTTPException:
    return HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail=detail,
        headers={"WWW-Authenticate": "Bearer"},
    )


def _decode_user(token: str | None) -> CurrentUser:
    if not token:
        raise _unauthorized("Authentication required")
    payload = jwt_auth.verify_token(token)
    if not isinstance(payload, dict):
        raise _unauthorized()

    try:
        user_id = int(payload.get("sub", ""))
        username = payload.get("username")
        token_version = int(payload["tv"])
    except (KeyError, TypeError, ValueError):
        raise _unauthorized() from None
    if user_id <= 0 or not isinstance(username, str) or not username.strip():
        raise _unauthorized()

    # Do not trust a token merely because its signature is valid: the user
    # must still exist and the per-user token version must match.  The
    # version is bumped on logout and password changes.
    with db.connect() as conn:
        row = conn.execute(
            "SELECT id, username, token_version, can_send_alerts FROM users WHERE id = ?",
            (user_id,),
        ).fetchone()
    if row is None or str(row["username"]) != username:
        raise _unauthorized()
    try:
        current_version = int(row["token_version"])
    except (TypeError, ValueError):
        raise _unauthorized() from None
    if current_version != token_version:
        raise _unauthorized("Access token has been revoked")

    return CurrentUser(
        id=user_id,
        username=username,
        token_version=current_version,
        can_send_alerts=bool(row["can_send_alerts"]),
    )


def get_current_user(
    credentials: HTTPAuthorizationCredentials | None = Depends(_bearer),
    session: str | None = Cookie(default=None, alias=SESSION_COOKIE, include_in_schema=False),
) -> CurrentUser:
    """Return the current user or raise a standards-compliant 401.

    Browsers on the API's own origin use the HttpOnly cookie; scripts and
    frontends on another origin send the bearer token.
    """

    return _decode_user(credentials.credentials if credentials else session)


# Scans hold a worker thread while they wait for market data. Without a ceiling
# a few accounts could occupy every thread and block login and health checks.
MAX_SCANS = 6
MAX_SCANS_PER_USER = 2
_active_scans: Counter[int] = Counter()


async def scan_user(user: CurrentUser = Depends(get_current_user)) -> AsyncIterator[CurrentUser]:
    """The current user, holding one scan slot until the request ends.

    Runs on the event loop with no await between check and update, so it needs
    no lock.
    """

    if (
        _active_scans[user.id] >= MAX_SCANS_PER_USER
        or _active_scans.total() >= MAX_SCANS
    ):
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Other scans are still running; try again in a moment",
            headers={"Retry-After": "5"},
        )
    _active_scans[user.id] += 1
    try:
        yield user
    finally:
        _active_scans[user.id] -= 1
        if not _active_scans[user.id]:
            del _active_scans[user.id]


def client_ip(request: Request) -> str:
    """Get a bounded client address using the configured proxy trust policy."""

    return resolve_client_ip(request)


__all__ = ["SESSION_COOKIE", "CurrentUser", "client_ip", "get_current_user", "scan_user"]
