"""Password hashing (scrypt) and opaque session tokens, standard library only."""

from __future__ import annotations

import hashlib
import hmac
import secrets
import sqlite3
import time

SESSION_SECONDS = 7 * 24 * 3600


def _scrypt(password: str, salt: bytes) -> bytes:
    return hashlib.scrypt(password.encode("utf-8"), salt=salt, n=2**14, r=8, p=1)


def hash_password(password: str) -> str:
    """Return ``salt$hash`` in hex."""
    salt = secrets.token_bytes(16)
    return f"{salt.hex()}${_scrypt(password, salt).hex()}"


def verify_password(password: str, stored: str) -> bool:
    """Constant-time comparison against a value of :func:`hash_password`."""
    salt, expected = stored.split("$")
    return hmac.compare_digest(_scrypt(password, bytes.fromhex(salt)), bytes.fromhex(expected))


def _digest(token: str) -> str:
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


def create_session(db: sqlite3.Connection, user_id: int) -> str:
    """Store a new session and return its token; only the token's digest is kept."""
    token = secrets.token_urlsafe(32)
    now = int(time.time())
    db.execute("DELETE FROM sessions WHERE expires_at < ?", (now,))
    db.execute("INSERT INTO sessions VALUES (?, ?, ?)", (_digest(token), user_id, now + SESSION_SECONDS))
    return token


def session_user(db: sqlite3.Connection, token: str):
    """The user row of a valid session, or None."""
    return db.execute(
        """SELECT u.id, u.username, u.lastfm_user FROM sessions s JOIN users u ON u.id = s.user_id
           WHERE s.token_hash = ? AND s.expires_at >= ?""", (_digest(token), int(time.time()))).fetchone()


def delete_session(db: sqlite3.Connection, token: str) -> None:
    """Log a token out."""
    db.execute("DELETE FROM sessions WHERE token_hash = ?", (_digest(token),))
