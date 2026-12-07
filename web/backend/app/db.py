"""SQLite access.

Two databases are kept apart on purpose: ``catalog.db`` is read-only and rebuilt by
``scripts/08_build_catalog.py``; ``app.db`` holds accounts and likes and must survive rebuilds.
"""

from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from pathlib import Path

APP_SCHEMA = """
CREATE TABLE IF NOT EXISTS users (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    username TEXT NOT NULL UNIQUE COLLATE NOCASE,
    password_hash TEXT NOT NULL,
    lastfm_user TEXT,
    created_at INTEGER NOT NULL DEFAULT (unixepoch())
);
CREATE TABLE IF NOT EXISTS sessions (
    token_hash TEXT PRIMARY KEY,
    user_id INTEGER NOT NULL REFERENCES users (id) ON DELETE CASCADE,
    expires_at INTEGER NOT NULL
);
"""

LIKES_SCHEMA = """
CREATE TABLE IF NOT EXISTS likes (
    user_id INTEGER NOT NULL REFERENCES users (id) ON DELETE CASCADE,
    kind TEXT NOT NULL CHECK (kind IN ('track', 'artist', 'tag')),
    entity_id TEXT NOT NULL,
    created_at INTEGER NOT NULL DEFAULT (unixepoch()),
    PRIMARY KEY (user_id, kind, entity_id)
);
"""


def init_app_db(path: Path) -> None:
    """Create the account database if needed, and upgrade an older one."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with connect(path) as db:
        db.executescript(APP_SCHEMA)
        old = db.execute("SELECT sql FROM sqlite_master WHERE type = 'table' AND name = 'likes'").fetchone()
        if old and "'tag'" not in old["sql"]:
            # Created before tags could be liked: SQLite cannot change a CHECK, so copy the table.
            db.executescript("ALTER TABLE likes RENAME TO likes_old;" + LIKES_SCHEMA
                             + "INSERT INTO likes SELECT * FROM likes_old; DROP TABLE likes_old;")
        else:
            db.executescript(LIKES_SCHEMA)


@contextmanager
def connect(path: Path, readonly: bool = False):
    """Open a connection, commit on success and always close it."""
    uri = path.resolve().as_uri() + ("?mode=ro" if readonly else "")
    # FastAPI may run a dependency and its endpoint on different worker threads.
    db = sqlite3.connect(uri, uri=True, check_same_thread=False)
    db.row_factory = sqlite3.Row
    db.execute("PRAGMA foreign_keys = ON")
    try:
        yield db
        db.commit()
    finally:
        db.close()


def marks(values) -> str:
    """Placeholders for an ``IN (...)`` clause."""
    return ",".join("?" * len(values))
