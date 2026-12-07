"""Read-only queries on the catalog database."""

from __future__ import annotations

import sqlite3

from .db import marks

TRACK_COLUMNS = """t.id, t.name, t.artist_id, a.name AS artist_name, t.listeners, t.is_cold"""
TRACK_FROM = "FROM tracks t JOIN artists a ON a.id = t.artist_id"
# Specific tags describe an artist better than common ones.
TAG_ORDER = """CASE at.relation WHEN 'artist_tag_specific' THEN 0 WHEN 'artist_tag_common' THEN 1 ELSE 2 END, g.name"""


def tracks_by_id(db: sqlite3.Connection, ids: list[str]) -> list[dict]:
    """Tracks in the order of ``ids``; unknown ids are skipped."""
    if not ids:
        return []
    rows = db.execute(f"SELECT {TRACK_COLUMNS} {TRACK_FROM} WHERE t.id IN ({marks(ids)})", ids).fetchall()
    found = {r["id"]: dict(r) for r in rows}
    return [found[i] for i in ids if i in found]


def artists_by_id(db: sqlite3.Connection, ids: list[str]) -> list[dict]:
    """Artists with their first tags, in the order of ``ids``."""
    if not ids:
        return []
    rows = db.execute(f"SELECT id, name, listeners FROM artists WHERE id IN ({marks(ids)})", ids).fetchall()
    found = {r["id"]: dict(r) | {"tags": artist_tags(db, r["id"])[:3]} for r in rows}
    return [found[i] for i in ids if i in found]


def artist_tags(db: sqlite3.Connection, artist_id: str) -> list[str]:
    """Tag names of an artist, most specific first."""
    rows = db.execute(f"""SELECT g.name FROM artist_tags at JOIN tags g ON g.id = at.tag_id
                          WHERE at.artist_id = ? ORDER BY {TAG_ORDER}""", (artist_id,))
    return [r["name"] for r in rows]


def similar_artist_ids(db: sqlite3.Connection, artist_id: str) -> list[str]:
    """Neighbours over ``similar_to`` in either direction, most listened first."""
    rows = db.execute("""SELECT s.id FROM (SELECT other_id AS id FROM similar_artists WHERE artist_id = ?
                                           UNION SELECT artist_id FROM similar_artists WHERE other_id = ?) s
                         JOIN artists a ON a.id = s.id ORDER BY a.listeners DESC, s.id""", (artist_id, artist_id))
    return [r["id"] for r in rows]


def tag_artist_ids(db: sqlite3.Connection, tag_id: str, limit: int) -> list[str]:
    """Most listened artists carrying a tag."""
    rows = db.execute("""SELECT a.id FROM artist_tags at JOIN artists a ON a.id = at.artist_id
                         WHERE at.tag_id = ? ORDER BY a.listeners DESC, a.id LIMIT ?""", (tag_id, limit))
    return [r["id"] for r in rows]


def artists_sharing_tags(db: sqlite3.Connection, artist_ids: list[str], exclude: set[str], limit: int) -> list[str]:
    """Artists with the most tags in common with ``artist_ids``, ties broken by listeners."""
    if not artist_ids:
        return []
    rows = db.execute(f"""
        SELECT b.artist_id AS id FROM artist_tags a JOIN artist_tags b ON b.tag_id = a.tag_id
        JOIN artists x ON x.id = b.artist_id
        WHERE a.artist_id IN ({marks(artist_ids)})
        GROUP BY b.artist_id ORDER BY count(*) DESC, max(x.listeners) DESC, b.artist_id LIMIT ?""",
        [*artist_ids, limit + len(exclude)])
    return [r["id"] for r in rows if r["id"] not in exclude][:limit]


def tags_by_id(db: sqlite3.Connection, ids: list[str]) -> list[dict]:
    """Tags in the order of ``ids``."""
    if not ids:
        return []
    found = {r["id"]: dict(r) for r in db.execute(f"SELECT id, name FROM tags WHERE id IN ({marks(ids)})", ids)}
    return [found[i] for i in ids if i in found]


def onboarding_tags(db: sqlite3.Connection, limit: int) -> list[dict]:
    """Tags carried by the most artists."""
    rows = db.execute("""SELECT g.id, g.name, count(*) AS artists FROM artist_tags at JOIN tags g ON g.id = at.tag_id
                         GROUP BY g.id ORDER BY artists DESC, g.name LIMIT ?""", (limit,))
    return [dict(r) for r in rows]


def artist_warm_tracks(db: sqlite3.Connection, artist_id: str, limit: int) -> list[str]:
    """An artist's listened tracks, most listeners first."""
    rows = db.execute("""SELECT id FROM tracks WHERE artist_id = ? AND is_cold = 0
                         ORDER BY listeners DESC, id LIMIT ?""", (artist_id, limit))
    return [r["id"] for r in rows]


def artist_top_tracks(db: sqlite3.Connection, artist_id: str, limit: int) -> list[dict]:
    """An artist's tracks, most listened first."""
    rows = db.execute(f"""SELECT {TRACK_COLUMNS} {TRACK_FROM} WHERE t.artist_id = ?
                          ORDER BY t.listeners DESC, t.id LIMIT ?""", (artist_id, limit))
    return [dict(r) for r in rows]


def _like(text: str) -> str:
    escaped = text.casefold().replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
    return f"%{escaped}%"


def search(db: sqlite3.Connection, query: str, limit: int) -> dict:
    """Substring search on artist names and on "track name + artist name"."""
    words = query.split()[:5]
    if not words:
        return {"artists": [], "tracks": []}
    artists = db.execute("""SELECT id FROM artists WHERE search LIKE ? ESCAPE '\\'
                            ORDER BY listeners DESC, id LIMIT 8""", (_like(" ".join(words)),))
    where = " AND ".join("t.search LIKE ? ESCAPE '\\'" for _ in words)
    tracks = db.execute(f"""SELECT {TRACK_COLUMNS} {TRACK_FROM} WHERE {where}
                            ORDER BY t.listeners DESC, t.id LIMIT ?""", [*map(_like, words), limit])
    return {"artists": artists_by_id(db, [r["id"] for r in artists]), "tracks": [dict(r) for r in tracks]}


def onboarding_artists(db: sqlite3.Connection, limit: int, per_tag: int = 3) -> list[dict]:
    """Popular artists, with at most ``per_tag`` sharing the same first tag, so the choice is varied."""
    chosen, used = [], {}
    for row in db.execute("SELECT id FROM artists ORDER BY listeners DESC, id LIMIT ?", (limit * 8,)).fetchall():
        tags = artist_tags(db, row["id"])
        key = tags[0] if tags else ""
        if used.get(key, 0) >= per_tag:
            continue
        used[key] = used.get(key, 0) + 1
        chosen.append(row["id"])
        if len(chosen) == limit:
            break
    return artists_by_id(db, chosen)


def history(db: sqlite3.Connection, lastfm_user: str, limit: int) -> list[dict]:
    """A Last.fm user's most played tracks."""
    rows = db.execute(f"""SELECT {TRACK_COLUMNS}, h.plays {TRACK_FROM} JOIN history h ON h.track_id = t.id
                          WHERE h.user_id = ? ORDER BY h.plays DESC, t.id LIMIT ?""", (lastfm_user, limit))
    return [dict(r) for r in rows]


def demo_users(db: sqlite3.Connection, limit: int) -> list[dict]:
    """Last.fm users with a medium-sized history, handy for the demo."""
    rows = db.execute("""SELECT user_id AS id, count(*) AS tracks FROM history GROUP BY user_id
                         HAVING count(*) BETWEEN 200 AND 3000 ORDER BY user_id LIMIT ?""", (limit,))
    return [dict(r) for r in rows]
