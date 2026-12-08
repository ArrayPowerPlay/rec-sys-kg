#!/usr/bin/env python3
"""Stage 8 - build the read-only catalog database used by the web backend.

Reads the full-data variant (``data/processed/lastfm1k_full/``: ``entities.tsv`` and the ``.kg``)
and the full interaction pairs, and writes ``data/serving/catalog.db`` (SQLite) with tracks,
artists, tags, similar-artist links and the listening history of the Last.fm users.

Interactions come from ``lastfm1k_full.inter`` when it exists, otherwise from the stage 3 parquet.
When a LightKG checkpoint is used, build the catalog from the same data folder it was trained on
(``--data-dir``), because the web joins vectors and catalog by token (``t_<id>``, ``user_<id>``).

Run from the repo root (stop the web server first)::

    uv run --project web/backend python scripts/08_build_catalog.py
"""

from __future__ import annotations

import argparse
import csv
import os
import sqlite3
import sys
from pathlib import Path

import duckdb

from common.config import FULL_NAME, INTERIM, PROCESSED, ROOT
from common.utils import log

SCHEMA = """
CREATE TABLE artists (id TEXT PRIMARY KEY, name TEXT NOT NULL, search TEXT NOT NULL, listeners INTEGER NOT NULL DEFAULT 0);
CREATE TABLE tracks (id TEXT PRIMARY KEY, name TEXT NOT NULL, artist_id TEXT NOT NULL, search TEXT NOT NULL,
                     listeners INTEGER NOT NULL DEFAULT 0, plays INTEGER NOT NULL DEFAULT 0, is_cold INTEGER NOT NULL);
CREATE TABLE tags (id TEXT PRIMARY KEY, name TEXT NOT NULL);
CREATE TABLE artist_tags (artist_id TEXT NOT NULL, tag_id TEXT NOT NULL, relation TEXT NOT NULL);
CREATE TABLE similar_artists (artist_id TEXT NOT NULL, other_id TEXT NOT NULL);
CREATE TABLE history (user_id TEXT NOT NULL, track_id TEXT NOT NULL, plays INTEGER NOT NULL, first_ts INTEGER NOT NULL);
"""

# Created after the bulk inserts, which is much faster than maintaining them row by row.
INDEXES = """
CREATE INDEX ix_tracks_artist ON tracks (artist_id, listeners DESC);
CREATE INDEX ix_tracks_popular ON tracks (listeners DESC);
CREATE INDEX ix_artists_popular ON artists (listeners DESC);
CREATE INDEX ix_artist_tags ON artist_tags (artist_id);
CREATE INDEX ix_artist_tags_tag ON artist_tags (tag_id);
CREATE INDEX ix_similar_a ON similar_artists (artist_id);
CREATE INDEX ix_similar_b ON similar_artists (other_id);
CREATE INDEX ix_history_user ON history (user_id, plays DESC);
"""


def read_tsv(path: Path):
    """Yield the rows of a tab-separated file written by stage 6, without the header."""
    with open(path, encoding="utf-8", newline="") as fh:
        reader = csv.reader(fh, delimiter="\t")
        next(reader)
        yield from reader


def pairs_query(data_dir: Path) -> str:
    """SQL returning (user_id, track_id token, plays, first_ts) for every full-data pair."""
    inter = data_dir / f"{FULL_NAME}.inter"
    if inter.exists():
        log(f"interactions: {inter}")
        return f"""SELECT "user_id:token", "item_id:token", CAST("rating:float" AS BIGINT),
                          CAST("timestamp:float" AS BIGINT)
                   FROM read_csv('{inter.as_posix()}', delim='\t', header=true)"""
    parquet = INTERIM / "stage3_full_inter.parquet"
    if not parquet.exists():
        sys.exit(f"No interactions found: neither {inter} nor {parquet}. Run stages 3 (and 7) first.")
    log(f"interactions: {parquet}")
    return f"SELECT user_id, 't_' || track_id, plays, first_ts FROM read_parquet('{parquet.as_posix()}')"


def build(data_dir: Path, out: Path) -> dict:
    """Write the catalog database to ``out`` and return row counts."""
    entities, kg = data_dir / "entities.tsv", data_dir / f"{FULL_NAME}.kg"
    if missing := [str(p) for p in (entities, kg) if not p.exists()]:
        sys.exit(f"Missing {missing}: run stage 6 first, or pass --data-dir.")
    pairs = pairs_query(data_dir)

    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp")
    tmp.unlink(missing_ok=True)
    db = sqlite3.connect(tmp)
    db.executescript(SCHEMA)

    artists, tracks, tags = {}, {}, {}
    for entity_id, kind, name, artist_name, _mbid in read_tsv(entities):
        if kind == "track":
            tracks[entity_id] = (name, artist_name)
        elif kind == "artist":
            artists[entity_id] = name
        elif kind == "tag":
            tags[entity_id] = name

    performed, artist_tags, similar = {}, [], []
    for head, relation, tail in read_tsv(kg):
        if relation == "performed_by":
            performed[head] = tail
        elif relation == "similar_to":
            similar.append((head, tail))
        elif relation.startswith("artist_tag"):
            artist_tags.append((head, tail, relation))

    db.executemany("INSERT INTO artists (id, name, search) VALUES (?, ?, ?)",
                   ((i, n, n.casefold()) for i, n in artists.items()))
    db.executemany("INSERT INTO tags VALUES (?, ?)", tags.items())
    db.executemany("INSERT INTO artist_tags VALUES (?, ?, ?)", artist_tags)
    db.executemany("INSERT INTO similar_artists VALUES (?, ?)", similar)
    # A track is "cold" until the history below shows that someone listened to it.
    db.executemany(
        "INSERT INTO tracks (id, name, artist_id, search, is_cold) VALUES (?, ?, ?, ?, 1)",
        ((t, name, performed[t], f"{name} {artist_name}".casefold())
         for t, (name, artist_name) in tracks.items() if t in performed))

    cursor = duckdb.connect().execute(pairs)
    while rows := cursor.fetchmany(100_000):
        db.executemany("INSERT INTO history VALUES (?, ?, ?, ?)", rows)
    db.executescript(INDEXES)

    unknown = db.execute("SELECT count(DISTINCT track_id) FROM history WHERE track_id NOT IN (SELECT id FROM tracks)").fetchone()[0]
    if unknown:
        sys.exit(f"{unknown} listened tracks are missing from the KG: the data folder and interactions do not match.")

    db.execute("""CREATE TEMP TABLE track_stats AS
                  SELECT track_id, count(*) AS listeners, sum(plays) AS plays FROM history GROUP BY track_id""")
    db.execute("CREATE UNIQUE INDEX temp.ix_stats ON track_stats (track_id)")
    db.execute("""UPDATE tracks SET listeners = s.listeners, plays = s.plays, is_cold = 0
                  FROM track_stats s WHERE s.track_id = tracks.id""")
    db.execute("""CREATE TEMP TABLE artist_stats AS
                  SELECT t.artist_id, count(DISTINCT h.user_id) AS listeners
                  FROM history h JOIN tracks t ON t.id = h.track_id GROUP BY t.artist_id""")
    db.execute("CREATE UNIQUE INDEX temp.ix_artist_stats ON artist_stats (artist_id)")
    db.execute("""UPDATE artists SET listeners = s.listeners FROM artist_stats s WHERE s.artist_id = artists.id""")
    db.commit()

    counts = {name: db.execute(f"SELECT count(*) FROM {name}").fetchone()[0]
              for name in ("tracks", "artists", "tags", "artist_tags", "similar_artists", "history")}
    counts["cold_tracks"] = db.execute("SELECT count(*) FROM tracks WHERE is_cold = 1").fetchone()[0]
    counts["users"] = db.execute("SELECT count(DISTINCT user_id) FROM history").fetchone()[0]
    db.close()
    os.replace(tmp, out)
    return counts


def main(argv: list[str] | None = None) -> int:
    """CLI entry point."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data-dir", type=Path, default=PROCESSED / FULL_NAME)
    parser.add_argument("--out", type=Path, default=ROOT / "data" / "serving" / "catalog.db")
    args = parser.parse_args(argv)
    counts = build(args.data_dir.resolve(), args.out.resolve())
    log(f"wrote {args.out}: " + ", ".join(f"{k}={v:,}" for k, v in counts.items()))
    return 0


if __name__ == "__main__":
    sys.exit(main())
