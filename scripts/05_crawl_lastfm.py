#!/usr/bin/env python3
"""Stage 5 - crawl Last.fm tags and similar artists for the stage-4 list (resumable, cached).

Purpose
-------
Implements D6, D17, D20, D25, D30. For every artist: ``artist.getTopTags`` and ``artist.getSimilar``.
Track tags (``track.getTopTags``) are **not** crawled by default any more (D30: the KG has no track-tag
relations, tracks and cold items get their information through their artist); the ``track_tags`` kind is
kept only for experiments and must be requested with ``--kinds``. Nothing else is crawled (no MusicBrainz,
no albums, D20).

* The API key comes from the environment variable ``LASTFM_API_KEY``, or from a git-ignored ``.env``
  file at the repo root (loaded with python-dotenv; never stored in the repo).
* Every answer (including "not found") is cached in SQLite (``data/crawl/lastfm_cache.sqlite``);
  re-running only fetches what is missing, so it is safe to stop (Ctrl-C) and continue later.
* Lookup uses the MBID when the entity has one, and falls back to the display name when the MBID is
  unknown to Last.fm.
* Requests are throttled to ``--rps`` calls per second in total (Last.fm allows about 5/s).

Cache table ``cache(kind, key, status, payload, fetched_at)``: ``kind`` is ``artist_tags`` /
``artist_similar`` / ``track_tags``, ``key`` is the artist_id / track_id of stage 1, ``status`` is
``ok`` (non-empty answer), ``empty`` (item known, nothing to report) or ``not_found``, ``payload`` is JSON (tags: ``[[name, count], ...]``; similar:
``[[name, mbid, match], ...]``).
"""

from __future__ import annotations

import argparse
import json
import os
import sqlite3
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor

from pathlib import Path

from dotenv import load_dotenv

from common.config import CRAWL_CACHE, INTERIM
from common.utils import connect, log

API_URL = "https://ws.audioscrobbler.com/2.0/"
FATAL_CODES = {2, 3, 4, 5, 9, 10, 13, 26}  # bad key / method: retrying cannot help
NOT_FOUND_CODES = {6, 7}
KINDS = ("artist_tags", "artist_similar", "track_tags")
DEFAULT_KINDS = ("artist_tags", "artist_similar")  # D30: track tags are not used by the KG, so not crawled


class FatalApiError(RuntimeError):
    """Raised when Last.fm rejects the request in a way retrying cannot fix (e.g. invalid API key)."""


class RateLimiter:
    """Thread-safe limiter: lets at most ``rps`` calls per second start, across all threads."""

    def __init__(self, rps: float) -> None:
        """Create a limiter spacing calls ``1/rps`` seconds apart."""
        self.interval = 1.0 / rps
        self.next_at = 0.0
        self.lock = threading.Lock()

    def wait(self) -> None:
        """Block until the caller may start its next request."""
        with self.lock:
            now = time.monotonic()
            start = max(now, self.next_at)
            self.next_at = start + self.interval
        if start > now:
            time.sleep(start - now)


class LastfmClient:
    """Minimal Last.fm API client: throttled GET with retries, returning parsed JSON or ``None`` if not found."""

    def __init__(self, api_key: str, rps: float, base_url: str = API_URL, user_agent: str = "rec-sys-kg/0.1") -> None:
        """Store credentials and create the shared rate limiter."""
        self.key, self.base_url, self.ua = api_key, base_url, user_agent
        self.limiter = RateLimiter(rps)

    def get(self, method: str, retries: int = 6, **params) -> dict | None:
        """Call ``method`` and return the JSON body, or ``None`` when Last.fm says the item does not exist.

        Retries network errors and temporary API errors (codes 8, 11, 16, 29, HTTP 5xx) with growing
        waits; raises ``FatalApiError`` for key problems and ``RuntimeError`` if all retries fail.
        """
        q = urllib.parse.urlencode({"method": method, "api_key": self.key, "format": "json", **params})
        for attempt in range(1, retries + 1):
            self.limiter.wait()
            try:
                req = urllib.request.Request(f"{self.base_url}?{q}", headers={"User-Agent": self.ua})
                with urllib.request.urlopen(req, timeout=30) as resp:
                    body = json.loads(resp.read().decode("utf-8", "replace"))
            except urllib.error.HTTPError as exc:
                try:
                    body = json.loads(exc.read().decode("utf-8", "replace"))
                except ValueError:
                    body = {}
                if not isinstance(body, dict) or "error" not in body:
                    # Last.fm answers an unknown MBID with HTTP 400 and an empty ``{}`` body. Treating that
                    # as a valid answer cached "no tags" for ~99.98% of tracks, so map it to an error code:
                    # 429/5xx are temporary (retry), any other 4xx means "no such item".
                    body = {"error": 16 if exc.code == 429 or exc.code >= 500 else 6, "message": f"HTTP {exc.code}"}
            except (urllib.error.URLError, TimeoutError, ConnectionError, ValueError) as exc:
                body = {"error": 16, "message": repr(exc)}
            code = body.get("error")
            if code is None:
                return body
            if code in NOT_FOUND_CODES:
                return None
            if code in FATAL_CODES:
                raise FatalApiError(f"Last.fm error {code}: {body.get('message')}")
            time.sleep(min(60, (60 if code == 29 else 2) * attempt))
        raise RuntimeError(f"gave up on {method} {params} after {retries} tries")


def _as_list(x) -> list:
    """Last.fm returns a dict for a single element and a list otherwise; always give a list."""
    return [] if not x else (x if isinstance(x, list) else [x])


def parse_tags(body: dict) -> list:
    """Extract ``[[tag, count], ...]`` from a getTopTags response."""
    return [[t["name"], int(t.get("count") or 0)] for t in _as_list(body.get("toptags", {}).get("tag"))]


def parse_similar(body: dict) -> list:
    """Extract ``[[name, mbid, match], ...]`` from an artist.getSimilar response."""
    return [[a["name"], a.get("mbid") or "", float(a.get("match") or 0)]
            for a in _as_list(body.get("similarartists", {}).get("artist"))]


def fetch(client: LastfmClient, kind: str, row: dict, similar_limit: int) -> tuple[str, str, int]:
    """Fetch one item and return ``(status, payload_json, api_calls)``; MBID first, then name fallback.

    ``status`` is ``ok`` (non-empty answer), ``empty`` (Last.fm knows the item but has no tags/neighbours
    for it) or ``not_found``. An empty answer from the MBID lookup does not stop the search: the name
    lookup is tried too, because the MBID of a recording is often not the one Last.fm attached tags to.
    """
    if kind.startswith("artist"):
        method = "artist.getTopTags" if kind == "artist_tags" else "artist.getSimilar"
        attempts = ([{"mbid": row["artist_mbid"]}] if row["artist_mbid"] else []) + [
            {"artist": row["artist_name"], "autocorrect": 1}]
    else:
        method = "track.getTopTags"
        attempts = ([{"mbid": row["track_mbid"]}] if row["track_mbid"] else []) + [
            {"artist": row["artist_name"], "track": row["track_name"], "autocorrect": 1}]
    extra = {"limit": similar_limit} if kind == "artist_similar" else {}
    calls, known = 0, False
    for params in attempts:
        calls += 1
        body = client.get(method, **params, **extra)
        if body is not None:
            parsed = parse_similar(body) if kind == "artist_similar" else parse_tags(body)
            if parsed:
                return "ok", json.dumps(parsed, ensure_ascii=False), calls
            known = True
    return ("empty" if known else "not_found"), "[]", calls


def log_stats(stats: dict) -> None:
    """Log, for every kind crawled so far in this run: items done, API calls, and how many have data.

    ``with data`` is the number (and share) of items whose answer was non-empty, ``empty`` those Last.fm
    knows but has nothing for, ``not_found`` those it does not know at all. ``calls/item`` above 1 means
    the name fallback was used.
    """
    for kind, st in stats.items():
        if st["items"]:
            n = st["items"]
            log(f"    {kind}: {n:,} items, {st['calls']:,} API calls ({st['calls'] / n:.2f}/item); "
                f"with data {st['ok']:,} ({st['ok'] / n:.1%}), empty {st['empty']:,}, not_found {st['not_found']:,}")


def open_cache(path: Path = CRAWL_CACHE) -> sqlite3.Connection:
    """Open (and create if needed) the SQLite cache at ``path``."""
    path.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(path)
    db.execute("""CREATE TABLE IF NOT EXISTS cache(kind TEXT NOT NULL, key INTEGER NOT NULL, status TEXT NOT NULL,
                  payload TEXT NOT NULL, fetched_at INTEGER NOT NULL, PRIMARY KEY(kind, key))""")
    return db


def pending_tasks(db: sqlite3.Connection, kinds: tuple[str, ...]) -> list[tuple[str, dict]]:
    """List ``(kind, row)`` still missing from the cache: artists first, then tracks by priority."""
    con = connect("stage5.duckdb")

    def rows(name: str, order: str) -> list[dict]:
        """Read one stage-4 parquet file as a list of dicts, in crawl order."""
        cur = con.execute(f"SELECT * FROM read_parquet('{INTERIM / name}') ORDER BY {order}")
        cols = [d[0] for d in cur.description]
        return [dict(zip(cols, r)) for r in cur.fetchall()]

    tracks = rows("stage4_crawl_tracks.parquet", "priority, track_id")
    artists = rows("stage4_crawl_artists.parquet", "priority, artist_id")
    done = {(k, i) for k, i in db.execute("SELECT kind, key FROM cache")}
    todo = []
    for kind in ("artist_tags", "artist_similar"):
        if kind in kinds:
            todo += [(kind, a) for a in artists if (kind, a["artist_id"]) not in done]
    if "track_tags" in kinds:
        todo += [("track_tags", t) for t in tracks if ("track_tags", t["track_id"]) not in done]
    return todo


def main(argv: list[str] | None = None) -> int:
    """CLI entry point: crawl everything still missing from the cache."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--rps", type=float, default=4.5, help="max calls per second in total (Last.fm allows ~5)")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--kinds", nargs="+", choices=KINDS, default=list(DEFAULT_KINDS),
                    help="what to crawl; default is the artist kinds only (D30: no track tags)")
    ap.add_argument("--limit", type=int, default=0, help="stop after this many calls (0 = all); for testing")
    ap.add_argument("--similar-limit", type=int, default=50, help="candidates requested from artist.getSimilar")
    ap.add_argument("--refetch-empty", action="store_true",
                    help="delete old cache rows with status 'ok' and an empty payload (written by the MBID bug "
                         "fixed in this version) so they are crawled again; safe to repeat after an interruption")
    ap.add_argument("--dry-run", action="store_true", help="only show what is left to crawl; needs no API key")
    ap.add_argument("--cache", type=Path, default=CRAWL_CACHE, help="SQLite cache file")
    ap.add_argument("--base-url", default=API_URL, help=argparse.SUPPRESS)
    args = ap.parse_args(argv)
    for f in ("stage4_crawl_tracks", "stage4_crawl_artists"):
        if not (INTERIM / f"{f}.parquet").exists():
            sys.exit("Run stage 4 first (scripts/04_crawl_list.py).")
    db = open_cache(args.cache)
    if args.refetch_empty:
        marks = ",".join("?" * len(args.kinds))
        purged = db.execute(f"DELETE FROM cache WHERE status = 'ok' AND payload = '[]' AND kind IN ({marks})", args.kinds).rowcount
        db.commit()
        log(f"--refetch-empty: removed {purged:,} old empty rows from the cache ({', '.join(args.kinds)})")
    todo = pending_tasks(db, tuple(args.kinds))
    by_kind = {k: sum(1 for t in todo if t[0] == k) for k in KINDS}
    log(f"left to crawl: {by_kind} = {len(todo):,} calls ~ {len(todo) / args.rps / 3600:.1f} h at {args.rps}/s")
    if args.dry_run or not todo:
        return 0
    load_dotenv()  # picks up LASTFM_API_KEY / LASTFM_USER_AGENT from .env; real env vars win
    key = os.environ.get("LASTFM_API_KEY")
    if not key:
        sys.exit("Set your key first:  export LASTFM_API_KEY=xxxxxxxx   (https://www.last.fm/api/account/create)")
    if args.limit:
        todo = todo[: args.limit]
    client = LastfmClient(key, args.rps, args.base_url, os.environ.get("LASTFM_USER_AGENT", "rec-sys-kg/0.1"))
    done = failed = 0
    # per-kind progress: items finished, API calls spent, and how the items ended up
    stats = {k: {"items": 0, "calls": 0, "ok": 0, "empty": 0, "not_found": 0} for k in KINDS}
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        try:
            for start in range(0, len(todo), 400):
                chunk = todo[start:start + 400]
                futs = [pool.submit(fetch, client, k, r, args.similar_limit) for k, r in chunk]
                for (kind, row), fut in zip(chunk, futs):
                    try:
                        status, payload, calls = fut.result()
                    except FatalApiError as exc:
                        db.commit()
                        sys.exit(f"Stopped: {exc}")
                    except RuntimeError as exc:  # keep going, retry next run
                        failed += 1
                        log(f"  skipped: {exc}")
                        continue
                    ident = row["artist_id"] if kind.startswith("artist") else row["track_id"]
                    db.execute("INSERT OR REPLACE INTO cache VALUES (?,?,?,?,?)", (kind, ident, status, payload, int(time.time())))
                    done += 1
                    st = stats[kind]
                    st["items"] += 1
                    st["calls"] += calls
                    st[status] += 1
                db.commit()
                rate = done / max(1e-9, time.time() - t0)
                log(f"  {done + failed:,}/{len(todo):,} done ({rate:.1f}/s), {failed} failed; ~{(len(todo) - done - failed) / max(rate, 1e-9) / 3600:.1f} h left")
                log_stats(stats)
        except KeyboardInterrupt:
            pool.shutdown(wait=False, cancel_futures=True)
            log("interrupted; progress saved, run again to continue")
        finally:
            db.commit()
    log(f"finished this run: {done:,} fetched, {failed} failed (re-run to retry failed ones)")
    return 0 if not failed else 2


if __name__ == "__main__":
    sys.exit(main())
