#!/usr/bin/env python3
"""Stage 1 - read the raw scrobbles, clean them and give every track / artist one stable ID.

Purpose
-------
Implements DECISION_LOG D1, D15, D22 and spec C1:

1. read the 6-column TSV, drop rows with a bad timestamp or outside [2005-01-01, 2009-06-20) (D1);
2. normalise names (``text_norm``) and drop junk rows (unknown / various artists, ``track 01``,
   ``untitled``, URLs, empty names);
3. resolve IDs: prefer the MusicBrainz ID; rows without one are assigned by normalised name to
   the most common MBID of that name when it covers >= 80% of that name's MBID rows, otherwise
   they keep a name-based ID. A name with several MBIDs collapses to the dominant one when it
   covers >= 80%;
4. write the cleaned scrobbles, the track / artist tables, the raw -> id mapping table and a merge
   report, plus a CSV of merge groups for manual review (50 largest + 200 random).

Outputs (``data/interim``): ``stage1_scrobbles.parquet`` ``stage1_tracks.parquet``
``stage1_artists.parquet`` ``stage1_raw_map.parquet``; (``reports``): ``stage1_clean.json``,
``stage1_merge_review.csv``.
"""
from __future__ import annotations

import argparse
import csv
import sys

import pandas as pd

from common.config import (END_DATE, INTERIM, MBID_DOMINANCE, REPORTS, SCROBBLES_TSV,
                     START_DATE)
from common.text_norm import junk_reason, normalize_artist, normalize_track
from common.utils import connect, log, one, save_report


def load_raw(con) -> dict:
    """Load the TSV into table ``raw_clean`` (valid timestamps only) and return row counts."""
    log(f"reading {SCROBBLES_TSV.name} ...")
    con.execute("DROP TABLE IF EXISTS raw_all")
    con.execute("DROP TABLE IF EXISTS raw_clean")
    con.execute(f"""
        CREATE TABLE raw_all AS
        SELECT user_id, try_cast(replace(ts, 'Z', '') AS TIMESTAMP) AS tss,
               coalesce(artist_mbid, '') AS artist_mbid, coalesce(artist_name, '') AS artist_name,
               coalesce(track_mbid, '') AS track_mbid, coalesce(track_name, '') AS track_name
        FROM read_csv('{SCROBBLES_TSV}', delim='\t', header=false, quote='', escape='',
                      null_padding=true, ignore_errors=true, encoding='utf-8',
                      columns={{'user_id':'VARCHAR','ts':'VARCHAR','artist_mbid':'VARCHAR',
                                'artist_name':'VARCHAR','track_mbid':'VARCHAR','track_name':'VARCHAR'}})""")
    con.execute(f"""
        CREATE TABLE raw_clean AS
        SELECT user_id, CAST(epoch(tss) AS BIGINT) AS t, artist_mbid, artist_name, track_mbid, track_name
        FROM raw_all WHERE tss >= TIMESTAMP '{START_DATE}' AND tss < TIMESTAMP '{END_DATE}'""")
    total = one(con, "SELECT count(*) AS n FROM raw_all")["n"]
    con.execute("DROP TABLE raw_all")
    kept = one(con, "SELECT count(*) AS rows, count(DISTINCT user_id) AS users FROM raw_clean")
    return {"raw_lines_read": total, "rows_in_time_window": kept["rows"], "users": kept["users"]}


def register_norms(con) -> None:
    """Normalise every distinct artist / track name once (in Python) and expose them as SQL tables."""
    log("normalising distinct names ...")
    names = [r[0] for r in con.execute("SELECT DISTINCT artist_name FROM raw_clean").fetchall()]
    an = pd.DataFrame({"artist_name": names})
    an["a_norm"] = [normalize_artist(x) for x in names]
    an["a_bad"] = [junk_reason(x, "ok") for x in an["a_norm"]]
    con.register("an_df", an)
    con.execute("CREATE OR REPLACE TABLE an AS SELECT * FROM an_df")
    names = [r[0] for r in con.execute("SELECT DISTINCT track_name FROM raw_clean").fetchall()]
    tn = pd.DataFrame({"track_name": names})
    tn["t_norm"] = [normalize_track(x) for x in names]
    tn["t_bad"] = [junk_reason("ok", x) for x in tn["t_norm"]]
    con.register("tn_df", tn)
    con.execute("CREATE OR REPLACE TABLE tn AS SELECT * FROM tn_df")
    log(f"  {len(an):,} distinct artist names, {len(tn):,} distinct track names")


def resolve_ids(con) -> dict:
    """Build ``combo`` (one row per distinct raw 4-tuple) with its final artist / track key and ID."""
    log("resolving artist / track IDs ...")
    d = MBID_DOMINANCE
    con.execute("""
        CREATE OR REPLACE TABLE combo AS
        SELECT r.artist_mbid, r.artist_name, r.track_mbid, r.track_name, r.n,
               an.a_norm, tn.t_norm, coalesce(an.a_bad, tn.t_bad) AS bad
        FROM (SELECT artist_mbid, artist_name, track_mbid, track_name, count(*) AS n
              FROM raw_clean GROUP BY ALL) r
        JOIN an USING (artist_name) JOIN tn USING (track_name)""")
    # ---- artists: dominant MBID per normalised name
    con.execute(f"""
        CREATE OR REPLACE TABLE a_dom AS
        SELECT a_norm, artist_mbid AS top_mbid, n / total AS share FROM (
            SELECT a_norm, artist_mbid, n, row_number() OVER (PARTITION BY a_norm ORDER BY n DESC, artist_mbid) AS rn,
                   sum(n) OVER (PARTITION BY a_norm) AS total
            FROM (SELECT a_norm, artist_mbid, sum(n) AS n FROM combo WHERE bad IS NULL AND artist_mbid <> ''
                  GROUP BY 1, 2)) WHERE rn = 1""")
    con.execute(f"""
        CREATE OR REPLACE TABLE combo2 AS
        SELECT c.*, CASE WHEN d.share >= {d} THEN d.top_mbid
                         WHEN c.artist_mbid <> '' THEN c.artist_mbid
                         ELSE 'n:' || c.a_norm END AS artist_key
        FROM combo c LEFT JOIN a_dom d USING (a_norm) WHERE c.bad IS NULL""")
    # ---- tracks: dominant MBID per (artist, normalised title)
    con.execute(f"""
        CREATE OR REPLACE TABLE t_dom AS
        SELECT artist_key, t_norm, track_mbid AS top_mbid, n / total AS share FROM (
            SELECT artist_key, t_norm, track_mbid, n,
                   row_number() OVER (PARTITION BY artist_key, t_norm ORDER BY n DESC, track_mbid) AS rn,
                   sum(n) OVER (PARTITION BY artist_key, t_norm) AS total
            FROM (SELECT artist_key, t_norm, track_mbid, sum(n) AS n FROM combo2 WHERE track_mbid <> ''
                  GROUP BY 1, 2, 3)) WHERE rn = 1""")
    con.execute(f"""
        CREATE OR REPLACE TABLE combo3 AS
        SELECT c.*, CASE WHEN d.share >= {d} THEN d.top_mbid
                         WHEN c.track_mbid <> '' THEN c.track_mbid
                         ELSE 't:' || c.artist_key || '|' || c.t_norm END AS track_key
        FROM combo2 c LEFT JOIN t_dom d USING (artist_key, t_norm)""")
    # ---- one primary artist per track (needed by the KG: performed_by)
    con.execute("""
        CREATE OR REPLACE TABLE t_art AS
        SELECT track_key, artist_key FROM (
            SELECT track_key, artist_key, row_number() OVER (PARTITION BY track_key ORDER BY sum(n) DESC, artist_key) AS rn
            FROM combo3 GROUP BY track_key, artist_key) WHERE rn = 1""")
    con.execute("""
        CREATE OR REPLACE TABLE tracks AS
        WITH k AS (SELECT c.track_key, t.artist_key, sum(n) AS n_scrobbles,
                          arg_max(track_name, n) AS name, arg_max(t_norm, n) AS name_norm
                   FROM combo3 c JOIN t_art t ON c.track_key = t.track_key AND c.artist_key = t.artist_key
                   GROUP BY c.track_key, t.artist_key)
        SELECT CAST(row_number() OVER (ORDER BY track_key) AS INTEGER) - 1 AS track_id, * FROM k""")
    con.execute("""
        CREATE OR REPLACE TABLE artists AS
        WITH k AS (SELECT artist_key, sum(n) AS n_scrobbles, arg_max(artist_name, n) AS name,
                          arg_max(a_norm, n) AS name_norm
                   FROM combo3 WHERE artist_key IN (SELECT artist_key FROM tracks) GROUP BY 1)
        SELECT CAST(row_number() OVER (ORDER BY artist_key) AS INTEGER) - 1 AS artist_id, * FROM k""")
    con.execute("""
        CREATE OR REPLACE TABLE tracks AS
        SELECT track_id, track_key, CASE WHEN track_key LIKE 't:%' THEN NULL ELSE track_key END AS track_mbid,
               a.artist_id, t.name, t.name_norm, t.n_scrobbles
        FROM tracks t JOIN artists a USING (artist_key)""")
    con.execute("""
        CREATE OR REPLACE TABLE artists AS
        SELECT artist_id, artist_key, CASE WHEN artist_key LIKE 'n:%' THEN NULL ELSE artist_key END AS artist_mbid,
               name, name_norm, n_scrobbles FROM artists""")
    return {}


def write_outputs(con) -> None:
    """Write the cleaned scrobbles, the ID tables and the raw -> id mapping as parquet files."""
    log("writing parquet outputs ...")
    con.execute("""
        CREATE OR REPLACE TABLE raw_map AS
        SELECT c.artist_mbid, c.artist_name, c.track_mbid, c.track_name, c.n AS n_rows,
               c.a_norm, c.t_norm, c.bad AS dropped_reason, t.track_id, t.artist_id
        FROM combo c LEFT JOIN combo3 k USING (artist_mbid, artist_name, track_mbid, track_name)
        LEFT JOIN tracks t ON t.track_key = k.track_key""")
    con.execute(f"COPY raw_map TO '{INTERIM / 'stage1_raw_map.parquet'}' (FORMAT parquet)")
    con.execute(f"COPY tracks TO '{INTERIM / 'stage1_tracks.parquet'}' (FORMAT parquet)")
    con.execute(f"COPY artists TO '{INTERIM / 'stage1_artists.parquet'}' (FORMAT parquet)")
    con.execute(f"""
        COPY (SELECT r.user_id, r.t, m.track_id, m.artist_id FROM raw_clean r
              JOIN raw_map m USING (artist_mbid, artist_name, track_mbid, track_name)
              WHERE m.track_id IS NOT NULL ORDER BY r.user_id, r.t)
        TO '{INTERIM / 'stage1_scrobbles.parquet'}' (FORMAT parquet)""")


def report(con, counts: dict) -> None:
    """Write the merge statistics and the manual-review CSV (50 largest + 200 random merge groups)."""
    log("writing reports ...")
    out = dict(counts)
    out["dropped_rows_by_reason"] = dict(con.execute(
        "SELECT bad, sum(n) FROM combo WHERE bad IS NOT NULL GROUP BY 1").fetchall())
    out["scrobbles_kept"] = one(con, "SELECT sum(n_rows) AS n FROM raw_map WHERE track_id IS NOT NULL")["n"]
    out["distinct_raw_track_name_pairs"] = one(con, "SELECT count(DISTINCT (artist_name, track_name)) AS n FROM combo WHERE bad IS NULL")["n"]
    out["tracks_final"] = one(con, "SELECT count(*) AS n FROM tracks")["n"]
    out["artists_final"] = one(con, "SELECT count(*) AS n FROM artists")["n"]
    out["tracks_mbid_based_pct"] = round(100 * one(con, "SELECT avg((track_mbid IS NOT NULL)::int) AS x FROM tracks")["x"], 2)
    out["artists_mbid_based_pct"] = round(100 * one(con, "SELECT avg((artist_mbid IS NOT NULL)::int) AS x FROM artists")["x"], 2)
    out["rows_with_name_backfilled_track_mbid_pct"] = round(100 * one(con, """
        SELECT sum(n_rows) FILTER (WHERE m.track_mbid = '' AND tr.track_mbid IS NOT NULL) / sum(n_rows) AS x
        FROM raw_map m JOIN tracks tr USING (track_id)""")["x"], 2)
    out["tracks_merged_from_several_raw_variants"] = one(con, """
        SELECT count(*) AS n FROM (SELECT track_id FROM raw_map WHERE track_id IS NOT NULL
        GROUP BY 1 HAVING count(DISTINCT (artist_name, track_name)) > 1)""")["n"]
    save_report("stage1_clean", out)
    groups = con.execute("""
        WITH v AS (SELECT track_id, count(DISTINCT (artist_name, track_name)) AS variants,
                          string_agg(DISTINCT artist_name || ' - ' || track_name, '  ||  ') AS examples
                   FROM raw_map WHERE track_id IS NOT NULL GROUP BY 1 HAVING count(DISTINCT (artist_name, track_name)) > 1),
        big AS (SELECT 'largest' AS kind, * FROM v ORDER BY variants DESC LIMIT 50),
        rnd AS (SELECT 'random' AS kind, * FROM v WHERE track_id NOT IN (SELECT track_id FROM big)
                ORDER BY hash(track_id) LIMIT 200)
        SELECT kind, track_id, variants, left(examples, 600) FROM big UNION ALL SELECT * FROM rnd""").fetchall()
    REPORTS.mkdir(exist_ok=True)
    # Explicit UTF-8 is required on Windows: cp1252 cannot encode some artist / track names.
    with open(REPORTS / "stage1_merge_review.csv", "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.writer(fh)
        w.writerow(["kind", "track_id", "variants", "raw_names_merged_into_this_track"])
        w.writerows(groups)
    log(f"done: {out['tracks_final']:,} tracks, {out['artists_final']:,} artists, "
        f"{out['scrobbles_kept']:,} scrobbles kept")


def main(argv: list[str] | None = None) -> int:
    """CLI entry point: run stage 1 end to end (takes a few minutes)."""
    argparse.ArgumentParser(description=__doc__.splitlines()[0]).parse_args(argv)
    if not SCROBBLES_TSV.exists():
        sys.exit("Raw data missing: run `uv run python scripts/download_dataset.py` first.")
    con = connect("stage1.duckdb")
    counts = load_raw(con)
    register_norms(con)
    resolve_ids(con)
    write_outputs(con)
    report(con, counts)
    return 0


if __name__ == "__main__":
    sys.exit(main())
