#!/usr/bin/env python3
"""Exploratory analysis of the raw Last.fm-1K data, to ground the preprocessing design.

Purpose
-------
Measure, on the real data, the quantities that the data-processing plan for
LightKG depends on but that were only assumed so far: MBID coverage, repeat
listening, ``play_count`` distribution and right-censoring, how many users
survive a *global* temporal split, catalog size / pair retention under
different K-core thresholds, cold-item share, and how many ``co_listened``
edges are feasible. Results are printed and saved to ``reports/eda_report.json``.

Notes
-----
* Reads ``data/raw/lastfm-dataset-1K`` (run ``scripts/download_dataset.py`` first).
* Name normalisation here is a lightweight approximation of plan step 2
  (lower-case, trim, strip ``.mp3``, MBID back-fill); it is good enough for
  sizing decisions, not for producing the final training files.
* Uses DuckDB, spilling to ``data/interim/`` so it fits in a few GB of RAM.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import duckdb

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw" / "lastfm-dataset-1K"
INTERIM = ROOT / "data" / "interim"
REPORT = ROOT / "reports" / "eda_report.json"
SESSION_GAP_S = 30 * 60
END_DATE = "2009-06-20"  # real data ends 2009-06-19; 2 stray rows are dated 2010/2013 (bad clocks)
R: dict = {}  # accumulated results, dumped to REPORT at the end


def connect() -> duckdb.DuckDBPyConnection:
    """Open a disk-backed DuckDB database with bounded memory."""
    INTERIM.mkdir(parents=True, exist_ok=True)
    db = INTERIM / "eda.duckdb"
    con = duckdb.connect(str(db))
    con.execute("SET memory_limit='4GB'; SET threads=8;")
    con.execute(f"SET temp_directory='{INTERIM / 'tmp'}'")
    return con


def q(con, sql: str) -> list[dict]:
    """Run a query and return rows as a list of dicts."""
    cur = con.execute(sql)
    cols = [d[0] for d in cur.description]
    return [dict(zip(cols, r)) for r in cur.fetchall()]


def one(con, sql: str) -> dict:
    """Run a query expected to return a single row."""
    return q(con, sql)[0]


def show(title: str, obj) -> None:
    """Print a titled result and store it in the report."""
    print(f"\n== {title}")
    if isinstance(obj, list):
        for row in obj:
            print("  ", row)
    else:
        print("  ", obj)
    R[title] = obj


def load(con) -> None:
    """Load the scrobbles TSV and build the cleaned, ID-unified ``scr`` table."""
    tsv = next(RAW.rglob("userid-timestamp-artid-artname-traid-traname.tsv"))
    con.execute(f"""
        CREATE TABLE raw AS SELECT * FROM read_csv('{tsv}', delim='\t', header=false,
            quote='', escape='', null_padding=true, ignore_errors=true, encoding='utf-8',
            columns={{'user_id':'VARCHAR','ts':'VARCHAR','artist_mbid':'VARCHAR',
                      'artist_name':'VARCHAR','track_mbid':'VARCHAR','track_name':'VARCHAR'}})
    """)
    show("raw_rows", one(con, "SELECT count(*) rows, count(DISTINCT user_id) users FROM raw"))
    # Light normalisation (approximation of plan step 2).
    con.execute(f"""
        CREATE TABLE norm AS SELECT user_id, try_cast(ts AS TIMESTAMP) ts,
            nullif(artist_mbid,'') artist_mbid, nullif(track_mbid,'') track_mbid,
            lower(trim(regexp_replace(artist_name,'\\s+',' ','g'))) a_norm,
            regexp_replace(lower(trim(regexp_replace(track_name,'\\s+',' ','g'))),'\\.mp3$','') t_norm
        FROM raw WHERE ts IS NOT NULL
    """)
    show("mbid_coverage_pct_rows", one(con, """
        SELECT round(100.*avg((artist_mbid IS NOT NULL)::int),2) artist_mbid,
               round(100.*avg((track_mbid IS NOT NULL)::int),2) track_mbid FROM norm"""))
    show("bad_or_out_of_range_ts_rows", one(con, f"""
        SELECT count(*) FILTER (WHERE ts IS NULL) null_ts,
               count(*) FILTER (WHERE ts >= TIMESTAMP '{END_DATE}') after_end,
               count(*) FILTER (WHERE ts < TIMESTAMP '2005-01-01') before_2005 FROM norm"""))
    # Back-fill MBIDs per normalised (artist, track) name, then build keys.
    con.execute("""
        CREATE TABLE tmap AS SELECT a_norm, t_norm, max(track_mbid) tm FROM norm GROUP BY 1,2;
        CREATE TABLE amap AS SELECT a_norm, max(artist_mbid) am FROM norm GROUP BY 1;
    """)
    con.execute(f"""
        CREATE TABLE scr AS
        SELECT n.user_id, n.ts, epoch(n.ts) AS t,
               coalesce(tm.tm, n.a_norm||'||'||n.t_norm) AS track,
               coalesce(am.am, n.a_norm) AS artist
        FROM norm n JOIN tmap tm USING (a_norm, t_norm) JOIN amap am USING (a_norm)
        WHERE n.ts IS NOT NULL AND n.ts < TIMESTAMP '{END_DATE}'
          AND n.a_norm NOT IN ('','[unknown]','unknown artist','unknown','various artists')
          AND NOT regexp_matches(n.t_norm, '^(untitled|track\\s*\\d+)$') AND n.t_norm <> ''
          AND NOT regexp_matches(n.t_norm, 'https?://|www\\.')
    """)
    show("after_basic_cleaning", one(con, """
        SELECT count(*) rows, count(DISTINCT user_id) users,
               count(DISTINCT track) tracks, count(DISTINCT artist) artists FROM scr"""))
    dup = one(con, """
        WITH x AS (SELECT t - lag(t) OVER (PARTITION BY user_id, track ORDER BY t) d FROM scr)
        SELECT count(*) FILTER (WHERE d < 30) rows_within_30s_of_same_track, count(*) total FROM x""")
    show("duplicate_scrobbles_<30s", dup)


def users_and_time(con) -> None:
    """Describe per-user activity windows and monthly volume."""
    show("scrobbles_per_user", one(con, """
        WITH c AS (SELECT user_id, count(*) n FROM scr GROUP BY 1)
        SELECT min(n) min, quantile_cont(n,0.1) p10, median(n) p50,
               quantile_cont(n,0.9) p90, max(n) max FROM c"""))
    show("user_active_span_days", one(con, """
        WITH s AS (SELECT user_id, (max(t)-min(t))/86400 d FROM scr GROUP BY 1)
        SELECT round(min(d),1) min, round(quantile_cont(d,0.1),1) p10, round(median(d),1) p50,
               round(quantile_cont(d,0.9),1) p90, round(max(d),1) max FROM s"""))
    show("scrobbles_by_year", q(con, "SELECT year(ts) AS yr, count(*) AS n_rows, count(DISTINCT user_id) users FROM scr GROUP BY 1 ORDER BY 1"))


def pairs(con) -> None:
    """Build (user, track) pairs; analyse repeat listening and play_count."""
    con.execute("""
        CREATE OR REPLACE TABLE pair AS SELECT user_id, track, any_value(artist) artist,
            min(t) first_t, max(t) last_t, count(*) plays FROM scr GROUP BY 1,2
    """)
    show("pairs_overview", one(con, """
        SELECT count(*) pairs, (SELECT count(*) FROM scr) scrobbles,
               round((SELECT count(*) FROM scr)::double/count(*),2) scrobbles_per_pair FROM pair"""))
    show("play_count_distribution_pct_of_pairs", one(con, """
        SELECT round(100.*avg((plays=1)::int),1) eq1, round(100.*avg((plays=2)::int),1) eq2,
               round(100.*avg((plays BETWEEN 3 AND 4)::int),1) p3_4,
               round(100.*avg((plays>=5)::int),1) ge5, round(100.*avg((plays>=2)::int),1) ge2 FROM pair"""))
    show("scrobbles_share_in_repeats_pct", one(con, """
        SELECT round(100.*sum(plays-1)/sum(plays),1) repeat_scrobbles_pct FROM pair"""))
    con.execute("""
        CREATE OR REPLACE TABLE split AS SELECT quantile_cont(first_t,0.8) t1, quantile_cont(first_t,0.9) t2 FROM pair
    """)
    show("split_points", one(con, "SELECT strftime(epoch_ms(CAST(t1*1000 AS BIGINT)), '%Y-%m-%d') AS t1, strftime(epoch_ms(CAST(t2*1000 AS BIGINT)), '%Y-%m-%d') AS t2 FROM split"))
    con.execute("""
        CREATE OR REPLACE TABLE pair2 AS SELECT p.*, CASE WHEN first_t < t1 THEN 'train'
            WHEN first_t < t2 THEN 'valid' ELSE 'test' END part
        FROM pair p, split
    """)
    show("pairs_per_part", q(con, "SELECT part, count(*) pairs, count(DISTINCT user_id) users FROM pair2 GROUP BY 1 ORDER BY 1"))
    show("user_retention_global_split", one(con, """
        WITH u AS (SELECT user_id, count(*) FILTER (WHERE part='train') tr,
                   count(*) FILTER (WHERE part='valid') va, count(*) FILTER (WHERE part='test') te
                   FROM pair2 GROUP BY 1)
        SELECT count(*) users, count(*) FILTER (WHERE tr>=20) train_ge20,
               count(*) FILTER (WHERE tr>=20 AND va>0 AND te>0) train_ge20_and_valid_and_test,
               count(*) FILTER (WHERE tr=0) no_train, count(*) FILTER (WHERE te=0) no_test FROM u"""))


def censoring(con) -> None:
    """Show how the play_count >= 2 label depends on the time left before a cut-off."""
    # Train: plays counted only before t1; bucket by time between first listen and t1.
    show("train_share_plays_ge2_by_time_before_t1", q(con, """
        WITH tr AS (
          SELECT p.user_id, p.track, p.first_t, t1
          FROM pair2 p, split WHERE part='train'),
        c AS (
          SELECT s.user_id, s.track, count(*) pc FROM scr s, split
          WHERE s.t < t1 GROUP BY 1,2)
        SELECT CASE WHEN (t1-first_t)/86400 < 7 THEN '1:<1w' WHEN (t1-first_t)/86400 < 30 THEN '2:1-4w'
               WHEN (t1-first_t)/86400 < 90 THEN '3:1-3m' ELSE '4:>3m' END bucket,
               count(*) pairs, round(100.*avg((c.pc>=2)::int),1) pct_ge2
        FROM tr JOIN c USING (user_id, track) GROUP BY 1 ORDER BY 1"""))
    show("test_share_plays_ge2_by_time_before_end", q(con, f"""
        SELECT CASE WHEN (epoch(TIMESTAMP '{END_DATE}')-first_t)/86400 < 7 THEN '1:<1w'
               WHEN (epoch(TIMESTAMP '{END_DATE}')-first_t)/86400 < 30 THEN '2:1-4w'
               WHEN (epoch(TIMESTAMP '{END_DATE}')-first_t)/86400 < 90 THEN '3:1-3m' ELSE '4:>3m' END bucket,
               count(*) pairs, round(100.*avg((plays>=2)::int),1) pct_ge2
        FROM pair2 WHERE part='test' GROUP BY 1 ORDER BY 1"""))


def kcore(con) -> None:
    """Run iterative K-core on train for several thresholds; report catalog and cold-item stats."""
    rows = []
    for thr in (1, 2):
        for tmin in (5, 10, 20):
            umin = 20
            # play_count must be counted before t1 for the threshold.
            con.execute(f"""
                CREATE OR REPLACE TABLE kc AS
                SELECT s.user_id, s.track, any_value(p.artist) artist FROM scr s JOIN pair2 p USING (user_id, track), split
                WHERE p.part='train' AND s.t < t1 GROUP BY 1,2 HAVING count(*) >= {thr}
            """)
            for _ in range(30):
                n0 = one(con, "SELECT count(*) n FROM kc")["n"]
                con.execute(f"""
                    CREATE OR REPLACE TABLE kc AS SELECT * FROM kc
                    WHERE user_id IN (SELECT user_id FROM kc GROUP BY 1 HAVING count(*)>={umin})
                      AND track IN (SELECT track FROM kc GROUP BY 1 HAVING count(DISTINCT user_id)>={tmin})""")
                if one(con, "SELECT count(*) n FROM kc")["n"] == n0:
                    break
            st = one(con, """SELECT count(*) pairs, count(DISTINCT user_id) users,
                    count(DISTINCT track) tracks, count(DISTINCT artist) artists FROM kc""")
            st["density_pct"] = round(100 * st["pairs"] / (st["users"] * st["tracks"]), 3) if st["tracks"] else None
            # Test/valid coverage against this catalog (positives defined with same thr in-window ignored here).
            ev = one(con, """
                WITH e AS (SELECT p.* FROM pair2 p WHERE part IN ('valid','test') AND user_id IN (SELECT user_id FROM kc))
                SELECT count(*) eval_pairs,
                       round(100.*avg((track IN (SELECT track FROM kc))::int),1) pct_track_in_catalog,
                       round(100.*avg((track NOT IN (SELECT track FROM kc) AND artist IN (SELECT artist FROM kc))::int),1) pct_cold_item_artist_known,
                       round(100.*avg((track NOT IN (SELECT track FROM kc) AND artist NOT IN (SELECT artist FROM kc))::int),1) pct_cold_artist
                FROM e""")
            rows.append({"play_thr": thr, "track_min_users": tmin, **st, **ev})
    show("kcore_grid_(user_min=20)", rows)


def artist_level(con) -> None:
    """Size of an artist-level alternative (user-artist graph)."""
    show("artist_level_alt", q(con, """
        WITH ua AS (SELECT user_id, artist, count(*) pl FROM scr GROUP BY 1,2)
        SELECT m min_users, count(*) artists FROM (SELECT artist, count(DISTINCT user_id) u FROM ua GROUP BY 1),
               (VALUES (1),(5),(10),(20),(50)) v(m) WHERE u>=m GROUP BY 1 ORDER BY 1"""))


def colistened(con) -> None:
    """Estimate how many co_listened edges survive the plan's thresholds (train-only sessions)."""
    con.execute(f"""
        CREATE OR REPLACE TABLE kc AS
        SELECT s.user_id, s.track FROM scr s JOIN pair2 p USING (user_id, track), split
        WHERE p.part='train' AND s.t < t1 GROUP BY 1,2 HAVING count(*) >= 2
    """)
    for _ in range(30):
        n0 = one(con, "SELECT count(*) n FROM kc")["n"]
        con.execute("""CREATE OR REPLACE TABLE kc AS SELECT * FROM kc
            WHERE user_id IN (SELECT user_id FROM kc GROUP BY 1 HAVING count(*)>=20)
              AND track IN (SELECT track FROM kc GROUP BY 1 HAVING count(DISTINCT user_id)>=10)""")
        if one(con, "SELECT count(*) n FROM kc")["n"] == n0:
            break
    con.execute(f"""
        CREATE OR REPLACE TABLE cat AS SELECT DISTINCT track FROM kc;
        CREATE OR REPLACE TABLE adj AS
        SELECT track a, nxt b FROM (
            SELECT track, lead(track) OVER w nxt, lead(t) OVER w - t gap, t
            FROM scr WINDOW w AS (PARTITION BY user_id ORDER BY t))
        , split WHERE gap <= {SESSION_GAP_S} AND track <> nxt AND t < t1
          AND track IN (SELECT track FROM cat) AND nxt IN (SELECT track FROM cat)
    """)
    show("co_listened_feasibility_(thr2,tmin10)", one(con, """
        WITH e AS (SELECT least(a,b) x, greatest(a,b) y, count(*) c FROM adj GROUP BY 1,2),
        k AS (SELECT * FROM e WHERE c>=3)
        SELECT (SELECT count(*) FROM cat) catalog_tracks, (SELECT count(*) FROM e) pairs_any,
               (SELECT count(*) FROM k) pairs_ge3,
               (SELECT count(DISTINCT x) FROM (SELECT x FROM k UNION ALL SELECT y FROM k)) tracks_with_edge"""))


def main() -> int:
    """Run all analyses in order and write the JSON report."""
    if not RAW.exists():
        sys.exit("Raw data missing: run scripts/download_dataset.py first.")
    con = connect()
    has_scr = con.execute("SELECT count(*) FROM information_schema.tables WHERE table_name='scr'").fetchone()[0]
    steps = (users_and_time,) if has_scr else (load, users_and_time)  # reuse cached scr table
    for step in (*steps, pairs, censoring, kcore, artist_level, colistened):
        print(f"\n##### {step.__name__}")
        step(con)
    REPORT.parent.mkdir(exist_ok=True)
    REPORT.write_text(json.dumps(R, indent=2, default=str, ensure_ascii=False))
    print(f"\nSaved {REPORT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
