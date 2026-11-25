#!/usr/bin/env python3
"""Stage 4 - decide exactly which tracks and artists to crawl (after filtering, never before).

Purpose
-------
Implements D6, D12, D25, D26. The crawl list is the union of three track sets:

* **T**  the eval catalog (K-core on train, stage 3);
* **F**  the full catalog (K-core on all pairs, stage 3), needed for the final model (D24);
* **C**  cold items (D12): tracks outside T whose artist is in T and that >= 2 distinct evaluation
  users first heard after t1 (valid/test), so they can get KG edges and be recommended (D26).

* **CF** cold items of the full variant (D36): tracks outside F whose artist is in F and that >= 2
  distinct full-variant users first heard after t1 - the same rule and about the same size as C, so the
  deployed model (trained on the full variant) sees the cold-item setup that was evaluated. On by default
  (``--no-include-full-cold`` turns it off); CF needs no extra API calls because its artists are in F.
  Stage 6 puts CF in the full KG only, so the eval variant does not change.

Priority (crawled first): 0 = T, 1 = F only, 2 = cold only. Names and MBIDs from stage 1 are attached,
so stage 5 needs nothing else. Since D30 stage 5 calls the API for the artists of this list only; the
track rows decide which tracks (catalog and cold items) enter the KG, not what is fetched.

Outputs: ``data/interim/stage4_crawl_tracks.parquet``, ``stage4_crawl_artists.parquet``,
``reports/stage4_crawl_list.json``.
"""

from __future__ import annotations

import argparse
import json
import sys

from common.config import COLD_MIN_USERS, INTERIM
from common.utils import connect, log, one, save_report

REQUIRED = ("stage1_tracks", "stage1_artists", "stage2_pairs", "stage3_eval_train", "stage3_eval_new_pairs", "stage3_full_inter")


def main(argv: list[str] | None = None) -> int:
    """CLI entry point: build the crawl list and report its size and expected API time."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--cold-min-users", type=int, default=COLD_MIN_USERS)
    ap.add_argument("--include-full-cold", action=argparse.BooleanOptionalAction, default=True,
                    help="also add cold items of the full variant (D36; default on)")
    args = ap.parse_args(argv)
    missing = [n for n in REQUIRED if not (INTERIM / f"{n}.parquet").exists()]
    if missing:
        sys.exit(f"Missing stage outputs {missing}: run stages 1-3 first.")
    con = connect("stage4.duckdb")
    pq = lambda n: f"read_parquet('{INTERIM / (n + '.parquet')}')"
    con.execute(f"CREATE OR REPLACE TABLE t_set AS SELECT DISTINCT track_id FROM {pq('stage3_eval_train')}")
    con.execute(f"CREATE OR REPLACE TABLE f_set AS SELECT DISTINCT track_id FROM {pq('stage3_full_inter')}")
    con.execute(f"""
        CREATE OR REPLACE TABLE c_set AS
        SELECT track_id FROM {pq('stage3_eval_new_pairs')} WHERE artist_known
        GROUP BY 1 HAVING count(DISTINCT user_id) >= {args.cold_min_users}""")
    con.execute("CREATE OR REPLACE TABLE cf_set AS SELECT track_id FROM c_set WHERE false")
    if args.include_full_cold:
        t1 = json.loads((INTERIM / "stage3_split.json").read_text())["t1"]
        con.execute(f"""
            CREATE OR REPLACE TABLE cf_set AS
            SELECT track_id FROM {pq('stage2_pairs')}
            WHERE user_id IN (SELECT user_id FROM {pq('stage3_full_inter')})
              AND track_id NOT IN (SELECT track_id FROM f_set)
              AND artist_id IN (SELECT artist_id FROM {pq('stage3_full_inter')})
              AND first_ts >= {t1}
            GROUP BY 1 HAVING count(DISTINCT user_id) >= {args.cold_min_users}""")
    con.execute(f"""
        CREATE OR REPLACE TABLE crawl AS
        SELECT t.track_id, t.track_mbid, t.name AS track_name, t.artist_id, a.artist_mbid, a.name AS artist_name,
               t.track_id IN (SELECT track_id FROM t_set) AS in_eval,
               t.track_id IN (SELECT track_id FROM f_set) AS in_full,
               t.track_id IN (SELECT track_id FROM c_set) AS is_cold,
               t.track_id IN (SELECT track_id FROM cf_set) AS is_cold_full
        FROM {pq('stage1_tracks')} t JOIN {pq('stage1_artists')} a USING (artist_id)
        WHERE t.track_id IN (SELECT track_id FROM t_set UNION SELECT track_id FROM f_set
                             UNION SELECT track_id FROM c_set UNION SELECT track_id FROM cf_set)""")
    con.execute("ALTER TABLE crawl ADD COLUMN priority INTEGER")
    con.execute("UPDATE crawl SET priority = CASE WHEN in_eval THEN 0 WHEN in_full THEN 1 ELSE 2 END")
    con.execute(f"COPY (SELECT * FROM crawl ORDER BY priority, track_id) TO '{INTERIM / 'stage4_crawl_tracks.parquet'}' (FORMAT parquet)")
    con.execute(f"""COPY (SELECT artist_id, any_value(artist_mbid) AS artist_mbid, any_value(artist_name) AS artist_name,
                                 min(priority) AS priority FROM crawl GROUP BY 1 ORDER BY min(priority), artist_id)
                    TO '{INTERIM / 'stage4_crawl_artists.parquet'}' (FORMAT parquet)""")
    rep = one(con, """SELECT (SELECT count(*) FROM t_set) AS eval_catalog_tracks, (SELECT count(*) FROM f_set) AS full_catalog_tracks,
                      (SELECT count(*) FROM f_set WHERE track_id NOT IN (SELECT track_id FROM t_set)) AS full_not_in_eval,
                      (SELECT count(*) FROM c_set) AS cold_tracks, (SELECT count(*) FROM cf_set) AS cold_full_tracks,
                      (SELECT count(*) FROM crawl) AS crawl_tracks, (SELECT count(DISTINCT artist_id) FROM crawl) AS crawl_artists""")
    rep["cold_min_users"] = args.cold_min_users
    rep["include_full_cold"] = args.include_full_cold
    # D30: only artists are crawled (artist tags + artist similar); the track list still defines the KG
    # catalog and the cold items, but needs no API calls of its own.
    rep["api_calls"] = 2 * rep["crawl_artists"]
    rep["hours_at_5_calls_per_s"] = round(rep["api_calls"] / 5 / 3600, 1)
    rep["tracks_with_mbid_pct"] = round(100 * one(con, "SELECT avg((track_mbid IS NOT NULL)::int) AS x FROM crawl")["x"], 1)
    save_report("stage4_crawl_list", rep)
    log(f"done: {rep['crawl_tracks']:,} tracks, {rep['crawl_artists']:,} artists, {rep['api_calls']:,} calls ~ {rep['hours_at_5_calls_per_s']} h")
    return 0


if __name__ == "__main__":
    sys.exit(main())
