#!/usr/bin/env python3
"""Compare K-core / catalog-size options under the decided labelling policy.

Purpose
-------
Decision support for data processing. With the decided policy (train positives =
every (user, track) pair first heard before t1; valid/test = every pair first
heard in its window; repeat listens ignored), measure for several track-K-core
thresholds: catalog size, how many evaluation users/positives survive, how
large the cold-item set is (and so how many extra tracks must be crawled), and
the rough number of Last.fm API calls needed. Results go to
``reports/catalog_options.json``.

Requires ``data/interim/eda.duckdb`` produced by ``scripts/analyze_dataset.py``
(tables ``pair2`` = pairs with train/valid/test part, and ``split``).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import duckdb

ROOT = Path(__file__).resolve().parent.parent
DB = ROOT / "data" / "interim" / "eda.duckdb"
REPORT = ROOT / "reports" / "catalog_options.json"
USER_MIN = 20  # distinct train tracks a user needs to stay in the train graph


def kcore(con, user_min: int, track_min: int) -> None:
    """Build table ``kc`` = train pairs after iterative K-core (all train pairs are positives)."""
    con.execute("CREATE OR REPLACE TABLE kc AS SELECT user_id, track, artist FROM pair2 WHERE part='train'")
    while True:
        n0 = con.execute("SELECT count(*) FROM kc").fetchone()[0]
        con.execute(f"""
            CREATE OR REPLACE TABLE kc AS SELECT * FROM kc
            WHERE user_id IN (SELECT user_id FROM kc GROUP BY 1 HAVING count(*) >= {user_min})
              AND track IN (SELECT track FROM kc GROUP BY 1 HAVING count(DISTINCT user_id) >= {track_min})""")
        if con.execute("SELECT count(*) FROM kc").fetchone()[0] == n0:
            return


def describe(con, track_min: int) -> dict:
    """Return catalog, evaluation and crawl-cost statistics for one track threshold."""
    kcore(con, USER_MIN, track_min)
    out = {"track_min_users": track_min, "user_min_tracks": USER_MIN}
    out.update(dict(zip(("train_pairs", "train_users", "tracks", "artists"), con.execute(
        "SELECT count(*), count(DISTINCT user_id), count(DISTINCT track), count(DISTINCT artist) FROM kc").fetchone())))
    con.execute("""
        CREATE OR REPLACE TABLE ev AS
        SELECT p.user_id, p.track, p.artist, p.part,
               p.track IN (SELECT track FROM kc) AS in_cat,
               p.artist IN (SELECT artist FROM kc) AS art_known
        FROM pair2 p WHERE p.part IN ('valid','test') AND p.user_id IN (SELECT user_id FROM kc)""")
    for part in ("valid", "test"):
        row = con.execute(f"""
            SELECT count(*) FILTER (WHERE in_cat), count(DISTINCT user_id) FILTER (WHERE in_cat),
                   count(*) FILTER (WHERE NOT in_cat AND art_known),
                   count(DISTINCT track) FILTER (WHERE NOT in_cat AND art_known),
                   count(*) FILTER (WHERE NOT in_cat AND NOT art_known), count(*)
            FROM ev WHERE part='{part}'""").fetchone()
        out[part] = dict(zip(("pos_in_catalog", "users_with_pos", "cold_item_pairs", "cold_item_unique_tracks",
                              "cold_artist_pairs", "all_new_pairs"), row))
    out["eval_users_>=1_valid_and_test_pos"] = con.execute("""
        SELECT count(*) FROM (SELECT user_id FROM ev WHERE in_cat GROUP BY 1
        HAVING count(*) FILTER (WHERE part='valid')>=1 AND count(*) FILTER (WHERE part='test')>=1)""").fetchone()[0]
    out["eval_users_>=5_valid_and_test_pos"] = con.execute("""
        SELECT count(*) FROM (SELECT user_id FROM ev WHERE in_cat GROUP BY 1
        HAVING count(*) FILTER (WHERE part='valid')>=5 AND count(*) FILTER (WHERE part='test')>=5)""").fetchone()[0]
    # Cold-item tracks worth crawling: artist known, heard by >=3 distinct eval users after t1.
    out["cold_unique_tracks_>=3_users"] = con.execute("""
        SELECT count(*) FROM (SELECT track FROM ev WHERE NOT in_cat AND art_known GROUP BY 1
        HAVING count(DISTINCT user_id) >= 3)""").fetchone()[0]
    # Last.fm calls: artist.getTopTags + artist.getSimilar per artist; track.getTopTags + track.getInfo per track.
    out["lastfm_calls_catalog_only"] = 2 * out["artists"] + 2 * out["tracks"]
    out["hours_at_5_rps_catalog_only"] = round(out["lastfm_calls_catalog_only"] / 5 / 3600, 1)
    out["hours_extra_for_cold_>=3_users"] = round(2 * out["cold_unique_tracks_>=3_users"] / 5 / 3600, 1)
    return out


def crawl_list_size(con, track_min: int = 10) -> dict:
    """Size the union of tracks to crawl so both the evaluation model and the final (all-data) model are covered.

    Evaluation catalog T = K-core on train pairs only; final catalog F = K-core on all pairs
    (train + valid + test); cold items C = tracks outside T whose artist is in T and that >=3
    distinct evaluation users first heard after t1. Returns counts of T, F, their union and the
    full crawl list T u F u C (tracks and artists).
    """
    def core(where: str, name: str) -> None:
        con.execute(f"CREATE OR REPLACE TABLE {name} AS SELECT user_id, track, artist FROM pair2 WHERE {where}")
        while True:
            n0 = con.execute(f"SELECT count(*) FROM {name}").fetchone()[0]
            con.execute(f"""
                CREATE OR REPLACE TABLE {name} AS SELECT * FROM {name}
                WHERE user_id IN (SELECT user_id FROM {name} GROUP BY 1 HAVING count(*) >= {USER_MIN})
                  AND track IN (SELECT track FROM {name} GROUP BY 1 HAVING count(DISTINCT user_id) >= {track_min})""")
            if con.execute(f"SELECT count(*) FROM {name}").fetchone()[0] == n0:
                return
    core("part='train'", "kt")
    core("true", "kf")
    con.execute("""
        CREATE OR REPLACE TABLE cold AS
        SELECT track, any_value(artist) artist FROM pair2
        WHERE part IN ('valid','test') AND user_id IN (SELECT user_id FROM kt)
          AND track NOT IN (SELECT track FROM kt) AND artist IN (SELECT artist FROM kt)
        GROUP BY 1 HAVING count(DISTINCT user_id) >= 3""")
    one = lambda q: con.execute(q).fetchone()[0]
    con.execute("""CREATE OR REPLACE TABLE crawl AS
        SELECT DISTINCT track, artist FROM kt UNION SELECT DISTINCT track, artist FROM kf UNION SELECT track, artist FROM cold""")
    out = {
        "train_catalog_tracks": one("SELECT count(DISTINCT track) FROM kt"),
        "full_catalog_tracks": one("SELECT count(DISTINCT track) FROM kf"),
        "full_not_in_train_catalog": one("SELECT count(DISTINCT track) FROM kf WHERE track NOT IN (SELECT track FROM kt)"),
        "cold_tracks_>=3_users": one("SELECT count(*) FROM cold"),
        "crawl_tracks": one("SELECT count(DISTINCT track) FROM crawl"),
        "crawl_artists": one("SELECT count(DISTINCT artist) FROM crawl"),
    }
    out["crawl_calls"] = out["crawl_tracks"] + 2 * out["crawl_artists"]
    out["crawl_hours_at_5_rps"] = round(out["crawl_calls"] / 5 / 3600, 1)
    return out


def main() -> int:
    """Run the comparison for several track thresholds and write the JSON report."""
    if not DB.exists():
        sys.exit("Run scripts/analyze_dataset.py first (needs data/interim/eda.duckdb).")
    con = duckdb.connect(str(DB))
    res = []
    for tmin in (5, 10, 15, 20):
        r = describe(con, tmin)
        print(json.dumps(r, ensure_ascii=False))
        res.append(r)
    crawl = crawl_list_size(con)
    print(json.dumps(crawl, ensure_ascii=False))
    REPORT.write_text(json.dumps({"options": res, "crawl_list": crawl}, indent=2, ensure_ascii=False))
    print(f"Saved {REPORT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
