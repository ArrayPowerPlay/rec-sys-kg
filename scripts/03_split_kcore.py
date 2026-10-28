#!/usr/bin/env python3
"""Stage 3 - global temporal split and K-core filtering (two variants).

Purpose
-------
Implements D4, D11, B1, D24 on the pair table of stage 2.

* ``t1`` / ``t2`` = 80th / 90th percentile of ``first_ts`` over *all* pairs (D4). A pair belongs
  to train if ``first_ts < t1``, valid if ``< t2``, otherwise test. Every pair is in exactly one set.
* **eval variant**: iterative K-core on the *train* pairs only (user >= 20 distinct tracks, track
  >= 10 distinct users). Valid/test keep only pairs of surviving users on catalog tracks. Pairs on
  tracks outside the catalog are not dropped silently: they go to ``eval_new_pairs`` (flag
  ``artist_known`` separates cold-item from cold-artist) for stage 4 and the model session (E).
* **full variant** (D24): the same K-core on train+valid+test, for the final model.

No statistic of valid/test influences the train catalog (no leakage).

Outputs (``data/interim``): ``stage3_split.json``, ``stage3_eval_{train,valid,test}.parquet``,
``stage3_eval_new_pairs.parquet``, ``stage3_full_inter.parquet``; ``reports/stage3_split.json``.
"""

from __future__ import annotations

import argparse
import json
import sys

from common.config import (INTERIM, MIN_TRACK_USERS, MIN_USER_TRACKS, SPLIT_Q1, SPLIT_Q2)
from common.utils import connect, log, one, save_report


def kcore(con, src: str, dst: str, user_min: int, track_min: int) -> int:
    """Iterative K-core: build table ``dst`` from ``src`` keeping users with >= ``user_min``
    tracks and tracks with >= ``track_min`` users, until nothing changes. Returns the iteration count."""
    con.execute(f"CREATE OR REPLACE TABLE {dst} AS SELECT * FROM {src}")
    it = 0
    while True:
        it += 1
        n0 = con.execute(f"SELECT count(*) FROM {dst}").fetchone()[0]
        con.execute(f"""
            CREATE OR REPLACE TABLE {dst} AS SELECT * FROM {dst}
            WHERE user_id IN (SELECT user_id FROM {dst} GROUP BY 1 HAVING count(DISTINCT track_id) >= {user_min})
              AND track_id IN (SELECT track_id FROM {dst} GROUP BY 1 HAVING count(DISTINCT user_id) >= {track_min})""")
        if con.execute(f"SELECT count(*) FROM {dst}").fetchone()[0] == n0:
            return it


def summarize(con, table: str) -> dict:
    """Return pairs / users / tracks / artists / density (%) of an interaction table."""
    r = one(con, f"""SELECT count(*) AS pairs, count(DISTINCT user_id) AS users,
                     count(DISTINCT track_id) AS tracks, count(DISTINCT artist_id) AS artists FROM {table}""")
    r["density_pct"] = round(100 * r["pairs"] / (r["users"] * r["tracks"]), 3) if r["tracks"] else None
    return r


def main(argv: list[str] | None = None) -> int:
    """CLI entry point: split, run both K-cores and write the parquet files and the report."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--min-user-tracks", type=int, default=MIN_USER_TRACKS)
    ap.add_argument("--min-track-users", type=int, default=MIN_TRACK_USERS)
    args = ap.parse_args(argv)
    src = INTERIM / "stage2_pairs.parquet"
    if not src.exists():
        sys.exit("Run stage 2 first (scripts/02_build_pairs.py).")
    con = connect("stage3.duckdb")
    um, tm = args.min_user_tracks, args.min_track_users

    t1, t2 = con.execute(f"""SELECT quantile_cont(first_ts, {SPLIT_Q1}), quantile_cont(first_ts, {SPLIT_Q2})
                             FROM read_parquet('{src}')""").fetchone()
    day = lambda t: con.execute(f"SELECT strftime(epoch_ms({int(t)}::BIGINT*1000), '%Y-%m-%d')").fetchone()[0]
    log(f"t1 = {day(t1)}, t2 = {day(t2)}")
    con.execute(f"""
        CREATE OR REPLACE TABLE pairs AS
        SELECT user_id, track_id, artist_id, first_ts, plays,
               CASE WHEN first_ts < {t1} THEN 'train' WHEN first_ts < {t2} THEN 'valid' ELSE 'test' END AS part
        FROM read_parquet('{src}')""")
    rep: dict = {"t1_epoch": t1, "t2_epoch": t2, "t1_date": day(t1), "t2_date": day(t2),
                 "min_user_tracks": um, "min_track_users": tm}
    rep["pairs_per_part_before_kcore"] = {p: n for p, n in con.execute("SELECT part, count(*) FROM pairs GROUP BY 1").fetchall()}

    # ------------------------------------------------------------------ eval variant
    log("eval variant: K-core on train pairs ...")
    con.execute("CREATE OR REPLACE TABLE tr AS SELECT * FROM pairs WHERE part = 'train'")
    rep["eval_kcore_iterations"] = kcore(con, "tr", "kt", um, tm)
    con.execute("""
        CREATE OR REPLACE TABLE ev AS
        SELECT p.*, p.track_id IN (SELECT track_id FROM kt) AS in_catalog,
               p.artist_id IN (SELECT artist_id FROM kt) AS artist_known
        FROM pairs p WHERE p.part IN ('valid', 'test') AND p.user_id IN (SELECT user_id FROM kt)""")
    for part in ("train", "valid", "test"):
        sel = "SELECT user_id, track_id, artist_id, first_ts, plays FROM "
        q = (f"{sel} kt" if part == "train" else f"{sel} ev WHERE part = '{part}' AND in_catalog")
        con.execute(f"COPY ({q} ORDER BY user_id, first_ts) TO '{INTERIM / f'stage3_eval_{part}.parquet'}' (FORMAT parquet)")
        con.execute(f"CREATE OR REPLACE TABLE out_{part} AS {q}")
        rep[f"eval_{part}"] = summarize(con, f"out_{part}")
    con.execute(f"""COPY (SELECT user_id, track_id, artist_id, first_ts, part, artist_known FROM ev WHERE NOT in_catalog
                          ORDER BY user_id, first_ts) TO '{INTERIM / 'stage3_eval_new_pairs.parquet'}' (FORMAT parquet)""")
    rep["eval_pairs_outside_catalog"] = one(con, """
        SELECT count(*) FILTER (WHERE artist_known) AS cold_item_pairs,
               count(*) FILTER (WHERE NOT artist_known) AS cold_artist_pairs_dropped,
               round(100.0 * count(*) / (SELECT count(*) FROM ev), 1) AS pct_of_all_valid_test_pairs_of_eval_users
        FROM ev WHERE NOT in_catalog""")
    rep["eval_users_with_train_valid_and_test"] = one(con, """
        SELECT count(*) AS n FROM (SELECT user_id FROM kt GROUP BY 1) u
        WHERE user_id IN (SELECT user_id FROM out_valid) AND user_id IN (SELECT user_id FROM out_test)""")["n"]

    # ------------------------------------------------------------------ full variant
    log("full variant: K-core on all pairs ...")
    rep["full_kcore_iterations"] = kcore(con, "pairs", "kf", um, tm)
    con.execute(f"""COPY (SELECT user_id, track_id, artist_id, first_ts, plays FROM kf ORDER BY user_id, first_ts)
                    TO '{INTERIM / 'stage3_full_inter.parquet'}' (FORMAT parquet)""")
    rep["full"] = summarize(con, "kf")

    (INTERIM / "stage3_split.json").write_text(json.dumps({"t1": t1, "t2": t2, "t1_date": day(t1), "t2_date": day(t2)}) + "\n")
    save_report("stage3_split", rep)
    log(f"done: eval {rep['eval_train']['pairs']:,} train / {rep['eval_valid']['pairs']:,} valid / "
        f"{rep['eval_test']['pairs']:,} test pairs, catalog {rep['eval_train']['tracks']:,} tracks; "
        f"full {rep['full']['pairs']:,} pairs, {rep['full']['tracks']:,} tracks")
    return 0


if __name__ == "__main__":
    sys.exit(main())
