#!/usr/bin/env python3
"""Stage 2 - collapse scrobbles into (user, track) pairs with the time of the first listen.

Purpose
-------
Implements D2/D3: the task is *discovery*, so repeat listens are ignored. Each (user, track)
pair becomes one row carrying ``first_ts`` (the only time used for splitting), plus ``last_ts``
and ``plays`` that are kept for analysis only (D2: no ``play_count`` threshold is applied).

Input : ``data/interim/stage1_scrobbles.parquet``
Output: ``data/interim/stage2_pairs.parquet`` (user_id, track_id, artist_id, first_ts, last_ts, plays)
        ``reports/stage2_pairs.json``
"""

from __future__ import annotations

import argparse
import sys

from common.config import INTERIM
from common.utils import connect, log, one, save_report


def main(argv: list[str] | None = None) -> int:
    """CLI entry point: build the pair table and a small summary report."""
    argparse.ArgumentParser(description=__doc__.splitlines()[0]).parse_args(argv)
    src = INTERIM / "stage1_scrobbles.parquet"
    if not src.exists():
        sys.exit("Run stage 1 first (scripts/01_clean_ids.py).")
    con = connect("stage2.duckdb")
    log("building (user, track) pairs ...")
    out = INTERIM / "stage2_pairs.parquet"
    con.execute(f"""
        COPY (SELECT user_id, track_id, any_value(artist_id) AS artist_id,
                     min(t) AS first_ts, max(t) AS last_ts, CAST(count(*) AS INTEGER) AS plays
              FROM read_parquet('{src}') GROUP BY user_id, track_id ORDER BY user_id, first_ts)
        TO '{out}' (FORMAT parquet)""")
    p = f"read_parquet('{out}')"
    rep = one(con, f"""
        SELECT count(*) AS pairs, count(DISTINCT user_id) AS users, count(DISTINCT track_id) AS tracks,
               count(DISTINCT artist_id) AS artists, sum(plays) AS scrobbles,
               round(100.0 * sum(plays - 1) / sum(plays), 1) AS repeat_scrobbles_pct,
               round(100.0 * avg((plays = 1)::int), 1) AS pairs_played_once_pct,
               strftime(epoch_ms(min(first_ts)::BIGINT * 1000), '%Y-%m-%d') AS first_day,
               strftime(epoch_ms(max(first_ts)::BIGINT * 1000), '%Y-%m-%d') AS last_day FROM {p}""")
    save_report("stage2_pairs", rep)
    log(f"done: {rep['pairs']:,} pairs; {rep['repeat_scrobbles_pct']}% of scrobbles were repeats (ignored)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
