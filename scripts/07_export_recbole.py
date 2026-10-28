#!/usr/bin/env python3
"""Stage 7 - write the RecBole atomic interaction files and verify the whole data package.

Purpose
-------
Last data step (hands over to the model session). Writes

* eval variant ``data/processed/lastfm1k/``: ``lastfm1k.train.inter`` / ``.valid.inter`` / ``.test.inter``
  (header ``user_id:token item_id:token rating:float timestamp:float``; ``timestamp`` = first listen,
  ``rating`` = total play count, **for analysis only**, D2 - all pairs are positives) and
  ``cold_eval_pairs.tsv`` (valid/test pairs on cold-item tracks, kept out of the .inter files; how to
  score them is open item E);
* full variant ``data/processed/lastfm1k_full/``: a single ``lastfm1k_full.inter`` with all pairs
  (D24: the final model trains on everything).

Item and entity tokens are identical: ``t_<track_id>``. Then it runs consistency checks (items linked
and present in the KG, splits disjoint and ordered in time, users/items of valid/test known to train,
K-core thresholds hold, no duplicate or reverse triples) and fails loudly if one is violated.
Writes ``reports/stage7_export.json``.
"""

from __future__ import annotations

import argparse
import json
import sys

from common.config import EVAL_NAME, FULL_NAME, INTERIM, MIN_TRACK_USERS, MIN_USER_TRACKS, PROCESSED
from common.utils import connect, log, one, save_report

INTER_HEADER = "user_id:token\titem_id:token\trating:float\ttimestamp:float"


def write_inter(con, query: str, path) -> int:
    """Write the rows of ``query`` (user_id, track_id, plays, first_ts) as a RecBole .inter file; return the row count."""
    con.execute(f"""
        COPY (SELECT user_id AS "user_id:token", 't_' || track_id AS "item_id:token",
                     CAST(plays AS DOUBLE) AS "rating:float", CAST(first_ts AS DOUBLE) AS "timestamp:float"
              FROM ({query}) ORDER BY 1, 4)
        TO '{path}' (FORMAT csv, DELIMITER '\t', HEADER true)""")
    return one(con, f"SELECT count(*) AS n FROM read_csv('{path}', delim='\t', header=true)")["n"]


def check(cond: bool, msg: str, problems: list[str]) -> None:
    """Record ``msg`` as a problem when ``cond`` is False."""
    if not cond:
        problems.append(msg)


def check_kg(con, d, name: str, items_sql: str, problems: list[str]) -> dict:
    """Validate the .kg / .link pair of one variant against the item set returned by ``items_sql``."""
    kg, link = d / f"{name}.kg", d / f"{name}.link"
    opts = "delim='\t', header=true"
    con.execute(f"CREATE OR REPLACE TABLE kg AS SELECT * FROM read_csv('{kg}', {opts})")
    con.execute(f"CREATE OR REPLACE TABLE lk AS SELECT * FROM read_csv('{link}', {opts})")
    s = one(con, """SELECT count(*) AS triples, count(DISTINCT ("head_id:token", "relation_id:token", "tail_id:token")) AS distinct_triples,
                    count(DISTINCT "relation_id:token") AS relations FROM kg""")
    check(s["triples"] == s["distinct_triples"], f"{name}: duplicate triples in .kg", problems)
    check(one(con, """SELECT count(*) AS n FROM kg WHERE "head_id:token" LIKE 'u\\_%' ESCAPE '\\' OR "tail_id:token" LIKE 'u\\_%' ESCAPE '\\'""")["n"] == 0,
          f"{name}: users must not be KG entities", problems)
    check(one(con, """SELECT count(*) AS n FROM kg a JOIN kg b ON a."head_id:token" = b."tail_id:token"
                      AND a."tail_id:token" = b."head_id:token" AND a."relation_id:token" = 'performed_by'
                      AND b."relation_id:token" = 'performed_by'""")["n"] == 0, f"{name}: reverse performed_by edge found", problems)
    missing_link = one(con, f"""SELECT count(*) AS n FROM ({items_sql}) i WHERE item NOT IN (SELECT "item_id:token" FROM lk)""")["n"]
    check(missing_link == 0, f"{name}: {missing_link} items of the .inter files are not in .link", problems)
    missing_kg = one(con, """SELECT count(*) AS n FROM lk WHERE "entity_id:token" NOT IN (SELECT "head_id:token" FROM kg)""")["n"]
    check(missing_kg == 0, f"{name}: {missing_kg} linked items have no triple in .kg", problems)
    s["linked_items"] = one(con, "SELECT count(*) AS n FROM lk")["n"]
    return s


def main(argv: list[str] | None = None) -> int:
    """CLI entry point: export both variants, validate, and report."""
    argparse.ArgumentParser(description=__doc__.splitlines()[0]).parse_args(argv)
    need = [INTERIM / f"stage3_{n}.parquet" for n in ("eval_train", "eval_valid", "eval_test", "eval_new_pairs", "full_inter")]
    need += [PROCESSED / n / f"{n}.kg" for n in (EVAL_NAME, FULL_NAME)]
    if missing := [p for p in need if not p.exists()]:
        sys.exit(f"Missing inputs {[p.name for p in missing]}: run stages 3 and 6 first.")
    con = connect("stage7.duckdb")
    split = json.loads((INTERIM / "stage3_split.json").read_text())
    pq = lambda n: f"read_parquet('{INTERIM / (n + '.parquet')}')"
    rep: dict = {}
    problems: list[str] = []

    # ------------------------------------------------------------------ eval variant
    d = PROCESSED / EVAL_NAME
    for part in ("train", "valid", "test"):
        rep.setdefault("rows", {})[part] = write_inter(con, f"SELECT * FROM {pq('stage3_eval_' + part)}", d / f"{EVAL_NAME}.{part}.inter")
        log(f"{EVAL_NAME}.{part}.inter: {rep['rows'][part]:,} rows")
    con.execute(f"""
        COPY (SELECT user_id, 't_' || track_id AS item_id, first_ts AS timestamp, part FROM {pq('stage3_eval_new_pairs')}
              WHERE artist_known AND track_id IN (SELECT track_id FROM read_parquet('{INTERIM / 'stage4_crawl_tracks.parquet'}') WHERE is_cold)
              ORDER BY user_id, first_ts) TO '{d / 'cold_eval_pairs.tsv'}' (FORMAT csv, DELIMITER '\t', HEADER true)""")
    rep["cold_eval_pairs"] = one(con, f"SELECT count(*) AS n FROM read_csv('{d / 'cold_eval_pairs.tsv'}', delim='\t', header=true)")["n"]
    f = lambda p: f"read_csv('{d / (EVAL_NAME + '.' + p + '.inter')}', delim='\t', header=true)"
    for p in ("train", "valid", "test"):
        con.execute(f"""CREATE OR REPLACE TABLE i_{p} AS SELECT "user_id:token" AS u, "item_id:token" AS item,
                        "timestamp:float" AS ts FROM {f(p)}""")
    dup = con.execute("SELECT count(*) FROM (SELECT u, item FROM i_train UNION ALL SELECT u, item FROM i_valid "
                      "UNION ALL SELECT u, item FROM i_test) GROUP BY u, item HAVING count(*) > 1").fetchall()
    check(not dup, "eval: a (user, item) pair appears in more than one split", problems)
    t = one(con, """SELECT (SELECT max(ts) FROM i_train) AS tr_max, (SELECT min(ts) FROM i_valid) AS va_min,
                    (SELECT max(ts) FROM i_valid) AS va_max, (SELECT min(ts) FROM i_test) AS te_min""")
    check(t["tr_max"] < split["t1"] <= t["va_min"] and t["va_max"] < split["t2"] <= t["te_min"], "eval: splits overlap in time", problems)
    for p in ("valid", "test"):
        check(one(con, f"SELECT count(*) AS n FROM i_{p} WHERE u NOT IN (SELECT u FROM i_train) OR item NOT IN (SELECT item FROM i_train)")["n"] == 0,
              f"eval: {p} has a user or item unknown to train", problems)
    k = one(con, """SELECT (SELECT min(c) FROM (SELECT count(*) c FROM i_train GROUP BY u)) AS min_user_items,
                    (SELECT min(c) FROM (SELECT count(*) c FROM i_train GROUP BY item)) AS min_item_users""")
    check(k["min_user_items"] >= MIN_USER_TRACKS and k["min_item_users"] >= MIN_TRACK_USERS, f"eval: K-core violated {k}", problems)
    rep[EVAL_NAME] = check_kg(con, d, EVAL_NAME, "SELECT DISTINCT item FROM i_train UNION SELECT DISTINCT item FROM i_valid UNION SELECT DISTINCT item FROM i_test", problems)
    rep[EVAL_NAME].update(k)
    rep[EVAL_NAME].update(one(con, "SELECT count(DISTINCT u) AS train_users, count(DISTINCT item) AS train_items FROM i_train"))

    # ------------------------------------------------------------------ full variant
    d = PROCESSED / FULL_NAME
    rep["rows"]["full"] = write_inter(con, f"SELECT * FROM {pq('stage3_full_inter')}", d / f"{FULL_NAME}.inter")
    log(f"{FULL_NAME}.inter: {rep['rows']['full']:,} rows")
    con.execute(f"""CREATE OR REPLACE TABLE i_full AS SELECT "user_id:token" AS u, "item_id:token" AS item
                    FROM read_csv('{d / (FULL_NAME + '.inter')}', delim='\t', header=true)""")
    rep[FULL_NAME] = check_kg(con, d, FULL_NAME, "SELECT DISTINCT item FROM i_full", problems)
    rep[FULL_NAME].update(one(con, "SELECT count(DISTINCT u) AS users, count(DISTINCT item) AS items FROM i_full"))

    rep["problems"] = problems
    rep["split"] = split
    save_report("stage7_export", rep)
    if problems:
        for p in problems:
            log(f"PROBLEM: {p}")
        return 1
    log("all consistency checks passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
