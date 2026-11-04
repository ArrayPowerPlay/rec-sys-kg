#!/usr/bin/env python3
"""Stage 6 - build the knowledge graph (.kg), the item-entity links (.link) and entity tables.

Purpose
-------
Implements D7, D13, D14, D16, D18, D20, D29, D30 from the Last.fm crawl cache of stage 5. One KG design
(five relation types; no track tags, D30), built twice: the **eval** variant (catalog T plus cold items) and the **full**
variant (catalog F plus cold items). Triples are one-directional - LightKG adds reverse edges itself.

Relations (head -> tail)
    performed_by          track  -> artist            (from stage 1, always present)
    artist_tag_specific   artist -> tag               (rare tag, degree frac < --common-degree-frac)
    artist_tag_common     artist -> tag               (tag shared by many artists)
    artist_tag_broad      artist -> tag               (very broad tag, frac >= --broad-degree-frac, up to the cap)
    similar_to            artist -> artist            (top-k, both ends in the KG)

Entity tokens: ``t_<track_id>``, ``a_<artist_id>``, ``g_<tag_id>``. Users are not entities.

How tags are chosen (all thresholds are CLI options; the defaults were decided in D31, evidence in
docs/dataset/THRESHOLD.md):
 1. drop personal tags ("seen live", "my ...", "5 stars"), merge spelling variants (D29);
 2. keep tags with count >= ``--min-tag-count``, then the ``--top-tags`` strongest per entity;
 3. per variant: drop tags linked to fewer than ``--min-tag-degree``
    or more than ``--max-degree-frac`` of the entities (D14); the rest is "specific" below
    ``--common-degree-frac``, "broad" at or above ``--broad-degree-frac``, else "common" (D18, D31).

Outputs (``data/processed/<name>/``): ``<name>.kg``, ``<name>.link``, ``entities.tsv`` (token, type,
name, artist, mbid), ``cold_tracks.tsv``; ``reports/stage6_kg_<name>.json`` and
``reports/stage6_tag_degrees_<name>.csv`` (the data for the threshold decision).
"""

from __future__ import annotations

import argparse
import csv
import json
import sqlite3
import sys
from collections import Counter, defaultdict
from pathlib import Path

from common.config import (CRAWL_CACHE, EVAL_NAME, FULL_NAME, INTERIM, KG_COMMON_TAG_DEGREE_FRAC, KG_MAX_TAG_DEGREE_FRAC,
                     KG_MIN_TAG_COUNT, KG_MIN_TAG_DEGREE, KG_SIMILAR_MAX_IN_FRAC, KG_SIMILAR_MIN_MATCH, KG_BROAD_TAG_DEGREE_FRAC,
                     KG_SIMILAR_TOP_K, KG_TOP_TAGS,
                     PROCESSED, REPORTS)
from common.text_norm import is_personal_tag, normalize_artist, tag_key
from common.utils import connect, log, save_report


def load_cache(path: Path) -> dict[str, dict[int, list]]:
    """Read the crawl cache into ``{kind: {id: payload}}``; entries that were not found map to ``[]``."""
    out: dict[str, dict[int, list]] = defaultdict(dict)
    # track tags are deliberately not read: they are not part of the KG (Last.fm has them for ~1-2% of tracks)
    for kind, key, payload in sqlite3.connect(path).execute("SELECT kind, key, payload FROM cache WHERE kind != 'track_tags'"):
        out[kind][key] = json.loads(payload)
    return out


def canonical_tag_names(cache: dict) -> dict[str, str]:
    """Map every tag key to its most frequent spelling (so "hip-hop" and "hip hop" share one node)."""
    votes: dict[str, Counter] = defaultdict(Counter)
    for tags in cache.get("artist_tags", {}).values():
        for name, count in tags:
            votes[tag_key(name)][name.casefold().strip()] += max(count, 1)
    return {k: c.most_common(1)[0][0] for k, c in votes.items() if k}


def select_tags(raw: list, min_count: int, top_n: int) -> list[tuple[str, int]]:
    """Return up to ``top_n`` ``(tag_key, count)`` pairs after dropping weak and personal tags (merged by key)."""
    best: dict[str, int] = {}
    for name, count in raw:
        k = tag_key(name)
        if count >= min_count and k and not is_personal_tag(name):
            best[k] = max(best.get(k, 0), count)
    return sorted(best.items(), key=lambda kv: (-kv[1], kv[0]))[:top_n]


def build_variant(name: str, track_ids: set[int], link_ids: set[int], ctx: dict, args) -> dict:
    """Build and write one KG variant; return its statistics for the report."""
    out_dir = PROCESSED / name
    out_dir.mkdir(parents=True, exist_ok=True)
    tracks, artists = ctx["tracks"], ctx["artists"]
    track_ids = {t for t in track_ids if t in tracks}
    artist_ids = {tracks[t]["artist_id"] for t in track_ids}
    stats: dict = {"tracks": len(track_ids), "artists": len(artist_ids), "linked_items": len(link_ids)}

    # ---- tags per family, then degree filter
    fam = {"artist": {a: select_tags(ctx["cache"]["artist_tags"].get(a, []), args.min_tag_count, args.top_tags) for a in artist_ids}}
    edges: list[tuple[str, str, str]] = [(f"t_{t}", "performed_by", f"a_{tracks[t]['artist_id']}") for t in sorted(track_ids)]
    degree_rows, used_tags = [], set()
    for family, per_entity in fam.items():
        n_ent = len(per_entity)
        deg = Counter(k for tags in per_entity.values() for k, _ in tags)
        keep, drop_hi, drop_lo = {}, 0, 0
        for k, d in deg.items():
            frac = d / n_ent
            if d < args.min_tag_degree:
                verdict, drop_lo = "dropped_low_degree", drop_lo + 1
            elif frac > args.max_degree_frac:
                verdict, drop_hi = "dropped_high_degree", drop_hi + 1
            else:
                if frac < args.common_degree_frac:
                    verdict = "specific"
                elif args.broad_degree_frac and frac >= args.broad_degree_frac:
                    verdict = "broad"
                else:
                    verdict = "common"
                keep[k] = verdict
            degree_rows.append((family, ctx["tag_names"].get(k, k), d, round(frac, 5), verdict))
        for ent, tags in per_entity.items():
            for k, _ in tags:
                if k in keep:
                    edges.append((f"{family[0]}_{ent}", f"{family}_tag_{keep[k]}", f"g_{ctx['tag_id'][k]}"))
                    used_tags.add(k)
        stats[f"{family}_tags"] = {
            "entities": n_ent, "entities_with_tag_edge": len({e for e, r, _ in edges if r.startswith(f"{family}_tag") and e[0] == family[0]}),
            "candidate_tags": len(deg), "kept_common": sum(v == "common" for v in keep.values()),
            "kept_specific": sum(v == "specific" for v in keep.values()), "kept_broad": sum(v == "broad" for v in keep.values()),
            "dropped_high_degree": drop_hi, "dropped_low_degree": drop_lo}

    # ---- similar_to (artist -> artist), both ends in this KG, capped by in-degree
    cand: dict[int, list[tuple[float, int]]] = defaultdict(list)
    for a in artist_ids:
        for sname, smbid, match in ctx["cache"]["artist_similar"].get(a, []):
            b = ctx["artist_by_mbid"].get(smbid) if smbid else None
            b = b if b is not None else ctx["artist_by_name"].get(normalize_artist(sname))
            if b is not None and b != a and b in artist_ids and match >= args.similar_min_match:
                cand[a].append((match, b))
    picked = {(a, b) for a, lst in cand.items() for _, b in sorted(set(lst), key=lambda x: (-x[0], x[1]))[: args.similar_top_k]}
    indeg = Counter(b for _, b in picked)
    cap = args.similar_max_in_frac * len(artist_ids) if args.similar_max_in_frac else float("inf")
    sim = sorted((a, b) for a, b in picked if indeg[b] <= cap)
    edges += [(f"a_{a}", "similar_to", f"a_{b}") for a, b in sim]
    ranked = sorted(indeg.values()) or [0]
    pct = lambda q: ranked[min(len(ranked) - 1, int(q * len(ranked)))]
    stats["similar_to"] = {"candidates_kept_top_k": len(picked), "in_degree_cap": round(cap, 1) if cap != float("inf") else None,
                           "dropped_hub_target": len(picked) - len(sim),
                           "dropped_hub_artists": sum(d > cap for d in indeg.values()),
                           "in_degree_pct": {"p50": pct(0.5), "p90": pct(0.9), "p99": pct(0.99), "max": ranked[-1]},
                           "top_in_degree": [[artists[b]["name"], d] for b, d in indeg.most_common(10)],
                           "artists_with_edge": len({a for a, _ in sim} | {b for _, b in sim})}

    # ---- write files
    with open(out_dir / f"{name}.kg", "w") as fh:
        fh.write("head_id:token\trelation_id:token\ttail_id:token\n")
        fh.writelines(f"{h}\t{r}\t{t}\n" for h, r, t in edges)
    with open(out_dir / f"{name}.link", "w") as fh:
        fh.write("item_id:token\tentity_id:token\n")
        fh.writelines(f"t_{t}\tt_{t}\n" for t in sorted(link_ids & track_ids))
    with open(out_dir / "entities.tsv", "w") as fh:
        w = csv.writer(fh, delimiter="\t", lineterminator="\n")
        w.writerow(["entity_id", "type", "name", "artist_name", "mbid"])
        for t in sorted(track_ids):
            w.writerow([f"t_{t}", "track", tracks[t]["track_name"].replace("\t", " "), artists[tracks[t]["artist_id"]]["name"].replace("\t", " "), tracks[t]["track_mbid"] or ""])
        for a in sorted(artist_ids):
            w.writerow([f"a_{a}", "artist", artists[a]["name"].replace("\t", " "), "", artists[a]["artist_mbid"] or ""])
        for k in sorted(used_tags, key=lambda k: ctx["tag_id"][k]):
            w.writerow([f"g_{ctx['tag_id'][k]}", "tag", ctx["tag_names"].get(k, k), "", ""])
    with open(out_dir / "cold_tracks.tsv", "w") as fh:
        w = csv.writer(fh, delimiter="\t", lineterminator="\n")
        w.writerow(["entity_id", "name", "artist_name"])
        for t in sorted(track_ids - link_ids):
            w.writerow([f"t_{t}", tracks[t]["track_name"].replace("\t", " "), artists[tracks[t]["artist_id"]]["name"].replace("\t", " ")])
    with open(REPORTS / f"stage6_tag_degrees_{name}.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["family", "tag", "degree", "degree_frac", "verdict"])
        w.writerows(sorted(degree_rows, key=lambda r: (r[0], -r[2])))
    stats["triples_per_relation"] = dict(Counter(r for _, r, _ in edges))
    stats["entities_total"] = len(track_ids) + len(artist_ids) + len(used_tags)
    stats["tags_used"] = len(used_tags)
    return stats


def main(argv: list[str] | None = None) -> int:
    """CLI entry point: build the eval and full KG variants from the crawl cache."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--cache", type=Path, default=CRAWL_CACHE)
    ap.add_argument("--top-tags", type=int, default=KG_TOP_TAGS)
    ap.add_argument("--min-tag-count", type=int, default=KG_MIN_TAG_COUNT)
    ap.add_argument("--min-tag-degree", type=int, default=KG_MIN_TAG_DEGREE)
    ap.add_argument("--max-degree-frac", type=float, default=KG_MAX_TAG_DEGREE_FRAC)
    ap.add_argument("--common-degree-frac", type=float, default=KG_COMMON_TAG_DEGREE_FRAC)
    ap.add_argument("--broad-degree-frac", type=float, default=KG_BROAD_TAG_DEGREE_FRAC, help="0 disables the broad class")
    ap.add_argument("--similar-top-k", type=int, default=KG_SIMILAR_TOP_K)
    ap.add_argument("--similar-min-match", type=float, default=KG_SIMILAR_MIN_MATCH)
    ap.add_argument("--similar-max-in-frac", type=float, default=KG_SIMILAR_MAX_IN_FRAC, help="0 disables the hub cap")
    args = ap.parse_args(argv)
    if not args.cache.exists() or not (INTERIM / "stage4_crawl_tracks.parquet").exists():
        sys.exit("Need the crawl cache (stage 5) and the crawl list (stage 4).")
    cache = load_cache(args.cache)
    if not cache.get("artist_tags"):
        sys.exit("The crawl cache has no artist tags yet: run scripts/05_crawl_lastfm.py first.")
    REPORTS.mkdir(exist_ok=True)

    con = connect("stage6.duckdb")
    rows = lambda sql: (lambda cur: [dict(zip([d[0] for d in cur.description], r)) for r in cur.fetchall()])(con.execute(sql))
    crawl = rows(f"SELECT * FROM read_parquet('{INTERIM / 'stage4_crawl_tracks.parquet'}')")
    artists = {r["artist_id"]: r for r in rows(f"SELECT * FROM read_parquet('{INTERIM / 'stage1_artists.parquet'}')")}
    tracks = {r["track_id"]: r for r in crawl}
    names = canonical_tag_names(cache)
    ctx = {
        "cache": {k: cache.get(k, {}) for k in ("artist_tags", "artist_similar")},
        "tracks": tracks, "artists": artists, "tag_names": names,
        "tag_id": {k: i for i, k in enumerate(sorted(names))},
        "artist_by_mbid": {a["artist_mbid"]: i for i, a in artists.items() if a["artist_mbid"]},
        "artist_by_name": {},
    }
    best: dict[str, tuple[int, int]] = {}
    for i, a in artists.items():
        if a["name_norm"] not in best or a["n_scrobbles"] > best[a["name_norm"]][0]:
            best[a["name_norm"]] = (a["n_scrobbles"], i)
    ctx["artist_by_name"] = {k: v[1] for k, v in best.items()}
    cov = {k: len(v) for k, v in cache.items()}
    log(f"cache entries: {cov}; crawl list: {len(crawl):,} tracks")
    if len(cache.get("artist_tags", {})) < 0.9 * len({r["artist_id"] for r in crawl}):
        log("WARNING: the crawl is not complete; the KG will have fewer tag edges than the final one.")

    result = {"cache_entries": cov, "options": {k: v for k, v in vars(args).items() if k != "cache"}}
    eval_tracks = {r["track_id"] for r in crawl if r["in_eval"]}
    cold = {r["track_id"] for r in crawl if r["is_cold"] or r["is_cold_full"]}
    full_tracks = {r["track_id"] for r in crawl if r["in_full"]}
    for name, catalog in ((EVAL_NAME, eval_tracks), (FULL_NAME, full_tracks)):
        log(f"building {name} ...")
        result[name] = build_variant(name, catalog | cold, catalog, ctx, args)
        log(f"  {sum(result[name]['triples_per_relation'].values()):,} triples {result[name]['triples_per_relation']}")
    save_report("stage6_kg", result)
    return 0


if __name__ == "__main__":
    sys.exit(main())
