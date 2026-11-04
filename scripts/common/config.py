"""Shared paths and decided constants for the rec-sys-kg data pipeline.

Every stage module imports its file locations and the numbers fixed in
``docs/DECISION_LOG.md`` from here, so a decision (e.g. the end date D1 or the
K-core thresholds D11) is changed in exactly one place. Values marked
PROVISIONAL are *not* decided yet (D14, D16, D18) and are only starting points.
"""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = ROOT / "data" / "raw" / "lastfm-dataset-1K"
SCROBBLES_TSV = RAW_DIR / "userid-timestamp-artid-artname-traid-traname.tsv"
INTERIM = ROOT / "data" / "interim"
PROCESSED = ROOT / "data" / "processed"
CRAWL_DIR = ROOT / "data" / "crawl"
CRAWL_CACHE = CRAWL_DIR / "lastfm_cache.sqlite"
REPORTS = ROOT / "reports"

# --- D1: real timeline ends 2009-06-19; two rows carry bogus years 2010/2013 -------------
START_DATE = "2005-01-01"
END_DATE = "2009-06-20"  # keep ts < END_DATE

# --- D4: global temporal split on a pair's first listen ----------------------------------
SPLIT_Q1 = 0.8  # t1 = 80th percentile of first_ts
SPLIT_Q2 = 0.9  # t2 = 90th percentile

# --- D11 / B1: K-core ----------------------------------------------------------------------
MIN_USER_TRACKS = 20  # a user needs >= 20 distinct tracks
MIN_TRACK_USERS = 10  # a track needs >= 10 distinct users

# --- D12: cold-item tracks worth crawling ---------------------------------------------------
COLD_MIN_USERS = 3  # heard first after t1 by >= 3 distinct evaluation users

# --- C1: ID resolution ------------------------------------------------------------------------
MBID_DOMINANCE = 0.8  # name -> MBID only if the top MBID covers >= 80% of that name's MBID rows

# --- Dataset names of the RecBole files -------------------------------------------------------
EVAL_NAME = "lastfm1k"  # train/valid/test variant (model selection and evaluation)
FULL_NAME = "lastfm1k_full"  # train+valid+test variant (final model, D24)

# --- KG thresholds (decided 2026-11-04, D31; chosen from the stage 6 degree measurements in stage_6.md) ----
KG_TOP_TAGS = 5  # keep the N highest-count tags per entity
KG_MIN_TAG_COUNT = 10  # Last.fm tag count is 0-100; drop tags below this
KG_MIN_TAG_DEGREE = 3  # D31: tags on 1-2 artists add almost no propagation (-~100 tags, coverage unchanged)
KG_MAX_TAG_DEGREE_FRAC = 0.10  # D14: drop attribute nodes touching > this share of entities
KG_COMMON_TAG_DEGREE_FRAC = 0.02  # D18/D31: boundary between *_common and *_specific tags (common ~59% of tag edges)
KG_SIMILAR_TOP_K = 5  # top-k similar artists kept per artist
KG_SIMILAR_MIN_MATCH = 0.2
KG_SIMILAR_MAX_IN_DEGREE_FRAC = 0.02  # D31: drop similar_to edges into artists with more in-edges than this share of artists
