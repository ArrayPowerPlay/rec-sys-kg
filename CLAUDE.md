# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project

Music recommendation on the Last.fm-1K dataset (992 users, 19.15M scrobbles) using a knowledge graph and the **LightKG** model (KDD 2025, repo `github.com/1371149/LightKG`, built on RecBole 1.1.1 / PyTorch 2.0.0). Three-person team; the team and docs are Vietnamese-speaking.

**Read `docs/DECISION_LOG.md` first.** It records the decisions already made (labelling policy, split, KG scope) and open ones, and overrides the original plan (a Claude Docs page: https://claude.ai/artifact/U9Hw5ZbNLDA7ZdYYk96v1d, "Kế hoạch triển khai LightKG trên Last.fm-1K"). Ask the user before deciding anything listed under "chờ chốt" or "còn mở".

## Commands

Python is managed with `uv` (`.python-version` 3.11); there are no tests or linter configured yet.

```bash
uv sync                                          # create/refresh .venv
uv run python scripts/download_dataset.py        # first run: download (~670 MB, slow, auto-resumes) + write MANIFEST.json; later runs: verify only
uv run python scripts/download_dataset.py --verify
uv run python scripts/analyze_dataset.py         # EDA -> reports/eda_report.json (builds data/interim/eda.duckdb, ~minutes)
uv run python scripts/analyze_catalog_options.py # K-core / crawl-cost comparison -> reports/catalog_options.json (needs the DuckDB from the step above)

# Data pipeline, one script per stage (code in scripts/0N_*.py with shared helpers in scripts/common/, docs in docs/dataset/data_processing/stage_N.md)
uv run python scripts/01_clean_ids.py      # clean + ID unification (C1)      -> data/interim/stage1_*
uv run python scripts/02_build_pairs.py    # (user, track, first_ts) pairs
uv run python scripts/03_split_kcore.py    # temporal split + K-core, eval and full variants
uv run python scripts/04_crawl_list.py     # T u F u cold-item crawl list
LASTFM_API_KEY=... uv run python scripts/05_crawl_lastfm.py   # artists only (D30), ~1 h from scratch; resumable SQLite cache in data/crawl/
uv run python scripts/06_build_kg.py       # .kg/.link into data/processed/{lastfm1k,lastfm1k_full}/ (KG thresholds decided in D31, evidence in docs/dataset/THRESHOLD.md; 5 relations incl. artist_tag_broad)
uv run python scripts/07_export_recbole.py # .inter files + consistency checks
```

`analyze_dataset.py` reuses `data/interim/eda.duckdb` if it already holds the `scr` table; delete that file (and `.wal`) after changing cleaning logic or `END_DATE`. Heavy queries are run with DuckDB (memory capped at 4 GB); the machine has ~7 GB RAM, so avoid loading the full TSV into pandas.

## Data and layout

- `data/raw/MANIFEST.json` is the dataset version pin (URL, ETag, SHA-256 of the archive and of every extracted file). Never edit by hand; `--repin` only on purpose. The rest of `data/raw` and `data/interim` is git-ignored.
- The archive extracts to `data/raw/lastfm-dataset-1K/userid-timestamp-artid-artname-traid-traname.tsv` (6 tab-separated columns, no header, no quoting) and `userid-profile.tsv`.
- `scripts/0N_*.py` hold the pipeline stages and `scripts/common/` the shared helpers (`config.py`, `utils.py`, `text_norm.py`); `src/rec_sys_kg/` is intentionally empty, reserved for model/training code. `read.py` / `read.ipynb` are scratch. Stages 1–4 were run on real data; 5–7 were only tested on a fake API/synthetic cache until the crawl is done.
- Data quirks found so far: real timeline ends 2009-06-19 (the original plan's "05/05/2009" cutoff is wrong); 2 rows carry bogus years 2010/2013; DuckDB rejects `year` as an unquoted alias.

## Architecture (big picture)

Planned pipeline, owned by three roles and handed over as fixed file formats:

1. **Data (steps 1–5)**: read TSV → clean and unify track/artist IDs (MBID back-fill by normalised name) → collapse scrobbles to `(user, track)` pairs with `first_ts` → global temporal split on `first_ts` (t1 = 80th, t2 = 90th percentile) → K-core on **train only** → RecBole atomic `.train/.valid/.test.inter`.
2. **KG (steps 6–7)**: crawl Last.fm (tags, similar, album) and MusicBrainz (country/decade/type) *only for the post-K-core catalog* (plus agreed cold-item tracks), cached in SQLite; build `lastfm1k.kg` (one-directional triples, ID prefixes `t_ a_ al_ g_ c_ d_ ty_`) and `lastfm1k.link`.
3. **Model (step 8)**: `dataset/lastfm1k/` with 5 atomic files + `yaml/lastfm1k_LightKG.yaml` + an `elif args.dataset == "lastfm1k"` branch in LightKG's `main.py`; the baseline(s) to compare against (at least LightGCN; extra baselines are not a priority per D19) share the same files via `benchmark_filename: ['train','valid','test']`.

Constraints that shape every step and are easy to violate:
- **No leakage**: every statistic (K-core, sessions, tag/co-listen edges) comes from train only; crawl only after filtering.
- Product goal is a web recommender serving existing and brand-new users, including cold-item tracks; the final model is retrained on all data (train+valid+test), so the data pipeline must also emit a `full` variant and the crawl list covers both catalogs (see D24–D26).
- Task is *discovery*: repeat listens are ignored and each pair lives in exactly one split; all first listens are positives (no `play_count` threshold).
- LightKG learns **one scalar pair per relation type (one per direction)** and ignores per-edge weights, so "strong vs weak" must be encoded by thresholds or by splitting relation types. It adds reverse edges itself — do not add them to `.kg`. Users are not KG entities; they link to items only through `.inter`.
- Its architecture is LightGCN-like (linear propagation, degree-normalised), so very high-degree attribute nodes (countries, decades, artist type, generic tags) are the known noise risk.
- Evaluation is full-ranking Recall@K / NDCG@K / MRR; the LightKG paper used random 8:1:1 splits on much smaller data, so its numbers are not directly comparable.
- Set up the LightKG/RecBole environment separately and pin torch 2.0.0 + RecBole 1.1.1 (the upstream repo was tested on Python 3.9); it is not in this project's `pyproject.toml`.
