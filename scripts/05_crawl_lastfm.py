#!/usr/bin/env python3
"""Run pipeline stage 05 (see docs/dataset/data_processing/stage_5.md). Usage: uv run python scripts/05_crawl_lastfm.py [--help]."""

import sys

from rec_sys_kg.stage5_crawl import main

if __name__ == "__main__":
    sys.exit(main())
