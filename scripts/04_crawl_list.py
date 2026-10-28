#!/usr/bin/env python3
"""Run pipeline stage 04 (see docs/dataset/data_processing/stage_4.md). Usage: uv run python scripts/04_crawl_list.py [--help]."""

import sys

from rec_sys_kg.stage4_crawl_list import main

if __name__ == "__main__":
    sys.exit(main())
