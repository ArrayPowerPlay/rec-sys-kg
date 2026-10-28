#!/usr/bin/env python3
"""Run pipeline stage 01 (see docs/dataset/data_processing/stage_1.md). Usage: uv run python scripts/01_clean_ids.py [--help]."""

import sys

from rec_sys_kg.stage1_clean import main

if __name__ == "__main__":
    sys.exit(main())
