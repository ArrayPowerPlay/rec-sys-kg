#!/usr/bin/env python3
"""Run pipeline stage 03 (see docs/dataset/data_processing/stage_3.md). Usage: uv run python scripts/03_split_kcore.py [--help]."""

import sys

from rec_sys_kg.stage3_split import main

if __name__ == "__main__":
    sys.exit(main())
