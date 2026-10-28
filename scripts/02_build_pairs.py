#!/usr/bin/env python3
"""Run pipeline stage 02 (see docs/dataset/data_processing/stage_2.md). Usage: uv run python scripts/02_build_pairs.py [--help]."""

import sys

from rec_sys_kg.stage2_pairs import main

if __name__ == "__main__":
    sys.exit(main())
