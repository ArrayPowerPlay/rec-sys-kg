#!/usr/bin/env python3
"""Run pipeline stage 06 (see docs/dataset/data_processing/stage_6.md). Usage: uv run python scripts/06_build_kg.py [--help]."""

import sys

from rec_sys_kg.stage6_build_kg import main

if __name__ == "__main__":
    sys.exit(main())
