#!/usr/bin/env python3
"""Run pipeline stage 07 (see docs/dataset/data_processing/stage_7.md). Usage: uv run python scripts/07_export_recbole.py [--help]."""

import sys

from rec_sys_kg.stage7_export import main

if __name__ == "__main__":
    sys.exit(main())
