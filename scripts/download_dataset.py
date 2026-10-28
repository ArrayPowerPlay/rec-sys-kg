#!/usr/bin/env python3
"""Download the Last.fm-1K dataset into data/raw/ and pin its version in MANIFEST.json.

Purpose
-------
Make the raw data reproducible. The first run downloads the official archive,
extracts it, and records everything that identifies this exact version (source
URL, HTTP validators, archive size + SHA-256, every extracted file's size,
SHA-256 and line count) in ``data/raw/MANIFEST.json``. Every later run only
*verifies* the files on disk against that manifest, so a silently changed or
corrupted dataset is detected instead of leaking into experiments.

Usage
-----
    python scripts/download_dataset.py            # download (if needed) + verify
    python scripts/download_dataset.py --verify   # verify only, never download
    python scripts/download_dataset.py --repin    # re-create MANIFEST.json (deliberate!)

Only the Python standard library is used.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import tarfile
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

DATASET_NAME = "lastfm-dataset-1K"
ARCHIVE_URL = "https://mtg.upf.edu/static/datasets/last.fm/lastfm-dataset-1K.tar.gz"
CITATION = (
    "O. Celma, Music Recommendation and Discovery - The Long Tail, Long Fail, "
    "and Long Play in the Digital Music Space. Springer, 2010."
)
PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = PROJECT_ROOT / "data" / "raw"
ARCHIVE_PATH = RAW_DIR / "lastfm-dataset-1K.tar.gz"
# The archive already contains a top-level ``lastfm-dataset-1K/`` folder, so it is
# extracted into RAW_DIR itself (extracting into EXTRACT_DIR would nest the name twice).
EXTRACT_DIR = RAW_DIR / DATASET_NAME
MANIFEST_PATH = RAW_DIR / "MANIFEST.json"
CHUNK = 1 << 20  # 1 MiB


def sha256_of(path: Path) -> str:
    """Return the hex SHA-256 digest of a file, read in 1 MiB chunks."""
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(CHUNK):
            digest.update(chunk)
    return digest.hexdigest()


def count_lines(path: Path) -> int:
    """Count newline-terminated lines in a file (binary scan, encoding-agnostic)."""
    n = 0
    with path.open("rb") as fh:
        while chunk := fh.read(CHUNK):
            n += chunk.count(b"\n")
    return n


def file_record(path: Path, base: Path) -> dict:
    """Describe one file for the manifest: path relative to ``base``, size, SHA-256, line count."""
    return {
        "path": path.relative_to(base).as_posix(),
        "bytes": path.stat().st_size,
        "sha256": sha256_of(path),
        "lines": count_lines(path),
    }


def download(url: str, dest: Path, retries: int = 50) -> dict:
    """Download ``url`` to ``dest``, retrying and resuming after network errors.

    The server is slow and read timeouts are common, so each failure simply
    resumes from the partial ``.part`` file. Returns the HTTP validators of
    the last successful response for pinning in the manifest.
    """
    for attempt in range(1, retries + 1):
        try:
            return _download_once(url, dest)
        except (OSError, TimeoutError) as exc:  # URLError, socket timeouts, resets
            print(f"\n  network error ({exc!r}); retry {attempt}/{retries} ...", flush=True)
            time.sleep(min(5 * attempt, 30))
    sys.exit("Download failed after repeated retries.")


def _download_once(url: str, dest: Path) -> dict:
    """Single download attempt, resuming from ``dest.part`` if it exists."""
    part = dest.with_suffix(dest.suffix + ".part")
    offset = part.stat().st_size if part.exists() else 0
    req = urllib.request.Request(url, headers={"User-Agent": "rec-sys-kg-dataset-fetch/1.0"})
    if offset:
        req.add_header("Range", f"bytes={offset}-")
    with urllib.request.urlopen(req, timeout=60) as resp:
        info = {
            "etag": resp.headers.get("ETag"),
            "last_modified": resp.headers.get("Last-Modified"),
            "content_length": None,
        }
        if offset and resp.status != 206:  # server ignored Range: start over
            offset = 0
        length = resp.headers.get("Content-Length")
        total = int(length) + offset if length else None
        info["content_length"] = total
        done = offset
        with part.open("ab" if offset else "wb") as out:
            while chunk := resp.read(CHUNK):
                out.write(chunk)
                done += len(chunk)
                if total:
                    print(f"\r  {done / 1e6:8.1f} / {total / 1e6:.1f} MB", end="", flush=True)
    print()
    part.rename(dest)
    return info


def safe_extract(archive: Path, target: Path) -> None:
    """Extract a tar.gz into ``target``, refusing any member that would escape it.

    Members keep their archive paths, so ``target`` must be the directory that
    should *contain* ``lastfm-dataset-1K/`` (i.e. ``RAW_DIR``).
    """
    target.mkdir(parents=True, exist_ok=True)
    root = target.resolve()
    with tarfile.open(archive, "r:gz") as tar:
        for member in tar.getmembers():
            if not (root / member.name).resolve().is_relative_to(root):
                sys.exit(f"Refusing unsafe path in archive: {member.name}")
        tar.extractall(target, filter="data")


def build_manifest(http_info: dict) -> dict:
    """Create a fresh manifest from the archive and extracted files on disk."""
    files = [file_record(p, RAW_DIR) for p in sorted(EXTRACT_DIR.rglob("*")) if p.is_file()]
    return {
        "dataset": DATASET_NAME,
        "description": "Last.fm 1K users: full listening histories (scrobbles) of 992 users, 2005-05/2009.",
        "homepage": "http://ocelma.net/MusicRecommendationDataset/lastfm-1K.html",
        "citation": CITATION,
        "source_url": ARCHIVE_URL,
        "pinned_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "http": http_info,
        "archive": {
            "path": ARCHIVE_PATH.relative_to(RAW_DIR).as_posix(),
            "bytes": ARCHIVE_PATH.stat().st_size,
            "sha256": sha256_of(ARCHIVE_PATH),
        },
        "extracted_files": files,
    }


def verify(manifest: dict) -> bool:
    """Check archive and extracted files against the manifest; print every mismatch."""
    ok = True
    arch = manifest["archive"]
    if ARCHIVE_PATH.exists():
        if sha256_of(ARCHIVE_PATH) != arch["sha256"]:
            print(f"MISMATCH archive sha256: {ARCHIVE_PATH.name}")
            ok = False
    else:
        print(f"note: archive {ARCHIVE_PATH.name} not on disk (extracted files still checked)")
    for rec in manifest["extracted_files"]:
        path = RAW_DIR / rec["path"]
        if not path.exists():
            print(f"MISSING  {rec['path']}")
            ok = False
        elif path.stat().st_size != rec["bytes"] or sha256_of(path) != rec["sha256"]:
            print(f"MISMATCH {rec['path']}")
            ok = False
        else:
            print(f"ok       {rec['path']} ({rec['lines']:,} lines)")
    return ok


def main() -> int:
    """CLI entry point: download + pin on first run, verify afterwards."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--verify", action="store_true", help="verify only; never download")
    ap.add_argument("--repin", action="store_true", help="overwrite MANIFEST.json from files on disk")
    args = ap.parse_args()
    RAW_DIR.mkdir(parents=True, exist_ok=True)

    if MANIFEST_PATH.exists() and not args.repin:
        manifest = json.loads(MANIFEST_PATH.read_text())
        if not EXTRACT_DIR.exists() and not args.verify:
            print("Extracted data missing; restoring from archive/URL ...")
            if not ARCHIVE_PATH.exists():
                download(manifest["source_url"], ARCHIVE_PATH)
            if sha256_of(ARCHIVE_PATH) != manifest["archive"]["sha256"]:
                sys.exit("Archive SHA-256 differs from MANIFEST.json: upstream changed or download corrupt.")
            safe_extract(ARCHIVE_PATH, RAW_DIR)
        return 0 if verify(manifest) else 1

    if args.verify:
        sys.exit("No MANIFEST.json to verify against.")

    http_info = {}
    if not ARCHIVE_PATH.exists():
        print(f"Downloading {ARCHIVE_URL}")
        http_info = download(ARCHIVE_URL, ARCHIVE_PATH)
    if not EXTRACT_DIR.exists():
        print("Extracting ...")
        safe_extract(ARCHIVE_PATH, RAW_DIR)
    print("Hashing files and writing MANIFEST.json ...")
    manifest = build_manifest(http_info)
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
    print(f"Pinned {len(manifest['extracted_files'])} files -> {MANIFEST_PATH}")
    return 0 if verify(manifest) else 1


if __name__ == "__main__":
    sys.exit(main())
