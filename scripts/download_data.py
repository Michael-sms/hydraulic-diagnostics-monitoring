#!/usr/bin/env python
"""Download and unpack the official UCI hydraulic condition-monitoring data.

The script is idempotent: it reuses a verified archive and existing raw files.
The SHA-256 below is for the official release archive fetched on 2026-12-15.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from hydraulic_diag.constants import CACHE_DIR, RAW_DIR, UCI_DATASET


ARCHIVE_NAME = "cms_full.zip"
ARCHIVE_SHA256 = "24128aad2ee45eea7e6b63ebbd9992cdf25d0483a2cebefbfc13bc69079af1f2"
EXPECTED_FILES = [
    "CE.txt",
    "CP.txt",
    "EPS1.txt",
    "FS1.txt",
    "FS2.txt",
    "PS1.txt",
    "PS2.txt",
    "PS3.txt",
    "PS4.txt",
    "PS5.txt",
    "PS6.txt",
    "SE.txt",
    "TS1.txt",
    "TS2.txt",
    "TS3.txt",
    "TS4.txt",
    "VS1.txt",
    "description.txt",
    "documentation.txt",
    "profile.txt",
]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def download(url: str, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".part")
    print(f"Downloading {url}")
    request = urllib.request.Request(url, headers={"User-Agent": "hydraulic-b0/1.0"})
    with urllib.request.urlopen(request, timeout=120) as response, open(
        temporary, "wb"
    ) as handle:
        total = response.headers.get("Content-Length")
        downloaded = 0
        while True:
            block = response.read(1024 * 1024)
            if not block:
                break
            handle.write(block)
            downloaded += len(block)
            if total:
                pct = 100.0 * downloaded / int(total)
                print(f"\r  {downloaded / 1024**2:7.1f} MB  ({pct:5.1f}%)", end="")
        print()
    temporary.replace(destination)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive-dir", type=Path, default=CACHE_DIR.parent / "_download")
    parser.add_argument("--raw-dir", type=Path, default=RAW_DIR)
    parser.add_argument("--force", action="store_true", help="download again even if archive exists")
    args = parser.parse_args()
    archive = args.archive_dir / ARCHIVE_NAME
    raw_dir = args.raw_dir
    url = UCI_DATASET["archive_url"]
    raw_dir.mkdir(parents=True, exist_ok=True)
    args.archive_dir.mkdir(parents=True, exist_ok=True)

    if args.force:
        archive.unlink(missing_ok=True)
    if not archive.exists():
        download(url, archive)
    actual_hash = sha256_file(archive)
    if actual_hash.lower() != ARCHIVE_SHA256:
        archive.unlink(missing_ok=True)
        raise SystemExit(
            "Downloaded archive SHA-256 does not match the official release checksum. "
            "The partial file was removed; please retry."
        )
    print(f"Archive verified: {archive} ({archive.stat().st_size / 1024**2:.1f} MB)")

    missing_raw = [name for name in EXPECTED_FILES if not (raw_dir / name).exists()]
    if missing_raw:
        print(f"Extracting archive to {raw_dir}")
        with zipfile.ZipFile(archive) as zf:
            zf.extractall(raw_dir)
    else:
        print("Raw files already exist; skipping extraction.")

    missing_after = [name for name in EXPECTED_FILES if not (raw_dir / name).exists()]
    if missing_after:
        raise SystemExit(f"Archive extraction is incomplete; missing: {missing_after}")
    print(f"Data ready under {raw_dir} ({len(EXPECTED_FILES)} files).")
    (args.archive_dir / "download_meta.json").write_text(
        json.dumps(
            {
                "dataset": UCI_DATASET,
                "archive": str(archive),
                "archive_sha256": actual_hash,
                "archive_size_bytes": archive.stat().st_size,
                "raw_dir": str(raw_dir),
                "n_files": len(EXPECTED_FILES),
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
