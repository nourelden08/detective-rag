"""Step 1 - Download the MuSR murder-mystery split into data/raw/.

MuSR (Sprague et al., ICLR 2024) is licensed CC BY 4.0.
We try the Hugging Face CSV first, then fall back to the GitHub JSON release.

Usage (run from the project root, e.g. D:\\detective-rag):
    python scripts/download_musr.py
"""
from __future__ import annotations

import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"

SOURCES = [
    ("murder_mystery.csv",
     "https://huggingface.co/datasets/TAUR-Lab/MuSR/resolve/main/murder_mystery.csv"),
    ("murder_mystery.json",
     "https://raw.githubusercontent.com/Zayne-Sprague/MuSR/main/datasets/murder_mystery.json"),
]


def main() -> int:
    RAW.mkdir(parents=True, exist_ok=True)
    for name, url in SOURCES:
        target = RAW / name
        if target.exists() and target.stat().st_size > 0:
            print(f"[skip] {target} already exists")
            return 0
        try:
            print(f"[get ] {url}")
            urllib.request.urlretrieve(url, target)
            size = target.stat().st_size
            if size < 10_000:
                raise RuntimeError(f"file too small ({size} bytes)")
            print(f"[ok  ] saved {target} ({size:,} bytes)")
            return 0
        except Exception as exc:  # try the next source
            print(f"[fail] {exc}")
            if target.exists():
                target.unlink()
    print("Could not download MuSR from any source. Download one of these by hand "
          "and put it in data/raw/:")
    for name, url in SOURCES:
        print(f"  {name}: {url}")
    return 1


if __name__ == "__main__":
    sys.exit(main())
