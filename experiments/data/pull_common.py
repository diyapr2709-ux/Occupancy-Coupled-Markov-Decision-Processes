"""Shared pieces of the data-pull scripts: fetching, hashing, CSV writing and the raw-file manifest.

Every pull writes two things under data/calibration/<slug>/: the cleaned panel as CSV and
raw_manifest.json, which records each raw download's URL, access date, byte size and SHA-256.
The raw downloads themselves go to data/calibration/<slug>/raw/, which is not committed: the
manifest pins what was fetched, and tests recompute the hashes whenever the raw files are present.
"""

import csv
import datetime as dt
import hashlib
import json
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CALIBRATION_DIR = ROOT / "data" / "calibration"
USER_AGENT = "ocmdp-data-pull/1.0 (+https://github.com; research data pull)"


def today() -> str:
    return dt.date.today().isoformat()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch(url: str, dest: Path, data: bytes | None = None, headers: dict | None = None, timeout: int = 300) -> Path:
    """GET (or POST when `data` is given) `url` and write the body to `dest`. Returns `dest`."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(url, data=data, headers={"User-Agent": USER_AGENT, **(headers or {})})
    with urllib.request.urlopen(req, timeout=timeout) as resp, open(dest, "wb") as out:
        while True:
            chunk = resp.read(1 << 20)
            if not chunk:
                break
            out.write(chunk)
    return dest


def write_csv(path: Path, header: list[str], rows: list[list]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(header)
        w.writerows(rows)


def read_csv(path: Path) -> list[dict]:
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def write_manifest(path: Path, source: str, entries: list[dict], notes: dict | None = None) -> None:
    """entries: one dict per raw file with keys file, url, sha256, bytes (and anything else worth pinning)."""
    doc = {"source": source, "access_date": today(), "raw_files": entries, **(notes or {})}
    path.write_text(json.dumps(doc, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")


def manifest_entry(path: Path, url: str, **extra) -> dict:
    return {"file": path.name, "url": url, "sha256": sha256_file(path), "bytes": path.stat().st_size, **extra}
