"""Statewide cumulative antibiogram of Massachusetts acute care hospitals, 2019-2022, from the published Word reports.

    .venv/bin/python experiments/data/pull_massachusetts_antibiogram.py [--raw-dir DIR] [--out-dir DIR] [--skip-download]

Each annual report carries two tables (Gram-negative and Gram-positive organisms). An
organism takes two table rows: the first holds the organism, its total isolate count and the
percentage of isolates susceptible to each drug; the second holds the number of isolates
tested for each drug. "R" marks intrinsic resistance (not tested), "__" a combination not
reported. The 2017 and 2018 reports present the same data as figures only and are downloaded
for the record but not parsed.
"""

import argparse
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from pull_common import fetch, manifest_entry, write_csv, write_manifest  # noqa: E402
from stewardship_common import STEWARDSHIP_DIR, docx_tables  # noqa: E402

SLUG = "massachusetts-antibiogram"
URLS = {
    2017: "https://www.mass.gov/doc/2017-statewide-antibiogram-report/download",
    2018: "https://www.mass.gov/doc/2018-statewide-antibiogram-report/download",
    2019: "https://www.mass.gov/doc/2019-statewide-antibiogram-report-docx/download",
    2020: "https://www.mass.gov/doc/2020-statewide-antibiogram-report-docx/download",
    2021: "https://www.mass.gov/doc/2021-statewide-antibiogram-report-docx/download",
    2022: "https://www.mass.gov/doc/2022-statewide-antibiogram-report-docx/download",
}
PARSED_YEARS = (2019, 2020, 2021, 2022)
_MARKERS = "†£¥€§*"  # footnote marks printed after some drug names


def split_marker(label: str) -> tuple[str, str]:
    marker = "".join(ch for ch in label if ch in _MARKERS)
    return "".join(ch for ch in label if ch not in _MARKERS).strip(), marker


def parse_report(tables: list[list[list[str]]], year: int) -> tuple[list[list], int]:
    """Rows (year, gram, organism, drug, marker, pct susceptible, n tested, n isolates, intrinsic R) and the count of malformed pairs."""
    rows, malformed = [], 0
    for table in tables[:2]:
        header_at = next(i for i, r in enumerate(table) if r and r[0].startswith("Gram-"))
        header = table[header_at]
        gram = "negative" if "Negative" in header[0] else "positive"
        drugs = [split_marker(h) for h in header[2:]]
        body = table[header_at + 1:]
        for first, second in zip(body[::2], body[1::2]):
            if len(first) != len(header) or len(second) != len(header) or not first[0] or second[0]:
                malformed += 1
                continue
            organism, n_isolates = first[0].strip(), int(first[1])
            for (drug, marker), pct, tested in zip(drugs, first[2:], second[2:]):
                if pct in ("", "__"):
                    continue
                intrinsic = pct == "R"
                if not intrinsic and not re.fullmatch(r"\d{1,3}", pct):
                    raise ValueError(f"{year} {organism} {drug}: unexpected cell {pct!r}")
                rows.append([year, gram, organism, drug, marker, "" if intrinsic else int(pct),
                             int(tested) if tested.isdigit() else "", n_isolates, intrinsic])
    return rows, malformed


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out-dir", type=Path, default=STEWARDSHIP_DIR / SLUG)
    p.add_argument("--raw-dir", type=Path, default=None, help="default: <out-dir>/raw")
    p.add_argument("--skip-download", action="store_true")
    a = p.parse_args(argv)
    raw_dir = a.raw_dir or a.out_dir / "raw"
    a.out_dir.mkdir(parents=True, exist_ok=True)
    rows, entries, malformed = [], [], {}
    for year, url in URLS.items():
        path = raw_dir / f"ma-antibiogram-{year}.docx"
        if not a.skip_download:
            fetch(url, path)
        parsed = year in PARSED_YEARS
        if parsed:
            year_rows, malformed[year] = parse_report(docx_tables(path), year)
            rows.extend(year_rows)
        entries.append(manifest_entry(path, url, year=year, parsed=parsed))
    write_csv(a.out_dir / "percent_susceptible.csv",
              ["year", "gram", "organism", "drug", "footnote_marker", "percent_susceptible", "n_tested", "n_isolates", "intrinsic_resistance"], rows)
    # cells printed with more isolates tested than the organism has isolates: kept as printed, listed here
    anomalies = [{"year": r[0], "gram": r[1], "organism": r[2], "drug": r[3], "n_tested": r[6], "n_isolates": r[7]}
                 for r in rows if r[6] != "" and r[6] > r[7]]
    write_manifest(a.out_dir / "raw_manifest.json", "Massachusetts Department of Public Health statewide antibiogram reports", entries,
                   {"rows": len(rows), "malformed_row_pairs": malformed, "tested_exceeds_isolates": anomalies})
    print(f"{len(rows)} rows; malformed pairs {malformed}; tested exceeds isolates in {len(anomalies)} cells")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
