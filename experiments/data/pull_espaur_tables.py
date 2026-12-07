"""Pull England's ESPAUR 2024-to-2025 data tables: antibiotic consumption by group and setting, and resistance.

    .venv/bin/python experiments/data/pull_espaur_tables.py [--raw-dir DIR] [--out-dir DIR] [--skip-download]

UKHSA publishes the report's reference tables as two workbooks under the Open Government Licence v3.0.
Chapter 3 Table 4 gives total antibiotic consumption in DDD per 1 000 inhabitants per day by antibiotic
group and care setting for 2019-2024; chapter 2 Figures 2.17 and 2.18 give, per year 2019-2024 and
antibiotic, the number of E. coli and K. pneumoniae episodes tested and resistant. Both are written as
long CSVs. The series is six years, below the ten the calibration requires, so this panel is kept as a
descriptive reference and is not fitted.
"""

import argparse
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pull_common import CALIBRATION_DIR, fetch, manifest_entry, write_csv, write_manifest  # noqa: E402
from spreadsheet import cell_float, read_workbook  # noqa: E402

SLUG = "espaur-2024-2025"
FILES = {
    "chapter2": ("ESPAUR-2024-2025-chapter-2-data-tables.xlsx",
                 "https://assets.publishing.service.gov.uk/media/69d651392ea7bc150a394ad9/ESPAUR-2024-2025-chapter-2-data-tables-corrections-figures-2.10-and-2.11.xlsx"),
    "chapter3": ("ESPAUR-2024-to-2025-chapter-3-data-tables.xlsx",
                 "https://assets.publishing.service.gov.uk/media/69d64eb60c6c0aacee394ad1/ESPAUR-2024-to-2025-chapter-3-data-tables-version_3-April-2026.xlsx"),
}
RESISTANCE_SHEETS = {"Figure_2_17": "Escherichia coli", "Figure_2_18": "Klebsiella pneumoniae"}
CONSUMPTION_HEADER = ["antibiotic_group", "setting", "year", "ddd_per_1000_inh_per_day"]
RESISTANCE_HEADER = ["pathogen", "antibiotic", "year", "n_tested", "n_total", "n_resistant", "pct_resistant", "pct_tested"]


def strip_note(label: str) -> str:
    return re.sub(r"\s*\[Note \d+\]\s*", "", label).strip()


def parse_consumption(cells: list[list]) -> list[list]:
    header = cells[2]
    year_cols = [(i, int(h)) for i, h in enumerate(header) if h and re.fullmatch(r"\d{4}", h.strip())]
    rows = []
    for r in cells[3:]:
        if len(r) < 3 or r[0] is None or r[1] is None:
            continue
        for i, year in year_cols:
            value = cell_float(r[i]) if i < len(r) else None
            if value is not None:
                rows.append([strip_note(r[0]), r[1].strip(), year, f"{value:.6f}"])
    return rows


def parse_resistance(cells: list[list], pathogen: str) -> list[list]:
    rows = []
    for r in cells[3:]:
        if len(r) < 7 or r[0] is None or not re.fullmatch(r"\d{4}", str(r[0]).strip()):
            continue
        tested, total, resistant = (cell_float(r[i]) for i in (2, 3, 4))
        pct_r, pct_t = (cell_float(r[i]) for i in (5, 6))
        if None in (tested, total, resistant, pct_r, pct_t):
            continue
        rows.append([pathogen, strip_note(r[1]), int(r[0]), int(tested), int(total), int(resistant),
                     f"{pct_r:.6f}", f"{pct_t:.6f}"])
    return rows


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out-dir", type=Path, default=CALIBRATION_DIR / SLUG)
    p.add_argument("--raw-dir", type=Path, default=None, help="default: <out-dir>/raw")
    p.add_argument("--skip-download", action="store_true")
    a = p.parse_args(argv)
    raw_dir = a.raw_dir or a.out_dir / "raw"
    entries = []
    paths = {}
    for key, (name, url) in FILES.items():
        paths[key] = raw_dir / name
        if not a.skip_download:
            fetch(url, paths[key])
        entries.append(manifest_entry(paths[key], url))

    consumption = parse_consumption(read_workbook(paths["chapter3"])["Table_4"])
    chapter2 = read_workbook(paths["chapter2"])
    resistance = [row for sheet, pathogen in RESISTANCE_SHEETS.items() for row in parse_resistance(chapter2[sheet], pathogen)]
    write_csv(a.out_dir / "espaur_consumption.csv", CONSUMPTION_HEADER, consumption)
    write_csv(a.out_dir / "espaur_resistance.csv", RESISTANCE_HEADER, resistance)
    write_manifest(a.out_dir / "raw_manifest.json",
                   "UKHSA, English surveillance programme for antimicrobial utilisation and resistance (ESPAUR) report 2024 to 2025, data tables",
                   entries, {"consumption_rows": len(consumption), "resistance_rows": len(resistance)})
    print(f"{len(consumption)} consumption rows, {len(resistance)} resistance rows")
    return 0


if __name__ == "__main__":
    sys.exit(main())
