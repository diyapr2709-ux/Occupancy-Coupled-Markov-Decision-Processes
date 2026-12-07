"""Hospital antimicrobial use by ATC group and indication, and resistance by country, from the ECDC PPS 2022-2023.

    .venv/bin/python experiments/data/pull_ecdc_pps_2022_2023.py [--raw-dir DIR] [--out-dir DIR] [--skip-download]

Two files: the surveillance report (PDF) whose Table 15 gives the distribution of antimicrobials
by ATC fourth-level group as a percentage of all antimicrobials, by treatment indication; and
Annex 2 (XLSX, one sheet per country) whose Table 6 gives, per country, the number of isolates
from healthcare-associated infections tested and resistant for selected microorganism-
antimicrobial combinations. Table 15 is read from the PDF text page by page; a row is kept when
its label ends in an ATC code in parentheses and is followed by exactly eight percentages.
"""

import argparse
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from pull_common import fetch, manifest_entry, write_csv, write_manifest  # noqa: E402
from stewardship_common import STEWARDSHIP_DIR, pdf_pages  # noqa: E402
from spreadsheet import cell_float, read_workbook  # noqa: E402

SLUG = "ecdc-pps-2022-2023"
SITE = "https://www.ecdc.europa.eu/sites/default/files/documents/"
FILES = {
    "report": "healthcare-associated-point-prevalence-survey-acute-care-hospitals-2022-2023.pdf",
    "annex": "healthcare-associated-acute-care-hospitals-point-prevalence-survey-annex-country-summary-sheets-2022-2023.xlsx",
}
INDICATIONS = ["community_infection", "hospital_infection", "ltcf_infection", "surgical_prophylaxis",
               "medical_prophylaxis", "other_indication", "unknown", "total"]
_ROW = re.compile(r"^(?P<label>.+?) \((?P<code>[A-Z][A-Z0-9]+)\) (?P<values>(?:\d+\.\d ){7}\d+\.\d)$")
_SKIP_SHEETS = {"Intro", "Dummy"}


def parse_table15(pages: list[str]) -> tuple[list[list], list[int]]:
    """Rows of Table 15 and the eight column totals ("Number of antimicrobials"), from the report pages."""
    start = next(i for i, text in enumerate(pages) if "Table 15" in text and "Number of antimicrobials" in text)
    rows, totals = [], []
    for text in pages[start:start + 2]:
        for line in text.splitlines():
            line = line.strip()
            if line.startswith("Number of antimicrobials"):
                tokens = line.split()[3:]
                totals = [int(tokens[i] + tokens[i + 1]) for i in range(0, len(tokens), 2)]
            m = _ROW.match(line)
            if m:
                rows.append([m["label"], m["code"]] + [float(v) for v in m["values"].split()])
    if len(totals) != 8 or not rows:
        raise ValueError("Table 15 was not found in the expected layout")
    return rows, totals


def parse_table6(sheets: dict[str, list[list]]) -> list[list]:
    """Per country, the rows of Table 6 (microorganism / resistance marker, isolates, tested, resistant, % resistant)."""
    out = []
    for country, rows in sheets.items():
        if country in _SKIP_SHEETS:
            continue
        for r, row in enumerate(rows):
            if "Microorganism /Resistance" not in [c for c in row if c]:
                continue
            col = row.index("Microorganism /Resistance")
            for below in rows[r + 1:]:
                label = below[col] if col < len(below) else None
                if not label or label.startswith("N=number"):
                    break
                cells = [below[col + k] if col + k < len(below) else None for k in (1, 2, 3, 4)]
                n_isol, n_test, n_r = (cell_float(c) for c in cells[:3])
                pct = cell_float(cells[3])
                out.append([country, label.strip(), label.startswith(" "), int(n_isol), int(n_test), int(n_r),
                            "" if pct is None else round(pct, 1)])
            break
    return out


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out-dir", type=Path, default=STEWARDSHIP_DIR / SLUG)
    p.add_argument("--raw-dir", type=Path, default=None, help="default: <out-dir>/raw")
    p.add_argument("--skip-download", action="store_true")
    a = p.parse_args(argv)
    raw_dir = a.raw_dir or a.out_dir / "raw"
    a.out_dir.mkdir(parents=True, exist_ok=True)
    paths = {k: raw_dir / name for k, name in FILES.items()}
    if not a.skip_download:
        for k, name in FILES.items():
            fetch(SITE + name, paths[k])
    rows, totals = parse_table15(pdf_pages(paths["report"]))
    write_csv(a.out_dir / "antimicrobial_distribution_by_indication.csv",
              ["atc_group_label", "atc_code"] + [f"pct_{c}" for c in INDICATIONS], rows)
    table6 = parse_table6(read_workbook(paths["annex"]))
    write_csv(a.out_dir / "hai_resistance_by_country.csv",
              ["country", "microorganism_resistance", "is_subrow", "n_isolates", "n_tested", "n_resistant", "pct_resistant"], table6)
    write_manifest(a.out_dir / "raw_manifest.json", "ECDC PPS of HAIs and antimicrobial use in European acute care hospitals 2022-2023",
                   [manifest_entry(paths[k], SITE + FILES[k]) for k in FILES],
                   {"table15_number_of_antimicrobials": dict(zip(INDICATIONS, totals)),
                    "table15_rows": len(rows), "table6_rows": len(table6), "table6_countries": len({r[0] for r in table6})})
    print(f"Table 15: {len(rows)} ATC groups; totals {totals}; Table 6: {len(table6)} rows")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
