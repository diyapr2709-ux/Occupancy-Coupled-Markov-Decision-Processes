"""Pull ESAC-Net antimicrobial consumption by ATC group from ECDC's downloadable report tables.

    .venv/bin/python experiments/data/pull_esac_net_tables.py [--raw-dir DIR] [--out-dir DIR] [--skip-download]

The ESAC-Net interactive dashboard (https://amc.ecdc.europa.eu/) is a Power BI embed with no export
endpoint reachable without a browser session, so the open route is the workbook ECDC publishes beside
the Annual Epidemiological Report for 2022: tables D1-D16 give, per country and year 2013-2022, the
consumption of each ATC level-3 group (J01A, J01C, J01D, J01E, J01F, J01M, J01X) in the community
sector and the hospital sector, plus carbapenems (J01DH) and polymyxins (J01XB) in hospitals, in DDD
per 1 000 inhabitants per day. The cleaned panel is one row per country, sector, ATC group and year.
Aggregate rows (EU/EEA means), footnotes and trend columns are dropped; country labels carrying
footnote markers are normalised to the plain country name and mapped to the EARS-Net country codes.
"""

import argparse
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pull_common import CALIBRATION_DIR, fetch, manifest_entry, write_csv, write_manifest  # noqa: E402
from spreadsheet import cell_float, read_workbook  # noqa: E402

SLUG = "esac-net-aer-2022"
URL = "https://www.ecdc.europa.eu/sites/default/files/documents/antimicrobial-resistance-ESAC-Net-report-downloadable-tables-2022.xlsx"
FILE = "antimicrobial-resistance-ESAC-Net-report-downloadable-tables-2022.xlsx"
SHEET_PATTERN = re.compile(r"^D\d+_(J01[A-Z]{1,2})_(AC|HC)$")
SECTORS = {"AC": "community", "HC": "hospital"}
COUNTRY_CODES = {
    "Austria": "AT", "Belgium": "BE", "Bulgaria": "BG", "Croatia": "HR", "Cyprus": "CY", "Czechia": "CZ",
    "Denmark": "DK", "Estonia": "EE", "Finland": "FI", "France": "FR", "Germany": "DE", "Greece": "EL",
    "Hungary": "HU", "Iceland": "IS", "Ireland": "IE", "Italy": "IT", "Latvia": "LV", "Lithuania": "LT",
    "Luxembourg": "LU", "Malta": "MT", "Netherlands": "NL", "Norway": "NO", "Poland": "PL", "Portugal": "PT",
    "Romania": "RO", "Slovakia": "SK", "Slovenia": "SI", "Spain": "ES", "Sweden": "SE", "United Kingdom": "UK",
}
HEADER = ["country_code", "country", "sector", "atc_group", "year", "ddd_per_1000_inh_per_day"]


def plain_country(label: str) -> str | None:
    """'Finland (a)', 'Spain†' and 'Portugal ' are country rows; 'EU/EEA* ' and footnote text are not."""
    name = re.sub(r"\s*\([a-z]\)\s*$", "", label).strip().rstrip("†*").strip()
    return name if name in COUNTRY_CODES else None


def parse_workbook(path: Path) -> list[list]:
    rows: list[list] = []
    for sheet, cells in read_workbook(path).items():
        m = SHEET_PATTERN.match(sheet)
        if not m:
            continue
        group, sector = m.group(1), SECTORS[m.group(2)]
        header = cells[1]
        year_cols = [(i, int(h)) for i, h in enumerate(header) if h and re.fullmatch(r"\d{4}", h.strip())]
        for r in cells[2:]:
            if not r or r[0] is None:
                continue
            country = plain_country(str(r[0]))
            if country is None:
                continue
            for i, year in year_cols:
                value = cell_float(r[i]) if i < len(r) else None
                if value is not None:
                    rows.append([COUNTRY_CODES[country], country, sector, group, year, f"{value:.4f}"])
    rows.sort(key=lambda x: (x[0], x[2], x[3], x[4]))
    return rows


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out-dir", type=Path, default=CALIBRATION_DIR / SLUG)
    p.add_argument("--raw-dir", type=Path, default=None, help="default: <out-dir>/raw")
    p.add_argument("--skip-download", action="store_true")
    a = p.parse_args(argv)
    raw = (a.raw_dir or a.out_dir / "raw") / FILE
    if not a.skip_download:
        fetch(URL, raw)
    rows = parse_workbook(raw)
    write_csv(a.out_dir / "esac_net_consumption.csv", HEADER, rows)
    write_manifest(a.out_dir / "raw_manifest.json",
                   "ECDC, Antimicrobial consumption in the EU/EEA (ESAC-Net) - Annual Epidemiological Report for 2022, downloadable tables",
                   [manifest_entry(raw, URL)], {"panel_rows": len(rows)})
    print(f"{len(rows)} rows")
    return 0


if __name__ == "__main__":
    sys.exit(main())
