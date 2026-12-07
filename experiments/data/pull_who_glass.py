"""Pull WHO GLASS indicators from the Global Health Observatory OData API.

    .venv/bin/python experiments/data/pull_who_glass.py [--raw-dir DIR] [--out-dir DIR] [--skip-download]

Three GHO indicators carry GLASS data at country-year resolution without credentials:
AMR_INFECT_ECOLI (bloodstream E. coli resistant to third-generation cephalosporins, %),
AMR_INFECT_MRSA (bloodstream S. aureus that is MRSA, %) and GLASSAMC_AWARE (share of national
antibiotic consumption in each WHO AWaRe group, %). The raw JSON responses are kept verbatim; the
cleaned CSV is one row per indicator, country, year and (for AWaRe) group. The series run 2016-2024,
below the ten years the calibration needs, so this panel is a reference and is not fitted.
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pull_common import CALIBRATION_DIR, fetch, manifest_entry, write_csv, write_manifest  # noqa: E402

SLUG = "who-glass-gho"
API = "https://ghoapi.azureedge.net/api/"
INDICATORS = ("AMR_INFECT_ECOLI", "AMR_INFECT_MRSA", "GLASSAMC_AWARE")
HEADER = ["indicator", "country_iso3", "who_region", "year", "dimension", "value"]


def parse(doc: dict, indicator: str) -> list[list]:
    rows = []
    for v in doc["value"]:
        if v["SpatialDimType"] != "COUNTRY" or v["NumericValue"] is None:
            continue
        dim = (v["Dim1"] or "").replace("GLASSAMCAWARE_ANTIBIOTICSGROUP_GLASSAMC_AWARE_", "AWARE_")
        rows.append([indicator, v["SpatialDim"], v["ParentLocationCode"], int(v["TimeDim"]), dim, f"{v['NumericValue']:.4f}"])
    return rows


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out-dir", type=Path, default=CALIBRATION_DIR / SLUG)
    p.add_argument("--raw-dir", type=Path, default=None, help="default: <out-dir>/raw")
    p.add_argument("--skip-download", action="store_true")
    a = p.parse_args(argv)
    raw_dir = a.raw_dir or a.out_dir / "raw"
    entries, rows = [], []
    for ind in INDICATORS:
        dest = raw_dir / f"{ind}.json"
        url = API + ind
        if not a.skip_download:
            fetch(url, dest)
        rows.extend(parse(json.loads(dest.read_text(encoding="utf-8")), ind))
        entries.append(manifest_entry(dest, url))
    rows.sort(key=lambda r: (r[0], r[1], r[3], r[4]))
    write_csv(a.out_dir / "who_glass_indicators.csv", HEADER, rows)
    write_manifest(a.out_dir / "raw_manifest.json", "WHO Global Health Observatory, GLASS indicators", entries,
                   {"panel_rows": len(rows)})
    print(f"{len(rows)} rows")
    return 0


if __name__ == "__main__":
    sys.exit(main())
