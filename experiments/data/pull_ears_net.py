"""Pull EARS-Net resistance counts from the ECDC Surveillance Atlas web service and write the cleaned panel.

    .venv/bin/python experiments/data/pull_ears_net.py [--raw-dir DIR] [--out-dir DIR] [--skip-download]

The Atlas page (https://atlas.ecdc.europa.eu/public/index.aspx) is driven by a REST service at
AtlasService/rest/. Its CSV export is the POST endpoint post/GetMeasuresResultsExportText with the
same JSON body the page's export dialog sends; this script calls it once per pathogen|antimicrobial
population of the "Antimicrobial resistance" health topic of the current dataset, with every country
and every year, and keeps the returned CSV text verbatim as the raw download. The cleaned panel has
one row per country, pathogen, antimicrobial group and year, with the isolate counts and the
resistant percentage as exported. Populations whose indicators are data-quality measures rather than
S/I/R counts are left out.
"""

import argparse
import csv
import io
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pull_common import CALIBRATION_DIR, fetch, manifest_entry, write_csv, write_manifest  # noqa: E402

SLUG = "ears-net"
SERVICE = "https://atlas.ecdc.europa.eu/public/AtlasService/rest/"
DATASET_ID = 27  # CURRENT.GENERAL, the dataset the public page loads by default
HEALTH_TOPIC_ID = 4  # Antimicrobial resistance
GEO_LEVEL = "2"  # country
TIME_UNIT = "Y"
# Every country code the Atlas returned for the E. coli tested-isolates measure over 2000-2025.
COUNTRIES = ("AT,BE,BG,CY,CZ,DE,DK,EE,EL,ES,FI,FR,HR,HU,IE,IS,IT,LI,LT,LU,LV,MT,NL,NO,PL,PT,RO,SE,SI,SK,UK")

INDICATOR_COLUMNS = {
    "Total tested isolates": "n_tested",
    "R - resistant isolates": "n_resistant",
    "I - 'susceptible, increased exposure' isolates": "n_intermediate",
    "S - susceptible isolates": "n_susceptible",
    "R - resistant isolates, percentage": "pct_resistant",
}
HEADER = ["country_code", "country", "pathogen", "antimicrobial_group", "year",
          "n_tested", "n_resistant", "n_intermediate", "n_susceptible", "pct_resistant"]


def get_json(path: str, dest: Path) -> dict:
    fetch(SERVICE + path, dest)
    return json.loads(dest.read_text(encoding="utf-8"))


def population_file_name(population: str) -> str:
    return re.sub(r"[^A-Za-z0-9]+", "_", population).strip("_") + ".csv"


def export_population(population: str, dest: Path) -> None:
    body = json.dumps({
        "healthTopicId": HEALTH_TOPIC_ID, "datasetId": DATASET_ID, "measurePopulation": population,
        "measureIds": "", "measureTypes": "I,Q", "timeCodes": "", "geoCodes": COUNTRIES,
        "geoLevel": GEO_LEVEL, "timeUnit": TIME_UNIT, "isPivotByTimePeriod": False,
    }).encode("utf-8")
    tmp = dest.with_suffix(".json")
    fetch(SERVICE + "post/GetMeasuresResultsExportText", tmp, data=body,
          headers={"Content-Type": "application/json; charset=utf-8"})
    text = json.loads(tmp.read_text(encoding="utf-8"))["GetMeasuresResultsExportTextResult"]
    dest.write_text(text, encoding="utf-8")
    tmp.unlink()


def parse_export(text: str) -> tuple[list[list], set[str]]:
    """Pivot the Atlas long CSV to one row per country-year; returns rows and the indicators not mapped."""
    rows: dict[tuple, dict] = {}
    unmapped: set[str] = set()
    for rec in csv.DictReader(io.StringIO(text)):
        column = INDICATOR_COLUMNS.get(rec["Indicator"].strip())
        if column is None:
            unmapped.add(rec["Indicator"].strip())
            continue
        pathogen, group = rec["Population"].split("|", 1)
        key = (rec["RegionCode"], rec["RegionName"], pathogen, group, int(rec["Time"]))
        try:
            value = float(rec["NumValue"])
        except ValueError:  # the Atlas writes "-" for values it did not calculate
            continue
        rows.setdefault(key, {})[column] = value
    out = []
    for key, vals in sorted(rows.items()):
        if "n_tested" not in vals:
            continue
        out.append([*key[:4], key[4],
                    int(vals["n_tested"]),
                    int(vals["n_resistant"]) if "n_resistant" in vals else "",
                    int(vals["n_intermediate"]) if "n_intermediate" in vals else "",
                    int(vals["n_susceptible"]) if "n_susceptible" in vals else "",
                    f"{vals['pct_resistant']:.6f}" if "pct_resistant" in vals else ""])
    return out, unmapped


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out-dir", type=Path, default=CALIBRATION_DIR / SLUG)
    p.add_argument("--raw-dir", type=Path, default=None, help="default: <out-dir>/raw")
    p.add_argument("--skip-download", action="store_true", help="rebuild the panel from raw files already present")
    a = p.parse_args(argv)
    raw = a.raw_dir or a.out_dir / "raw"
    raw.mkdir(parents=True, exist_ok=True)

    pop_file = raw / "populations.json"
    if not a.skip_download:
        get_json(f"GetPopulationsForHealthTopicAndDataset?datasetId={DATASET_ID}&healthtopicId={HEALTH_TOPIC_ID}", pop_file)
    populations = [x["Label"] for x in json.loads(pop_file.read_text(encoding="utf-8"))["Populations"]]

    entries = [manifest_entry(pop_file, SERVICE + "GetPopulationsForHealthTopicAndDataset")]
    panel: list[list] = []
    skipped: dict[str, list[str]] = {}
    for population in populations:
        dest = raw / population_file_name(population)
        if not a.skip_download:
            export_population(population, dest)
            print(f"fetched {population}: {dest.stat().st_size} bytes", file=sys.stderr)
        rows, unmapped = parse_export(dest.read_text(encoding="utf-8"))
        entries.append(manifest_entry(dest, SERVICE + "post/GetMeasuresResultsExportText", population=population))
        if rows:
            panel.extend(rows)
        else:
            skipped[population] = sorted(unmapped)
    panel.sort(key=lambda r: (r[2], r[3], r[0], r[4]))
    write_csv(a.out_dir / "ears_net_resistance.csv", HEADER, panel)
    write_manifest(a.out_dir / "raw_manifest.json", "ECDC Surveillance Atlas of Infectious Diseases, EARS-Net", entries,
                   {"dataset_id": DATASET_ID, "health_topic_id": HEALTH_TOPIC_ID, "countries": COUNTRIES.split(","),
                    "populations_without_sir_counts": skipped, "panel_rows": len(panel)})
    print(f"{len(panel)} rows from {len(populations) - len(skipped)} populations; skipped {sorted(skipped)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
