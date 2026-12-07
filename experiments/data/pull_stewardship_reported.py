"""Stewardship effect sizes and the AMR-UTI cohort description, as reported by their papers.

    .venv/bin/python experiments/data/pull_stewardship_reported.py [--raw-dir DIR] [--out-dir DIR] [--skip-download]

Nothing here is a measurement of ours. Two kinds of record are kept apart from runs/:

* reported_effects.csv: numbers transcribed from abstracts and open article pages, each with
  the sentence it comes from. The script checks every quote against the raw text it was
  taken from, so a transcription that drifts from its source fails the pull.
* amr_uti_cohort_reported.csv: Table 1 of the AMR-UTI paper's author manuscript (resistance
  prevalence, prior resistance and the empiric prescription chosen, per drug and cohort),
  parsed from the PMC page. The per-specimen dataset itself is credentialed on PhysioNet and
  is not pulled.

Raw files are Europe PMC search responses (abstracts) and PMC article pages.
"""

import argparse
import json
import re
import sys
from pathlib import Path
from urllib.parse import quote

sys.path.insert(0, str(Path(__file__).resolve().parent))

from pull_common import fetch, manifest_entry, write_csv, write_manifest  # noqa: E402
from stewardship_common import STEWARDSHIP_DIR, html_tables  # noqa: E402

SLUG = "stewardship-effects-reported"
EPMC = "https://www.ebi.ac.uk/europepmc/webservices/rest/search?query={q}&resultType=core&format=json"
RAW = {
    "van_duijn_2018": ("epmc_van_duijn_2018.json", EPMC.format(q=quote('DOI:"10.1016/S1473-3099(18)30056-2"'))),
    "baur_2017": ("epmc_baur_2017.json", EPMC.format(q=quote('DOI:"10.1016/S1473-3099(17)30325-0"'))),
    "versporten_2018": ("epmc_versporten_2018.json", EPMC.format(q=quote('DOI:"10.1016/S2214-109X(18)30186-4"'))),
    "bergstrom_2004": ("PMC516561.html", "https://pmc.ncbi.nlm.nih.gov/articles/PMC516561/"),
    "kanjilal_2020": ("PMC9527766.html", "https://pmc.ncbi.nlm.nih.gov/articles/PMC9527766/"),
    "pauwels_2021": ("PMC8120336.html", "https://pmc.ncbi.nlm.nih.gov/articles/PMC8120336/"),
}
CITATIONS = {
    "van_duijn_2018": "van Duijn et al. The effects of antibiotic cycling and mixing on antibiotic resistance in intensive care units: a cluster-randomised crossover trial. Lancet Infect Dis 18(4):401-409 (2018). doi:10.1016/S1473-3099(18)30056-2",
    "baur_2017": "Baur et al. Effect of antibiotic stewardship on the incidence of infection and colonisation with antibiotic-resistant bacteria and Clostridium difficile infection: a systematic review and meta-analysis. Lancet Infect Dis 17(9):990-1001 (2017). doi:10.1016/S1473-3099(17)30325-0",
    "versporten_2018": "Versporten et al. Antimicrobial consumption and resistance in adult hospital inpatients in 53 countries: results of an internet-based global point prevalence survey. Lancet Glob Health 6(6):e619-e629 (2018). doi:10.1016/S2214-109X(18)30186-4",
    "bergstrom_2004": "Bergstrom, Lo, Lipsitch. Ecological theory suggests that antimicrobial cycling will not reduce antimicrobial resistance in hospitals. PNAS 101(36):13285-13290 (2004). doi:10.1073/pnas.0402298101",
    "kanjilal_2020": "Kanjilal et al. A decision algorithm to promote outpatient antimicrobial stewardship for uncomplicated urinary tract infection. Sci Transl Med 12(568):eaay5067 (2020). doi:10.1126/scitranslmed.aay5067",
    "pauwels_2021": "Pauwels et al. Hospital antibiotic prescribing patterns in adult patients according to the WHO Access, Watch and Reserve classification (AWaRe): results from a worldwide point prevalence survey in 69 countries. J Antimicrob Chemother 76(6):1614-1624 (2021). doi:10.1093/jac/dkab050",
}
# (source, quantity, value, ci_low, ci_high, unit, quote): the quote must occur verbatim in the raw text
EFFECTS = [
    ("van_duijn_2018", "composite ARB prevalence, cycling", 23, "", "", "percent of patients (168/745)",
     "Mean prevalence of the composite primary endpoint was 23% (168/745) during cycling and 22% (184/853) during mixing (p=0·64)"),
    ("van_duijn_2018", "composite ARB prevalence, mixing", 22, "", "", "percent of patients (184/853)",
     "Mean prevalence of the composite primary endpoint was 23% (168/745) during cycling and 22% (184/853) during mixing (p=0·64)"),
    ("van_duijn_2018", "adjusted incidence rate ratio, mixing versus cycling", 1.039, 0.837, 1.291, "ratio",
     "adjusted incidence rate ratio during mixing of 1·039 (95% CI 0·837-1·291; p=0·73)"),
    ("van_duijn_2018", "cycling period", 6, "", "", "weeks", "as preferred empirical treatment during 6-week periods (cycling)"),
    ("van_duijn_2018", "intervention period", 9, "", "", "months", "Cycling or mixing was applied for 9 months"),
    ("baur_2017", "incidence ratio, multidrug-resistant Gram-negative bacteria, after stewardship", 0.49, 0.35, 0.68, "ratio",
     "multidrug-resistant Gram-negative bacteria (51% reduction; IR 0·49, 95% CI 0·35-0·68; p<0·0001)"),
    ("baur_2017", "incidence ratio, ESBL-producing Gram-negative bacteria", 0.52, 0.27, 0.98, "ratio",
     "extended-spectrum β-lactamase-producing Gram-negative bacteria (48%; 0·52, 0·27-0·98; p=0·0428)"),
    ("baur_2017", "incidence ratio, MRSA", 0.63, 0.45, 0.88, "ratio",
     "meticillin-resistant Staphylococcus aureus (37%; 0·63, 0·45-0·88; p=0·0065)"),
    ("baur_2017", "incidence ratio, C difficile infection", 0.68, 0.53, 0.88, "ratio",
     "C difficile infections (32%; 0·68, 0·53-0·88; p=0·0029)"),
    ("baur_2017", "incidence ratio, stewardship with infection control", 0.69, 0.54, 0.88, "ratio",
     "more effective when implemented with infection control measures (IR 0·69, 0·54-0·88; p=0·0030)"),
    ("baur_2017", "incidence ratio, stewardship with hand-hygiene interventions", 0.34, 0.21, 0.54, "ratio",
     "especially hand-hygiene interventions (0·34, 0·21-0·54; p<0·0001)"),
    ("baur_2017", "studies and patient-days", 32, "", "", "studies; 9 056 241 patient-days",
     "We included 32 studies in the meta-analysis, comprising 9 056 241 patient-days and 159 estimates of IRs"),
    ("bergstrom_2004", "additional incidence of resistant colonisation under cycling versus mixing, upper end over 100 parameter sets", 30, "", "", "percent",
     "additional 30% incidence of resistant colonization as a result of cycling"),
    ("bergstrom_2004", "baseline parameters of the two-drug model", "", "", "", "see quote",
     "Parameter values: β = 1, c = 0, γ = 0.03, m = 0.7, m 1 = .05, m 2 = .05, τ 1 + τ 2 = 0.5, μ = 0.1, σ = 0.25, and α = 0.8"),
    ("kanjilal_2020", "reduction in second-line antibiotic use, algorithm versus clinicians", 67, "", "", "percent",
     "the algorithm achieved a 67% reduction in the use of second-line antibiotics relative to clinicians"),
    ("kanjilal_2020", "reduction in inappropriate antibiotic therapy, algorithm versus clinicians", 18, "", "", "percent",
     "by 18% relative to clinicians"),
    ("versporten_2018", "share of antimicrobial prescriptions that were systemic antibacterials", 89.3, "", "", "percent (36 792 of 41 213)",
     "41 213 antimicrobial prescriptions were issued, of which 36 792 (89·3%) were antibacterial agents for systemic use"),
    ("versporten_2018", "top three antibiotic groups prescribed worldwide", "", "", "", "see quote",
     "The top three antibiotics prescribed worldwide were penicillins with β-lactamase inhibitors, third-generation cephalosporins, and fluoroquinolones"),
    ("pauwels_2021", "Watch antibiotics, share of prescriptions, high-income countries", 53.1, "", "", "percent", "63.4% in lower-middle-income countries and 53.1% in high-income countries"),
    ("pauwels_2021", "Access antibiotics, share of prescriptions, low-income countries", 62.8, "", "", "percent", "low-income countries had the highest Access percentage (62.8%)"),
    ("pauwels_2021", "Reserve antibiotics, share of prescriptions, overall", 2.0, "", "", "percent", "The overall percentage of Reserve use was 2.0%"),
]
AMR_UTI_SECTIONS = {"Current resistance, n (%)": "current_resistance", "Prior resistance in the past 90 days, n (%)": "prior_resistance_90d",
                    "Empiric therapy decision, n (%)": "empiric_prescription"}
AMR_UTI_COHORTS = ["entire_2007_2016", "training_2007_2013", "test_2014_2016"]
_N_PCT = re.compile(r"^([\d,]+) \(([\d.]+)\)\)?$")


def raw_text(path: Path) -> str:
    """Searchable text of a raw file: the abstract of a Europe PMC response, or an HTML page with tags removed."""
    if path.suffix == ".json":
        results = json.loads(path.read_text(encoding="utf-8"))["resultList"]["result"]
        text = " ".join(r.get("abstractText", "") for r in results)
    else:
        text = re.sub(r"<[^>]+>", " ", path.read_text(encoding="utf-8", errors="replace"))
    return re.sub(r"\s+", " ", text)


def amr_uti_rows(page: Path) -> list[list]:
    table = next(t for t in html_tables(page) if any(r and r[0] == "Current resistance, n (%)" for r in t))
    rows, section = [], None
    for cells in table:
        if not cells:
            continue
        if cells[0] in AMR_UTI_SECTIONS:
            section = AMR_UTI_SECTIONS[cells[0]]
            continue
        if section is None or cells[0] not in ("Nitrofurantoin", "TMP-SMX", "Ciprofloxacin", "Levofloxacin"):
            section = None if not cells[0].strip() or cells[0].endswith(", n (%)") else section
            continue
        for cohort, cell in zip(AMR_UTI_COHORTS, cells[1:4]):
            m = _N_PCT.match(cell)
            if not m:
                raise ValueError(f"unexpected AMR-UTI cell {cell!r}")
            rows.append([section, cells[0], cohort, int(m.group(1).replace(",", "")), float(m.group(2))])
    if len(rows) != 36:
        raise ValueError(f"expected 36 AMR-UTI rows, parsed {len(rows)}")
    return rows


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out-dir", type=Path, default=STEWARDSHIP_DIR / SLUG)
    p.add_argument("--raw-dir", type=Path, default=None, help="default: <out-dir>/raw")
    p.add_argument("--skip-download", action="store_true")
    a = p.parse_args(argv)
    raw_dir = a.raw_dir or a.out_dir / "raw"
    a.out_dir.mkdir(parents=True, exist_ok=True)
    paths = {k: raw_dir / name for k, (name, _) in RAW.items()}
    if not a.skip_download:
        for k, (_, url) in RAW.items():
            fetch(url, paths[k])
    texts = {k: raw_text(path) for k, path in paths.items()}
    rows = []
    for source, quantity, value, lo, hi, unit, quote_ in EFFECTS:
        if quote_ not in texts[source]:
            raise ValueError(f"quote not found in {paths[source].name}: {quote_!r}")
        rows.append([source, CITATIONS[source], quantity, value, lo, hi, unit, quote_, paths[source].name])
    write_csv(a.out_dir / "reported_effects.csv",
              ["source", "citation", "quantity", "value", "ci_low", "ci_high", "unit", "quote", "raw_file"], rows)
    cohort = amr_uti_rows(paths["kanjilal_2020"])
    write_csv(a.out_dir / "amr_uti_cohort_reported.csv", ["section", "drug", "cohort", "n", "pct"], cohort)
    write_manifest(a.out_dir / "raw_manifest.json", "Stewardship effect sizes and cohort descriptions as reported by their papers",
                   [manifest_entry(paths[k], url, source=k, citation=CITATIONS[k]) for k, (_, url) in RAW.items()],
                   {"reported_effects_rows": len(rows), "amr_uti_rows": len(cohort)})
    print(f"{len(rows)} reported effects verified against their raw text; {len(cohort)} AMR-UTI cohort rows")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
