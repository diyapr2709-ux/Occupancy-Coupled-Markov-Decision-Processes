"""Per-drug resistance and pairwise co-resistance of human clinical isolates, from NCBI Pathogen Detection.

    .venv/bin/python experiments/data/pull_ncbi_pathogen_ast.py [--raw-dir DIR] [--out-dir DIR] [--skip-download]

Pathogen Detection publishes one metadata table per organism group and snapshot; the
AST_phenotypes column carries the laboratory susceptibility calls an isolate was submitted
with ("drug=S,drug=R,..."). Snapshots are pinned by version below because the "latest"
alias changes daily. Isolates are kept when the host is Homo sapiens, the epidemiological
type is clinical and the species matches; a call of R or NS counts as resistant, S, I or
DD as not resistant, ND is not a test. Drugs outside the ATC map of stewardship_common
(veterinary agents, research compounds) and drugs tested on fewer than MIN_TESTED kept
isolates are dropped and listed in the manifest.
"""

import argparse
import csv
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from pull_common import fetch, manifest_entry, write_csv, write_manifest  # noqa: E402
from stewardship_common import STEWARDSHIP_DIR, atc_group  # noqa: E402

SLUG = "ncbi-pathogen-ast"
BASE = "https://ftp.ncbi.nlm.nih.gov/pathogen/Results"
MIN_TESTED = 100
# slug -> (results directory, snapshot version, scientific_name prefix)
ORGANISMS = {
    "ecoli": ("Escherichia_coli_Shigella", "PDG000000004.6498", "Escherichia coli"),
    "paeruginosa": ("Pseudomonas_aeruginosa", "PDG000000036.1856", "Pseudomonas aeruginosa"),
    "saureus": ("Staphylococcus_aureus", "PDG000000073.1346", "Staphylococcus aureus"),
    "efaecium": ("Enterococcus_faecium", "PDG000000071.990", "Enterococcus faecium"),
    "abaumannii": ("Acinetobacter", "PDG000000010.2021", "Acinetobacter baumannii"),
}
RESISTANT, NOT_RESISTANT = {"R", "NS"}, {"S", "I", "DD"}


def parse_calls(field: str) -> dict[str, bool]:
    """drug -> resistant, from "drug=call,drug=call"; calls that are not a test are left out."""
    calls = {}
    for item in field.split(","):
        drug, _, call = item.rpartition("=")
        if call in RESISTANT:
            calls[drug] = True
        elif call in NOT_RESISTANT:
            calls[drug] = False
    return calls


def aggregate(path: Path, species: str) -> dict:
    csv.field_size_limit(1 << 30)
    counts = Counter()
    tested, resistant = Counter(), Counter()
    both_tested, b_resistant, both_resistant = Counter(), Counter(), Counter()
    years = Counter()
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            counts["rows"] += 1
            if row["AST_phenotypes"] in ("", "NULL"):
                continue
            counts["with_ast"] += 1
            if row["host"] != "Homo sapiens" or row["epi_type"] != "clinical" or not row["scientific_name"].startswith(species):
                continue
            calls = parse_calls(row["AST_phenotypes"])
            if not calls:
                continue
            counts["kept_isolates"] += 1
            years[row["collection_date"][:4]] += 1
            for drug, r in calls.items():
                tested[drug] += 1
                resistant[drug] += r
            for a, ra in calls.items():
                for b, rb in calls.items():
                    if a != b:
                        both_tested[a, b] += 1
                        b_resistant[a, b] += rb
                        both_resistant[a, b] += ra and rb
    kept = sorted(d for d in tested if tested[d] >= MIN_TESTED and atc_group(d) is not None)
    dropped = {d: tested[d] for d in sorted(tested) if d not in kept}
    prevalence = [[d, atc_group(d), tested[d], resistant[d], round(resistant[d] / tested[d], 6)] for d in kept]
    co = []
    for a in kept:
        for b in kept:
            if a != b and both_tested[a, b]:
                p = round(both_resistant[a, b] / b_resistant[a, b], 6) if b_resistant[a, b] else ""
                co.append([a, b, both_tested[a, b], b_resistant[a, b], both_resistant[a, b], p])
    year_keys = sorted(y for y in years if y.isdigit())
    return {"counts": dict(counts), "collection_years": [year_keys[0], year_keys[-1]] if year_keys else [],
            "dropped_drugs": dropped, "prevalence": prevalence, "co_resistance": co}


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out-dir", type=Path, default=STEWARDSHIP_DIR / SLUG)
    p.add_argument("--raw-dir", type=Path, default=None, help="default: <out-dir>/raw")
    p.add_argument("--skip-download", action="store_true", help="use the files already in --raw-dir")
    a = p.parse_args(argv)
    raw_dir = a.raw_dir or a.out_dir / "raw"
    a.out_dir.mkdir(parents=True, exist_ok=True)
    entries, summaries = [], {}
    for slug, (directory, version, species) in ORGANISMS.items():
        url = f"{BASE}/{directory}/{version}/Metadata/{version}.metadata.tsv"
        path = raw_dir / f"{directory}.{version}.metadata.tsv"
        if not a.skip_download:
            fetch(url, path, timeout=3000)
        agg = aggregate(path, species)
        write_csv(a.out_dir / f"{slug}_prevalence.csv", ["drug", "atc_group", "n_tested", "n_resistant", "fraction_resistant"], agg["prevalence"])
        write_csv(a.out_dir / f"{slug}_co_resistance.csv",
                  ["drug_a", "drug_b", "n_both_tested", "n_b_resistant", "n_both_resistant", "p_a_resistant_given_b_resistant"],
                  agg["co_resistance"])
        entries.append(manifest_entry(path, url, organism=slug, snapshot=version, species_prefix=species))
        summaries[slug] = {k: v for k, v in agg.items() if k not in ("prevalence", "co_resistance")}
        print(slug, summaries[slug]["counts"], "drugs kept", len(agg["prevalence"]))
    write_manifest(a.out_dir / "raw_manifest.json", "NCBI Pathogen Detection metadata tables (AST_phenotypes column)", entries,
                   {"filters": {"host": "Homo sapiens", "epi_type": "clinical", "resistant_calls": sorted(RESISTANT),
                                "not_resistant_calls": sorted(NOT_RESISTANT), "min_tested": MIN_TESTED},
                    "organisms": summaries})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
