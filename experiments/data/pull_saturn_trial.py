"""Cycling versus mixing in eight European ICUs: the SATURN trial's open post-hoc analysis and its appendix tables.

    .venv/bin/python experiments/data/pull_saturn_trial.py [--raw-dir DIR] [--out-dir DIR] [--skip-download]

The 2018 Lancet Infectious Diseases trial report is not open; the 2022 PLOS ONE individual-
patient analysis of the same trial (CC BY 4.0) is, with its appendix. From the article's JATS
XML this keeps Table 3 (acquisition of resistant Gram-negative carriage under each strategy)
and Table 4 (mixing versus cycling odds ratios); from the appendix, Table 2 (endpoint species)
and Table 3 (antibiotic use by class under each strategy, the trial's own measure of what each
strategy prescribed). Cells are copied as printed; nothing is recomputed.
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from extract import jats_tables  # noqa: E402
from pull_common import fetch, manifest_entry, write_csv, write_manifest  # noqa: E402
from stewardship_common import STEWARDSHIP_DIR, docx_tables  # noqa: E402

SLUG = "saturn-icu-cycling-mixing"
FILES = {
    "article": ("PMC9064081.xml", "https://www.ebi.ac.uk/europepmc/webservices/rest/PMC9064081/fullTextXML"),
    "appendix": ("pone.0265720.s002.docx", "https://journals.plos.org/plosone/article/file?id=10.1371/journal.pone.0265720.s002&type=supplementary"),
}


def grid_rows(table: list[list[str]], width: int) -> list[list[str]]:
    """Rows of a printed table padded or trimmed to `width` cells so the CSV stays rectangular."""
    return [(row + [""] * width)[:width] for row in table]


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out-dir", type=Path, default=STEWARDSHIP_DIR / SLUG)
    p.add_argument("--raw-dir", type=Path, default=None, help="default: <out-dir>/raw")
    p.add_argument("--skip-download", action="store_true")
    a = p.parse_args(argv)
    raw_dir = a.raw_dir or a.out_dir / "raw"
    a.out_dir.mkdir(parents=True, exist_ok=True)
    paths = {k: raw_dir / name for k, (name, _) in FILES.items()}
    if not a.skip_download:
        for k, (_, url) in FILES.items():
            fetch(url, paths[k])
    article = jats_tables(paths["article"])
    t3 = grid_rows(article["Table 3"], 5)
    write_csv(a.out_dir / "plos_table3_acquisition.csv", ["variable", "statistic", "cycling", "mixing", "p_value"], t3[1:])
    t4 = grid_rows(article["Table 4"], 5)
    write_csv(a.out_dir / "plos_table4_odds_ratios.csv", ["analysis", "model", "mixing_vs_cycling_odds_ratio", "ci_95", "p_value"], t4[1:])
    appendix = docx_tables(paths["appendix"])
    species = grid_rows(appendix[1], 3)
    write_csv(a.out_dir / "appendix_table2_endpoint_species.csv", ["microorganism", "cycling_n_pct", "mixing_n_pct"], species[1:])
    use = grid_rows(appendix[3], 4)
    if use[0][1:3] != ["Cycling", "Mixing"] or len(use) != 8:
        raise ValueError("appendix table 3 does not have the expected layout")
    write_csv(a.out_dir / "appendix_table3_antibiotic_use.csv", ["antibiotic_class", "cycling", "mixing", "p_value"], use[1:])
    write_manifest(a.out_dir / "raw_manifest.json", "SATURN ICU trial, post-hoc individual-patient analysis (PLOS ONE 2022) and appendix",
                   [manifest_entry(paths[k], url, role=k) for k, (_, url) in FILES.items()],
                   {"tables": {"plos_table3_rows": len(t3) - 1, "plos_table4_rows": len(t4) - 1,
                               "appendix_table2_rows": len(species) - 1, "appendix_table3_rows": len(use) - 1}})
    print({k: len(v) for k, v in article.items()}, [len(t) for t in appendix])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
