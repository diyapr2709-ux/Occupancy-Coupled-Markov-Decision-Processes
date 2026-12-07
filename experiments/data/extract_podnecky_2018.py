"""Build the Podnecky 2018 instance from the article's Table 2 (and check it against Table 1).

    python experiments/data/extract_podnecky_2018.py <PMC6131505.xml>

Table 2 lists the 17 antimicrobials with their drug class and drug target; that is the
mechanism partition. The collateral IC90 fold-change panel is not available in any openly
licensed machine-readable file: Supplementary Data 1-4 are mutation lists, Table 1 gives
only the four selecting drugs' own IC90 values, and the panel itself appears only inside the
Supplementary Information PDF, whose text layer encodes digits through a custom font
mapping. So C here is block diagonal and every mechanism is recorded as unmeasured; the
instance contributes its measured class partition, 17 drugs over 10 unequal classes.
"""

import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import extract

SLUG = "podnecky-2018-ecoli-17drug"
ARTICLE_URL = "https://pmc.ncbi.nlm.nih.gov/articles/PMC6131505/"
JATS_URL = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi?db=pmc&id=PMC6131505&retmode=xml"
ACCESS_DATE = "2026-12-05"
EXPECTED_DRUGS = 17  # Table 2's rows; the article's text says 16, counting TMP + SMX with its components


def drug_table(jats: Path) -> list[dict]:
    """Table 2 as one entry per drug: code, name, class (the label before any parenthesis) and target."""
    rows = extract.jats_tables(jats)["Table 2"]
    header = [cell.rstrip("abc") for cell in rows[0]]
    if header[:4] != ["Antimicrobial", "Abbreviation", "Drug class", "Drug target(s)"]:
        raise ValueError(f"Table 2 does not have the expected columns: {rows[0]}")
    drugs = []
    for row in rows[1:]:
        if len(row) < 4 or not row[1]:
            continue
        # "beta-lactam (Penicillin)" and "beta-lactam (Carbapenem)" are one class: the source's own top-level label
        drug_class = re.sub(r"\s*\(.*\)\s*$", "", row[2]).strip()
        drugs.append({"code": row[1].strip(), "name": row[0].strip(), "mechanism": drug_class, "target": row[3].strip()})
    if len(drugs) != EXPECTED_DRUGS:
        raise ValueError(f"Table 2 lists {len(drugs)} drugs, expected {EXPECTED_DRUGS}")
    return drugs


def selecting_drugs(jats: Path, codes: list[str]) -> list[str]:
    """The drugs Table 1 reports selection with, read from its header and checked against Table 2's codes."""
    header = [cell.rstrip("abc") for row in extract.jats_tables(jats)["Table 1"][:2] for cell in row]
    found = [code for code in codes if code in header]
    if len(found) != 4:
        raise ValueError(f"Table 1's header names {found} as selecting drugs, expected four of Table 2's codes")
    return found


def main(argv: list[str]) -> int:
    if len(argv) != 1:
        print(__doc__)
        return 2
    jats = Path(argv[0])
    table = drug_table(jats)
    mechanisms = list(dict.fromkeys(drug["mechanism"] for drug in table))
    drugs = sorted(table, key=lambda drug: mechanisms.index(drug["mechanism"]))  # classes contiguous, order kept inside
    mechanism_of_drug = [mechanisms.index(drug["mechanism"]) for drug in drugs]
    matrix = extract.coupling_matrix(mechanism_of_drug, len(mechanisms), measured={})  # no fold changes were extractable
    sizes = extract.class_sizes(mechanism_of_drug, len(mechanisms))
    selecting = selecting_drugs(jats, [drug["code"] for drug in drugs])
    mechanism_by_code = {drug["code"]: drug["mechanism"] for drug in drugs}

    record = extract.instance_record(
        slug=SLUG,
        source={
            "citation": "Conserved collateral antibiotic susceptibility networks in diverse clinical strains of Escherichia coli. Nat Commun 9:3673 (2018), doi:10.1038/s41467-018-06143-y. Full bibliographic record, authors included: references/2026-11-29-ocmdp-v2-data.md.",
            "doi": "10.1038/s41467-018-06143-y",
            "article_url": ARTICLE_URL,
            "licence": "CC BY 4.0",
            "organism": "Escherichia coli, ten clinical urinary isolates and 49 selected mutants",
            "access_date": ACCESS_DATE,
            "files": [
                {"name": jats.name, "description": "article JATS XML; Table 2 gives each drug's class and target, Table 1 the selecting drugs",
                 "url": JATS_URL, "sha256": extract.sha256(jats), "bytes": jats.stat().st_size},
            ],
        },
        extraction={
            "script": "experiments/data/extract_podnecky_2018.py",
            "cell_meaning": "none: no measured cell enters C. The source's collateral measure is IC90 fold change against the wild type on a 1.5-fold dilution scale, at least three biological replicates (reported by)",
            "sign_convention": "not applicable; no values were extracted",
            "off_block": "all zero, and unmeasured: the fold-change panel is not in an openly licensed machine-readable file (Supplementary Data 1-4 are mutation lists; the panel appears only in the Supplementary Information PDF, whose text layer encodes digits through a custom font mapping)",
            "class_normalisation": "the drug class is Table 2's label with any parenthesis dropped, so the three beta-lactam subclasses (Penicillin, Cephalosporin, Carbapenem) form the one class the source names",
            "rule": "decisions/2026-12-05-oc-mdp.md",
        },
        drugs=drugs,
        mechanisms=mechanisms,
        matrix=matrix,
        extras={
            "unmeasured_mechanisms": mechanisms,
            "selecting_drugs": [{"code": code, "mechanism": mechanism_by_code[code]} for code in selecting],
        },
    )
    extract.write_instance(record, readme(record, sizes, selecting, mechanism_by_code))
    print(f"wrote data/instances/{SLUG}: {len(drugs)} drugs, {len(mechanisms)} mechanisms, class sizes {sizes}")
    print(f"selecting drugs: {', '.join(selecting)}; no cross-resistance value extracted")
    return 0


def readme(record: dict, sizes: list[int], selecting: list[str], mechanism_by_code: dict[str, str]) -> str:
    source, extraction = record["source"], record["extraction"]
    files = "\n".join(f"- `{f['name']}` ({f['bytes']} bytes), {f['description']}\n  - URL: {f['url']}\n  - SHA-256: `{f['sha256']}`" for f in source["files"])
    classes = "\n".join(f"- {name} ({size}): {', '.join(d['code'] for d in record['drugs'] if d['mechanism'] == name)}"
                        for name, size in zip(record["mechanisms"], sizes))  # fmt: skip
    return f"""# {record["slug"]}

{source["citation"]}
Organism: {source["organism"]}. DOI: {source["doi"]}. Article: {source["article_url"]}
Access date: {source["access_date"]}. Licence: {source["licence"]}.

## Downloaded files

{files}

Supplementary Data 1-4 were downloaded and read as well
(`41467_2018_6143_MOESM4..7_ESM.xls`, Springer static-content): all four are lists of
identified mutations per resistant mutant, not collateral measurements, so none of them is
part of this instance.

## Extraction

Script: `{extraction["script"]}`. Rule: `{extraction["rule"]}`, fixed before the values were read.

Source cell meaning: {extraction["cell_meaning"]}.
Off-block entries of C: {extraction["off_block"]}.
Class normalisation: {extraction["class_normalisation"]}.

Mechanism classes are Table 2's drug-class column, read from the JATS XML, not from the
drug names. Drugs are ordered by class, so `class_sizes` = {sizes} ({sum(sizes)} drugs over
{len(sizes)} classes) indexes the rows of `cross_resistance` directly:

{classes}

C is block diagonal: 1 inside a drug's own class, 0 elsewhere. Every class is listed in
`unmeasured_mechanisms`, so a zero here means "no measured positive cross-resistance", not
"measured to be zero". What this instance contributes to the family is its shape: 17
clinically used drugs over 10 strongly unequal classes, measured on clinical isolates.

## What is missing and where it would come from

The source selected resistance with four drugs, {", ".join(f"{code} ({mechanism_by_code[code]})" for code in selecting)},
and reports 233 of 590 collateral instances as responses, 141 cross-resistance and 92
collateral sensitivity (reported by). Filling those four columns of C needs the per-drug
IC90 fold changes, which are in the Supplementary Information PDF. Reconstructing them
would mean rebuilding that PDF's font mapping, which cannot be checked cell by cell
against the article, so it was not attempted. The other six classes have no selecting drug
in this source and could not be filled from it at all.
"""


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
