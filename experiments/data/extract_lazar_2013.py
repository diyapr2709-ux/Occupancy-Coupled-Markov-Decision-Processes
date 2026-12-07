"""Build the Lazar 2013 instance from Supplementary Table S2 and the article's Table 1.

    python experiments/data/extract_lazar_2013.py <msb201357-s2.xls> <PMC3817406.xml>

Supplementary Table S2 is a 24-by-24 binary matrix of collateral-sensitivity calls (its own
"Variable description" sheet: 1 = collateral sensitivity interaction, 0 = no interaction,
NA = not available), rows evolved-on and columns tested-against. It carries no
cross-resistance magnitude, so the shared rule leaves every off-block entry of C at 0 and
the matrix is block diagonal over the mode-of-action classes of the article's Table 1.
The source matrix is written beside the instance so the rule's input can be audited.
"""

import itertools
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import extract
import spreadsheet

SLUG = "lazar-2013-ecoli-24drug"
MATRIX_SHEET = "24x24 matrix"  # the constant sublethal dosage regime, the only sheet covering all 24 drugs
ABBREVIATION_SHEET = "Antibiotic abbreviations"
DESCRIPTION_SHEET = "Variable description"
ARTICLE_URL = "https://pmc.ncbi.nlm.nih.gov/articles/PMC3817406/"
SUPPLEMENT_URL = "https://www.ebi.ac.uk/europepmc/webservices/rest/PMC3817406/supplementaryFiles"
JATS_URL = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi?db=pmc&id=PMC3817406&retmode=xml"
ACCESS_DATE = "2026-12-05"


def drug_table(jats: Path) -> list[dict]:
    """Table 1 of the article: one entry per drug with its abbreviation and mode of action, in table order."""
    rows = extract.jats_tables(jats)["Table 1"]
    header = rows[0]
    if header[:3] != ["Antibiotic name", "Abbreviation", "Mode of action"]:
        raise ValueError(f"Table 1 does not have the expected columns: {header}")
    drugs = []
    for row in rows[1:]:
        if len(row) < 3 or not row[1]:
            continue
        drugs.append({"code": row[1].replace("*", "").strip(), "name": row[0].strip(), "mechanism": row[2].strip()})
    if len(drugs) != 24:
        raise ValueError(f"Table 1 lists {len(drugs)} drugs, expected 24")
    return drugs


def labelled_matrix(cells: dict[tuple[int, int], float | str]) -> tuple[list[str], list[str], list[list[float | None]]]:
    """The S2 sheet as (row labels, column labels, values), with NA read as None.

    The header row is the one whose first cell names the evolved-on axis; column labels run
    from the next cell to the right, and each later row starts with its own drug.
    """
    header_row = next(r for (r, c), v in sorted(cells.items()) if c == 0 and isinstance(v, str) and v.startswith("Populations evolved"))
    columns = [cells[header_row, c] for c in range(1, 25)]
    rows, values = [], []
    for r in range(header_row + 1, header_row + 25):
        rows.append(str(cells[r, 0]).strip())
        values.append([None if isinstance(cells.get((r, c)), str) else cells.get((r, c)) for c in range(1, 25)])
    return rows, [str(c).strip() for c in columns], values


def main(argv: list[str]) -> int:
    if len(argv) != 2:
        print(__doc__)
        return 2
    supplement, jats = Path(argv[0]), Path(argv[1])
    book = spreadsheet.read(supplement)
    legend = {v: book[DESCRIPTION_SHEET][r, 1] for (r, c), v in book[DESCRIPTION_SHEET].items() if c == 0}
    if legend.get(1.0) != "collateral sensitivity interaction":
        raise ValueError(f"the sheet's own legend is not the expected collateral-sensitivity coding: {legend}")
    abbreviations = {str(book[ABBREVIATION_SHEET][r, 0]).strip() for (r, c) in book[ABBREVIATION_SHEET] if c == 0 and r > 0}

    drugs = drug_table(jats)
    codes = [drug["code"] for drug in drugs]
    if abbreviations != set(codes):
        raise ValueError(f"the abbreviation sheet and Table 1 name different drugs: {abbreviations ^ set(codes)}")
    rows, columns, measured = labelled_matrix(book[MATRIX_SHEET])
    if set(rows) != set(codes) or set(columns) != set(codes):
        raise ValueError("the S2 matrix axes do not match Table 1's drugs")

    mechanisms = list(dict.fromkeys(drug["mechanism"] for drug in drugs))
    mechanism_of_drug = [mechanisms.index(drug["mechanism"]) for drug in drugs]
    matrix = extract.coupling_matrix(mechanism_of_drug, len(mechanisms), measured={})  # S2 holds no fold changes to aggregate
    sizes = extract.class_sizes(mechanism_of_drug, len(mechanisms))

    mechanism_by_code = {drug["code"]: drug["mechanism"] for drug in drugs}
    within = [(row, columns[j]) for i, row in enumerate(rows) for j, value in enumerate(measured[i])
              if value == 1.0 and row != columns[j] and mechanism_by_code[row] == mechanism_by_code[columns[j]]]  # fmt: skip
    sensitivity_cells = sum(1 for row in measured for value in row if value == 1.0)
    missing = sum(1 for row in measured for value in row if value is None)
    called = {(rows[i], columns[j]) for i, row in enumerate(measured) for j, value in enumerate(row) if value == 1.0}
    pairs = [(a, b) for a, b in itertools.combinations(codes, 2) if (a, b) in called or (b, a) in called]
    share = len(pairs) / len(list(itertools.combinations(codes, 2)))
    if share < 0.35:  # the source reports "at least 35% of antibiotic pairs showed CS in at least one direction"
        raise ValueError(f"only {share:.1%} of drug pairs carry a collateral-sensitivity call; the source reports at least 35%")

    record = extract.instance_record(
        slug=SLUG,
        source={
            "citation": "Bacterial evolution of antibiotic hypersensitivity. Mol Syst Biol 9:700 (2013), doi:10.1038/msb.2013.57. Full bibliographic record, authors included: references/2026-11-29-ocmdp-v2-data.md.",
            "doi": "10.1038/msb.2013.57",
            "article_url": ARTICLE_URL,
            "licence": "article CC BY 3.0; the supplementary file carries no licence of its own and is used under the article's",
            "organism": "Escherichia coli K-12 BW25113, laboratory evolution",
            "access_date": ACCESS_DATE,
            "files": [
                {"name": supplement.name, "description": "Supplementary Table S2, binary collateral-sensitivity interaction matrix",
                 "url": SUPPLEMENT_URL, "note": "the Europe PMC supplementary-files endpoint serves the publisher's file inside a zip; pmc.ncbi.nlm.nih.gov requires a proof-of-work cookie and embopress.org refuses automated clients",
                 "sha256": extract.sha256(supplement), "bytes": supplement.stat().st_size},  # fmt: skip
                {"name": jats.name, "description": "article JATS XML; Table 1 gives each drug's mode of action",
                 "url": JATS_URL, "sha256": extract.sha256(jats), "bytes": jats.stat().st_size},
            ],
        },
        extraction={
            "script": "experiments/data/extract_lazar_2013.py",
            "sheet": MATRIX_SHEET,
            "cell_meaning": "1 = collateral-sensitivity interaction called by the source, 0 = no interaction, NA = not available (the sheet's own Variable description)",
            "sign_convention": "the source records sensitivity only; no cross-resistance magnitude is given anywhere in the file",
            "off_block": "all zero: the rule takes positive cross-resistance only, and every non-zero cell here is collateral sensitivity, which clips to 0",
            "rule": "decisions/2026-12-05-oc-mdp.md",
        },
        drugs=drugs,
        mechanisms=mechanisms,
        matrix=matrix,
        extras={
            "unmeasured_mechanisms": mechanisms,  # no mechanism has a measured cross-resistance magnitude
            "source_matrix": {
                "file": "source_collateral_sensitivity.csv",
                "rows": "antibiotic the populations evolved to",
                "columns": "antibiotic tested against",
                "sensitivity_cells": sensitivity_cells,
                "missing_cells": missing,
                "within_class_sensitivity_cells": len(within),
                "within_class_sensitivity_pairs": [f"{a}->{b}" for a, b in within],
                "pairs_with_sensitivity_either_direction": len(pairs),
                "share_of_pairs": round(share, 4),
            },
        },
    )
    directory = extract.write_instance(record, readme(record, sizes, sensitivity_cells, missing, within))
    extract.write_table(directory, "source_collateral_sensitivity.csv", columns, list(zip(rows, measured)))
    print(f"wrote {directory}: {len(drugs)} drugs, {len(mechanisms)} mechanisms, class sizes {sizes}")
    print(f"source matrix: {sensitivity_cells} collateral-sensitivity cells, {missing} NA, {len(within)} within class")
    return 0


def readme(record: dict, sizes: list[int], sensitivity_cells: int, missing: int, within: list[tuple[str, str]]) -> str:
    source, extraction = record["source"], record["extraction"]
    files = "\n".join(f"- `{f['name']}` ({f['bytes']} bytes), {f['description']}\n  - URL: {f['url']}\n  - SHA-256: `{f['sha256']}`" for f in source["files"])
    return f"""# {record["slug"]}

{source["citation"]}
Organism: {source["organism"]}. DOI: {source["doi"]}. Article: {source["article_url"]}
Access date: {source["access_date"]}. Licence: {source["licence"]}.

## Downloaded files

{files}

## Extraction

Script: `{extraction["script"]}`. Rule: `{extraction["rule"]}`, fixed before the values were read.

Source cell meaning: {extraction["cell_meaning"]}.
Sign convention: {extraction["sign_convention"]}.
Off-block entries of C: {extraction["off_block"]}.

Mechanism classes are the mode-of-action column of the article's Table 1, read from the
JATS XML, not from the drug names. Drug names keep the source's spelling, including its
typographic slips ("Pipericallin", "Muporicin"). Drugs are ordered by class, so
`class_sizes` = {sizes} ({sum(sizes)} drugs over {len(sizes)} classes) indexes the rows of
`cross_resistance` directly.

C is block diagonal: 1 inside a drug's own class, 0 elsewhere. Every class is listed in
`unmeasured_mechanisms`, so a zero here means "no measured positive cross-resistance", not
"measured to be zero".

## The source matrix

`source_collateral_sensitivity.csv` is Supplementary Table S2 as extracted: rows are the
antibiotic a population evolved to, columns the antibiotic it was then tested against,
1 marks a collateral-sensitivity interaction and an empty cell marks NA.
It holds {sensitivity_cells} sensitivity cells and {missing} NA cells.

Check on the extraction: {record["source_matrix"]["pairs_with_sensitivity_either_direction"]} of the
{len(record["drugs"]) * (len(record["drugs"]) - 1) // 2} drug pairs carry a sensitivity call in at
least one direction, {record["source_matrix"]["share_of_pairs"]:.1%}, against the source's
"at least 35% of antibiotic pairs showed CS in at least one direction" (reported by). The
extraction raises if that share falls below 35%.

The source reports that collateral sensitivity "never occurred between antibiotics
targeting the same cellular subsystem" (reported by, not measured here). Against Table 1's
mode-of-action partition that does not hold cell by cell: {len(within)} within-class cells
are marked, {", ".join(f"{a}->{b}" for a, b in within) or "none"}. Table 1's
"Gram positive" row is a spectrum label rather than a target, which is where the
exceptions fall. Recorded, not reconciled; the claim is the source's and is about
subsystems, which are coarser than this partition.
"""


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
