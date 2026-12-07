"""Build the Maltas and Wood 2019 instance from S1 Data and the article's Table 1.

    python experiments/data/extract_maltas_wood_2019.py <pbio.3000515.s017.xlsx> <PMC6834293.xml>

S1 Data's sheet "Figure1" is the 15-by-60 collateral matrix: rows are testing drugs,
columns the 60 evolved mutants (four per selecting drug), cells are
c = log2(IC50 mutant / IC50 wild type), written as 0 where the change was inside 3 SEM of
the ancestor. It is the only one of the three promoted openly licensed sources that sets
off-block entries of C.

The sheet labels its drugs only "Drug 1" ... "Drug 15". That order is taken to be the
order of the article's Table 1 and checked against the sheet "Figure 2C": the mean of each
diagonal four-mutant block must equal that drug's reported direct resistance. The
extraction fails if it does not.
"""

import sys
from pathlib import Path
from statistics import mean

sys.path.insert(0, str(Path(__file__).resolve().parent))

import extract
import spreadsheet

SLUG = "maltas-wood-2019-efaecalis-15drug"
MATRIX_SHEET, DIRECT_SHEET = "Figure1", "Figure 2C"
MUTANTS_PER_DRUG = 4
DIRECT_TOLERANCE = 0.01  # the sheet reports direct resistance to two decimals
ALIASES = {"Cam": "Chloramphenicol"}  # the short names of sheet "Figure 2C" are prefixes of Table 1's names, bar this one
ARTICLE_URL = "https://pmc.ncbi.nlm.nih.gov/articles/PMC6834293/"
SUPPLEMENT_URL = "https://journals.plos.org/plosbiology/article/file?id=10.1371/journal.pbio.3000515.s017&type=supplementary"
JATS_URL = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi?db=pmc&id=PMC6834293&retmode=xml"
ACCESS_DATE = "2026-12-05"


def drug_table(jats: Path) -> list[dict]:
    """Table 1 as one entry per drug: code, name, class and mechanism of action, in table order."""
    rows = extract.jats_tables(jats)["Table 1"]
    if rows[0][:3] != ["Drug Name (Abbreviation)", "Drug Class", "Mechanism of Action"]:
        raise ValueError(f"Table 1 does not have the expected columns: {rows[0]}")
    drugs = []
    for row in rows[1:]:
        if len(row) < 3 or "(" not in row[0]:
            continue
        name, code = row[0].split("(")
        drugs.append({"code": code.strip(" )"), "name": name.strip(), "mechanism": row[1].strip(), "action": row[2].strip()})
    if len(drugs) != 15:
        raise ValueError(f"Table 1 lists {len(drugs)} drugs, expected 15")
    return drugs


def collateral_matrix(cells: dict[tuple[int, int], float | str]) -> list[list[float]]:
    """The 15-by-60 log2 collateral matrix of sheet "Figure1".

    Anchored on the header cell "Drug 1, M1", because the sheet repeats the label
    "Drug <n>" further down for its raw and log wild-type values. The 15 rows below the
    header must be labelled "Drug 1" to "Drug 15" in order and hold 60 numbers each.
    """
    header = next(row for (row, column), value in cells.items()
                  if column == 1 and isinstance(value, str) and value.strip() == "Drug 1, M1")  # fmt: skip
    matrix = []
    for drug in range(1, 16):
        row = header + drug
        label = str(cells.get((row, 0), "")).strip()
        if label != f"Drug {drug}":
            raise ValueError(f"row {row} of sheet {MATRIX_SHEET!r} is labelled {label!r}, expected 'Drug {drug}'")
        values = [cells.get((row, column)) for column in range(1, 1 + 15 * MUTANTS_PER_DRUG)]
        if any(not isinstance(value, float) for value in values):
            raise ValueError(f"row 'Drug {drug}' of sheet {MATRIX_SHEET!r} does not hold {15 * MUTANTS_PER_DRUG} numbers")
        matrix.append(values)
    return matrix


def direct_resistance(cells: dict[tuple[int, int], float | str], drugs: list[dict]) -> list[float]:
    """Sheet "Figure 2C"'s reported direct resistance per drug, in Table 1's order.

    The sheet's header holds short drug names; each is matched to Table 1 by prefix, with
    the one alias the sheet needs. Raises unless all 15 match in Table 1's order.
    """
    header_row = next(row for (row, column), value in cells.items()
                      if column == 1 and isinstance(value, str) and value.startswith("Direct Resistance"))  # fmt: skip
    names = [(column, str(cells[header_row - 1, column]).strip()) for column in range(2, 17)]
    values = []
    for (column, short), drug in zip(names, drugs):
        full = ALIASES.get(short, short)
        if not drug["name"].lower().startswith(full.lower()):
            raise ValueError(f"sheet {DIRECT_SHEET!r} names {short!r} where Table 1 has {drug['name']!r}")
        values.append(float(cells[header_row, column]))
    return values


def main(argv: list[str]) -> int:
    if len(argv) != 2:
        print(__doc__)
        return 2
    supplement, jats = Path(argv[0]), Path(argv[1])
    book = spreadsheet.read(supplement)
    drugs = drug_table(jats)
    measured_matrix = collateral_matrix(book[MATRIX_SHEET])
    reported = direct_resistance(book[DIRECT_SHEET], drugs)

    diagonal = []  # the mean of each drug's own four mutants, which identifies the column order
    for index in range(15):
        own = measured_matrix[index][index * MUTANTS_PER_DRUG : (index + 1) * MUTANTS_PER_DRUG]
        diagonal.append(mean(own))
        if abs(diagonal[-1] - reported[index]) > DIRECT_TOLERANCE:
            raise ValueError(f"drug order check failed for {drugs[index]['code']}: the sheet's own four mutants average "
                             f"{diagonal[-1]:.4f}, the reported direct resistance is {reported[index]:.4f}")  # fmt: skip

    mechanisms = list(dict.fromkeys(drug["mechanism"] for drug in drugs))
    order = sorted(range(15), key=lambda index: mechanisms.index(drugs[index]["mechanism"]))  # classes contiguous
    ordered = [drugs[index] for index in order]
    mechanism_of_drug = [mechanisms.index(drug["mechanism"]) for drug in ordered]
    sizes = extract.class_sizes(mechanism_of_drug, len(mechanisms))

    measured: dict[tuple[int, int], list[float]] = {}
    for row, index in enumerate(order):  # rows of C follow `ordered`, columns of the sheet follow Table 1
        for selecting, selecting_drug in enumerate(drugs):
            mechanism = mechanisms.index(selecting_drug["mechanism"])
            block = measured_matrix[index][selecting * MUTANTS_PER_DRUG : (selecting + 1) * MUTANTS_PER_DRUG]
            measured.setdefault((row, mechanism), []).extend(block)
    matrix = extract.coupling_matrix(mechanism_of_drug, len(mechanisms), measured)

    off_block = [value for row, values in zip(mechanism_of_drug, matrix) for column, value in enumerate(values) if column != row]
    record = extract.instance_record(
        slug=SLUG,
        source={
            "citation": "Pervasive and diverse collateral sensitivity profiles inform optimal strategies to limit antibiotic resistance. PLoS Biol 17(10):e3000515 (2019), doi:10.1371/journal.pbio.3000515. Full bibliographic record, authors included: references/2026-11-29-ocmdp-v2-data.md.",
            "doi": "10.1371/journal.pbio.3000515",
            "article_url": ARTICLE_URL,
            "licence": "CC BY 4.0",
            "organism": "Enterococcus faecalis V583, laboratory evolution, four populations per selecting drug",
            "access_date": ACCESS_DATE,
            "files": [
                {"name": supplement.name, "description": "S1 Data, figure source data; sheet 'Figure1' is the 15 by 60 collateral matrix and sheet 'Figure 2C' the reported direct resistance",
                 "url": SUPPLEMENT_URL, "sha256": extract.sha256(supplement), "bytes": supplement.stat().st_size},
                {"name": jats.name, "description": "article JATS XML; Table 1 gives each drug's class and mechanism of action",
                 "url": JATS_URL, "sha256": extract.sha256(jats), "bytes": jats.stat().st_size},
            ],
        },
        extraction={
            "script": "experiments/data/extract_maltas_wood_2019.py",
            "sheet": MATRIX_SHEET,
            "cell_meaning": "c = log2(IC50 of the evolved mutant / IC50 of the wild type); the source writes 0 where the change was within 3 SEM of the ancestral IC50",
            "sign_convention": "positive is cross-resistance, negative is collateral sensitivity",
            "off_block": "median over the mutants selected by the drugs of that class, clipped below at 0 and divided by the saturation constant",
            "drug_order_check": f"the mean of each diagonal four-mutant block equals the reported direct resistance of sheet {DIRECT_SHEET!r} to {DIRECT_TOLERANCE}",
            "rule": "decisions/2026-12-05-oc-mdp.md",
        },
        drugs=ordered,
        mechanisms=mechanisms,
        matrix=matrix,
        extras={
            "unmeasured_mechanisms": [],  # every class has at least one selecting drug in this source
            "source_matrix": {
                "file": "source_collateral_log2.csv",
                "rows": "testing drug",
                "columns": "mutant, as <selecting drug>-M<n>",
                "mutants_per_drug": MUTANTS_PER_DRUG,
                "direct_resistance_reported": {drug["code"]: round(value, 4) for drug, value in zip(drugs, reported)},
                "diagonal_block_means": {drug["code"]: round(value, 4) for drug, value in zip(drugs, diagonal)},
            },
            "off_block_summary": {
                "entries": len(off_block),
                "nonzero": sum(1 for value in off_block if value > 0),
                "max": max(off_block),
                "at_saturation": sum(1 for value in off_block if value == 1.0),
            },
        },
    )
    directory = extract.write_instance(record, readme(record, sizes))
    columns = [f"{drug['code']}-M{n + 1}" for drug in drugs for n in range(MUTANTS_PER_DRUG)]
    extract.write_table(directory, "source_collateral_log2.csv", columns, [(drug["code"], measured_matrix[index]) for index, drug in enumerate(drugs)])
    print(f"wrote {directory}: {len(ordered)} drugs, {len(mechanisms)} mechanisms, class sizes {sizes}")
    print(f"off-block entries: {len(off_block)}, nonzero {record['off_block_summary']['nonzero']}, max {record['off_block_summary']['max']:.3f}")
    return 0


def readme(record: dict, sizes: list[int]) -> str:
    source, extraction, summary = record["source"], record["extraction"], record["off_block_summary"]
    files = "\n".join(f"- `{f['name']}` ({f['bytes']} bytes), {f['description']}\n  - URL: {f['url']}\n  - SHA-256: `{f['sha256']}`" for f in source["files"])
    classes = "\n".join(f"- {name} ({size}): {', '.join(d['code'] for d in record['drugs'] if d['mechanism'] == name)}"
                        for name, size in zip(record["mechanisms"], sizes))  # fmt: skip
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
Off-block entries of C: {extraction["off_block"]}, with the saturation constant
{extraction["saturation_log2"]} log2 units and the aggregate {extraction["aggregate"]}.
Drug order check: {extraction["drug_order_check"]}.

Mechanism classes are the drug-class column of the article's Table 1, read from the JATS
XML, not from the drug names. Drugs are ordered by class, so `class_sizes` = {sizes}
({sum(sizes)} drugs over {len(sizes)} classes) indexes the rows of `cross_resistance`
directly:

{classes}

Of the {summary["entries"]} off-block entries, {summary["nonzero"]} are positive and
{summary["at_saturation"]} sit at the saturation value 1; the largest is
{summary["max"]:.3f}. Collateral sensitivity is dropped to 0, so a zero off-block entry
here means "no positive median cross-resistance", which includes cells the source measured
as sensitivity. `source_collateral_log2.csv` keeps the measured values, signs included, so
the clipping is auditable.

## The source matrix

`source_collateral_log2.csv` is sheet "Figure1" as extracted: rows are the testing drug,
columns the 60 mutants labelled `<selecting drug>-M<n>`, values the source's log2 IC50
ratios in the source's own drug order (the order of Table 1).

Caveats carried from the source, all reported by it and not measured here: the four
mutants of a selecting drug are independent populations, so a column is one lineage, not a
mechanism; a cell written 0 means "inside 3 SEM of the ancestor", not "no effect"; and the
matrix is directional (evolved-on by tested-against), which is the direction C needs and
is never symmetrised.

Within-class measured cells are not used, because the rule sets a drug's own class entry to
1. For this source that drops the beta-lactam, tetracycline and quinolone blocks from the
off-block estimate; they remain in the CSV.
"""


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
