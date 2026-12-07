"""The shared extraction rule that turns a measured collateral table into an instance matrix C.

C has one row per drug and one column per resistance mechanism class, and lives in [0, 1]
because that is what ocmdp.core.coupling.CrossResistanceCoupling accepts. The rule is one
rule for every source, fixed in decisions/2026-12-05-oc-mdp.md before any value was read:

1. Columns are the mechanism classes of the source's own drug table. Rows are ordered so
   that each class is contiguous.
2. C[a, j] = 1 when drug a belongs to class j.
3. Off-block: the median of the measured signed log2 fold changes of drug a against
   lineages selected by a drug of class j, clipped below at 0 (collateral sensitivity is
   dropped, since the selection model has no term for pressure away from resistance) and
   divided by SATURATION_LOG2, clipped above at 1.
4. A class with no selecting drug in the source is unmeasured: that column keeps only its
   diagonal block, and the caller records the class as unmeasured.
5. Measured cells inside a drug's own class are not used; rule 2 already fixes those.

Scripts in this directory read one downloaded file each, pass it through this module and
write data/instances/<slug>/. They take the downloaded path as an argument and never
import anything from the directory the file sits in.
"""

import hashlib
import json
import re
from pathlib import Path
from statistics import median
from xml.etree import ElementTree as ET

SATURATION_LOG2 = 4.0  # log2 fold change at which cross-resistance counts as full selection pressure
INSTANCE_SCHEMA = 1
ROOT = Path(__file__).resolve().parents[2]


def sha256(path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def coupling_matrix(mechanism_of_drug: list[int], n_mechanisms: int, measured: dict[tuple[int, int], list[float]]) -> list[list[float]]:
    """Apply the rule. `measured[(drug, mechanism)]` holds signed log2 fold changes; own-class keys are ignored."""
    matrix = [[0.0] * n_mechanisms for _ in mechanism_of_drug]
    for drug, mechanism in enumerate(mechanism_of_drug):
        matrix[drug][mechanism] = 1.0
    for (drug, mechanism), values in measured.items():
        if mechanism == mechanism_of_drug[drug] or not values:
            continue
        matrix[drug][mechanism] = min(1.0, max(0.0, median(values)) / SATURATION_LOG2)
    return matrix


def class_sizes(mechanism_of_drug: list[int], n_mechanisms: int) -> list[int]:
    """Drugs per mechanism class, in column order. Raises unless each class is a contiguous run of rows."""
    sizes = [0] * n_mechanisms
    for mechanism in mechanism_of_drug:
        sizes[mechanism] += 1
    if mechanism_of_drug != sorted(mechanism_of_drug) or 0 in sizes:
        raise ValueError("drugs must be ordered by mechanism class and every class must hold at least one drug")
    return sizes


def jats_tables(path) -> dict[str, list[list[str]]]:
    """{table label: rows of cell text} from an NCBI efetch JATS XML article.

    Cells are flattened to their text with whitespace collapsed; a cell's colspan and
    rowspan are ignored, so a table with merged cells needs checking by the caller.
    """
    tree = ET.parse(path)
    tables: dict[str, list[list[str]]] = {}
    for wrap in tree.iter("table-wrap"):
        label = wrap.findtext("label") or wrap.get("id") or f"table-{len(tables)}"
        rows = []
        for row in wrap.iter("tr"):
            cells = []
            for cell in row:
                if cell.tag in ("td", "th"):
                    cells.append(re.sub(r"\s+", " ", "".join(cell.itertext())).strip())
            rows.append(cells)
        tables[label.strip()] = rows
    return tables


def instance_record(slug: str, source: dict, extraction: dict, drugs: list[dict], mechanisms: list[str],
                    matrix: list[list[float]], extras: dict | None = None) -> dict:  # fmt: skip
    """Assemble instance.json. `drugs` entries carry code, name and mechanism; rows of `matrix` follow `drugs`."""
    mechanism_of_drug = [mechanisms.index(drug["mechanism"]) for drug in drugs]
    sizes = class_sizes(mechanism_of_drug, len(mechanisms))
    if len(matrix) != len(drugs) or any(len(row) != len(mechanisms) for row in matrix):
        raise ValueError(f"matrix shape does not match {len(drugs)} drugs by {len(mechanisms)} mechanisms")
    return {
        "schema": INSTANCE_SCHEMA,
        "slug": slug,
        "source": source,
        "extraction": {"saturation_log2": SATURATION_LOG2, "aggregate": "median", **extraction},
        "mechanisms": mechanisms,
        "class_sizes": sizes,
        "drugs": drugs,
        "cross_resistance": matrix,
        **(extras or {}),
    }


def write_instance(record: dict, readme: str) -> Path:
    """Write data/instances/<slug>/instance.json and README.md, and return the directory."""
    directory = ROOT / "data" / "instances" / record["slug"]
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "instance.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8", newline="\n")
    (directory / "README.md").write_text(readme, encoding="utf-8", newline="\n")
    return directory


def write_table(directory: Path, name: str, header: list[str], rows: list[tuple[str, list]]) -> Path:
    """Write a labelled numeric table as CSV: `header` after the row-label column, one line per row."""
    lines = [",".join(["row"] + header)]
    for label, values in rows:
        lines.append(",".join([label] + [("" if v is None else f"{v:g}") for v in values]))
    path = directory / name
    path.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    return path
