"""Shared pieces of the stewardship data pulls: where they write, how they read documents, and the drug-class map.

The stewardship sources are hospital-side: an antibiogram published as a Word document, a
surveillance report published as a PDF with an .xlsx annex, per-isolate susceptibility rows
from NCBI Pathogen Detection, and journal articles. Each pull writes cleaned aggregates and a
raw_manifest.json under data/stewardship/<slug>/; the raw downloads stay under
data/stewardship/<slug>/raw/ (not committed) or wherever --raw-dir points.

Drug classes are ATC fourth-level groups, with cephalosporins split by generation as the ECDC
point prevalence survey tabulates them. The same map serves every source so that a prescribing
share from one source and a susceptibility from another land in the same column.
"""

import subprocess
import tempfile
import zipfile
from html.parser import HTMLParser
from pathlib import Path
from xml.etree import ElementTree as ET

from pull_common import ROOT

STEWARDSHIP_DIR = ROOT / "data" / "stewardship"
_W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"

# ATC fourth-level group -> label printed in ECDC PPS 2022-2023 Table 15 (the label is the mechanism name in instances)
ATC_GROUPS = {
    "J01AA": "Tetracyclines",
    "J01BA": "Amphenicols",
    "J01CA": "Penicillins, extended spectrum without anti-pseudomonal activity",
    "J01CE": "Beta-lactamase sensitive penicillins",
    "J01CF": "Beta-lactamase resistant penicillins",
    "J01CR": "Combinations of penicillins, incl. beta-lactamase inhibitors",
    "J01DB": "First-generation cephalosporins",
    "J01DC": "Second-generation cephalosporins",
    "J01DD": "Third-generation cephalosporins",
    "J01DE": "Fourth-generation cephalosporins",
    "J01DF": "Monobactams",
    "J01DH": "Carbapenems",
    "J01EA": "Trimethoprim and derivatives",
    "J01EC": "Intermediate-acting sulfonamides",
    "J01EE": "Combinations of sulfonamides and trimethoprim, incl. derivatives",
    "J01FA": "Macrolides",
    "J01FF": "Lincosamides",
    "J01FG": "Streptogramins",
    "J01GA": "Streptomycins",
    "J01GB": "Aminoglycosides",
    "J01M1": "First-generation quinolones",
    "J01M2": "Second-generation quinolones",
    "J01M3": "Third-generation quinolones",
    "J01XA": "Glycopeptide antibacterials",
    "J01XB": "Polymyxins",
    "J01XD": "Imidazole derivatives",
    "J01XE": "Nitrofuran derivatives",
    "J01XX": "Other antibacterials",
    "J04": "Antimycobacterials",
}

# Drug name (lower case, as NCBI Pathogen Detection and the Massachusetts antibiogram spell it) -> ATC group.
# Quinolone generations follow the ECDC PPS report's own grouping: nalidixic acid first, ciprofloxacin/levofloxacin
# /ofloxacin/norfloxacin second, moxifloxacin third. Veterinary-only agents are left out on purpose.
DRUG_ATC_GROUP = {
    "tetracycline": "J01AA", "doxycycline": "J01AA", "minocycline": "J01AA", "tigecycline": "J01AA",
    "chloramphenicol": "J01BA",
    "ampicillin": "J01CA", "amoxicillin": "J01CA", "piperacillin": "J01CA",
    "penicillin": "J01CE",
    "oxacillin": "J01CF",
    "amoxicillin-clavulanic acid": "J01CR", "amoxicillin + clavulanate": "J01CR",
    "ampicillin-sulbactam": "J01CR", "ampicillin + sulbactam": "J01CR",
    "piperacillin-tazobactam": "J01CR", "piperacillin + tazobactam": "J01CR",
    "ticarcillin-clavulanic acid": "J01CR", "ticarcillin + clavulanate": "J01CR",
    "cefazolin": "J01DB", "cephalexin": "J01DB", "cefadroxil": "J01DB",
    "cefoxitin": "J01DC", "cefuroxime": "J01DC", "cefotetan": "J01DC",
    "ceftriaxone": "J01DD", "cefotaxime": "J01DD", "ceftazidime": "J01DD", "cefpodoxime": "J01DD", "cefixime": "J01DD",
    "cefepime": "J01DE",
    "aztreonam": "J01DF",
    "meropenem": "J01DH", "imipenem": "J01DH", "ertapenem": "J01DH", "doripenem": "J01DH",
    "trimethoprim": "J01EA",
    "sulfisoxazole": "J01EC", "sulfamethoxazole": "J01EC",
    "trimethoprim-sulfamethoxazole": "J01EE", "trimethoprim + sulfamethoxazole": "J01EE",
    "azithromycin": "J01FA", "erythromycin": "J01FA", "clarithromycin": "J01FA",
    "clindamycin": "J01FF",
    "quinupristin-dalfopristin": "J01FG", "quinupristin + dalfopristin": "J01FG",
    "streptomycin": "J01GA",
    "gentamicin": "J01GB", "tobramycin": "J01GB", "amikacin": "J01GB", "kanamycin": "J01GB",
    "nalidixic acid": "J01M1",
    "ciprofloxacin": "J01M2", "levofloxacin": "J01M2", "ofloxacin": "J01M2", "norfloxacin": "J01M2",
    "moxifloxacin": "J01M3",
    "vancomycin": "J01XA", "teicoplanin": "J01XA",
    "colistin": "J01XB", "polymyxin b": "J01XB",
    "metronidazole": "J01XD",
    "nitrofurantoin": "J01XE",
    "linezolid": "J01XX", "daptomycin": "J01XX", "fosfomycin": "J01XX",
    "rifampin": "J04",
}


def atc_group(drug: str) -> str | None:
    """ATC group of a drug name as printed by a source, or None when the map has no entry."""
    key = drug.lower().replace("†", "").replace("*", "").strip()
    return DRUG_ATC_GROUP.get(key)


def docx_tables(path: Path) -> list[list[list[str]]]:
    """Every table of a .docx as rows of cell strings; a merged cell (gridSpan) is padded so columns stay aligned."""
    with zipfile.ZipFile(path) as z:
        root = ET.fromstring(z.read("word/document.xml"))
    tables = []
    for tbl in root.iter(_W + "tbl"):
        rows = []
        for tr in tbl.findall(_W + "tr"):
            cells: list[str] = []
            for tc in tr.findall(_W + "tc"):
                text = "".join(t.text or "" for t in tc.iter(_W + "t")).strip()
                span = tc.find(f"{_W}tcPr/{_W}gridSpan")
                cells.append(text)
                cells.extend([""] * (int(span.get(_W + "val")) - 1 if span is not None else 0))
            rows.append(cells)
        tables.append(rows)
    return tables


_PDF_TEXT_SCRIPT = """
ObjC.import('Quartz');
function run(argv) {
  const doc = $.PDFDocument.alloc.initWithURL($.NSURL.fileURLWithPath(argv[0]));
  const pages = [];
  for (let i = 0; i < doc.pageCount; i++) pages.push(ObjC.unwrap(doc.pageAtIndex(i).string));
  return pages.join('\\f');
}
"""


def pdf_pages(path: Path) -> list[str]:
    """Text of each page of a PDF, through the macOS PDFKit framework (osascript's JavaScript bridge)."""
    if not path.is_file():
        raise FileNotFoundError(path)
    with tempfile.NamedTemporaryFile("w", suffix=".js", delete=False) as script:
        script.write(_PDF_TEXT_SCRIPT)
    try:
        out = subprocess.run(["osascript", "-l", "JavaScript", script.name, str(path.resolve())],
                             check=True, capture_output=True, text=True)
    finally:
        Path(script.name).unlink()
    pages = out.stdout.split("\f")
    if pages == [""]:
        raise ValueError(f"PDFKit read no pages from {path}")
    return pages


class _TableParser(HTMLParser):
    def __init__(self):
        super().__init__()
        self.tables: list[list[list[str]]] = []
        self._table: list[list[str]] | None = None
        self._row: list[str] | None = None
        self._cell: list[str] | None = None

    def handle_starttag(self, tag, attrs):
        if tag == "table":
            self._table = []
        elif tag == "tr" and self._table is not None:
            self._row = []
        elif tag in ("td", "th") and self._row is not None:
            self._cell = []

    def handle_endtag(self, tag):
        if tag in ("td", "th") and self._cell is not None:
            self._row.append(" ".join("".join(self._cell).split()))
            self._cell = None
        elif tag == "tr" and self._row is not None:
            self._table.append(self._row)
            self._row = None
        elif tag == "table" and self._table is not None:
            self.tables.append(self._table)
            self._table = None

    def handle_data(self, data):
        if self._cell is not None:
            self._cell.append(data)


def html_tables(path: Path) -> list[list[list[str]]]:
    """Every <table> of an HTML page as rows of whitespace-normalised cell strings."""
    parser = _TableParser()
    parser.feed(path.read_text(encoding="utf-8", errors="replace"))
    return parser.tables
