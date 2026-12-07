"""experiments/data/spreadsheet.py's two .xlsx views on one parse: the typed cell map and the stored-text rows agree, an absolute
relationship target and error cells are read by both, rows come back one per stored row in file order, and cell_float drops markers."""

import sys
import zipfile
from pathlib import Path

import pytest

DATA = Path(__file__).resolve().parents[1] / "experiments" / "data"
MAIN = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
DOCUMENT = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"


def _spreadsheet():
    sys.path.insert(0, str(DATA))
    try:
        return __import__("spreadsheet")
    finally:
        sys.path.remove(str(DATA))


def _book(path: Path, target: str) -> Path:
    """One sheet with shared and inline strings, numbers, an error and a boolean, a skipped row and an empty cell."""
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("xl/_rels/workbook.xml.rels",
                         '<?xml version="1.0"?><Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
                         f'<Relationship Id="rId1" Target="{target}"/></Relationships>')  # fmt: skip
        archive.writestr("xl/workbook.xml", f'<?xml version="1.0"?><workbook xmlns="{MAIN}" xmlns:r="{DOCUMENT}">'
                                            f'<sheets><sheet name="Table" sheetId="1" r:id="rId1"/></sheets></workbook>')  # fmt: skip
        archive.writestr("xl/sharedStrings.xml", f'<?xml version="1.0"?><sst xmlns="{MAIN}"><si><t>Country</t></si><si><t>2019</t></si></sst>')
        archive.writestr("xl/worksheets/sheet1.xml",
                         f'<?xml version="1.0"?><worksheet xmlns="{MAIN}"><sheetData>'
                         f'<row r="1"><c r="A1" t="s"><v>0</v></c><c r="B1" t="s"><v>1</v></c><c r="C1" t="inlineStr"><is><t>note</t></is></c></row>'
                         f'<row r="4"><c r="A4" t="inlineStr"><is><t>Finland</t></is></c><c r="B4"><v>12.5</v></c><c r="C4" t="e"><v>#NUM!</v></c>'
                         f'<c r="D4" t="b"><v>1</v></c><c r="E4"/></row>'
                         f"</sheetData></worksheet>")  # fmt: skip
    return path


@pytest.mark.parametrize("target", ["worksheets/sheet1.xml", "/xl/worksheets/sheet1.xml"])
def test_both_views_read_relative_and_absolute_targets_and_error_cells(tmp_path, target):
    spreadsheet = _spreadsheet()
    path = _book(tmp_path / "book.xlsx", target)
    typed = spreadsheet.read_xlsx(path)["Table"]
    assert typed == {(0, 0): "Country", (0, 1): "2019", (0, 2): "note", (3, 0): "Finland", (3, 1): 12.5, (3, 2): "#NUM!", (3, 3): 1.0}
    rows = spreadsheet.read_workbook(path)["Table"]
    assert rows == [["Country", "2019", "note"], ["Finland", "12.5", "#NUM!", "1", None]]  # one list per stored row, numbers as stored


def test_the_views_agree_on_every_stored_value(tmp_path):
    spreadsheet = _spreadsheet()
    path = _book(tmp_path / "book.xlsx", "worksheets/sheet1.xml")
    typed = spreadsheet.read_xlsx(path)["Table"]
    rows = spreadsheet.read_workbook(path)["Table"]
    stored_rows = sorted({r for r, _ in typed})
    for (r, c), value in typed.items():
        text = rows[stored_rows.index(r)][c]
        assert value == (float(text) if isinstance(value, float) else text)


def test_cell_float_reads_numbers_and_drops_markers():
    spreadsheet = _spreadsheet()
    assert spreadsheet.cell_float("12.5") == 12.5 and spreadsheet.cell_float(3.0) == 3.0
    assert spreadsheet.cell_float(None) is None and spreadsheet.cell_float("#NUM!") is None and spreadsheet.cell_float("-") is None
