"""Read .xls (BIFF8 in an OLE2 container) and .xlsx workbooks with the standard library only.

The repository installs no external code, so the supplementary tables of the data sources
and the surveillance downloads are parsed here rather than with a spreadsheet package. Only
what a value table needs is read: sheet names, and the string, number and cached-formula
cells of each sheet. Styles, formulas, charts and merged ranges are ignored.

Two views of a workbook:
  - read, read_xls and read_xlsx return {sheet name: {(row, column): value}} with zero-based
    indices and values that are either float or str (an .xlsx error or date cell keeps its
    stored text). Missing cells are absent from the mapping.
  - read_workbook returns, for an .xlsx workbook, {sheet name: [row, ...]} with one list per
    stored row in file order and each cell's stored text (None where a row has no cell), so
    numbers come back as the decimal strings the file holds; cell_float converts one.
Both .xlsx views come from the same parse of the package (_xlsx_sheets).
"""

import re
import struct
import zipfile
from xml.etree import ElementTree as ET

# OLE2 container
_OLE_SIGNATURE = b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1"
_FREE_SECTOR, _END_OF_CHAIN = 0xFFFFFFFF, 0xFFFFFFFE
_DIRECTORY_ENTRY = 128  # bytes
_STREAM_TYPE = 2  # directory entry object type for a stream

# BIFF record types
_BOF, _EOF, _BOUNDSHEET = 0x0809, 0x000A, 0x0085
_SST, _CONTINUE, _LABELSST, _LABEL = 0x00FC, 0x003C, 0x00FD, 0x0204
_NUMBER, _RK, _MULRK, _FORMULA, _STRING = 0x0203, 0x027E, 0x00BD, 0x0006, 0x0207
_WORKSHEET_SUBSTREAM = 0x0010

_XLSX_MAIN = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
_XLSX_DOC_RELS = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}"
_XLSX_PKG_RELS = "{http://schemas.openxmlformats.org/package/2006/relationships}"


class _Ole2:
    """The streams of an OLE2 compound file, read from bytes already in memory."""

    def __init__(self, data: bytes):
        if data[:8] != _OLE_SIGNATURE:
            raise ValueError("not an OLE2 compound file")
        self.data = data
        self.sector_size = 1 << struct.unpack_from("<H", data, 0x1E)[0]
        self.mini_sector_size = 1 << struct.unpack_from("<H", data, 0x20)[0]
        self.mini_cutoff = struct.unpack_from("<I", data, 0x38)[0]
        fat_count, dir_start = struct.unpack_from("<I", data, 0x2C)[0], struct.unpack_from("<I", data, 0x30)[0]
        mini_fat_start, difat_start = struct.unpack_from("<I", data, 0x3C)[0], struct.unpack_from("<I", data, 0x44)[0]
        self.fat = self._read_fat(fat_count, difat_start)
        self.mini_fat = self._chain_values(mini_fat_start)
        self.directory = self._read_directory(dir_start)
        root = self.directory[0]
        self.mini_stream = self._read_chain(root[2], root[3])

    def _sector(self, number: int) -> bytes:
        start = (number + 1) * self.sector_size
        return self.data[start : start + self.sector_size]

    def _read_fat(self, fat_count: int, difat_start: int) -> list[int]:
        """Collect the FAT sector numbers from the header's DIFAT and its continuation sectors, then read the FAT."""
        per_sector = self.sector_size // 4
        sectors = [n for n in struct.unpack_from("<109I", self.data, 0x4C) if n != _FREE_SECTOR]
        next_difat = difat_start
        while next_difat not in (_FREE_SECTOR, _END_OF_CHAIN) and len(sectors) < fat_count + per_sector:
            entries = struct.unpack(f"<{per_sector}I", self._sector(next_difat))
            sectors += [n for n in entries[:-1] if n != _FREE_SECTOR]
            next_difat = entries[-1]
        fat: list[int] = []
        for number in sectors[:fat_count]:
            fat += list(struct.unpack(f"<{per_sector}I", self._sector(number)))
        return fat

    def _chain_values(self, start: int) -> list[int]:
        """The 32-bit values stored in the sector chain beginning at `start`, as one list."""
        per_sector = self.sector_size // 4
        values: list[int] = []
        number = start
        while number not in (_FREE_SECTOR, _END_OF_CHAIN):
            values += list(struct.unpack(f"<{per_sector}I", self._sector(number)))
            number = self.fat[number]
        return values

    def _read_chain(self, start: int, size: int, mini: bool = False) -> bytes:
        """Follow a sector chain and return the first `size` bytes of the stream it holds."""
        table, unit = (self.mini_fat, self.mini_sector_size) if mini else (self.fat, self.sector_size)
        out, number, seen = bytearray(), start, set()
        while number not in (_FREE_SECTOR, _END_OF_CHAIN) and len(out) < size:
            if number in seen:
                raise ValueError("cycle in the sector chain of an OLE2 stream")
            seen.add(number)
            if mini:
                out += self.mini_stream[number * unit : (number + 1) * unit]
            else:
                out += self._sector(number)
            number = table[number]
        return bytes(out[:size])

    def _read_directory(self, start: int) -> list[tuple[str, int, int, int]]:
        """(name, object type, starting sector, stream size) per directory entry."""
        raw, entries = self._read_chain(start, len(self.data)), []
        for offset in range(0, len(raw) - _DIRECTORY_ENTRY + 1, _DIRECTORY_ENTRY):
            entry = raw[offset : offset + _DIRECTORY_ENTRY]
            length = struct.unpack_from("<H", entry, 64)[0]
            name = entry[: max(0, length - 2)].decode("utf-16-le", "replace")
            kind = entry[66]
            sector, size = struct.unpack_from("<I", entry, 116)[0], struct.unpack_from("<Q", entry, 120)[0]
            entries.append((name, kind, sector, size))
        return entries

    def stream(self, *names: str) -> bytes:
        """The named stream, by the first of `names` present. Small streams come from the mini stream."""
        for name in names:
            for entry_name, kind, sector, size in self.directory:
                if entry_name == name and kind == _STREAM_TYPE:
                    return self._read_chain(sector, size, mini=size < self.mini_cutoff)
        raise KeyError(f"no stream named any of {names} in the OLE2 file")


def _records(stream: bytes):
    """Yield (type, payload) over a BIFF record stream."""
    offset = 0
    while offset + 4 <= len(stream):
        kind, length = struct.unpack_from("<HH", stream, offset)
        yield kind, stream[offset + 4 : offset + 4 + length]
        offset += 4 + length


def _unicode_string(data: bytes, offset: int, length_bytes: int = 2) -> tuple[str, int]:
    """Read an XLUnicodeString at `offset`; return the text and the offset just past it."""
    if length_bytes == 2:
        count = struct.unpack_from("<H", data, offset)[0]
        offset += 2
    else:
        count, offset = data[offset], offset + 1
    flags, offset = data[offset], offset + 1
    wide, rich, far_east = flags & 0x01, flags & 0x08, flags & 0x04
    runs = struct.unpack_from("<H", data, offset)[0] if rich else 0
    offset += 2 if rich else 0
    extra = struct.unpack_from("<I", data, offset)[0] if far_east else 0
    offset += 4 if far_east else 0
    size = count * (2 if wide else 1)
    text = data[offset : offset + size].decode("utf-16-le" if wide else "latin-1", "replace")
    return text, offset + size + 4 * runs + extra


def _shared_strings(payloads: list[bytes]) -> list[str]:
    """Rebuild the shared string table from an SST record and its CONTINUE records.

    A string may straddle a record boundary, in which case the next record starts with a
    flag byte saying whether the rest of that string is wide, so the pieces are joined on
    a single buffer with the boundaries kept.
    """
    unique = struct.unpack_from("<I", payloads[0], 4)[0]
    buffer, boundaries = bytearray(payloads[0][8:]), []
    for payload in payloads[1:]:
        boundaries.append(len(buffer))
        buffer += payload
    strings, offset = [], 0
    while len(strings) < unique:
        count = struct.unpack_from("<H", buffer, offset)[0]
        flags = buffer[offset + 2]
        wide, rich, far_east = flags & 0x01, flags & 0x08, flags & 0x04
        cursor = offset + 3
        runs = struct.unpack_from("<H", buffer, cursor)[0] if rich else 0
        cursor += 2 if rich else 0
        extra = struct.unpack_from("<I", buffer, cursor)[0] if far_east else 0
        cursor += 4 if far_east else 0
        text, taken = "", 0
        while taken < count:  # one piece per record the string spans
            next_boundary = min([b for b in boundaries if b > cursor], default=len(buffer))
            room = next_boundary - cursor
            chars = min(count - taken, room // (2 if wide else 1))
            size = chars * (2 if wide else 1)
            text += buffer[cursor : cursor + size].decode("utf-16-le" if wide else "latin-1", "replace")
            cursor, taken = cursor + size, taken + chars
            if taken < count:  # the CONTINUE record restates the width of the remaining characters
                wide = buffer[cursor] & 0x01
                cursor += 1
        strings.append(text)
        offset = cursor + 4 * runs + extra
    return strings


def _rk_value(rk: int) -> float:
    """Decode an RK number: a 30-bit integer or the top 30 bits of a double, optionally divided by 100."""
    if rk & 0x02:
        value = float(struct.unpack("<i", struct.pack("<I", rk))[0] >> 2)
    else:
        value = struct.unpack("<d", b"\x00\x00\x00\x00" + struct.pack("<I", rk & 0xFFFFFFFC))[0]
    return value / 100.0 if rk & 0x01 else value


def read_xls(path) -> dict[str, dict[tuple[int, int], float | str]]:
    """Sheet name -> {(row, column): value} for a BIFF8 .xls workbook."""
    with open(path, "rb") as handle:
        ole = _Ole2(handle.read())
    stream = ole.stream("Workbook", "Book")
    records = list(_records(stream))
    sheets: list[tuple[int, str]] = []
    sst_payloads: list[bytes] = []
    for index, (kind, payload) in enumerate(records):
        if kind == _BOUNDSHEET:
            name, _ = _unicode_string(payload, 6, length_bytes=1)
            sheets.append((struct.unpack_from("<I", payload, 0)[0], name))
        elif kind == _SST:
            sst_payloads = [payload]
            for next_kind, next_payload in records[index + 1 :]:
                if next_kind != _CONTINUE:
                    break
                sst_payloads.append(next_payload)
    strings = _shared_strings(sst_payloads) if sst_payloads else []
    if not sheets:
        raise ValueError("the workbook stream has no BOUNDSHEET record")

    offsets = {position: name for position, name in sheets}
    out: dict[str, dict[tuple[int, int], float | str]] = {name: {} for _, name in sheets}
    current: dict[tuple[int, int], float | str] | None = None
    last_formula: tuple[int, int] | None = None
    offset = 0
    while offset + 4 <= len(stream):
        kind, length = struct.unpack_from("<HH", stream, offset)
        payload = stream[offset + 4 : offset + 4 + length]
        if kind == _BOF and offset in offsets:
            current = out[offsets[offset]] if struct.unpack_from("<H", payload, 2)[0] == _WORKSHEET_SUBSTREAM else None
        elif current is not None and kind == _EOF:
            current = None
        elif current is not None and length >= 6:
            row, column = struct.unpack_from("<HH", payload, 0)
            if kind == _LABELSST:
                index = struct.unpack_from("<I", payload, 6)[0]
                if index < len(strings):
                    current[row, column] = strings[index]
            elif kind == _LABEL:
                current[row, column], _ = _unicode_string(payload, 6)
            elif kind == _NUMBER:
                current[row, column] = struct.unpack_from("<d", payload, 6)[0]
            elif kind == _RK:
                current[row, column] = _rk_value(struct.unpack_from("<I", payload, 6)[0])
            elif kind == _MULRK:
                for step in range((length - 6) // 6):
                    rk = struct.unpack_from("<I", payload, 4 + 6 * step + 2)[0]
                    current[row, column + step] = _rk_value(rk)
            elif kind == _FORMULA:
                last_formula = (row, column)
                if payload[12:14] != b"\xff\xff":  # a cached number, not a string or an error
                    current[row, column] = struct.unpack_from("<d", payload, 6)[0]
        elif current is not None and kind == _STRING and last_formula is not None:  # cached text of the formula cell just read
            current[last_formula], _ = _unicode_string(payload, 0)
        offset += 4 + length
    return out


def _column_index(reference: str) -> tuple[int, int]:
    """'BC12' -> (row 11, column 54), both zero-based."""
    match = re.fullmatch(r"([A-Z]+)([0-9]+)", reference)
    if not match:
        raise ValueError(f"not a cell reference: {reference!r}")
    letters, row = match.groups()
    column = 0
    for letter in letters:
        column = column * 26 + ord(letter) - ord("A") + 1
    return int(row) - 1, column - 1


def _xlsx_member(target: str) -> str:
    """A worksheet's part name from its relationship target: an absolute target starts at the package root, a relative one at xl/."""
    if target.startswith("/"):
        return target.lstrip("/")
    return target if target.startswith("xl/") else "xl/" + target


def _xlsx_sheets(path):
    """Yield (sheet name, rows) in workbook order; each row is a list of (reference, type, stored text) for its <c> cells.

    The stored text is the shared string for a shared-string cell, the joined <t> text of an
    inline string, and the <v> text otherwise (None when the cell has neither).
    """
    with zipfile.ZipFile(path) as archive:
        rels = {r.attrib["Id"]: r.attrib["Target"] for r in ET.fromstring(archive.read("xl/_rels/workbook.xml.rels")).iter(_XLSX_PKG_RELS + "Relationship")}
        workbook = ET.fromstring(archive.read("xl/workbook.xml"))
        try:
            table = ET.fromstring(archive.read("xl/sharedStrings.xml"))
            strings = ["".join(node.text or "" for node in item.iter(_XLSX_MAIN + "t")) for item in table.iter(_XLSX_MAIN + "si")]
        except KeyError:
            strings = []
        for sheet in workbook.iter(_XLSX_MAIN + "sheet"):
            member = _xlsx_member(rels[sheet.attrib[_XLSX_DOC_RELS + "id"]])
            rows = []
            for row in ET.fromstring(archive.read(member)).iter(_XLSX_MAIN + "row"):
                cells = []
                for cell in row.findall(_XLSX_MAIN + "c"):
                    kind, value = cell.attrib.get("t", "n"), cell.find(_XLSX_MAIN + "v")
                    if value is None:
                        inline = cell.find(_XLSX_MAIN + "is")
                        text = "".join(node.text or "" for node in inline.iter(_XLSX_MAIN + "t")) if inline is not None else None
                    elif kind == "s":
                        text = strings[int(value.text)]
                    else:
                        text = value.text
                    cells.append((cell.attrib["r"], kind, text))
                rows.append(cells)
            yield sheet.attrib["name"], rows


def read_xlsx(path) -> dict[str, dict[tuple[int, int], float | str]]:
    """Sheet name -> {(row, column): value} for an .xlsx workbook; empty text is absent, numeric and boolean cells are floats."""
    out: dict[str, dict[tuple[int, int], float | str]] = {}
    for name, rows in _xlsx_sheets(path):
        cells: dict[tuple[int, int], float | str] = {}
        for row in rows:
            for reference, kind, text in row:
                if text is None or text == "":
                    continue
                cells[_column_index(reference)] = float(text) if kind in ("n", "b") else text
        out[name] = cells
    return out


def read_workbook(path) -> dict[str, list[list[str | None]]]:
    """Sheet name -> one list per stored row of an .xlsx workbook, in file order, holding each cell's stored text (None where no cell)."""
    out: dict[str, list[list[str | None]]] = {}
    for name, rows in _xlsx_sheets(path):
        dense = []
        for row in rows:
            by_column = {_column_index(reference)[1]: text for reference, _, text in row}
            dense.append([by_column.get(i) for i in range(max(by_column) + 1 if by_column else 0)])
        out[name] = dense
    return out


def cell_float(value: str | float | None) -> float | None:
    """A stored cell text as a number; blanks, dashes, error codes and text markers are missing values (None)."""
    if value is None:
        return None
    try:
        return float(value)
    except ValueError:
        return None


def read(path) -> dict[str, dict[tuple[int, int], float | str]]:
    """Dispatch on the file name: .xlsx and .xlsm go to read_xlsx, anything else to read_xls."""
    return read_xlsx(path) if str(path).lower().endswith((".xlsx", ".xlsm")) else read_xls(path)
