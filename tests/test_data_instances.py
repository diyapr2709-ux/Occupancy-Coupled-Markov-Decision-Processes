"""The measured instances under data/instances/, their loader, and the extraction rule that built them.

Every digest below is pinned: a changed source file, a re-extraction from a different
download, or a hand edit of an instance has to be noticed here rather than inside a run.
"""

import hashlib
import json
import math
import sys
import zipfile
from pathlib import Path
from statistics import median

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
INSTANCES = ROOT / "data" / "instances"
SATURATION_LOG2 = 4.0  # the rule's constant; the instances were built with it and must still satisfy it

# slug -> (drugs, mechanisms, class sizes), and the SHA-256 of every file the extraction read
EXPECTED = {
    "lazar-2013-ecoli-24drug": {
        "shape": (24, 9),
        "class_sizes": [4, 3, 1, 1, 5, 2, 3, 2, 3],
        "sources": {
            "msb201357-s2.xls": "29f9d96e1c83dcd01b4ba636570dffcee5acd4f8c3b0c7fce5f6a7a65bcdb3f7",
            "PMC3817406.xml": "dcdc8014df9a5d16b7e08468b1e18fff89711cc6d9638164254208d936333a16",
        },
        "extracted": {"source_collateral_sensitivity.csv": "7733940cfd5b38c3d3d0b1991cf89509a8406eecf2222dc17f59903c250b87d1"},
    },
    "podnecky-2018-ecoli-17drug": {
        "shape": (17, 10),
        "class_sizes": [5, 1, 1, 1, 1, 1, 1, 1, 3, 2],
        "sources": {"PMC6131505.xml": "fc416728c83c38403b80695ba5bca3b7836b866c16d60ab29c90fe05ba30fcf4"},
        "extracted": {},
    },
    "maltas-wood-2019-efaecalis-15drug": {
        "shape": (15, 10),
        "class_sizes": [1, 3, 1, 3, 1, 1, 1, 2, 1, 1],
        "sources": {
            "pbio.3000515.s017.xlsx": "cee74fcdaf3462e757ba5f54e850e90b47f1b4a457b4dd260bca80c139ef0832",
            "PMC6834293.xml": "564bdb67458fe7ba59cedf265690f96e62fd90ebc7c18a208ceb92f2b9cb172d",
        },
        "extracted": {"source_collateral_log2.csv": "511a262af36957f6f02a8b1b89b6f2fe5cabd9fd11a86e99204f5bfd52483c6e"},
    },
}


def _script(name: str):
    sys.path.insert(0, str(ROOT / "experiments"))
    try:
        return __import__(name)
    finally:
        sys.path.remove(str(ROOT / "experiments"))


def _data_script(name: str):
    sys.path.insert(0, str(ROOT / "experiments" / "data"))
    try:
        return __import__(name)
    finally:
        sys.path.remove(str(ROOT / "experiments" / "data"))


def _digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _table(path: Path) -> tuple[list[str], list[str], list[list[float | None]]]:
    """A CSV written by experiments/data/extract.write_table: column labels, row labels, values."""
    lines = path.read_text(encoding="utf-8").strip().split("\n")
    columns = lines[0].split(",")[1:]
    rows, values = [], []
    for line in lines[1:]:
        parts = line.split(",")
        rows.append(parts[0])
        values.append([None if cell == "" else float(cell) for cell in parts[1:]])
    return columns, rows, values


@pytest.fixture(scope="module")
def instances():
    return _script("instances")


@pytest.mark.parametrize("slug", sorted(EXPECTED))
def test_every_instance_loads_with_the_expected_shape(instances, slug):
    instance = instances.load(slug)
    drugs, mechanisms = EXPECTED[slug]["shape"]
    assert (instance.n_drugs, instance.n_mechanisms) == (drugs, mechanisms)
    assert list(instance.class_sizes) == EXPECTED[slug]["class_sizes"]
    assert sum(instance.class_sizes) == drugs
    assert len(instance.cross_resistance) == drugs
    assert all(len(row) == mechanisms for row in instance.cross_resistance)


@pytest.mark.parametrize("slug", sorted(EXPECTED))
def test_matrix_entries_lie_in_the_unit_interval(instances, slug):
    matrix = np.asarray(instances.load(slug).cross_resistance)
    assert np.isfinite(matrix).all()
    assert matrix.min() >= 0.0 and matrix.max() <= 1.0


@pytest.mark.parametrize("slug", sorted(EXPECTED))
def test_row_structure_is_one_full_own_class_entry_per_drug(instances, slug):
    """Each drug selects fully for its own class, classes are contiguous runs of rows, and no row is all zero."""
    instance = instances.load(slug)
    matrix = np.asarray(instance.cross_resistance)
    own = [index for index, size in enumerate(instance.class_sizes) for _ in range(size)]
    for drug, mechanism in enumerate(own):
        assert matrix[drug, mechanism] == 1.0
        assert matrix[drug].max() > 0.0
    assert own == sorted(own)


@pytest.mark.parametrize("slug", sorted(EXPECTED))
def test_recorded_source_digests_are_the_pinned_ones(slug):
    record = json.loads((INSTANCES / slug / "instance.json").read_text(encoding="utf-8"))
    recorded = {entry["name"]: entry["sha256"] for entry in record["source"]["files"]}
    assert recorded == EXPECTED[slug]["sources"]
    assert all(len(digest) == 64 and int(digest, 16) >= 0 for digest in recorded.values())


@pytest.mark.parametrize("slug", sorted(EXPECTED))
def test_extracted_source_tables_match_their_digests(slug):
    for name, digest in EXPECTED[slug]["extracted"].items():
        assert _digest(INSTANCES / slug / name) == digest


@pytest.mark.parametrize("slug", sorted(EXPECTED))
def test_readme_names_licence_citation_and_every_digest(slug):
    readme = (INSTANCES / slug / "README.md").read_text(encoding="utf-8")
    record = json.loads((INSTANCES / slug / "instance.json").read_text(encoding="utf-8"))
    assert record["source"]["licence"] in readme
    assert record["source"]["citation"] in readme
    assert record["source"]["access_date"] in readme
    assert record["extraction"]["script"] in readme
    for entry in record["source"]["files"]:
        assert entry["sha256"] in readme and entry["url"] in readme


@pytest.mark.parametrize("slug", sorted(EXPECTED))
def test_unmeasured_mechanisms_have_no_off_block_entry(instances, slug):
    """A class the source never selected for must carry only its own drugs' entries, never a non-zero elsewhere."""
    instance = instances.load(slug)
    matrix = np.asarray(instance.cross_resistance)
    own = [index for index, size in enumerate(instance.class_sizes) for _ in range(size)]
    for name in instance.unmeasured_mechanisms:
        column = instance.mechanisms.index(name)
        for drug, mechanism in enumerate(own):
            if mechanism != column:
                assert matrix[drug, column] == 0.0


def test_loader_rejects_a_matrix_outside_the_unit_interval(instances, tmp_path, monkeypatch):
    record = json.loads((INSTANCES / "maltas-wood-2019-efaecalis-15drug" / "instance.json").read_text(encoding="utf-8"))
    record["slug"] = "broken"
    record["cross_resistance"][0][1] = 1.5
    directory = tmp_path / "broken"
    directory.mkdir()
    (directory / "instance.json").write_text(json.dumps(record), encoding="utf-8")
    monkeypatch.setattr(instances, "INSTANCES", tmp_path)
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        instances.load("broken")


def test_loader_rejects_drugs_not_ordered_by_class(instances, tmp_path, monkeypatch):
    record = json.loads((INSTANCES / "maltas-wood-2019-efaecalis-15drug" / "instance.json").read_text(encoding="utf-8"))
    record["slug"] = "shuffled"
    record["drugs"][0], record["drugs"][-1] = record["drugs"][-1], record["drugs"][0]
    directory = tmp_path / "shuffled"
    directory.mkdir()
    (directory / "instance.json").write_text(json.dumps(record), encoding="utf-8")
    monkeypatch.setattr(instances, "INSTANCES", tmp_path)
    with pytest.raises(ValueError, match="ordered by mechanism class"):
        instances.load("shuffled")


@pytest.mark.parametrize("slug", sorted(EXPECTED))
def test_the_coupling_operator_accepts_every_instance(instances, slug):
    from ocmdp.core.coupling import CrossResistanceCoupling

    instance = instances.load(slug)
    coupling = CrossResistanceCoupling(instance.cross_resistance)
    assert (coupling.n_drugs, coupling.n_mechanisms) == (instance.n_drugs, instance.n_mechanisms)
    pressure = coupling(np.full(instance.n_drugs, 1.0 / instance.n_drugs))  # a uniform policy's selection pressure
    assert pressure.shape == (instance.n_mechanisms,)
    assert pressure.min() >= 0.0 and pressure.max() <= 1.0


@pytest.mark.parametrize("slug", sorted(EXPECTED))
def test_train_agent_builds_an_environment_carrying_the_pending_occupancy(instances, slug):
    """--instance reaches the environment, and the pending occupancy is still in the observation."""
    train_agent = _script("train_agent")
    instance = instances.load(slug)
    env = train_agent.make_env(0.0, instance.class_sizes, None, None, instance.cross_resistance)
    train_agent.assert_pending_occupancy(env)  # raises if the last delay quarters of prescribing are missing
    toy = env.unwrapped
    assert toy.config.cross_resistance == instance.cross_resistance
    assert toy.action_space.n == instance.n_drugs
    assert toy.coupling.n_mechanisms == instance.n_mechanisms


def test_train_agent_refuses_an_instance_together_with_class_sizes():
    import subprocess

    result = subprocess.run([sys.executable, str(ROOT / "experiments" / "train_agent.py"), "--tier", "dev", "--condition", "c-given",
                             "--instance", "lazar-2013-ecoli-24drug", "--class-sizes", "3", "3"],
                            capture_output=True, text=True, cwd=ROOT)  # fmt: skip
    assert result.returncode != 0
    assert "drop --class-sizes" in result.stderr


def test_lazar_source_matrix_is_the_binary_sensitivity_matrix_of_the_paper():
    slug = "lazar-2013-ecoli-24drug"
    record = json.loads((INSTANCES / slug / "instance.json").read_text(encoding="utf-8"))
    columns, rows, values = _table(INSTANCES / slug / record["source_matrix"]["file"])
    assert len(rows) == len(columns) == 24 and set(rows) == set(columns)
    assert all(value in (0.0, 1.0, None) for row in values for value in row)
    called = sum(1 for row in values for value in row if value == 1.0)
    assert called == record["source_matrix"]["sensitivity_cells"]
    pairs = sum(1 for i, a in enumerate(rows) for j, b in enumerate(columns)
                if i < j and (values[i][j] == 1.0 or values[j][i] == 1.0))  # fmt: skip
    assert pairs == record["source_matrix"]["pairs_with_sensitivity_either_direction"]
    assert pairs / (24 * 23 / 2) >= 0.35  # the source reports at least 35% of pairs sensitive in one direction
    mechanism = {drug["code"]: drug["mechanism"] for drug in record["drugs"]}
    within = [(a, b) for i, a in enumerate(rows) for j, b in enumerate(columns)
              if values[i][j] == 1.0 and a != b and mechanism[a] == mechanism[b]]  # fmt: skip
    assert [f"{a}->{b}" for a, b in within] == record["source_matrix"]["within_class_sensitivity_pairs"]


def test_maltas_matrix_is_the_rule_applied_to_its_source_table():
    """Recompute C from the extracted log2 values: median per class, sensitivity clipped, divided by the saturation constant."""
    slug = "maltas-wood-2019-efaecalis-15drug"
    record = json.loads((INSTANCES / slug / "instance.json").read_text(encoding="utf-8"))
    columns, rows, values = _table(INSTANCES / slug / record["source_matrix"]["file"])
    per_drug = record["source_matrix"]["mutants_per_drug"]
    assert len(rows) == 15 and len(columns) == 15 * per_drug
    mechanism = {drug["code"]: drug["mechanism"] for drug in record["drugs"]}
    selecting = [column.rsplit("-M", 1)[0] for column in columns]
    for drug, row in zip(record["drugs"], record["cross_resistance"]):
        measured = values[rows.index(drug["code"])]
        for index, name in enumerate(record["mechanisms"]):
            cells = [value for value, code in zip(measured, selecting) if mechanism[code] == name]
            expected = 1.0 if drug["mechanism"] == name else min(1.0, max(0.0, median(cells)) / SATURATION_LOG2)
            assert row[index] == pytest.approx(expected)


def test_maltas_drug_order_is_confirmed_by_the_reported_direct_resistance():
    """The mean of each drug's own four mutants must equal the direct resistance the source reports."""
    slug = "maltas-wood-2019-efaecalis-15drug"
    record = json.loads((INSTANCES / slug / "instance.json").read_text(encoding="utf-8"))
    reported = record["source_matrix"]["direct_resistance_reported"]
    columns, rows, values = _table(INSTANCES / slug / record["source_matrix"]["file"])
    per_drug = record["source_matrix"]["mutants_per_drug"]
    for index, code in enumerate(rows):
        own = values[index][index * per_drug : (index + 1) * per_drug]
        assert sum(own) / per_drug == pytest.approx(reported[code], abs=0.01)


def test_data_instances_differ_from_the_block_instance_of_the_same_class_sizes(instances):
    """The Maltas instance's off-block entries are real: its rows are not the block matrix's rows."""
    train_agent = _script("train_agent")
    instance = instances.load("maltas-wood-2019-efaecalis-15drug")
    block = np.asarray(train_agent.cross_resistance(instance.class_sizes))
    measured = np.asarray(instance.cross_resistance)
    assert block.shape == measured.shape
    assert not np.array_equal(block, measured)
    assert (measured > 0).sum() > (block > 0).sum()


def test_within_class_rows_of_a_measured_instance_are_no_longer_interchangeable(instances):
    """Off-block entries break the identical-row classes, so the class list is the thing to use, not identical rows."""
    from ocmdp.core.coupling import CrossResistanceCoupling

    instance = instances.load("maltas-wood-2019-efaecalis-15drug")
    classes = CrossResistanceCoupling(instance.cross_resistance).identical_row_classes()
    assert len(classes) == instance.n_drugs  # every drug its own class, unlike the block instance
    assert sorted(instance.class_sizes, reverse=True)[0] > 1  # the recorded partition does have multi-drug classes


def test_the_extraction_rule_clips_sensitivity_and_saturates():
    extract = _data_script("extract")
    mechanism_of_drug = [0, 0, 1]
    measured = {(0, 1): [-3.0, -1.0], (1, 1): [2.0, 2.0], (2, 0): [40.0]}
    matrix = extract.coupling_matrix(mechanism_of_drug, 2, measured)
    assert matrix[0] == [1.0, 0.0]  # a negative median is collateral sensitivity and clips to zero
    assert matrix[1] == [1.0, 0.5]  # 2 log2 units is half the saturation constant
    assert matrix[2] == [1.0, 1.0]  # far past saturation, and its own class is still 1
    assert extract.SATURATION_LOG2 == SATURATION_LOG2


def test_the_extraction_rule_ignores_a_drugs_own_class():
    extract = _data_script("extract")
    matrix = extract.coupling_matrix([0, 1], 2, {(0, 0): [-9.0], (1, 1): [9.0]})
    assert matrix == [[1.0, 0.0], [0.0, 1.0]]


def test_class_sizes_refuses_drugs_that_are_not_grouped():
    extract = _data_script("extract")
    with pytest.raises(ValueError, match="ordered by mechanism class"):
        extract.class_sizes([0, 1, 0], 2)
    with pytest.raises(ValueError, match="at least one drug"):
        extract.class_sizes([0, 0], 2)


def test_the_xlsx_reader_reads_strings_numbers_and_sparse_rows(tmp_path):
    """A workbook written here, so the reader is checked without needing a downloaded file."""
    spreadsheet = _data_script("spreadsheet")
    path = tmp_path / "book.xlsx"
    main = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
    document = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("xl/_rels/workbook.xml.rels",
                         '<?xml version="1.0"?><Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
                         '<Relationship Id="rId1" Target="worksheets/sheet1.xml"/></Relationships>')  # fmt: skip
        archive.writestr("xl/workbook.xml", f'<?xml version="1.0"?><workbook xmlns="{main}" xmlns:r="{document}">'
                                            f'<sheets><sheet name="Only" sheetId="1" r:id="rId1"/></sheets></workbook>')  # fmt: skip
        archive.writestr("xl/sharedStrings.xml", f'<?xml version="1.0"?><sst xmlns="{main}" count="2" uniqueCount="2">'
                                                 f"<si><t>label</t></si><si><t>other</t></si></sst>")  # fmt: skip
        archive.writestr("xl/worksheets/sheet1.xml",
                         f'<?xml version="1.0"?><worksheet xmlns="{main}"><sheetData>'
                         f'<row r="1"><c r="A1" t="s"><v>0</v></c><c r="C1"><v>-2.5</v></c></row>'
                         f'<row r="3"><c r="AB3" t="s"><v>1</v></c><c r="AC3"><v>7</v></c><c r="AD3"/></row>'
                         f"</sheetData></worksheet>")  # fmt: skip
    cells = spreadsheet.read(path)["Only"]
    assert cells == {(0, 0): "label", (0, 2): -2.5, (2, 27): "other", (2, 28): 7.0}


def test_the_xls_reader_reads_the_downloaded_sources_when_they_are_present():
    """Run where the downloads still exist: set OCMDP_SOURCE_DIR to the directory holding them.

    The .xls reader cannot be checked against a committed fixture, because no downloaded
    file is kept in the repository; the committed record is the extracted instance.
    """
    import os

    directory = os.environ.get("OCMDP_SOURCE_DIR")
    if not directory:
        pytest.skip("set OCMDP_SOURCE_DIR to the directory of downloaded source files to run this")
    spreadsheet = _data_script("spreadsheet")
    checked = 0
    for expected in EXPECTED.values():
        for name, digest in expected["sources"].items():
            path = Path(directory) / name
            if not name.endswith(".xls") or not path.is_file():
                continue
            assert _digest(path) == digest, f"{path} is not the file the instance was built from"
            sheets = spreadsheet.read_xls(path)
            assert sheets and all(isinstance(cells, dict) and cells for cells in sheets.values())
            checked += 1
    assert checked, f"no recorded .xls source found in {directory}"


def test_every_instance_directory_is_listed_and_documented(instances):
    listed = set(instances.available())
    assert listed == set(EXPECTED)
    for slug in listed:
        assert (INSTANCES / slug / "README.md").is_file()
        record = json.loads((INSTANCES / slug / "instance.json").read_text(encoding="utf-8"))
        assert record["extraction"]["rule"] == "decisions/2026-12-05-oc-mdp.md"
        assert math.isclose(record["extraction"]["saturation_log2"], SATURATION_LOG2)
        assert record["extraction"]["aggregate"] == "median"


@pytest.mark.parametrize("slug", sorted(EXPECTED))
def test_toy_config_kwargs_build_an_environment(instances, slug):
    """The loader's ToyConfig arguments have to build an environment, which is what --instance then trains on."""
    from ocmdp.envs.toy import ToyConfig, ToyOCMDPEnv

    instance = instances.load(slug)
    kwargs = instance.toy_config_kwargs()
    assert set(kwargs) == {"cross_resistance"} and kwargs["cross_resistance"] == instance.cross_resistance
    env = ToyOCMDPEnv(ToyConfig(**kwargs, markov_observation=True))
    assert env.action_space.n == instance.n_drugs and env.coupling.n_mechanisms == instance.n_mechanisms
    observation, _ = env.reset(seed=0)
    assert observation.shape == env.observation_space.shape
