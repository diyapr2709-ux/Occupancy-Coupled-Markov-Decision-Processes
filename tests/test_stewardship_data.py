"""The stewardship aggregates under data/stewardship/ keep their shape, their raw downloads keep their SHA-256,
and the instance proposals under data/stewardship/instances/ follow the rule that built them.

Raw downloads live under data/stewardship/<slug>/raw/ (not committed) or under the directory named by
OCMDP_STEWARDSHIP_RAW_DIR, laid out as <dir>/<slug>/<file>. When a raw file is present its hash must equal
the pinned one; when it is absent only the manifest pin and the aggregates are checked.
"""

import csv
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np
import pytest

from ocmdp.core.coupling import CrossResistanceCoupling

ROOT = Path(__file__).resolve().parents[1]
STEWARDSHIP = ROOT / "data" / "stewardship"
INSTANCES = STEWARDSHIP / "instances"

RAW_SHA256 = {
    "ecdc-pps-2022-2023": {
        "healthcare-associated-point-prevalence-survey-acute-care-hospitals-2022-2023.pdf": "968bd2750b9ec7396dd2f8d39b54888ec4aad65bdd062ec829f388c8596db864",
        "healthcare-associated-acute-care-hospitals-point-prevalence-survey-annex-country-summary-sheets-2022-2023.xlsx": "8fa3ecda73e8b4aba5d9f401d1c8d0b1e7c623a93fda7ab32367cdf918953274",
    },
    "massachusetts-antibiogram": {
        "ma-antibiogram-2017.docx": "57975af87f380bc394903a497f7f91d0dfd5c6567908fe9e8860be3fa74db6e8",
        "ma-antibiogram-2018.docx": "3a45ea2102ec203c8bb98eceeb97c00fc5c24b00256cd4dd8694e0442e48c3a6",
        "ma-antibiogram-2019.docx": "e1cc6161c84d9894a1d9e8199a37c6fb505ecb1023ec2a0c33a06e4472c33f8a",
        "ma-antibiogram-2020.docx": "e988e24ca8dcb8a1b3699b41a352dcec60ea7523294082da2c9317b871b3cc00",
        "ma-antibiogram-2021.docx": "5c54fc3df80527d35737a507387dc4dd4c415d816327acaf505ab59deb49290a",
        "ma-antibiogram-2022.docx": "b97030a12d3ef922594160e05cb7470c176d3c92112bf75cd89e072c7329b6ef",
    },
    "ncbi-pathogen-ast": {
        "Escherichia_coli_Shigella.PDG000000004.6498.metadata.tsv": "58f3d30ffd315a88edff7ffa87874f65c68150dc414e249492b260460e5cb055",
        "Pseudomonas_aeruginosa.PDG000000036.1856.metadata.tsv": "c2fa18b274d187d716da8f990665d20a723a58beac2543a32a87d75a4619719a",
        "Staphylococcus_aureus.PDG000000073.1346.metadata.tsv": "5ffc49fb413fce6d7620a5103504279794445f45c935181e70dbdd59da7f540d",
        "Enterococcus_faecium.PDG000000071.990.metadata.tsv": "b22b54d240ba154fb99f5798dd861acedeaf6b4f450ebca201320d4f9bc7c375",
        "Acinetobacter.PDG000000010.2021.metadata.tsv": "337b8c67d8ff0e2312a54a231fda0a79ef2602c004e4c94501be5ff1fb5b8aa2",
    },
    "saturn-icu-cycling-mixing": {
        "PMC9064081.xml": "c350bb59080f718e19163c5b755c53cf8f3538598e02577a3855c1685283c0ad",
        "pone.0265720.s002.docx": "0b7004104e1a196ac290a19de3eeef98d19b197ad4cbcadb19c1f969a9560d6e",
    },
    "stewardship-effects-reported": {
        "epmc_van_duijn_2018.json": "57766330900bdfd2eafbb5cbc1699864ed79d90d434a79e3be2e4e8d69b62c89",
        "epmc_baur_2017.json": "23598691ec11ce8b8dec0c6575d6f7a860eaef2788fffad5e226f3a3c535b41d",
        "epmc_versporten_2018.json": "7b58919716e18c33f7db1d312ec135cd5016d6aac0494fe452345b18e98abbee",
        "PMC516561.html": "a1464a0c28161218eb3a6dbc0ed309836a9d6b63faedde6fd20187d072697695",
        "PMC9527766.html": "26859ccdc4f43e94dd79f03852d71ebd2a28c63d297ae66447418696cbf2ec38",
        "PMC8120336.html": "a47339cceebb452f33cc93b9f7d8ef5551c96fa45c5cba24d1016f67008e21eb",
    },
}

# relative path -> (rows, header)
PANELS = {
    "ecdc-pps-2022-2023/antimicrobial_distribution_by_indication.csv": (41, ["atc_group_label", "atc_code", "pct_community_infection", "pct_hospital_infection", "pct_ltcf_infection", "pct_surgical_prophylaxis", "pct_medical_prophylaxis", "pct_other_indication", "pct_unknown", "pct_total"]),
    "ecdc-pps-2022-2023/hai_resistance_by_country.csv": (434, ["country", "microorganism_resistance", "is_subrow", "n_isolates", "n_tested", "n_resistant", "pct_resistant"]),
    "massachusetts-antibiogram/percent_susceptible.csv": (1326, ["year", "gram", "organism", "drug", "footnote_marker", "percent_susceptible", "n_tested", "n_isolates", "intrinsic_resistance"]),
    "ncbi-pathogen-ast/ecoli_prevalence.csv": (25, ["drug", "atc_group", "n_tested", "n_resistant", "fraction_resistant"]),
    "ncbi-pathogen-ast/ecoli_co_resistance.csv": (600, ["drug_a", "drug_b", "n_both_tested", "n_b_resistant", "n_both_resistant", "p_a_resistant_given_b_resistant"]),
    "ncbi-pathogen-ast/paeruginosa_prevalence.csv": (13, ["drug", "atc_group", "n_tested", "n_resistant", "fraction_resistant"]),
    "ncbi-pathogen-ast/paeruginosa_co_resistance.csv": (156, ["drug_a", "drug_b", "n_both_tested", "n_b_resistant", "n_both_resistant", "p_a_resistant_given_b_resistant"]),
    "ncbi-pathogen-ast/saureus_prevalence.csv": (20, ["drug", "atc_group", "n_tested", "n_resistant", "fraction_resistant"]),
    "ncbi-pathogen-ast/saureus_co_resistance.csv": (368, ["drug_a", "drug_b", "n_both_tested", "n_b_resistant", "n_both_resistant", "p_a_resistant_given_b_resistant"]),
    "ncbi-pathogen-ast/abaumannii_prevalence.csv": (22, ["drug", "atc_group", "n_tested", "n_resistant", "fraction_resistant"]),
    "ncbi-pathogen-ast/abaumannii_co_resistance.csv": (462, ["drug_a", "drug_b", "n_both_tested", "n_b_resistant", "n_both_resistant", "p_a_resistant_given_b_resistant"]),
    "ncbi-pathogen-ast/efaecium_prevalence.csv": (0, ["drug", "atc_group", "n_tested", "n_resistant", "fraction_resistant"]),
    "saturn-icu-cycling-mixing/plos_table3_acquisition.csv": (12, ["variable", "statistic", "cycling", "mixing", "p_value"]),
    "saturn-icu-cycling-mixing/plos_table4_odds_ratios.csv": (2, ["analysis", "model", "mixing_vs_cycling_odds_ratio", "ci_95", "p_value"]),
    "saturn-icu-cycling-mixing/appendix_table2_endpoint_species.csv": (14, ["microorganism", "cycling_n_pct", "mixing_n_pct"]),
    "saturn-icu-cycling-mixing/appendix_table3_antibiotic_use.csv": (7, ["antibiotic_class", "cycling", "mixing", "p_value"]),
    "stewardship-effects-reported/reported_effects.csv": (21, ["source", "citation", "quantity", "value", "ci_low", "ci_high", "unit", "quote", "raw_file"]),
    "stewardship-effects-reported/amr_uti_cohort_reported.csv": (36, ["section", "drug", "cohort", "n", "pct"]),
}

# slug -> (drugs, mechanisms), class sizes
PROPOSALS = {
    "ncbi-ecoli-hospital-panel": ((22, 13), [3, 3, 1, 1, 1, 1, 1, 2, 2, 3, 1, 2, 1]),
    "ncbi-paeruginosa-hospital-panel": ((11, 7), [3, 1, 1, 1, 2, 2, 1]),
    "amr-uti-outpatient-4drug": ((4, 3), [1, 1, 2]),
    "saturn-icu-3group": ((7, 3), [3, 1, 3]),
}


def read(path: Path) -> list[dict]:
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def raw_path(slug: str, name: str) -> Path:
    override = os.environ.get("OCMDP_STEWARDSHIP_RAW_DIR")
    return (Path(override) / slug / name) if override else STEWARDSHIP / slug / "raw" / name


@pytest.mark.parametrize("slug,name,digest", [(s, n, d) for s, files in RAW_SHA256.items() for n, d in files.items()])
def test_raw_download_pinned(slug, name, digest):
    manifest = json.loads((STEWARDSHIP / slug / "raw_manifest.json").read_text(encoding="utf-8"))
    pinned = {e["file"]: e["sha256"] for e in manifest["raw_files"]}
    assert pinned[name] == digest
    path = raw_path(slug, name)
    if not path.is_file():
        pytest.skip(f"raw file not present: {path}")
    assert sha256(path) == digest


@pytest.mark.parametrize("relative", sorted(PANELS))
def test_panel_shape(relative):
    rows_expected, header = PANELS[relative]
    with open(STEWARDSHIP / relative, newline="", encoding="utf-8") as f:
        rows = list(csv.reader(f))
    assert rows[0] == header
    assert len(rows) - 1 == rows_expected
    assert all(len(r) == len(header) for r in rows[1:])


def test_ecdc_table15_total_column_is_a_distribution():
    rows = read(STEWARDSHIP / "ecdc-pps-2022-2023" / "antimicrobial_distribution_by_indication.csv")
    for column in ("pct_hospital_infection", "pct_total"):
        total = sum(float(r[column]) for r in rows)
        assert 97.0 <= total <= 100.5, (column, total)  # the P01AB row is cut off in the PDF text, so the sum falls short of 100 by its share
    assert {r["atc_code"] for r in rows} >= {"J01CR", "J01DD", "J01DH", "J01GB", "J01M2", "J01EE", "J01XE"}


def test_ecdc_table6_counts_are_consistent():
    rows = read(STEWARDSHIP / "ecdc-pps-2022-2023" / "hai_resistance_by_country.csv")
    assert len({r["country"] for r in rows}) == 31
    for r in rows:
        n_isol, n_test, n_r = int(r["n_isolates"]), int(r["n_tested"]), int(r["n_resistant"])
        assert n_r <= n_test <= n_isol
        if r["pct_resistant"]:
            assert n_test >= 10
            assert abs(float(r["pct_resistant"]) - round(100.0 * n_r / n_test, 1)) <= 0.11


def test_massachusetts_rows_are_well_formed():
    rows = read(STEWARDSHIP / "massachusetts-antibiogram" / "percent_susceptible.csv")
    assert {r["year"] for r in rows} == {"2019", "2020", "2021", "2022"}
    manifest = json.loads((STEWARDSHIP / "massachusetts-antibiogram" / "raw_manifest.json").read_text(encoding="utf-8"))
    flagged = {(a["year"], a["organism"], a["drug"]) for a in manifest["tested_exceeds_isolates"]}
    assert len(flagged) == 10 and all(y == 2020 and o.startswith("E. faec") for y, o, _ in flagged)  # the source's 2020 Gram-positive table
    for r in rows:
        if r["intrinsic_resistance"] == "True":
            assert r["percent_susceptible"] == ""
        else:
            assert 0 <= int(r["percent_susceptible"]) <= 100
            if r["n_tested"] and (int(r["year"]), r["organism"], r["drug"]) not in flagged:
                assert 0 < int(r["n_tested"]) <= int(r["n_isolates"])
    ecoli_2022 = {r["drug"]: r for r in rows if r["year"] == "2022" and r["organism"] == "E. coli"}
    assert ecoli_2022["Ciprofloxacin"]["percent_susceptible"] == "82" and ecoli_2022["Ciprofloxacin"]["n_tested"] == "86010"
    assert int(ecoli_2022["Ciprofloxacin"]["n_isolates"]) == 94757


def test_ncbi_prevalence_and_co_resistance_agree():
    for organism in ("ecoli", "paeruginosa", "saureus", "abaumannii"):
        prevalence = {r["drug"]: r for r in read(STEWARDSHIP / "ncbi-pathogen-ast" / f"{organism}_prevalence.csv")}
        pairs = read(STEWARDSHIP / "ncbi-pathogen-ast" / f"{organism}_co_resistance.csv")
        assert all(int(r["n_tested"]) >= 100 and int(r["n_resistant"]) <= int(r["n_tested"]) for r in prevalence.values())
        for r in pairs:
            assert r["drug_a"] in prevalence and r["drug_b"] in prevalence
            n_both, n_b, n_rr = int(r["n_both_tested"]), int(r["n_b_resistant"]), int(r["n_both_resistant"])
            assert n_rr <= n_b <= n_both <= min(int(prevalence[r["drug_a"]]["n_tested"]), int(prevalence[r["drug_b"]]["n_tested"]))
            if n_b:
                assert abs(float(r["p_a_resistant_given_b_resistant"]) - n_rr / n_b) < 1e-5
        # the pair table is symmetric in what was tested together
        tested = {(r["drug_a"], r["drug_b"]): int(r["n_both_tested"]) for r in pairs}
        assert all(tested[(b, a)] == n for (a, b), n in tested.items())


def test_reported_effects_quotes_are_in_their_raw_text():
    sys.path.insert(0, str(ROOT / "experiments" / "data"))
    try:
        from pull_stewardship_reported import raw_text
    finally:
        sys.path.remove(str(ROOT / "experiments" / "data"))
    rows = read(STEWARDSHIP / "stewardship-effects-reported" / "reported_effects.csv")
    checked = 0
    for r in rows:
        path = raw_path("stewardship-effects-reported", r["raw_file"])
        if path.is_file():
            assert r["quote"] in raw_text(path), r["quantity"]
            checked += 1
    baur = [r for r in rows if r["source"] == "baur_2017" and r["quantity"].startswith("incidence ratio, multidrug")]
    assert baur and (baur[0]["value"], baur[0]["ci_low"], baur[0]["ci_high"]) == ("0.49", "0.35", "0.68")
    if checked == 0:
        pytest.skip("raw article texts not present")


def test_amr_uti_cohort_rows():
    rows = read(STEWARDSHIP / "stewardship-effects-reported" / "amr_uti_cohort_reported.csv")
    by = {(r["section"], r["drug"], r["cohort"]): r for r in rows}
    assert by[("current_resistance", "Nitrofurantoin", "entire_2007_2016")]["pct"] == "12.1"
    assert by[("empiric_prescription", "TMP-SMX", "entire_2007_2016")]["n"] == "5676"
    counts = sum(int(r["n"]) for r in rows if r["section"] == "empiric_prescription" and r["cohort"] == "entire_2007_2016")
    assert counts == 3044 + 5676 + 5478 + 418


@pytest.mark.parametrize("slug", sorted(PROPOSALS))
def test_instance_proposal(slug):
    record = json.loads((INSTANCES / f"{slug}.json").read_text(encoding="utf-8"))
    (n_drugs, n_mech), sizes = PROPOSALS[slug]
    assert record["kind"] == "stewardship-instance-proposal"
    assert len(record["drugs"]) == n_drugs and record["mechanisms"] == list(dict.fromkeys(d["mechanism"] for d in record["drugs"]))
    assert record["class_sizes"] == sizes and len(record["mechanisms"]) == n_mech
    for key in ("cross_resistance", "cross_resistance_excess"):
        C = np.array(record[key])
        assert C.shape == (n_drugs, n_mech)
        CrossResistanceCoupling(C)
        for i, drug in enumerate(record["drugs"]):
            assert C[i, record["mechanisms"].index(drug["mechanism"])] == 1.0
    assert len(record["r0"]) == n_mech and all(0.0 <= r <= 1.0 for r in record["r0"])
    assert len(record["mu0"]) == n_drugs and abs(sum(record["mu0"]) - 1.0) < 1e-3 and min(record["mu0"]) > 0.0
    for cell in record["unmeasured_cells"]:
        i, j = [d["name"] for d in record["drugs"]].index(cell["drug"]), record["mechanisms"].index(cell["mechanism"])
        assert cell["n_resistant_to_mechanism"] < record["min_denominator"] and record["cross_resistance"][i][j] == 0.0
    for entry in record["inputs"]:  # the proposal was built from the aggregates as they are now
        assert sha256(ROOT / entry["file"]) == entry["sha256"], entry["file"]


def test_instance_rule_reproduces_from_the_aggregates():
    record = json.loads((INSTANCES / "saturn-icu-3group.json").read_text(encoding="utf-8"))
    pairs = {(r["drug_a"], r["drug_b"]): r for r in read(STEWARDSHIP / "ncbi-pathogen-ast" / "ecoli_co_resistance.csv")}
    drugs = [d["name"] for d in record["drugs"]]
    carbapenems = [d for d in drugs if record["drugs"][drugs.index(d)]["mechanism"] == "CARB"]
    both = sum(int(pairs["piperacillin-tazobactam", b]["n_both_resistant"]) for b in carbapenems)
    denom = sum(int(pairs["piperacillin-tazobactam", b]["n_b_resistant"]) for b in carbapenems)
    i, j = drugs.index("piperacillin-tazobactam"), record["mechanisms"].index("CARB")
    assert abs(record["cross_resistance"][i][j] - both / denom) < 1e-5
    assert record["cross_resistance_denominators"][i][j] == denom
    use = {r["antibiotic_class"]: r for r in read(STEWARDSHIP / "saturn-icu-cycling-mixing" / "appendix_table3_antibiotic_use.csv")}
    shares = [float(use[k]["mixing"]) for k in ("3rd/4th generation cephalosporins", "Piperacillin-tazobactam", "Carbapenems")]
    assert abs(record["mu0_provenance"]["variants"]["mixing"][3] - shares[1] / sum(shares)) < 1e-5
    mass = read(STEWARDSHIP / "massachusetts-antibiogram" / "percent_susceptible.csv")
    pip = [r for r in mass if r["year"] == "2022" and r["drug"] == "Piperacillin + Tazobactam"
           and r["organism"] in ("E. coli", "K. pneumoniae", "K. oxytoca", "K. aerogenes", "E. cloacae", "S. marcescens")
           and r["percent_susceptible"] != ""]
    tested = sum(int(r["n_tested"]) for r in pip)
    r0 = 1.0 - sum(int(r["n_tested"]) * int(r["percent_susceptible"]) / 100.0 for r in pip) / tested
    assert abs(record["r0"][record["mechanisms"].index("PIPTAZ")] - r0) < 1e-5
