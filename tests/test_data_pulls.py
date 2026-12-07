"""The pulled calibration panels keep their shape, and the raw downloads behind them keep their SHA-256.

The cleaned CSVs are committed; the raw downloads live in data/calibration/<slug>/raw/, which is not. When a raw
file is present its hash must equal the one pinned at pull time (a mismatch means the source changed and the panel
must be re-pulled and re-described); when it is absent the hash check is skipped and only the panel is checked.
"""

import csv
import hashlib
import json
from pathlib import Path

import pytest

CALIBRATION = Path(__file__).resolve().parents[1] / "data" / "calibration"

RAW_SHA256 = {
    "ears-net": {
        "populations.json": "13dbec30e52a5e3529c20d1d919a74ec082264affe70316a767a6043cfaea039",
        "Acinetobacter_spp_Aminoglycosides.csv": "e0da46faf6eae04f70eeed5ddbe5b4f7f20dfce58d52bc4ca44066ed7c1b00a8",
        "Acinetobacter_spp_Carbapenems.csv": "9cc91001808a022f0b685f37a507a97b7c9e86590d21e50191d8c222119f48db",
        "Acinetobacter_spp_Combined_resistance_fluoroquinolones_aminoglycosides_and_carbapenems.csv": "b40614feea586139b541bd2290b24918bde7c64628e7efdf1edfb9ec1a446f73",
        "Acinetobacter_spp_Data_quality.csv": "1dc73dd567be4405f6f18a633b4e06ac5b1e45c6bdca1e823ef809243c5fc9ef",
        "Acinetobacter_spp_Fluoroquinolones.csv": "4e98739ab292b23c00cf3d9c826a75e6877759ba377d5a6762be056adc9e22f0",
        "Enterococcus_faecalis_Aminopenicillins.csv": "1e154a34bd6ef8b84d38f6c39e0565560b3624d6789ad4a5e33e980e29cac988",
        "Enterococcus_faecalis_Data_quality.csv": "aac295566e03dca155d006d384f3575b0124d967e76b4e7230eb59c2d4d2ca79",
        "Enterococcus_faecalis_High_level_gentamicin.csv": "d66643cf2ad089fdb1271dee69756ac7ffdff94fc2dd735b228be39fa7bb3e7e",
        "Enterococcus_faecalis_Vancomycin.csv": "854e10d6d2b8314c4c2f705528168a1032e8e46e8c9a89825339943dec71df3d",
        "Enterococcus_faecium_Aminopenicillins.csv": "3900eb893415b748c4b03c29072bbedc571979c7072c8b4a1e6130c2af14c2a7",
        "Enterococcus_faecium_Data_quality.csv": "367d49b32c6e1a1643983c7b3113376c3f044bf4fd3ed25203c92b1d7bf9f76a",
        "Enterococcus_faecium_High_level_gentamicin.csv": "8e94b910202c0d843b2754d303ade53d42984a813e27a052feea052f94a74811",
        "Enterococcus_faecium_Vancomycin.csv": "09c722e559e922665660edf5093d68362985c8db754026f25c4510cfe495bc51",
        "Escherichia_coli_Aminoglycosides.csv": "6a617282c871db7cd6e153b479f76a83d448c2f18a09999cf49410ec486ee215",
        "Escherichia_coli_Aminopenicillins.csv": "4d450f9be6e75694dd3bb918b650834d4eb82c94e540e587344f2e6630c7b32e",
        "Escherichia_coli_Carbapenems.csv": "ebaf34499f8c378024e6a5f9be2b3a9eb6fb21728b70b50d9a06172678f5976c",
        "Escherichia_coli_Combined_resistance_third_generation_cephalosporin_fluoroquinolones_and_aminoglycoside.csv": "c31b11f8b608b62de1d1b22486c124bb51f32c477da795c1fa43e01ee0eae891",
        "Escherichia_coli_Data_quality.csv": "a690f6dcf1f3b8d92339b1ea681733ee9448ed95e59eaddd8f40d0a2580ba948",
        "Escherichia_coli_Fluoroquinolones.csv": "7d58a6abb992cad8fe4d98eea0b98305cd059d0edf2d0efc2052ab69a5bf74a3",
        "Escherichia_coli_Third_generation_cephalosporins.csv": "d75e84bb9de24f82bd3d849e1932cf564b7abfc625a69f142fd3c49a2c2e6c97",
        "Klebsiella_pneumoniae_Aminoglycosides.csv": "e7cbb7904aba1460d86a99eb7df639529d87b1087be0979b17c77e1e3b7f8988",
        "Klebsiella_pneumoniae_Carbapenems.csv": "6829e4d94c5e62cfc79e47a5037420172f9a755891a63cb30f898ac69d2b98f3",
        "Klebsiella_pneumoniae_Combined_resistance_third_generation_cephalosporin_fluoroquinolones_and_aminoglycoside.csv": "0a3bf64c4ade5760690ffda0185817797187019d8e721407ee3e0a3edcfe01c8",
        "Klebsiella_pneumoniae_Data_quality.csv": "d5fbed66094cd48c328da15c5c0b2d23098d147d1778ae7cbbf7fb5f69548ec3",
        "Klebsiella_pneumoniae_Fluoroquinolones.csv": "523b3eccfecc5f1e52fdc1e843b0b67c63988d5cf1486f6da98dee77b3850414",
        "Klebsiella_pneumoniae_Third_generation_cephalosporins.csv": "ed4983bc681280a969a70c22566b363d30c139945dd545407d98311b16912c98",
        "Pseudomonas_aeruginosa_Aminoglycosides.csv": "a616459590238aaa64944d80b035adf218f950185f39354f09f4af2570eff3f9",
        "Pseudomonas_aeruginosa_Carbapenems.csv": "0db91f82a1c3fc83a22f39cae989754f8d0daaf8500a69b3e004df1201d9f674",
        "Pseudomonas_aeruginosa_Ceftazidime.csv": "ba57f4eee0e827b71e504e610389b68b2fcabaec36f4c618f80622b085f0eb42",
        "Pseudomonas_aeruginosa_Combined_resistance_at_least_three_of_piperac_and_tazob_fluoroq_ceftaz_aminogl_and_carbapenems.csv": "8e3fd864b91cb0d910e29ea70b934d92c70a885ee9837c92fb4566615cefe97d",
        "Pseudomonas_aeruginosa_Data_quality.csv": "8af6ea369602abfdd4c0d57fc4eab07cb6f7f7ded9f413c4cae41967cb65e9e7",
        "Pseudomonas_aeruginosa_Fluoroquinolones.csv": "584e1ba72ba5a29034a1910db397d5a7d99a9d737676585227817db9e085dbd9",
        "Pseudomonas_aeruginosa_PiperacillinTazobactam.csv": "5b02544d29e9dac9b25ece88b4c2d8955ee634a040002a7ee268b31ec4153812",
        "Staphylococcus_aureus_Data_quality.csv": "90d1827e3086c50b8024c19c9b577240a91c9dae7b5dce760317d4e55c285944",
        "Staphylococcus_aureus_Meticillin_MRSA.csv": "af183d73bd1357e77f4202249044b1183b6cc775ff13a2ddeb39d216cf83cc69",
        "Streptococcus_pneumoniae_Data_quality.csv": "f5d0830812d32b11856341b16acfbf0865bf7f0ea3e0a9b856cafceefbec61c7",
        "Streptococcus_pneumoniae_Macrolides.csv": "e1ec792f0b6729a1d98cc76b21e453ba45772f0f45cacf08efe15696b7fb119b",
        "Streptococcus_pneumoniae_Penicillins.csv": "8f92f7ef03aef0a98da2a1e637d1967e38d448e0f30513a4d014d5efbd83e0d9",
    },
    "esac-net-aer-2022": {
        "antimicrobial-resistance-ESAC-Net-report-downloadable-tables-2022.xlsx": "71ba2bb9a1292bc8422c59f89c251b83e5b9174eea4898ff413c41daba7600d1",
    },
    "espaur-2024-2025": {
        "ESPAUR-2024-2025-chapter-2-data-tables.xlsx": "8bc397651a10fff63dbfe4d9e2ccf55d592eedddd8cae1bd03545f9bff48ef24",
        "ESPAUR-2024-to-2025-chapter-3-data-tables.xlsx": "5ab735b97ed8589fddd5849250626cf7b770944fe4331f76be93c5f466ba88ba",
    },
    "who-glass-gho": {
        "AMR_INFECT_ECOLI.json": "c84b47975a935fa9e6a666eb36dc3890434c639b0422bdfc381d8c7a278300a9",
        "AMR_INFECT_MRSA.json": "ba5ddb14223821ed0804c4cdf7f8733362cafd401cfe7e73c9900976b2cb72c3",
        "GLASSAMC_AWARE.json": "35eff59bd664630837d9af513792a5c067190919a56847c71594ade09e88178a",
    },
}

PANELS = {
    "ears-net/ears_net_resistance.csv": (18679, ["country_code", "country", "pathogen", "antimicrobial_group", "year", "n_tested",
                                                   "n_resistant", "n_intermediate", "n_susceptible", "pct_resistant"]),
    "esac-net-aer-2022/esac_net_consumption.csv": (4156, ["country_code", "country", "sector", "atc_group", "year",
                                                            "ddd_per_1000_inh_per_day"]),
    "espaur-2024-2025/espaur_consumption.csv": (372, ["antibiotic_group", "setting", "year", "ddd_per_1000_inh_per_day"]),
    "espaur-2024-2025/espaur_resistance.csv": (168, ["pathogen", "antibiotic", "year", "n_tested", "n_total", "n_resistant",
                                                        "pct_resistant", "pct_tested"]),
    "who-glass-gho/who_glass_indicators.csv": (3405, ["indicator", "country_iso3", "who_region", "year", "dimension", "value"]),
}


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.mark.parametrize("relpath", sorted(PANELS))
def test_panel_shape(relpath):
    n_rows, header = PANELS[relpath]
    with open(CALIBRATION / relpath, newline="", encoding="utf-8") as f:
        reader = csv.reader(f)
        assert next(reader) == header
        rows = list(reader)
    assert len(rows) == n_rows
    assert all(len(r) == len(header) for r in rows)


@pytest.mark.parametrize("slug", sorted(RAW_SHA256))
def test_manifest_pins_the_same_hashes(slug):
    manifest = json.loads((CALIBRATION / slug / "raw_manifest.json").read_text(encoding="utf-8"))
    assert {e["file"]: e["sha256"] for e in manifest["raw_files"]} == RAW_SHA256[slug]


@pytest.mark.parametrize("slug", sorted(RAW_SHA256))
def test_raw_downloads_match_pinned_sha256(slug):
    raw = CALIBRATION / slug / "raw"
    if not raw.is_dir():
        pytest.skip(f"{raw} is not present; run experiments/data/pull_*.py to fetch the raw downloads")
    for name, digest in RAW_SHA256[slug].items():
        assert _sha256(raw / name) == digest, name


def test_ears_net_counts_are_consistent():
    with open(CALIBRATION / "ears-net" / "ears_net_resistance.csv", newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    years = {int(r["year"]) for r in rows}
    assert min(years) == 2000 and max(years) >= 2024
    for r in rows:
        parts = [r[k] for k in ("n_resistant", "n_intermediate", "n_susceptible")]
        if all(parts):
            assert sum(int(x) for x in parts) == int(r["n_tested"]), r
        if r["pct_resistant"]:
            assert abs(float(r["pct_resistant"]) - 100.0 * int(r["n_resistant"]) / int(r["n_tested"])) < 1e-3, r


def test_esac_net_panel_covers_2013_to_2022_for_every_group():
    with open(CALIBRATION / "esac-net-aer-2022" / "esac_net_consumption.csv", newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert {int(r["year"]) for r in rows} == set(range(2013, 2023))
    assert {r["atc_group"] for r in rows if r["sector"] == "community"} == {"J01A", "J01C", "J01D", "J01E", "J01F", "J01M", "J01X"}
    assert {r["atc_group"] for r in rows if r["sector"] == "hospital"} >= {"J01DH", "J01XB"}
    assert all(float(r["ddd_per_1000_inh_per_day"]) >= 0 for r in rows)
    assert not any(r["country"].startswith("EU") for r in rows)
