"""Turn the stewardship aggregates under data/stewardship/ into OC-MDP instance proposals.

    .venv/bin/python experiments/data/stewardship_instances.py

Each proposal is a drug list with its ATC-group (mechanism) assignment, a drugs-by-mechanisms
cross-resistance matrix in [0, 1], a prescribing prior mu0 over drugs and an initial
resistance r0 per mechanism, written with the provenance of every field to
data/stewardship/instances/<slug>.json. The rules are those of
decisions/2026-12-05-stewardship-data.md, fixed before the tables were read:

* C[a, j] = 1 when drug a belongs to group j, otherwise the pooled conditional co-resistance
  P(R_a | R_b, b in j) among human clinical isolates (NCBI Pathogen Detection), with at least
  MIN_DENOM resistant-to-j isolates behind the estimate; an under-powered cell is 0 and listed.
  The lift (P(R_a | R_b) - P(R_a)) / (1 - P(R_a)), clipped at 0, is written beside it as
  cross_resistance_excess.
* r0 per mechanism: 1 - percent susceptible of the Massachusetts 2022 statewide antibiogram,
  pooled over the group's drugs by number tested; the AMR-UTI proposal uses the reported
  prevalence of its own cohort.
* mu0 per drug: the ECDC PPS 2022-2023 hospital-infection share of each group, renormalised
  over the panel and split equally within a group; the AMR-UTI proposal uses the reported
  empiric prescription counts; the SATURN proposal uses the trial's antibiotic use under
  cycling and under mixing.
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from pull_common import read_csv, sha256_file  # noqa: E402
from stewardship_common import ATC_GROUPS, STEWARDSHIP_DIR, atc_group  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from ocmdp.core.coupling import CrossResistanceCoupling  # noqa: E402

OUT_DIR = STEWARDSHIP_DIR / "instances"
NCBI = STEWARDSHIP_DIR / "ncbi-pathogen-ast"
MASS = STEWARDSHIP_DIR / "massachusetts-antibiogram" / "percent_susceptible.csv"
ECDC = STEWARDSHIP_DIR / "ecdc-pps-2022-2023" / "antimicrobial_distribution_by_indication.csv"
SATURN = STEWARDSHIP_DIR / "saturn-icu-cycling-mixing" / "appendix_table3_antibiotic_use.csv"
AMR_UTI = STEWARDSHIP_DIR / "stewardship-effects-reported" / "amr_uti_cohort_reported.csv"
MIN_DENOM = 30
MASS_YEAR = 2022
# NCBI drug name -> Massachusetts antibiogram drug label
MASS_NAMES = {
    "amoxicillin-clavulanic acid": "Amoxicillin + Clavulanate", "ampicillin-sulbactam": "Ampicillin + Sulbactam",
    "piperacillin-tazobactam": "Piperacillin + Tazobactam", "trimethoprim-sulfamethoxazole": "Trimethoprim + Sulfamethoxazole",
}
# Massachusetts organism labels that are Enterobacterales, the SATURN trial's main endpoint family
MASS_ENTEROBACTERALES = ("E. coli", "K. pneumoniae", "K. oxytoca", "K. aerogenes", "E. cloacae", "S. marcescens")
AMR_UTI_DRUGS = {"Nitrofurantoin": "nitrofurantoin", "TMP-SMX": "trimethoprim-sulfamethoxazole",
                 "Ciprofloxacin": "ciprofloxacin", "Levofloxacin": "levofloxacin"}


def mass_label(drug: str) -> str:
    return MASS_NAMES.get(drug, drug.capitalize())


def load_ncbi(organism: str) -> tuple[dict[str, dict], dict[tuple[str, str], dict]]:
    prevalence = {r["drug"]: r for r in read_csv(NCBI / f"{organism}_prevalence.csv")}
    pairs = {(r["drug_a"], r["drug_b"]): r for r in read_csv(NCBI / f"{organism}_co_resistance.csv")}
    return prevalence, pairs


def coupling_matrices(drugs: list[str], mechanism_of: dict[str, str], mechanisms: list[str], prevalence: dict, pairs: dict):
    """Conditional and lift matrices, with the pooled counts and the list of cells below MIN_DENOM."""
    conditional, excess, counts, unmeasured = [], [], [], []
    for a in drugs:
        p_a = float(prevalence[a]["fraction_resistant"])
        row_c, row_e, row_n = [], [], []
        for j in mechanisms:
            if mechanism_of[a] == j:
                row_c.append(1.0)
                row_e.append(1.0)
                row_n.append(None)
                continue
            both = sum(int(pairs[a, b]["n_both_resistant"]) for b in drugs if mechanism_of[b] == j and (a, b) in pairs)
            denom = sum(int(pairs[a, b]["n_b_resistant"]) for b in drugs if mechanism_of[b] == j and (a, b) in pairs)
            row_n.append(denom)
            if denom < MIN_DENOM:
                unmeasured.append({"drug": a, "mechanism": j, "n_resistant_to_mechanism": denom})
                row_c.append(0.0)
                row_e.append(0.0)
                continue
            p = both / denom
            row_c.append(round(p, 6))
            row_e.append(round(max(0.0, (p - p_a) / (1.0 - p_a)), 6) if p_a < 1.0 else 0.0)
        conditional.append(row_c)
        excess.append(row_e)
        counts.append(row_n)
    return conditional, excess, counts, unmeasured


def mass_rows(organisms: tuple[str, ...]) -> list[dict]:
    return [r for r in read_csv(MASS) if int(r["year"]) == MASS_YEAR and r["organism"] in organisms
            and r["percent_susceptible"] != "" and r["intrinsic_resistance"] == "False"]


def mass_r0(drugs: list[str], mechanism_of: dict[str, str], mechanisms: list[str], organisms: tuple[str, ...],
            prevalence: dict) -> tuple[list[float], list[dict]]:
    """1 - pooled percent susceptible per mechanism; NCBI prevalence where the antibiogram has no drug of the group."""
    rows = mass_rows(organisms)
    r0, provenance = [], []
    for j in mechanisms:
        labels = {mass_label(d) for d in drugs if mechanism_of[d] == j}
        hits = [r for r in rows if r["drug"] in labels]
        tested = sum(int(r["n_tested"]) for r in hits)
        if tested:
            susceptible = sum(int(r["n_tested"]) * int(r["percent_susceptible"]) / 100.0 for r in hits)
            r0.append(round(1.0 - susceptible / tested, 6))
            provenance.append({"mechanism": j, "source": "massachusetts-antibiogram", "year": MASS_YEAR, "organisms": list(organisms),
                               "drugs": sorted(labels & {r["drug"] for r in hits}), "n_tested": tested})
        else:
            group = [d for d in drugs if mechanism_of[d] == j]
            n = sum(int(prevalence[d]["n_tested"]) for d in group)
            r = sum(int(prevalence[d]["n_resistant"]) for d in group)
            r0.append(round(r / n, 6))
            provenance.append({"mechanism": j, "source": "ncbi-pathogen-ast", "drugs": group, "n_tested": n})
    return r0, provenance


def ecdc_mu0(drugs: list[str], mechanism_of: dict[str, str], column: str) -> tuple[list[float], dict]:
    shares = {r["atc_code"]: float(r[column]) for r in read_csv(ECDC)}
    group_share = {j: shares[j] for j in set(mechanism_of.values())}
    total = sum(group_share.values())
    sizes = {j: sum(1 for d in drugs if mechanism_of[d] == j) for j in group_share}
    mu0 = [round(group_share[mechanism_of[d]] / total / sizes[mechanism_of[d]], 6) for d in drugs]
    return mu0, {"source": "ecdc-pps-2022-2023", "column": column, "group_pct_of_all_antimicrobials": group_share,
                 "within_group": "equal split"}


def digest(*paths: Path) -> list[dict]:
    return [{"file": str(p.relative_to(STEWARDSHIP_DIR.parent.parent)), "sha256": sha256_file(p)} for p in paths]


def proposal(slug: str, organism_label: str, drugs: list[str], mechanism_of: dict[str, str], mechanism_labels: dict[str, str],
             prevalence: dict, pairs: dict, r0: list[float], r0_provenance, mu0: list[float], mu0_provenance: dict,
             inputs: list[Path], notes: dict) -> dict:
    mechanisms = list(dict.fromkeys(mechanism_of[d] for d in drugs))
    conditional, excess, counts, unmeasured = coupling_matrices(drugs, mechanism_of, mechanisms, prevalence, pairs)
    CrossResistanceCoupling(conditional)
    CrossResistanceCoupling(excess)
    if abs(sum(mu0) - 1.0) > 1e-3 or any(not 0.0 <= r <= 1.0 for r in r0):
        raise ValueError(f"{slug}: mu0 must sum to 1 and r0 lie in [0, 1]")
    return {
        "schema": 1,
        "kind": "stewardship-instance-proposal",
        "slug": slug,
        "organism": organism_label,
        "rule": "decisions/2026-12-05-stewardship-data.md",
        "script": "experiments/data/stewardship_instances.py",
        "mechanisms": mechanisms,
        "mechanism_labels": [mechanism_labels[j] for j in mechanisms],
        "class_sizes": [sum(1 for d in drugs if mechanism_of[d] == j) for j in mechanisms],
        "drugs": [{"name": d, "mechanism": mechanism_of[d], "ncbi_fraction_resistant": float(prevalence[d]["fraction_resistant"]),
                   "ncbi_n_tested": int(prevalence[d]["n_tested"])} for d in drugs],
        "cross_resistance": conditional,
        "cross_resistance_excess": excess,
        "cross_resistance_denominators": counts,
        "unmeasured_cells": unmeasured,
        "min_denominator": MIN_DENOM,
        "r0": r0,
        "r0_provenance": r0_provenance,
        "mu0": mu0,
        "mu0_provenance": mu0_provenance,
        "inputs": digest(*inputs),
        **notes,
    }


def hospital_panel(organism: str, mass_organism: str, slug: str, label: str) -> dict:
    prevalence, pairs = load_ncbi(organism)
    reported = {r["drug"] for r in mass_rows((mass_organism,))}
    drugs = sorted(d for d in prevalence if mass_label(d) in reported)
    mechanism_of = {d: atc_group(d) for d in drugs}
    mechanisms = list(dict.fromkeys(mechanism_of[d] for d in drugs))
    r0, r0_prov = mass_r0(drugs, mechanism_of, mechanisms, (mass_organism,), prevalence)
    mu0, mu0_prov = ecdc_mu0(drugs, mechanism_of, "pct_hospital_infection")
    return proposal(slug, label, drugs, mechanism_of, ATC_GROUPS, prevalence, pairs, r0, r0_prov, mu0, mu0_prov,
                    [NCBI / f"{organism}_prevalence.csv", NCBI / f"{organism}_co_resistance.csv", MASS, ECDC],
                    {"panel_rule": f"NCBI drugs kept for {organism} that the Massachusetts {MASS_YEAR} antibiogram reports for {mass_organism}"})


def amr_uti_panel() -> dict:
    prevalence, pairs = load_ncbi("ecoli")
    rows = read_csv(AMR_UTI)
    drugs = list(AMR_UTI_DRUGS.values())
    mechanism_of = {d: atc_group(d) for d in drugs}
    mechanisms = list(dict.fromkeys(mechanism_of[d] for d in drugs))
    current = {AMR_UTI_DRUGS[r["drug"]]: float(r["pct"]) for r in rows if r["section"] == "current_resistance" and r["cohort"] == "entire_2007_2016"}
    counts = {AMR_UTI_DRUGS[r["drug"]]: int(r["n"]) for r in rows if r["section"] == "empiric_prescription" and r["cohort"] == "entire_2007_2016"}
    r0 = [round(sum(current[d] for d in drugs if mechanism_of[d] == j) / sum(1 for d in drugs if mechanism_of[d] == j) / 100.0, 6) for j in mechanisms]
    total = sum(counts.values())
    mu0 = [round(counts[d] / total, 6) for d in drugs]
    return proposal("amr-uti-outpatient-4drug", "Escherichia coli and other uropathogens, uncomplicated UTI, outpatient", drugs, mechanism_of,
                    ATC_GROUPS, prevalence, pairs, r0,
                    [{"mechanism": j, "source": "stewardship-effects-reported/amr_uti_cohort_reported.csv", "cohort": "entire_2007_2016",
                      "rule": "mean of per-drug prevalence of non-susceptibility"} for j in mechanisms],
                    mu0, {"source": "stewardship-effects-reported/amr_uti_cohort_reported.csv", "section": "empiric_prescription",
                          "cohort": "entire_2007_2016", "counts": counts},
                    [NCBI / "ecoli_prevalence.csv", NCBI / "ecoli_co_resistance.csv", AMR_UTI],
                    {"panel_rule": "the four drugs of the AMR-UTI study; C from NCBI E. coli human clinical isolates (urine-dominated)"})


def saturn_panel() -> dict:
    prevalence, pairs = load_ncbi("ecoli")
    groups = {"CEPH34": ["ceftriaxone", "ceftazidime", "cefepime"], "PIPTAZ": ["piperacillin-tazobactam"],
              "CARB": ["ertapenem", "imipenem", "meropenem"]}
    labels = {"CEPH34": "Third- or fourth-generation cephalosporins", "PIPTAZ": "Piperacillin-tazobactam", "CARB": "Carbapenems"}
    appendix_rows = {"CEPH34": "3rd/4th generation cephalosporins", "PIPTAZ": "Piperacillin-tazobactam", "CARB": "Carbapenems"}
    drugs = [d for g in groups.values() for d in g]
    mechanism_of = {d: j for j, ds in groups.items() for d in ds}
    mechanisms = list(groups)
    r0, r0_prov = mass_r0(drugs, mechanism_of, mechanisms, MASS_ENTEROBACTERALES, prevalence)
    use = {r["antibiotic_class"]: r for r in read_csv(SATURN)}
    variants = {}
    for strategy in ("cycling", "mixing"):
        share = {j: float(use[appendix_rows[j]][strategy]) for j in mechanisms}
        total = sum(share.values())
        variants[strategy] = [round(share[mechanism_of[d]] / total / len(groups[mechanism_of[d]]), 6) for d in drugs]
    mu0 = [round((c + m) / 2.0, 6) for c, m in zip(variants["cycling"], variants["mixing"])]
    return proposal("saturn-icu-3group", "Enterobacterales, adult ICU (SATURN trial rotation groups)", drugs, mechanism_of, labels,
                    prevalence, pairs, r0, r0_prov, mu0,
                    {"source": "saturn-icu-cycling-mixing/appendix_table3_antibiotic_use.csv", "rule": "mean of the cycling and mixing shares",
                     "variants": variants, "within_group": "equal split"},
                    [NCBI / "ecoli_prevalence.csv", NCBI / "ecoli_co_resistance.csv", MASS, SATURN],
                    {"panel_rule": "the trial's three rotated groups, with the NCBI E. coli drugs that fall in them"})


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    records = [
        hospital_panel("ecoli", "E. coli", "ncbi-ecoli-hospital-panel", "Escherichia coli, acute care hospital"),
        hospital_panel("paeruginosa", "P. aeruginosa", "ncbi-paeruginosa-hospital-panel", "Pseudomonas aeruginosa, acute care hospital"),
        amr_uti_panel(),
        saturn_panel(),
    ]
    for record in records:
        path = OUT_DIR / f"{record['slug']}.json"
        path.write_text(json.dumps(record, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
        print(record["slug"], "drugs", len(record["drugs"]), "classes", record["class_sizes"], "unmeasured", len(record["unmeasured_cells"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
