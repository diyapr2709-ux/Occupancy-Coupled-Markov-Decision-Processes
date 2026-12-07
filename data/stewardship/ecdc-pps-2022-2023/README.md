# ECDC point prevalence survey of HAIs and antimicrobial use in European acute care hospitals, 2022-2023

**Source.** European Centre for Disease Prevention and Control. Point prevalence survey of
healthcare-associated infections and antimicrobial use in European acute care hospitals, 2022-2023.
Stockholm: ECDC; 2024. Surveillance report (PDF) and Annex 2, country summary sheets (XLSX).
EU/EEA: 1 250 hospitals, 293 581 patients, 138 208 antimicrobials recorded on the survey day.

**URL.** https://www.ecdc.europa.eu/en/publications-data/PPS-HAI-AMR-acute-care-europe-2022-2023
(files under https://www.ecdc.europa.eu/sites/default/files/documents/, names in `raw_manifest.json`).

**Access date.** 2026-12-05.

**Licence.** ECDC Intellectual Property Notices (https://www.ecdc.europa.eu/en/copyright): ECDC data
may be downloaded and reproduced for commercial and non-commercial purposes provided the source is
acknowledged; the report states "Reproduction is authorised, provided the source is acknowledged".
Acknowledgement: "Source: ECDC, PPS of HAIs and antimicrobial use in European acute care hospitals
2022-2023; adapted: tables transcribed to CSV."

**Raw downloads and SHA-256** (in `raw_manifest.json`; files under `raw/`, not committed):

| file | bytes | sha256 |
|---|---|---|
| `healthcare-associated-point-prevalence-survey-acute-care-hospitals-2022-2023.pdf` | 7525226 | `968bd2750b9ec7396dd2f8d39b54888ec4aad65bdd062ec829f388c8596db864` |
| `healthcare-associated-acute-care-hospitals-point-prevalence-survey-annex-country-summary-sheets-2022-2023.xlsx` | 35933009 | `8fa3ecda73e8b4aba5d9f401d1c8d0b1e7c623a93fda7ab32367cdf918953274` |

**Cleaned tables.**

`antimicrobial_distribution_by_indication.csv`, 41 rows: the report's Table 15, distribution of
antimicrobials by ATC fourth-level group as a percentage of the total number of antimicrobials, by
treatment indication (EU/EEA).

| column | meaning |
|---|---|
| `atc_group_label` | group label as printed |
| `atc_code` | ATC fourth-level code as printed; quinolones use the report's generation codes J01M1-J01M3, antimycobacterials J04 |
| `pct_community_infection` .. `pct_unknown` | per cent of the antimicrobials given for that indication (community infection, hospital infection, LTCF infection or other HAI, surgical prophylaxis, medical prophylaxis, other indication, unknown) |
| `pct_total` | per cent of all 138 208 antimicrobials |

The denominators (number of antimicrobials per indication) are in `raw_manifest.json`
(`table15_number_of_antimicrobials`). The row for nitroimidazole derivatives (P01AB) is cut off in
the PDF's text layer (three of eight values legible) and is absent, so each column sums to slightly
less than 100.

`hai_resistance_by_country.csv`, 434 rows: Annex 2 Table 6 of every country sheet, resistance in
isolates from healthcare-associated infections for selected microorganism-antimicrobial combinations.

| column | meaning |
|---|---|
| `country` | sheet name (28 EU/EEA countries, Montenegro, Kosovo, Serbia) |
| `microorganism_resistance` | "organism / marker" as printed: MRSA, VRE or VAN-R, 3GC-R (third-generation cephalosporins), CAR-R (carbapenems) |
| `is_subrow` | True when the row is an indented species row under a family row (e.g. E. coli under Enterobacterales) |
| `n_isolates`, `n_tested`, `n_resistant` | isolates reported, with a known susceptibility result, resistant |
| `pct_resistant` | as printed; blank where the sheet suppresses it (fewer than 10 tested) |

**Extraction rule.** Table 15 is read from the PDF text (macOS PDFKit); a row is kept when its label
ends in an ATC code in parentheses followed by exactly eight percentages. Table 6 is read from each
country sheet below the cell "Microorganism /Resistance" until the footnote row. Nothing is recomputed.

**Why Table 15 and not the per-country class distribution.** The country sheets show the J01
distribution by class as a picture (Figure 4), not as cells, so the prescribing prior is EU/EEA-level.

**Use in instances.** The `pct_hospital_infection` column, renormalised over an instance's drug
groups, is the prescribing prior mu0 of the hospital proposals in `../instances/`.

**Re-pull.** `.venv/bin/python experiments/data/pull_ecdc_pps_2022_2023.py` (needs macOS for the PDF
text layer). Test: `tests/test_stewardship_data.py`.
