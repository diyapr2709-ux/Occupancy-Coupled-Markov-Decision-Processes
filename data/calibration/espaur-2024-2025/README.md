# ESPAUR 2024 to 2025 data tables, England: consumption by antibiotic group and setting; E. coli and K. pneumoniae resistance

**Source.** UK Health Security Agency, "English surveillance programme for antimicrobial utilisation and resistance (ESPAUR)
report 2024 to 2025", published 13 November 2025, data tables (chapter 2 file with April 2026 corrections to figures 2.10
and 2.11; chapter 3 file version 3, April 2026).

**URL.** Publication page
https://www.gov.uk/government/publications/english-surveillance-programme-for-antimicrobial-utilisation-and-resistance-espaur-2024-to-2025-report.

**Access date.** 2026-12-05.

**Licence.** Open Government Licence v3.0 (stated on the publication page: "All content is available under the Open
Government Licence v3.0, except where otherwise stated"). Attribution: "Contains public sector information licensed under
the Open Government Licence v3.0."

**Raw downloads and SHA-256** (in `raw_manifest.json`; files under `raw/`, not committed):

| file | bytes | sha256 | url |
|---|---|---|---|
| `ESPAUR-2024-2025-chapter-2-data-tables.xlsx` | 3055811 | `8bc397651a10fff63dbfe4d9e2ccf55d592eedddd8cae1bd03545f9bff48ef24` | https://assets.publishing.service.gov.uk/media/69d651392ea7bc150a394ad9/ESPAUR-2024-2025-chapter-2-data-tables-corrections-figures-2.10-and-2.11.xlsx |
| `ESPAUR-2024-to-2025-chapter-3-data-tables.xlsx` | 2689066 | `5ab735b97ed8589fddd5849250626cf7b770944fe4331f76be93c5f466ba88ba` | https://assets.publishing.service.gov.uk/media/69d64eb60c6c0aacee394ad1/ESPAUR-2024-to-2025-chapter-3-data-tables-version_3-April-2026.xlsx |

**Cleaned panels.**

`espaur_consumption.csv`, 372 rows, from chapter 3 Table 4 ("Total antibiotic consumption by antibiotic group
and setting, England, 2019-2024", DDD per 1 000 inhabitants per day):

| column | meaning |
|---|---|
| `antibiotic_group` | UKHSA's group label as printed (the file spells "Carabapenems") |
| `setting` | General Practice, Other Community, Dentist, Hospital Inpatient, Hospital Outpatient |
| `year` | 2019-2024 |
| `ddd_per_1000_inh_per_day` | consumption |

`espaur_resistance.csv`, 168 rows, from chapter 2 Figures 2.17 (E. coli) and 2.18 (K. pneumoniae) data reference
tables, 2019-2024:

| column | meaning |
|---|---|
| `pathogen` | `Escherichia coli` or `Klebsiella pneumoniae` |
| `antibiotic` | antibiotic as printed, "[Note n]" markers removed |
| `year` | 2019-2024 |
| `n_tested` | episodes tested against the antibiotic |
| `n_total` | episodes in total that year |
| `n_resistant` | episodes resistant |
| `pct_resistant` | percentage resistant among tested, as printed |
| `pct_tested` | percentage of episodes tested, as printed |

**Cleaning rule.** Rows are read below each sheet's header row; a consumption row needs a group and a setting, a
resistance row needs a four-digit year and all five numeric cells; nothing is recomputed.

**Status.** Six years, below the ten the calibration requires; held as a descriptive reference (and the only open series
with both consumption and resistance split by care setting). Not fitted.

**Re-pull.** `.venv/bin/python experiments/data/pull_espaur_tables.py`. Test: `tests/test_data_pulls.py`.
