# ESAC-Net antimicrobial consumption by country, sector, ATC group and year, 2013-2022

**Source.** ECDC, "Antimicrobial consumption in the EU/EEA (ESAC-Net) - Annual Epidemiological Report for 2022",
Stockholm: ECDC; 2023, downloadable tables (workbook published 17 November 2023). Tables D1-D16: trends in consumption
of each ATC group in the community sector (D1-D7) and the hospital sector (D8-D16), EU/EEA countries, 2013-2022,
expressed in WHO Defined Daily Doses (DDD, ATC/DDD index 2023) per 1 000 inhabitants per day.

**URL.** Landing page
https://www.ecdc.europa.eu/en/publications-data/downloadable-tables-antimicrobial-consumption-annual-epidemiological-report-2022;
file https://www.ecdc.europa.eu/sites/default/files/documents/antimicrobial-resistance-ESAC-Net-report-downloadable-tables-2022.xlsx.

**Access date.** 2026-12-05.

**Licence.** ECDC Intellectual Property Notices (https://www.ecdc.europa.eu/en/copyright): ECDC data "may be downloaded and
reproduced for commercial and non-commercial purposes, provided the source is acknowledged"; website content CC BY 4.0.
The report itself states "Reproduction is authorised, provided the source is acknowledged". Acknowledgement:
"Dataset provided by ECDC based on data provided by public health authorities. Adapted: tables reshaped to long format;
aggregate EU/EEA rows and trend columns removed."

**Why this file and not the ESAC-Net dashboard.** The dashboard (https://amc.ecdc.europa.eu/, migrated to Power BI in
November 2026) exposes no export endpoint reachable without a browser session, and the Surveillance Atlas carries no
consumption data. The 2021 report's workbook (2012-2021) exists at the same site; it was not merged because ECDC states
that figures are revised between releases, so one release is used throughout.

**Raw download and SHA-256** (in `raw_manifest.json`; file under `raw/`, not committed):

| file | bytes | sha256 |
|---|---|---|
| `antimicrobial-resistance-ESAC-Net-report-downloadable-tables-2022.xlsx` | 261966 | `71ba2bb9a1292bc8422c59f89c251b83e5b9174eea4898ff413c41daba7600d1` |

**Cleaned panel.** `esac_net_consumption.csv`, 4156 rows, one per country, sector, ATC group and year.

| column | meaning |
|---|---|
| `country_code` | ECDC two-letter code matching `ears-net` (EL = Greece, UK = United Kingdom) |
| `country` | country name without footnote markers |
| `sector` | `community` (tables D1-D7) or `hospital` (tables D8-D16) |
| `atc_group` | ATC level-3 group `J01A` tetracyclines, `J01C` penicillins, `J01D` other beta-lactams (cephalosporins, carbapenems, monobactams), `J01E` sulfonamides and trimethoprim, `J01F` macrolides, lincosamides and streptogramins, `J01M` quinolones, `J01X` other antibacterials; hospital sector also `J01DH` carbapenems (a subgroup of J01D) and `J01XB` polymyxins (a subgroup of J01X) |
| `year` | 2013-2022 |
| `ddd_per_1000_inh_per_day` | consumption, DDD per 1 000 inhabitants per day, as published (four decimals) |

**Cleaning rule.** Sheets named `D<n>_<ATC>_<AC|HC>` are read; the header row gives the years; a row is a country when
its label, stripped of footnote markers such as "(a)", "†" or trailing spaces, is one of the 30 reporting countries; the
rows "EU/EEA*", "Reported EU/EEA**", footnotes and the columns "Time series", "Trend" and "CAGR" are dropped. Empty cells
(sector not reported) produce no row. Cyprus reports neither sector in these tables and so is absent.

**Known limits.** Annual national totals; community data are mostly reimbursement or sales data and the hospital sector is
not reported by every country every year; Spain switched from reimbursement to sales data in 2016 and Luxembourg changed
its data process in 2020 and 2022 (the workbook's own notes). J01B, J01G and J01R are not tabulated, so the share
denominator used in the calibration is the sum of the seven level-3 groups above, not total J01.

**Re-pull.** `.venv/bin/python experiments/data/pull_esac_net_tables.py`. Test: `tests/test_data_pulls.py`.
