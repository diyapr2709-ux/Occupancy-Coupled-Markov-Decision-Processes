# Open consumption-resistance time series: sources probed for the occupancy calibration

Pass of 2026-12-05 (data pull for grounding lam, delay, kappa, delta). Access date for every entry: 2026-12-05. One tag
per entry. What was pulled is described in data/calibration/<slug>/README.md; this note records what was found and not
pulled, and the access routes that need credentials.

## DATA

- URL: https://atlas.ecdc.europa.eu/public/index.aspx (opened; web service AtlasService/rest/ used)
  Claim: EARS-Net resistance counts (S, I, R, tested, % R) by country, pathogen, antimicrobial group and year 2000-2025 are
  exportable as CSV for every population of the "Antimicrobial resistance" topic. Pulled to data/calibration/ears-net/.
  Licence conflict between the ECDC copyright page (reproduction allowed with acknowledgement) and the Atlas data
  disclaimer (no distribution without written consent) is recorded in the README. Tag: DATA.

- URL: https://www.ecdc.europa.eu/en/publications-data/downloadable-tables-antimicrobial-consumption-annual-epidemiological-report-2022 (opened)
  Claim: ESAC-Net consumption by ATC level-3 group, country and year 2013-2022, community and hospital sectors, as an
  .xlsx workbook. Pulled to data/calibration/esac-net-aer-2022/. The 2021 workbook (2012-2021) exists at the same site;
  not merged because ECDC states that figures are revised between releases. Tag: DATA.

- URL: https://www.gov.uk/government/publications/english-surveillance-programme-for-antimicrobial-utilisation-and-resistance-espaur-2024-to-2025-report (opened)
  Claim: chapter 2 and chapter 3 data tables (.xlsx, OGL v3) give England's consumption by antibiotic group and setting
  and E. coli / K. pneumoniae resistance by antibiotic, 2019-2024. Pulled to data/calibration/espaur-2024-2025/; six
  years, so not fitted. Tag: DATA.

- URL: https://ghoapi.azureedge.net/api/Indicator (opened)
  Claim: GHO carries GLASS indicators AMR_INFECT_ECOLI, AMR_INFECT_MRSA (2016-2023, about 100 countries) and
  GLASSAMC_AWARE (2016-2024, AWaRe shares). Pulled to data/calibration/who-glass-gho/; eight to nine years, not fitted.
  Tag: DATA.

- URL: https://www.opendata.nhs.scot/dataset/scottish-one-health-antimicrobial-use-and-antimicrobial-resistance-annual-report (CKAN API opened)
  Claim: five "Human AMR in Scotland" CSVs under OGL (AST results, CPO, isolate counts and rates, SIMD, age-sex); the AST
  file covers about six calendar years; no antimicrobial-use table is in the open dataset. Not pulled: no consumption
  pairing and under ten years. Tag: DATA.

- URL: https://sdmx.oecd.org/public/rest/data/OECD.ELS.HD,HEALTH_PHMC@DF_PHMC_CONSUM,1.1/all (opened)
  Claim: OECD pharmaceutical consumption gives J01 total in DDD per 1 000 inhabitants per day for about 39 countries,
  some from 1980, but no J01 sub-group split, so no class shares. Downloaded to the scratch directory only
  (5.5 MB CSV); not stored. OECD content from 1 July 2024 is CC BY 4.0 by default, earlier content on similar terms.
  Tag: DATA.

## RELATED

- URL: https://zenodo.org/records/14224680 (Zenodo API opened; preprint doi:10.1101/2023.09.27.23296241 not opened)
  Claim: "The Evolution of Antibiotic Resistance in Europe, 1998-2019": summary_AMC_byclass.csv (ESAC-Net consumption by
  ATC class, country, year, sector) and summary_AMR_filtered.csv (EARS-Net resistance 1998-2019). The record's metadata
  carries no licence field, and the description says the data are TESSy/ECDC releases. Not used: no stated licence, and
  the same series are reachable from ECDC directly. Closest existing cleaned consumption-resistance panel to this pull.
  Tag: RELATED.

- URL: https://amc.ecdc.europa.eu/ (opened)
  Claim: the ESAC-Net dashboard is a Power BI embed (app.powerbi.com/view?r=...), "upgraded and migrated to a new
  platform in November 2026"; no export endpoint without a browser session. Tag: RELATED.

- URL: https://resistancemap.onehealthtrust.org/ (search results only)
  Claim: ResistanceMap (One Health Trust, formerly CDDEP) offers interactive views with a citation format; no bulk
  download found; an LSHTM note (2025) says national data cannot be downloaded. Not pulled. Tag: RELATED.

- URL: https://www.rivm.nl/publicaties/nethmap-one-health-2025 (search results only)
  Claim: NethMap One Health 2025 and 2026 are PDF reports (RIVM 2025-0122, 2026-0124); no open tables were found. The
  ISIS-AR "overzichten van gegevens" page lists ISISweb as an analysis site; access terms not checked. Not pulled.
  Tag: RELATED.

- URL: https://ghdx.healthdata.org/ (search results only)
  Claim: GRAM "Global antibiotic consumption and usage in humans, 2000-18" (Lancet Planet Health 2021) estimates are
  distributed through IHME's GHDx under the IHME free-of-charge non-commercial user agreement, which requires a GHDx
  account; modelled, not measured. Not attempted. Tag: RELATED.

- Vivli AMR Register (Pfizer ATLAS and other industry surveillance): isolate-level MIC data with dates; requires a Vivli
  account and a data request under the Vivli data use agreement. Not attempted. Tag: RELATED.

- MIMIC-IV (PhysioNet): patient-level prescriptions and microbiology with timestamps; requires a credentialed PhysioNet
  account, CITI training and the PhysioNet Credentialed Health Data Use Agreement. Not attempted. Tag: RELATED.
