# Stewardship effect sizes and the AMR-UTI cohort, as reported by their papers

Nothing in this directory is a measurement made here; every number is "reported by" the cited paper
and stays apart from runs/. Numbers from `reported_effects.csv` enter no results table without that
label.

**Sources, URLs and licences** (access date 2026-12-05 for all):

| key | citation | raw file | licence |
|---|---|---|---|
| `van_duijn_2018` | van Duijn et al., Lancet Infect Dis 18(4):401-409 (2018), doi:10.1016/S1473-3099(18)30056-2 | `epmc_van_duijn_2018.json` (Europe PMC abstract record) | abstract only; article closed |
| `baur_2017` | Baur et al., Lancet Infect Dis 17(9):990-1001 (2017), doi:10.1016/S1473-3099(17)30325-0 | `epmc_baur_2017.json` (Europe PMC abstract record) | abstract only; article closed |
| `versporten_2018` | Versporten et al., Lancet Glob Health 6(6):e619-e629 (2018), doi:10.1016/S2214-109X(18)30186-4 | `epmc_versporten_2018.json` (Europe PMC abstract record) | article CC BY-NC-ND 4.0 |
| `bergstrom_2004` | Bergstrom, Lo, Lipsitch, PNAS 101(36):13285-13290 (2004), doi:10.1073/pnas.0402298101 | `PMC516561.html` (PMC article page) | copyright National Academy of Sciences; PMC open archive, reading only |
| `kanjilal_2020` | Kanjilal et al., Sci Transl Med 12(568):eaay5067 (2020), doi:10.1126/scitranslmed.aay5067 | `PMC9527766.html` (PMC author manuscript page) | author manuscript in PMC, reading only |
| `pauwels_2021` | Pauwels et al., J Antimicrob Chemother 76(6):1614-1624 (2021), doi:10.1093/jac/dkab050 | `PMC8120336.html` (PMC article page) | CC BY-NC 4.0 |

Europe PMC records: https://www.ebi.ac.uk/europepmc/webservices/rest/search?query=DOI:"<doi>"&resultType=core&format=json.
PMC pages: https://pmc.ncbi.nlm.nih.gov/articles/<PMCID>/.

**Raw downloads and SHA-256** (in `raw_manifest.json`; files under `raw/`, not committed):

| file | bytes | sha256 |
|---|---|---|
| `epmc_van_duijn_2018.json` | 13792 | `57766330900bdfd2eafbb5cbc1699864ed79d90d434a79e3be2e4e8d69b62c89` |
| `epmc_baur_2017.json` | 9885 | `23598691ec11ce8b8dec0c6575d6f7a860eaef2788fffad5e226f3a3c535b41d` |
| `epmc_versporten_2018.json` | 23049 | `7b58919716e18c33f7db1d312ec135cd5016d6aac0494fe452345b18e98abbee` |
| `PMC516561.html` | 167252 | `a1464a0c28161218eb3a6dbc0ed309836a9d6b63faedde6fd20187d072697695` |
| `PMC9527766.html` | 207690 | `26859ccdc4f43e94dd79f03852d71ebd2a28c63d297ae66447418696cbf2ec38` |
| `PMC8120336.html` | 202685 | `a47339cceebb452f33cc93b9f7d8ef5551c96fa45c5cba24d1016f67008e21eb` |

**Tables.**

`reported_effects.csv`, 21 rows, hand-transcribed; the pull script fails unless every `quote`
occurs verbatim in the raw text (tags stripped, whitespace collapsed) it is attributed to.

| column | meaning |
|---|---|
| `source`, `citation` | key and full citation |
| `quantity` | what the number is |
| `value`, `ci_low`, `ci_high` | the reported value and its 95% interval where given |
| `unit` | unit or denominator |
| `quote` | the sentence fragment the number was read from |
| `raw_file` | the raw file holding the quote |

Contents: the SATURN primary endpoint (23% cycling vs 22% mixing, adjusted IRR 1.039, 0.837-1.291),
the Baur 2017 incidence ratios after stewardship (MDR Gram-negatives 0.49, 0.35-0.68; ESBL 0.52;
MRSA 0.63; C. difficile 0.68; with infection control 0.69; with hand hygiene 0.34), the Bergstrom
2004 baseline parameters and the "up to an additional 30% incidence of resistant colonization" under
cycling, the AMR-UTI algorithm's 67% and 18% reductions, and Global-PPS shares (systemic
antibacterials 89.3% of prescriptions; Watch 53.1% in high-income, Access 62.8% in low-income
countries, Reserve 2.0% overall).

`amr_uti_cohort_reported.csv`, 36 rows, parsed from Table 1 of the AMR-UTI author manuscript.

| column | meaning |
|---|---|
| `section` | `current_resistance` (non-susceptibility of the specimen), `prior_resistance_90d`, `empiric_prescription` (clinician's choice) |
| `drug` | Nitrofurantoin, TMP-SMX, Ciprofloxacin, Levofloxacin |
| `cohort` | `entire_2007_2016` (15 806 specimens, 13 682 patients), `training_2007_2013`, `test_2014_2016` |
| `n`, `pct` | count and per cent as printed |

**Re-pull.** `.venv/bin/python experiments/data/pull_stewardship_reported.py`. Test:
`tests/test_stewardship_data.py`.
