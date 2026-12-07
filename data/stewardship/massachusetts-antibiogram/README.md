# Massachusetts statewide cumulative antibiogram, acute care hospitals, 2019-2022

**Source.** Massachusetts Department of Public Health, Bureau of Infectious Disease and Laboratory
Sciences, Statewide Antibiogram Reports 2017-2022 (Word documents). Cumulative antimicrobial
susceptibility (percent susceptible and number tested, per organism and drug) submitted by acute
care hospitals (59 facilities in 2022), inpatients and outpatients combined, CLSI M39 conventions.

**URL.** https://www.mass.gov/doc/<year>-statewide-antibiogram-report[-docx]/download (exact URLs
per year in `raw_manifest.json`); landing pages under https://www.mass.gov/.

**Access date.** 2026-12-05.

**Licence and terms.** Public reports of a state agency; the documents carry no licence statement.
The reports say the data "are not intended for use in clinical decision making" and that requests
for additional data go to the department. Attribution: "Massachusetts Department of Public Health,
Statewide Antibiogram Report <year>".

**Raw downloads and SHA-256** (in `raw_manifest.json`; files under `raw/`, not committed):

| file | bytes | sha256 | parsed |
|---|---|---|---|
| `ma-antibiogram-2017.docx` | 4233211 | `57975af87f380bc394903a497f7f91d0dfd5c6567908fe9e8860be3fa74db6e8` | no (figures only) |
| `ma-antibiogram-2018.docx` | 1015818 | `3a45ea2102ec203c8bb98eceeb97c00fc5c24b00256cd4dd8694e0442e48c3a6` | no (figures only) |
| `ma-antibiogram-2019.docx` | 53661 | `e1cc6161c84d9894a1d9e8199a37c6fb505ecb1023ec2a0c33a06e4472c33f8a` | yes |
| `ma-antibiogram-2020.docx` | 54389 | `e988e24ca8dcb8a1b3699b41a352dcec60ea7523294082da2c9317b871b3cc00` | yes |
| `ma-antibiogram-2021.docx` | 53717 | `5c54fc3df80527d35737a507387dc4dd4c415d816327acaf505ab59deb49290a` | yes |
| `ma-antibiogram-2022.docx` | 53809 | `b97030a12d3ef922594160e05cb7470c176d3c92112bf75cd89e072c7329b6ef` | yes |

**Cleaned table.** `percent_susceptible.csv`, 1326 rows, one per year, organism and drug.

| column | meaning |
|---|---|
| `year` | 2019-2022 |
| `gram` | `negative` or `positive` (the report's two tables) |
| `organism` | as printed (E. coli, K. pneumoniae, P. aeruginosa, A. baumannii, S. aureus, MRSA, MSSA, E. faecalis, E. faecium, S. pneumoniae, ...) |
| `drug` | drug name as printed, footnote mark removed |
| `footnote_marker` | the mark removed (`†` urine isolates only; `£`/`¥` meningitis/non-meningitis and `€`/`§` oral/parenteral breakpoints for S. pneumoniae) |
| `percent_susceptible` | integer per cent as printed; blank when `intrinsic_resistance` |
| `n_tested` | isolates tested for that drug; blank where the report prints none |
| `n_isolates` | the organism's total isolate count that year (column N) |
| `intrinsic_resistance` | True where the report prints "R" (intrinsically resistant, not tested) |

**Extraction rule.** Each organism occupies two consecutive table rows (percent susceptible, then
number tested); merged cells are expanded so columns line up with the header; "__" cells (not
reported) produce no row. Nothing is recomputed.

**Known limit.** In the 2020 Gram-positive table of the source document ten E. faecalis and
E. faecium cells print more isolates tested than the organism's total (listed in `raw_manifest.json`
under `tested_exceeds_isolates`); the values are kept as printed and should not be used. Percentages
are integers, so a resistance of 0 means fewer than 0.5% resistant.

**Use in instances.** The 2022 Gram-negative rows give r0 (1 - percent susceptible, pooled by number
tested over a group's drugs) for the hospital proposals in `../instances/`.

**Re-pull.** `.venv/bin/python experiments/data/pull_massachusetts_antibiogram.py`. Test:
`tests/test_stewardship_data.py`.
