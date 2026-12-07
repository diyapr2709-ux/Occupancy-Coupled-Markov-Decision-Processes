# Antibiotic cycling versus mixing in eight European ICUs (SATURN trial): open post-hoc analysis

**Source.** van Duijn et al., The effects of antibiotic cycling and mixing on acquisition of antibiotic
resistant bacteria in the ICU: a post-hoc individual patient analysis of a prospective
cluster-randomized crossover study. PLoS One 17(5):e0265720 (2022), doi:10.1371/journal.pone.0265720,
PMC9064081, and its S1 Appendix (Appendix Tables 1-5). The trial itself: van Duijn et al., Lancet
Infect Dis 18(4):401-409 (2018), doi:10.1016/S1473-3099(18)30056-2, NCT01293071, whose report is not
open; its abstract numbers are in `../stewardship-effects-reported/`.

**Design (as reported).** Eight ICUs (Belgium, France, Germany, Portugal, Slovenia), three antibiotic
groups (third/fourth-generation cephalosporins, piperacillin-tazobactam, carbapenems) as preferred
empirical treatment; cycling changed the preferred group every 6 weeks, mixing with every
consecutive patient; 9 months per strategy with a 1-month washout; 2011-2014.

**URL.** Article XML: https://www.ebi.ac.uk/europepmc/webservices/rest/PMC9064081/fullTextXML;
appendix: https://journals.plos.org/plosone/article/file?id=10.1371/journal.pone.0265720.s002&type=supplementary.

**Access date.** 2026-12-05.

**Licence.** CC BY 4.0 (article and supplementary material).

**Raw downloads and SHA-256** (in `raw_manifest.json`; files under `raw/`, not committed):

| file | bytes | sha256 |
|---|---|---|
| `PMC9064081.xml` | 92581 | `c350bb59080f718e19163c5b755c53cf8f3538598e02577a3855c1685283c0ad` |
| `pone.0265720.s002.docx` | 24069 | `0b7004104e1a196ac290a19de3eeef98d19b197ad4cbcadb19c1f969a9560d6e` |

**Cleaned tables** (cells copied as printed; nothing recomputed).

| file | content |
|---|---|
| `plos_table3_acquisition.csv` | Table 3: included cultures and admissions, admissions with at least one resistant Gram-negative endpoint (62/855, 7.3% cycling; 39/758, 5.1% mixing) and per family (Enterobacterales, P. aeruginosa, Acinetobacter), cycling vs mixing, p-values |
| `plos_table4_odds_ratios.csv` | Table 4: mixing:cycling odds ratio, unadjusted 0.72 (0.47-1.11) and adjusted 0.62 (0.38-1.00) |
| `appendix_table2_endpoint_species.csv` | Appendix Table 2: species of the Gram-negative endpoint isolates under each strategy, N (%) |
| `appendix_table3_antibiotic_use.csv` | Appendix Table 3: antibiotic use by class under cycling and under mixing with p-values; the appendix prints no unit (the article says DDD), so the values are used only as shares |

**Use in instances.** Appendix Table 3's carbapenem, third/fourth-generation cephalosporin and
piperacillin-tazobactam rows, renormalised, give mu0 under cycling and under mixing for
`../instances/saturn-icu-3group.json`.

**Re-pull.** `.venv/bin/python experiments/data/pull_saturn_trial.py`. Test: `tests/test_stewardship_data.py`.
