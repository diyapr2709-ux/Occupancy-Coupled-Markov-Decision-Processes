# Per-drug resistance and pairwise co-resistance of human clinical isolates, NCBI Pathogen Detection

**Source.** NCBI Pathogen Detection, per-organism metadata tables (one snapshot each), column
`AST_phenotypes`: the antimicrobial susceptibility test calls an isolate was submitted with, as
"drug=call" pairs (S, I, R, NS, DD, ND). Snapshots pinned by version: Escherichia coli/Shigella
PDG000000004.6498, Pseudomonas aeruginosa PDG000000036.1856, Staphylococcus aureus
PDG000000073.1346, Enterococcus faecium PDG000000071.990, Acinetobacter PDG000000010.2021.

**URL.** https://ftp.ncbi.nlm.nih.gov/pathogen/Results/<organism>/<version>/Metadata/<version>.metadata.tsv
(browser: https://www.ncbi.nlm.nih.gov/pathogens/isolates/ and https://www.ncbi.nlm.nih.gov/pathogens/ast/).

**Access date.** 2026-12-05.

**Licence.** Works of the United States government, public domain; NCBI asks for citation of the
Pathogen Detection project and notes that submitters' data may carry their own conditions
(NCBI website and data usage policies, https://www.ncbi.nlm.nih.gov/). Attribution: "NCBI Pathogen Detection,
snapshot versions as listed, accessed 2026-12-05; aggregated."

**Raw downloads and SHA-256** (in `raw_manifest.json`; files under `raw/`, not committed):

| file | bytes | sha256 |
|---|---|---|
| `Escherichia_coli_Shigella.PDG000000004.6498.metadata.tsv` | 560917055 | `58f3d30ffd315a88edff7ffa87874f65c68150dc414e249492b260460e5cb055` |
| `Pseudomonas_aeruginosa.PDG000000036.1856.metadata.tsv` | 62573659 | `c2fa18b274d187d716da8f990665d20a723a58beac2543a32a87d75a4619719a` |
| `Staphylococcus_aureus.PDG000000073.1346.metadata.tsv` | 173366021 | `5ffc49fb413fce6d7620a5103504279794445f45c935181e70dbdd59da7f540d` |
| `Enterococcus_faecium.PDG000000071.990.metadata.tsv` | 59841980 | `b22b54d240ba154fb99f5798dd861acedeaf6b4f450ebca201320d4f9bc7c375` |
| `Acinetobacter.PDG000000010.2021.metadata.tsv` | 64062439 | `337b8c67d8ff0e2312a54a231fda0a79ef2602c004e4c94501be5ff1fb5b8aa2` |

**Isolate rule.** An isolate is kept when `host` is "Homo sapiens", `epi_type` is "clinical" and
`scientific_name` starts with the species (Escherichia coli; Pseudomonas aeruginosa; Staphylococcus
aureus; Enterococcus faecium; Acinetobacter baumannii). A call of R or NS is resistant; S, I or DD is
not resistant; ND is not a test. Kept isolates: E. coli 3512 (of 11 107 with any AST, 599 288 rows;
collection years 2009-2025), P. aeruginosa 850, S. aureus 2184, A. baumannii 637, E. faecium 46.

**Drug rule.** A drug is kept when at least 100 kept isolates were tested for it and it has an entry
in the ATC map of `experiments/data/stewardship_common.py` (veterinary agents and research compounds
are dropped; the dropped names and their counts are in `raw_manifest.json`). E. faecium keeps no
drug, so its two files are headers only.

**Cleaned tables** (per organism, `<organism>` in ecoli, paeruginosa, saureus, abaumannii, efaecium).

`<organism>_prevalence.csv`: one row per kept drug.

| column | meaning |
|---|---|
| `drug` | drug name as NCBI spells it |
| `atc_group` | ATC fourth-level group (ECDC PPS grouping; cephalosporins by generation, quinolones by generation) |
| `n_tested`, `n_resistant` | kept isolates tested, and resistant |
| `fraction_resistant` | n_resistant / n_tested |

`<organism>_co_resistance.csv`: one row per ordered pair of kept drugs.

| column | meaning |
|---|---|
| `drug_a`, `drug_b` | the pair |
| `n_both_tested` | isolates tested for both |
| `n_b_resistant` | of those, resistant to drug_b |
| `n_both_resistant` | of those, resistant to both |
| `p_a_resistant_given_b_resistant` | n_both_resistant / n_b_resistant; blank when n_b_resistant is 0 |

**Known limits.** These are sequenced isolates deposited by surveillance and research programmes;
submission favours resistant and outbreak isolates, so the marginal resistance here is not a
hospital prevalence (the proposals take r0 from the antibiogram instead), and P. aeruginosa and
A. baumannii are strongly multidrug-resistant. E. coli isolates are urine-dominated. Breakpoints are
the submitters' own and span years. A conditional co-resistance in clinical isolates reflects shared
mechanisms together with clonal multidrug structure.

**Use in instances.** The co-resistance tables give the cross-resistance block C of every proposal in
`../instances/` under the rule of decisions/2026-12-05-stewardship-data.md.

**Re-pull.** `.venv/bin/python experiments/data/pull_ncbi_pathogen_ast.py` (about 920 MB). Test:
`tests/test_stewardship_data.py`.
