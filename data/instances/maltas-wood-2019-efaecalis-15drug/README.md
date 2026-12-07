# maltas-wood-2019-efaecalis-15drug

Pervasive and diverse collateral sensitivity profiles inform optimal strategies to limit antibiotic resistance. PLoS Biol 17(10):e3000515 (2019), doi:10.1371/journal.pbio.3000515. Full bibliographic record, authors included: references/2026-11-29-ocmdp-v2-data.md.
Organism: Enterococcus faecalis V583, laboratory evolution, four populations per selecting drug. DOI: 10.1371/journal.pbio.3000515. Article: https://pmc.ncbi.nlm.nih.gov/articles/PMC6834293/
Access date: 2026-12-05. Licence: CC BY 4.0.

## Downloaded files

- `pbio.3000515.s017.xlsx` (108977 bytes), S1 Data, figure source data; sheet 'Figure1' is the 15 by 60 collateral matrix and sheet 'Figure 2C' the reported direct resistance
  - URL: https://journals.plos.org/plosbiology/article/file?id=10.1371/journal.pbio.3000515.s017&type=supplementary
  - SHA-256: `cee74fcdaf3462e757ba5f54e850e90b47f1b4a457b4dd260bca80c139ef0832`
- `PMC6834293.xml` (249158 bytes), article JATS XML; Table 1 gives each drug's class and mechanism of action
  - URL: https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi?db=pmc&id=PMC6834293&retmode=xml
  - SHA-256: `564bdb67458fe7ba59cedf265690f96e62fd90ebc7c18a208ceb92f2b9cb172d`

## Extraction

Script: `experiments/data/extract_maltas_wood_2019.py`. Rule: `decisions/2026-12-05-oc-mdp.md`, fixed before the values were read.

Source cell meaning: c = log2(IC50 of the evolved mutant / IC50 of the wild type); the source writes 0 where the change was within 3 SEM of the ancestral IC50.
Sign convention: positive is cross-resistance, negative is collateral sensitivity.
Off-block entries of C: median over the mutants selected by the drugs of that class, clipped below at 0 and divided by the saturation constant, with the saturation constant
4.0 log2 units and the aggregate median.
Drug order check: the mean of each diagonal four-mutant block equals the reported direct resistance of sheet 'Figure 2C' to 0.01.

Mechanism classes are the drug-class column of the article's Table 1, read from the JATS
XML, not from the drug names. Drugs are ordered by class, so `class_sizes` = [1, 3, 1, 3, 1, 1, 1, 2, 1, 1]
(15 drugs over 10 classes) indexes the rows of `cross_resistance`
directly:

- Lipopeptide (1): DAP
- β-Lactam (3): AMP, OXA, CRO
- Fosfomycin (1): FOF
- Tetracycline (3): TET, DOX, TGC
- Aminoglycosides (1): SPT
- Oxazolidinone (1): LZD
- Amphenicol (1): CHL
- Quinolone (2): CIP, LVX
- Nitrofuran (1): NIT
- Rifamycin (1): RIF

Of the 135 off-block entries, 55 are positive and
0 sit at the saturation value 1; the largest is
0.521. Collateral sensitivity is dropped to 0, so a zero off-block entry
here means "no positive median cross-resistance", which includes cells the source measured
as sensitivity. `source_collateral_log2.csv` keeps the measured values, signs included, so
the clipping is auditable.

## The source matrix

`source_collateral_log2.csv` is sheet "Figure1" as extracted: rows are the testing drug,
columns the 60 mutants labelled `<selecting drug>-M<n>`, values the source's log2 IC50
ratios in the source's own drug order (the order of Table 1).

Caveats carried from the source, all reported by it and not measured here: the four
mutants of a selecting drug are independent populations, so a column is one lineage, not a
mechanism; a cell written 0 means "inside 3 SEM of the ancestor", not "no effect"; and the
matrix is directional (evolved-on by tested-against), which is the direction C needs and
is never symmetrised.

Within-class measured cells are not used, because the rule sets a drug's own class entry to
1. For this source that drops the beta-lactam, tetracycline and quinolone blocks from the
off-block estimate; they remain in the CSV.
