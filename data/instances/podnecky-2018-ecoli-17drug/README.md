# podnecky-2018-ecoli-17drug

Conserved collateral antibiotic susceptibility networks in diverse clinical strains of Escherichia coli. Nat Commun 9:3673 (2018), doi:10.1038/s41467-018-06143-y. Full bibliographic record, authors included: references/2026-11-29-ocmdp-v2-data.md.
Organism: Escherichia coli, ten clinical urinary isolates and 49 selected mutants. DOI: 10.1038/s41467-018-06143-y. Article: https://pmc.ncbi.nlm.nih.gov/articles/PMC6131505/
Access date: 2026-12-05. Licence: CC BY 4.0.

## Downloaded files

- `PMC6131505.xml` (146475 bytes), article JATS XML; Table 2 gives each drug's class and target, Table 1 the selecting drugs
  - URL: https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi?db=pmc&id=PMC6131505&retmode=xml
  - SHA-256: `fc416728c83c38403b80695ba5bca3b7836b866c16d60ab29c90fe05ba30fcf4`

Supplementary Data 1-4 were downloaded and read as well
(`41467_2018_6143_MOESM4..7_ESM.xls`, Springer static-content): all four are lists of
identified mutations per resistant mutant, not collateral measurements, so none of them is
part of this instance.

## Extraction

Script: `experiments/data/extract_podnecky_2018.py`. Rule: `decisions/2026-12-05-oc-mdp.md`, fixed before the values were read.

Source cell meaning: none: no measured cell enters C. The source's collateral measure is IC90 fold change against the wild type on a 1.5-fold dilution scale, at least three biological replicates (reported by).
Off-block entries of C: all zero, and unmeasured: the fold-change panel is not in an openly licensed machine-readable file (Supplementary Data 1-4 are mutation lists; the panel appears only in the Supplementary Information PDF, whose text layer encodes digits through a custom font mapping).
Class normalisation: the drug class is Table 2's label with any parenthesis dropped, so the three beta-lactam subclasses (Penicillin, Cephalosporin, Carbapenem) form the one class the source names.

Mechanism classes are Table 2's drug-class column, read from the JATS XML, not from the
drug names. Drugs are ordered by class, so `class_sizes` = [5, 1, 1, 1, 1, 1, 1, 1, 3, 2] (17 drugs over
10 classes) indexes the rows of `cross_resistance` directly:

- β-lactam (5): AMX, CAZ, ETP, MEC, TEM
- Macrolide (1): AZT
- Amphenicol (1): CHL
- Fluoroquinolone (1): CIP
- Polymyxin (1): COL
- Phosphonic (1): FOS
- Aminoglycoside (1): GEN
- Nitrofuran (1): NIT
- Antifolate (3): TMP, SMX, SXT
- Tetracycline (2): TET, TGC

C is block diagonal: 1 inside a drug's own class, 0 elsewhere. Every class is listed in
`unmeasured_mechanisms`, so a zero here means "no measured positive cross-resistance", not
"measured to be zero". What this instance contributes to the family is its shape: 17
clinically used drugs over 10 strongly unequal classes, measured on clinical isolates.

## What is missing and where it would come from

The source selected resistance with four drugs, MEC (β-lactam), CIP (Fluoroquinolone), NIT (Nitrofuran), TMP (Antifolate),
and reports 233 of 590 collateral instances as responses, 141 cross-resistance and 92
collateral sensitivity (reported by). Filling those four columns of C needs the per-drug
IC90 fold changes, which are in the Supplementary Information PDF. Reconstructing them
would mean rebuilding that PDF's font mapping, which cannot be checked cell by cell
against the article, so it was not attempted. The other six classes have no selecting drug
in this source and could not be filled from it at all.
