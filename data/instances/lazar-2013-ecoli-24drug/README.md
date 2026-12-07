# lazar-2013-ecoli-24drug

Bacterial evolution of antibiotic hypersensitivity. Mol Syst Biol 9:700 (2013), doi:10.1038/msb.2013.57. Full bibliographic record, authors included: references/2026-11-29-ocmdp-v2-data.md.
Organism: Escherichia coli K-12 BW25113, laboratory evolution. DOI: 10.1038/msb.2013.57. Article: https://pmc.ncbi.nlm.nih.gov/articles/PMC3817406/
Access date: 2026-12-05. Licence: article CC BY 3.0; the supplementary file carries no licence of its own and is used under the article's.

## Downloaded files

- `msb201357-s2.xls` (53248 bytes), Supplementary Table S2, binary collateral-sensitivity interaction matrix
  - URL: https://www.ebi.ac.uk/europepmc/webservices/rest/PMC3817406/supplementaryFiles
  - SHA-256: `29f9d96e1c83dcd01b4ba636570dffcee5acd4f8c3b0c7fce5f6a7a65bcdb3f7`
- `PMC3817406.xml` (119840 bytes), article JATS XML; Table 1 gives each drug's mode of action
  - URL: https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi?db=pmc&id=PMC3817406&retmode=xml
  - SHA-256: `dcdc8014df9a5d16b7e08468b1e18fff89711cc6d9638164254208d936333a16`

## Extraction

Script: `experiments/data/extract_lazar_2013.py`. Rule: `decisions/2026-12-05-oc-mdp.md`, fixed before the values were read.

Source cell meaning: 1 = collateral-sensitivity interaction called by the source, 0 = no interaction, NA = not available (the sheet's own Variable description).
Sign convention: the source records sensitivity only; no cross-resistance magnitude is given anywhere in the file.
Off-block entries of C: all zero: the rule takes positive cross-resistance only, and every non-zero cell here is collateral sensitivity, which clips to 0.

Mechanism classes are the mode-of-action column of the article's Table 1, read from the
JATS XML, not from the drug names. Drug names keep the source's spelling, including its
typographic slips ("Pipericallin", "Muporicin"). Drugs are ordered by class, so
`class_sizes` = [4, 3, 1, 1, 5, 2, 3, 2, 3] (24 drugs over 9 classes) indexes the rows of
`cross_resistance` directly.

C is block diagonal: 1 inside a drug's own class, 0 elsewhere. Every class is listed in
`unmeasured_mechanisms`, so a zero here means "no measured positive cross-resistance", not
"measured to be zero".

## The source matrix

`source_collateral_sensitivity.csv` is Supplementary Table S2 as extracted: rows are the
antibiotic a population evolved to, columns the antibiotic it was then tested against,
1 marks a collateral-sensitivity interaction and an empty cell marks NA.
It holds 125 sensitivity cells and 0 NA cells.

Check on the extraction: 101 of the
276 drug pairs carry a sensitivity call in at
least one direction, 36.6%, against the source's
"at least 35% of antibiotic pairs showed CS in at least one direction" (reported by). The
extraction raises if that share falls below 35%.

The source reports that collateral sensitivity "never occurred between antibiotics
targeting the same cellular subsystem" (reported by, not measured here). Against Table 1's
mode-of-action partition that does not hold cell by cell: 3 within-class cells
are marked, CYC->VAN, MUP->VAN, TRM->SLF. Table 1's
"Gram positive" row is a spectrum label rather than a target, which is where the
exceptions fall. Recorded, not reconciled; the claim is the source's and is about
subsystems, which are coarser than this partition.
