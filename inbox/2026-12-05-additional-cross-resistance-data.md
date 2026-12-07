# Additional measured cross-resistance / collateral-sensitivity matrices for C

Gatherer pass (data-scout). Access date for every entry: 2026-12-05. One tag per entry.
All numbers are as stated by the source ("reported by"), not measured here. "Mapping"
lines are the gatherer's reading of how the source could set the drug-by-mechanism matrix
C (rows drugs, columns resistance mechanisms or resistant lineages); nothing was fitted
or computed. Class groupings are flagged as either the source's own table or the
gatherer's reading of the drug names.

Scope rule, as in references/2026-11-29-ocmdp-v2-data.md: DATA only where the source on
its own sets a matrix with class sizes. Anything needing more than a matrix (rates, lags,
extinction dynamics, a fitted model) is RELATED.

Already filed, excluded from this pass: Lazar 2013, Lazar 2014, Oz 2014, Podnecky 2018,
Imamovic 2018, Maltas and Wood 2019, Maeda 2020, Sakenova 2025. Also excluded: Nichol et
al. 2019 Nat Commun, already filed as RELATED in references/2026-11-29-ocmdp-v2-data.md
(it was on the candidate list for this pass; no second entry made).

No bulk files were downloaded. Every entry below was read from its article page.

---

## DATA

### 1. Barbosa et al. 2017, Alternative evolutionary paths to bacterial antibiotic resistance cause distinct collateral effects. Mol Biol Evol 34(9):2229-2244

- Tag: DATA
- URL: https://pmc.ncbi.nlm.nih.gov/articles/PMC5850482 (doi:10.1093/molbev/msx158)
- Access date: 2026-12-05
- Organism: *Pseudomonas aeruginosa* UCBPP-PA14, M9 minimal medium.
- Drugs: 8, the same 8 for evolution and for collateral profiling (full 8x8 panel).
- Measured: serial transfer every 12 h for 48 transfers (about 58 generations), from 0.5x
  IC90 up to about 40x IC90. Resistance as IC90 fold change. Collateral effects from
  growth across ten concentrations in triplicate, each population's area under the
  dose-response curve against the ancestor's, relative to the no-drug condition. Fitness
  from lag time, growth rate and maximum yield over 24 h, four technical replicates.
  Wilcoxon rank tests with FDR correction.
- Replicates: 20 populations per drug (160) plus 20 drug-free controls, 180 total; the
  text elsewhere says 10 populations per drug were characterised and 81 genomes sequenced
  (71 adapted, 10 control). **Source inconsistency; the per-cell replicate count must be
  read off the supplementary tables before use.** 21,120 concentration-by-population
  combinations reported.
- Exact claims: "cross-resistance is generally more common than collateral sensitivity";
  CEF-adapted populations against GEN gave "three cases of cross-resistance, five cases of
  collateral sensitivity, and two neutral effects"; "five of the CEF adapted populations
  showed collateral sensitivity against GEN and STR"; about 90% of resistant populations
  had longer lag phases and 60% a significant cost in at least two parameters. Total
  direct and indirect collateral counts are in Fig. 3C only, not in the text.
- Data location: Fig. 3B matrix in-article; supplementary archive msx158_Supp.zip
  (Tables S1-S6, Figures S1-S10, mutation lists S4/S5); genome reads at NCBI SRA
  BioProject PRJNA355367.
- Licence: **CC BY-NC 4.0** (not plain CC BY). Commercial reuse needs OUP permission.
  Relevant if the package in rung 6 is ever distributed under a permissive licence.
- Classes (source's own drug list, by class): aminoglycoside 2 (GEN, STR); penicillin 2
  (PIT, CAR); carbapenem 2 (DOR, IMI); cephalosporin 1 (CEF); quinolone 1 (CIP).
  Class sizes **(2, 2, 2, 1, 1)**. Coarser mechanism grouping (gatherer's reading): cell
  wall 5, protein synthesis 30S 2, gyrase 1, i.e. **(5, 2, 1)**.
- Symmetry: **directional**. Fig. 3B has evolution drug as rows and test drug as columns;
  the paper separates direct adaptation (evolved on X, tested on Y) from indirect
  adaptation, and states the CIP and DOR sensitivity effects were unidirectional. The
  chemical-similarity frequency-of-collateral-resistance statistic is symmetric by
  construction because it pools both directions; the underlying matrix is not.
- Mapping: a complete square 8x8 directional panel for a Gram-negative pathogen, with
  per-drug replicate populations. The two-level class structure (5,2,1) versus (2,2,2,1,1)
  is directly usable as two mechanism-class partitions of the same drug set, which is the
  shape the entropy-over-mechanisms claim needs.

### 2. Apjok et al. 2019, Limited evolutionary conservation of the phenotypic effects of antibiotic resistance mutations. Mol Biol Evol 36(8):1601-1611

- Tag: DATA
- URL: https://pmc.ncbi.nlm.nih.gov/articles/PMC6657729 (doi:10.1093/molbev/msz109)
- Access date: 2026-12-05
- Note: the page records a 2021 correction, Mol Biol Evol 38(7):3029. **Read the
  correction before promotion.**
- Organisms: *Escherichia coli* BW25113 and *Salmonella enterica* serovar Typhimurium LT2.
- Drugs: 12 (Table 1), with mode of action given per drug.
- Mechanisms: ten point mutations reconstructed in both species, plus one full resistance
  gene (trkH) transplanted between species. Genes named on the page: ycbZ, acrR, soxR,
  fis, mprA, phoQ, ompC, trkH (T350K); gyrA S83L is discussed as a clinical mutation. The
  full list of ten is not in the text read. Four mutations (acrR, soxR, fis, ycbZ) were
  also built in all 16 combinations, giving a 15-mutant adaptive landscape.
- Measured: MIC by linear broth dilution, 12 steps, dilution rate 1.2, three replicates
  per strain, OD600 at 24 h, cutoff at mean + 2 SD of blanks; effects reported as relative
  MIC versus wild type. Growth rate replicates are stated as n = 24 in Methods and eight
  biological replicates in the Fig. 3 legend - **source inconsistency**. Two-tailed
  t-tests, P < 0.05.
- Exact claims: in 33% of 120 antibiotic-mutation combinations a mutation changed MIC in
  one species but not the other; over 13% of combinations were antagonistic (more
  resistant in one species, more susceptible in the other); 46% of mutation-antibiotic
  pairs showed no conservation of collateral sensitivity or cross-resistance between
  species; trkH T350K increased susceptibility to eight antibiotics in *E. coli* but four
  in *S. enterica*; across 352 step-antibiotic combinations in the ERY2 landscape, 54%
  increased resistance, 32% decreased it, 14% no change; gyrA S83L gave >600-fold
  nalidixic-acid resistance in *S. enterica* versus about 100-fold in *E. coli*.
- Data location: msz109_supplementary_data.zip on the article page (Supplementary Tables
  1-4, Supplementary File 1 = raw MIC data, Supplementary File 2 = oligonucleotides). No
  Zenodo, Dryad or Figshare accession stated.
- Licence: **CC BY-NC 4.0**. Commercial reuse needs OUP permission.
- Classes (source's Table 1, by mode of action): aminoglycoside 3 (KAN, TOB, STR); cell
  wall 2 (AMP, FOX); protein synthesis 30S 2 (DOX, TET); protein synthesis 50S 2 (CHL,
  ERY); gyrase 2 (NAL, CPR); multiple mechanisms 1 (NIT). Class sizes
  **(3, 2, 2, 2, 2, 1)**.
- Symmetry: **directional and not drug-by-drug**. Entries are genotype (mutation or
  mutation set) against antibiotic, as relative MIC versus that genotype's own wild type.
  No symmetric drug-pair matrix is presented.
- Mapping: the closest match in this pass to C as literally specified - rows are the 12
  drugs, columns are named resistance mechanisms (efflux regulator, porin, transporter,
  target), 120 cells. The 15-mutant landscape adds a combinatorial-mechanism axis. The
  cross-species comparison also quantifies how much a C estimated in one background
  transfers to another, which bounds how much any single matrix can be trusted.

### 3. Chauhan et al. 2025, Evolutionary trajectories determine feasibility of collateral sensitivity-based antibiotic treatment strategies in critical bacterial pathogens. Commun Biol

- Tag: DATA
- URL: https://pmc.ncbi.nlm.nih.gov/articles/PMC12783184/ (doi:10.1038/s42003-025-09303-1)
- Access date: 2026-12-05
- Citation caveat: the PMC page renders as "Chauhan V, Enkvist L, Chukhareva Y, et al.
  (corresponding Brandis G), Communications Biology, 2025 Dec 6;9:38", PMID 41353291,
  received 4 June 2025, accepted 19 November 2025. Volume 9 with a December 2025 date does
  not fit the journal's volume year; **the volume, article number and full author list
  must be confirmed before this is cited anywhere**. The nature.com page redirected to an
  authentication endpoint and was not fetched.
- Organisms: 6. *E. coli* MG1655 (main), *S. enterica* Typhimurium 14028s,
  *Klebsiella pneumoniae* ATCC 13883, *Acinetobacter baumannii* ATCC 19606,
  *P. aeruginosa* PA01 (as written), *Staphylococcus aureus* ATCC 29213.
- Drugs: 23 antibiotics, stated by the source to span 17 classes (Table 1): ampicillin,
  ceftaroline, meropenem, aztreonam, polymyxin B, gentamicin, streptomycin, amikacin,
  spectinomycin, tetracycline, tigecycline, linezolid, chloramphenicol, erythromycin,
  clindamycin, tiamulin, nalidixic acid, ciprofloxacin, sulfamethoxazole, trimethoprim,
  metronidazole, rifampicin, nitrofurantoin.
- Measured: MIC by EUCAST broth microdilution, 18-20 h at 37 C in LB. Collateral effects
  by disc diffusion (zone of inhibition), biological triplicates; a change counted as
  significant at a mean shift >2 mm with two-sided t-test P < 0.05. Growth rates on a
  Bioscreen C Pro. Mann-Whitney U, two-sided Fisher's exact, t-tests.
- Mechanisms and lineages: ciprofloxacin resistance selected at 0.1, 1 and 10 mL culture
  volumes with 1.5- or 2-fold increments to 1 mg/L; five lineages per condition in
  *E. coli* (30 lineages, five colonies each, 150 isolates), three replicates in other
  species. 13 clean single-mutation strains and 64 combinatorial strains were built.
  Clinical breakpoint reached in 22 of 30 *E. coli* lineages.
- Exact claims: the 13 clean single-mutation strains gave 38 instances of decreased
  susceptibility and "only two cases of weak collateral sensitivity", both in the
  rpoB(Ser531Leu) strain; none of the 64 combinatorial strains showed detectable
  collateral sensitivity to gentamicin; 43 of 150 (29%) evolved isolates showed collateral
  sensitivity to gentamicin; 11 of 35 selected isolates showed collateral sensitivity; ten
  collateral-sensitive isolates gave 96 instances of increased resistance and 42 of
  collateral sensitivity across the panel; 15 of 30 lineages gained growth rate and 9 of
  those 15 (60%) lost or reduced collateral sensitivity; *P. aeruginosa* collateral
  sensitivity in 8 of 9 lineages, with collateral resistance about twice as common as
  sensitivity (24 vs 12 instances); *K. pneumoniae* and *A. baumannii* none, with 6 of 9
  *A. baumannii* lineages collaterally resistant; 835 clinical *E. coli* genomes (403
  CIP-sensitive, 432 CIP-resistant) with no significant enrichment of candidate genes.
- Data location: Supplementary Data 1 and 2 (raw measurements), Supplementary Data 3-8
  (numerical source data); WGS at NCBI SRA PRJNA1262320. Strains on request.
- Licence: **CC BY 4.0**.
- Classes: the source states 17 classes for 23 drugs but the page read gives no per-class
  counts. Gatherer's reading by target mechanism from the drug names: cell wall /
  beta-lactam 4 (ampicillin, ceftaroline, meropenem, aztreonam); 50S 4 (chloramphenicol,
  erythromycin, clindamycin, tiamulin); 30S aminoglycoside-aminocyclitol 4 (gentamicin,
  streptomycin, amikacin, spectinomycin); 30S tetracycline 2 (tetracycline, tigecycline);
  gyrase 2 (nalidixic acid, ciprofloxacin); folate 2 (sulfamethoxazole, trimethoprim);
  oxazolidinone 1 (linezolid); membrane 1 (polymyxin B); nitroimidazole 1 (metronidazole);
  RNA polymerase 1 (rifampicin); multiple 1 (nitrofurantoin). Class sizes
  **(4, 4, 4, 2, 2, 2, 1, 1, 1, 1, 1)** = 23. **Not the source's partition; confirm
  against Table 1 before use.**
- Symmetry: **directional**, and the matrix is rectangular, not square. Selection was with
  ciprofloxacin (plus a few other resistant isolates), so rows are a single selecting
  drug's mechanisms and columns are the 23-drug panel. Reciprocal direction (e.g.
  gentamicin-resistant tested on ciprofloxacin) is not assessed.
- Mapping: the widest openly licensed drug panel found in this pass, and the only one with
  a mechanism axis resolved to single clean mutations (13) plus their combinations (64).
  Shape is one selecting mechanism family by 23 drugs across 6 species, so it sets the
  column structure of C for a fluoroquinolone-driven instance, not a full square panel.
  The 60% loss of collateral sensitivity under compensatory evolution is a statement about
  time-dependence, not about the matrix; it is not used here.

### 4. Wang et al. 2025, Collateral sensitivity and cross-resistance in six species of bacteria exposed to six classes of antibiotics. Microbiol Spectr 13(8):e00983-25

- Tag: DATA
- URL: https://pmc.ncbi.nlm.nih.gov/articles/PMC12323328/ (doi:10.1128/spectrum.00983-25)
- Access date: 2026-12-05
- Note: the journals.asm.org page returned HTTP 403; read from PMC. A bioRxiv preprint of
  the same work exists at doi:10.1101/2024.12.12.628210 (not read).
- Authors as rendered: Wang X, Nong L, Schaar G, Koenders B, Jonker M, de Leeuw W, ter
  Kuile BH. Published 20 June 2025. PMID 40539805.
- Organisms: 6. *S. enterica* DSM 9221, *S. aureus* DSM 110565, *E. faecalis* ATCC 4707711
  (as written in the article), *A. pittii* ATCC 33305, *B. subtilis* B168,
  *Y. enterocolitica* ATCC 9610.
- Drugs: 13 tested; 6 used as selecting drugs per species.
- Measured: de novo resistance by stepwise exposure to increasing sublethal concentrations
  from 1/8 and 1/4 of the wild-type MIC, in biological duplicate, usually 20-40 transfers
  to no further increase. 6 species x 6 antibiotics in duplicate = 72 strains (the Fig. 1
  legend mentions eleven strains; **source inconsistency, unreconciled in the article**).
  MIC by two-fold broth microdilution in tryptic soy broth, inoculum OD 0.05, 23 h at 30
  or 37 C, OD600. At least two technical replicates per strain; the Fig. 1 legend says
  calculations averaged four values (2 biological x 2 technical). Metric is
  log2[MIC(resistant)/MIC(wild type)], and the article states "A negative number
  represents collateral sensitivity, and a positive outcome represents cross-resistance."
  **No significance threshold or statistical test is reported** - a weakness relative to
  Lazar 2013, Maltas and Wood 2019 or Podnecky 2018, all of which call effects against a
  stated threshold.
- Exact claims: "Collateral sensitivity for kanamycin occurred in five species made
  resistant to chloramphenicol and tetracycline"; collateral sensitivity to beta-lactams
  in five species made resistant to kanamycin; fusA "consistently mutated in five
  bacterial species" resistant to kanamycin; cross-resistance "mostly limited to
  antibiotics from the same class" while collateral sensitivity "primarily occurs between
  chemically unrelated antibiotics"; six strains that barely developed resistance showed
  "a maximum fourfold increase in minimal inhibitory concentration (MIC)". No overall
  percentages or counts of CS versus CR are reported.
- Data location: Supplementary Table S1 is the log2 fold change of measured MICs (.docx,
  36.7 kB); WGS and assemblies at NCBI SRA BioProject PRJNA1194003; other original data
  from the corresponding author on request.
- Licence: **CC BY 4.0**.
- Classes (source's Table 1): beta-lactam / cell wall 3 (cefepime, amoxicillin,
  cefotaxime); aminoglycoside 30S 3 (kanamycin, gentamicin, tobramycin); fluoroquinolone
  gyrase 2 (enrofloxacin, ciprofloxacin); tetracycline 30S 1; macrolide 50S 1
  (erythromycin); amphenicol 50S 1 (chloramphenicol); fosfomycin 1; nitrofurantoin 1
  (listed by the source as a dihydrofolate reductase inhibitor / folic acid metabolism,
  which does **not** match the usual multiple-mechanism assignment used in Lazar 2013 and
  Apjok 2019 - **a conflict to resolve before any class partition is fixed**). Class sizes
  **(3, 3, 2, 1, 1, 1, 1, 1)** = 13. Coarser mechanism grouping (gatherer's reading): 30S
  4, cell wall 4, 50S 2, gyrase 2, other 1, i.e. **(4, 4, 2, 2, 1)**.
- Symmetry: **directional** and rectangular, 6 selecting drugs x 13 test drugs per
  species. Values are not symmetric by construction; the article does not test symmetry.
- Mapping: six independent species replicates of the same drug panel. That makes it the
  only entry in this pass that measures how stable a mechanism-class partition is across
  species backgrounds, which is what the entropy-over-mechanisms claim implicitly assumes.
  The missing significance threshold means the matrix would have to be used as continuous
  log2 values, not as called CS/CR events.

### 5. Maltas, Huynh and Wood 2025, Dynamic collateral sensitivity profiles highlight opportunities and challenges for optimizing antibiotic treatments. PLoS Biol 23(1):e3002970

- Tag: DATA, with a strong caveat on class sizes (see below)
- URL: https://pmc.ncbi.nlm.nih.gov/articles/PMC11709278/ (doi:10.1371/journal.pbio.3002970)
- Access date: 2026-12-05
- Distinct from the already-filed Maltas and Wood 2019 PLoS Biol 17:e3000515, which this
  paper updates. Different drug set (5, not 15) and a time axis.
- Organism: *Enterococcus faecalis* V583, a sequenced vancomycin-resistant clinical
  isolate, as common ancestor for all lineages.
- Drugs: 5 - ceftriaxone (CRO), ciprofloxacin (CIP), daptomycin (DAP), doxycycline (DOX),
  linezolid (LZD). Full 5x5 panel.
- Measured: serial passage in BHI with drug escalated over 8 days (about 60 generations),
  plus a separate 14-day CRO/DOX experiment. Four independent replicate populations per
  selecting drug, 20 populations. Sampling at days 2, 4, 6 and 8, giving 400
  strain-antibiotic IC50 combinations. IC50 from 96-well OD600 dose-response curves (6-14
  concentrations, 20 h), Hill-like fit by nonlinear least squares. Technical replicates
  stated as triplicate in Results and "3 or 4" in Methods - **source inconsistency**.
  Collateral effect c = log2(IC50_mut / IC50_WT); CS or CR called when |c| exceeds 3x the
  wild-type SEM (same rule as Maltas and Wood 2019, so the two are directly comparable).
- Exact claims: days 0-2 instantaneous effects were 91.25% collateral resistance ("over
  90% of collateral effects"); collateral resistance in the later intervals 33.75%
  (days 2-4), 38.75% (4-6), 32.50% (6-8), with sensitivity at 52.5%, 55.0%, 57.5%; day-2
  profiles predicted 41% of day-4 profiles, day 4 predicted 37% of day 6, day 6 predicted
  41% of day 8; no evolved strain became collaterally sensitive to LZD at any time point
  and DAP sensitivity was rare; population-level CRO-DOX and LZD-CRO sensitivity
  frequencies rose over time (P = 0.005 and 0.04) while CRO-CIP resistance rose instead.
- Data location: **Zenodo, doi:10.5281/zenodo.14064963**, plus S1 Data (.xlsx, 160.5 kB)
  and S1 Text (.pdf). The only entry in this pass with the matrix in a citable archive.
- Licence: **CC BY 4.0** (article). The Zenodo record's own licence was not checked and
  should be confirmed at promotion.
- Classes (source's Table 1): beta-lactam 1 (CRO); quinolone 1 (CIP); lipopeptide 1 (DAP);
  tetracycline 1 (DOX); oxazolidinone 1 (LZD). Class sizes **(1, 1, 1, 1, 1)**.
  **Caveat, and the reason for the tag note: every class is a singleton.** With a
  one-to-one drug-to-mechanism map, entropy over mechanisms and entropy over drugs are
  the same distribution, so this source cannot on its own distinguish the two policies
  under test. It sets a matrix; it does not set a non-trivial class partition. Using it
  for the primary claim would need drugs pooled by target (cell wall 1, gyrase 1, membrane
  1, 30S 1, 50S 1 - still all singletons). Treat as a secondary instance or as a
  time-dependence check, not as a Claim S instance.
- Symmetry: **directional**. Fig. 1B has the selecting drug on columns and the testing
  drug on rows; the paper reports pairs behaving differently by direction.
- Mapping: the only source found with repeated measurement of the same matrix at four
  evolutionary time points, i.e. an explicit statement that C is not constant. Relevant
  to whether a static C is defensible at all; the sign flip between days 0-2 and later
  intervals is large (91% CR early, 52-57% CS later).

---

## RELATED

Recorded so they are not re-searched. None of these sets a matrix on its own.

### Barbosa et al. 2019, Evolutionary stability of collateral sensitivity to antibiotics in the model pathogen Pseudomonas aeruginosa. eLife 8:e51481

- URL: https://pmc.ncbi.nlm.nih.gov/articles/PMC6881144 (doi:10.7554/eLife.51481)
- Access date: 2026-12-05. Licence: **CC BY 4.0**. Sequencing: NCBI BioProject
  PRJNA524114. Per-figure source data files on PMC; supplementary tables in
  elife-51481-supp1.docx.
- *P. aeruginosa* PA14. Step 1 drugs CAR, GEN, PIT, STR; validation covers 14 collateral
  sensitivity cases from six starting drugs (CAR, GEN, STR, PIT, CIP, CEF). Growth OD600
  at 12 h over 10 concentrations with 8 replicates; IC75, IC90, IC95 by linear
  interpolation (not MIC). 12-day serial transfer; 38 resistant populations; 79 switches
  with n = 1-6 replicates per case; WGS of 5 starting clones and 21 evolved populations.
- Exact claims: STR/PIT switches produced 33 extinctions (about 51%), CAR/GEN 7 (about
  10%), all in the GEN-then-CAR order; all CIP-resistant populations survived STR or GEN
  while more than 50% went extinct on CAR or PIT; resistance to the second drug rose in
  all 14 cases by about 2 to more than 64 times the starting IC90; significant
  re-sensitisation to the first drug in 5 of 14 cases (36%).
- Why RELATED: only 14 of 36 possible ordered pairs are measured, so no complete matrix;
  and the useful content is extinction probability and re-sensitisation under sequential
  switching, which is a dynamics model, not a matrix. Out of scope by the brief.

### Rosenkilde et al. 2019, Collateral sensitivity constrains resistance evolution of the CTX-M-15 beta-lactamase. Nat Commun 10:618

- URL: https://pmc.ncbi.nlm.nih.gov/articles/PMC6365502 (doi:10.1038/s41467-019-08529-y)
- Access date: 2026-12-05. Licence: **CC BY 4.0**, but **raw data is "available from the
  authors upon request" with no repository accession** - it fails the openly-licensed-data
  test even though the article is CC BY.
- *E. coli* TOP10/MG1655 and a clinical ST131 ESBL strain; about 11 agents, all
  beta-lactams, inhibitors or inhibitor combinations; CTX-M-15 wild type, three single
  mutants (S133G, G239S, N135D) and three double mutants. MIC by two-fold broth
  microdilution, five technical replicates. Claims include N135D "showed a 50-fold
  increase in mecillinam MIC compared with CTX-M-15WT" and "Collateral sensitivity to the
  cephalosporin cefotaxime was observed for all constructed single and double mutants",
  with cefotaxime MIC falling "from 23 µg/ml to < 2 µg/ml in all cases".
- Why RELATED: it is a genuine drug-by-variant directional matrix (7 variants x about 8
  agents), but every drug is a beta-lactam, so the mechanism-class partition collapses to
  a single class and class sizes are degenerate. No usable C.

### Gjini and Wood 2021, Price equation captures the role of drug interactions and collateral effects in the evolution of multidrug resistance. eLife 10:e64851

- URL: https://pmc.ncbi.nlm.nih.gov/articles/PMC8331190 (doi:10.7554/eLife.64851)
- Access date: 2026-12-05. Search-level read only; the full text was not opened.
- Why RELATED: a theory paper. It measures nothing new; its data statement points to the
  Dryad deposit from Dean, Maltas and Wood 2020 on antibiotic interactions and short-term
  resistance evolution in *E. faecalis*. Needs a two-drug response surface plus a
  covariance model, i.e. much more than a matrix. **This is the closest prior work to the
  "use a collateral-sensitivity network to design a rotation" framing and should be read
  in full before any Claim S wording is fixed** - it is not a PRE-EMPTS hit for the
  entropy-over-mechanisms claim as read here, because it contains no entropy objective and
  no learned policy, but that judgement rests on a search-level read only.

### Hernando-Amado, Sanz-Garcia and Martinez 2020, Science Advances (doi:10.1126/sciadv.aba5493)

- URL: https://pmc.ncbi.nlm.nih.gov/articles/PMC7406369
- Access date: 2026-12-05. Search-level read only; licence not checked.
- *P. aeruginosa*: ceftazidime exposure yields pyomelanogenic tobramycin-hypersusceptible
  mutants with chromosomal deletions, across several genetic backgrounds. The group's 2023
  Nat Commun follow-up reports robust collateral sensitivity to tobramycin after
  ciprofloxacin resistance in pre-existing resistant mutants.
- Why RELATED: a single drug pair examined across backgrounds. One matrix cell, not a
  matrix. Same reason Nichol 2019 was filed RELATED.

### Colclough et al., Dryad/Zenodo "Patterns of cross-resistance and collateral sensitivity between clinical antibiotics and natural antimicrobials"

- URL: https://zenodo.org/records/4936759 (doi:10.5061/dryad.86pg46n); associated article
  doi:10.1111/eva.12762, Evolutionary Applications.
- Access date: 2026-12-05. Licence: **CC0 1.0** - the most permissive licence found in
  this pass. One file, Raw and simplified data_AC_16_10_18.xlsx (67.1 kB).
- *S. aureus* isolates with varied clinical resistance profiles versus seaweed extracts;
  multidrug-resistant strains were on average more resistant to the extracts, with some
  extracts showing collateral sensitivity. The record does not state the number of
  antibiotics or extracts.
- Why RELATED: the second axis is natural-product extracts, not antibiotics with assigned
  resistance mechanisms, so it cannot set a drug-by-mechanism partition. Noted only for
  the licence and so it is not re-found.

---

## Gatherer notes

- No PRE-EMPTS hit in this pass. Gjini and Wood 2021 is the nearest prior work on using a
  collateral-sensitivity network for sequencing decisions and is flagged above for a full
  read; that read was not done here and the no-hit judgement is provisional on it.
- Licence split worth noting before rung 6: the two Oxford University Press entries
  (Barbosa 2017, Apjok 2019) are CC BY-NC 4.0, so they cannot be redistributed inside a
  permissively licensed package without OUP permission. Entries 3, 4 and 5 are CC BY 4.0.
  Supplementary files generally carry no licence of their own and would be used under the
  article licence, as recorded in references/2026-11-29-ocmdp-v2-data.md.
- Every entry here is **directional** (evolved-in or mutated-in drug by tested drug).
  Nothing found in this pass measures a symmetric cross-resistance matrix. Any C built
  from these sources is asymmetric, and symmetrising it is a modelling choice that would
  need its own decisions/ line.
- Three entries carry internal inconsistencies that must be resolved against the
  supplementary tables before promotion: Barbosa 2017 (20 vs 10 populations per drug),
  Wang 2025 (72 vs eleven strains; nitrofurantoin's mechanism assignment), Maltas 2025
  (triplicate vs "3 or 4"). Apjok 2019 has a growth-replicate inconsistency and a 2021
  correction that was not read.
- Class sizes marked "gatherer's reading" were derived from drug names on the page, not
  from the source's own table, in entries 1 (coarse grouping), 3 and 4 (coarse grouping).
  They are not evidence until checked against the source tables.
- Candidates from the brief that were not reached within the turn budget: Barbosa et al.
  2019 Evolution Letters (P. aeruginosa); Hernando-Amado 2022-2024; Aulin et al. 2021 PLoS
  Comput Biol (expected RELATED, a dosing-strategy model over published matrices); the
  bioRxiv preprint doi:10.1101/2025.02.07.637158 "Large scale laboratory evolution
  uncovers clinically relevant collateral antibiotic sensitivity" (*E. coli*, 20-24
  lineages, tigecycline and piperacillin, three evolution platforms) - bioRxiv returned
  HTTP 403 and its licence is unknown, but it looks like the strongest remaining lead.
- Nothing in this file is imported by code or cited in a draft until the owner promotes
  it.
