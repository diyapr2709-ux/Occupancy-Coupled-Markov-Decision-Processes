# Measured data for a second, data-based OC-MDP instance family

Gatherer pass, access date for every entry: 2026-11-29. One tag per entry. Numbers are as
stated by the source (reported by), not measured here. "Mapping" lines are the gatherer's
reading of how the number relates to the toy model (ocmdp/envs/toy.py,
ocmdp/core/selection.py: r <- r + kappa * pi * (1 - r) - delta * r per quarter, occupancy
memory lam, delay d quarters, class sizes, noise sigma); no parameter values were fitted or
computed. Entries marked "search-summary only" were not read from the source page itself
and must be checked against the original before promotion.

Scope note: the gatherer brief limits DATA to sources that can set a drug-by-mechanism
matrix on their own. Sources that need a fitted model or more than a matrix (rates, lags,
noise) are tagged RELATED.

---

## 3. Class sizes and cross-resistance / collateral-sensitivity matrices

### Lazar et al. 2013, Bacterial evolution of antibiotic hypersensitivity. Mol Syst Biol 9:700
- Tag: DATA
- URL: https://pmc.ncbi.nlm.nih.gov/articles/PMC3817406/ (doi:10.1038/msb.2013.57)
- Organism: Escherichia coli. Drugs: 24.
- Measured: laboratory evolution, 10 populations per antibiotic at about IC50 for about 140
  generations (240 lines), plus 12 antibiotics under increasing dose (120 lines analysed);
  growth (OD600 at 14 h) of evolved lines against the other antibiotics; CS called on a
  group difference of at least 10% (bootstrap, Fisher's method).
- Exact claims: "At least 35% of antibiotic pairs showed CS in at least one direction";
  CS "never occurred between antibiotics targeting the same cellular subsystem" (P = 0.013);
  44% of CS interactions involved aminoglycosides; 85% of interactions overlapped between
  the constant and gradual regimes.
- Classes (source's Table 1, by target): aminoglycoside 5; cell wall 4; gyrase 3;
  protein synthesis 50S 3; Gram-positive-only 3; protein synthesis 30S 2; folic acid
  biosynthesis 2; lipid 1; multiple mechanisms 1. Class sizes (5, 4, 3, 3, 3, 2, 2, 1, 1).
- Data: Supplementary Table S2 interaction matrix (.xls), S8/S9 P-values and raw data
  (.xlsx). Licence: article CC BY 3.0; supplementary files not separately licensed on page.
- Mapping: directly sets a drug-by-class grouping and a within-class zero-CS structure;
  cross-resistance is stated to be "described elsewhere" (not quantified here).

### Podnecky et al. 2018, Conserved collateral antibiotic susceptibility networks in diverse clinical strains of E. coli. Nat Commun 9:3673
- Tag: DATA
- URL: https://pmc.ncbi.nlm.nih.gov/articles/PMC6131505
- Organism: E. coli, 10 clinical urinary strains, 49 mutants (40 above clinical
  breakpoints) selected by ciprofloxacin, trimethoprim, nitrofurantoin, mecillinam.
  Drugs tested: text says 16; Table 2 lists 17 rows (trimethoprim-sulfamethoxazole
  separate) - source inconsistency.
- Measured: IC90 fold change versus wild type on a 1.5-fold dilution scale, at least
  three biological replicates.
- Exact claims: "233 of 590 possible instances (39%)" showed a collateral response; 141
  cross-resistance, 92 collateral sensitivity; 115 of 233 (49%) were only a 1.5-fold
  change; ciprofloxacin-resistant mutants showed CS to gentamicin in 8 of 10 strains;
  three-factor model explained 62.5% of IC90 variation; strain background explained 6.5%
  alone (non-significant).
- Classes: beta-lactams 5; antifolates 3; tetracyclines 2; seven single-drug classes.
  Class sizes (5, 3, 2, 1, 1, 1, 1, 1, 1, 1).
- Data: Supplementary Data 1-4 (.xls); WGS at NCBI BioProject PRJNA419689. Licence:
  article CC BY 4.0.
- Mapping: cross-resistance matrix entries for clinical backgrounds; class sizes direct.

### Maltas and Wood 2019, Pervasive and diverse collateral sensitivity profiles inform optimal strategies to limit antibiotic resistance. PLoS Biol 17(10):e3000515
- Tag: DATA
- URL: https://pmc.ncbi.nlm.nih.gov/articles/PMC6834293
- Organism: Enterococcus faecalis. Drugs: 15; 4 independent populations per drug, one
  mutant each, 60 mutants, 900 mutant-drug combinations.
- Measured: IC50 from Hill-type fits; C = log2(IC50 mut / IC50 WT); CS or CR when the
  change exceeds 3 standard errors of the ancestral IC50.
- Exact claims: "73% (612/840)" of collateral combinations significant; 46% (384/840)
  changed by more than 2-fold; 7% (61/840) more than 4-fold; median CS to 4 drugs per
  mutant; 3 of 60 mutants (5%) showed none; variability largest for DAP and RIF,
  smallest for NIT.
- Classes (Table 1): beta-lactam 3; tetracycline 3; quinolone 2; fosfomycin,
  lipopeptide, aminoglycoside, oxazolidinone, amphenicol, nitrofuran, rifamycin 1 each.
  Class sizes (3, 3, 2, 1, 1, 1, 1, 1, 1, 1).
- Data: S1 Data (repository and format not confirmed; page truncated). Licence: CC BY.
- Mapping: matrix plus replicate spread (4 per drug), a Gram-positive counterpart.

### Sakenova et al. 2024, Systematic mapping of antibiotic cross-resistance and collateral sensitivity with chemical genetics. Nat Microbiol 10:202-216
- Tag: DATA
- URL: https://pmc.ncbi.nlm.nih.gov/articles/PMC11726442/ (doi:10.1038/s41564-024-01857-w)
- Organism: E. coli (BW25113 knockout library). Drugs: 40 profiled; 24 in training set;
  23 in validation evolution.
- Measured: chemical-genetic fitness of 3,979 mutants in 324 conditions; OCDM metric;
  validation by evolving 12 lineages about 50 generations, IC90.
- Exact claims: "we inferred 404 cases of cross-resistance and 267 of
  collateral-sensitivity"; 840 drug-pair relationships total (169 neutral); "64/70
  inferred interactions" validated, precision 91%.
- Classes: per-class counts not stated in the text read; Supplementary Table 3 lists
  drugs. Class sizes: not extracted.
- Data: Supplementary Tables 1-3 (.xlsx), Shiny app
  https://shiny-portal.embl.de/shinyapps/app/21_xrcs, Zenodo 10.5281/zenodo.10572857.
  Licence: article CC BY 4.0; data, app and Zenodo licence not stated.
- Mapping: densest available drug-pair XR/CS matrix; class sizes require reading Supp.
  Table 3.

### Nichol et al. 2019, Antibiotic collateral sensitivity is contingent on the repeatability of evolution. Nat Commun 10:334
- Tag: DATA
- URL: https://pmc.ncbi.nlm.nih.gov/articles/PMC6338734
- Organism: E. coli. 60 cefotaxime-evolved replicate populations; 8 second-line drugs
  (CIP, SAM, GNT, TIC, PMC, CFT, PIP, CFZ).
- Measured: MIC by CLSI agar dilution in triplicate, log2 collateral response, likelihood
  ratio test with Bonferroni threshold p < 0.05/540.
- Exact claims: CFZ and CFT show near-universal cross-resistance; PIP and GNT have high
  probability of no change or CS. Per-drug replicate counts are in Supplementary
  Dataset 1, not in text.
- Classes: all beta-lactams except CIP, GNT, PMC (fosfomycin). Class sizes from these 9
  drugs (cefotaxime included): (6, 1, 1, 1).
- Data: Supplementary Dataset 1 MIC (.xls); SRA PRJNA515080. Licence: CC BY 4.0.
- Mapping: replicate distribution of a single matrix row; bears on matrix uncertainty,
  not on the quarterly resistance noise sigma.

### German et al. 2018, Canadian recommendations for laboratory interpretation of multiple or extensive drug resistance. Can Commun Dis Rep 44(1):29-34
- Tag: RELATED
- URL: https://www.canada.ca/en/public-health/services/reports-publications/canada-communicable-disease-report-ccdr/monthly-issue/2018-44/ccdr-volume-44-1-january-4-2018/laboratory-interpretation-drug-resistant-gram-negative-pathogens.html
- Exact claims: Enterobacteriaceae, 6 groups: aminoglycosides (tobramycin or gentamicin),
  piperacillin-tazobactam, carbapenems (imipenem or meropenem), third-generation
  cephalosporins (cefotaxime, ceftriaxone or ceftazidime), ciprofloxacin,
  trimethoprim-sulfamethoxazole. Group sizes (3, 2, 2, 1, 1, 1). Adapted from Magiorakos
  et al. 2012 "with modifications to better reflect the Canadian context".
- Licence: none stated on page. Groups are reporting categories, not mechanism classes.
- Note: Magiorakos et al. 2012 (Clin Microbiol Infect 18:268-281) full tables could not
  be retrieved (publisher 403); category counts not verified.

---

## 1. Acquisition and reversion rates (kappa, delta)

### Austin, Kristinsson and Anderson 1999, PNAS 96(3):1152-1156
- Tag: RELATED
- URL: https://pmc.ncbi.nlm.nih.gov/articles/PMC15366
- Exact claims: M. catarrhalis, Finland, "rapid rise in resistance from 0% (n = 53) in
  1978 to 57% (n = 115) in 1983"; Iceland penicillin-resistant pneumococci "resistance
  peaked in 1993 at 19.8% (n = 1296) and has since declined" after consumption reduced by
  12.7% (1992-1995); fitted transmission fitness R0'/R0 1.29 (1.20-1.8) Finland, 1.44
  (1.28-1.56) Iceland; carriage duration 1.1 months (0.8-5.3) Finland, 2.6 (0.9-2.9)
  Iceland; "the time scale for emergence of resistance under a constant selective
  pressure is typically much shorter" than decay. Licence: PNAS copyright 1999, no open
  licence stated.
- Mapping: rise and decline series bound kappa and delta only through a model fit.

### Dunai et al. 2019, Rapid decline of bacterial drug-resistance in an antibiotic-free environment through phenotypic reversion. eLife 8:e47088
- Tag: RELATED
- URL: https://pmc.ncbi.nlm.nih.gov/articles/PMC6707769
- Exact claims: 60 resistant E. coli strains from 12 antibiotics (9 classes); 60 daily
  transfers, "approximately 480 generations"; 64.7% of lines showed significant decline
  in resistance to at least one antibiotic; ciprofloxacin resistance declined in 66% of
  initially resistant populations; kanamycin and tobramycin resistance generally
  maintained; 38% (23/60) of strains had a significant fitness cost. Licence: CC BY 4.0;
  SRA PRJNA529335.
- Mapping: per-class ordering of delta (in vitro, per generation, not per quarter).

### Sundqvist et al. 2010, J Antimicrob Chemother 65(2):350-360
- Tag: RELATED
- URL: https://academic.oup.com/jac/article-abstract/65/2/350/684204
- Exact claims (abstract): 24-month voluntary trimethoprim restriction, Kronoberg,
  Sweden; use "decreased by 85%"; "A marginal but statistically significant effect on
  the increase in trimethoprim resistance"; "no measurable fitness cost". Fitted model
  parameters behind paywall. Licence: paywalled.
- Mapping: evidence that delta can be near zero for co-selected, cost-free mechanisms.

### Enne et al. 2001, Lancet 357:1325-1328 (search-summary only)
- Tag: RELATED
- URL: https://research-information.bris.ac.uk/en/publications/persistence-of-sulphonamide-resistance-in-iescherichia-colii-in-t/
- Claims as summarised: E. coli sulphonamide resistance 39.7% (1991) and 46.0% (1999)
  while UK prescriptions fell from 320,000 to 7,000 per year. Not verified.

### Seppala et al. 1997, NEJM 337:441-446 (search-summary only)
- Tag: RELATED
- URL: https://www.ovid.com/journals/nejm/pdf/10.1056/nejm199708143370701~the-effect-of-changes-in-the-consumption-of-macrolide
- Claims as summarised: macrolide use 2.40 to 1.38 DDD/1000 inhabitants/day (1991 to
  1992); group A streptococcal erythromycin resistance 16.5% (1992) to 8.6% (1996).
  Not verified.

### Gottesman et al. 2009, Clin Infect Dis 49:869-875 (search-summary only)
- Tag: RELATED
- URL: https://www.nature.com/articles/461015c
- Claims as summarised: national ciprofloxacin restriction, Israel; E. coli urinary
  quinolone non-susceptibility mean 12% to 9%; "average decrease in resistance of 1.16%
  ... for each decrease of 1000 DDDs"; rebound after restriction ended. Not verified.

---

## 2. Lags between use and resistance (d, lam)

### Laffont-Lozes et al. 2023, Antimicrob Resist Infect Control 12:100 (correction 2024, 13:33)
- Tag: RELATED
- URL: https://pmc.ncbi.nlm.nih.gov/articles/PMC10496333/
- Exact claims: 28 studies; consumption "explained from 19 to 96% of AMR variation, with
  a lag time between AMC and AMR variation of 2 to 4 months"; carbapenem lag "ranged
  between 0 and 12 months"; MRSA and macrolides "lag time ranging from 1 to 5 months".
  Licence: CC BY 4.0.
- Mapping: d. At quarterly resolution 2-4 months is about one quarter.

### Monnet et al. 2004, Emerg Infect Dis 10(8):1432-1441
- Tag: RELATED
- URL: https://wwwnc.cdc.gov/eid/article/10/8/02-0694_article
- Exact claims: Aberdeen, monthly 1996-2000; macrolide lags 1 to 3 months, a rise of 10
  DDD/1,000 patient-days raised %MRSA by 2.84 after 8 months; third-generation
  cephalosporin lags 4 to 7 months, 4.99 after 12 months; fluoroquinolone lags 4 and 5
  months, 4.40 after 11 months; from the 4th month no direct macrolide effect, only
  "ever-decreasing indirect effects that would practically disappear after 8 months";
  R2 = 0.902. Annual %MRSA 0.6, 5.0, 14.9, 24.1, 31.9 (1996-2000). Licence: EID content,
  no licence statement on page.
- Mapping: per-class d (1-7 months) and a decaying response over about 8-12 months,
  which bears on lam.

### Kousovista et al. 2021, Pathogens 10(4):480
- Tag: RELATED
- URL: https://pmc.ncbi.nlm.nih.gov/articles/PMC8071258/
- Exact claims: A. baumannii, Athens tertiary hospital, monthly 2014-2017; meropenem lag
  2 months, coefficient 0.130 (SE 0.057); cefepime lag 1 month, 0.865 (0.395);
  ciprofloxacin lag 1 month, 0.733 (0.081), per 1 DDD/100 patient-days; outcome is
  monthly detection count, not a percentage. Source inconsistencies (cefepime 0.865 vs
  0.856; 1 vs 2 month lag). Licence: CC BY 4.0. Data "contained within the article".

### Poku et al. 2023, JAC-Antimicrob Resist (search-summary only)
- Tag: RELATED
- URL: https://eprints.whiterose.ac.uk/195279/7/dlad001.pdf
- Claim as summarised: resistance "tends to occur over 0 to 6 months following exposure
  within European hospitals". PDF text not extractable here. Not verified.

---

## 4. Variability of resistance trajectories (sigma)

### ECDC EARS-Net and Surveillance Atlas
- Tag: RELATED
- URLs: https://atlas.ecdc.europa.eu/public/disclaimer.htm ;
  https://www.ecdc.europa.eu/en/publications-data/antimicrobial-resistance-eueea-ears-net-annual-epidemiological-report-2024
- Exact claims: Atlas terms, "downloading and reproduction of published ... ECDC data ...
  are authorised provided appropriate acknowledgement is given to ECDC as the source";
  TESSy extracts not to be redistributed without written consent. Per-country annual
  percentages with confidence intervals are in the Atlas; no trajectory numbers were
  retrieved in this pass. Resolution annual, invasive isolates only.
- Mapping: country-year series could bound year-to-year spread; annual, not quarterly.

### Replicate spread in evolution experiments
- See Maltas and Wood 2019 (4 replicates per drug, drug-dependent variability), Nichol et
  al. 2019 (60 replicates), Lazar et al. 2013 ("very similar" patterns across replicates).
  These bear on matrix uncertainty, not on quarterly drift sigma.
