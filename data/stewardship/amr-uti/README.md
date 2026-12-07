# AMR-UTI (PhysioNet): not pulled, credentialed access

**Dataset.** "Antimicrobial Resistance in Urinary Tract Infections" v1.0.0, PhysioNet,
https://physionet.org/content/antimicrobial-resistance-uti/1.0.0/. Per-specimen susceptibility of
uncomplicated UTI isolates to nitrofurantoin, trimethoprim-sulfamethoxazole, ciprofloxacin and
levofloxacin, with prior antibiotic exposures, prior resistance and the empiric prescription given;
over 80 000 patients, two Boston hospitals, 2007-2016.

**Paper.** Kanjilal et al., A decision algorithm to promote outpatient antimicrobial stewardship for
uncomplicated urinary tract infection, Sci Transl Med 12(568):eaay5067 (2020),
doi:10.1126/scitranslmed.aay5067. Author manuscript: https://pmc.ncbi.nlm.nih.gov/articles/PMC9527766/.

**Access route (checked 2026-12-05).** The PhysioNet project page is marked "Credentialed Access"
under the PhysioNet Credentialed Health Data License 1.5.0 and a Data Use Agreement: a PhysioNet
account, completed credentialing (identity and training verification) and signature of the DUA are
required before any file is served. Nothing was downloaded; the brief stops at recording the route.

**What stands in for it.** The author manuscript's Table 1 is open and gives, per cohort, the
prevalence of non-susceptibility to each of the four drugs, prior resistance within 90 days and the
empiric prescription chosen by clinicians. It is parsed into
`../stewardship-effects-reported/amr_uti_cohort_reported.csv` and feeds the proposal
`../instances/amr-uti-outpatient-4drug.json`, whose cross-resistance block comes from NCBI
Pathogen Detection E. coli isolates (urine-dominated) rather than from AMR-UTI. The conditional
resistance given prior exposure by class, which only the per-specimen data could give, is **not
measured** here.
