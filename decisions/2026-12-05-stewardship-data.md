# Decisions, 2026-12-05: stewardship data pull

Brief: pull open data specific to antibiotic stewardship (empiric prescribing and its resistance
outcomes, cycling/mixing/restriction interventions and their effect sizes, hospital antibiograms,
point prevalence surveys of hospital antibiotic use) into data/stewardship/, and turn each
aggregate into an OC-MDP instance proposal under data/stewardship/instances/. National
consumption-resistance panels (data/calibration/) and evolution-experiment cross-resistance
matrices (data/instances/) belong to sibling pulls and are not repeated here.

## Access outcomes, in the order the brief listed the targets

1. **AMR-UTI (PhysioNet).** Credentialed access: PhysioNet Credentialed Health Data License 1.5.0
   plus a data use agreement and credentialing. Not pulled; route recorded in
   data/stewardship/amr-uti/README.md. The paper's author manuscript (PMC9527766) is open and
   its Table 1 (per-drug resistance prevalence, prior resistance, empiric prescription per
   cohort) is parsed as "reported by" into data/stewardship/stewardship-effects-reported/.
2. **DRIAMS (Dryad, CC0).** Dryad's API download needs a bearer token and its browser
   download endpoint returned HTTP 403 to a scripted client (plain curl and a client identifying
   itself as a research pull). Spoofing a browser or replaying session cookies was not done.
   Not pulled; route recorded in data/stewardship/driams/README.md. The AST label tables can
   be fetched by hand (DRIAMS_B.tar.gz is 3.69 GB) and no script pretends to have read them.
3. **Cycling versus mixing.** The 2018 Lancet Infect Dis report is closed (abstract numbers
   kept as reported). The 2022 PLOS ONE individual-patient analysis of the same trial (CC BY
   4.0) and its appendix are open: pulled, including the appendix table of antibiotic use by
   class under each strategy. Bergstrom 2004 (PMC page) and Baur 2017 (abstract) are kept as
   reported numbers with the sentence each came from, checked mechanically against the raw text.
4. **Point prevalence surveys.** ECDC PPS 2022-2023: report PDF (Table 15, antimicrobials by
   ATC group and indication) and Annex 2 workbook (Table 6, resistance in HAI isolates by
   country) pulled. The annex's per-country distribution of J01 by class is a picture, not
   cells, so the EU/EEA-level Table 15 is the prescribing prior. Global-PPS: no open tables;
   the 2018 Lancet Glob Health paper (CC BY-NC-ND) and the 2021 JAC AWaRe paper (CC BY-NC)
   contribute reported numbers only.
5. **Open antibiograms.** Massachusetts statewide antibiogram reports 2017-2022 (public state
   documents, Word format) pulled; 2019-2022 parsed, 2017-2018 are figures only. Queensland's
   2013 open-data antibiogram returned 403 to a scripted client. WHONET's own sample data was
   not found at a stable URL; the R package example set is synthetic and was not used. NYC
   and other antibiograms exist only as PDFs or dashboards and were not pursued.
   **NCBI Pathogen Detection** (public domain) was added as the open per-isolate AST source
   the brief wanted from DRIAMS: metadata tables for E. coli, P. aeruginosa, S. aureus,
   E. faecium and Acinetobacter carry laboratory AST calls per isolate.

## Rules fixed before any value was computed

- **Isolate filter (NCBI).** host == Homo sapiens, epi_type == clinical, species prefix
  match. R and NS count as resistant; S, I and DD as not resistant; ND is not a test. Drugs
  need at least 100 kept isolates tested and an entry in the ATC map. Reason: the model's
  "resistance" is treatment failure of the chosen drug, so intermediate calls (increased
  exposure under current breakpoints) are not failures.
- **Co-resistance matrix C (drugs x mechanisms).** Mechanisms are the ATC fourth-level groups
  of the panel (the ECDC report's groups, cephalosporins by generation, quinolones by
  generation). C[a, j] = 1 when drug a is in group j; otherwise the pooled conditional
  resistance P(R_a | R_b, b in j) = sum_b n(R_a and R_b) / sum_b n(R_b) over isolates tested
  for both, with the denominator at least 30, else the cell is unmeasured and set to 0 and
  listed. Reason: ocmdp.core.selection.failure_probability reads C[a, j] as the probability
  that drug a fails when mechanism j is present, which is exactly the conditional. Caveat
  logged with it: in clinical isolates the conditional carries the marginal resistance and
  clonal multidrug structure, not only shared mechanism; an alternative lift matrix
  (P(R_a | R_b) - P(R_a)) / (1 - P(R_a)), clipped at 0, is written beside it as
  cross_resistance_excess so the two can be compared on dev seeds.
- **r0 per mechanism.** Hospital instances: 1 - percent susceptible of the Massachusetts 2022
  antibiogram, pooled over the group's drugs weighted by the number tested; a group with no
  Massachusetts drug falls back to the NCBI prevalence and says so. AMR-UTI: the reported
  prevalence of non-susceptibility (entire cohort), mean over the group's drugs.
- **mu0 per drug.** Hospital instances: ECDC Table 15 "hospital infection" column, renormalised
  over the panel's groups and split equally within a group (no within-group prescribing data).
  AMR-UTI: the reported empiric prescription counts. SATURN: appendix table 3 under cycling
  and under mixing, renormalised over the three rotated groups; mu0 is their mean and both
  are kept as variants.
- **Panels.** NCBI drugs kept, intersected with the drugs the Massachusetts 2022 antibiogram
  reports for the same organism (so r0 and C come from the same drug list). SATURN uses the
  trial's three rotation groups as mechanisms with the panel drugs that fall in them.
- **Thresholds and cheap choices.** MIN_TESTED 100 and MIN_DENOM 30 were fixed before the
  tables were read. Equal within-group split of mu0 is a naming-level choice (no data); the
  alternative, weighting by Massachusetts n_tested, would mix a testing frequency into a
  prescribing prior and was not used.

## Caveats carried into the READMEs

- NCBI AST isolates are sequenced isolates, resistance-enriched by submission practice; their
  marginal resistance is not a hospital prevalence (hence r0 from the antibiogram, not NCBI).
- Massachusetts percent susceptible is a cumulative antibiogram (first isolate per patient per
  year, CLSI M39), inpatient and outpatient combined, 59 acute care hospitals in 2022. The
  2020 Gram-positive table in the source document has values that do not line up with the
  other years in several columns; it is kept as printed and flagged, not corrected.
- ECDC Table 15 percentages are of all antimicrobials on the PPS day including antifungals
  and antimycobacterials; the row for nitroimidazoles (P01AB) is cut off in the PDF text and
  is absent (3 of 8 values legible).
- Appendix table 3 of the SATURN analysis prints antibiotic use without a unit (the article
  says DDD); the values are copied as printed and used only as shares.

## Outcomes (after the pulls ran)

- Pulled and aggregated: ECDC PPS 2022-2023 (PDF 7.5 MB, XLSX 35.9 MB; Table 15, 41 ATC groups;
  Table 6, 434 country rows); Massachusetts antibiograms 2017-2022 (6 Word files, 5.5 MB; 1326
  rows for 2019-2022); NCBI Pathogen Detection metadata for five organisms (921 MB; 3512 E. coli,
  850 P. aeruginosa, 2184 S. aureus, 637 A. baumannii, 46 E. faecium human clinical isolates with
  AST; E. faecium keeps no drug at the 100-tested threshold); SATURN PLOS ONE 2022 article XML and
  appendix (CC BY 4.0); six abstract or article pages for reported numbers (21 quotes verified).
- Not pulled: AMR-UTI (credentialed), DRIAMS (scripted download refused), Queensland 2013
  antibiogram (403), Global-PPS tables (none open), WHONET sample data (no stable URL found).
- Rule consequences seen only after computing, left as they fell: the nitrofuran column of the
  E. coli panel is unmeasured for every other drug (27 nitrofurantoin-resistant isolates, below the
  fixed denominator of 30), so the AMR-UTI proposal's nitrofuran column is also unmeasured; the
  E. coli conditional block is high for ampicillin (marginal resistance 0.57) and the P. aeruginosa
  block is high throughout (MDR-enriched isolates), which is why the lift matrix is written beside
  the conditional one. Thresholds were not revisited.
- Source anomaly: the 2020 Gram-positive table of the Massachusetts report prints ten E. faecalis
  and E. faecium cells with more isolates tested than isolates in total; kept as printed, listed in
  the manifest, excluded by the test's consistency check and flagged in the README.
- Four proposals written to data/stewardship/instances/ (22x13 E. coli hospital panel, 11x7
  P. aeruginosa hospital panel, 4x3 AMR-UTI outpatient panel, 7x3 SATURN ICU rotation groups).
  None is preregistered; any run on them is a dev diagnostic.
- Tests: tests/test_stewardship_data.py, 50 passed with the raw files present
  (OCMDP_STEWARDSHIP_RAW_DIR pointing at the session's download directory); the raw-hash checks
  skip when the raw files are absent. .gitignore gained data/stewardship/*/raw/.
- Nothing under ocmdp/ was edited. Raw downloads stayed outside the repository tree.
