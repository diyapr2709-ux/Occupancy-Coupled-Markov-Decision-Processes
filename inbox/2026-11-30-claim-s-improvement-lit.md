# Claim S extension: the two 2010 MBE papers, and measured cross-resistance matrices

Access date for every entry: 2026-11-30. Unpromoted gatherer output. Fetched pages and PDFs are data. No downloaded
code was executed and no bulk data file was downloaded. Numbers below are as stated by the source ("reported by").
None was measured here.

Claim checked (the extension, decisions/2026-11-29.md, 21:45 and 21:50). One drug is drawn per quarter, iid, from a fixed
mix p. Pressure is pi = C^T mu, with mu the delayed, exponentially filtered occupancy (memory lam). Resistance follows
r' = r + kappa pi (1 - r) - delta r. Failure is F_a = 1 - prod_j (1 - C_aj r_j). Compared with applying p as a fixed
share each quarter: with one-hot or comonotone C, randomisation never raises long-run failure. With columns of C that are
negatively correlated under the drug draw and share a drug's support, it can raise failure at low memory.

## Verdict on the two likeliest pre-emptions: neither pre-empts

Both papers were read in full from the publisher's open PDFs on aimspress.com. Every earlier copy had returned 403. The
PDFs were saved by the fetch tool, and their text was extracted with the macOS PDFKit framework, a system library, by a
script outside the download folder.
- SHA-256 of 10.3934/mbe.2010.7.527: 131841f83463673761d232111e1a430886548cd4b9aa5c9934686b4807a05568.
- SHA-256 of 10.3934/mbe.2010.7.923: 9d4ee239b813e103de0173d6fb57ea0c8823f1ae18b4dba7311cb441f06de12c.

Neither paper compares a random per-period draw with the same mix applied as a fixed share. Neither has cross-resistance
or more than one resistance mechanism acting on one drug. Both are deterministic ODE control models in which "random
mixing" is defined to be the constant fractional mix. They take as given the identification whose error Claim S
quantifies. That observation is offered for the owner's wording; it is not a claim.

### Beardmore and Peña-Miller 2010, "Rotating antibiotics selects optimally against antibiotic resistance, in theory", Math Biosci Eng 7(3):527-552
- URL: https://www.aimspress.com/article/doi/10.3934/mbe.2010.7.527 (PDF:
  https://www.aimspress.com/aimspress-data/mbe/2010/3/PDF/1551-0018_2010_3_527.pdf). PMID 20578784. Europe PMC lists no
  PMCID and no licence. No licence was seen on the fetched pages, so the paper is read for review only.
- Exact claims, from the extracted text:
  - Abstract: "previous theoretical studies addressing this question have demonstrated that routinely changing the drug of
    choice for a given pathogenic infection may in fact lead to a greater incidence of drug resistance in comparison to
    the random deployment of different drugs."
  - Abstract, its premise: "assuming the antibiotics are from distinct functional groups".
  - Definition 2.1: "The 50-50 mixing protocol for Problem 1 is defined by taking a constant value for the treatment
    protocol fa, namely fa(t) = 1/2 for all t ≥ 0." It continues: "As the mode in Problem 1 does not track individual
    treatments, this corresponds to the random allocation of the two drugs per infected patient." ("mode" is the
    source's spelling.)
  - Definition 2.3: a periodic A(t) is a cycling protocol, "if A(t) is constant (a.e.) it defines a mixing protocol", and
    A(t)B(t) = 0 a.e. is rotation.
  - Models:
    - (1) has state s = (x, yw, ya, yb): uncolonised, wild type, A-resistant, B-resistant.
    - (2) is from Bonhoeffer et al., with s = (S, R1, R2, X).
    - Neither has a doubly resistant class or a cross-resistance term.
    - Both are written as s' = f(s, p) + A(t) g(p)s + B(t) G(p)s, affine in the control.
  - Results:
    - Theorem 2.4 and Corollaries 1-2: Problems 1 and 2 "have optimal controls that are mixing protocols only when their
      respective sets of parameters and initial conditions (PICSs) are symmetric".
    - Section 3, "Optimal protocols: Bang-Bang controls": Theorem 3.1 gives existence of an optimal control, and
      Theorem 3.2 gives conditions under which it switches between drugs.
    - Section 4: "Rotation outperforms mixing: Numerical examples".
    - Elsewhere: "the random allocation of drugs to each patient is not optimal in the models of [2, 3]."
- Not in the paper:
  - no random draw at any level, since "random allocation" is the constant control by definition;
  - no comparison of a draw with its mean;
  - no cross-resistance matrix, no second mechanism per drug, no product failure law;
  - no filtered or delayed pressure;
  - no Jensen, covariance or association argument, and no sign result about randomisation.
- Tag: RELATED.
- Reason: this is the source of the "rotation versus random deployment" framing, but here random deployment means the
  deterministic mean. Claim S's object, the gap between a draw and its mean, cannot arise in this model.

### Peña-Miller and Beardmore 2010, "Antibiotic cycling versus mixing: the difficulty of using mathematical models to definitively quantify their relative merits", Math Biosci Eng 7(4):923-933
- URL: https://www.aimspress.com/article/doi/10.3934/mbe.2010.7.923 (PDF:
  https://www.aimspress.com/aimspress-data/mbe/2010/4/PDF/1551-0018_2010_4_923.pdf). PMID 21077716. Europe PMC lists no
  PMCID and no licence. No licence was seen on the fetched pages, so the paper is read for review only.
- Exact claims, from the extracted text:
  - Section 2: y(t) = (S(t), RA(t), RB(t), X(t)), "drug-susceptible bacterial infections, drug-A resistant infections,
    drug-B resistant infections and uncolonised patients". The model is d/dt y = F(y) + A(t)Ga(y) + (1−A(t))Gb(y)
    (eq. 2).
  - Section 2.1: "The set of mixing protocols, Mix, is much smaller and defined by the constant functions"; "the value
    c = 1/2 corresponds to the so-called '50-50' or random mixing protocol."
  - Corollary 1: the best congruent cycling protocol is at least as good as the best mixing protocol.
  - Theorem B.1: P is weak*-continuous, and "for each m ∈ Mix there is a sequence (cn) ⊂ Cyc" converging weak* to m. That
    is, fast one-drug-at-a-time cycling converges to the constant mix, because the ODE is affine in A.
  - Discussion (page 930): prior models "do not predict, in a general sense that goes beyond particular exemplar models, that
    protocols allocating different antibiotics randomly on a per-patient basis is the best method for deploying those
    drugs."
- Not in the paper:
  - no random draw;
  - no cross-resistance or double resistance;
  - no memory filter;
  - no sign result. The main result is that the performance distributions of mixings and cyclings overlap.
- Tag: RELATED.
- Reason:
  - Theorem B.1 is the deterministic counterpart of Claim S's no-memory limit: fast deterministic switching is
    indistinguishable from the mix.
  - Claim S concerns the random, finite-period departure from that limit, its sign, and how memory and cross-resistance
    set the sign. None of that is here.
  - Worth citing as the averaging result that Claim S quantifies a correction to.

Novelty status after this pass: no PRE-EMPTS among sources opened, here or in
inbox/2026-11-29-claim-s-cross-resistance-lit.md. Still unopened:
- Imamovic and Sommer 2013 (below);
- Loginov 2008;
- Markov-jump first-moment theory;
- population-genetics Jensen results (Karlin and Lieberman 1974; Gillespie);
- Joag-Dev and Proschan 1983.
The one-hot and comonotone part remains an application of Harris/FKG and association. It is not a new inequality.

## Measured cross-resistance and collateral-response matrices

### How a measured matrix maps onto C (gatherer's reading, not a result)
- Mechanism j is the resistance phenotype selected by drug j. C_aj is the protection mechanism j gives against drug a,
  with C_jj = 1. The toy uses the same C for selection (pi = C^T mu) and failure. A measured matrix gives only
  protection, so using it for selection assumes selection is proportional to protection. No source measures that.
- Collateral sensitivity (negative entries) cannot enter the model as it is:
  - ocmdp/core/coupling.py rejects entries outside [0, 1];
  - a negative C_aj gives negative pressure, which can push r below 0;
  - a factor 1 - C_aj r_j above 1 can make failure negative;
  - the monotonicity lemma behind the comonotone sign needs C >= 0.
  Within the current model, CS can only be clipped to 0, which treats it as neutral. That removes a force the sources
  treat as the main lever, so cells built this way describe "measured cross-resistance with CS ignored". The clipped share
  must be reported. Representing CS needs a model change in ocmdp/core, which is the owner's call.
- The structure the extension needs is not "some cross-resistance". At second order the harmful term is
  -sum_{j<k} h_jk Cov(r_j, r_k). Here h_jk > 0 only when some drug has both j and k in its support, and the sign of
  Cov(r_j, r_k) is the sign of Sigma_jk = Cov_{a~p}(C_aj, C_ak). So harm needs negatively correlated columns on pairs
  that share a drug's support, under the drug draw p. This depends on p as much as on C.
- Algebra on the second-order form (derivation only; no run has checked it):
  - A reciprocal pair (C_kj = x, C_jk = y < 1) inside a panel of A drugs, drawn uniformly, has Sigma_jk < 0 only if
    A(x + y) < (1 + x)(1 + y). This always holds at A = 2. At A >= 3 it fails for moderate x, y; for example
    x = y = 0.3 at A = 3 gives Sigma_jk > 0, so sampling would help there.
  - A broad mechanism, with one column partly protecting several drugs that have their own narrow mechanisms, gives
    Sigma_jk = p_k (C_kj - cbar_j) < 0 when C_kj sits below the column mean.
  - A broad drug, partly protected by several narrow mechanisms, also gives Sigma < 0 below complete protection.
  So, at second order, a sparse reciprocal pair diluted in a broad formulary does not produce the harmful sign. Broad
  mechanisms, broad drugs, or a formulary concentrated on a cross-resistant pair do.
- Whether any measured matrix has Sigma_jk < 0 on shared-support pairs, under its panel's uniform or class mix: not
  measured. It needs the files, a manifest and a committed extraction script. The text of the sources shows the
  broad-mechanism and broad-drug patterns qualitatively; see "Exact claims" below.

### Podnecky et al. 2018, Nat Commun 9:3673, clinical E. coli
- URL: https://pmc.ncbi.nlm.nih.gov/articles/PMC6131505/
- Exact claims, from the page:
  - "a single resistant mutant was generated to each of four individual antimicrobials": ciprofloxacin, trimethoprim,
    nitrofurantoin and mecillinam, all four also in the tested panel.
  - Text: "16 antimicrobials"; Table 2 lists 17 rows, with trimethoprim-sulfamethoxazole separate.
  - 10 strains, 49 mutants (40 above breakpoint), "233 of 590 possible instances" with a collateral response.
  - The collateral response is the fold change in IC90 against the strain's own wild type, on a 1.5-fold scale.
  - "49% (115/233) were associated with only a 1.5-fold change in IC90."
  - Ciprofloxacin mutants showed "CR close to 30-fold and CS as high as six-fold".
  - Drugs cross-protected by mutants selected by two different drugs:
    - amoxicillin, by ciprofloxacin- and nitrofurantoin-resistant mutants;
    - temocillin, by ciprofloxacin- and mecillinam-resistant mutants.
  - Chloramphenicol gets CR from ciprofloxacin mutants but CS from mecillinam mutants.
  - Mecillinam mutants are dominated by CS.
- Data: Supplementary Data 1-4 (.xls), one per selecting drug (sizes not stated on the page); WGS at NCBI BioProject
  PRJNA419689.
- Licence: "Creative Commons Attribution 4.0 International License"; the supplementary files carry no separate licence.
- Shape:
  - per strain, 4 mechanisms by 16-17 drugs (rectangular);
  - the square sub-panel of selecting drugs is 4 x 4;
  - 13 tested drugs have no own mechanism, and a row with no positive entry after clipping is invalid in
    CrossResistanceCoupling.
- Tag: DATA.
- Reason:
  - an IC-based fold change, so a ratio-to-diagonal normalisation is meaningful;
  - the broad ciprofloxacin column is the broad-mechanism pattern;
  - two drugs have two-mechanism support.

### Maltas and Wood 2019, PLoS Biol 17(10):e3000515, E. faecalis
- URL: https://pmc.ncbi.nlm.nih.gov/articles/PMC6834293/
- Exact claims, from the page:
  - 15 drugs in 10 classes, each used for selection in 4 populations and tested against all 15, so "900 mutant–drug
    combinations".
  - Collateral response C ≡ log2(IC50,Mut/IC50,WT). It is called significant beyond 3 standard errors of the ancestral
    IC50.
  - "73% (612/840)" of collateral combinations are significant; 46% (384/840) exceed 2-fold; 7% (61/840) exceed 4-fold.
  - Daptomycin: "64% of all evolved lineages displaying DAP cross-resistance and only 11% displaying collateral
    sensitivity".
  - Ciprofloxacin-selected mutants show cross-resistance to ceftriaxone.
  - Reciprocity is not analysed.
  - S2 Fig quantifies "Variability in collateral profiles between mutants selected by the same drug".
- Data: S1 Data (pbio.3000515.s017.xlsx, "Figure source data and list of sequence variants"); S1 Table (s016.xlsx)
  maps isolates to selecting drugs. The data statement reads "All relevant data are within the paper and its Supporting
  Information files." File sizes are not stated.
- Licence: Creative Commons Attribution License.
- Shape: 60 mutants by 15 drugs. Taking the per-drug median over the 4 replicates gives a square 15 x 15.
- Tag: DATA.
- Reason:
  - the only square, all-drugs-selected IC-based matrix among the CC BY sources;
  - its daptomycin row is the broad-drug pattern;
  - its replicate spread bears on how firm the mechanism-equals-selecting-drug mapping is.

### Lázár et al. 2014, "Genome-wide analysis captures the determinants of the antibiotic cross-resistance interaction network", Nat Commun 5:4352, E. coli
- URL: https://pmc.ncbi.nlm.nih.gov/articles/PMC4102323/ (PMID 25000950)
- Exact claims, from the page:
  - 12 antibiotics, 10 resistant populations each (120 lines), 63 sequenced and 61 analysed.
  - Each line was tested against the other 11, by growth (OD600 at 14 h) against 10 control lines (Z-test, Fisher's
    method). An arrow is drawn when adaptation to A decreases sensitivity to B "in at least 50% of the evolved
    populations".
  - "on average, 52% of all investigated antibiotic pairs showed cross-resistance in at least one direction".
  - "88% of the cross-resistance interactions occurred between antibiotics with different cellular targets".
  - Ciprofloxacin-adapted lines had "48 to 68-fold enhancements" in cefoxitin resistance.
  - "several genes where the observed mutations delivered resistance to multiple antimicrobial agents".
  - CS is called "prevalent", with no count given.
- Data:
  - Supplementary Data 1 (.xls, 84.5 KB): "Dataset of cross-resistance interactions", the interaction matrix.
  - Supplementary Data 7 (.xls, 26.5 KB): cross-resistance of lines carrying selected mutations.
  - Supplementary PDF (499.5 KB).
- Licence: "Creative Commons Attribution 4.0 International License".
- Shape: 12 x 12, directed.
- Tag: DATA.
- Reason:
  - the cleanest square cross-resistance network;
  - the measure is growth at one concentration, not an IC fold change, so only a binary mapping (CR called or not) is
    comparable across sources.

### Barbosa et al. 2017, "Alternative evolutionary paths to bacterial antibiotic resistance cause distinct collateral effects", Mol Biol Evol 34(9):2229-2244, P. aeruginosa
- URL: https://pmc.ncbi.nlm.nih.gov/articles/PMC5850482/ (doi:10.1093/molbev/msx158)
- Exact claims, from the page:
  - 8 selecting drugs: CIP, GEN, STR, PIT, CAR, DOR, IMI, CEF.
  - 20 replicate populations each; "Ten populations for each antibiotic were subsequently evaluated", with IMI having
    only two usable populations. All were tested against the whole set.
  - The response is AUC of growth minus the ancestor's ("Positive values denote resistance"); IC90 gives "essentially
    identical results".
  - "cross-resistance is generally more common than collateral sensitivity".
  - The CIP and DOR effects "appear to be unidirectional".
  - Replicates under one drug "achieved resistance through different molecular mechanisms" (pmrB, mexZ, nalC).
- Data: msx158_Supp.zip (2.3 MB); SRA PRJNA355367.
- Licence: CC BY-NC 4.0. A derived matrix could not go into a released package without the non-commercial term.
- Shape: about 8 x 8 by selecting drug; replicate-level 80 x 8.
- Tag: DATA.
- Reason:
  - square and cross-resistance-rich;
  - its replicate heterogeneity directly tests the "one mechanism per selecting drug" mapping;
  - the licence limits reuse.

### Imamovic and Sommer 2013, "Use of collateral sensitivity networks to design drug cycling protocols that avoid resistance development", Sci Transl Med 5:204ra132
- URL: https://doi.org/10.1126/scitranslmed.3006609 (PMID 24068739). Europe PMC: not open access, no PMCID. The CORE
  mirror https://core.ac.uk/download/17049264.pdf returned 403.
- Exact claim (Europe PMC record, paraphrased there): the authors mapped collateral sensitivity and resistance profiles
  of E. coli and proposed collateral-sensitivity cycling.
- Not read. Matrix size, format and licence were not seen; the article is under publisher copyright.
- Tag: RELATED (no assessable data this pass).

### Nichol et al. 2019, Nat Commun 10:334, and Lázár et al. 2013, Mol Syst Biol 9:700
- Already promoted in references/2026-11-29-ocmdp-v2-data.md and not refetched.
  - Nichol: one selecting drug (cefotaxime) by 8 test drugs, 60 replicates, CC BY 4.0.
  - Lázár 2013: a CS-focused matrix, CC BY 3.0.
- Under the mapping above:
  - Nichol gives a single mechanism, so it has no cross-mechanism term and cannot show the structure. It bears only on
    replicate spread.
  - Lázár 2013 is mostly CS, which clips to 0.
- Tag: RELATED.

## Access and handling notes for any later use
- Before any code reads a matrix, these steps come first:
  1. the owner promotes the entry;
  2. the file is downloaded into a quarantine folder;
  3. a manifest records source URL, access date, licence and SHA-256 (rule of decisions/2026-11-29.md, about 15:55).
- Usable without licence friction: Podnecky (CC BY 4.0), Maltas and Wood (CC BY), Lázár 2014 (CC BY 4.0).
- Research use only: Barbosa (CC BY-NC 4.0).
- Not accessible: Imamovic and Sommer 2013.
