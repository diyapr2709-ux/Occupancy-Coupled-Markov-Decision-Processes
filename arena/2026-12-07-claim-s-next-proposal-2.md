Arena proposal 2 for arena/2026-12-07-claim-s-next-criteria.md. Filed verbatim from the proposer's report; the only
change is that absolute repository paths are written relative to the repository root.

# Proposal: certify the exact gap's sign change in memory on pre-fixed instances, with no seeds and no Monte Carlo

## 1. The step

**Build** `experiments/claim_s_certify.py` and `tests/test_claim_s_certify.py`. Nothing goes under ocmdp/, and the two pinned scripts are left alone. The script computes the exact long-run gap G(lam) of the mean-field model on small drug panels, with a proved error bound, by enumerating draw histories:

- Draws older than n quarters are replaced by their mean, so mu holds cbar. For each of the A^n histories, the script runs the code's update order (`resistance_step` from ocmdp/core/selection.py, `pi = mu @ C`). It then sums p-weighted `sum_a p_a F_a(r_0)` and subtracts the deterministic mixed value `sum_a p_a F_a(r*)`.
- The run is breadth-first (the state array doubles each quarter), so the cost is about 2·A^n state updates.
- **Tail bound.** Lemma 2.1 of the proof note already gives the pathwise contraction. The addendum writes out the truncation bound from it: |Δpi| <= lam^k · max|X - cbar|, |Δr| <= (1 - delta)|Δr| + kappa|Δpi|, and F_a is Lipschitz with constant sum_j C_aj. Add an a-priori floating-point bound, or rerun the final sums in mpmath interval arithmetic. Each output is an interval [G_n - B_n, G_n + B_n] that contains G with certainty. It is not a confidence interval.
- **Test.** A consistency test against `MeanFieldModel.simulate` on fixed paths, plus agreement with Theorem 8.2's exact lam = 0 formula.

**Three modes, following claim_s_fresh's protocol:**
- `predict` writes, hashes and timestamps the instance grid, the G2 roots, the evaluation points, n, and each point's resolution ratio |G2| / B_n.
- `certify` refuses unless the hashes match.
- `score` applies the rules in section 3.

**Drafted for the owner:**
- pending/2026-12-07-claim-s-certified-signs.md: the tail-bound lemma, the rules, and the candidate 14.2 wording from section 4.
- A dated cell file experiments/cells/2026-12-07-claim-s-certify-cells.json.

**Run on dev:** no seeds exist in this computation, so the tier is moot. The only run before the owner commits is the seen-instance feasibility check in section 7.

## 2. Closest prior work, and what Claim S adds

- **Beardmore and Peña-Miller 2010, MBE 7(3):527-552.** https://www.aimspress.com/article/doi/10.3934/mbe.2010.7.527, as quoted in inbox/2026-11-30-claim-s-improvement-lit.md (accessed 2026-11-30, not re-fetched). The sentence relied on: "The 50-50 mixing protocol for Problem 1 is defined by taking a constant value for the treatment protocol fa, namely fa(t) = 1/2 for all t ≥ 0." So random allocation equals the mean by definition, and there is no gap to study.
- **Peña-Miller and Beardmore 2010, MBE 7(4):923-933.** https://www.aimspress.com/article/doi/10.3934/mbe.2010.7.923, same inbox file. The sentence relied on: "the value c = 1/2 corresponds to the so-called '50-50' or random mixing protocol." Its Theorem B.1 shows fast deterministic cycling converging weak* to the mix.
- **Bergstrom, Lo and Lipsitch 2004, PNAS 101:13285.** https://www.pnas.org/doi/full/10.1073/pnas.0402298101 (search snippet accessed 2026-12-07; the full text is quoted in inbox/2026-12-07-cycling-results-named-papers.md section 6). The sentence relied on: "Alternative drug-use strategies such as mixing, in which each treated patient receives one of several drug classes used simultaneously in the hospital, are predicted to be more effective." Their mixing is a deterministic population share. There is no draw per period and no gap between a draw and its mean.
- **Newer, and closest in framing: Uecker and Bonhoeffer, Math Biosci 2017/2018, doi 10.1016/j.mbs.2017.09.002 (preprint 10.1101/081067).** Europe PMC abstract, accessed 2026-12-07: "The second model, in contrast, takes the drug use of individual patients into account." and "The alternative model can indeed lead to different predictions than the standard model." The abstract does not say whether randomness is drawn per patient or per period. The full text returned 403 and was not read.
- **Also recorded:** Xu 2015, arXiv 1506.02342 (inbox 2026-11-29). In a continuous-time, white-noise SIS model it reports the opposite sign. No 2024-2026 source found in this pass compares random per-period assignment with fixed mixing; two extended searches on 2026-12-07 returned only sequential-therapy work.

**What Claim S adds, each with the check that would show the addition false:**

- **(a) The object itself:** the exact long-run gap between an iid per-quarter draw and its mean, with the proved signs of 14.2.
  - Falsified if Uecker and Bonhoeffer's individual-based model draws per period and computes the sign of a draw-versus-mean gap.
  - Check: read its methods section, through a library copy, since the fetch got 403.
- **(b) New in this step:** for named two-drug instances, a certified change of sign of the exact gap as memory lam varies, plus a certified bracket for the exact root. Today 14.3 forbids both.
  - Falsified by the certify outcome in section 3 (an H1 fail).
  - Or by a random-coefficient AR(1) / perpetuity result (Kesten, Vervaat, Brandt) that already gives the sign of E[1 - prod(1 - C r)] under coloured input. Check: open Vervaat 1979 and Brandt 1986.
- **(c) New in this step:** strict positivity at lam = 0, in exact rational arithmetic through Proposition 8.4's finite closure, on a named M = 3 instance with a drug carrying all three mechanisms and outside Proposition 8.6's condition. By Corollary 8.3's continuity this carries to some [0, lam_0).
  - Falsified if the rational computation returns a value <= 0.
  - Or if the instance turns out to satisfy Proposition 8.6's condition, in which case only strictness is new.

## 3. The test inside the step

**Objects.**
- 2 x 2 two_drug(rho) cells: rho in {0.3, 0.6, 0.85}, p in {(1/2, 1/2), (0.65, 0.35)}, one fast-relaxing rate pair (delta >= 0.55, kappa chosen so P2 holds).
- One M = 3 instance with a three-mechanism drug.
- Every value is fixed in the cell file before anything is computed. Under the session's distance-freshness lesson, each rate must differ from the seen sets (decisions/2026-12-07-claim-s.md, "Seen cells") by at least 0.05 absolute. Nothing is chosen afterwards.
- Evaluation points per two-drug cell: 0.5·lam_c, lam_c and 2·lam_c, where lam_c is G2's root from proof note 9.5's closed form.

**Hypotheses.**
- **H1, existence; low risk, upgrades the status of a known claim.** Certified G(0.5·lam_c) > 0 and G(2·lam_c) < 0.
- **H2, root side; new risk, never tested.** Certified G(lam_c) < 0, meaning the exact root lies below G2's root.
  - Motivation: Proposition 9.3(iii) proves G - G2 <= 0 at lam = 0 for M = 2. Nothing is known at lam > 0.
  - The dev Monte Carlo localised the root only to a factor-4 window (reviewer's P3), so it says nothing here.
- **H3.** Exact-rational G > 0 for the M = 3 instance at lam = 0. If G2 > 0 there, the same certificate is also run at one lam > 0 point fixed beforehand.

**Rules, per cell.**
- A point is resolved when its certified interval excludes 0.
- H1 passes when both of its points resolve with the predicted signs. It fails when either resolves with the opposite sign, and is inconclusive otherwise.
- H2 passes, fails or is inconclusive at the root point in the same way.
- Family verdicts:
  - H1 passes if every resolved cell passes and at least 4 of 6 resolve.
  - H1 fails if any cell fails.
  - H2 is reported cell by cell, with no pooling.
- Unresolved cells are never counted as support.

**Power argument.** The computation is deterministic, so the analogue of power is resolution. In predict mode, n is set so that |G2| / B_n >= 20 at the H1 points. A cell where no feasible n (A^n up to 2^24) reaches that ratio is labelled underpowered and dropped before certify runs. H2 has no power guarantee, because G2 = 0 at its point. An inconclusive H2 is declared beforehand to carry no information.

**Outcomes that would fail it.**
- For H1: G keeps one sign over [0.5, 2]·lam_c on a certified cell.
- For H2: G(lam_c) > 0, meaning the second-order form understates the exact gap at its root.

**New risk beyond what has been seen.**
- H2 and H3 are untested claims whose outcome nobody has seen.
- H1's risk is low: a similar pattern was already seen on dev. Its value is that the status moves from dev evidence to a certified statement.
- Because no seeds exist, there is no foregone test-seed replication.

## 4. Licensed sentences, checked against 14.2 and 14.3

**H1 pass:** "On the named two-drug instances, with the stated rates, the exact long-run gap is positive at lam = x and negative at lam = y. This rests on a computer-assisted bound, so on these instances the sign of the gap depends on occupancy memory."
- This changes two 14.3 items, "memory sets the sign" and "any threshold in lam for the exact gap", but only into an instance-limited 14.2 item.
- The general forms stay in 14.3.
- "Verified" stays banned; the wording is "computer-assisted bound".

**H1 fail:** "On instance X, the exact gap does not change sign between half and twice the second-order root, so the second-order root does not locate the sign change there." This contradicts the dev reading and must be reported as such.

**H2:** "the exact sign change lies below / above the second-order root on these instances".

**H3 pass:** strict positivity for one named M = 3 instance. This narrows 14.3's "strict positivity for M >= 3" to an instance-level exception; the general item stays.

**Untouched:** none of these licenses anything about measured C, closed loop, the 40-quarter magnitude, agents or Claim B.

## 5. Plan and CPU cost

Steps 1-4 need no owner act. Step 6 is the owner's.

1. Write the tail-bound lemma in the pending addendum (no CPU). Then run the theory-checker on it.
2. Build the script and tests, including the simulate cross-check and the lam = 0 agreement with Theorem 8.2 and Proposition 8.4 (seconds).
3. Run the feasibility check of section 7 on a seen instance (about 1 CPU-minute).
4. Run `predict` on the fresh grid and hash it (seconds). Stop here.
5. **Owner:** commit the cell file, the script and the predictions.
6. **After the commit:** run `certify` from a clean worktree, as on 2026-12-07 (under 10 CPU-minutes in total: about 2^24 states for each of roughly 20 points), then `score`. Then run the run-auditor and the adversarial reviewer.
7. **Owner:** any 14.2 wording, any report text, and the commit.

No test-tier preregistration is needed, since nothing seeded exists. If the owner wants one anyway, it is a draft under pending/.

## 6. Known defects (criterion 6)

- **No measured matrices are used.** So there is no source-to-C mapping and no collateral-sensitivity clipping. C >= 0 holds by construction.
- **Selection proportional to protection** is model premise P6/1.1 here: the same C drives pi = C^T mu and F. It is a premise, not a data assumption, and it is stated.
- **The pushforward normalisation defect** (decisions/2026-12-06.md) does not reach this step. It sits in OC-SAC's row-normalised entropy space. The mean-field pressure is the unnormalised `mu @ C` (proof note 1.2).
- **R-28 not checked:** I did not read R-26 or R-28 in the remediation tracker beyond that decisions entry.
- **Family E is deferred, not rejected.** 14.3 bans measured-matrix statements, the mapping is unvalidated, and clipping removes the main lever. It is the natural successor, using the same exact lam = 0 closure.

## 7. The cheapest check that would falsify the central bet

The central bet is that the certification can resolve signs at the magnitudes that matter. The check takes about 1 CPU-minute:

- Use the seen fast-relaxing instance of cells D01 to D06 (kappa 0.25, delta 0.72).
- Compute B_n at n = 22 against |G2| at that instance's lam values in runs/sampling/claim_s_fresh_predictions_20261206_151904_43428.json.
- Check that the enumerated G lies inside the dev Monte Carlo intervals in runs/sampling/claim_s_fresh_20261207_010400_28742.json.

If the ratio is below 20, or G falls outside those intervals, the approach or the code is wrong. This instance is seen, so the result counts only as a feasibility check and never as evidence.

## 8. Strongest objection, and whether it is fatal

**The objection.** These are existence statements on a fast-relaxing corner chosen by the designer, and the rates (delta >= 0.55 per quarter) are not clinically plausible. H1 mostly re-certifies a pattern already seen on dev. The general theorem (a lam threshold for G, the remainder G - G2) stays unproved.

**Not fatal:**
- A single certified instance is enough to turn "memory sets the sign" from unstatable into a true, instance-limited statement.
- The grid is fixed before computing, so this is not a search for a passing instance.
- H2 and H3 carry real, unseen risk.

**What must be said in the write-up:**
- the regime restriction;
- that floating-point rigour depends on the stated rounding bound or the interval pass;
- that the closest framing paper (Uecker and Bonhoeffer) has not been read in full.

## Sources
- [Uecker and Bonhoeffer, Math Biosci (Europe PMC record)](https://www.ebi.ac.uk/europepmc/webservices/rest/search?query=DOI:10.1016/j.mbs.2017.09.002&resultType=core&format=json)
- [MaRDI record of the same paper](https://portal.mardi4nfdi.de/wiki/Publication:680437)
- [bioRxiv 081067 (403)](https://www.biorxiv.org/content/10.1101/081067.full.pdf)
- [Bergstrom, Lo and Lipsitch 2004, PNAS](https://www.pnas.org/doi/full/10.1073/pnas.0402298101)
- [MBE 2010 7(3)](https://www.aimspress.com/article/doi/10.3934/mbe.2010.7.527)
- [MBE 2010 7(4)](https://www.aimspress.com/article/doi/10.3934/mbe.2010.7.923)
- [Abel zur Wiesch et al. 2014, PLoS Pathog](https://journals.plos.org/plospathogens/article?id=10.1371%2Fjournal.ppat.1004225)
- [Beardmore et al. 2017, Mol Biol Evol (ResearchGate)](https://www.researchgate.net/publication/312521843_Antibiotic_Cycling_and_Antibiotic_Mixing_Which_One_Best_Mitigates_Antibiotic_Resistance)
- [Kouyos et al. 2011](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC3048378/)
- [Sequential-therapy preprint 2025](https://www.biorxiv.org/content/10.1101/2025.02.16.638553v1.full)

Files read: arena/2026-12-07-claim-s-next-criteria.md, decisions/2026-12-07-claim-s.md, pending/2026-11-30-claim-s-proof-note.md, inbox/2026-11-30-claim-s-improvement-lit.md, decisions/2026-12-06.md.
