Arena proposal 1 for arena/2026-12-07-claim-s-next-criteria.md. Filed verbatim from the proposer's report; the only
change is that absolute repository paths are written relative to the repository root.

# Proposal: prove the large-memory (lam -> 1) limit of the exact gap, so that the sign change in lam becomes a theorem for a stated class, and test that limit on dev seeds with fresh instances

## 1. The step

**What is built.** Two new files. Neither edits a committed file.

- **A new dated note, pending/2026-12-07-claim-s-adiabatic-note.md.** The committed proof note is not touched. The note states and proves the following.
  - **Theorem A (the adiabatic limit).** Hold C, p, kappa, delta and d fixed under P1-P6, with lam -> 1. Then
    G(lam) = (1-lam)/(2(1+lam)) · Q + O((1-lam)^{3/2}).
  - **Definition of Q.** Q = Σ_jk Sigma_jk ∂²Φ/∂pi_j∂pi_k at pi = cbar. Here Φ(pi) = Σ_a p_a F_a(r*(pi)) and Sigma = C^T(diag p − pp^T)C, as defined in the proof note.
  - **Q written out.**
    Q = Σ_j Sigma_jj r*_j''(cbar_j) Σ_a p_a C_aj Π_{l≠j} s_al − Σ_{j≠k} Sigma_jk r*_j' r*_k' Σ_a p_a C_aj C_ak Π_{l≠j,k} s_al.
    The first term is never positive, because r* is concave. The second is positive exactly when Sigma_jk < 0 on pairs that share a drug's support.
  - **Proof route.**
    - Pressure is the slow variable: Var(eta) = (1-lam)/(1+lam) Sigma, and its per-quarter increments are O(1-lam).
    - r relaxes towards r*(pi) at a fixed rate a_m < 1.
    - Since f(r*(x), x) = r*(x), the lag e = r − r*(pi) has mean of order o(1-lam). Cov(eta, e) is O((1-lam)^2).
    - A Taylor expansion of Φ at cbar then carries a third-moment remainder of O((1-lam)^{3/2}).
  - **Corollary B (a sign change exists).** Take M = 2 with h_12 > 0, kappa_1 kappa_2 > 0, Sigma_12 < 0 and Q < 0. Then:
    - G > 0 on some interval [0, lam_0), by Theorem 8.2 and Corollary 8.3;
    - G < 0 on some interval (lam_1, 1), by Theorem A;
    - by the continuity in Corollary 8.3, the exact gap changes sign at least once in (lam_0, lam_1).
  - **My derivation for the symmetric case, which is to be checked.** two_drug(rho) with rho in (0,1), p = (1/2, 1/2) and equal rates appears to give Q < 0 for every such instance under P2. If that holds, the whole family has a proved sign change.
  - **Corollary C (M ≥ 3, instance by instance).** The lam = 0 moment closure (Proposition 8.4) is evaluated in exact rational arithmetic and Q is evaluated as a closed form. Together these certify a sign change on named M ≥ 3 instances. That includes one where some drug carries three mechanisms, which the 2026-12-07 review asked for.
- **A new script, experiments/claim_s_adiabatic.py, with tests/test_claim_s_adiabatic.py.** It imports ocmdp.theory.mean_field read-only and leaves the two pinned scripts alone. It has three modes:
  - `predict`. It computes Q and the exact rational G_0 per instance. It generates instances from a declared distribution with a hashed generator seed (written down before generation, in the spirit of the 2004 PNAS paper's 100 random parameter sets). It checks freshness **by distance** against every seen rate set, including those of claim_s_fresh_2*. It hashes the predictions file into runs/sampling/.
  - `census`. A deterministic count over the declared sample, uses no seeds. Each instance is classified as one of:
    - proved sign change (G_0 > 0, Q < 0);
    - ends agree positive (G_0 > 0, Q > 0);
    - ends agree non-positive.
    Each fraction is reported with a Clopper-Pearson interval.
  - `simulate`. The dev scaling test in section 3.
  - The tests check Q against a finite-difference Hessian of Φ, and the rational closure against the committed exact_gap_lam0 at M = 2.

**What is run on dev seeds.** Only the scaling test in section 3.

**What is drafted for the owner.** pending/2026-12-07-claim-s-adiabatic-prereg-draft.yaml. It is a test-tier version of the scaling test on a **second, separately hashed instance block** that is not generated until the owner freezes the draft.

## 2. Closest prior work and what this adds

**Sources:**
- Bergstrom, Lo and Lipsitch 2004, PNAS 101(36):13285, https://pmc.ncbi.nlm.nih.gov/articles/PMC516561/, accessed 2026-12-07.
  - Mixing "randomly assigns drug 1 to half of the treated patients and assigns drug 2 to the other treated patients".
  - "the models here treat bacterial transmission within the hospital as a deterministic process."
  - So random assignment is per patient inside a deterministic ODE, which makes it the fixed share. There is no per-period draw.
- Beardmore and Peña-Miller 2010, MBE 7(3):527-552, https://www.aimspress.com/article/doi/10.3934/mbe.2010.7.527. Accessed 2026-11-30, as quoted in inbox/2026-11-30-claim-s-improvement-lit.md; I did not refetch it today. Definition 2.1: "The 50-50 mixing protocol ... fa(t) = 1/2 for all t ≥ 0 ... this corresponds to the random allocation of the two drugs per infected patient."
- Peña-Miller and Beardmore 2010, MBE 7(4):923-933, https://www.aimspress.com/article/doi/10.3934/mbe.2010.7.923, accessed 2026-11-30 (same inbox file).
  - Section 2.1: "the value c = 1/2 corresponds to the so-called '50-50' or random mixing protocol."
  - Theorem B.1: fast cycling converges weak* to the constant mix.
- Beardmore, Peña-Miller, Gori and Iredell 2017, Mol Biol Evol, https://pmc.ncbi.nlm.nih.gov/articles/PMC5400377/, accessed 2026-12-07. This is the closest framing.
  - "A mixing protocol, amix(t), is a stochastically fluctuating, knowledge-free strategy that can fluctuate in time"
  - "we assume no AB cross resistance and no AB-combination treatments are given."
  - The fetched text compares no fluctuating protocol with its constant bias.
- Uecker and Bonhoeffer 2021, J R Soc Interface, https://pmc.ncbi.nlm.nih.gov/articles/PMC8385374/, accessed 2026-12-07.
  - "Note that these fractions are identical for all compartments and constant in time (except for drug cycling)."
  - The earlier paper by the same authors (Math Biosci 2017; bioRxiv 10.1101/081067, which returned 403) is known to me only from a search snippet: "we set up an alternative model where cycling and mixing refer to the individual antibiotic prescription". I did not open it.
- Xu 2015, https://arxiv.org/abs/1506.02342 (inbox/2026-11-29-sampling-effect-lit.md, accessed 2026-11-29): "the stochastic prevalence is bigger than the deterministic prevalence if the deterministic basic reproduction number" exceeds 2. It has the opposite sign, under white noise in continuous time.
- Magalang et al., PRE 2025, arXiv 2411.16362. Found today but not opened: it covers stochastic switching times in drug-efficacy space. It is RELATED and must be read before any wording.
- Ripa and Lundberg 1996 and Ruokolainen et al. 2009 show that the sign of a fluctuation effect depends on noise colour. Jensen on a quasi-equilibrium map (for example Ruel and Ayres 1999, TREE) is the known tool. I cite both from memory, unopened.

**What this step adds, and the check that would show each addition false:**
- **Add-1: the first-order correction, with its sign, to the averaging limit, in the filtered-pressure model.** At lam -> 1 sampling converges to mixing, which is the stochastic counterpart of Theorem B.1. Q gives the leading correction and its sign. Two checks would refute it:
  - (a) a published expansion of the draw-versus-mean gap in the slow-memory regime for a saturating, product-failure model;
  - (b) the scaling test in section 3, if G/[(1-lam)Q/(2(1+lam))] fails to approach 1 as lam -> 1.
  - Also: if the note's G2, taken at lam -> 1, equals this limit for every eps, Add-1 shrinks to "rigour where G2 is not uniform". Proof note line 516 says that expansion is not uniform as lam -> 1.
- **Add-2: a proved sign change of the exact gap in lam, for a stated class (Corollary B).** This is the content of today's dev bracket evidence, turned into a proof. The tool is not new: it is the intermediate value theorem plus Jensen. What is new is that the sign is reversed by cross-resistance at short memory and by concavity at long memory. Refutation:
  - a symbolic check finds Q ≥ 0 somewhere in the symmetric two_drug class;
  - or the colour-reversal literature already shows this reversal for a product-failure selection model.
- **Add-3: certified strict sign changes on named M ≥ 3 instances (Corollary C).** Refutation: the exact rational closure gives G_0 ≤ 0 on the named instance, or the dev simulation at lam = 0 disagrees with the closure.
- **Add-4: a population census over a distribution declared beforehand.** The 2026-12-07 reviewer's objection was "not sampled from any population". The census answers that. Refutation of "the sign change is typical among Sigma_12 < 0 instances": the census interval for the proved-sign-change fraction lies below 1/2.
- **Not an addition:** consistency with Xu 2015. That model differs (an SDE with a single class), so no check exists.

## 3. The test inside the step (dev seeds)

**Hypothesis.** Theorem A and the simulator agree. G(lam)·2(1+lam)/((1-lam)Q) approaches 1, and its sign equals sign(Q).

**Objects.** Six instances are drawn by the hashed generator before anything is simulated, conditioned only on |Q| being bounded away from 0 by a rule fixed in advance:
- at least two M = 2 instances with Sigma_12 < 0 and Q < 0;
- one M = 2 instance with Q > 0, if the declared distribution yields one;
- two M = 3 instances, one with a three-mechanism drug.

Each instance is run at lam ∈ {0.90, 0.95, 0.98}. The estimator is the conditional estimator with the zero-mean control variate eta_t, whose coefficient comes from the closed form rather than the data. Windows are sized from a variance-only pilot on dev seeds disjoint from the scoring seeds, and the pilot's gap values are not read.

**Rules**, with Bonferroni correction across instances within each lam, fixed before predictions are hashed:
- **Pass:** at lam = 0.98, every instance's G interval excludes 0 with sign(Q), and every ratio interval lies inside [0.5, 1.5].
- **Fail:** any of the following:
  - any instance at lam = 0.98 resolves opposite to sign(Q);
  - any ratio interval at lam = 0.98 lies entirely outside [0.5, 1.5] while its error is not smaller than at lam = 0.90;
  - any instance's exact-rational G_0 sign disagrees with a lam = 0 simulation run alongside.
- **Inconclusive:** anything else. Unresolved cells are never counted as support. R-type checks are scored independently of the sign verdict, which fixes I1 from the 2026-12-07 review.

**Power.** The gap is O(1-lam), so the run is noise-limited at lam = 0.98. The control variate removes the linear term, and windows are sized for the **ratio band**, not for sign alone (lesson W2). If the pilot shows the band cannot be powered within the budget, the lam = 0.98 cells are declared accuracy-unpowered **before** scoring.

**New risk beyond what has been seen:**
- lam values above every seen cell; the largest fresh cell was lam 0.8;
- a different predictor (Q, not G2);
- fresh instances by distance, plus an instance where Q > 0, for which the prediction is "no change near 1";
- M ≥ 3 with a triple-mechanism drug away from lam = 0;
- a failure here would point to an error in the proof or the code, not just a G2 approximation miss.

## 4. Licensed sentences, checked against 14.2 and 14.3

- **Pass, together with the checker and reviewer clearing the note.** "In the open-loop mean-field model, for every M = 2 instance with h_12 > 0, Sigma_12 < 0 and Q < 0 (including two_drug(rho) with symmetric rates and mix), drawing one drug per quarter raises long-run failure at small enough memory and lowers it at memory close enough to 1, so the exact gap changes sign at least once in lam; where it changes is not computed."
  - This **changes** 14.3's "memory sets the sign" and the 0-section row "any change of sign ... not proved". The change is narrow: existence for the stated class only.
  - It leaves in 14.3: any threshold in lam, G2 as the leading term, any magnitude over 40 quarters, closed loop, measured C, a fixed sign for general C, and "first".
  - Strict positivity for M ≥ 3 changes only for named, certified instances. It never changes as a class statement.
  - The owner decides whether any of this enters 14.2.
- **Fail.** "The large-memory expansion does not describe the exact gap at lam up to 0.98 on these instances; the sign change in lam remains dev evidence on designed instances, not a theorem." 14.2 and 14.3 stay as they are.

## 5. Plan and cost

1. A scratch symbolic check of Q's sign in the symmetric class, plus a scratch Monte Carlo on one two_drug instance at lam ∈ {0.9, 0.95, 0.98}. Minutes. These are derivation checks and no number is quoted.
2. Write the note (no CPU). Then run the theory-checker and the adversarial reviewer.
3. Script and tests; then `predict` and `census`. Seconds of CPU, deterministic, no seeds.
4. Pilot and dev scaling run. The CPU cost is likely the same order as the 2026-12-07 fresh run; the exact duration is in decisions/2026-12-07-claim-s.md.
5. Run-auditor and adversarial reviewer; decisions/ entries.
6. Prereg draft under pending/.

All six steps need no owner act. **Stops for the owner:**
- committing the note, script and predictions;
- any change to 14.2 or 14.3;
- freezing the draft;
- the approvals file;
- any use of data/instances. Evaluating G_0 and Q on measured matrices is cheap and deterministic, but 14.3 forbids it and the mapping is the owner's choice.

## 6. Known defects

- No measured C is used, so the source-to-C mapping, collateral-sensitivity clipping and the selection-proportional-to-protection assumption do not arise. Synthetic C uses one matrix for both selection and failure, by premise P6.
- The normalisation defect is confined to OC-SAC's pushforward entropy space (decisions/2026-12-06.md). mean_field.py normalises only mu0 (line 42), never C, so it does not touch this step. P1 is imposed by the new script, because MeanFieldModel does not check C.
- Design lessons from 2026-12-07 that this step carries:
  - freshness by distance;
  - no cells that are copies of each other under common random numbers (delay is irrelevant here by Remark 2.3, so a single delay is used);
  - R-type checks scored independently;
  - windows sized for accuracy.

## 7. Cheapest falsifier of the central bet

A 10-minute scratch check:
- (a) the symbolic sign of Q over the P2 box for symmetric two_drug(rho);
- (b) Q evaluated on the six bracket instances of experiments/cells/2026-12-05-claim-s-fresh-cells.json.

If Q ≥ 0 anywhere in the symmetric class, Corollary B's flagship class is gone. If Q > 0 on the instances whose exact gap the dev run found negative at twice the root, the adiabatic account is suspect. That result would not be a contradiction, but it would cast doubt.

On the literature side: open Magalang et al. 2025 and Ripa and Lundberg 1996, looking for a slow-noise sign reversal in a saturating, product-readout selection model.

## 8. Strongest objection

The objection: "The intermediate value theorem plus a slow-fast Jensen expansion is routine. The result is asymptotic, says nothing about where the change occurs or about the 40-quarter objective, and lam near 1 may not be the stewardship-relevant regime."

My answer: not fatal. It is the only candidate that turns the session's strongest dev observation into a proof that 14.3 currently blocks, and it explains the reversal: at lam = 0 only the cross term acts, while memory brings in the concavity term. Its test predicts with a closed form not fitted to any seen cell, at lam values no one has run.

The real residual risks:
- the O((1-lam)^{3/2}) remainder argument may need more than a page;
- the lam = 0.98 cells may come out accuracy-unpowered, leaving the proof to carry the weight alone.

Sources:
- [PNAS 2004, PMC516561](https://pmc.ncbi.nlm.nih.gov/articles/PMC516561/)
- [Beardmore et al. 2017, PMC5400377](https://pmc.ncbi.nlm.nih.gov/articles/PMC5400377/)
- [Uecker and Bonhoeffer 2021, PMC8385374](https://pmc.ncbi.nlm.nih.gov/articles/PMC8385374/)
- [Uecker and Bonhoeffer bioRxiv 081067](https://www.biorxiv.org/content/10.1101/081067v1)
- [MBE 7(3)](https://www.aimspress.com/article/doi/10.3934/mbe.2010.7.527)
- [MBE 7(4)](https://www.aimspress.com/article/doi/10.3934/mbe.2010.7.923)
- [Xu 2015](https://arxiv.org/abs/1506.02342)
- [Magalang et al. arXiv 2411.16362](https://arxiv.org/abs/2411.16362v2)
- [Pena-Miller and Beardmore 2010 on ResearchGate](https://www.researchgate.net/publication/47793080_Antibiotic_cycling_versus_mixing_The_difficulty_of_using_mathematical_models_to_definitively_quantify_their_relative_merits)

Files read: arena/2026-12-07-claim-s-next-criteria.md, decisions/2026-12-07-claim-s.md, pending/2026-11-30-claim-s-proof-note.md, ocmdp/theory/mean_field.py.
