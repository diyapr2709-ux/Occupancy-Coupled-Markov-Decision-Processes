# Claim S extension to cross-resistant C: design for a logged dev run

Design proposal, 2026-11-30. Not a preregistration.
- Nothing has been launched.
- No number in this file comes from a run; every prediction is produced by the script's predict mode before simulation.
- The frozen preregistration preregistrations/2026-11-29-sampling-closed-form.yaml is untouched. Its one-hot scope stands.
- Any sentence built on this run is the owner's decision.
- Before any test seed is used, a new dated preregistration is needed, with an approvals/<slug>.ok file that only the owner
  creates.
- This run uses dev seeds only.

Sources:
- the extension's scratch derivation (decisions/2026-11-29.md, 21:45);
- its adversarial review (21:50);
- inbox/2026-11-29-claim-s-cross-resistance-lit.md;
- inbox/2026-11-30-claim-s-improvement-lit.md. Neither 2010 MBE paper pre-empts the extension (RELATED).

## 1. Statements under test, with premises

Premises shared by every statement:
- the open-loop mean-field dynamics of ocmdp/theory/mean_field.py, MeanFieldModel.simulate;
- drugs drawn iid from a stationary interior mix p;
- C in [0, 1]^{A x M}, with every row nonzero;
- delta_j > 0 and kappa_j + delta_j <= 1;
- delay d >= 1;
- the long-run average, from the mix's stationary state.

The gap is the long-run conditional sampled-minus-mixed failure, as in experiments/sampling_vs_mixing.py:long_run.

- **S-X1, exact.** Suppose, for every drug a, the columns of C in a's support are comonotone over supp(p). Then the gap is
  <= 0 at every order. This includes M >= 3.
- **S-X2, exact.** Take M = 2 and lam = 0, with oppositely monotone columns. Then the gap equals
  -sum_a p_a C_a1 C_a2 Cov(r_1, r_2), which is >= 0. It is strictly positive when some drug has both mechanisms in its
  support and Cov(r_1, r_2) < 0.
- **S-X3, second order.** G2 = J + X, with:
  - J = -sum_j g_j eps_j, which is <= 0;
  - X = -sum_{j<k} h_jk covx_jk, the cross-mechanism term;
  - the definitions are in section 4.
  - The sign of covx_jk is the sign of Sigma_jk = Cov_{a~p}(C_aj, C_ak).
  - X > 0, which means harm, needs Sigma_jk < 0 on pairs that share a drug's support.
  - At lam = 0, J = 0.
- **S-X4, second order only.** G2 > 0 implies lam < 1/(2 + min_j a_j), where a_j = 1 - delta_j - kappa_j cbar_j. This
  is a statement about G2. The run checks whether it also holds for the exact gap.
- **S-X5, structural, second order.** Under a broad mix, a sparse reciprocal pair has Sigma_jk > 0, so it gives no harm.
  Broad mechanisms, broad drugs, or a mix concentrated on a cross-resistant pair give Sigma_jk < 0. The algebra is in
  the inbox file.

## 2. Code needed

All of it is committed before the run, not scratch. Nothing under ocmdp/ changes, since that is gated. If something
needed is missing there, stop and ask the owner.

1. **experiments/sampling_cross_resistance.py**, new and dev-only. It refuses --tier val and test.
   - `second_order_parts(C, p, kappa, delta, lam)`: a port of the scratch theory_general.parts, with the formulas of
     section 4 in its docstring.
   - `lam_root(...)`: the sign change of G2 on [0, 0.99], found by bisection, or none.
   - `lam_bound(a)`: 1/(2 + min a).
   - `support_class(C, p)`: one of one-hot, comonotone, opposite-M2 or general, deciding which statement's rule applies
     to the cell.
   - `long_run_keyed(...)`:
     - the logic of sampling_vs_mixing.long_run, with draws taken from a child of `policy_rng(seed)`
       (SeedSequence spawn), keyed by the instance index;
     - cells of one (C, p) instance share draws across lam and rates, as common random numbers for the bracket cells;
     - different instances get independent draws;
     - sampling_vs_mixing.py itself is not edited, because its SHA-256 is pinned by the frozen preregistration.
   - Modes:
     - `predict --cells experiments/claim_s_xr_cells_2026-11-30.json` writes runs/sampling_xr/predictions_<id>.json
       (noclobber) and prints its SHA-256. The file holds, per cell: J, X, G2, the support class, the exact sign
       constraint if any, lam_root and lam_bound where the cell is defined from them, and the rule that will score it.
     - `simulate --predictions <file> --predictions-sha256 <hash>` refuses on a mismatch, then writes the report and
       launch record with git state, as the other experiments do.
     - `score <report>` applies the rules stored in the predictions file and prints the verdicts of section 5 first.
2. **experiments/claim_s_xr_cells_2026-11-30.json**: the cell specifications of section 3, verbatim.
3. **tests/test_sampling_cross_resistance.py**:
   - for one-hot C with class-proportional p, `second_order_parts` total equals sampling_vs_mixing.second_order_gap to
     1e-12;
   - for two_drug(rho) at p = (1/2, 1/2), `lam_root` equals the closed form
     rho(1 - r*)/(1 + rho - 2 rho r* + a(1 - rho r*));
   - J = 0 at lam = 0;
   - Sigma equals the covariance of C's rows under p;
   - `support_class` gives the right class on I2, TD, CM2, CM3, BM3, BD3 and EP4;
   - the scorer fires each refutation (R1-R6) on synthetic inputs built to trigger it;
   - simulate refuses a predictions file whose hash differs.
4. **experiments/extract_collateral_matrix.py**, only if family E is approved. It reads quarantined files listed in a
   manifest. It applies mapping M1 or M2 (section 3E) and writes C as JSON, with source, sheet, SHA-256, mapping and
   clipped share. It is tested on a small synthetic sheet. Without approval, family E is absent, not stubbed.

## 3. Cells, fixed here

Notation:
- Rates:
  - R0: kappa 0.1, delta 0.05.
  - RH2: kappa (0.3, 0.05), delta (0.02, 0.1).
  - RH3: kappa (0.3, 0.1, 0.05), delta (0.02, 0.05, 0.1).
  - RS: kappa 0.4, delta 0.01.
  - RS': kappa 0.3, delta 0.02.
  - RF: kappa 0.3, delta 0.7.
- Matrices (rows are drugs):
  - I2 = one-hot 2x2;
  - TD(rho) = [[1, rho], [rho, 1]];
  - CM2 = [[1, 1], [0.3, 0.5]];
  - CM3 = [[1, 1, 1], [0.6, 0.5, 0.4], [0.3, 0.2, 0.1]];
  - BM3(x) = [[1, 0, 0], [x, 1, 0], [x, 0, 1]], where mechanism 0 is broad;
  - BD3(b) = [[1, 0, 0], [0, 1, 0], [0, 0, 1], [b, b, b]], where drug 3 is broad;
  - EP4(x) = [[1, x, 0, 0], [x, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]], a reciprocal pair inside a 4-drug panel.
- Delay is 1 unless stated.

**A. Exact sign, comonotone (S-X1).** The rule is gap <= 0. A cell refutes if its interval lies entirely above 0.
- A1: CM2, p (0.5, 0.5), R0, lam {0, 0.3, 0.7}.
- A2: CM2, p (0.85, 0.15), RH2, lam {0, 0.3}.
- A3: CM3, p uniform, RS, lam {0, 0.3}. This is M = 3 with strong saturation, where the term-by-term argument fails and
  only the product-Harris argument covers the cell.
- A4: CM3, p (0.6, 0.3, 0.1), RH3, lam {0, 0.5}.
- A5: I2, p (0.8, 0.2), RH2, lam {0, 0.5}. This is the one-hot regression. At lam = 0 the gap is exactly 0, so the rule
  is that the interval contains 0.

That is 11 cells.

**B. Exact sign, M = 2, lam = 0 (S-X2).** The rule is gap >= 0. A cell refutes if its interval lies entirely below 0.
- B1: TD(0.25), p (0.5, 0.5), R0.
- B2: TD(0.5), p (0.5, 0.5), R0.
- B3: TD(0.5), p (0.9, 0.1), R0. Skewed p.
- B4: TD(0.5), p (0.5, 0.5), RH2. Heterogeneous rates.
- B5: TD(0.5), p (0.5, 0.5), RS. kappa >= 0.3 with small delta.
- B6: TD(0.5), p (0.5, 0.5), R0, delay 2.

That is 6 cells.

**C. Second-order sign and root (S-X3), adversarial.**
- Each instance below takes lam in {0.5 lam_root, 2 lam_root, 0.8}, with lam_root computed by predict.
- If G2 has no root on (0, 0.99), the instance takes lam in {0, 0.3, 0.8} instead.
- The predicted sign is sign(G2).
- The instances:
  - C1: TD(0.5), p (0.5, 0.5), R0.
  - C2: TD(0.5), p (0.9, 0.1), R0. Skewed p.
  - C3: TD(0.5), p (0.5, 0.5), RH2. Heterogeneous rates.
  - C4: TD(0.5), p (0.5, 0.5), RS.
  - C5: TD(0.5), p (0.5, 0.5), RS'. kappa >= 0.3 with small delta.
  - C6: BM3(0.6), p uniform, R0. A broad mechanism, M = 3.
  - C7: BD3(0.5), p uniform, R0. A broad-spectrum drug, M = 3.
  - C8: BD3(0.5), p (0.15, 0.15, 0.15, 0.55), RS. Concentrated on the broad drug, with strong saturation.
  - C9: EP4(0.5) at lam {0, 0.3}, under two mixes:
    - p uniform, where S-X5 predicts G2 < 0, so sampling helps;
    - p (0.49, 0.49, 0.01, 0.01), concentrated on the pair.
  - C10: the C1 instance at 0.5 lam_root, delay 2. The prediction is the same G2 as at delay 1.

That is 29 cells.

**D. Bound (S-X4).** This uses dev seeds 0-99 with window 200000; every other family uses window 40000. Here b = 1/(2 + min a)
is computed by predict.
- D1: TD(0.9), p (0.5, 0.5), RF, lam {b + 0.02, b + 0.05}.
- D2: TD(0.5), p (0.5, 0.5), RF, lam {b + 0.02, b + 0.05}.
- D3: the D1 and D2 instances at lam = b - 0.05, with predicted sign(G2).

That is 6 cells. The prediction above b is gap <= 0. Effects here are expected to be small, and "unresolved" is a
reported outcome.

**E. Measured C. Conditional on the owner's promotion, download, manifest and the committed extraction script.**
- Panels:
  - Maltas and Wood 2019, 15 x 15, per-drug median of 4 replicates, mappings M1 and M2;
  - Podnecky et al. 2018, the 4 x 4 square of selecting drugs, median over strains, M1 and M2;
  - Lázár et al. 2014, 12 x 12, M2 only, since growth at one concentration is not an IC fold change.
- Mappings, fixed now, before any matrix is seen. Both are reported, and neither is chosen by outcome.
  - M1: C_aj = clip(L_aj / L_jj, 0, 1) with C_jj = 1, where L is the log fold change in IC of mechanism j's mutant on
    drug a. A mechanism with L_jj <= 0 is dropped, together with its drug.
  - M2: C_aj = 0.5 where the source calls cross-resistance significant in at least half the lines, else 0, with
    C_jj = 1.
- Collateral sensitivity:
  - clipped to 0 in both mappings;
  - the share of off-diagonal entries clipped, and the share of absolute response mass clipped, are reported per panel;
  - the cells are described as "measured cross-resistance with CS ignored", never as the measured collateral network.
- Panel cells:
  - mixes (i) uniform over drugs and (ii) uniform over the source's classes;
  - lam {0, 0.3, 0.8}, R0.
- Pair cells:
  - every drug pair {u, v} of a panel for which one of the two drugs has both mechanisms u and v in its support;
  - this criterion is structural, applied before any prediction is read;
  - p (1/2, 1/2) on the pair, lam 0, R0.
  - All qualifying pairs are run and reported; none is selected.
- Each E cell is scored by the rule of its support class (A, B or C).

## 4. Second-order form, as ported

Definitions:
- cbar = C^T p
- Sigma = C^T diag(p) C - cbar cbar^T
- V = (1 - lam)/(1 + lam) Sigma
- r* = kappa cbar/(kappa cbar + delta)
- a = 1 - delta - kappa cbar
- b = kappa(1 - r*)
- eps_j = kappa_j b_j V_jj lam / ((1 - a_j)(1 - a_j lam))
- S_jk = (1 - a_j a_k lam^2)/((1 - a_j a_k)(1 - a_j lam)(1 - a_k lam))
- covx_jk = b_j b_k V_jk S_jk
- s_al = 1 - C_al r*_l
- g_j = sum_a p_a C_aj prod_{l != j} s_al
- h_jk = sum_a p_a C_aj C_ak prod_{l != j,k} s_al

Then J = -sum_j g_j eps_j, X = -sum_{j<k} h_jk covx_jk, and G2 = J + X.

## 5. Statistics, verdicts and the refutation clause

Statistics:
- Per cell, the estimate is the mean over dev seeds 0-99 of the per-seed conditional gap.
- Its interval is a two-sided Student-t interval at level 1 - 0.05/n_F, where n_F is the number of cells in that cell's
  family. Bonferroni holds under the dependence created by shared draws.
- A sign cell is:
  - "agrees" if the interval excludes 0 on the predicted side;
  - "disagrees" if it excludes 0 on the other side;
  - "unresolved" otherwise.
- Accuracy is measured by e_c = (mean gap - G2)/(|J| + |X|), with the same interval. Cells where |J| + |X| = 0 are
  skipped, and so are cells at the root.
  - A cell is accurate if its interval lies inside [-0.15, 0.15], the band of the frozen claim's cell guard.
  - Mild cells, those with every kappa_j <= 0.1, are predicted accurate.
  - Stress cells, those with some kappa_j >= 0.3, are reported, and no prediction is made for them. Any sentence about
    the second-order form is then limited to the regime in which all cells were accurate.

Verdicts, printed in this order:
- V1 (S-X1): pass if no A cell refutes.
- V2 (S-X2): fail if any B cell refutes. Pass if none refutes and at least 4 of the 6 agree, which shows the strict
  effect. Inconclusive otherwise.
- V3 (S-X3 sign):
  - fail if any C or E cell disagrees;
  - pass if none disagrees and at least 75% are resolved;
  - inconclusive otherwise.
  - Root location fails if both bracket cells of an instance resolve with the same sign.
- V4 (accuracy): fail if any mild cell's interval lies entirely outside [-0.15, 0.15]. The stress-cell table is
  reported beside it.
- V5 (S-X4 for the exact gap):
  - fail if any D cell above b has its interval entirely above 0;
  - pass if all of them agree at <= 0;
  - untested otherwise.
- V6 (measured C):
  - the count and list of panel cells and pair cells predicted positive, and of those that agree;
  - a sentence of the form "measured cross-resistance shows the harmful sign" is open to the owner only if a panel-level
    cell, at mix (i) or (ii), agrees positive;
  - pair cells are reported as "two-drug formularies drawn from measured C", with the number tried.

Refutation clause. Each item can fire:
- R1, from V1: an A cell is significantly positive. The comonotone theorem is refuted in the model, or the code is wrong.
  Stop, and audit by an independent re-derivation.
- R2, from V2: a B cell is significantly negative. Same consequence as R1.
- R3, from V3: a C or E cell disagrees. sign(G2) is not a reliable predictor in that regime, and the harmful-sign sentence
  is withdrawn or limited to the cells that agreed.
- R4: a bracket pair resolves with one sign. The root location is wrong.
- R5, from V5: S-X4 is a property of the truncation only, and no "only when lam < ..." wording applies to the model.
- R6: no B, C or E cell predicted positive agrees. The harmful sign was not observed in this run, and "randomisation can
  raise failure under cross-resistance" is not supported. That is a reportable negative.

Severity:
- No parameter is fitted, so the threats are truncation, higher-order joint moments at M >= 3, the bound's reach beyond
  G2, and code error.
- The cells are built to stress each of these, per the 21:50 review: skewed p, heterogeneous rates, M = 3 with a
  broad drug or mechanism, kappa >= 0.3 with small delta, lam near 1/(2 + min a), and delay 2.
- Detectable effect size: not measured. It is reported from the run, and no pilot precedes it. All 100 dev seeds are
  used from the start, so there is no optional stopping.

## 6. What the written proof must contain

The proof is committed, for example under a theory note the owner places. It must come before any sentence and be
attacked by the adversarial reviewer.

1. Premises as in section 1, with the timing convention pinned to the code: at the quarter close, which pi acts on which
   r, as written in MeanFieldModel.simulate. It must state why d >= 1 is needed at lam = 0.
2. Existence and uniqueness of the stationary law, and almost-sure convergence of long-run averages. The joint chain is
   a contracting iterated random function, since a_j < 1 and lam < 1; cite a standard result.
3. Lemma (monotonicity): given kappa_j + delta_j <= 1 and C >= 0, r_j is nondecreasing in r_j and in every past
   C_{a_s j}.
4. Lemma (stationarity identity): E r_j = r*_j - kappa_j Cov(pi_j, r_j)/(delta_j + kappa_j cbar_j), exact.
5. Lemma (association): nondecreasing functions of independent draws under a common order are associated
   (Harris/FKG; Esary-Proschan-Walkup), including the product form E prod f_i >= prod E f_i for nonnegative f_i that
   are monotone in the same direction.
6. Theorem S-X1, via the per-mechanism shift E r_j <= r*_j and the product inequality on 1 - C_aj r_j for j in supp(a).
   This is the product-Harris argument the review found written nowhere. It must say why the pairwise, term-by-term route
   fails for M >= 3.
7. Theorem S-X2: at lam = 0, E r_j = r*_j exactly; the failure law is multilinear; and Cov(r_1, r_2) <= 0 by
   association under opposite monotonicity. Give the strictness condition.
8. Proposition S-X3:
   - name the small parameter (proposed: epsilon, with kappa_j = epsilon k_j, delta_j = epsilon d_j, and lam, p fixed);
   - derive J and X;
   - give the remainder's order in epsilon, with a bound or an explicit statement that the result is asymptotic only;
   - give the sign rule through Sigma.
9. Proposition S-X4:
   - its proof, as a statement about G2;
   - where it is tight;
   - that the effect vanishes in that corner;
   - its limit as min a tends to 1 (1/3).
10. The Sigma algebra of S-X5: the embedded pair, the broad mechanism and the broad drug.
11. Scope:
    - not covered: closed loop, the 40-quarter episodic objective, delay 0, within-quarter mixing, collateral
      sensitivity;
    - CS breaks the monotonicity lemma;
    - a measured matrix used as C assumes selection is proportional to protection.

## 7. Order of work and gates

1. The main session logs a decisions/ line adopting or rejecting this design, with what decided it.
2. Proof draft, then theory-checker numerical checks of each lemma against the code, then the adversarial reviewer on
   the proof.
3. Script, cell file and tests written; .venv/bin/python -m pytest -q passes.
4. Owner commits the script, tests and cell file, so the report records a clean commit. This is the review's "committed
   script, not scratch".
5. predict. Its SHA-256 goes into decisions/ before simulate runs.
6. simulate on dev seeds 0-99, local CPU only (not the owner's Modal). This is not a training run, so the budget.yaml
   training limit is not touched. Compute is not measured beforehand.
7. score, then the run-auditor and the adversarial reviewer.
8. Any sentence, including the restriction of Claim S's "fixed sign" to one-hot or comonotone C, is the owner's call.
9. A test-tier check needs a new dated preregistration, for example
   preregistrations/YYYY-MM-DD-claim-s-cross-resistance.yaml, frozen by the owner's commit, with the owner's
   approvals/<slug>.ok.
10. Family E additionally needs:
    - the owner's promotion of the inbox DATA entries;
    - the download into quarantine, with a manifest (source, date, licence, SHA-256);
    - the committed extraction script;
    - the committed C JSON before predict.
    Barbosa et al. (CC BY-NC) stays out of anything released.

Line B is not affected: its instance (8, 5, 4, 2, 1) is one-hot. Under a cross-resistant C, any mechanism-entropy claim
would inherit this sign question. That is recorded for the owner's scope decisions.
