# v3 proposal: guideline-executed OC-MDP with use thresholds, importation and a cost budget

Filed verbatim by the session from the proposer's report (the proposer role has no file-writing tool). Sources were accessed 2026-12-05. Every number below is "reported by" its source. Nothing was taken from runs/.

## Note on the criteria (read first)

Criterion 3 and the check in the criteria file's last paragraph do not line up exactly. In the current agents (ocmdp/agents/oc_sac.py docstring), each quarter the agent picks one drug and gives it to every patient. So the realised quarterly share is always one-hot. On a fully observed MDP of quarterly decisions, a deterministic optimum exists whatever the mean-field optimal share looks like.

- If the planner's share is interior but agents still act once per quarter, the best they can do is approximate the mix by cycling. Sampling a one-hot drug at random does not produce the mix; it adds process noise.
- If the counts within the quarter are visible, a deterministic per-patient rotation produces the mix exactly.

So "the planner's share has positive entropy over mechanisms" is necessary for the entropy methods to differ, but it is not sufficient. It is also sufficient only when the policy's randomness is what produces the share. That is the case when one guideline is applied independently to the patients of a quarter and nothing conditions on the running count. This proposal therefore makes that execution model an explicit, switchable part of v3. It is not hidden inside the agent.

## 1. Mechanisms to add

Notation as in the toy: per-mechanism frequency r_j; occupancy mu (exponentially weighted, delayed, unchanged); C is drugs by mechanisms; A is the number of drugs and M the number of mechanisms.

**M1. Per-class use thresholds (convex selection pressure).**
- Update: pi_j = h_j((C^T mu)_j), where h_j(x) = max(0, x - T_j) / (1 - T_j), with T_j in [0, 1).
- Resistance update stays r_j' = r_j + kappa_j pi_j (1 - r_j) - delta_j r_j, plus M2.
- Grounding for the existence of thresholds:
  - López-Lozano et al. 2019, Nat Microbiol 4:1160-1172 (https://www.nature.com/articles/s41564-019-0410-0). Reported by search snippets only; the full text was not reached. It found minimum thresholds in the relation between population antibiotic use and resistance, "common across a range of antibiotic resistance problems", and attributes them to fitness costs. Its authors say prospective validation is needed.
  - Sun et al. 2025, Infect Drug Resist 18:6737-6745 (https://www.dovepress.com/antibiotic-use-thresholds-for-carbapenem-resistant-gram-negative-bacte-peer-reviewed-fulltext-article-IDR). Fitted with generalised additive models; thresholds for carbapenem-resistant Gram-negative bacteria, reported as 5.82 (carbapenems), 0.06 (aminoglycosides), 7.09 (fluoroquinolones) and 0.77 (glycopeptides) DDD per 100 patient-days.
  - These thresholds are per class, which is why h acts on the mechanism pressure (C^T mu)_j and not on single drugs.
- Parameter T_j as a share of total empiric use: source not reached. Sun et al. give no total use density, so DDD cannot be converted to a share. T_j is swept over a grid fixed in advance: {0, 0.2, 0.34, 0.5}, plus the condition sum_j T_j ≥ 1 or < 1 stated per cell.

**M2. Importation of carriage.**
- Update: add + iota (q_j - r_j), where iota in [0, 1) is the share of carriage introduced from outside the prescribing population each quarter, and q_j is the prevalence of mechanism j in what is imported.
- Constraint: kappa_j + delta_j + iota ≤ 1 keeps r in [0, 1], since r' = r(1 - kappa pi - delta - iota) + kappa pi + iota q.
- Composition q, from Ansari et al. 2026, Emerg Infect Dis 32(6) (https://wwwnc.cdc.gov/eid/article/32/6/25-1404_article):
  - Among US carbapenemase-producing CRE, blaKPC went from 92.8% in 2016 to 53.0% in 2023.
  - blaNDM went from 5.4% to 39.8%.
  - blaOXA-48-like was 7.5% of isolates over 2016-2023.
- Robust regime: one q per episode, drawn on the segment between the 2016 and 2023 compositions (`import_spread`). It draws from the random number generator only when on.
- The CDC press release (https://cdc.gov/media/releases/2025/2025-cdc-report-finds-sharp-rise-in-dangerous-drug-resistant-bacteria.html) reports "NDM-CRE infections surged by more than 460%" between 2019 and 2023.
- iota itself: source not reached. Swept over {0, 0.01, 0.03, 0.1}, fixed in advance.

**M3. Guideline execution** (`execution = "quarter" | "guideline"`).
- Under "guideline", the action for a quarter is a distribution g over drugs. Each of the N = decisions_per_quarter patients gets a drug drawn independently from g, re-drawn within g restricted to the feasible set when a drug is contraindicated.
- Each patient sees the state at the start of the quarter plus its own contraindication mask. It does not see the running count.
- The quarter's realised share d ~ Multinomial(N, g) / N enters the occupancy exactly as in the toy.
- Implemented as a wrapper, `GuidelineQuarterEnv`, in ocmdp/envs/. One step is one quarter; the action is a Box on the simplex.
- A discrete-action agent passes its categorical pi(.|s) as g. The entropy of the guideline is then exactly the policy's per-patient entropy.
- Grounding: mixing as a stewardship strategy, meaning different drugs for different patients at the same time. Sources:
  - The cluster-randomised crossover ICU trial (van Duijn et al. 2018, Lancet Infect Dis): source not reached this session.
  - Bergstrom, Lo and Lipsitch 2004, PNAS: source not reached this session; cited from the repository memo pending/2026-11-29-novel-directions.md.

**M4. Treatment cost.**
- Per-drug cost c_a ≥ 0. Per-quarter expected cost K = sum_a d_a c_a.
- Constrained objective: minimise expected failure subject to the mean of K ≤ B, handled by the dual-ascent machinery already in the agents.
- Coverage pattern for a grounded named instance, "cpe":
  - Mechanisms: KPC, NDM (MBL), OXA-48-like.
  - Ansari 2026 states that ceftazidime-avibactam, meropenem-vaborbactam and imipenem-relebactam "are ineffective against MBL enzymes".
  - Stone et al. 2024, Microbiol Spectrum 12(3):e01473-23 (https://pmc.ncbi.nlm.nih.gov/articles/PMC10913439/), reports ceftazidime-avibactam susceptibility of 91.9% in blaOXA-48 isolates.
  - The IDSA 2026 guidance, via a secondary report (https://www.contagionlive.com/view/idsa-2026-amr-guidance-puts-resistance-mechanisms-at-center-of-therapy), adds aztreonam-avibactam for NDM-producing CRE.
  - Meropenem-vaborbactam and imipenem-relebactam then share a row of C (both cover KPC only), so the instance has a natural class of two identical drugs.
  - Their entries against OXA-48: source not reached. Treated as binary, with sensitivity analysis.
- Prices: source not reached. Current per-course prices were not obtained from a primary page. Cost enters as two regimes fixed in advance:
  - uniform cost;
  - asymmetric within each class: one drug per class costs k times its sibling, k in {1, 3, 10}. The grid is not sourced.
- An unverified search summary mentions UK subscription payment, which argues for a zero-marginal-cost regime (c = 0) as well.

## 2. The toy as a bitwise special case

`OCMDPv3Config.from_toy(ToyConfig)` sets T = 0, iota = 0, c = 0 and execution = "quarter".
- Each new code path is skipped when off; it is not computed and then multiplied by zero. This matters because h with T = 0 is x/1.0 but is still not run.
- No random draw is added when a feature is off, so seeds stay aligned.
- ToyConfig and ToyOCMDPEnv are untouched.
- Test: for every configuration in the existing toy tests, step V3 and the toy with the same seeds and actions and assert np.array_equal on observations, rewards, info and the random generator's state.

## 3. Predicted regime and the check

**Stationary argument (checkable by hand and by MeanFieldModel).** Under a constant share p, mu tends to p, so u = C^T p. Take C to be class indicators.
- If sum_j T_j ≥ 1, some p has u_j ≤ T_j for every j. Then pi = 0 and r_j* = iota q_j / (delta_j + iota), the importation floor.
- Any one-hot p has u_m = 1 > T_m, so r_m* = (kappa_m + iota q_m) / (kappa_m + delta_m + iota), strictly above the floor when kappa_m > 0.
- Cycling with a one-hot share each quarter also loses. With two classes alternating each quarter, the peak of mu_m is 1/(1+lam), which exceeds 1/2. So with T = 1/2, each peak produces pressure. Because h is convex, Jensen's inequality gives strictly higher mean pressure than the constant mix whenever lam < 1.
- Splitting a class's mass between its drugs leaves C^T mu unchanged (identical_row_classes), so it has zero effect on the kernel. Under asymmetric within-class costs it strictly raises cost.
- So in this regime the value sits in mechanism-level randomisation. Drug-level randomisation inside a class buys nothing and costs budget.

**Prediction for the check** (dev seeds, cells fixed before running):
- Where sum_j T_j ≥ 1 and kappa > 0, the planner's optimal quarterly share has positive entropy over mechanisms, with at least ceil(1 / max T) mechanisms used, in the stationary part of the horizon.
- Where T = 0 (the toy), I make no prediction. It may be one-hot, as line B suggests.
- Under importation with q uncertain, I predict the robust (worst-case over the q segment) planner also mixes.
- With execution = "quarter", even an interior planner share does not make stochastic agents better. I predict line B's tie recurs there, which makes that cell the control.

## 4. Reference policies

- **Planner.** The v3 mean-field model extends MeanFieldModel with h, the importation term and cost, all differentiable. The hinge is differentiated by subgradient; a softplus version is used for polishing only, and evaluation uses the exact hinge. Under guideline execution as N goes to infinity, the mean-field model is exact. At finite N, the gap is the multinomial noise, which is measured.
- **Replanner.** Re-solve every quarter from the true state, as now.
- **Tuned cycling.** The existing rotation bank, one-hot shares.
- **Myopic greedy.** Per quarter, the share that minimises immediate expected failure plus the cost multiplier; this is one-hot. A threshold-aware myopic mix, an LP under u_j ≤ T_j, would be a strong extra heuristic, but it is a new comparator and so is the owner's call.
- **Coordinated rotation.** A deterministic per-patient rotation with the count visible. It is reported as the upper reference for what any guideline can achieve.

## 5. Treatment cost and "at equal treatment cost"

Every agent and every reference runs under the same budget B, fixed in advance from the cost of the uniform policy times a fixed fraction. Realised mean K is reported with intervals, and constraint violation above a stated tolerance voids a run. The cost-free cells (c = 0) are kept, so failure-only comparisons stay possible.

## 6. Implementation plan (one patch)

| File | Content | Days |
|---|---|---|
| ocmdp/envs/ocmdp_v3.py | V3 config and environment: M1, M2, M4 | 1.5 |
| ocmdp/envs/guideline.py | GuidelineQuarterEnv (M3) | 1 |
| ocmdp/theory/mean_field_v3.py | Mean-field planner, sitting beside the existing module | 1.5 |
| ocmdp/core/selection.py | Pure functions `threshold_pressure` and `import_step` | 0.5 |
| tests/ | Bitwise-toy equivalence; r stays in [0, 1] under the kappa + delta + iota bound; mean-field matches the environment at N large and noise 0; a pending-occupancy assertion for the guideline wrapper (pending block present and correct, the in-quarter count block absent by design); multinomial sampling of the share; the stationary formulas in section 3 | 1 |
| Instance "cpe" and docstrings | Named instance and documentation | 0.5 |

Total: about 6 days. Outside criterion 5: about 1 day in ocmdp/agents/ to pass the categorical as g. ocmdp/theory/ and ocmdp/core/ are owner-gated paths.

## 7. Null results that count against the hypothesis

The cells (T, iota, k, N, class sizes) are fixed before any planner or agent output is seen.

**Planner-level null (dev check):**
- Where T binds, the planner's share is one-hot (mechanism entropy below 0.01 nats); or
- the best cycle matches the mix within tolerance.
Either refutes section 3.

**Agent-level null:**
- In threshold cells with guideline execution and the same budget, OC-SAC and SAC are equivalent within m, or SAC is better, at tuned temperatures. That means action entropy suffices there and is reported as such.
- With equal class sizes and k = 1, a tie is predicted (memo idea 2). That cell is a control, and a gap there would point to a bug.

## 8. Risks and uncertainties

- **Strongest objection:** the value of stochastic policies comes from the execution model. A coordinated rotation reaches the same share deterministically. I do not think this is fatal: it is the real structure of guideline stewardship, the coordinated rotation is reported beside it, and the claim is scoped to guideline policies. A reviewer may still call it constructed.
- The thresholds are statistical fits from observational time series, and T has no measured conversion to a share. The hinge could be an artefact of those fits.
- Values of iota and of prices: source not reached.
- At small N, multinomial noise may wipe out the benefit of mixing. The effect depends on N.
- A per-drug critic under guideline execution is a mean-field problem; discrete SAC may learn badly there whatever the entropy space.
- The OXA-48 entries of C and the imipenem-relebactam row are uncertain; a search summary reported that imipenem-relebactam was withdrawn in the US.
- Prior work: Bergstrom 2004 (mixing beats cycling), López-Lozano 2019, Sun 2025, Ansari 2026, and Singh, Jaakkola and Jordan 1994 (stochastic memoryless policies can beat deterministic ones in POMDPs; not fetched). I found no environment that combines threshold pressure with guideline execution for RL; that search was not exhaustive.

Main open issue: the check in the criteria (does the planner's share have positive entropy over mechanisms?) does not by itself mean stochastic agents can do better. That also depends on the execution model, so the arena should judge proposals on both.

Sources (accessed 2026-12-05):
- López-Lozano et al. 2019, Nat Microbiol: https://www.nature.com/articles/s41564-019-0410-0
- Sun et al. 2025, Infect Drug Resist: https://www.dovepress.com/antibiotic-use-thresholds-for-carbapenem-resistant-gram-negative-bacte-peer-reviewed-fulltext-article-IDR
- Ansari et al. 2026, Emerg Infect Dis: https://wwwnc.cdc.gov/eid/article/32/6/25-1404_article
- CDC 2025 press release on NDM-CRE: https://cdc.gov/media/releases/2025/2025-cdc-report-finds-sharp-rise-in-dangerous-drug-resistant-bacteria.html
- Stone et al. 2024, Microbiol Spectrum: https://pmc.ncbi.nlm.nih.gov/articles/PMC10913439/
- Contagion Live on the IDSA 2026 guidance: https://www.contagionlive.com/view/idsa-2026-amr-guidance-puts-resistance-mechanisms-at-center-of-therapy
