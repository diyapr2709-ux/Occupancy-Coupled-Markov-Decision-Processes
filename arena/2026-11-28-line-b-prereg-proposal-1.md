# Proposal 1: the line-B preregistration's open fields D1-D7

**D1. Matched curve and matched arm**
- **Choice.**
  - The curve is the val table. Every val job already trains both agents at one candidate, so the table gives one curve per critic construction.
  - `val_selection.py` prints, for each configuration, the paired per-seed difference OC-SAC minus SAC. Each seed is the mean over its two noise levels. It comes with a 95% t-interval and the label "val seeds, descriptive, selection seeds, not evidence".
  - The arm on test seeds required by arena/2026-11-24-design-outcome.md:15-21 runs as two companion preregistrations, `<slug>-matched-oc` and `<slug>-matched-sac`. Each is one test launch where a single shared `--set` gives both agents that agent's whole selected configuration. A learned temperature becomes `temperature=fixed alpha=<printed median>` with the same critic_entropy. Each runs on n seeds, disjoint from the main file and from each other.
  - If both agents select the same fixed configuration, the tuned contrast is already matched and no companion runs.
  - All three files are frozen in one owner commit before any test launch. Verdicts follow the design outcome's Holm rule.
- **Why.** It needs no change under VAL_CODE_PATHS. It works within one launch per preregistration and the no-reuse check (train_agent.py:486-488, 524-529), and each matched contrast stays paired by seed.
- **Code before the val commit.** Add the paired-curve rows to val_selection.py, with a test.
- **Hostile question it answers.** "Is the gap the entropy space or the temperature level?"

**D2. The no-c cells**
- **Choice.** Leave them out of line B's val. The launcher submits the 17 c-given configurations, and val_selection.py expects exactly those.
- **Why.**
  - A choice between 2 candidates breaks CLAUDE.md's candidate-set rule.
  - No preregistered quantity uses no-c.
  - OC-SAC still receives C through its regulariser, so any no-c number invites a reading the design cannot support.
- **Code.** A filter in the launcher and in `check_reports`, with an updated test.
- **Hostile question.** "Why is there a 2-candidate tuning beside a 17-candidate one?"

**D3. Critic construction in the tuned contrast**
- **Choice.** Each agent chooses freely among its 17 candidates, as the tooling already does. Matched construction holds in the D1 arms, because the whole configuration is matched there.
- **Why.** This gives SAC its strongest form, the owner's stated reason for adding the decoupled critic. A joint rule would make one agent's construction depend on the other agent's results.
- **Code.** None.
- **Hostile question.** "Was SAC denied its better critic?"

**D4. Floor and ceiling exclusions**
- **Choice.**
  - No run is excluded; diverged runs are imputed (already decided). The primary metric is never excluded.
  - Floor: at a noise level where uniform minus replanner (U - R) is below 2m = 0.02, gain shares and runs learned are printed as "not summarised (U - R below 2m)". U and R come from the baselines alone, before any agent value, and the rule applies at val and at test.
  - The value 2m is used because below it "learned" (more than half of U - R) falls under the margin's resolution.
  - Ceiling: none. The "not tested" bound, decided on val, guards a contrast with no room. Every equivalence verdict carries each agent's share of the replanner's gain beside it.
- **Code.** The floor printout in val_selection.py and in the scorer.
- **Hostile question.** "Was anything dropped after looking?"

**D5. Step 2's scope**
- **Choice.**
  - Run `check_dev_protocol.py step2` on the 17 c-given step-1 reports at L*, rule unchanged: any divergence or any learned-temperature failure stops line B, reported as a stop with no rerun.
  - Add the missing downward test before step 2 runs: at fixed 0.01, if either agent's mean class entropy exceeds 0.1 log M, the grid widens downward. The launcher refuses on either widening flag.
  - If widening fires, add one half-decade point at a time: 10 upward, 0.003 downward, each with its decoupled variant, for both agents. Each is trained at L* on dev seeds 0-39 and checked by step 2 again, until no widening is asked. Added points are flagged unqualified and count toward the existing "more than 6 of 19" stop. If this happens, Claim B is "not measured" at the deadline.
- **Code.** The downward test and its test, plus the launcher's refusal.
- **Hostile question.** "Was the grid wide enough at both ends?"

**D6. Hypothesis and primary decision rule**
- **Hypothesis.** H-tuned, with each agent at its val-selected configuration.
- **Per-seed value.** For each agent, the mean over noise 0 and 0.2 of the stochastic expected failure rate. A diverged run takes the pooled worst over both agents at that noise level. d = OC-SAC minus SAC.
- **Verdict on the 95% two-sided t-interval of mean d.**
  - "Lower" if its upper end is below 0.
  - "Higher" if its lower end is above 0.
  - Otherwise "equivalent" if the 90% interval lies inside (-0.01, 0.01).
  - Otherwise "inconclusive".
  - "Lower" or "higher" whose 90% interval lies inside ±m adds "by less than the margin".
- **Noise levels.** Pooled in the primary, because the selection pooled them. Each level is secondary with intervals and no verdict. "L* qualified at noise 0 only" is disclosed.
- **Prediction check.** d minus the mean-field prediction at the val-frozen temperatures is a secondary. The predictor output is hashed before test. A decoupled selection is marked "not modelled".
- **Treatment cost.** No cost metric is defined. Prescription volume is equal by construction: one drug per quarter (`Discrete(n_drugs)`, toy.py:129) over 40 quarters. Keeping the phrase in the claim sentence is the owner's call.
- **Code.** `experiments/score_line_b.py` lands in the val commit, tested on synthetic reports and pinned by SHA-256. It sits outside VAL_CODE_PATHS, so nothing is written after val.
- **Hostile question.** "Which single number decides, and was its direction fixed?"

**D7. Test sizing**
- **Choice.**
  - s is the SD over the 10 val seeds of the per-seed d, pairing OC-SAC's chosen row with SAC's on the same seeds. That pairing captures the correlation between the agents directly, so no rho is assumed; rho is printed as descriptive only.
  - s_up = s·√(9/χ²₀.₂₀,₉), the 80% upper limit on s.
  - n is the smallest n ≥ 10 with n ≥ ((t₀.₉₅,ₙ₋₁ + t₀.₉₀,ₙ₋₁)·s_up/0.01)², which is two one-sided tests (TOST) at 80% power when the true difference is 0. That target bounds two-sided superiority power at δ = m.
  - n is capped at 40, which is 80 pair jobs, two waves on one 40-core node; the three launches together use 120 of the 300 test seeds. If capped, the frozen file states the power at 40.
  - The companions use the same n. 10 evaluation episodes per policy, the count s was measured at.
- **Code.** val_selection.py prints s, s_up and n.
- **Hostile question.** "Was n sized before the test, from a variance that is not optimistic?"

**Conflicts resolved**
1. decisions/2026-11-28.md:1769 (matched construction) against :1771 and the tooling (17 free candidates): the tuned contrast is free, and the matched arms match the whole configuration.
2. decisions/2026-11-26.md:452 ("check of the mean-field prediction") against CLAUDE.md's claim and the later lifted-pause rule (decisions/2026-11-28.md:969, "only the sequential test with learned agents"): d is the primary and the prediction check is a hashed secondary.
3. "Every test seed also runs each agent at the other's temperature" against one launch per preregistration and the no-reuse check: companion preregistrations on disjoint seeds.
4. CLAUDE.md "at equal treatment cost" against the scope outcome dropping it: neither is done (the D6 treatment-cost line); the wording goes to the owner.
5. Operations-outcome step-2 launches against the step-1 L* reports: the L* reports, so no new dev spend.

**Strongest objection.** Pooling the two noise levels mixes in 0.2, where L* was never qualified, so the primary may partly measure under-training. Not fatal: both agents share L*, seeds and episodes, the selection optimised this same pooled quantity, and each level is reported on its own.

**What would show this is wrong:** the noise-0.2 component dominating s; n hitting the cap; U - R at 0.2 falling below 0.02; test runs diverging at a rate the step-1 limit a(n) did not anticipate.

**Prior work.** Browne's 1995 upper-confidence-limit sizing from a pilot (secondary sources only); Agarwal et al. 2021 (IQM, probability of improvement) and Jordan et al. 2020 (per-algorithm tuning), cited from memory, not checked; Sim and Lewis, Journal of Clinical Epidemiology 2012 (https://pmc.ncbi.nlm.nih.gov/articles/PMC4876429); Whitehead et al., Statistical Methods in Medical Research 2016 (https://journals.sagepub.com/doi/full/10.1177/0962280215588241). No preregistered RL comparison with a separate matched-temperature arm found.

**Files to change:** experiments/val_selection.py, experiments/check_dev_protocol.py, tools/launch_val_selection.sh, experiments/train_agent.py, pending/2026-11-29-line-b-prereg-draft.yaml.
