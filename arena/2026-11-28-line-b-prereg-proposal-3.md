# Proposal 3: the line-B preregistration's open fields D1-D7

**D1. Matched curve.**
- **Choice:** two layers.
  - (a) The full val table is reported as the matched-temperature curve, one per critic construction. It is descriptive only: the selected points carry selection bias.
  - (b) Each agent X's selection defines a matched arm M_X. In M_X both agents train at X's temperature and X's critic construction (`--set` only). A learned selection is replaced by a fixed α equal to the median last-window α that `val_selection.py` prints.
- **Seeds:** the tuned arm uses seeds 1000..1000+n−1, M_OC-SAC uses 1100.., and M_SAC uses 1200... Each arm is its own preregistration file, and the owner freezes all three in one commit. The two matched files carry the primary file's SHA-256.
- **Special cases:**
  - If both agents select the same configuration, there are no matched launches.
  - If an agent's learned selection has no completed run, there is no α to match. The verdict is then "entropy space and temperature level not separated".
  - The design outcome's Holm verdict rule applies unchanged.
- **Code:** none in the training code. The existing seed-reuse and one-launch-per-file checks stay untouched.
- **Answers:** "Is the gap entropy space, or just temperature level?"

**D2. No-c cells.**
- **Choice:** they run in val but are never selectable. Both rows are printed as descriptive within-agent rows, with no "chosen" line and no matched-α line.
- **Why:** they are 2 candidates, not the CLAUDE.md set. Dropping them means changing both the launcher and the selection script, which read the full design. Keeping them changes only a printout.
- **Code:** `experiments/val_selection.py` lines 229-235 skip no-c; update the tests.
- **Answers:** "Did you tune on the condition you didn't test?"

**D3. Critic construction.**
- **Choice:** each agent takes the lowest mean among all 17 candidates, as the tooling already does (CLAUDE.md per-agent rule). Construction is treated like temperature. Matched construction, which `decisions/2026-11-28.md` line 1769 requires, applies to the matched arms. If the two agents' constructions differ, the tuned verdict says so.
- **Code:** none.
- **Answers:** "Did OC-SAC win on a better critic rather than a better entropy?"

**D4. Exclusions.**
- **Runs:** none are excluded. Diverged runs are imputed, as already decided.
- **Floor:** at each noise level, U − R must exceed 2m = 0.02 (uniform minus the every-quarter replanner, baselines only).
  - At val: `val_selection.py` refuses before printing any agent row, which stops the line for a new dated file.
  - At test: the scorer checks first, and a failure gives "not tested".
- **Ceiling:** none. If both agents reach R, equivalence is the correct reading, and a ceiling exclusion would turn it into "not tested".
- **Code:** `val_selection.py` lines 154-157, threshold 0.02 instead of 0, plus a test.
- **Answers:** "Was the margin meaningful against the achievable range?" Here m is at most half of it.

**D5. Step 2.**
- **Scope:** `check_dev_protocol.py step2` runs on the 19 reports at L* only. Its checks belong to the training length actually used. Learned temperatures at shorter lengths have not settled by design, and longer lengths are unused.
- **Code:**
  - Implement the missing downward test (`widen_downward` when either agent's mean class entropy at fixed 0.01 is above 0.1 log M).
  - Make `tools/launch_val_selection.sh` refuse it.
  - The divergence FAIL stays strict. No rule changes while step 1 runs.
- **If widening fires:** no val under this file. Add α = 10 or 0.003 identically for both agents, requalify on dev in a new design, and report Claim B as not measured by the deadline.
- **Answers:** "Did the grid bracket both agents' optima?"

**D6. Hypothesis and decision rule.**
- **Hypothesis (H-tuned):** OC-SAC at its val selection has a lower stochastic expected failure rate than SAC at its own.
- **Quantity:** d_s for each test seed s is the mean over noise 0 and 0.2 of (OC-SAC − SAC). A diverged run takes the pooled worst over both agents. This is the estimand the selection optimised.
- **Verdicts, in order:**
  - "not tested", by the bias bound on val or the D4 floor;
  - "lower" if the upper end of the 95% t-interval is below 0, or "higher" if its lower end is above 0;
  - "equivalent" if the 90% interval lies inside (−m, m);
  - if "lower" and "equivalent" both hold: "lower, by less than m";
  - otherwise "inconclusive".
- **Reported but given no verdict:**
  - each noise level separately, with the note that L* is qualified at noise 0 only;
  - the two-level bootstrap interval, IQM, probability of improvement, and runs learned (Clopper-Pearson);
  - d minus the mean-field prediction (`predict_entropy_gap.py`, pinned by SHA-256). It is "not predicted" for a decoupled selection, which the predictor does not model.
- **"At equal treatment cost":** stated as not tested. Both agents give one drug per quarter by construction (`ocmdp/envs/toy.py`:129), and no per-drug cost exists in any file. The final wording is the owner's.
- **Code:** a new `experiments/score_line_b.py` with tests, committed in the val commit and pinned by hash. It is outside `VAL_CODE_PATHS` and refuses until every arm's report is present.
- **Answers:** "Is there one test with nothing left to choose, and can a null be stated as equivalence?"

**D7. Sizing.**
- **Rule:**
  - On val, take the 10 noise-pooled paired differences between the two selected rows (pooled-worst imputation) and their SD, s_d.
  - Inflate it: σ_u = s_d·√(9/χ²₀.₂₀,₉) = 1.293·s_d.
  - n is the smallest value in [10, 100] with m√n/σ_u ≥ t₀.₉₅,ₙ₋₁ + t₀.₉₀,ₙ₋₁ (about 80% TOST power at a true difference of 0; Julious 2004).
  - If no n up to 100 qualifies, n = 100 and the stated power goes into the file.
- **Cap:** three disjoint blocks have to fit in the 300 test seeds. All arms use the same n.
- **ρ:** the observed ρ is reported. s_d already contains it, and the inflation factor allows for estimating it from 10 seeds.
- **Test episodes:** 100 per policy, the same for every arm. This sizing is conservative, because val's spreads include 10-episode noise.
- **Code:** add a sizing block to `val_selection.py`, plus a test.

**Conflicts resolved**
1. CLAUDE.md's per-agent selection against "paired contrast always at matched construction" (`decisions/2026-11-28.md`:1769): CLAUDE.md governs the tuned arm, and the decision line governs the matched arms.
2. The design outcome's "every test seed also runs" against the test path refusing reused seeds and a second launch per file: disjoint seed blocks. Each contrast is still paired within itself, and the Holm rule only needs each contrast's own interval.
3. "Check of the mean-field prediction" (`decisions/2026-11-26.md`:452) against the CLAUDE.md claim text and the later per-agent, decoupled-critic tuning: H-tuned is primary and the prediction secondary. A primary on the prediction would also sit on the possibly pre-empted theory half.
4. "At equal treatment cost" in CLAUDE.md:5 against the scope outcome dropping it: stated as not tested.

**Strongest objection:** three files could read as getting around "one run per preregistration". Not fatal: the arms are frozen together before any test data, each runs once on fresh seeds, and the scorer needs all of them. The owner's call.

**What would show this proposal wrong:**
- A dev timing of the every-quarter replanner over 100 episodes (under 10 minutes) that turns out heavy: the episode count is then wrong.
- s_d so large that n sits at 100 with low power: the test is then underpowered by design.
- A selected learned configuration with no completed run: its matched arm cannot run.

**Prior work:** Colas et al., seed-count power analysis (https://arxiv.org/abs/1806.08295); Colas et al., test comparison (https://arxiv.org/pdf/1904.06979); Eimer et al., ICML 2023, separate tuning and test seeds (https://proceedings.mlr.press/v202/eimer23a.html); EMA CPMP/EWP/482/99, one interval for superiority and equivalence; Agarwal et al. 2021, IQM and probability of improvement (cited, not fetched). No preregistered RL comparison found that pairs a tuned arm with a matched-temperature arm.

**Files to change:** experiments/val_selection.py, experiments/check_dev_protocol.py, tools/launch_val_selection.sh, and a new experiments/score_line_b.py.
