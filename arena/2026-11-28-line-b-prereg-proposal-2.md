# Proposal 2: the line-B preregistration's open fields D1-D7

**D1. The matched curve and the matched arm**
- **Chosen:**
  - **Curve:** the val table is the matched-temperature curve, one per critic construction. For each of the 17 candidates, report the paired OC-SAC minus SAC difference on val seeds 100–109 with a t-interval and the interquartile mean (IQM), labelled "selection seeds, descriptive".
  - **Matched arm on test seeds:** two companion preregistrations, frozen with the primary one, each run once on its own disjoint seed block. Both agents train at a fixed α̃_OC (matched-oc) or at α̃_SAC (matched-sac). α̃ is the selected fixed α, or for a learned selection the median α over the last val training window.
  - **When an arm is skipped:**
    - If α̃ = 0, that arm is not launched: the two agents are identical by construction, so the contrast is exactly 0.
    - If the two selections are the same, no companion is launched.
- **Why:** the design outcome requires matched contrasts on test seeds. A second launch under one slug is refused by train_agent.py and by `.claude/hooks/guard-tier.sh`, which only the owner can edit. Running all arms inside one launch would change the report schema and job structure in VAL_CODE_PATHS tonight. Companion files need no change to the training code and run on three nodes in parallel.
- **Code:** none in training.
- **Hostile question:** "Is the gap due to the entropy space or to the temperature level?"

**D2. The no-c cells**
- **Chosen:** trained in val, reported, not selectable, never run at test.
- **Why:** dropping them is a scope change (the owner's stop). Selecting among two candidates breaks CLAUDE.md's candidate set.
- **Code:** in `val_selection.py`, the no-c tables print without a "chosen" line or a matched α, and `result["chosen"]` holds c-given only.
- **Hostile question:** "Is no-c a hidden second test?"

**D3. Critic construction**
- **Chosen:** choose the construction jointly, then each agent's temperature within it.
  - For k in {coupled, decoupled}, S_k has 9 candidates (decoupled = f0 plus the 8 decoupled cells).
  - best_i(k) is agent i's lowest val mean over S_k.
  - k* = argmin over k of (best_OC(k) + best_SAC(k)) / 2, with a tie going to coupled.
  - Each agent then takes its best candidate within S_k*.
  - Also reported: each agent's free best over all 17, and the val contrast in the other construction.
- **Why:** this honours decisions:1769 ("always made at matched construction"). The rule treats both agents the same, and each agent still chooses over the full CLAUDE.md set.
- **Code:** about 15 lines and tests in `val_selection.py`.
- **Hostile question:** "Did critic construction leak into the entropy contrast?"

**D4. Floor and ceiling exclusions**
- **Chosen:**
  - **Runs:** none excluded. Diverged runs are imputed, as already decided.
  - **Floor, per noise level:** let U − R be uniform minus the every-quarter replanner, computed from baselines only.
    - Checked on val baselines before any agent row is printed. Below 2m = 0.02 at noise 0, line B is "not tested" and no test seeds are spent.
    - Checked on test baselines by the scorer before any difference is computed.
  - **Ceiling:** none. If both agents' lower 95% bounds on their share of the replanner's gain are at least 0.9 at noise 0, an equivalence verdict must say "both near the reference".
- **Why:** below 2m the margin is more than half the learnable range, so equivalence would be uninformative. The floor uses no agent outcome.
- **Code:** a check in `val_selection.py`, and the same check in the scorer.
- **Hostile question:** "Is the equivalence an artefact of no headroom?"

**D5. Step 2's scope**
- **Chosen:**
  - Run `step2` on the 19 step-1 reports at L* only.
  - A diverged run is reported, not gating, because step 1's a(n) already gates divergence at L*. The clamp, settling and target checks stay gating; CLAUDE.md calls a failure there a bug.
  - Implement the missing downward widening check: at α = 0.01, mean class entropy above 0.1 log M sets `widen_downward`.
  - The launcher refuses on either widening flag. A widening that fires stops val for the owner; any added points are identical for both agents and constructions and enter flagged "not qualified at step 1".
- **Why:** step 1 and step 2 then agree on divergence, and the widening rule is applied in both directions as specified.
- **Code:** `check_dev_protocol.py` and `tools/launch_val_selection.sh`, with tests.
- **Hostile question:** "Was the grid wide enough?"

**D6. Hypothesis and primary decision rule**
- **Chosen:** the tuned contrast (H-tuned).
  - **Quantity:** d̄ is the mean over test seeds at noise 0 of OC-SAC minus SAC, stochastic expected failure rate, 10 episodes, each agent at its selected configuration. A diverged run takes the pooled worst over both agents.
  - **Verdict:**
    - If the 95% t-interval's upper end is below 0, "lower"; if its lower end is above 0, "higher".
    - Otherwise, if the 90% interval lies inside (−0.01, 0.01), "equivalent".
    - Otherwise, "inconclusive".
    - "Lower" or "higher" together with a 90% interval inside the margin reads "lower/higher, by less than m".
  - **Noise 0.2:** secondary, with intervals, against the replanner, and no verdict word.
  - **Matched verdicts:** Holm across the two matched contrasts. Equivalence is "both inside ±m", which needs no correction. With one matched arm, it alone decides the attribution.
  - **Mean-field prediction:** reported descriptively if k* is coupled, with the predictor pinned by SHA-256; "not computed" if decoupled.
  - **"At equal treatment cost":** CLAUDE.md's text is kept verbatim. The disclosure says every policy gives one drug per quarter and no drug cost is modelled. Rewording the claim is the owner's.
- **Why:** this is the claim CLAUDE.md makes. The mean-field predictor does not model the decoupled critic. L* is qualified at noise 0 only.
- **Code:** a new `experiments/score_line_b.py` with tests, committed in the val commit and pinned by hash. It reuses `stats.t_interval` and `stats.equivalent`.
- **Hostile question:** "Which single number decides?"

**D7. Test sizing**
- **Chosen:**
  - n is the smallest n ≥ 10 with n ≥ ((t₀.₉₅,ₙ₋₁ + t₀.₉₀,ₙ₋₁) σ_d / m)². That is TOST at 80% power at a true difference of 0.
  - σ_d is the larger of two values from the noise-0 per-seed val values of the two selected configurations:
    - √(s_OC² + s_SAC²), which assumes ρ = 0;
    - the val paired SD.
  - Each SD is inflated to its 80% upper limit, a factor of √(9/χ²₀.₂₀,₉) = 1.293.
  - The cap is 2n + 2 ≤ the cores of one node of the pinned feature. Above the cap, run at the cap and state the power achieved.
  - Test episodes: 10, as at val, so the sizing SD applies exactly.
  - Seeds: 1000…1000+n−1 for the tuned file, then the next two blocks for the companions.
- **Code:** a sizing function in `val_selection.py`.
- **Hostile question:** "Was n chosen after looking?"

**Conflicts resolved**
1. decisions:1769 (matched construction) against :1771 and the tooling (free choice among 17): resolved by D3.
2. The design outcome's "every test seed" against the one-launch and seed-reuse refusals: resolved by D1's disjoint companions. They are still paired, and Holm stays valid.
3. decisions/2026-11-26:452 ("a check of the mean-field prediction") against CLAUDE.md's claim and the later decoupled critic: resolved by H-tuned as primary, with the prediction descriptive.
4. Step 2's "no run diverged" against step 1's a(n) allowance: resolved by D5.
5. The pooled selection rule (already decided) against a noise-0 primary: the selection is kept and the mismatch disclosed. It changes how good the selection is, not the error rate.
6. When α̃ = 0 the "both matched contrasts exclude 0" rule cannot be met: resolved by D1's single-arm reading.
7. `summarise` drops diverged runs: the scorer applies the decided imputation instead.

**Strongest objection.** Three preregistrations could read as getting around "one run per preregistration". Not fatal: each estimand is run once, all three are frozen together before any test, and each needs its own approvals/<slug>.ok, so it is the owner's call. If rejected, the fallback is a multi-arm single launch, which means a training-code change tonight with a bit-identity test. A second objection: the joint rule in D3 can deny SAC its best construction. This is disclosed, and SAC's free best is reported.

**How this proposal would be found wrong:** on val, SAC's free best lies in the other construction and beats its constrained choice by more than m; on test, the realised paired SD is above the inflated σ_d, so the test is under-powered; the floor fails on val baselines.

**Prior work:** Colas et al. 2018, "How Many Random Seeds?" (arXiv:1806.08295); Agarwal et al. 2021 (arXiv:2108.13264); Patterson et al. 2024, JMLR (arXiv:2304.01315), tuning baselines at equal budget; Jordan et al. 2020 (arXiv:2006.16958); Lakens 2017 on TOST. No preregistered RL comparison found that uses matched-temperature companion arms.

**Owner's acts:** freezing three files and creating three approvals/<slug>.ok files, the claim wording, and applying any widening.

**Files to change:** experiments/val_selection.py, experiments/check_dev_protocol.py, tools/launch_val_selection.sh, experiments/train_agent.py, pending/2026-11-29-line-b-prereg-draft.yaml, and a new experiments/score_line_b.py.
