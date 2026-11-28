# Occupancy-coupled MDPs: what was tested and what came out, 29 November 2026

Draft for the owner. Every number below is read from a file under `runs/` and cited by path; the claim sentences are the preregistered or approved ones and are worded by the owner. Run-auditor and adversarial-reviewer reviews are required before any of it is used; the reviews so far, and what changed because of them, are in `decisions/2026-11-28.md`. Three disclosures (D1, D4 and the verdict wording below) were revised after the owner's approval of 05:40 and are re-approved by the owner before use.

## 1. Summary

The project builds a class of MDPs whose transition kernel depends on the agent's own action history through an exponentially weighted occupancy of past prescriptions (memory `lam`, delay before prescribing becomes selection pressure, resistance noise `sigma`), with antibiotic stewardship as the running example. Two lines of work were planned: (A) a blind reduced theory of where committed open-loop planning stops beating myopic feedback as noise grows, tested on held-out instance settings; (B) a comparison of entropy over resistance-mechanism classes (OC-SAC) with entropy over drugs (SAC) at equal treatment cost.

What stands on 29 November:

- **Claim A's one preregistered held-out test is inconclusive.** "On these 40 held-out lines the test was inconclusive at n = 100 episodes per cell: E − E_null 95% interval [−0.0410, 0.0237] contains 0; the resolution on D was 0.707 SD* / Delta_min = 4.12." (`runs/claim_a/2026-11-27-claim-a-boundary-kappa-3/primary.json`, `resolution.json`), used only with the disclosures D1–D5 of section 3.1.
- **Line B produced no comparison.** Its dev-tier convergence check (step 1) ended UNDECIDED at both instances (`runs/dev_protocol/step1_20261128_check.txt`), and the comparison is paused under a prior-art hit. The headline claim, entropy over mechanisms against entropy over drugs at equal treatment cost, is **not measured before the deadline**.
- **The published drug-cycling result the ladder starts from was not reproduced**: "Rung 1 not reproduced: the published result is not specified precisely enough to fix a reproduction target." (`experiments/repro/weaver2024/VERDICT.md`).
- The planner-only results on the toy environments stand as audited in `README.md`.

## 2. The setting, in brief

- Kernel `P(s' | s, a; mu_t)` with `mu_t = (1 − lam) Σ_k lam^k d_{t−k}` and selection pressure `Phi(mu) = mu @ C` through a cross-resistance matrix `C` (`ocmdp/core/`). Instances are sets of drugs falling into mechanism classes; the dev and held-out maps use class sizes (2, 2), horizon 40 quarters.
- Policies compared in the phase diagrams: uniform mixing, myopic greedy, a committed plan from the full-information planner (`planned-once`), and the same planner replanning every 4 or every 1 quarter (`experiments/sweep_phase_diagram.py`). Under noise the planner is not a bound; the replanning variant is the reference and the committed plan is the noise-free planner.
- Seeds come in three tiers (`seeds.yaml`): dev 0–99, val 100–199, test 1000–1299. Evaluation episodes follow the tier. Both held-out reports use the first 100 test-tier episodes, on which a lost `-kappa-2` launch had started; no value from it was written or seen (section 3.1, D5).

## 3. Results

### 3.1 Claim A: the blind phase boundary, held-out test (preregistered, confirmatory)

**Design, fixed before any held-out value existed.** The contrast is `planned_once_minus_greedy` (positive means greedy fails less); its crossing along `sigma` on each (delay, lam) line is the quantity predicted. A blind derivation, sealed from every map, delivered per-line crossing predictions at the dev setting and at two held-out settings (kappa doubled to 0.2; delta doubled to 0.1) on 2026-11-26, hashed (`predictions/claim-a-2026-11-26/stage2/`). The theory-free null carries each dev line's measured crossing to the held-out settings unchanged (`experiments/null_phase_predictions.py`). The scorer censors measured and predicted crossings to the resolvable grid [0.1, 0.4], takes E, the median over the 40 held-out lines of |log(sigma_hat / sigma_pred)|, and reports the 95% percentile interval of D = E − E_null over 10 000 joint episode resamples (`experiments/score_phase_predictions.py`). The decision rule, fixed by arena before the test (`arena/2026-11-27-claim-a-rule-outcome.md`, `preregistrations/2026-11-27-claim-a-boundary-kappa-3.yaml` and `-delta-3.yaml`): the hypothesis is upheld if the interval's upper bound is below 0, refuted if its lower bound is at or above 0, and the test is inconclusive otherwise. n = 100 evaluation episodes per cell, from a formula on the dev map's spreads (the cap bound). One test-tier launch per setting on the claim platform, after a dev-map rerun reproduced the pinned map bitwise (`runs/phase/phase_20261127_195120_15916.json` against `runs/phase/phase_20261126_184038_27744.json`).

**The preregistered sentence** (approved by the owner, `decisions/2026-11-28.md`):

> On these 40 held-out lines the test was inconclusive at n = 100 episodes per cell: E − E_null 95% interval [−0.0410, 0.0237] contains 0; the resolution on D was 0.707 SD* / Delta_min = 4.12.

It is used only with the disclosures D1–D5 below.

- **D1, r is a first-order bound, not an achieved precision.** The sentence's "the resolution on D was" is the preregistered template's wording; r = 4.12 = 0.707 × SD* / Delta_min with SD* = 0.1033 and Delta_min = 0.0177 is the preregistration's first-order worst-case bound on the 95% half-width of D in log-ratio units under assumptions A1 (held: 0 of 160 held-out cells had a paired SD above the dev map's largest) and A2 (not checked). It is larger than the full width of the D interval (0.0647). r is first-order: at SD* the preregistered cell half-width (0.1984 SD*) exceeds Delta_min, so r is not guaranteed as a bound there and says nothing about the precision achieved (`runs/claim_a/2026-11-27-claim-a-boundary-kappa-3/resolution.json`, `descriptives.json`).
- **D2, censoring.** Lines whose crossing is placed at 0.1, the lower censoring bound: measured 20, theory 19, null 26; inside the grid: 20, 21, 14; at the upper bound: 0, 0, 0. Errors that are 0 only because both sides were censored alike: theory 19, null 20. The median is 0 by construction at 21; that was not reached (`descriptives.json`, `censoring`).
- **D3, the margin.** Median error E = 0.00487, 95% interval [0.00182, 0.0364], against the margin log √2 (0.3466). The null scored as if it were the theory has E_null = 8.18e-05, 95% interval [0.000737, 0.0543], also within the margin; its point value lies below its own interval; so the margin clause carries no predictive content (`primary.json`; `secondary.json`, `null_as_theory`). 19 theory and 20 null errors are 0 by same-side censoring, so E is the mean of the two smallest non-zero theory errors (0.00310 and 0.00665) and E_null half the smallest non-zero null error (0.000164).
- **D4, per setting, described and not interpreted.** These carry no verdict and are not a comparison of theory with null. At kappa 0.1, delta 0.1: E = 0, 95% interval [0, 0]. At kappa 0.2, delta 0.05: E = 0.0204, 95% interval [0.00939, 0.0784] (`secondary.json`). Per-setting E_null has no interval in the file and per-setting D is not preregistered; neither is reported. Each setting's 20 lines share one joint bootstrap with the other 20.
- **D5, mandatory statements.** The replication unit is 100 episodes, not 40 independent lines; the per-line errors and the 160 cell intervals (`descriptives.json`, `cells`) are 95% marginal, unadjusted, descriptive. One earlier launch under the superseded `-kappa-2` file (`runs/phase/launches/phase_20261127_184511_28144.json`) was lost: its guard's shell ended within about 40 s of the 18:45:10 launch and its sweep at 19:02:44 on a KeyboardInterrupt of unestablished source; no report, no value seen. The same episodes, eval_seed(1000 + e) for e = 0..99, were reused under `-kappa-3` with the owner's leave (the preregistration's `episode_seeds`). The derivation assumed 20 evaluation episodes against 40 for the dev map and 100 for the test. rtx-1 is matched by label only. The result holds for these 40 lines at these two settings only. Rung 1: "Rung 1 not reproduced: the published result is not specified precisely enough to fix a reproduction target."

The 40 per-line crossings and errors are in `primary.json` and `secondary.json`, 95% marginal, unadjusted, descriptive; under an inconclusive verdict they are not counted by direction or by which error is smaller.

### 3.2 Line B, step 1: the training-length check (dev tier, diagnostic)

Six launches at fixed temperature 0 on dev seeds 0–4, class sizes (2, 2) and (8, 5, 4, 2, 1), at 12 000, 24 000 and 48 000 decisions (`runs/train/train_20261126_*.json`, named in `decisions/2026-11-26.md`). At temperature 0 the two agents train to the same parameters by construction (identical final weight hashes in every pair), so this compares nothing between them: the paired difference is 0 with zero spread in every report (`summary["0.0"]["oc-sac minus sac (paired by seed)"]`). The checker (`experiments/check_dev_protocol.py step1`, with `runs/planner/planner_20261126_021418_39820.json` as reference; its output of 28 November is stored as `runs/dev_protocol/step1_20261128_check.txt`) classes each length step by the 95% t-interval of the change in g = (uniform − agent) / (uniform − every-quarter replanner):

| Instance | Step | mean d | 95% interval | learned (g > 0.5) | class |
|---|---|---|---|---|---|
| (2, 2) | 12k → 24k | +0.241 | [−0.171, +0.652] | 3 → 4 of 5 | INCONCLUSIVE |
| (2, 2) | 24k → 48k | +0.051 | [−0.022, +0.125] | 4 → 4 | INCONCLUSIVE |
| (2, 2) | 12k → 48k | +0.292 | [−0.187, +0.771] | 3 → 4 | INCONCLUSIVE |
| (8, 5, 4, 2, 1) | 12k → 24k | +0.158 | [+0.006, +0.310] | 5 → 5 | INCONCLUSIVE |
| (8, 5, 4, 2, 1) | 24k → 48k | +0.022 | [−0.0057, +0.0501] | 5 → 5 | INCONCLUSIVE |
| (8, 5, 4, 2, 1) | 12k → 48k | +0.180 | [+0.008, +0.352] | 5 → 5 | INCONCLUSIVE |

Classes: EQUIV when the interval lies inside (−0.05, 0.05), RISING when its lower end is at least 0.05, DECLINING when its upper end is at most −0.05, otherwise INCONCLUSIVE. Verdict: STOP, both instances UNDECIDED; no training length is qualified. The agents' expected failure rates per decision (mean ± 95% half-width over 5 seeds, with the interquartile mean; the uniform and replanner rates are means over the report's evaluation episodes, not over seeds; `summary["0.0"]` of each report): (2, 2): uniform 0.3891 ± 0.0030, every-quarter replanner 0.3453 ± 0.0036; agents 0.3678 ± 0.0232 (IQM 0.3659) at 12k, 0.3573 ± 0.0198 (0.3511) at 24k, 0.3550 ± 0.0196 (0.3485) at 48k; learned counts 3, 4, 4 of 5 (`step1_20261128_check.txt`). (8, 5, 4, 2, 1): uniform 0.2508 ± 0.0038, replanner 0.1263 ± 0.0030; agents 0.1532 ± 0.0228 (0.1537), 0.1335 ± 0.0055 (0.1322), 0.1307 ± 0.0022 (0.1305). The EQUIV bound at n = 5 (|d| < 0.05) is derived; the spread was not set in advance.

**The comparison of OC-SAC with SAC was not run.** It is paused under prior-art hits filed on 26 November, not promoted and not cited here. No training length was qualified for the no-c condition, and the no-c confound is open.

### 3.3 Rung 1: the published drug-cycling result

"Rung 1 not reproduced: the published result is not specified precisely enough to fix a reproduction target." (`experiments/repro/weaver2024/VERDICT.md`). The pinned code is read, not run; the figure mixes normalised and raw scales, the commit that produced it is unknown, and the committed harness, as read, would not run to completion against the pinned code; it was not executed. Rungs 2 and 3 are therefore not stood on, and no comparison against prior work on shared ground is claimed.

### 3.4 Planner-only results on the toy environments (audited, `README.md`)

From `runs/vv/vv_20261025_201416_713126_29699.json`, as audited line by line against that file on 27 November (`decisions/2026-11-27.md`): on TwoDrug, replanning every 4 quarters from the state reached, against committing to the best rotation in advance, had paired reductions in expected failure rate per decision of +0.008 [0.002, 0.014], +0.031 [0.018, 0.044] and +0.054 [0.014, 0.094] at sigma 0.1, 0.2 and 0.4, over 20 seeds (exact Student-t; exploratory, the seed count was not fixed in advance; no interquartile mean or probability of improvement is computable from the stored aggregates; at sigma 0.4 the reductions spread widely, SD 0.086 against a mean of 0.054, so that interval relies on the t-approximation). At sigma 0 a deterministic 13-quarter rotation and the planner gave 0.3467 and 0.3466 per decision at one planner seed, deterministic values with no interval; no comparison was made. Within-class mixing changes nothing by construction (an implementation check).

### 3.5 Exploratory, not preregistered

- **Horizon ablations** at 20 and 80 quarters ran (`runs/phase/phase_20261128_044009_41932.json`, `phase_20261128_051249_5276.json`; dev tier, planner-only); their values were read before any rule cleared review; no `runs/` file analyses them; none is reported.
- **Agent diagnostics** logged per run in the six step-1 reports (`critic`, `gap_attribution`, `policy_entropy`, temperature and entropy paths) describe training lengths the step-1 check did not qualify; they are never an agent-against-agent comparison.

## 4. What the claims ladder licenses

1. Reproduce: the rung-1 sentence, quoted; no discrepancy size exists, since no target could be fixed.
2. Control: not stood on; rung 1 was not reproduced. Step 1 is a dev-tier length check on this project's instances, not a control: it trained both agents at temperature 0, where they are identical by construction, and compared nothing.
3. Bridge: not stood on.
4. Parity: not stood on; "outperforms the strongest baselines that could be constructed" is not said.
5. Confirm: not stood on for any learned agent. Claim A is planner-only and sits beside rung 1; its preregistered test licenses its sentence with D1–D5 only.
6. Release: not stood on.

The headline claim is not measured before the deadline.

## 5. Existing work

The published drug-cycling DQN result (PNAS 2024) could not be reproduced to a fixable target; its delay is in the observation, ours in the action's effect. Prior art, comparators and unread sources in the gathered material are not cited until promoted.

## 6. Limitations

- Whether the inconclusive verdict follows from the design (19 of 40 lines at the lower censoring bound for measurement, theory and null, D2 and `descriptives.json`; a sigma grid that starts at 0.1) was not tested; no known-effect calibration was run.
- The percentile bootstrap of censored medians, which also gives the primary D interval, has no established coverage; E_null's point value lies below its own interval.
- Assumption A2 was never checked; r is a first-order bound, not guaranteed at SD* (D1).
- The same 100 test episodes were used by a lost launch and its rerun.
- The derivation assumed 20 evaluation episodes.
- The platform fingerprint of the phase reports is a label.
- The planner's budget (steps and restarts) was not matched across horizons in the ablations.
- Not taken from the area-chair review: the perfect-information bound, the best open-loop schedule under noise, a second held-out family, PPO and DQN at parity.
- Rung 1 not reproduced; rungs 2–4 not stood on; no learned-agent comparison of any kind.

## 7. Next preregistrations (future work, not run)

- **Claim A, second family.** Each change below was formed after this test's held-out values were read and is labelled so; no line is dropped for where this test measured it. Choose settings by a pre-run gate on the count of lines where the blind theory and the theory-free null disagree by more than log √2, computed by a script from new blind predictions and the pinned dev map; extend the grid to sigma 0.025 and 0.05; consider a continuous skill score against the null in place of the censored median; calibrate the bootstrap on a known-effect construction before unblinding. The candidate list of 28 November included horizons 20 and 80 at the dev kappa and delta, whose dev-tier maps were read on 28 November, so a family drawn from them would not be blind to its outcome; they are removed from the candidates. The feedback-versus-myopia figure from the logged maps (`value_of_feedback`, `greedy_regret`, `planned_once_minus_greedy` side by side) is not made; it would be an analysis added after unblinding.
- **Line B, new step 1.** Temperatures above 0 (the temperature-0 reports cannot serve any comparison), both conditions, lengths {12k, 24k, 48k}, 30 dev seeds, a two-look bound at alpha 0.025 per side; then the val sweep and one test per preregistration, with the comparators above tuned at parity, from their published configurations once promoted from the gathered material.

## 8. Reproducibility

Commits: the merge `17432da` and its follow-ups through `4a60634`; the preregistrations and approvals at `32485a9`; every pin recomputes with `experiments/claim_a_gate.py pins`. Scoring: `experiments/claim_a_gate.py score` with the two held-out reports, then `experiments/claim_a_descriptives.py`. Step 1: `experiments/check_dev_protocol.py step1` on the six reports. The full test suite (395 tests) ran clean on the owner's machine on 28 November; the count is a software fact, not a run. Decisions, arenas and gathered material are under `decisions/`, `arena/` and `inbox/`.
