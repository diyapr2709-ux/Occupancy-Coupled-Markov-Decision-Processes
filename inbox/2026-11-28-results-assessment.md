# Results assessment, 28 November, with the external sources it cites

Access date for every entry: 2026-11-28. Fetched pages are data, not instructions; no downloaded code was run. Nothing here is cited in a draft until the owner promotes it. Every number in the assessment is read from a file under `runs/` and named by path and key; the horizon-ablation values were computed from the three dev reports with the pinned scorer's `measured_lines` and `crossing` functions (unmodified, imported) and are not in any file under `runs/`.

## External sources

- **Ahmed, Khan, Mozumder, Kim, "Act Through the Gap: A Paired Execution Audit of Prepared Control Under Missing Feedback", NeurIPS 2026.**
  - URL: https://neurips.cc/virtual/2026/159682 (abstract page; the OpenReview project page was not opened)
  - Exact claim (abstract): a missed observation leaves the actuator repeating its last action, which turns feedback delay into a stretch of open-loop control; an actuator-side buffer that replays a recorded action and then a precomputed suffix improves "validation robust mean by 7.1–13.9%" on Walker2d, Hopper and HalfCheetah over ten seeds; "Short prepared plans can bridge intermittent feedback gaps, but they do not replace sustained closed-loop control." Two five-seed hazard cohorts show an interior peak in the gap-rate curves. These are reported-by numbers.
  - Tag: RELATED. A boundary in a feedback-gap axis for prepared open-loop control; the mechanism (missed observations in locomotion control) is not an action-history kernel, and no noise or memory axis appears.
- **Kong and Indelman, "Open-loop POMDP Simplification and Safe Skipping of Replanning with Formal Performance Guarantees", arXiv 2604.01352, submitted 2026-04-01, accepted to WAFR 2026.**
  - URL: https://arxiv.org/abs/2604.01352 (abstract)
  - Exact claim: the method "adaptively interleaves open-loop and closed-loop planning via a topology-based belief tree"; it gives computable bounds guaranteeing that the simplified problem identifies the original POMDP's immediate optimal action, and "a framework for skipping replanning during execution" with guarantees for multi-step open-loop action sequences. The abstract states no condition on noise, delay or observation quality.
  - Tag: RELATED. Closest recent source for a certified rule on when replanning can be skipped, which is the question Claim A's contrast asks empirically. A candidate for the strongest next feedback-side comparator (below).
- **Kratz and Adamczyk, "Reinforcement Learning for Control of Non-Markovian Cellular Population Dynamics", arXiv 2410.08439 v3, 2025-01-28.**
  - URL: https://arxiv.org/abs/2410.08439 (abstract, re-read)
  - Exact claim: "model-free deep RL is able to recover exact solutions and control cell populations even in the presence of long-range temporal dynamics"; "robust RL-based control strategies in environments with measurement noise and dynamic memory strength". No open-loop schedule is compared and no delay axis appears.
  - Tag: RELATED (unchanged from the 27 November entry).
- **Gelman, Vehtari and others, "Prediction scoring of data-driven discoveries for reproducible research", Statistics and Computing 2022.**
  - URL: https://link.springer.com/article/10.1007/s11222-022-10154-7 (seen in search; the article page was not opened, so the claim is from the search summary)
  - Claim, from the search summary: preregistered predictions are scored on a continuous scale rather than as a binary pass or fail, with predictions built from a model fit to pilot data and compared with the realised data.
  - Tag: RELATED, provisional. Bears on the next Claim A design: a continuous skill score against the null, fixed in advance, instead of a pass/fail on the sign of D.
- **Age-of-information scheduling with delayed acknowledgments** (NSF public-access copy; author list not seen).
  - URL: https://par.nsf.gov/servlets/purl/10346828 (search extract only; not opened)
  - Claim, from the search extract: open loop and closed loop are the two extremes; shorter feedback delay keeps the optimum near closed loop, longer delay near open loop; when feedback and forward service times are comparable the benefit of delayed feedback nearly disappears.
  - Tag: none, because the page was not opened. A person should open it before it is cited as a precedent for a delay boundary.
- **Bayesian safe optimal control from input-output data, arXiv 2611.03466.**
  - URL: https://arxiv.org/pdf/2611.03466 (search extract only; not opened)
  - Claim, from the extract: on a crop system, replanning brings the terminal state closer to target than the open-loop plan, while a certainty-equivalent planner misses the target in 113 of 155 runs despite replanning.
  - Tag: none, not opened. If confirmed it is a precedent for reporting OL, replanning and CE side by side.
- **Confirmations of earlier entries, no change of tag:** Weaver et al. PNAS 2024 (https://pmc.ncbi.nlm.nih.gov/articles/PMC11032439, BASELINE); Lee and Blumberg arXiv 2603.11369 (RELATED); Ares and Català arXiv 2510.01808 (RELATED); Hofman et al. arXiv 2311.18807 (RELATED). Searches on 2026 arXiv and bioRxiv for drug-cycling RL with delayed observation, and for open-loop against feedback under noise with delayed action effects, returned nothing newer than these.

## Assessment

### 1. Results as they stand

**Claim A, held-out boundary test (`runs/claim_a/2026-11-27-claim-a-boundary-kappa-3/`; the delta-3 folder's descriptives.json is byte-identical; its primary.json and secondary.json differ only in the recorded `predictions` file paths, every value equal; resolution.json differs only in `constant_source` and `prereg_sha256`).**

- Primary: `primary.json` `E_minus_E_null_ci95` = [−0.04105, 0.02367]; `verdict_vs_null` = inconclusive. E = 0.004874, `E_ci95` [0.001816, 0.03639]; E_null = 8.18e-05; `secondary.json` `null_as_theory.E_ci95` = [0.000737, 0.05429] (the point lies below its own interval). `margin` = 0.34657; both the theory and the null-as-theory are "within the margin", so the margin clause carries no predictive content (prereg lines 189-191).
- Per setting (`secondary.json`, described, not interpreted): `setting_0.1_0.1`: E = 0, `E_ci95` [0, 0], E_null = 0, D interval [0, 0]. `setting_0.2_0.05`: E = 0.02038, `E_ci95` [0.00939, 0.07836], E_null = 0.31404, `E_minus_E_null_ci95` [−0.35168, −0.15340]. Per-setting D is not a listed secondary quantity and is not worded as theory against null.
- Censoring (`descriptives.json` `censoring.counts`): measured 20 at the 0.1 floor, 20 inside, 0 at 0.4; theory 19 / 21 / 0; null 26 / 14 / 0. `lines_with_zero_error_by_same_side_censoring`: theory 19, null 20. `median_is_zero_by_construction`: false for both.
- Resolution (`resolution.json`): r = 4.1156 = 0.707 × SD* 0.10325 / Delta_min 0.017737; `delta_min_lines` = 20; A1 held (`spread_transfer.held_out_cells_above_it` = 0 of 160); A2 not checked by any file. r is an upper bound; it exceeds the whole width of the D interval (0.0647) and the margin, so it says nothing about the resolution achieved.
- **Why E_null is near zero.** Exactly 20 of the 40 null errors are 0 (same-side censoring); the median of 40 values averages the 20th and 21st sorted values, so E_null = (0 + smallest non-zero null error) / 2. The smallest non-zero null error is 0.000164 on the line kappa 0.1, delta 0.1, delay 2, lam 0.8 (`null_as_theory.lines`: measured 0.10271 against dev 0.10272). E_null ≈ 0 is therefore an arithmetic consequence of 20 uninformative lines, not evidence that the doublings left the crossings in place. The same holds for E: 19 theory errors are 0 by censoring, so E is the average of the 20th value (0.0) and the 21st (0.00310 on kappa 0.2, delay 2, lam 0.8) — hence 0.00487 against a per-line spread up to 0.168.
- **Did the doublings move the measured crossings?** Per-line counts from `primary.json` `lines[].measured_crossing`, `secondary.json` `null_as_theory.lines[].predicted_crossing` (the dev map's crossing for the same delay and lam) and `descriptives.json` `censoring.per_line` (placed values). Descriptive, unadjusted, no verdict:

  | Setting | Lines | Both placed at the 0.1 floor (no information) | Placed measured > placed dev | Placed measured < placed dev | Raw (uncensored, interpolated) crossing: measured > dev / < dev / none |
  |---|---|---|---|---|---|
  | kappa 0.2, delta 0.05 | 20 | 7 | 13 | 0 | 19 / 0 / 1 |
  | kappa 0.1, delta 0.1 | 20 | 13 | 5 | 2 (one by 2e-5) | 10 / 9 / 1 |

  At kappa 0.2 every line with a crossing moved to larger sigma, by factors up to 2.3 (delay 8, lam 0.0: 0.2699 against 0.1179, `null_as_theory` error 0.8286), and 6 lines the dev map had at the floor moved inside the grid. At delta 0.1 the raw crossings split 10 up and 9 down, and 13 of 20 stayed at the floor on both maps. The raw values below 0.1 are linear interpolations between sigma 0 and 0.1 and carry no interval.
- **Where the theory beat or trailed the null (per-line errors, descriptive).** On the 21 lines whose errors differ, the theory's error is smaller on 16 and larger on 5. All 13 informative lines at kappa 0.2 favour the theory (largest theory error 0.1142, smallest null error 0.1339). At delta 0.1 the null's error is smaller on 5 of 8 (delay 2 lam 0.5 and 0.8, delay 4 lam 0.0 and 0.5, delay 8 lam 0.8), the theory's on 3 (delay 4 lam 0.8, delay 8 lam 0.0 and 0.5). The theory's largest errors are at delta 0.1, delays 4 and 8, lam 0.0 and 0.5 (0.163, 0.168, 0.115, 0.131), where it predicted crossings above the measured ones.
- **How the theory and the null differ as predictions** (`predictions/claim-a-2026-11-26/stage2/predictions.json` against `runs/claim_a/…/null.json`, placed to [0.1, 0.4] as the scorer places them): the two differ on 21 of 40 lines, by more than log √2 on 11 (10 at kappa 0.2, 1 at delta 0.1: delay 8 lam 0.5), and on 15 of 40 if raw crossings are compared. The test was designed before this count could be read; a future family should be chosen so that this count is near 40.

**Step 1, convergence check** (`experiments/check_dev_protocol.py step1` on the six reports named in `decisions/2026-11-26.md`, planner reference `runs/planner/planner_20261126_021418_39820.json`; exit 1, verdict STOP, both instances UNDECIDED). Reference: PASS (planner-restart spread 0.0000 of the gain). Defects: none. Per-step mean paired change d, SD, 95% interval, learned counts:

| Instance | Step | mean d | 95% interval | learned | class |
|---|---|---|---|---|---|
| (2, 2) | 12k→24k | +0.2407 | [−0.1707, +0.6522] | 3 → 4 of 5 | INCONCLUSIVE |
| (2, 2) | 24k→48k | +0.0514 | [−0.0219, +0.1246] | 4 → 4 | INCONCLUSIVE |
| (2, 2) | 12k→48k | +0.2921 | [−0.1870, +0.7712] | 3 → 4 | INCONCLUSIVE |
| (8,5,4,2,1) | 12k→24k | +0.1579 | [+0.0060, +0.3098] | 5 → 5 | INCONCLUSIVE |
| (8,5,4,2,1) | 24k→48k | +0.0222 | [−0.0057, +0.0501] | 5 → 5 | INCONCLUSIVE |
| (8,5,4,2,1) | 12k→48k | +0.1801 | [+0.0078, +0.3523] | 5 → 5 | INCONCLUSIVE |

Agents against baselines, sigma 0, from each report's `summary["0.0"]` (`expected_failure_rate.mean` ± the report's `ci95` over 5 seeds; `iqm_expected_failure_rate`; `runs_learned`). OC-SAC and SAC are identical in every run (temperature 0; `oc-sac minus sac (paired by seed)` mean 0, `probability_oc_sac_fails_less` 0.5), so one row serves both:

| Instance, decisions | uniform | greedy | replans every quarter | agent mean ± ci95 | agent IQM | learned |
|---|---|---|---|---|---|---|
| (2,2) 12 000 (`train_20261126_021647_41464`) | 0.3891 ± 0.0030 | 0.3721 | 0.3453 ± 0.0036 | 0.3678 ± 0.0232 | 0.3659 | 3/5 |
| (2,2) 24 000 (`train_20261126_052546_10716`) | same | same | same | 0.3573 ± 0.0198 | 0.3511 | 4/5 |
| (2,2) 48 000 (`train_20261126_052540_28240`) | same | same | same | 0.3550 ± 0.0196 | 0.3485 | 4/5 |
| (8,5,4,2,1) 12 000 (`train_20261126_052545_6788`) | 0.2508 ± 0.0038 | 0.1665 | 0.1263 ± 0.0030 | 0.1532 ± 0.0228 | 0.1537 | 5/5 |
| (8,5,4,2,1) 24 000 (`train_20261126_052547_23908`) | same | same | same | 0.1335 ± 0.0055 | 0.1322 | 5/5 |
| (8,5,4,2,1) 48 000 (`train_20261126_052545_12828`) | same | same | same | 0.1307 ± 0.0022 | 0.1305 | 5/5 |

Seed 4 on (2, 2) sits at 0.383-0.389 at every length (per-run means), which is the non-learning run behind the wide (2, 2) intervals.

**Rung 1** (`experiments/repro/weaver2024/VERDICT.md`, line 3): "Rung 1 not reproduced: the published result is not specified precisely enough to fix a reproduction target."

**Horizon ablations, exploratory, dev tier, not preregistered** (`runs/phase/phase_20261128_044009_41932.json` h20, `phase_20261128_051249_5276.json` h80, against run 1 `phase_20261127_195120_15916.json` h40; all kappa 0.1, delta 0.05, 40 episodes on the same episode seeds). Placed crossing of `planned_once_minus_greedy` per line, point and 95% percentile interval over 10 000 joint episode resamples (seed 0), computed with the pinned scorer's functions; coverage of this interval for a censored statistic is not established:

| delay, lam | h20 | h40 | h80 |
|---|---|---|---|
| 1, 0.8 | 0.100 [0.100, 0.118] | 0.106 [0.100, 0.134] | 0.100 [0.100, 0.106] |
| 2, 0.0 | 0.100 [0.100, 0.100] | 0.105 [0.100, 0.143] | 0.100 [0.100, 0.100] |
| 2, 0.5 | 0.100 [0.100, 0.113] | 0.112 [0.100, 0.135] | 0.100 [0.100, 0.101] |
| 2, 0.8 | 0.103 [0.100, 0.125] | 0.125 [0.100, 0.168] | 0.102 [0.100, 0.117] |
| 4, 0.0 | 0.113 [0.100, 0.137] | 0.121 [0.100, 0.158] | 0.101 [0.100, 0.115] |
| 4, 0.5 | 0.107 [0.100, 0.127] | 0.141 [0.110, 0.189] | 0.100 [0.100, 0.110] |
| 4, 0.8 | 0.110 [0.100, 0.138] | 0.144 [0.108, 0.229] | 0.108 [0.100, 0.128] |
| 8, 0.0 | 0.118 [0.100, 0.157] | 0.168 [0.124, 0.266] | 0.122 [0.103, 0.146] |
| 8, 0.5 | 0.109 [0.100, 0.149] | 0.149 [0.111, 0.212] | 0.116 [0.100, 0.141] |
| 8, 0.8 | 0.112 [0.100, 0.147] | 0.103 [0.100, 0.137] | 0.141 [0.108, 0.184] |
| the other 10 lines | 0.100 at every horizon, intervals [0.100, 0.100] except delay 8 lam 0.95 at h20 [0.100, 0.119] and h80 [0.100, 0.120] |

Censoring counts of the placed measured crossing: h20 10 floor / 10 inside; h40 13 / 7; h80 13 / 7; none at the ceiling. The crossings are not monotone in the horizon: on seven of the ten lines above the h40 point sits above both h20 and h80. Most intervals overlap across horizons. No "did not move", "stable" or directional wording is licensed: the analysis rule of `decisions/2026-11-28.md` was not adopted, and these values have now been read, so any rule written from here on is post hoc and must say so.

**Planner-only results in README** (`runs/vv/vv_20261025_201416_713126_29699.json`, already audited): rotation 0.3467 against planner 0.3466 at one planner seed, within restart spread; replanning gains over the committed rotation at sigma 0.1, 0.2, 0.4 of +0.008 [0.002, 0.014], +0.031 [0.018, 0.044], +0.054 [0.014, 0.094] over 20 seeds, labelled exploratory because no decisions file fixed the seed count.

### 2. What the claims ladder licenses on 29 November

1. Rung 1: only VERDICT.md's sentence; forbids any statement that the published RL cycling result was matched or missed by a margin.
2. Rung 2 (control): "step 1 trained both agents at temperature 0, where they are identical by construction; nothing was compared"; forbids any OC-SAC-against-SAC sentence, including "tie".
3. Rung 3 (bridge): not stood on; forbids any comparison with prior work on shared ground.
4. Rung 4 (parity): not stood on; no comparator was tuned; forbids "outperforms the strongest baselines that could be constructed".
5. Rung 5 (confirm): one preregistered test ran, Claim A, and its licensed sentence is `sentence_inconclusive` with the disclosures D1-D5; forbids every per-setting, directional or "theory beats null" reading.
6. Rung 6 (release): the package exists; the licensed sentence is that the instance family, planner and heuristics are released with the frozen seed lists; forbids calling the benchmark validated against anything external.
The headline entropy claim: "not measured before the deadline", in those words.

**Where the approved wording can still be read as supportive.** (i) "the resolution on D was … 4.12" reads as an achieved precision; r is an upper bound under A1 and an unchecked A2 and is larger than the interval's full width, so "was" should be "is bounded above by" or the number should be dropped from the sentence and kept in D1. (ii) Printing E = 0.00487 beside E_null = 8.18e-05 invites "the theory's error was a hundredth of a nat"; both numbers are averages of a zero and one small line value, and that arithmetic should be stated in the same breath. (iii) D4's kappa 0.2 line (E 0.0204 against E_null 0.314) will be read as the theory winning at one setting; the per-setting D interval is correctly withheld, but the two E values alone already carry the comparison, so D4 should say that the setting split was not a preregistered contrast and that the 13 informative lines there are 13 of 40 under one joint bootstrap. (iv) "inconclusive at n = 100 episodes" implies more episodes would decide; the design note that 19 lines are identical by construction says the opposite, and belongs in the same paragraph.

### 3. Comparison with existing work (inbox files of 26 and 27 November)

- MinRed (Baram et al. 2021), PRE-EMPTS for the toy method: cannot be compared; no entropy-regularised agent was compared with anything (step 1 at temperature 0). Disclosed as PRE-EMPTS, unresolved.
- Weaver et al. PNAS 2024, BASELINE, rung 1: missed by the ladder's own standard, not by a number; no reproduction target could be fixed (VERDICT.md). Their delay-in-observation finding (RL-genotype drops to about random above delay 1) is not comparable with our delay-in-action axis.
- Maltas and Wood 2019 ("predetermined cycle near-optimal"): consistent in direction with 20 of 40 held-out lines and 13 of 20 dev lines sitting at the floor (open loop already behind greedy at sigma 0.1), but their setting has no noise axis, so it is a qualitative echo, not a reached or missed number.
- Maynard-Zhang et al. 2610.33412, DCMDP, Mohamed et al. 2004.01041, performative RL, convex RL, memory bandits, rebounding bandits: theory references; nothing of ours reaches or misses them. Rebounding bandits' "greedy optimal under identical deterministic dynamics" is matched in direction by the sigma 0 column being exactly 0 on every line (planned-once equals greedy there), which is a check, not a result.
- PAE-POMDP (Basu 2023), delayed-Q (Derman 2021), NPM, CEE, MIRACLE, Nichol 2015 steering: BASELINE items not run; cannot be compared. SD-SAC: adopted as the discrete-SAC stabiliser; no comparison.
- abx_amr_simulator (Lee and Blumberg 2026): a competing benchmark for rung 6; not compared.
- Fischer et al. 2015, Lässig and Mustonen 2020, Shibai et al. 2026 (closed-loop E. coli), SHEPHERD and the APS information-optimisation abstract (both still unread): no shared quantity; the two APS items remain the only possible pre-emptions of Claim A's framing and must be opened by a person before submission.
- Reporting-practice items (Shen 2611.33639, Shao 2611.27186, DriveOddsBench 2611.29275, Hofman 2311.18807): practice, not results; the write-up follows them (exploratory labels in the abstract, "added after unblinding" tags, the null's value beside the test).

### 4. How to improve, honestly

**(a) Before tomorrow morning, no launch, no outcome-dependent choice.**
- The per-line table above as the one exploratory Claim A figure: measured, theory and null crossings with the 95% marginal cell intervals, both errors, censoring side, headed "exploratory, not preregistered", and the E and E_null arithmetic (median of 40 with 19 and 20 zeros) written under it.
- `experiments/plot_phase_diagram.py` on the two test reports and run 1, with the `value_of_feedback`, `greedy_regret` and `planned_once_minus_greedy` contrasts side by side, which answers the inbox's strategy 1 (how much of greedy's advantage is feedback and how much myopia) from logged data; `figures/` currently holds only 23 November figures.
- Step-1 diagnostics from the six reports' `critic`, `gap_attribution`, `policy_entropy`, `entropy_path` fields, presented as diagnostics of a non-converged length (seed 4 on (2, 2) never learned), never as OC-SAC against SAC.
- Wording: the four fixes in section 2; replace "the resolution on D was" by the bound's wording; add the design-built-in inconclusiveness to the primary paragraph; state the 11-of-40 disagreement count as the reason the test could not separate theory from null.
- Limitations: the four area-chair items (perfect-information bound, best open-loop schedule under noise, second held-out family, PPO and DQN), the three strategies, the two unread APS abstracts, planner budget and random starts not matched across horizons (ocmdp/baselines/oracle.py), rtx-1 matched by label only, the reused 100 test episodes after the lost launch.
- Horizon ablations: report the table above descriptively, and record in `decisions/` that the N3 blind was lifted by this assessment before any rule was adopted.

**(b) Future work, each under a new dated preregistration.**
- **Claim A on a family where theory and null disagree.** Choose settings before any run by the predictions-against-null disagreement count alone, computed from the stage-2 derivation and the dev map, with a floor such as "at least 30 of 40 lines differ by more than log √2 after placement", and lines chosen so that the dev crossing is interior (so the null is not at the floor). From the present files, every such line is at kappa 0.2 and delays 2-8 with lam at most 0.8; the lam 0.95 column and delay 0 never leave the floor at either doubling and should be dropped or the sigma grid extended below 0.1 (adding sigma 0.05 and 0.025 moves the floor and is a pre-specifiable change). A reviewer would accept: a sigma grid with at least two points below 0.1; the disagreement count as a pre-run gate; a primary statistic that is a mean of signed log errors (or a continuous skill score against the null, after Gelman et al.) rather than a median of censored absolute errors; the directional-verdict guard the reviewer asked for (point inside its own interval); and a zero-effect bootstrap calibration on synthetic reports before unblinding.
- **A new step 1 for B1.** Fixed temperatures above 0 so that the two agents differ, the same lengths {12 000, 24 000, 48 000} (the checker hard-codes them), n = 30 dev seeds as the 25 November arena's pre-data remedy (`arena/2026-11-25-step1-outcome.md`), with the two-look bound at alpha 0.025 per side and a declared minimum detectable paired change; the no-c condition in the same launch set. The identical-agents fact at temperature 0 means the current six reports cannot be reused for any B1 sentence.
- **Comparators the reviews asked for.** PAE-POMDP-style recurrent agent without the pending-occupancy feature; delayed-Q as the delay-aware control; MinRed and the learned-redundancy methods (NPM, CEE) for the toy claim; MIRACLE for the fixed-prior question; a delay-compensated greedy and an OLFC/CE replanner as the feedback-side references; the best open-loop schedule under noise and the perfect-information bound as the two ends of the regime map.
- **Strongest next baseline from the literature.** On the feedback side, a certified skip-replanning planner in the manner of Kong and Indelman (arXiv 2604.01352): it plans open loop and replans only when a bound says the committed plan may no longer be optimal, so it interpolates between `planned-once` and `replanned-every-1` and would place the boundary by a rule rather than by a sweep. On the open-loop side, a prepared-suffix controller as in Ahmed et al. (NeurIPS 2026) is the strongest open-loop variant under delay. The search found no 2024-2026 paper that measures an open-loop-against-feedback boundary under noise with delayed action effects in an action-history kernel, so the closest prior remains the delayed-feedback literature (quantum filtering 0908.0198, age-of-information scheduling) and Maynard-Zhang et al. for the OL/CE/optimal regimes.

### 5. The most damaging reviewer sentence

"The one confirmatory test was inconclusive by construction: 19 of 40 lines are identical for theory, null and measurement because the sigma grid starts at 0.1, half the lines sit below it, and the delta-doubling setting separates nothing, so the preregistered primary could not have passed whatever the theory said; the one setting where the data speak (kappa 0.2) is reported only because it favours the theory." The honest answer: the grid, the censoring rule, the settings and the median were all fixed before the derivation was unsealed and before any held-out value existed (arena outcome of 27 November, preregistrations committed at 32485a9); the inconclusive verdict is reported as the result, the kappa 0.2 numbers are reported as descriptives that the preregistration itself requires (E per setting) and not as a verdict, and the design's weakness is stated as the finding: a blind boundary test needs a sigma grid below 0.1 and a line set chosen by the theory-null disagreement count, which this test now quantifies at 11 of 40 lines. Nothing about OC-SAC, SAC or the headline entropy claim has been measured, and the write-up says so in those words.
