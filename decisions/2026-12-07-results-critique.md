# Decisions, 2026-12-07: results critique (results analyst)

Scope: every result that lands under runs/train/, runs/oc_sac_vs_sac/, runs/oc_sac_improvement/, runs/value_of_coupling/,
runs/predict/ and runs/v3_check/ is read from its file and attacked as a hostile reviewer would. Each entry: what the
file shows; the strongest objection; whether it is fatal, fixable by re-analysis or fixable only by a re-run; the fix.
Dev seeds only; every number here is a dev diagnostic read from the runs/ file named beside it, never a result or a
claim. Analysis files owned here: experiments/track_oc_sac.py, experiments/summarise_matched_dev.py and the new scripts
experiments/crossed_design.py, experiments/audit_comparator_report.py and the sizing script. Outputs of the new scripts
go to runs/results_critique/ (new files only).

## C-01 (01:10) ZC1c: the SAC family under noise 0.2 against untuned value-based agents and the greedy heuristic

Files: runs/train/comparators_20261206_205900_94911.json (ZC1c, SHA-256 0333da00...), runs/train/train_20261206_152843_3251627.json
(Z10, a0063472...), runs/train/train_20261206_152840_161085.json (Z6, alpha 0, 75d5bf74...). Audit printouts written by
experiments/audit_comparator_report.py: runs/results_critique/audit_comparators_20261206_205900_94911_20261207_010826.txt
(base: ZC1c's oc-sac, reference Z10) and ..._010827.txt (base: Z6's sac at alpha 0). The first printout,
..._010725.txt, came from an earlier version of the script (rows of the same arithmetic, fewer of them); superseded,
kept.

What the files show:
- Design identity: tier, condition, class sizes, 48 000 decisions, 10 evaluation episodes with seeds 10000-10009,
  training seeds 0-39, noise levels and platform fingerprint are equal between ZC1c and Z10 (and Z6); only the commit
  differs (ee8dae0 against 21a9b4c). The shared baselines (uniform, every-quarter replanner) are equal episode by
  episode (largest difference 0) at both noise levels, so the two reports evaluate on the same episodes.
- Check (a) of the ZC1 reading (oc-sac reproduces Z10): holds exactly. 40 of 40 seeds at both noise levels, largest
  per-episode difference 0 in the sampled and the most-probable-drug evaluation, initial and final weight hashes equal
  on 40 of 40. No determinism defect; cross-report reading against Z10's SAC and heuristics is licensed.
- Noise realisations are common across agents: ocmdp/envs/toy.py draws one uniform per patient step and one normal per
  mechanism per quarter from the environment's generator, and no contraindication mask under ENV_KWARGS
  (contraindication_rate 0), so the generator's position at every quarter does not depend on the policy; the shocks'
  standard normals are the same for every agent in an episode (their scale depends on the state). Action sampling uses
  the agent's own generator (ocmdp/agents/quarters.py). Every family is evaluated by the same _rollouts and
  _episode_stats of experiments/train_agent.py.
- Evaluation mode is not the cause: at noise 0.2 Double-DQN minus OC-SAC is -0.01380 sampled and -0.01378 argmax; OC-SAC
  is behind in both modes.
- Episode concentration is not the cause: Double-DQN minus OC-SAC at noise 0.2 is negative on 10 of 10 episodes and 40 of
  40 seeds, and its crossed seeds-and-episodes interval [-0.01852, -0.00909] (df 8.6) excludes 0; Munchausen-DQN
  [-0.01886, -0.01077]; greedy minus OC-SAC [-0.02555, -0.01330], 10 of 10 episodes.
- The entropy bonus is not the cause: at temperature 0 (Z6, the two agents identical by construction) the SAC-family
  agent at noise 0.2 is still behind: Double-DQN minus SAC(alpha 0) -0.01626, crossed [-0.02149, -0.01103], 10 of 10
  episodes; greedy minus SAC(alpha 0) -0.02188, crossed [-0.02719, -0.01657]. At noise 0 the alpha-0 agent is level with
  Double-DQN (-0.00079, crossed [-0.00255, +0.00098]).
- PPO's sampled row at noise 0.2 (-0.00258, t95 [-0.00472, -0.00045]) does not survive the crossed interval
  ([-0.01069, +0.00553], lower on 5 of 10 episodes); its argmax row does ([-0.01574, -0.00525]).

Strongest objections:
1. Tuning asymmetry, in both directions. The DQN and PPO agents are at published configurations never tuned here; the
   SAC-family temperatures were selected on val at noise 0 only, so at noise 0.2 neither side is tuned. The gap is
   therefore not a parity result. It does not make the gap an artefact: an untuned comparator ahead of the method is the
   reading a reviewer will use against it, and the alpha-0 row shows the temperature choice cannot close it.
2. The "runs learned" criterion is weak under noise. It counts more than half the every-quarter replanner's gain over
   uniform, and at noise 0.2 the replanner (0.0889 in Z10) is itself behind the myopic greedy heuristic (0.0716), so
   "40 of 40 learned" there says nothing about being near the best reference available. Share of the replanner's gain
   near or above 1 under noise must not be read as near-optimal.
3. OC-SAC's noise-0.2 advantage over SAC at the val selections (Z10, "lower", t95 [-0.00388, -0.00051]) is conditional
   on the ten evaluation episodes: its crossed interval [-0.00461, +0.00022] (sign flipped: SAC minus OC-SAC
   [-0.00022, +0.00461], df 3.5) contains 0, OC-SAC is lower on 8 of 10 episodes, and in the argmax evaluation the
   t-interval already contains 0 (SAC minus OC-SAC [-0.00047, +0.00454]). It is also an advantage between two agents
   both behind every value-based agent and the greedy heuristic by more than its own size.
Verdict: no analysis artefact found; ZC1c's noise-0.2 gap is real on these episodes and survives generalisation over
episodes. Objection 1 is fixable only by a re-run (parity tuning, val-stage, under a preregistration); objection 2 by
re-analysis (report the best reference under noise beside the replanner share; done in this entry, carried into the
tracker); objection 3 by re-analysis (the crossed interval beside the t-interval; done here and in the sizing printout).
What the SAC family lacks under noise (the training-time sampled policy, the critic, learning_starts or the buffer) is a
question for the dedicated OC-SAC agent; this entry only removes the analysis explanations.

## C-02 (01:20) Analysis fixes: tracker verdicts, flags, bootstrap; sizing script; matched-dev qualifiers

Fixes applied, each with its test:
- experiments/track_oc_sac.py (W1 of the comparator review): a comparator other than SAC reads "untuned, not a parity
  comparison" with no verdict (only OC-SAC and SAC have val selections; DQN and PPO run at published configurations,
  mech-sac, hybrid-sac and state-sac at OC-SAC's settings); flags "comparison with a non-learning agent" (either agent
  learned on fewer than half its runs) and "runs learned not recorded"; the two-level bootstrap column where the report
  has it, and "borderline" where it and the t-interval disagree on excluding 0; "d = 0 on every seed"; "a heuristic
  beats the replanner" (planner variants excluded, they tie it without noise); "occupancy form: unruled PRE-EMPTS hit
  (DAC), descriptive only"; "non-one-hot C: pushforward normalisation defect". runs/oc_sac_improvement/ is now scanned
  (E1a was missing from the table). The header counts the rows with a verdict and states that no multiplicity
  correction is applied. Comparator reports carry no platform name; the column shows the fingerprint's first characters.
  tests/test_track_oc_sac.py: 16 passed (4 before).
- Own defect, found on the first rerun: the replanner flag fired at noise 0 because "oracle[one drug per quarter]" ties
  the replanner; runs/oc_sac_tracker/tracker_20261207_011015.md carries it and is superseded (kept). Current tracker:
  runs/oc_sac_tracker/tracker_20261207_011511.md (185 rows from 145 reports; 176 rows with a verdict, 88 "lower" or
  "higher"; 35 rows flagged for a non-learning agent; 30 borderline; 1 occupancy-form row).
- experiments/summarise_matched_dev.py: same two qualifiers beside the unchanged t-interval reading; writes under the
  repository root whatever the working directory (it wrote to a cwd-relative path). tests/test_summarise_matched_dev.py
  5 passed. Rerun on Z1-Z10: runs/dev_protocol/matched_dev_20261207_011329.txt.
- New experiments/crossed_design.py (variance components, crossed interval, exact t-test and equivalence power) and
  experiments/size_from_dev.py (sizing) and experiments/audit_comparator_report.py (C-01). Tests
  tests/test_crossed_design_and_sizing.py, 16 passed: the published one-sample t sample sizes (199, 34, 15, 10 at
  standardised effects 0.2, 0.5, 0.8, 1.0), power and equivalence power against simulation, component recovery, the
  crossed interval reducing to the t-interval without episode terms, the refusal of a cell whose recomputed differences
  disagree with the report's summary, no sizing for a non-learning or identical cell, new files only.
- Sizing printout: runs/dev_protocol/sizing_20261207_011629.txt (114 cells from 99 dev reports with at least 40 paired
  seeds; each cell's recomputed mean and SD equal the report's summary or the script refuses). The two earlier printouts
  (sizing_20261207_011208, _011419) came from earlier versions of the script without the crossed interval; superseded,
  kept. Conservative inputs (largest paired SD among usable cells): 48k noise 0, SD 0.00877 -> 9 seeds at m; 48k noise
  0.2, SD 0.00846 -> 8 seeds; 12k noise 0, SD 0.01533 -> 21 seeds. These are below the floors that bind first (the
  sign-flip test cannot reject under 6 seeds; the test-tier guard asks for 10). The binding constraint under noise is
  the evaluation-episode term, not seeds: for PPO against OC-SAC at noise 0.2 no seed count reaches 80% power at m with
  10 episodes (episode variance 1.20e-04), and for alpha 1 at noise 0.2 it takes 30 seeds against 8 seed-only. Caveat
  printed with the file: dev SDs only size a later preregistration; the observed means were picked from many cells.

## C-03 (01:25) The 40-seed matched-temperature curve (Z1-Z10), as read in decisions/2026-12-06.md

What the files show (runs/dev_protocol/matched_dev_20261207_011329.txt, crossed intervals from
runs/dev_protocol/sizing_20261207_011629.txt): the readings as logged; qualifiers now beside them.
Strongest objections:
1. Alpha 1 at noise 0 (Z4 and Z9): SAC learned 0 of 40, so "lower" compares an agent that learned with one that did
   not. The row says nothing about entropy spaces among working agents. Fatal for that row as a comparison; it stays
   as a record of SAC's failure to learn at alpha 1 without noise. Fixed by re-analysis (flag); no re-run.
2. The t-interval holds the ten dev evaluation episodes fixed. With the episode term estimated (crossed interval, method
   of moments, Satterthwaite df), at 48k: alpha 0.3 survives at both noises ([-0.00423, -0.00017]; [-0.00638,
   -0.00052]); alpha 1 at noise 0.2 survives ([-0.01810, -0.00420]); alpha 1 at noise 0 does not ([-0.00897, +0.00111],
   and SAC did not learn); the val selections at noise 0 barely survive ([+0.00001, +0.00102], against OC-SAC) and at
   noise 0.2 do not ([-0.00461, +0.00022]). So the noise-0.2 "lower" at the val selections, the one row where tuned
   OC-SAC fails less, is a statement about these ten episodes only. The two-level bootstrap's "borderline" at alpha 0.3,
   noise 0.2 is an artefact of that bootstrap's conservatism (it counts the large residual three times instead of once;
   experiments/crossed_design.py docstring), not of the data. Fixable by re-analysis (done); for a test, the
   preregistration must say which population of episodes the claim is about and size episodes as well as seeds.
3. Multiplicity: 20 rows (10 reports, two noise levels) each read at 95%, plus the 24k/48k duplication of the same
   cells. The logged readings are descriptive and say so; nothing here may be quoted without that context.
4. Under noise 0.2 both agents of every row are behind the myopic greedy heuristic and the untuned DQN agents (C-01), so
   the noise-0.2 rows compare two under-performing agents; "learned 40/40" there is against the replanner, which greedy
   beats. Fixable by re-analysis (flag in the tracker).
5. Class-size confound at large alpha (the alpha sum_c q_c log n_c pull): known, tested by ZA/ZB when they run.
Status: not fatal to the dev diagnostics as descriptives; rows 1 and the val-selection noise-0.2 row change how they
read (message to the session, 01:25).

## C-04 (01:25) E1a, n-step returns (runs/oc_sac_improvement/bakeoff_n_step-3_20261207_004128.txt)

What it shows: both agents worse and slower with n_step=3; 0 of 10 runs learned for either with it on; the rule drops it.
Strongest objection: a collapse from 10 of 10 learned to 0 of 10 for a change that published agents use routinely is
what a reviewer reads as an implementation fault. The brute-force check compares the code with its own specification
(r_0 + sum of discounted soft rewards along the replayed segment + the bootstrapped soft value), so it cannot catch a
specification fault, and the uncorrected off-policy hypothesis is untested. Not fatal: the drop decision follows the rule
fixed before the run and is the conservative outcome; the tracker row now carries "comparison with a non-learning
agent", so the on-arm OC-SAC minus SAC difference (+0.0091 [-0.0099, +0.0282]) is not read. What must not be written: "n-step
returns do not help this problem". A discriminating run (a recency-limited buffer with n_step=3 against n_step=1 at the
same buffer) is a design for the OC-SAC agent's bake-off queue, not a corrected re-run of a defective experiment; routed
in the 01:25 message, not run here.

## C-05 (01:25) L3, occupancy form (runs/oc_sac_vs_sac/train_20261206_184318_64890.json)

Read only as a logged descriptive under the unruled DAC PRE-EMPTS hit; the tracker row now carries that flag. The
objection a reviewer would add: one alpha, one length (12k), ten seeds, and a rule withdrawn after the stop, so the row
cannot support any statement about the occupancy form either way. No fix until the owner rules (O-8).

## C-06 (01:25) Predictor v2 (runs/predict/robust_v2_*.json)

What it shows: every family on every structure classified "no headroom" by the script (largest headroom 0.00758 against
the 0.02 pre-gate). Strongest objection: the robust optimum comes from a non-convex search, so the headroom printed is
a lower bound on the true one; the only evidence of convergence is that v2's stronger search moved the worst-scenario
failure by at most 0.00367. Reaching 0.02 would need the true headroom to exceed the found one by about 0.012, over
three times the v1-to-v2 change, so the classification is unlikely to flip, but the honest wording is "no headroom found
by this search on line B's kernel and this shock family", not a property proved of the kernel. Not fatal; no re-run
proposed (the adopted v3 programme is ungated until the v3 patch exists, as already logged).

## C-07 (01:25) v3 headroom check (runs/v3_check/v3_check_20261206_184911.json)

The session's "uninterpretable" reading is right (the epsilon-0 control's G is +0.04766 on (8,5,4,2,1)). The descriptive
fallback (class rotation minus best plan as an upper bound on the value of mixing) is an upper bound only if the best
plan is the optimum; the three planner seeds agree to 4e-05 or better in every cell (0 on (8,5,4,2,1)), which supports
but does not prove it. The file records absolute paths in args.seeds_file and args.out (pinned by hash in
tests/test_system.py already). The corrected check (pending/2026-12-06-v3-check-reference-fix.patch) has not run; its
reading belongs to the session under the rule fixed before the first run. Nothing to fix here.

## C-08 (01:45) ZA-ZE readings, critiqued before any of them has landed (jobs 24437671-24437675 running since 01:03)

No ZA-ZE outcome exists; nothing below is chosen after one.
1. ZA and ZB (equal classes 4 4 4 4 4, alpha 1 and 0.3). The fixed reading says an interval excluding 0 "refutes the
   class-size explanation and the entropy space matters on its own". It cannot carry that. With equal classes and tied
   drug embeddings the policy is uniform inside each class, so SAC's drug entropy equals OC-SAC's class entropy plus
   log 4 at every state. The actor gradients then coincide whenever the critics differ by an action-independent amount,
   but with critic_entropy = 1 (the default, ocmdp/agents/oc_sac.py _update) SAC's soft target is larger by
   gamma * alpha * log 4 per quarter, a time-dependent offset of up to about alpha log 4 * gamma (1 - gamma^39) / (1 -
   gamma) in scaled reward units (arithmetic: about 31 at alpha 1, against scaled per-quarter rewards of about -1 to -2).
   A difference in ZA can therefore come from the critic fitting a larger offset under function approximation, a
   training-path effect, without the entropy space mattering. Fixable only by a run: a control cell with the critic
   carrying no entropy, where the two agents' critic targets coincide and their actor losses differ by a constant.
   Proposed, rule fixed now, for the cluster operator (not run here: 40 seeds at 24k):
     ZA0: python experiments/train_agent.py --tier dev --condition c-given --class-sizes 4 4 4 4 4 --sigmas 0.0 0.2
          --quarters 24000 --episodes 10 --seeds 0 1 ... 39 --workers 82 --platform hpc-a --backend local
          --set temperature=fixed alpha=1 critic_entropy=0 --out runs/train
     Prediction: the paired OC-SAC minus SAC difference is 0 up to floating-point drift; reading at each noise level by
     the 95% t-interval and the crossed seeds-and-episodes interval (experiments/crossed_design.py): both contain 0 ->
     "identity holds"; either excludes 0 -> a defect in the equal-class identity (code), not a finding. Joint reading
     with ZA, fixed now: ZA excludes 0 and ZA0 contains 0 -> ZA's difference is carried by the critic's entropy term,
     not by the actor's entropy space; ZA and ZA0 both contain 0 -> the class-size explanation stands at alpha 1; ZA0
     excludes 0 -> nothing from ZA is read until the defect is explained. A cheap local pre-check belongs to the OC-SAC
     agent: a unit test that the two agents' updates agree to rounding on 4 4 4 4 4 with critic_entropy = 0.
2. ZE (learned temperature, c = 0.89). Both explanations predict "OC-SAC lower" on (8,5,4,2,1), so ZE replicates a row
   and cannot discriminate between them. The logged c = 0.89 rows (tracker_20261207_011511.json) show what the regime
   is: at 48k both agents fail at 0.161-0.186 against about 0.130 (noise 0) at the val selections, take 0.45-0.61 of
   the replanner's gain (around the "learned" bar of 0.5), and in 6 of the c = 0.89 rows SAC learned on fewer than half
   its runs (dev, noise 0: 0, 19, 2 and 2 of 40; val, noise 0.2: 0 and 1 of 10). The c = 0.89 advantage is one
   heavily randomised agent losing less than another, consistent with the structural price of near-uniform drug mixing
   (uniform over drugs minus uniform over mechanisms is about +0.047 on this instance, decisions/2026-12-06.md). Reading
   qualifiers fixed now for ZE, beside its pre-fixed reading: runs learned per agent with the tracker's non-learning
   flag; both agents' failure rates against the val-selected 48k rows; realised class and within-class entropies; the
   crossed interval. A "replicates" with a non-learning SAC is reported as such.
3. ZC and ZD (lam 0.9; delay 3; matched alpha 0.1): no objection to the readings; they carry the crossed interval beside
   the t-interval, and the replanner-versus-greedy flag at noise 0.2.

## C-09 (01:50) Which interval: the noise-gap rules' switch to the two-level bootstrap; the Claim B noise sizing

Files: runs/results_critique/coverage_20261207_012219.txt (experiments/check_crossed_coverage.py, 1000 simulated 40 x 10
crossed arrays per setting, a check of the interval methods, not of any agent); runs/oc_sac_improvement/
power_claim_b_noise_20261207_010346.txt; runs/oc_sac_improvement/noise_gap_stage0_20261207_010633.txt; audit printouts
runs/results_critique/audit_train_20261206_152840_161085_20261207_011921.txt, ..._152835_235341_20261207_011934.txt and
..._152843_3251627_20261207_011935.txt (48k minus 24k, the base being the same agent's 24k run; the _011922 and
_011923 printouts subtract the 24k OC-SAC from the 48k SAC in their SAC rows and are not read for SAC).

1. After C-01 the OC-SAC agent's rules (decisions/2026-12-06-oc-sac-improvement.md, 01:2x) switched from the t-interval
   to the two-level bootstrap of train_agent.py as "the crossed interval". That bootstrap is not the crossed interval
   C-01 used, and it misses nominal coverage in both directions. Coverage of the true mean (nominal 0.95, Monte Carlo SE
   about 0.007): residual-dominated arrays, as at noise 0.2: t over seeds 0.841, moments crossed interval 0.950,
   two-level bootstrap 0.989 (wider than needed: mean width 0.007696 against 0.006534); episode-dominated arrays, as at
   alpha 1 without noise: t 0.080, moments 0.940, bootstrap 0.893 (too narrow, a percentile interval over ten
   episodes has no small-sample correction); seed-dominated: all three 0.940-0.949. Consequence: under noise 0.2,
   rules read by the bootstrap lose power ("closes the gap" needs an interval below 0) and in episode-dominated cells
   they over-claim. Fixable by re-analysis: read experiments/crossed_design.components()["interval"] (method of moments,
   Satterthwaite df), which the audit and sizing scripts already print. Nothing of stage 1 or 2 has run, so the change
   is still a pre-outcome change. Sent to the session.
2. S0a ("degrades with length" at noise 0.2) survives the crossed interval for every agent: alpha 0 [+0.00030,
   +0.00782]; both at 0.1, oc-sac [+0.00028, +0.00657], sac [+0.00128, +0.00778]; val selections oc-sac [+0.00078,
   +0.00601], sac [+0.00128, +0.00778]. S0b agrees with C-01. No objection to stage 0's reading beyond its interval.
3. The Claim B noise sizing (power_claim_b_noise) sizes seeds from the seed-only SD (0.00846, 8 seeds at m) while the
   draft's primary rule reads a crossed interval over seeds and episodes. At noise 0.2 the episode term binds: in
   runs/dev_protocol/sizing_20261207_011629.txt the alpha 1 cell needs 30 seeds at m with 10 episodes (8 seed-only),
   and PPO against OC-SAC cannot reach 80% at m with 10 episodes at any seed count. A preregistration that reads a
   crossed interval must size seeds and evaluation episodes together; with the dev variance components the count of
   episodes, not seeds, is the lever. Fixable by re-analysis before any freeze (the sizing script prints the crossed
   count per cell; an episode-count option is a small addition if the draft asks for it).
4. The noise regime was chosen after dev outcomes were seen (the noise-0.2 rows), and under noise the SAC family trails
   the greedy heuristic and untuned DQN (C-01). The draft's own prediction ("equivalent within m" or "inconclusive" at
   the tuned optimum) is the honest one; any wording must state that the regime was picked after dev outcomes and that
   both agents are behind the heuristics there.

## C-10 (01:55) Robustness and partial-observation evaluation of L1 (runs/oc_sac_vs_sac/eval/eval_20261205_185159_90342.json)

What it shows: on 11 instances (training plus 10 perturbations), 10 dev seeds, the paired OC-SAC minus SAC interval
contains 0 everywhere; under rho 0.3 neither agent learned by the perturbed replanner's standard (2/10 and 0/10; 0/10
and 0/10). Strongest objections: (1) power, not robustness: on the training instance the 10-seed interval is
[-0.0060, +0.0074], so a difference near m = 0.01 is about the smallest the evaluation could separate; "no evidence" at
this resolution is not "no effect". (2) The rho 0.3 rows compare agents that did not learn on that instance, so their
intervals say nothing about either entropy space. (3) Eleven intervals unadjusted. (4) The agents ran at the val
selections (0.03 against 0.1), so any contrast mixes temperature with entropy space. Not fatal to the logged reading
("no instance excludes 0", descriptive, empirical only under arXiv 2506.07085 Theorem 4.1); fixable by re-analysis
(the rho 0.3 rows read as non-learning; the resolution stated beside the reading). No re-run proposed: the revised check
(c) on the mechanism_shock family with 40 seeds is already the designed successor and waits on the owner's commit.

## Correction (01:24, `date`): the headings' times are wrong; actual write times

The heading times of C-01 to C-10 were estimated, not read from the clock, and C-02 to C-10 are later than the
writing. Between 01:23:40 and 01:24:18 the headings were edited in place to corrected times; on the session's
instruction they are restored to the times first written, and this line gives the actual times instead. Bounds come
from the modification times of the files each entry cites or that were written in the same command (stat on this
machine) and from `date` outputs in this agent's own record:
- C-01: after 01:08:27 (cites audit ..._010827.txt) and before 01:10:15 (tracker_20261207_011015 came after it).
- C-02 to C-07, one append: after 01:16:29 (they cite sizing_20261207_011629.txt) and before 01:19:21 (the first 48k
  minus 24k audit printout, which they do not cite and which came after them).
- C-08 and its count correction: after 01:19:35 (audit ..._011935.txt, the last output before it) and before 01:22:19
  (coverage_20261207_012219.txt, from a simulation started before C-08 was appended and finished after its count
  correction). No ZA-ZE report exists on this machine at 01:24 (runs/train holds no file newer than ZC1c's); the jobs
  started at 01:03-01:05 at 24k, which took 2 h 06 to 2 h 17 for Z1-Z5. C-08's rule was fixed before any ZA outcome.
- C-09: at 01:22:40 (written in the same command as tests/test_crossed_design_and_sizing.py, modified 01:22:40).
- C-10: between 01:23:09 (the watcher's marker, created after C-09's message) and 01:23:40.
Every later heading carries the time printed by `date` when the entry is written.

## C-11 (01:29) Claim B noise sizing, revised (runs/oc_sac_improvement/power_claim_b_noise_20261207_012553.txt)

What it shows: the OC-SAC agent's sizing now adds crossed counts at 10, 20 and 40 episodes from the 48k noise-0.2 cells'
variance components; at m with 10 episodes they agree with runs/dev_protocol/sizing_20261207_011629.txt (7, 7, 30, 7).
Strongest objection: each count treats the episode variance as known, yet it is estimated from ten episodes (9 df), and
in two of the four cells (alpha 0.1 and the val selections) the moment estimate is negative and enters as 0. A plan that rests on a lucky small estimate
is under-sized. Fixable by re-analysis, done: experiments/crossed_design.episode_variance_upper (one-sided upper 80%
bound from MS_episode's chi-square law, Wilson-Hilferty quantile, within 1% of the tabulated values by test) and a new
column in experiments/size_from_dev.py; printout runs/dev_protocol/sizing_20261207_012924.txt. At that bound, with 10
episodes, the alpha 1 cell at noise 0.2 cannot reach 80% power at m with any seed count (point estimate: 30 seeds), the
val selections need 7 (7), alpha 0.3 needs 8 (7); against ZC1c's comparators Double-DQN needs 9 (6), Munchausen-DQN 8
(7) and PPO is unreachable at either. Consequence for the draft: fix the evaluation-episode count from the upper bound,
not the point estimate, and say so. tests/test_crossed_design_and_sizing.py 21 passed. The two earlier sizing printouts of
this morning (_011208, _011419) and _011629 are superseded by _012924 for the bound column only; their other numbers are
the same arithmetic.

## C-12 (01:37) Noise-gap stage 1 (runs/oc_sac_improvement/noise_gap_stage1_20261207_013510.txt)

What it shows: at noise 0.2 the critic's greedy drug beats the sampled actor in every SAC-family cell (g between
-0.00645 and -0.00909), and the printout classifies alpha 0 "actor-limited" and the others "partly actor-limited". Re-
analysis with the moments crossed interval, experiments/reanalyse_noise_gap_stage1.py ->
runs/results_critique/stage1_crossed_20261207_013625.txt (the stage-1 sampled rates reproduce the source reports exactly,
largest per-episode difference 0, every block):
1. The rule's threshold is read at the point estimate. With h = critic-greedy minus the midpoint of sampled and
   Double-DQN (interval below 0 = "closes at least half the gap"), every noise-0.2 cell is undetermined: alpha 0 h
   -0.00096 [-0.00275, +0.00083]; alpha 0.1 oc-sac +0.00010 [-0.00126, +0.00147], sac +0.00041 [-0.00124, +0.00205];
   val selections oc-sac +0.00045 [-0.00131, +0.00221]. The data say the actor accounts for about half the gap in every
   cell; the "actor-limited" against "partly actor-limited" split between alpha 0 and the rest is not supported.
2. The critic also limits: critic-greedy is still behind Double-DQN in every noise-0.2 cell (k +0.00717 to +0.00841,
   every interval above 0). So stage 2's either/or choice between the actor switches (i)-(ii) and the critic switches
   (iii)-(vii), made on the classification, would be a choice made on noise. Fixable by re-analysis of the decision:
   both families are indicated by the data. Sent to the session.
3. Rule defect at noise 0: "closes at least half of the gap" is applied where there is no gap (the agent is level with
   or ahead of Double-DQN: alpha 0.1 oc-sac gap -0.00055 [-0.00110, +0.00000], SAC -0.00065 [-0.00113, -0.00017]),
   giving "actor-limited" labels that mean nothing. Those rows should read "no gap to close". Descriptive rows only;
   fixable by re-analysis.
4. Z7's and Z10's SAC blocks are the same runs (SAC at 0.1 in both) and Z6's two agents are one run, so of the six
   noise-0.2 blocks four are distinct; a count of classifications must not double them.
Test: tests/test_crossed_design_and_sizing.py, 22 passed (the re-analysis on a synthetic stage-1 file).

## C-13 (01:47) Stage-2 switch screen, critiqued before any stage-2 run (decisions/2026-12-06-oc-sac-improvement.md, "Stage-2 cells")

No stage-2 outcome exists. Objections to the reading rule (experiments/summarise_oc_sac_improvement.py stage2):
1. "Closes the gap" reads the half-gap threshold at the point estimate (mean d <= -0.5 mean gap), the defect C-12 found
   in stage 1. Fix by re-analysis, before any run: read it with its interval, as h = (switch on minus off) + gap / 2
   paired by seed and episode, moments crossed interval below 0 -> "closes at least half the gap"; interval below 0 for d
   but h's containing 0 -> "helps, half not shown".
2. Seven switches are screened on the same 20 seeds with no correction, and the adopted one is the best of seven, so its
   measured gain is biased upward (winner's curse) and a false adoption has seven chances. Fix by a confirmation run,
   rule fixed now: any adopted switch is rerun alone on dev seeds 20-39 (unused by the screen) with the same command and
   rule; it enters any draft only if it closes at least half the gap there too, for both agents, with h's interval
   below 0. Cost: one launch of the same size as a stage-2 cell.
3. "Not worse" at noise 0 is absence of evidence (interval not above 0). With 20 seeds at noise 0 the paired SD of
   48k cells is about 0.001 (sizing printout), so harms near 0.0005 pass unseen. Fixable by stating a non-inferiority
   bound before the run (for instance the upper end of the crossed interval below +0.001, a tenth of m); the choice of
   bound is the agent's and must precede the outcome.
4. Off arm Z10 ran from 21a9b4c, on arms from ee8dae0 plus a patch: valid only with the bit-identity test passing on the
   shipped clone and equal fingerprints, which the rule already requires; the report records the patch SHA-256.
Sent to the session for the OC-SAC agent; nothing here changes a rule by itself.

## C-14 (09:43) Equal classes: ZA, ZA0, ZB (runs/train/train_20261207_010455_21446.json, _014136_66715, _010502_1806361)

Analysis outputs: runs/dev_protocol/sizing_20261207_094014.txt (crossed intervals), runs/results_critique/
tails_train_20261207_010502_1806361_20261207_094250.txt (per-seed view of ZB). The tails printouts _094127 and _094128
came from a first version of experiments/per_seed_tails.py whose label said "at or above 0.5" for a count of runs above
0.5; superseded by _0942xx, same arithmetic.
1. ZA (alpha 1) and ZA0 (alpha 1, critic_entropy 0): at noise 0.2 both tie (crossed [-0.00236, +0.00260];
   [-0.00156, +0.00341]); at noise 0 every run of both agents in both cells failed to learn (0 of 40 each), so noise 0
   says nothing. Under C-08's joint rule: ZA contains 0 -> the class-size explanation stands at alpha 1 at noise 0.2;
   ZA0 contains 0 -> the identity check passes. The alpha-1 advantage on (8,5,4,2,1) was only ever readable at noise
   0.2 (at noise 0 SAC learned 0 of 40 there), and the equal-class control removes it there. Agreed with the session.
2. ZB (alpha 0.3) at noise 0 is the finding the net picture leaves out. SAC fails less than OC-SAC by 0.00973, crossed
   interval [+0.00588, +0.01359] (OC-SAC minus SAC), median per-seed difference 0.00804 and IQM 0.00755, so it is spread
   over seeds, not carried by the two outlying seeds (4 and 14). "OC-SAC learned on only 20 of 40" is a threshold
   artefact: OC-SAC's per-seed share of the replanner's gain has median 0.500 (quartiles 0.379 and 0.611), sitting on the
   0.5 bar, while SAC's lies between 0.516 and 0.679. What is real is the shift: at alpha 0.3, noise 0, equal classes,
   OC-SAC stays more random over classes (class entropy 1.143 against 0.982 nats, from the report's policy_entropy)
   and fails more. With equal classes and tied embeddings the two actor objectives differ by a constant (the
   equal-class gradient identity is tested in tests/test_oc_sac.py), so the difference must enter through the critic:
   SAC's soft target carries gamma * alpha * log 4 more per quarter. The class-size explanation predicted a tie here and
   the tie failed, against OC-SAC. Not fatal to any reading; it changes the net picture (C-19).
   Re-run needed to attribute it; proposed with its rule fixed now, after ZB's outcome was seen, as a diagnostic of an
   anomaly that goes against the method, not a search for a win:
     ZB0: python experiments/train_agent.py --tier dev --condition c-given --class-sizes 4 4 4 4 4 --sigmas 0.0 0.2
          --quarters 24000 --episodes 10 --seeds 0 1 ... 39 --workers 82 --platform hpc-a --backend local
          --set temperature=fixed alpha=0.3 critic_entropy=0 --out runs/train
     Prediction: d = 0 up to floating-point drift at both noises. Reading by the t-interval and the moments crossed
     interval: both contain 0 at noise 0 -> ZB's gap is carried by the critic's entropy term (the soft-value offset), not
     by the actor's entropy space; either excludes 0 at noise 0 -> a defect in the equal-class identity at alpha 0.3,
     and ZB is not read until it is explained. Cluster cell (40 seeds, 24k, about 2 h on 82 CPUs, as ZA0).
3. The critic term also bears on every matched-temperature row on (8,5,4,2,1): there SAC's soft target exceeds OC-SAC's
   by gamma * alpha * sum_c q_c log n_c, policy-dependent, so a matched-alpha difference mixes the actor's pull toward
   the large class with the critic's offset. Nothing logged separates the two on (8,5,4,2,1); the val curve's
   critic_entropy 0 rows are the nearest evidence and were not designed for it.

## C-15 (09:43) ZC (lam 0.9), ZD (delay 3), ZE (learned c = 0.89)

- ZC and ZD: no evidence at either noise under the t-interval, and the crossed intervals agree (ZC [-0.00198, +0.00072],
  [-0.00204, +0.00137]; ZD [-0.00127, +0.00241], [-0.00408, +0.00146]). No objection beyond multiplicity.
- ZE: the session reads "OC-SAC lower at both noises". Under the moments crossed interval neither row excludes 0: noise 0
  [-0.00535, +0.00159] (t-interval -0.00188 +/- 0.00043, the episode term dominates), noise 0.2 [-0.02148, +0.00262].
  So ZE does not replicate the val c = 0.89 row beyond these ten episodes, and at noise 0.2 SAC learned 38 of 40. Both
  agents sit at 0.49-0.71 of the replanner's gain (tails_train_20261207_010653_2925858_20261207_094253.txt). Reading
  changes: "lower for these ten episodes only; not discriminating (C-08)".

## C-16 (09:43) ZC1a and ZC1b (runs/train/comparators_20261206_205632_1714034.json, _205655_164379.json)

Audit printouts runs/results_critique/audit_comparators_20261206_205632_1714034_20261207_093645.txt and
..._205655_164379_20261207_093647.txt; tails ..._205632_1714034_20261207_094252.txt.
- Check (a) holds: oc-sac in both reports reproduces Z10 on 40 of 40 seeds at both noises (per-episode difference 0,
  initial and final hashes equal on 40), and ZC1a's SAC reproduces Z10's SAC exactly (per-episode difference 0, final
  hashes equal on 40 of 40 at both noises).
- Mechanism-level SAC, the superseded check (b) read as two one-sided tests at m = 0.01 on the moments crossed 90%
  interval of mech-sac minus OC-SAC: noise 0 [+0.00085, +0.00904] sampled and [+0.00077, +0.00893] argmax; noise 0.2
  [-0.00302, +0.00085] and [-0.00330, +0.00056]. All four lie inside (-m, m): "equivalent within m" at both noises in both
  modes. At noise 0 the 95% crossed interval just excludes 0 against mech-sac ([+0.00003, +0.00986]); the mean +0.00495
  is carried by five seeds (5, 30, 34 at +0.054 to +0.056; 20 at +0.029; 24 at +0.012) while the median is +0.00018 and
  the IQM +0.00002. Mech-sac's lowest per-seed share is 0.518 against OC-SAC's 0.944: a reliability difference on a few
  seeds between two agents with the same optimum, which fits the training-path explanation (initial class masses
  proportional to n_c exp(l_c) for OC-SAC and exp(l_c) for mech-sac). The equivalence verdict holds in mean; the tail
  must be reported beside it.
- Hybrid-SAC and the replay-novelty agent: untuned, within 0.002 of OC-SAC, every crossed 95% interval contains 0 except
  the novelty agent's argmax row at noise 0 ([-0.00147, -0.00059]), which matches SAC's own argmax row (its control at
  the same action temperature), so the novelty bonus adds nothing visible. Descriptive only.

## C-17 (09:43) Stage 2 and E1b

- Off-arm seeds, checked from the files: every stage-2 report trained dev seeds 0-19 at both noises; the reading pairs
  them with Z10's seeds 0-19; platform fingerprints and evaluation episode seeds equal Z10's; initial weight hashes equal
  Z10's on 20 of 20 seeds for both agents and both noises in six reports, and on 0 of 20 for critic_norm=layer, whose
  added parameters change the hash by construction. The reports record code_diff_sha256 f4ba64a6... (dirty clone at
  ee8dae0). The session's off arm is the right one.
- Reading: no switch adopted; every h interval at noise 0.2 lies above 0, so "closes at least half the gap" is refuted
  for each switch at the one setting tried, which is informative at this resolution. Two qualifications for the net
  picture: each switch was tried at one setting (actor_lr 0.001, two actor updates, copy every 250, ...), so the null is
  about those settings, not the families; and 20 seeds were spent on seven switches without correction, which matters
  only for the two "worse" rows (actor learning rate and actor updates for OC-SAC at noise 0.2, both with lower bounds
  near 0: +0.0006 and +0.0002).
- E1b (runs/oc_sac_improvement/bakeoff_critic_norm-layer_20261207_093521.txt, 12k, 10 seeds): kept under its rule
  (both agents better and faster). With stage 2's layer-norm cell at 48k showing no change at noise 0 (non-inferior,
  d -0.00027 and -0.00034), layer norm reads as a sample-efficiency option, not an asymptotic one; E1b's seeds 0-9 are a
  subset of stage 2's, so the two are not independent. No objection to the keep.

## C-18 (09:43) Value of coupling, arm 1, P1 (runs/value_of_coupling/planner_20261207_011747_38658.txt)

The agent's reading (decisions/2026-12-07-value-of-coupling.md, "P1 read") is careful: control exact, harness equal to L1's
baselines bit for bit, floor and greedy-beats-aware flags applied. Two objections a reviewer would add:
1. The uncalibrated memoryless planner plans with lam = 0 and delay = 0 on the true kappa and delta, so its error grows
   with lam and delay by construction; "grows with lam" at noise 0 is close to a tautology for this comparator. Only the
   calibrated comparator (P2, now primary) tests whether modelling the coupling buys anything a fitted memoryless model
   cannot. Not fatal; P1 is correctly labelled beside-it.
2. On (2, 2) the memoryless replanner equals myopic greedy bit for bit in 23 of 24 cells (the agent's own descriptive),
   so there d is "aware planner minus greedy", not a value of modelling memory. Any wording about (2, 2) must say so.
No re-run proposed; P2 and P2b are already specified.

## C-19 (09:43) The session's net picture (decisions/2026-12-07.md, end of "Readings of the night's cluster reports")

The net picture as written: OC-SAC's only consistent advantage over SAC is at large fixed temperature with unequal
classes, which the equal-class control removes; at tuned temperatures they are within about 0.001; the SAC family trails
value-based agents and the greedy heuristic under noise, and seven switches do not close it. Corrections, each from the
files named in C-14 to C-17:
1. The equal-class control removes the advantage only where it was readable, alpha 1 at noise 0.2. At alpha 0.3 it does
   not tie: without noise SAC fails less than OC-SAC by 0.00973 (crossed [+0.00588, +0.01359]), spread over seeds. So
   the class-size explanation is not sufficient at alpha 0.3; a second, critic-side training effect is the leading
   candidate and is untested until ZB0 runs. The matched alpha-0.3 rows on (8,5,4,2,1), where OC-SAC is lower at 48k at
   both noises under the crossed interval, may be the class-size pull net of that opposite effect; they cannot be read
   as either alone.
2. "Within about 0.001 at tuned temperatures" holds at noise 0 (Z10, OC-SAC minus SAC +0.00051, crossed [+0.00001,
   +0.00102], against OC-SAC); at noise 0.2 the crossed interval is [-0.00461, +0.00022]. Say "within about 0.001
   without noise and within about 0.005 with noise 0.2, no direction shown beyond the ten episodes".
3. ZE gives no support either way under the crossed interval (C-15).
4. Mechanism-level SAC is equivalent to OC-SAC within m in mean at both noises, with a reliability tail at noise 0 on
   five of 40 seeds (C-16); identical objectives do not give identical training.
5. Everything is dev, on one seen instance family, ten evaluation episodes, and readings chosen per cell; the net
   picture is a map for a preregistration, not evidence for any claim.
Messages: C-14 to C-19 summarised to the session at 09:43.

## C-20 (09:45) ZB0 reader written before ZB0 lands (job 24446402, submitted 09:40)

No ZB0 report exists on this machine at 09:45. The session asks for both pre-fixed readings side by side with no choice
after the outcome. experiments/read_equal_class_control.py prints, at each noise level: d = OC-SAC minus SAC with its
95% t-interval, 95% and 90% moments crossed intervals, runs learned per agent and each agent's per-seed share of the
replanner's gain (quantiles); then the OC-SAC agent's rule (decisions/2026-12-06-oc-sac-improvement.md, ZB0: learned
counts within 4 of 40 and the crossed 90% interval inside +/- m -> "the offset explains ZB"; OC-SAC at most 28 and SAC
at least 36 -> "not explained by the offset"; otherwise "undetermined") and the C-14 rule (t and crossed 95% intervals
both contain 0 -> "identity holds"; either excludes 0 -> "defect"), noise 0 primary for both, noise 0.2 descriptive.
The two rules can disagree: the agent's rule can read "undetermined" when learned counts differ by more than 4 at a
threshold-hugging setting (C-14), and C-14's rule can read "defect" on a d inside +/- m. Both are printed; the
disagreement, if any, is reported as such. Tests: tests/test_crossed_design_and_sizing.py, 30 passed (both rules at
their boundaries; the printout carries both rules at both noise levels). P2 (value of coupling) will be critiqued as an
extension of C-18 when it is posted.

## C-21 (10:06) ZB0 reader updated to the superseded rule, still before ZB0 lands

The OC-SAC agent replaced its 09:40 ZB0 rule at about 10:05 with the C-14 rule (decisions/2026-12-07.md), before any ZB0
report exists here (none at 10:06). experiments/read_equal_class_control.py now prints, at each noise level, the
governing rule (C-14) first and the superseded 09:40 rule beside it for the record, plus runs learned with the exact
McNemar test on the seeds where exactly one agent learned (the agent's addition). Nothing else changed.
tests/test_crossed_design_and_sizing.py: 34 passed (McNemar against hand-computed binomial values).

## C-22 (10:26) Tracker gains the crossed interval; which logged readings depend on the ten evaluation episodes

Fix: experiments/track_oc_sac.py now computes, for every row with per-episode rates, the moments crossed seeds-and-
episodes 95% interval of OC-SAC minus the comparator (its own column), and flags "episode-conditional" where it and the
t-interval disagree on excluding 0. The t-interval verdict is unchanged (it is the pre-fixed dev reading); the flag only
qualifies it. tests/test_track_oc_sac.py 17 passed (an array with a shared episode effect separates under the t-interval
and not under the crossed one, and is flagged). Current tracker: runs/oc_sac_tracker/tracker_20261207_102552.md (220
rows from 161 reports; 38 rows episode-conditional).
What it shows, from that file (every row descriptive):
- Line B's test reports: the primary arm's "equivalent" is not episode-conditional; its noise-0 crossed interval is
  [-0.0007, +0.00058], well inside +/- m, so line B's verdict holds over episodes as well as seeds. The matched-0.1
  companion arm's descriptive noise-0.2 "lower" (-0.00399 +/- 0.00389) is episode-conditional (crossed [-0.00873,
  +0.00075]); report/2026-12-06-results-report-draft.md section 3.4 should say so where it lists the companion arms'
  separated intervals (owner's draft; not edited here).
- Val curve: of the 20 val rows reading "lower" or "higher", 5 are episode-conditional, among them matched 0.3 at noise 0.2 (crossed
  [-0.01112, +0.00100]), matched 0.03 at noise 0 (crossed [-0.00117, +0.00005]), c = 0.89 at noise 0.2 with critic
  entropy on (crossed [-0.02887, +0.00883]) and c = 0.77 with critic entropy off ("higher", crossed [-0.00076,
  +0.01262]); 8 compare with an agent that learned on fewer than half its runs (one of them also episode-conditional). The val c = 0.89 and c = 0.77
  rows at noise 0 with critic entropy on survive (crossed [-0.00941, -0.00070] and [+0.00270, +0.01359]).
- Dev: every 40-seed c = 0.89 noise-0 "lower" row of 2026-11-28 is episode-conditional (for example crossed [-0.00554,
  +0.00308] at 48k), as are Z10 at noise 0.2, and the alpha-1 noise-0 rows (which also compare with a non-learning SAC).
Consequence: much of the dev and val support previously cited for "OC-SAC lower" at learned or large temperatures holds
for the ten evaluation episodes only. Any preregistration must name its episode population and size episodes (C-11).

## C-23 (11:14) Value of coupling, arm 1, P2: the calibrated memoryless replanner (runs/value_of_coupling/planner_20261207_094716_82578.json, reading runs/value_of_coupling/addendum_20261207_111341.txt)

The agent's own P2 reading is not yet in its log; this extends C-18 from the files. What they show: the fit passes its
exactness check at the noise-free control (largest error 8.3e-17); at delay 0 the fitted response equals (1 - lam)
times the true kappa (0.0491-0.0505 at lam 0.5, 0.0186-0.0209 at 0.8, 0.0088-0.0107 at 0.9 on (8,5,4,2,1)), the rest of
the memory going into the background term; in all 30 fitted delay >= 1 cells on both instances and both noise levels
the fitted response is at most 0.0103, a tenth of the true kappa 0.10 (at most 0.0031 at noise 0), so the calibrated
model plans as if its own prescribing had almost no effect. Calibration fails
(reversion not positive) at (0.9, 1) and (0.9, 3) on (8,5,4,2,1) at noise 0, so those primary cells have no reading.
Strongest objections:
1. The calibrated comparator was made primary as the stronger honest memoryless baseline (Addendum 2, C5). At delay >= 1
   it is the weaker one: on (8,5,4,2,1) at noise 0 its gap to the aware replanner exceeds the uncalibrated comparator's
   in all six delay >= 1 cells it could fit ((0,1) +0.0072 against +0.0026; (0,3) +0.0106 against +0.0097; (0.5,1)
   +0.0217 against +0.0057; (0.5,3) +0.0182 against +0.0128; (0.8,1) +0.0380 against +0.0160; (0.8,3) +0.0274 against
   +0.0217); on (2,2) the two coincide. The agent anticipated the near-zero response (Addendum 3: its planner "reduces to
   choosing on current failure probabilities") but kept the "stronger" designation. Its gaps there track myopic
   greedy's (greedy minus aware in P1: +0.0058, +0.0077, +0.0231, +0.0186, +0.0408, +0.0284 for the same cells).
2. That is structural, not empirical: with a delay, no memoryless one-step law can attribute next quarter's pressure to
   this quarter's share, so every memoryless planner at delay >= 1 is near-greedy. Arm 1's delay >= 1 cells therefore
   measure "a planner with the right delayed model against near-greedy", which is true by construction, not a finding
   about the value of modelling the coupling. Fatal for any claim drawn from arm 1's delay >= 1 cells; not fatal for the
   delay-0 cells, where the calibrated fit identifies the immediate response and d_cal still reads larger and material
   at lam 0.5, 0.8 and 0.9 on (8,5,4,2,1) at noise 0 (+0.0102, +0.0253, +0.0211).
3. Under noise 0.2 on (8,5,4,2,1) the calibrated replanner beats the aware one in most cells (for example (0.8,1)
   -0.0185 [-0.0251, -0.0119], aware lower on 1 of 20 episodes), consistent with C-01's finding that reactive policies
   beat the mean-field planner under noise; the A7 flag correctly keeps these cells unread.
Fix by re-analysis (no run): the P2 reading states that the calibrated comparator is near-greedy and weaker than the
uncalibrated one at delay >= 1, confines arm 1's value-of-coupling reading to delay-0 cells, and names arm 2 (learned
agents on the memoryless view, which can learn delayed effects from returns) as the only test of the coupling's value at
delay >= 1. If a delay-aware but occupancy-unaware model is wanted as a third planner (it would separate the value of
knowing the delay from the value of knowing lam), it is a new comparator for the agent to specify before it runs.

## C-24 (11:20) E1c, n-step 3 with the tree-backup correction (runs/oc_sac_improvement/comparators_20261207_094225_77136.json)

The OC-SAC agent finished before E1c landed, so its pre-fixed readings (decisions/2026-12-06-oc-sac-improvement.md,
"E1c rule", fixed 02:1x) were run here, unchanged, with the agent's own script:
- Keep rule (experiments/summarise_oc_sac_improvement.py bakeoff against L1; runs/oc_sac_improvement/bakeoff_n_step-3+tree_backup_20261207_112022.txt): platform fingerprints equal
  to L1's, initial weights equal; OC-SAC d_F +0.0039 [-0.0093, +0.0172] neutral, d_S neutral, learned 8 of 10; SAC d_F
  -0.0017 [-0.0076, +0.0041] neutral, d_S neutral, learned 10 of 10 -> keep False: tree-backup n-step is dropped.
- E1a's open question (E1c minus E1a per agent, moments crossed 95%, experiments/audit_comparator_report.py:
  runs/results_critique/audit_comparators_20261207_094225_77136_20261207_112028.txt for OC-SAC and
  ..._base-reference-sac_20261207_112035.txt for SAC): OC-SAC -0.05933 [-0.07650, -0.04217], SAC -0.05663 [-0.06461,
  -0.04864], both below 0, and E1c's runs learned are 8 and 10 of 10 (at least 8 for both) -> under the rule: "the
  collapse was the missing correction". C-04's concern (an implementation fault) is answered in the direction of the
  uncorrected off-policy bias, not a code defect.
Objections: (1) the correction restores learning but buys nothing over one-step targets at 12k (neutral for both) and
costs OC-SAC two of ten runs that did not learn, so "n-step returns help" is not supported either; (2) E1a and E1c ran
from different commits (8d78c08 and 788de3f with a dirty tree); the default path is bit-identical by test and the
initial weights are equal on 10 of 10, so the contrast is valid; (3) ten seeds at one length and noise 0 only. Status:
read, not fatal; no re-run proposed. Sent to the session to log.

## C-25 (12:35) ZB0, equal classes, alpha 0.3, critic entropy 0 (runs/train/train_20261207_094218_3524172.json)

Readings printed side by side by the reader written before ZB0 landed (runs/results_critique/
equal_class_control_train_20261207_094218_3524172_20261207_123337.txt): at noise 0, OC-SAC minus SAC -0.00240, t95
[-0.00582, +0.00102], crossed95 [-0.00579, +0.00100]; the governing rule (C-14, adopted 10:05) reads "identity holds"
and the superseded 09:40 rule reads "the offset explains ZB"; at noise 0.2 the same two readings (crossed [-0.00214,
+0.00192]). The rules agree, so there is nothing to choose between. Joint with ZB: ZB's gap (+0.00973) lies outside
ZB0's crossed interval, so the attribution to the critic's entropy term is sharp at this resolution.
Objections and what they change:
1. The attribution is to the critic's entropy term as a whole, not to SAC's extra offset alone. Per agent, ZB0 minus ZB
   (runs/results_critique/audit_train_20261207_094218_3524172_base-reference-*_20261207_12335[67].txt): OC-SAC -0.00761
   crossed [-0.01383, -0.00140] (removing the term helps OC-SAC), SAC +0.00452 [-0.00233, +0.01136] (no evidence). The
   session's descriptive "removing the critic's entropy term also made SAC fail more" is a point estimate whose interval
   contains 0. What the data show is that with the term on, OC-SAC is hurt on this cell; the mechanism is not
   identified, and "SAC's gamma * alpha * log 4 offset" should be worded as the candidate, not the cause.
2. At noise 0 in ZB0 both agents learned on only 26 and 25 of 40 runs, per-seed shares spread from 0.04 to 0.88
   (tails_train_20261207_094218_3524172_20261207_123351.txt): the "identity" compares two unreliable agents. It still
   tests the identity, which is all the rule asks.
3. Consequence for the programme (C-19, item 1): on (8,5,4,2,1) every matched-temperature row has the critic entropy on,
   so a part of each OC-SAC minus SAC difference can come from the critic's soft target rather than the actor's entropy
   space; ZB/ZB0 show the critic-side effect can be of the order of m at alpha 0.3. A critic_entropy 0 version of the
   matched alpha 0.3 cell on (8,5,4,2,1) would separate the two there; it is a design for the session, not proposed as a
   corrected re-run (no experiment is invalidated).

## C-26 (12:35) Value of coupling V1 (runs/value_of_coupling/ablation_20261207_093554_2835319.json)

Re-analysis: experiments/reanalyse_value_of_coupling_ablation.py -> runs/results_critique/
vc_crossed_ablation_20261207_093554_2835319_20261207_123502.txt (d = plain minus full, paired by seed and episode).
1. Non-learning plain-view runs: the OC-SAC plain view learned on 6 and 5 of 10 runs in the coupled cells at noise 0
   (per-seed shares from 0.11 and 0.37 up to 0.72 and 0.67), so OC-SAC's noise-0 gaps are partly a learned-against-
   barely-learned contrast. SAC's plain view learned 10 of 10 in every cell; SAC's rows are the clean ones: +0.03057
   crossed [+0.02628, +0.03486] at (0.8,1) and +0.02150 [+0.01483, +0.02817] at (0.9,3), control +0.00018 [-0.00020,
   +0.00056].
2. Crossed interval: at noise 0 every coupled-cell gap and every change from the control survives (crossed equals t to
   the fourth decimal; the episode term is negligible here). At noise 0.2 OC-SAC's (0.9,3) "smaller" does not survive
   (crossed [-0.04798, +0.00031]); SAC's two reversals do ([-0.01935, -0.00536]; [-0.03214, -0.01457]).
3. Diverged-as-uniform sensitivity: no run diverged in any cell, so it equals the main reading.
4. Noise 0.2 and the SAC family's noise deficit: zeroing the occupancy, counts and pending blocks makes SAC fail less
   under noise in both coupled cells but not in the control (-0.00205 [-0.00627, +0.00216]); SAC's plain view at (0.8,1)
   fails 0.0748, near the greedy heuristic's 0.0716 on the same episodes, while the full view fails 0.0871. So at 12k the
   occupancy features, where they carry information, hurt the SAC machinery under noise. Double-DQN uses the same full
   observation and is not hurt (C-01), so it is an interaction of SAC's actor-critic with those features, consistent
   with stage 1 (actor and critic each account for about half the gap) and with the degradation with training length
   (stage 0). Caveats: 10 seeds, 12k, and the deficit was measured at 48k; under A7 no noise-0.2 cell is a value of the
   coupling. A discriminating cell for the noise-gap diagnosis, if the session wants one: Double-DQN on the plain view at
   noise 0.2 (if it improves too, the features mislead every learner under noise; if not, the problem is SAC's).
5. The prediction "grows with lam and delay" fails for SAC ((0.9,3) smaller than (0.8,1), change -0.0091 [-0.0165,
   -0.0016] in the agent's own file) and is no evidence for OC-SAC, as the session logged.
Test: tests/test_crossed_design_and_sizing.py, 35 passed (the re-analysis pairs the views by seed and episode, scores a
diverged run as uniform mixing and reports the change from the control).

## C-27 (12:37) Reading rule for ZK3 and ZK1, fixed before submission (no ZK report exists)

Cells (session, from the clean ee8dae0 clone): ZK3 = --set temperature=fixed alpha=0.3 critic_entropy=0, ZK1 = --set
temperature=fixed alpha=1 critic_entropy=0, both --tier dev --condition c-given --class-sizes 8 5 4 2 1 --sigmas 0.0 0.2
--quarters 24000 --episodes 10 --seeds 0..39. Partners: Z3 = runs/train/train_20261205_182559_425888.json (alpha 0.3)
and Z4 = runs/train/train_20261205_182600_2309375.json (alpha 1), the same cells with the critic entropy on (24k,
seeds 0-39, noise 0 and 0.2, episodes 10000-10009, fingerprint 1ccf4349..., commit 21a9b4c).
Logic: with critic_entropy 0 neither critic target carries an entropy bonus, so OC-SAC and SAC differ only in the actor's
entropy space (and in what that does to the data and, through the policy, to the critic). So in ZK, d_ZK = OC-SAC minus
SAC measures the actor-space effect; the difference in differences C = d_Z - d_ZK (per seed and episode: (OC_Z -
SAC_Z) - (OC_ZK - SAC_ZK)) measures what the critic's entropy term adds, interaction included.
Validity, checked first, or nothing is read for that pair: equal evaluation episode seeds and platform fingerprints; initial
weight hashes equal to the partner's on 40 of 40 seeds per agent and noise level (critic_entropy creates no parameters).
Per alpha and noise level, all paired by seed and episode, method-of-moments crossed 95% intervals (experiments/
crossed_design.py), the 95% t-interval beside each:
- A = d_ZK: "actor-space effect, OC-SAC lower" if the interval lies below 0, "higher" if above, "no actor-space effect
  shown" otherwise.
- C = d_Z - d_ZK: "critic-side effect lowers OC-SAC minus SAC" if below 0, "raises it" if above, "no critic-side effect
  shown" otherwise.
- Beside them, descriptive: d_Z with its crossed interval (Z3, Z4 as logged), and the per-agent changes OC_ZK - OC_Z and
  SAC_ZK - SAC_Z with crossed intervals, so a critic-side effect can be placed in one agent or both.
Non-learning flag: if either agent learned on fewer than half its runs in Z or in ZK at that noise level (the reports'
runs_learned), the pair is flagged "comparison with a non-learning agent" and neither A nor C is attributed; known now:
Z4 at noise 0 (SAC learned 0 of 40), so the alpha-1 noise-0 pair is descriptive whatever ZK1 shows. Each agent's
per-seed share of the replanner's gain (quantiles) is printed beside, since the 0.5 bar can split a continuous
distribution (C-14).
Joint sentence per pair, fixed now: A and C both shown -> "both the actor's entropy space and the critic's entropy term
contribute"; only A -> "actor-space"; only C -> "critic-side"; neither -> "neither part shown at this resolution". Four
pairs, two quantities each, unadjusted: dev diagnostics, and the count of separated intervals is printed with them.
The reader, experiments/read_critic_split.py, is written and tested before any ZK report exists.
- 12:37: experiments/read_critic_split.py written and tested (tests/test_crossed_design_and_sizing.py, 40 passed: each joint
  sentence on synthetic pairs, the non-learning flag withholding attribution, and a pair with unequal initial weights not
  read). No ZK report exists on this machine at 12:37.

## Status index at 12:49, for readers who take this file as input (each line self-contained; numbers from the files cited in the entry)

Methods used throughout: "crossed interval" = method-of-moments seeds-by-episodes 95% interval with Satterthwaite df
(experiments/crossed_design.py), which keeps nominal coverage in simulation; the t-interval over seeds holds the ten
evaluation episodes fixed; the two-level bootstrap in train_agent.py is conservative under noise and anti-conservative
when the episode term dominates (runs/results_critique/coverage_20261207_012219.txt).
- C-01 ZC1c: no analysis artefact; the SAC family trails untuned Double-DQN, Munchausen-DQN and greedy at noise 0.2, also
  at alpha 0. Status: read; parity tuning under a preregistration is the only fix for the tuning asymmetry.
- C-02 tracker and analysis fixes: done, tested (tracker now also prints the crossed interval, C-22).
- C-03 Z1-Z10 matched curve: alpha 1 noise 0 is a non-learning-SAC row; val selections at noise 0.2 are episode-conditional;
  alpha 0.3 survives at both noises at 48k. Status: re-analysed.
- C-04/C-24 n-step: E1a's collapse was the missing off-policy correction (E1c); tree-backup restores learning but gains
  nothing at 12k. Status: closed.
- C-05 occupancy form: descriptive only under the unruled DAC PRE-EMPTS hit. Status: owner.
- C-06 predictor v2: "no headroom found by this search", a lower bound. Status: wording only.
- C-07 v3 check: uninterpretable as logged; corrected check not run. Status: session.
- C-08/C-14/C-25 equal classes: alpha 1 ties at noise 0.2 (class-size explanation stands there); alpha 0.3 at noise 0 shows
  SAC better by 0.00973, attributed by ZB0 to the critic's entropy term, which hurts OC-SAC on that cell. Status: read.
- C-09 interval method: the agents' rules read the moments crossed interval. Status: adopted.
- C-10 L1 robustness evaluation: no instance separates at 10-seed resolution. Status: descriptive.
- C-11 sizing: size evaluation episodes with seeds; at the upper 80% episode variance some noise-0.2 cells cannot reach
  80% power at m with 10 episodes. Status: input to any preregistration (runs/dev_protocol/sizing_20261207_012924.txt).
- C-12/C-13/C-17 noise-gap stages 1-2: actor and critic each about half the noise-0.2 gap; seven switches at one setting
  each close no half-gap. Status: read; S3 pending under the same rule.
- C-15 ZC, ZD no evidence; ZE not discriminating and episode-conditional. Status: read.
- C-16 mech-sac: equivalent to OC-SAC within m (TOST, crossed 90%) at both noises, with a reliability tail on 5 of 40 seeds
  at noise 0. Status: read.
- C-18/C-23 value of coupling arm 1: P1 near-tautological; P2's calibrated memoryless comparator is near-greedy and weaker
  than the uncalibrated one at delay >= 1; only delay-0 cells inform. Status: re-analysis requested of the agent.
- C-19 net picture: corrected by the session.
- C-20/C-21 ZB0 reader; C-22 episode-conditional rows (38 of 220 at 10:25); line B's primary holds under the crossed interval.
- C-26 value of coupling V1: SAC's noise-0 gaps (plain view fails more) survive; at noise 0.2 the plain view helps SAC,
  a lead for the SAC noise deficit. Status: read.
- C-27 ZK3/ZK1 rule fixed before submission; reader tested. Status: waiting for jobs 24452273 and 24452275.
