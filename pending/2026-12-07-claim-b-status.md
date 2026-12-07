# Claim B (OC-SAC against SAC): honest status for the owner, 2026-12-07

Written by the dedicated OC-SAC session; revised at about 10:05 after an adversarial review (its findings are listed in
decisions/2026-12-06-oc-sac-improvement.md, "Status note revised"). Every number is read from the file named beside it.
All are dev or val diagnostics except line B, the one test-tier result. Nothing here is a claim or a sentence for a
draft. Sign convention throughout: d = OC-SAC minus the named agent in expected failure rate, so **negative means OC-SAC
fails less**. Intervals are 95%, method-of-moments crossed seeds-and-episodes ("crossed") unless marked "t" (over seeds).
m = 0.01. "Learned" = more than half the every-quarter replanner's gain over uniform mixing.

## 1. Where the comparison stands

**1a. At the tuned temperatures OC-SAC's entropy term is effectively off, and the test is a tight null.** Line B, test
tier, noise 0, (8,5,4,2,1), 48k: d = -0.0001, t [-0.0007, +0.0006], 10 seeds, both 10 of 10 learned
(runs/line_b/score_line_b_20261130_142814.txt). The scorer flags the arm "entropy against effectively none": OC-SAC's
selected alpha (0.03) carries a realised entropy share of 0.0001 (runs/val_selection/selection_48000.txt), and on val at noise 0
fixed 0, where the agents are identical, scores 0.1286 against OC-SAC's selection 0.1281 and SAC's 0.1284 (same file). Both agents reach 0.970 of the replanner's gain and
tuned cycling 0.952 (score file), so any two agents as good as a fixed rotation differ by less than m: "equivalent within
m" says little beyond "the interval contains 0". The entropy-space reading of line B is its matched arms: both at 0.03,
d = +0.0004, t [-0.0017, +0.0026]; both at 0.1, d = -0.0001, t [-0.0013, +0.0011].

**1b. On dev, at the same selections and noise 0, OC-SAC fails slightly more than SAC.** 48k, 40 seeds: d = +0.00051
[+0.00001, +0.00102]; 24k: +0.00103 [+0.00017, +0.00190] (runs/dev_protocol/sizing_20261207_011629.txt); in the
most-probable-drug mode at 48k, +0.0010 [+0.0005, +0.0014] (runs/oc_sac_improvement/table_20261207_093717.txt); with
critic LayerNorm at 48k, +0.00063 [+0.0002, +0.0010] (runs/oc_sac_improvement/stage2_critic_norm-layer_20261207_093418.txt).
All within m. Untuned Munchausen-DQN also fails less than OC-SAC at noise 0: d = +0.0009 [+0.0003, +0.0014]
(runs/oc_sac_improvement/table_20261207_093745.txt).

**1c. At matched temperatures above both agents' optimum, OC-SAC fails less, robustly only under noise.**
- Noise 0.2 (consistent across lengths): fixed 0.3, 24k d = -0.00332 [-0.00560, -0.00103], 48k -0.00345 [-0.00638,
  -0.00052]; fixed 1, 48k -0.01115 [-0.01810, -0.00420] (sizing file); fixed 1 on val, -0.0109 t [-0.0185, -0.0034]
  (selection file).
- Noise 0, fixed 0.3 (not consistent): 12k +0.00173 [-0.00047, +0.00394]; 24k -0.00020 [-0.00155, +0.00114]; 48k
  -0.00220 [-0.00423, -0.00017] (one cell, reproduced exactly by a second launch); 96k -0.00217 [-0.00455, +0.00020]
  (sizing file); val -0.0001 t [-0.0018, +0.0015]. Not evidence.
- Noise 0, fixed 0.3 with the decoupled critic (critic_entropy 0, no entropy in either critic's target): OC-SAC lower at
  every length, 12k -0.00528 [-0.00848, -0.00208], 24k -0.00315 [-0.00564, -0.00066], 48k -0.00238 [-0.00340, -0.00135],
  96k -0.00214 [-0.00368, -0.00060] (sizing file); val -0.0020 t [-0.0031, -0.0010] (selection file).
- Noise 0, fixed 1 and 3: SAC learned on 0 of 40 (dev) and 0 of 10 (val), so those rows compare a learning agent with a
  non-learning one, or two non-learning ones.
- What this is: with interchangeable drugs and tied embeddings, drug entropy is class entropy plus sum_c q_c log n_c, so
  "the entropy space" and "the class-size term" are the same thing here, not rival explanations. The one-shot form of
  that identity and its pull toward large classes is published ("Equivalent Optima, Different Policies", AI Engineering
  2026, gathered in inbox/2026-11-30-b1-preempts-recheck.md, unpromoted). These rows are its measured task-level
  consequence at temperatures neither agent would be tuned to.

**1d. The equal-class control did not tie where predicted.** (4,4,4,4,4), both at 0.3, 24k, 40 seeds
(runs/train/train_20261207_010502_1806361.json, summary fields): at noise 0, d = +0.00973 (t half-width 0.00372),
P(OC-SAC fails less) 0.246,
OC-SAC learned on 20 of 40 runs against SAC's 40 of 40; at noise 0.2, no difference (+0.00067, t half-width 0.00171; same file, P 0.446). The
prediction fixed before submission was a tie at both noises (decisions/2026-12-07.md). With equal classes the two
objectives differ only by SAC's drug-independent critic bonus (alpha log 4 per later quarter); the actor gradients
coincide (tests/test_shared_machinery.py). So the control's noise-0 failure is a training-dynamics difference produced
by the critic's entropy term, unless ZB0 says otherwise. The same reasoning must apply to every OC-SAC-versus-SAC
difference, in either direction: the coupled-critic rows of 1b and 1c carry the same confound; the decoupled-critic
rows of 1c do not. ZB0 (the same cell with critic_entropy 0, job 24446402, running) is read by the analyst's stricter
rule: both its t and crossed intervals must contain 0, or the equal-class identity has a defect.

**1e. The learned-temperature rows do not discriminate.** c is a fraction of each agent's own entropy range (log 5 against
log 20), so the agents end at different class entropies. c = 0.89 favours OC-SAC (48k d = -0.00123 [-0.00554, +0.00308];
-0.00244 [-0.00635, +0.00146] in a second launch; val -0.0051 t [-0.0063, -0.0038]); c = 0.77 favours SAC at every length (12k +0.00608 [+0.00379, +0.00837];
24k +0.00710 [+0.00500, +0.00919]; 48k +0.00778 [+0.00464, +0.01092]; 96k +0.00618 [+0.00289, +0.00948]; sizing file) and on
val (+0.0081 t [+0.0062, +0.0101]). Both agents fail far more there than at their fixed optimum.

## 2. Under resistance noise 0.2 the whole SAC family under-performs simple baselines

Same 40 dev seeds and episodes, 48k (runs/oc_sac_improvement/table_20261207_093752.txt, noise_gap_stage0_20261207_010633.txt).
OC-SAC at 0.03 against: untuned Double-DQN d = +0.0138 [+0.0091, +0.0185]; untuned Munchausen-DQN +0.0148 [+0.0108,
+0.0189]; PPO in its library's evaluation mode (most probable drug) +0.0105 [+0.0053, +0.0157], in the sampled mode
+0.0026 [-0.0055, +0.0107] (unresolved); the myopic greedy heuristic +0.0194 [+0.0178, +0.0211] (noise_gap_stage0_20261207_010633.txt; its intervals are t-intervals
over seeds, experiments/diagnose_noise_gap.py). Every SAC-family agent
(SAC, mechanism-level, the hybrid interpolant, the state-novelty variant) is in the same place (table files).
- The deficit is in the SAC machinery: at alpha 0, where OC-SAC and SAC are one run, the gap to Double-DQN is +0.0163
  t [+0.0135, +0.0190] (stage 0).
- Every SAC agent fails more at 48k than at 24k under noise 0.2 (by +0.0034 to +0.0045, t intervals above 0) while
  improving with length at noise 0 (stage 0); DQN was run at 48k only, so its own length dependence is not measured.
- The actor does not take its own critic's best drug: the critic's greedy drug fails 0.0065 to 0.0091 less than the
  sampled actor, against gaps to Double-DQN of 0.0138 to 0.0163, and still trails Double-DQN (stage 1,
  runs/oc_sac_improvement/stage1_20261207_013612.txt; the analyst's direct test runs/results_critique/stage1_crossed_20261207_013625.txt).
- None of seven single machinery switches closes half of it (stage 2, runs/oc_sac_improvement/stage2_*_20261207_0934*.txt).
  Two actor switches made OC-SAC worse at noise 0.2 (actor_lr 0.001: +0.00693 [+0.0006, +0.0132]; actor_updates 2:
  +0.00601 [+0.0002, +0.0118]) while SAC's intervals contained 0; the between-agent contrast is unresolved (+0.00586
  [-0.0016, +0.0133] with actor_lr 0.001). The single critic was "not shown non-inferior" at noise 0 for OC-SAC only.
- The noise-0.2 rows of section 1 inherit two limits: temperatures were selected on the noise-0 mean only (noise 0.2 is
  descriptive in the val printout), and L* is qualified at noise 0 only. At the selections the noise-0.2 gap is
  -0.00106 [-0.00345, +0.00133] at 24k and -0.00220 [-0.00461, +0.00022] at 48k: part of the 48k edge is SAC degrading
  faster with length (+0.00453 against OC-SAC's +0.00339, stage 0). Several stage-2 switches remove the edge entirely
  (with LayerNorm +0.00008, with the double-Q target +0.00012).

## 3. Shared improvements

- Critic LayerNorm, 12k, noise 0 (runs/oc_sac_improvement/bakeoff_critic_norm-layer_20261207_093521.txt): both agents
  fail about 0.0095 less (OC-SAC -0.0096 [-0.0178, -0.0014]; SAC -0.0095 [-0.0163, -0.0027]) and learn faster early,
  OC-SAC by more (-0.0821 [-0.0951, -0.0690] against -0.0414 [-0.0468, -0.0360], t over seeds): the gains are not shown
  equal. The change it makes to OC-SAC minus SAC is not resolved (+0.0006 [-0.0003, +0.0015] with it, +0.0007
  [-0.0060, +0.0075] without, same file). At 48k it is non-inferior at noise 0 and closes none of the noise gap.
- Uncorrected n-step returns (n = 3) collapsed both agents (no run learned; E1a). Under its rule it is dropped; this is
  not evidence that multi-step returns do not help, and a 10-of-10 to 0-of-10 collapse reads as an implementation fault
  until the tree-backup variant (E1c, running locally) is read. The target's code was checked against a brute-force
  computation; that checks the code, not the method.

## 4. What the evidence does not support

- That OC-SAC is better than SAC at the tuned optimum (1a, 1b); at noise 0 the dev evidence leans slightly against it.
- That OC-SAC's advantage at large alpha is anything beyond the class-size identity's predicted consequence (1c), or that
  it is free of the critic's entropy-term confound (1d), except in the decoupled-critic rows.
- That mechanism entropy buys robustness to kernel perturbations or partial observation (the 12k robustness read had no
  perturbed instance excluding 0, decisions/2026-12-05-oc-sac-vs-sac.md; Theorem 4.1 of arXiv 2506.07085 rules out an
  exact robustness result for any entropy regulariser).
- That OC-SAC is a strong stewardship agent under noise (2).
- "At equal treatment cost": no treatment cost is modelled and every policy gives one drug per quarter; the claim's
  clause is untested (line B's score file says so).
- The mechanism-level SAC row: it is untuned and runs at OC-SAC's alpha; at noise 0 it reads "equivalent within m" on a
  90% interval [+0.0009, +0.0090] that excludes 0 and whose upper end is close to m, its mean +0.0049 driven by a few bad seeds (IQM
  +0.0000, table_20261207_093717.txt).

## 5. Which preregistration is still worth running

- **Not a superiority test at the tuned optimum, at either noise level.** The noise-regime draft
  (pending/2026-12-07-claim-b-noise-regime-draft.yaml) predicts "equivalent within m" or "inconclusive". Its regime was
  chosen after dev outcomes were seen (the analyst's C-09.4), its 40 test episodes would include line B's first ten whose
  noise-0.2 outcomes are seen, and at noise 0.2 m = 0.01 is close to the SAC family's whole gap to Double-DQN (+0.0138). It is worth
  running only as a null with Double-DQN, Munchausen-DQN and the greedy heuristic in it (the draft carries them), with
  fresh test episodes, and with the SAC family's noise deficit fixed or stated as a limitation.
- **B1 as drafted is not the honest form of 1c.** It fixes alpha 3 at noise 0 (pending/2026-12-06-b1-matched-temperature-draft-2.yaml),
  where neither agent learns (0 of 10 on val, 0 of 40 on dev) and on the dev episodes uniform over drugs fails 0.2508
  against uniform over mechanisms' 0.2051 (runs/oc_sac_improvement/comparators_20261207_004258_18713.json); its H1 ("OC-SAC lower") is close to
  guaranteed and only H2 (the size within a factor of two of the mean-field prediction) can fail. Its regime was picked
  where the val curve showed OC-SAC failing less; only its class structures are held out. If run, it should be recast as
  a test of the predictor (H2 alone), say "entropy-dominated policies", and cite the one-shot identity as the prior result
  it measures.
- **Nothing aimed at finding a regime where OC-SAC wins.** The honest routes to a meaningful advantage change the problem:
  a task-level reason for spread (a stewardship cost of concentrated pressure, the v3 environment's within-quarter
  channel, an equal-cost budget that makes the optimum stochastic), each a new design with its own preregistration and the
  value-based agents and the greedy heuristic as comparators.

## 6. Open items for the owner

1. The DAC PRE-EMPTS ruling (occupancy-mixture entropy) and the unread OpenReview item WZ88blgtwX, before any novelty sentence.
2. The pushforward-entropy normalisation defect on non-one-hot C (decisions/2026-12-06-oc-sac-improvement.md), before any
   measured C is used with the pushforward space.
3. ZB0 is running (job 24446402); stage 3 (exploration coverage, the last noise-gap switch before the stopping rule) is
   proposed with its rule (decisions/2026-12-06-oc-sac-improvement.md).
4. Commit the session's working tree (ocmdp/agents/oc_sac.py with the off-by-default switches, tree-backup and the
   exploration floor, default path bit-identical; experiments/summarise_oc_sac_improvement.py, power_claim_b_noise.py,
   diagnose_noise_gap.py, evaluate_critic_greedy.py; their tests; the pending drafts). Committing ocmdp/ changes the code
   behind B1's val_commit: a B1 launch would then need a clean clone at a commit whose training code equals the val
   commit's, or a new val reference.
