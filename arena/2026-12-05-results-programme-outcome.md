# Arena outcome: the results programme (2026-12-05)

Criteria: arena/2026-12-05-results-programme-criteria.md, written before the proposers were spawned. Three
arena-proposer agents with identical briefs; reports filed verbatim as proposal-1, -2, -3. A blind arena-judge read the
criteria, the three files, and the runs/, pending/ and inbox/ files they cite, to check quotations.

## Judge's ranking

1. **Proposal 2**: hidden, symmetric per-mechanism kernel scenarios plus lagged, sampled surveillance; worst-scenario
   expected failure as primary metric; a pre-training gate (P1 robust optimum has mechanism entropy > 0, P2 class entropy's
   best alpha beats alpha 0 by more than m, P3 class entropy beats drug entropy by more than m) frozen before training; the
   widest comparator set with the protocol's 17 configurations each; Hybrid SAC treated as an equivalence envelope, not a
   target; nulls N0-N3 including "hedging, not learning" and "memory erases the gap". Defects: no arm where SAC is
   predicted to win; a max-over-scenarios metric is open to "rewards hedging by design".
2. **Proposal 3**: robustness dissociation (train on the nominal model; evaluate on E_mech where OC-SAC should win and
   E_drug where SAC should be no worse), gated by a predictor; the most honest and hardest to dismiss as built to win;
   follows the logged reduced Claim S design. Defects: a parity breach (9- or 7-point grids for non-SAC comparators
   against 17), and temperatures tuned on E_mech only.
3. **Proposal 1**: the strongest theory (s-rectangular robust MDP, mechanism marginal as sufficient statistic, min-over-alpha
   predictions, crossed arms M/D/S, EXP3 comparators), but its primary arm needs the declared-policy adversary that the
   simulator arena rejected, and its Claim S plan reuses instances whose outcomes were seen.

## Quotation check

Verified: line B's primary interval, m as 0.079 of U - R, the paired SDs, alpha 3 learned 0 of 10 for both agents, the
entropy shares and bias bound, Claim A second family D = -1.165 "pass", the exhausted test episodes, the B1 seed collision
(draft line 8 against selection line 85), Wright eq. 22/28, evo_dm defaults, MVI(q) and M-DQN tables, Kratz and Adamczyk
Table 2. Misquotations: proposal 1 "58 cells" (52); proposal 1 says B1 used seeds (B1 never ran) and does not flag the
collision; proposals 1 and 2 adopt the 52-cell Claim S extension that the 2026-11-30 adversarial review invalidated
(seen instances, R6 cannot fire, V5 cannot fail); proposal 2 lists four of "S-X1 to S-X5"; proposal 2's "only at alpha 1
or above" omits noise 0.2 from 0.3, the decoupled critic at 0.3, and learned c = 0.77 going the other way; proposal 2's
"lever (ii) already running" was unconfirmed. Nichol 2015 counts are unverified "reported by" values until a gatherer files them.

## Disagreements

Source of mixing value (policy-aware adversary; hidden scenarios plus lag under a worst case; misspecification with
nominal training); primary metric (adversarial share of the robust replanner's gain; worst scenario; mean over E_mech);
a control arm where SAC should win (1 and 3 yes, 2 no); Hybrid SAC (beatable; envelope; secondary with ratio grid);
tuning budget (17 for all; 17 plus 49 for Hybrid; 9 or 7 for non-SAC); planners as normaliser or references; MinRed run,
reimplemented or cited; memory variants and EXP3 only in one proposal each; seed floor 10, 20, or formula; tuning
structures (one per arm; all three test structures; dev structures only); B1 as caveated run, optional check, or gate;
Claim S full or reduced; rung 1 with or without extracted Nichol targets; cheapest falsifier gated on a patch, a
mean-field script, or existing checkpoints.

## What all three missed

The simulator arena's outcome (declared-policy adversary rejected; adverse cells with measured within-class rows and a
coarsened map adopted, which are the natural SAC-favoured controls); line B's ceiling (both agents at 0.970 of the
replanner's gain made "lower" unreachable; no proposal fixes a ceiling or headroom rule on measured references before any
gap is seen); no manipulation check that trained agents realise the different mechanism marginals the predictor assumes;
the matched curve is not uniformly favourable (learned c = 0.77 goes against OC-SAC; at fixed 1 SAC learned 0 of 10 and
OC-SAC 10 of 10); B1's val_commit drift once ocmdp/agents changes; the material gathered this session (abx_amr_simulator,
Ashlag et al. state-entropy robustness, Lee and Blumberg PPO, the comparator registry); constrained MDPs making the optimum
stochastic under an equal-cost budget; power for an intersection-union rule over ten or more comparators; the changed
execution model under v3.

## Decision (session, under the owner's standing instruction to decide and log)

Adopt the judge's recommendation:
- OC-SAC: proposal 2's design mapped onto the adopted v3 (hidden mechanism co-selection scenarios M3, cost M5, lag M4 only
  if built), plus proposal 3's dissociation using v3's measured within-class-rows cell and coarsened-map cell as the
  preregistered arm where SAC is predicted no worse, with temperature tuning symmetric across arms; plus proposal 1's
  predictor rigour (min-over-alpha prediction per agent; V_rand - V_det against 2m before training). Parity: 17
  configurations for every learned comparator; Hybrid SAC is an equivalence envelope; uniform-over-mechanisms, memory
  variants, domain-randomised alpha 0 and EXP3-over-mechanisms are nulls or references. No policy-aware adversary.
- Before any predictor output is read: a ceiling or headroom rule on measured reference quantities, a manipulation check
  on realised class marginals, and the primary-metric choice (worst scenario only together with the reversal arm, or
  Bayes mean), drafted under pending/ for the owner.
- Claim A: pending E1-E5 as a separate claim A-acc with the known-effect bootstrap calibration; the owner decides whether
  the bar on a third attempt covers it and owns the seeds.yaml range.
- Claim S: the reduced diagnostic on fresh cells only, as decided 2026-11-30; S-X2 needs no run.
- Rung 1: Nichol 2015 with exact targets once filed from the paper; the beta-lactam caveat recorded; abx_amr_simulator to
  the owner as a rung-3 shared-ground candidate.
- B1 is not frozen as drafted: seed collision with line B's matched arms, agents that did not learn at alpha 3, and
  val_commit drift. Owner's decision.
- First week, no cluster: decisions and owner items; predictor extension under experiments/ with tests, hashed outputs
  under runs/; evaluate lever (ii) checkpoints under a pre-written rule; Claim A-acc scorer, nulls, power and severity
  simulation, bootstrap calibration; Claim S reduced diagnostic built on fresh cells; Nichol targets gathered; mechanism-
  level SAC, uniform-over-mechanisms and Hybrid SAC implemented with a dev tie check; a lit-scout PRE-EMPTS pass on
  mechanism-level entropy under mechanism-level uncertainty, with Ashlag et al. in full text.

## Addendum, 2026-12-06 (appended; nothing above is edited, and no proposal file is changed)

1. **The robustness rationale carries no theoretical weight.** The adopted design rests in part on the argument that
   maximum-entropy RL lower-bounds a robust objective. Theorem 4.1 of arXiv 2506.07085 states that no entropy
   regulariser solves a kernel-robust RL problem exactly, a mechanism-pushforward entropy included (decisions/2026-12-05.md,
   the reviewer entry timestamped 18:40). Worst-scenario failure stays a candidate primary metric, but any claim it
   supports is empirical, on a stated scenario set, and cites that theorem.
2. **The B2 gate reading is narrowed.** The entry "N0 fires; the B2 training programme for this scenario family does not
   start" (decisions/2026-12-05.md) was narrowed by an adversarial review (decisions/2026-12-06.md) and the predictor's
   second version confirmed the narrowing: on line B's kernel and the session's shock family, the alpha-0 class schedule's
   worst-scenario failure exceeds the robust optimum's by at most 0.00758 on every structure and family
   (runs/predict/robust_v2_20261206_161303_46200.json, _163951_46212, _165832_46208, _183440_46204, field
   gates.headroom), below the 2m = 0.02 pre-gate, so every family is classified "no headroom" by the script itself. The
   gate could not discriminate between entropy spaces on this kernel; it does not show that entropy buys no robustness.
   The licensed consequence is "B2 is not trained on this kernel and family". The gate ran on the toy kernel, not on the
   adopted v3 parameters (M1, M3, M5), so the adopted programme stays ungated until the owner applies the v3 patch and a
   new dated cell file with M3's family exists.
3. **The cell file's P1 wording and the script's reading disagree** in experiments/cells/2026-12-05-robust-scenarios.json
   ("the robust mixed optimum") against experiments/predict_robust_gap.py (whichever robust schedule is better); the
   2026-12-06 cell file states the reading the script applies. The first script version (SHA-256 e4a665ba...) is not on
   disk, so its four superseded outputs under runs/predict/ cannot be re-derived and are never cited.
4. **Line B's ceiling, now printed.** The headroom the judge found missing is printed for every arm in
   runs/line_b/secondaries_20261206_191455.txt (experiments/line_b_secondaries.py): at noise 0 each agent's mean sits
   +0.0036 to +0.0048 above the planner references, so OC-SAC's mean would have had to sit 0.0057 to 0.0062 below the
   every-quarter replanner for d to reach -m. A ceiling or headroom rule on measured references is fixed before any gap
   is read in every later preregistration.
5. **B1 as drafted is not frozen**, as decided above; the corrected draft is
   pending/2026-12-06-b1-matched-temperature-draft-2.yaml, with the fresh test-seed range left to the owner.
