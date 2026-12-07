# Arena criteria: the changes that most strengthen the A-acc test before it is frozen

Written 2026-12-07, before any stage-3 prediction on the E5 grid exists and before any gate is rerun. Nothing at a drawn
A-acc setting has been measured at any tier. The A-acc build is described in decisions/2026-12-05-claim-a-acc.md and
pending/2026-12-05-claim-a-acc-prereg-draft.yaml (a draft; nothing is frozen). The design it builds is
pending/2026-11-30-claim-a-next-test-design.md (E1-E6).

## The decision

Which changes, made now and from design-time information only, most strengthen A-acc (the blind stage-3 closure's
placement of the noise crossing of planned_once_minus_greedy, scored against crude kappa-aware comparators on fresh
settings) before the owner freezes it. A proposal must answer each of the following, concretely enough to implement, and
may add others:

- **Q1. No-fold.** The 2026-12-06 build moved the no-fold variant out of the intersection-union rule into the reported
  set, because on interior lines its placed crossing lay a median of 0.02 to 0.04 in |log sigma| from the theory's (power
  file, field median_log_ratio_to_theory) and the tie clause would then fail a true theory. That was computed from the
  7-sigma stage-3 table, where no-fold is evaluated only at sigma 0.2, 0.4 and 0.8. Keep it out, put it back, or put it in
  under a rule (state the rule, and fix it before the E5-grid predictions exist).
- **Q2. Sigma above 0.8.** The E5 grid runs to 1.6 (0.025 x 2^(k/2), k = 0..12). Above 0.8 the environment reflects most
  shocks and the effective noise saturates; whether any line changes sign there is not measured. Keep 1.131 and 1.6 in
  the family, drop them, or keep them only as a censoring device. Whether sigma beyond 0.8 belongs in the instance family
  is the owner's decision (scope); the proposal recommends.
- **Q3. The permutation seed.** 20261205 was set by the implementer before any simulation (decision log, "The lattice
  draw"). The per-setting design-time gate outcomes under that permutation have since been seen by this session (draft,
  power_gate block). Keep the seed, replace it, or replace the mechanism.
- **Q4. The alpha family.** A-acc as its own family at one-sided 0.025 (intersection-union, no split), or inside Claim A's
  family with explicit alpha spending (Claim A's two tests spent 0.0375 as run), or another account.
- **Q5. Extending the stage-3 predictions to the E5 grid without breaking blindness.** stage3_compute.py
  (predictions/claim-a-2026-11-28/stage3/) hard-codes its closure grid SIG = [0.025, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.6,
  0.8] and the no-fold grid (0.2, 0.4, 0.8); stage3_predict.py hard-codes GRID and asserts it against the settings file.
  Both are committed and pinned by hash in predictions/claim-a-2026-11-29/SHA256SUMS. Stage 3 reads no measured map and
  makes no random draw. Say who computes the E5-grid predictions, from which inputs, with what code change (the design
  says the equations stay unchanged and the change is committed before any prediction), how they are hashed and logged,
  and how anyone can later verify they were fixed before any held-out value at an A-acc setting existed.
- **Q6. The gate itself.** The design-time gate is applied per setting; 4 of the 14 unspent settings passed, every failure
  on power (severity was met everywhere). Whether a per-setting power gate re-introduces selection for theory-comparator
  disagreement, which E4's random draw was meant to remove, and what replaces it if so (a joint gate on the first k
  settings in permutation order, more episodes, more settings, or a different bar).
- **Q7. The noise model and base map of the gate.** The 2026-12-06 gate took its spreads, its residual correlation and
  N1/N2's base crossings from runs/phase/phase_20261126_184038_27744.json (dev, 4-sigma grid to 0.4). Claim A's second
  test pinned runs/phase/phase_20261128_225704_2057779.json (dev tier, base setting kappa 0.1, delta 0.05, horizon 40,
  7-sigma grid to 0.8, 40 episodes; launch record identifiers). The remediation tracker (R-43) lists the mismatch. A
  session that decides anything about Claim A may not read values from runs/phase/phase_20261126_* (see hard
  constraint 2), so a gate rerun in such a session cannot use that file. The draft's run order also plans an E5-grid dev
  base map (cluster, about 0.9 node-hours by the design's estimate, not measured). Say which map the design-time gate
  rerun uses now, which one the freeze-time gate uses, and how robust the gate must be to the noise model.

## What the decision affects downstream

The new dated draft preregistration under pending/, the cluster cost of A-acc, the sentence a pass or each failure
licenses, and whether a hostile reviewer can say that the settings, comparators or bars were chosen to let the closure
win. The owner freezes the preregistration; this arena only recommends.

## Hard constraints

1. Blindness. No agent opens any file under runs/claim_a/ (held-out results). No agent reads values from
   runs/phase/phase_20261126_* or from any held-out (test-tier) map; file names and configuration identifiers (a launch
   record's args, a report's instance block) only. Files that may be read: CLAUDE.md; this file; the A-acc decision log
   and draft named above; the design proposal; pending/2026-12-06-remediation-tracker.md (Claim A items);
   experiments/claim_a_acc_*.py, claim_a_power.py, claim_a2_score.py, score_phase_predictions.py,
   null_phase_predictions.py; tests/test_claim_a_acc.py; predictions/claim-a-2026-11-28/stage3/*.py and stage3.md;
   predictions/claim-a-2026-11-29/README.md and SHA256SUMS; runs/claim_a_acc_design/ (design-time simulation outputs,
   not held-out results); preregistrations/ (read only); inbox/2026-11-29-claim-a-planner-boundary-lit.md and
   inbox/2026-11-30-claim-a-improvement-lit.md; the web.
2. Every choice is fixed from predictions and design-time simulation only. A choice that depends on a design-time
   computation not yet run (for example, whether no-fold separates from the theory on the E5 grid) must state its rule
   now; the computation then runs under that rule. Already seen at design time, and to be disclosed: the 2026-12-06
   per-setting gate outcomes under seed 20261205; the post hoc exploratory scores of Claim A's second test (design,
   section 2).
3. The closure's equations stay as committed. Extending its evaluation grid is a code change; the 2026-11-28 scripts and
   their hashes are not edited.
4. CLAUDE.md. Test seeds need a committed preregistration and an approvals file only the owner creates; seeds.yaml,
   budget.yaml, preregistrations/, approvals/, ocmdp/{envs,core,eval,baselines,theory}/ and .claude/ are not edited by
   agents; nothing under runs/ is edited (scripts add files); no commit, no push, no cluster submission by an agent. The
   test tier's evaluation range [1000, 1299] is exhausted; a new range is the owner's edit.
5. Owner-reserved, recommended only: adding or dropping a comparator, any scope change (sigma above 0.8), the
   third-attempt bar (preregistrations/2026-11-29-claim-a-second-family-k08-d005-2.yaml, episode_seeds), the alpha family,
   the episode range, the platform, freezing.
6. The objective is to establish or refute A-acc at the stated power, never to make the closure win. A design that
   raises the chance the closure passes without raising the chance it fails when wrong is not a strengthening. No search
   over settings, seeds, thresholds or metrics.
7. No number that is not in a file under runs/ (or quoted from the draft, which quotes such files).

## What makes one option clearly better (scored criterion by criterion)

- **C1. Severity.** The frozen rule can fail a crude but kappa-aware closure, and the set of crude alternatives it can
  fail is larger or harder, with the bar on severity stated and simulated. A tie that fails a true theory by construction
  is not severity.
- **C2. Power, robust.** Power at least 0.80 with the closure true, shown robust to the noise model's uncertainty (base
  map, spreads beyond measured sigma, cross-cell correlation), not only under the closure's own curves and one model.
- **C3. No selection for disagreement.** The settings in the test are not chosen for where the closure and the
  comparators disagree; the inference scope sentence says exactly what population the result covers.
- **C4. Blindness and audit trail.** For the E5-grid predictions and every pinned input: who computes them, from what,
  with what hash chain; how a third party verifies that they predate any held-out value at an A-acc setting. No session
  that decides anything reads a banned value.
- **C5. Outcome independence and disclosure.** Every choice is fixed before the outcome it could influence; what has
  been seen is disclosed in the draft.
- **C6. Honest licensing.** What a pass and each failure mode license, in sentences that do not overreach; a fail is a
  result; nothing is worded as the owner's claim.
- **C7. Positioning against prior work (owner goal, relayed by the coordinator).** The proposal names the closest
  published work on when open-loop (or certainty-equivalent, or open-loop-feedback) control stops beating feedback under
  process noise and delay, drawing on the two inbox files above and on the dual-control and certainty-equivalence
  literature, and states exactly what A-acc adds beyond it (the current candidate: a blind, preregistered, quantitative
  boundary prediction scored against its own perturbed variants and kappa-aware nulls), together with the check that
  would show the addition false (for example, a published reduced theory that already predicts such a crossing and was
  scored against a null). Inbox material is unpromoted: it may inform the proposal but may not be cited in the draft
  until the owner promotes it, and any novelty sentence is the owner's.
- **C8. Cost and feasibility.** Cluster node-hours (estimates labelled as such), Mac time, the owner's actions, and what
  can be done now without any held-out value or test seed.
- **C9. Authority.** Owner-reserved items are flagged as recommendations, not decided.

## Evidence that would settle parts of it empirically instead

Some sub-questions have design-time checks that are cheap and need no held-out value: whether no-fold separates from the
theory once evaluated on the E5 grid (Q1), and how the gate's power depends on per-setting versus joint gating and on the
noise model (Q6, Q7). These are the work of step 2 and run after this arena's outcome is written. The arena decides the
rules under which those computations are read; it does not wait for their results, because reading them first and then
choosing the rule is the outcome-informed choice hard constraint 2 forbids. The remaining questions (Q2, Q3, Q4, Q5's
procedure, C7) have no check that can run this week.
