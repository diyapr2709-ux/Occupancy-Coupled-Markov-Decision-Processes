# Decisions, 2026-12-05: the robust pre-training predictor (B2 gate) and the owner's design notes

Scope: experiments/predict_robust_gap.py, experiments/cells/2026-12-05-robust-scenarios.json, tests/, files added
under runs/predict/ by the script, pending/2026-12-05-b2-design-notes.md. Nothing under ocmdp/, preregistrations/,
approvals/, seeds.yaml, budget.yaml or .claude/ is touched; experiments/predict_entropy_gap.py (the frozen B1
predictor, sha256 pinned in pending/2026-11-30-b1-matched-temperature-draft.yaml) is not modified. No training is
launched. Every number below that is not a design constant comes from a file under runs/ named beside it.

Starting state: an earlier agent on this brief was cut off by the account limit before writing anything; no cell
file, script, test, decisions log or design note existed on disk, so the work starts from the brief.

## Order of work

- The design notes (Part B) are written and dated before the predictor runs on any structure, and say so inside
  the file; the only predictor outputs under runs/predict/ at that moment are the four B1 files of 2026-11-30.
  Reason: a ceiling rule, a manipulation check or a metric choice written after seeing a gap is a choice made on
  the outcome, which CLAUDE.md voids.

## Cell file (experiments/cells/2026-12-05-robust-scenarios.json)

- The scenario family is fixed in a JSON file hashed into every output, not in script constants. Reason: the
  preregistration will cite one hash for the family and one for the code; a change to either is visible.
- Nominal kernel: line B's instance (ToyConfig defaults with experiments.train_agent.ENV_KWARGS: kappa 0.1,
  delta 0.05, lam 0.8, delay 1, r0 0.05, horizon 40; gamma 0.97 and reward scale 10 as the frozen predictor's
  defaults). The cell file repeats these values and the script refuses to run if the model it builds disagrees.
  Reason: a silent default change in ocmdp/ would otherwise change the prediction under the same cell hash.
- E_mech kappa factors {2, 3}. Reason: the v3 arena's M3 grid gives co-selection strengths {0.25, 0.5} and the
  M2 surge {0.10, 0.25}, none of which is a kappa factor; a doubling and a trebling of one mechanism's acquisition
  rate are the smallest round shocks that keep kappa + delta <= 1 (0.3 + 0.05) for every class. Unmeasured; a
  swept design axis fixed in advance, as references/2026-11-29-ocmdp-v2-data.md says for every rate.
- E_mech importation pulses delta_r in {0.10, 0.25} at quarter index 10 (the eleventh of forty), one mechanism at a
  time, added to that mechanism's carriage frequency at the start of the quarter and clipped to 1. Reason: the
  values are the M2 surge shifts of the adopted v3 proposal (Bergstrom 2004 baseline 0.05 plus 0.10 or 0.25, as
  reported there); quarter 10 is after the open-loop schedule has moved resistance off r0 and leaves 30 quarters
  for the hedge to matter. One fixed quarter rather than a drawn one keeps the predictor deterministic.
- E_drug spreads s in {0.25, 0.5}: in a class of n >= 2 drugs, drug k (k = 0..n-1 in listed order) gets
  on-mechanism coefficient 1 - s k / (n - 1); singletons stay at 1. Two scopes: all multi-drug classes at once, and
  each multi-drug class alone. Reason: the promoted drug-level matrices (data/instances/) normalise the on-mechanism
  entry to 1, so no measured within-class spread of that coefficient exists; the grid mirrors M3's {0.25, 0.5}.
  Under this scenario a class's drugs are no longer exchangeable, so the mean-field schedules' uniform within-class
  split is one reading; the script also evaluates the adversarial (all class mass on the coefficient-1 drug) and
  favourable (on the lowest-coefficient drug) tie-breaks, because class entropy leaves the within-class choice to
  the network's initialisation while drug entropy at alpha > 0 pins it uniform.
- Coarsened map: two merges of the true classes, listed in the cell file: "adjacent-pairs" (classes 2i and 2i + 1 in
  listed order share one entropy group) and "two-largest" (the two largest classes share one group). The
  class-entropy objective is computed on group masses; the kernel and the drug-entropy objective use the true map.
  Evaluated on the E_mech scenarios plus the nominal kernel. Reason: the v3 outcome adopts "a coarsened mechanism
  map given to OC-SAC" as an adverse cell without fixing the merge; two merges, one fine and one coarse at the top,
  are the smallest set that distinguishes "wrong everywhere" from "wrong where the mass is".
- Margin m = 0.01 for P2 and P3, the line B margin (preregistrations/2026-11-29-line-b-primary.yaml, as quoted in
  runs/line_b/score_line_b_20261130_142814.txt, "margin": 0.01). V_rand - V_det is compared with 2m = 0.02, the
  threshold proposal 1 section 7a names.
- P1 tolerance: the robust optimum's mean per-quarter class entropy must exceed 0.01 nats. Reason: a softmax
  optimiser never returns exactly 0 (the B1 files show 2.6e-4 nats at alpha 0 on a nominal optimum), so "> 0" needs
  a tolerance; 0.01 nats is one order above that numerical floor and two orders below ln 2.

## Script (experiments/predict_robust_gap.py)

- A batched simulator in the script replicates MeanFieldModel.simulate step for step with the environment's own
  selection functions (ocmdp.core.selection.failure_probability, resistance_step), broadcasting over a scenario
  axis of kappa, C and an additive pulse. Reason: the frozen model takes one kernel per instance and has no
  importation hook; building one model per scenario and looping would multiply the robust solve's cost by the
  scenario count. A test checks the batched simulator against MeanFieldModel.simulate to floating-point precision
  on the nominal kernel.
- Soft-optimal schedules: the frozen predictor's method (open-loop class masses, Adam lr 0.05, 400 steps, starts at
  uniform, the best nominal rotation and 8 random draws from seed 0), with all alphas, both spaces and every
  coarsening solved in one batch. Reason: same optimiser as the pinned B1 predictor so the two predictors agree
  where they overlap; batching changes nothing in the per-schedule iterates.
- Robust mixed optimum: drug-level open-loop schedule maximising minus the worst-scenario failure over the family,
  same optimiser, best iterate kept by its exact worst-case value. Deterministic optimum: coordinate descent over
  quarters on drug-level one-hot schedules, from the best nominal rotation, the per-quarter argmax of the robust
  mixed solution and two random one-hots, up to 10 sweeps. Both are heuristics: the mixed value is a lower bound on
  the true robust optimum, the deterministic value a lower bound on the true deterministic optimum, so V_rand -
  V_det can overstate the value of randomisation. The deterministic solution is added to the mixed candidates so
  V_rand >= V_det holds by construction. Stated in the output's notes.
- Per-quarter class entropy averaged over quarters is the mechanism-entropy statistic everywhere. Reason: P1 asks
  whether the robust optimum mixes within a quarter, which is what a stochastic policy does; a rotation has a
  uniform time average and zero per-quarter entropy.
- Gates are evaluated on the worst-scenario metric (the arena outcome's named metric) and repeated on the
  scenario-mean metric, both written. Reason: the primary-metric choice is the owner's (design note 3); the owner
  reads the gate under the metric chosen, not the gate that passes.
- One output file per structure under runs/predict/, named robust_<stamp>_<pid>.json, with the script's sha256,
  the cell file's sha256 and content, git state, the structure's role (dev or prediction) and all tables.
- Paths stored in outputs are relative to the repository root. Reason: tests/test_system.py refuses home paths.

## Tests (tests/test_predict_robust_gap.py)

- Eleven tests on a 12-quarter horizon: the cell file's grid, margin and structures; refusal of unlisted structures
  and malformed cell files; the batched simulator against MeanFieldModel.simulate (exact equality); E_mech scenarios
  change one mechanism and pulses act from their quarter; E_drug coefficients and the adversarial-above-favourable
  ordering; merge matrices; equal class sizes give identical schedules in both spaces (to 1e-9: a constant bonus has a
  zero gradient up to roundoff, so bit identity is not promised) with soft returns differing by alpha log 2 summed
  over the discount; one scenario at alpha 0 gives a zero gap; the gate logic on a synthetic table; the deterministic
  search returns one-hot schedules no worse than its start; a tiny end-to-end prediction has every family and gate.
- The first gate fixture used 0.20 - 0.19 against m = 0.01, which floating point makes 0.010000000000000009 > 0.01;
  replaced by values away from the boundary. A real gap landing exactly on m is not a case the predictor will meet.

## Design notes (pending/2026-12-05-b2-design-notes.md)

- Written at 16:21 before any robust_*.json existed under runs/predict/, and the note says so with the listing.
- Headroom rule drafted as R_nom - R_rob >= 2m from references alone, plus a per-agent ceiling (within m of the
  reference, equivalently share >= 1 - m / (U - R)) that the scorer must record before computing d. Reason: line B's
  shares of 0.970 with U - R = 0.1262 left 0.0038 of headroom (arithmetic on score file lines 3, 6, 7), below m, and
  no rule caught it before the verdict.
- Manipulation check drafted on logged per-run fields only (policy_entropy.action minus policy_entropy.within_class
  for the policy's class entropy; H_pushforward for the realised occupancy marginal), with direction, factor-of-two
  size against the predictor and a 0.1 nat non-degeneracy threshold. Reason: no new logging is needed, so the check
  can be applied to existing checkpoints as well as to B2.
- Primary metric left to the owner with the condition fixed: worst-case only with the reversal arm, otherwise the
  Bayes mean; the predictor writes both tables so the owner's choice is made before either is read.
- Parity: 17 as listed in selection_48000.txt (9 coupled + 8 decoupled, alpha 0 once); grids widened to 17, never
  narrowed; Hybrid SAC an envelope outside the intersection-union test with its larger budget disclosed.
- Seeds: facts only (seeds.yaml, train_agent.py line 1296, the Claim A design note line 14, selection lines 83-88, B1
  draft line 8), the collision stated, and what a new range must satisfy; the edit itself is the owner's.

## First run and a gate inconsistency (16:30-16:45)

- The four structures ran once (runs/predict/robust_20261205_163055_58983.json, robust_20261205_163230_58997.json,
  robust_20261205_163347_58993.json, robust_20261205_163516_58989.json; script sha256 e4a665ba...). Reading them
  showed that in every structure and family the coordinate-descent deterministic schedule had a lower worst-scenario
  failure than the Adam mixed schedule, so V_rand - V_det was 0 by construction, while P1 was still read from the
  weaker mixed schedule's entropy. That is inconsistent: the robust optimum the script found was deterministic, whose
  per-quarter class entropy is 0, so P1 should have read False wherever the deterministic schedule won.
- Fix: gates() reads P1 from whichever robust schedule is better and records which one; predict() runs a second mixed
  pass with the deterministic optimum among its starts, so the mixed search can only improve on it and Adam gets a
  fair chance to find a mixing improvement. The first pass's worst value is kept in the output. Two tests cover the
  change. The four files above stay (nothing under runs/ is edited or deleted); they are superseded by the rerun
  under the new script hash and must not be cited as the gate.
- No other value changed by the fix: the per-alpha tables and P2/P3 come from the same solves.

## Rerun and the predictor's verdict (18:28-18:36)

- Citable outputs (script sha256 43a31e49027575a324829c62544fba6f317ca7d7653373744978d133682d272d, cell file sha256
  4c078dd3fa1adaa00319b0f74c59046badf6431ba4130ae97a6352fa6ae92a9d, commit 8d78c089 with uncommitted code):
  dev (8,5,4,2,1): runs/predict/robust_20261205_182857_88613.json;
  (3,3,2,1,1,1,1,1,1,1): runs/predict/robust_20261205_183210_88626.json;
  (5,3,2,1,1,1,1,1,1,1): runs/predict/robust_20261205_183333_88622.json;
  (5,4,3,3,3,2,2,1,1): runs/predict/robust_20261205_183614_88617.json.
- The second mixed pass improved on the deterministic optimum in every E_mech family (for example dev E_mech worst
  0.16351 mixed against 0.16440 deterministic), so the robust optimum is mixed there with class entropy 0.0115 to
  0.0221 nats, just above the 0.01 tolerance: P1 holds on E_mech and the coarsened-map family on every structure, by a
  small margin. On E_drug the deterministic schedule ties or beats the mixed one on the three measured structures:
  P1 fails there.
- P2 fails on every structure and family under both metrics: class entropy's best alpha improves on alpha 0 by at
  most 0.0024 (worst metric, (3,3,2,...) E_mech: 0.07898 at alpha 0 against 0.07661 at 0.03), below m = 0.01.
- P3 fails everywhere: the predicted tuned gap min_alpha J_class - min_alpha J_drug lies in [-0.0015, +0.0024] on
  the worst metric and in [-0.0002, +0.0019] on the mean metric; the two spaces reach the same best value to within
  1e-4 wherever both argmins are the same alpha.
- V_rand - V_det is at most 0.0009 (dev E_mech), below the 2m = 0.02 threshold proposal 1 set, on every structure and
  family.
- Reading, under the gate the arena outcome fixed (P1 and P2 and P3): the mean-field open-loop predictor predicts no
  robust value of mechanism entropy over drug entropy on this scenario family, on the dev structure or on any of the
  three measured structures. Proposal 2's N0 fires as written ("if P1 or P2 fails on every structure, the training
  programme for this claim does not start"). This is the predictor's result and is reported as such; no scenario
  factor, pulse size, spread, merge, tolerance or alpha was changed after seeing it, and none will be by this agent.
  The three known gaps (open loop; mixed schedules; one alpha) are the ways this prediction can miss, and are the
  owner's to weigh; a closed-loop or sampled check would be a new, dated cell file and script, not an edit here.
- The first-run files (16:30-16:35) remain under runs/predict/ and are superseded, as logged above.

# 2026-12-06: second dated predictor version after the adversarial review

Trigger: decisions/2026-12-06.md, the review entry. Its two narrowings are accepted as written: (a) the gate was
structurally unpassable on this kernel and family because the robust open-loop optimum itself improves on the nominal
optimum by less than m, so the honest record is "no headroom", not "entropy buys no robustness"; (b) the predictor ran on
line B's kernel with a session-set family, not on v3's M3, so the adopted programme is not yet gated. Nothing in
experiments/predict_robust_gap.py or experiments/cells/2026-12-05-robust-scenarios.json is edited; the 2026-12-05
outputs stay as they are.

## New files

- experiments/cells/2026-12-06-robust-scenarios-v2.json: schema 2; nominal, families, magnitudes, structures, protocol
  alphas and margin copied from the 2026-12-05 file (a test asserts the blocks are equal), so v2 results are
  comparable. Added: mean_field_only_alphas [0.15, 0.2, 0.25], scanned by the predictor and never part of an agent's
  candidate set; the P1 wording now matches the reading (whichever robust schedule is better; a deterministic one has
  entropy 0); a headroom pre-gate with threshold 2m = 0.02; the robust_search block (64 starts, 2000 Adam steps, lr
  0.05, log-sum-exp smoothing annealed geometrically from tau 0.05 to 1e-4 over 75% of the steps then the exact max,
  best iterate kept by the exact worst-case value at every step).
- experiments/predict_robust_gap_v2.py imports the first version unchanged for the model, families, soft-optimal
  solves, deterministic search and tables, and adds the pre-gate, the annealed search and the alpha scan. Reason for
  importing rather than copying: one implementation of the shared pieces, and the output records the imported file's
  sha256 beside its own so the provenance is complete.
- tests/test_predict_robust_gap_v2.py: 7 passed, 1 skipped before any v2 output exists (the skipped test compares v2
  outputs with the citable v1 files and runs once they exist).

## Decisions

- Headroom = class entropy's worst-scenario failure at alpha 0 minus robust_mixed.worst, per family (and per merge for
  the coarsened map, where the class table differs but the robust schedule is shared). Classification order in the
  output: headroom, threshold, pass, classification, then the P gates. "no headroom" when headroom < 2m; otherwise
  "gate passes" if P1, P2 and P3 hold on the worst metric, else "no entropy value". The mean-metric classification is
  stored beside it. Reason: the review's point is that a failed P2 under no headroom says nothing about entropy; the
  file now says which case it is before anyone reads P2.
- Gates on the protocol grid only; the scan over the union grid is written as extended_grid. Reason: the agents can
  only be tuned on the protocol grid, so the gate must be the prediction for that grid; the scan shows whether a finer
  temperature would change the picture, which the owner may use to widen the fixed set by the entropy-only rule.
- Search starts: uniform over drugs, best nominal rotation, uniform over mechanisms, the deterministic optimum, every
  robust_mixed schedule for the structure in the 2026-12-05 output files (superseded and citable; eight files match
  two per structure), then random logits to 64. Because every earlier mixed schedule is a start and the best iterate
  is kept by its exact value, v2's robust_mixed.worst is at most the v1 value by construction; the test checks it on
  the files. The deterministic search is also seeded with each earlier mixed schedule's per-quarter argmax.
- Smoothing: log-sum-exp is an upper bound on the max that tends to it as tau falls, so the annealed objective is a
  relaxation that gives every scenario a gradient early and the exact worst case late. tau_start 0.05 is about half
  the failure-rate scale of the tables (0.05 to 0.17); tau_end 1e-4 is below the differences being resolved.
- Threads: --threads (default 4) sets torch intra-op threads; one step of the 64-start search on the largest structure
  takes 1.09 s at one thread and 0.50 s at four (measured this session on this machine), so a structure needs about an
  hour; the four structures run detached with two threads each.

## 2026-12-06, v2 readings (written by the session)

All four v2 outputs exist (robust_v2_20261206_161303_46200, _163951_46212, _165832_46208, _183440_46204); the skipped test
now runs and passes (8 passed). Largest fall of the robust worst against the citable v1 files: 0.00367 (dev E_mech), below
0.004. Headroom at most 0.00758 everywhere against 0.02; every family classified "no headroom"; P2 and P3 fail on the
protocol and extended grids. Logged with its consequence in decisions/2026-12-06.md.
