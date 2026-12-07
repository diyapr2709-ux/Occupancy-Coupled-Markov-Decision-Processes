# Arena outcome: the changes that most strengthen the A-acc test before it is frozen

Written 2026-12-07, before any stage-3 prediction on the E5 grid was computed and before any gate was rerun. Criteria:
arena/2026-12-07-claim-a-next-criteria.md. Proposals: arena/2026-12-07-claim-a-next-proposal-{1,2,3}.md (three
arena-proposer agents, one batch, identical briefs, each told the blindness rule; filed verbatim except that personal
names in citations were replaced by [author] and URLs on personal pages omitted). Judge: one arena-judge agent that read
only the criteria and the three numbered proposals.

## The judge's ranking

1. Proposal 2. Strongest audit chain (regression of all 19 committed stage-3 outputs through the new driver, a sparse
   checkout with no runs/ tree, no-overwrite writes); a correct invariance argument for Q2; it alone catches that the
   2026-12-06 gate anchors N1 and N2 on the measured base map while the truth is the closure, and requires both
   anchorings; the most honest licensing. Weak on C7 (omits arXiv 2610.33412), has no non-Gaussian noise model, and its
   "tighten the percentile until calibrated" rule is a threshold search.
2. Proposal 1. The broadest noise-model set and the most complete owner flags; misses the anchoring issue; its
   two-stage placement measures 1.131 and 1.6 at test tier for no effect on the verdict.
3. Proposal 3. The sharpest single diagnosis and the cleanest "k before the seed" design, but an offline fallback seed
   that can be known before (k, n) are fixed, a planned read of the 2026-11-28 map without flagging it, a power bar at
   spreads x1.25 only, and a primary Q2 option that keeps lines above 0.8 in the population.

Proposals 1 and 3 are close. The judge also gave a best answer per question, from which the plan below is assembled.

## Convergence (weak evidence: identical briefs give correlated answers)

All three independently found: the per-setting gate re-selects for theory-comparator disagreement, so the draft's
inference_scope sentence ("drops 'chosen for theory-null disagreement'") is false as written; the committed no-fold
variant is a hybrid (unfolded only at sigma 0.2, 0.4, 0.8; folded elsewhere), so the 2026-12-06 no-fold finding is
partly a property of the hybrid; the stage-3 extension should import the committed scripts by hash rather than edit or
copy them; the seed should come from a public randomness beacon fixed after the predictions commit; A-acc should be its
own family at one-sided 0.025; N1-true and N2-true severity worlds and an operating-characteristic curve are missing.
Proposal 3's observation, checked here against the draft's list: the four settings that passed are the four with the
smallest kappa + delta on the lattice, and exactly four passed, so seed 20261205 had no effect on the draw.

## Factual disagreements, resolved from the files

- R-43 (pending/2026-12-06-remediation-tracker.md) holds both items: the arena-file wording "Bonferroni 0.0125 +
  0.0125" against the draft's "0.0375 as run", and the 2026-11-26 versus 2026-11-28 base map.
- Where the committed no-fold falls back to folded values: stage3_predict.contrast uses F_greedy_nofold only where
  stage3_compute.py computed it, NOFOLD = (0.2, 0.4, 0.8). On the scoring grid that is 0.025, 0.05 and 0.1 (proposal
  3's statement); on the fine grid also 0.15, 0.3 and 0.6 (proposal 1's statement). Proposal 2's "0.025 to 0.15" is the
  low end of the same fact.
- arXiv 2610.33412 is already filed: inbox/2026-11-24-ol-ce-optimal-action-dependent-observations.md, tag RELATED
  (proposal 3 says it is not in the inbox; it is). No PRE-EMPTS hit was reported by any proposer.

## What all three missed (from the judge, checked here)

- The claims-ladder gate in CLAUDE.md: the planner-only claim's test-tier launch waits for rung 1's verdict. The report
  draft (report/2026-12-06-results-report-draft.md, line 32) records rung 1's verdict as "not reproduced". The owner
  confirms that this verdict is final before any A-acc launch.
- With four to six settings, lines within and across settings share episodes; the bootstrap resamples episodes jointly,
  which respects that, and the noise models must carry the cross-setting correlation (rho, and the empirical model).
- Letting no-fold into the rule is a comparator change, owner-reserved; only proposal 3 flagged it.
- Decisions on k, n, no-fold and calibration are logged in decisions/, and the adversarial-reviewer reads the design
  before the freeze, not only after scoring.
- No proposal simulated anything, and none read the full texts behind its C7 falsification check.

## The plan (assembled from the judge's per-question best answers; owner-reserved items are recommendations)

- **Q1, no-fold.** Evaluate the pure no-fold curve (fold=False at every E5 sigma) and disclose that it replaces the
  committed hybrid. Rule, fixed now: no-fold enters the intersection-union rule only if, at the (n, k) the planning gate
  fixes for the four-comparator rule R4 = {gain_x0.75, gain_x1.25, N1, N2}, the five-comparator rule R5 = R4 + no_fold
  meets power >= 0.80 with the theory true and severity >= 0.80 with the pure no-fold curve true, in at least 0.9 of the
  planning prefixes, under every noise model and both anchorings. The population is the theory's and R4's interior
  lines in both cases; neither n nor k ever grows for no-fold. Decided before the beacon. Adding no-fold to the rule is
  the owner's (comparator change); the computed outcome is the recommendation.
- **Q2, sigma above 0.8 (owner's scope).** Recommended: the test grid is the E5 grid truncated at 0.8 (0 and 0.025 x
  2^(k/2), k = 0..10; 12 sigmas, 240 cells per setting); the population is the lines the theory and every rule
  comparator place strictly inside (0.025, 0.8). On those lines, a measured crossing at or above both predictions gives
  the same per-line paired difference whatever its value, so measuring 1.131 and 1.6 at test tier cannot move D (a unit
  test pins this). 1.131 and 1.6 stay on the E5 dev base map as a descriptive check on sign changes beyond 0.8. If the
  owner keeps sigma to 1.6 in scope instead: the draft's grid and population, with the (0.025, 0.8) sub-population
  reported as a pre-specified descriptive figure. The stage-3 predictions are computed to 1.6 so either choice can be
  placed.
- **Q3, the seed.** Retire 20261205 and disclose its per-setting outcomes and the kappa + delta observation. Recommended
  mechanism: seed = SHA-256(drand randomness of round R || SHA-256 of the committed pre-draw SHA256SUMS), R the first
  round at or after a UTC time at least 24 h after the owner's pre-draw commit and written into it; the NIST beacon pulse
  at that time if drand is unavailable. The owner fetches the value. A new script permutes `unspent_ascending` of the
  pinned lattice file (verified by hash) with numpy.random.default_rng(int(seed hex, 16)); nothing under runs/claim_a/
  is rescanned.
- **Q4, alpha.** Recommended: A-acc its own family at one-sided 0.025, intersection-union, no split, never pooled; the
  draft states the programme ledger (Claim A test 1 at 0.025, test 2 at 0.0125, familywise 0.0375 as run; A-acc at
  0.025); the gate also reports power at one-sided 0.0125; the smallest one-sided level at which the rule would pass is
  reported descriptively after scoring. Calibration rule, fixed now (proposal 3's, with proposal 1's stop): if the
  freeze-time known-effect calibration's size, P against Q, has an exact 95% lower bound above 0.025 under any noise
  model, the rule's percentile moves to 98.75; if it still exceeds there, work stops for the owner. No percentile search.
- **Q5, E5-grid predictions.** New directory predictions/claim-a-acc-2026-12-07/ with two drivers that import the
  committed predictions/claim-a-2026-11-28/stage3/stage3_compute.py and stage3_predict.py by path after checking their
  SHA-256 against the pins in predictions/claim-a-2026-11-29/README.md; no module constant is changed and `place` is not
  imported. Before any new output, the compute driver regenerates parts/results_0..18.json of 2026-11-29 with the old
  grids and must match every SHA-256 in that directory's SHA256SUMS (prints pass or fail only). Then it evaluates the
  folded and unfolded closure at all 13 positive E5 sigmas for the base and the 14 unspent settings (unspent_ascending
  order, so the predictions do not depend on any permutation). Run with python -I in a sparse copy that has no runs/
  tree; writes never overwrite; per-line outputs go to files and are not viewed. README with commands, versions and
  times; SHA256SUMS over code, inputs, outputs and logs. The owner commits code and outputs (recommended: an external
  timestamp of SHA256SUMS). Order for a third party: deterministic recompute from the owner's commit reproduces the
  bytes; that commit precedes the pre-draw commit, the beacon round, the seeds.yaml range, the approvals and the launch
  records.
- **Q6, the gate.** No per-setting skip. Before the seed exists, a planning gate fixes (n, k): for each rung of the
  ladder (n, k) = (200, 4), (300, 4), (400, 4), (400, 5), (400, 6) (episodes first), the joint gate is simulated on 200
  random k-prefixes of the 14 unspent settings (planning seed 0, not the beacon); the first rung at which at least 0.9 of
  the prefixes pass every bar under every noise model and both anchorings is the design. Rungs beyond (400, 6) are
  computed and reported for the owner's cost cap k_max. After the beacon, the realised prefix is gated at freeze on the
  E5 dev base map; if it fails, it is extended by the next setting in permutation order up to k_max, never skipped or
  shrunk; if none passes, A-acc is not launched and that is reported as a design-time finding. Bars: power >= 0.80 with
  the theory true; severity >= 0.80 in the gain x0.75, gain x1.25, N1-true and N2-true worlds (each a log-sigma shift of
  the theory curve to that comparator's placement; N1-true at the noise-free gap). Instrumentation: each comparator's
  individual beat share per world, N1's distance to the theory over data sets, the rule's pass share at one-sided
  0.0125 beside 0.025.
- **Q7, noise model and base map.** Never used again by a deciding session: runs/phase/phase_20261126_*. Planning gate
  now: runs/phase/phase_20261128_225704_2057779.json (dev, base setting, 7 sigmas to 0.8, 40 episodes, test 2's pin),
  opened by script only, which prints shares, counts and hashes (proposal 2 conditioned this read on the owner's
  confirmation because the arena's read list for proposers did not name the map; this session's brief permits dev data
  and bans only phase_20261126_* and held-out maps, proposals 1 and 3 both use the map, so the read is made and logged).
  Deciding gate at freeze: the E5 dev base map after its run-1 bitwise reproduction, plus dev sigma = 0 columns at all
  14 settings run before the draw. Noise models, all required: (1) Gaussian at the map's per-line spreads with its
  cross-cell correlation rho; (2) the adverse corner, spreads x1.5 (at freeze: or the setting-rescaled spreads from the
  sigma = 0 columns, whichever is larger) and rho x2; (3) empirical whole-episode residual resampling from the map,
  which keeps its full cross-cell correlation and tails (proposal 1's model, the judge's gap in proposal 2). Both
  anchorings, required: measured (N1, N2 on the measured base map) and coherent (N1, N2 on the closure's own base curve
  plus simulated 40-episode dev noise). Base-map episodes at freeze (40, or 200 for stronger nulls): owner.
- **Reported, not gated:** an operating-characteristic curve (pass share against true gain s in {0.75, 0.8, 0.85, 0.9,
  0.95, 1, 1.05, 1.1, 1.15, 1.2, 1.25}) and near-truth worlds (per-line log errors with SD 0.05, 0.1, 0.2), so the pass
  sentence states the smallest gain error the test fails at >= 0.80.
- **Licensing changes.** Scope sentence: "the population lines (every rule prediction strictly inside (0.025, 0.8)) of
  the first k settings of a publicly randomised permutation of the 14 unspent settings of the committed whole-octave
  lattice, k and n set by the pre-committed ladder; inference over episodes, not settings". Added sentences: "not tested
  against a fitted kappa-aware regression (N3)"; a no-launch sentence attributing the binding comparator.

## Owner items this outcome creates or keeps

Q2 scope; the beacon mechanism and round; the alpha family; k_max and the cost cap; whether no-fold enters the rule;
base-map episodes; the seeds.yaml range (sized for n up to 400 if the ladder reaches it); platform; the third-attempt
bar (R-44); rung 1's verdict as the launch condition; N3; the external timestamp; every commit; the freeze.
