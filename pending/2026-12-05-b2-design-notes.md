# DRAFT for the owner: design notes to fix before any robust-predictor output is read (B2)

Written 2026-12-05 at 16:21 local time, before experiments/predict_robust_gap.py had run on any structure. At that
moment runs/predict/ held only the four B1 files of 2026-11-30 (predict_20261130_202441_75721.json,
predict_20261130_202615_76012.json, predict_20261130_202647_76085.json, predict_20261130_202718_76154.json); no file
named robust_*.json existed. Nothing below was chosen on a predicted or measured gap. Every number is quoted from the
file named beside it; arithmetic on quoted numbers is labelled as such. These are drafts: nothing here is a rule until
the owner fixes it in a dated preregistration. Where a note needs an edit to ocmdp/, seeds.yaml or a comparator set,
that edit is the owner's.

Context the notes answer: arena/2026-12-05-results-programme-outcome.md, "What all three missed" (the line B ceiling,
the missing manipulation check, the metric choice) and its decision section (ceiling or headroom rule, manipulation
check and primary-metric choice drafted under pending/ before any predictor output is read).

## 1. Ceiling or headroom rule on measured reference quantities

The case to prevent, from runs/line_b/score_line_b_20261130_142814.txt:
- line 3: "at noise 0, uniform minus the every-quarter replanner on the test baselines U - R = 0.1262, floor 2m = 0.02
  -> PASS";
- line 6: "oc-sac at noise 0: mean 0.1308 ... share of the replanner's gain 0.970, 95% interval [0.965, 0.976]";
- line 7: "sac at noise 0: mean 0.1308 ... share of the replanner's gain 0.970, 95% interval [0.966, 0.974]";
- line 27: "margin": 0.01, "verdict": "equivalent".

Arithmetic on lines 3 and 6: a share of 0.970 of a gain of 0.1262 leaves 0.030 x 0.1262 = 0.0038 of failure rate
between either agent and the replanner, less than m = 0.01. "OC-SAC lower than SAC by m" was therefore not a reachable
verdict once both agents sat that close to the replanner: the floor rule (U - R >= 2m) passed, but it guards only the
bottom of the scale. No rule guarded the top. The judge named this as missed by all three proposals.

Draft rule, in two parts, both evaluated by the scorer before it computes any paired difference and both recorded in
its output ahead of d:

(a) Headroom, from references alone, before training. On each test structure and each scenario family, measure on the
    family's metric three reference policies with the test tier's evaluation episodes: U, uniform over drugs; R_nom,
    the every-quarter replanner on the nominal kernel (under hidden scenarios it is not a bound; per CLAUDE.md it is
    named the nominal replanner and never called an upper bound); R_rob, the robust replanner, which replans the
    worst case over the family. Require R_nom - R_rob >= 2m. Reading: the best deterministic nominal plan with the
    true state in hand is worse than the best robust plan by at least twice the margin; if it is not, even a perfect
    hedge cannot gain 2m over a perfect non-hedger and the comparison cannot show an effect of size m. A structure or
    family that fails this is recorded as "no headroom" before any agent trains on it, and is not tested. (This is
    the environment-side twin of the predictor's V_rand - V_det >= 2m; the predictor's value is mean-field and
    open-loop, so it does not substitute for the measured one.)
    Owner dependency: R_rob does not exist in ocmdp/baselines/ today; the v3 arena outcome lists "the explicit robust
    agent" among the scope decisions that go to the owner. Without it, part (a) can use U - R_nom >= 2m as the floor
    (line B's rule) and only part (b) protects the top.

(b) Ceiling, per agent, before any gap is read. For each agent, the scorer computes its mean metric's distance to
    R_rob (or to R_nom where R_rob is absent) and its share of the gain U - R as line B did. If either agent's mean
    lies within m of the reference (share >= 1 - m / (U - R), arithmetic equivalent), the comparison is declared "at
    ceiling": the scorer prints the agents' means with intervals and shares, prints no paired d, and the result
    sentence is "both agents reach the reference within m; the entropy-space comparison is uninformative on this
    structure". No equivalence sentence is drawn from an at-ceiling comparison. Applied to line B's logged shares
    (0.970 against a bound of 1 - 0.01 / 0.1262 = 0.921, arithmetic on lines 3, 6 and 7), the rule would have
    declared the primary comparison at ceiling before d was read.
    Order of operations is the point: CLAUDE.md fixes floor and ceiling exclusions before any gap is inspected. The
    scorer should refuse to compute d until the ceiling record exists, as it already refuses without the
    preregistration's pins.

Open for the owner: whether the headroom threshold is 2m or m; whether "within m of the reference" uses the mean or
the interval's lower end; and whether the ceiling applies per structure or to the Holm-corrected set as a whole.

## 2. Manipulation check: do the trained agents realise different mechanism marginals?

The predictor assumes that the class-entropy agent and the drug-entropy agent put different masses on mechanisms. If
they do not, a tie says nothing about entropy spaces. Line B shows the failure mode: runs/val_selection/
selection_48000.txt line 78 gives OC-SAC's realised entropy share as 0.0001 and line 79 gives SAC's as 0.0123, with
B = 0.0048 for OC-SAC against m = 0.01 (line 81: "entropy against effectively none").

What is measured, from fields each run already logs (experiments/train_agent.py, the per-run record):
- `policy_entropy.action` and `policy_entropy.within_class`: the stochastic policy's drug entropy and its within-class
  entropy averaged over the evaluation states. Their difference is the policy's class (mechanism) entropy per state,
  H_class = H(drug) - E[H(drug | class)], the identity the B1 draft and decisions/2026-11-23.md rest on.
- `H_pushforward`: the entropy of the realised occupancy pushed through the class map, averaged over quarters: the
  time-averaged mechanism marginal the environment saw.
- The predictor's output for the same structure records, at each space's argmin alpha, the solved schedule's mean
  class entropy (`schedules.<space>.<alpha>.mean_class_entropy`) and class masses.

Draft check, per structure, paired by seed, computed by the scorer before d and recorded with it:
- M1 (direction): the paired difference H_class(OC-SAC) - H_class(SAC) at the tuned temperatures has the sign the
  predictor gave for the two argmin schedules, and its 95% interval excludes 0.
- M2 (size): each agent's mean H_class lies within a factor of two of the predictor's mean class entropy for its
  space at its argmin alpha, the same tolerance the B1 draft (pending/2026-11-30-b1-matched-temperature-draft.yaml,
  H2) uses for the gap.
- M3 (not degenerate): the larger of the two mean H_class values exceeds 0.1 nats. Reason for the number: line B's
  tuned OC-SAC spent 0.0001 of its share on entropy (line 78); a check that passes there protects nothing, and 0.1
  nats is one tenth of ln e, well below the uniform ceiling ln K for every structure here (ln 5 = 1.609 for five
  classes, as line 78's H_max shows).
Reading: if M1 fails, the result is reported as "the agents did not realise the predicted marginals; the entropy-space
reading is void on this structure" and no sentence about entropy spaces is drawn. If M3 fails for both agents, the
result is "entropy against effectively none", line B's wording, whatever the gap. The owner fixes the thresholds; the
predictor is the only source for the predicted values and must have run on the structure before the agents train.

## 3. Primary metric: worst scenario or Bayes mean

Two candidates, both computed from the same evaluation episodes under the hidden scenario family:
- Worst scenario: max over the family's scenarios of the stochastic policy's expected failure rate. It is the
  objective the maximum-entropy robustness argument bounds (proposal 2, section 1.2, source not yet read in full) and
  the one the arena outcome names. Its defect, from the judge: "a max-over-scenarios metric is open to 'rewards
  hedging by design'". A hedge is what the metric pays for, so a win on it is only evidence about mechanism entropy
  if an arm exists where the hedge is predicted to hurt or not help.
- Bayes mean: the expected failure rate averaged over the family's scenarios with equal weight. It measures the
  average case, where a deterministic nominal policy may already be near optimal and the mean-field predictor's
  open-loop solve says whether any hedge pays.

Condition this note fixes: a worst-case primary comes only together with the reversal arm, the E_drug and
coarsened-map cells of the v3 outcome, preregistered with the opposite prediction (SAC no worse than OC-SAC) and
scored with the same rule. Without the reversal arm the primary is the Bayes mean. Reason: the reversal arm is what
makes the worst-case metric falsifiable in both directions; a worst-case primary alone would be a metric chosen to
favour the hedge.

The predictor reports the gates P1-P3 under both metrics. The owner chooses the metric before reading either table;
the gate under the chosen metric is the gate, and the other table is reported as secondary. Under either choice the
full-observation nominal failure rate is a secondary metric, to check that line B's tie comes back where it should,
and "at equal treatment cost" is in the claim sentence only if v3's cost term (M5) is built.

## 4. Parity: 17 configurations per learned comparator, Hybrid SAC as an equivalence envelope

The 17, as runs/val_selection/selection_48000.txt lists them (lines 9-25 for OC-SAC; line 8 and line 31: "17
candidates, the CLAUDE.md candidate set, both critic constructions"): fixed alpha in {0, 0.01, 0.03, 0.1, 0.3, 1, 3}
and learned c in {0.77, 0.89} with the coupled critic (9), and the same eight non-zero candidates with critic entropy
0 (8); alpha 0 is one agent under both constructions.

Draft rule: every learned comparator that has an exploration or entropy hyperparameter is tuned over exactly 17
candidates on the same 10 val seeds, the same val cells and the same evaluation episodes, selected by the same rule
(best mean of the primary metric, every run counted, IQM and runs-learned beside it). Where a comparator's natural
grid has 7 or 9 points (proposal 3's table), it is widened to 17 by adding the critic-construction axis where one
exists or by interleaving the published grid, never narrowed; the grid is fixed in the preregistration. A comparator
with a published tuned configuration (inbox/2026-12-05-comparator-registry-draft.md, not yet promoted) includes that
configuration as one of its 17 and cites it. Non-learned references (uniform over drugs, uniform over mechanisms,
tuned cycling, myopic greedy, the planners) are tuned on val where they have a knob and otherwise reported as they
are; they are references, not members of the "best of the constructed baselines" test.

Hybrid SAC (two temperatures, one on the class marginal and one within class) contains OC-SAC and SAC as endpoints,
so its tuned best is an upper envelope of both. Draft rule: it is not a competitor to beat and never enters the
intersection-union test. It is an equivalence reference: if tuned OC-SAC lies within m of the tuned Hybrid SAC, the
sentence is "OC-SAC is the envelope's best endpoint within m"; if Hybrid SAC beats OC-SAC by more than m, the sentence
is "an intermediate entropy split beats both endpoints", a result about the entropy space that counts against the
claim as written. Its budget is 17 x the ratio grid alpha_within / alpha_class in {0, 0.5, 1}, which is larger than
any competitor's; the extra budget is disclosed in the table and is the reason it is an envelope and not a comparator.

## 5. Seeds: a new seeds.yaml range is the owner's edit

Facts from the files:
- seeds.yaml: test: [1000, 1299]. The tier fixes both training seeds and evaluation episodes (seeds.yaml header);
  experiments/train_agent.py line 1296 draws the evaluation episodes as tier.start + e for e in range(--episodes), so
  every test run on any structure evaluates on episodes 1000 to 1000 + episodes - 1.
- pending/2026-11-30-claim-a-next-test-design.md line 14: "Claim A has used every evaluation episode of the test tier
  [1000, 1299]."
- runs/val_selection/selection_48000.txt lines 83-88: line B's three test arms used training seeds 1000-1009 (primary),
  1010-1019 (matched-oc-sac) and 1020-1029 (matched-sac).
- pending/2026-11-30-b1-matched-temperature-draft.yaml line 8: "seeds: 1010 1011 1012 1013 1014 1015 1016 1017 1018
  1019 # line B used 1000-1009; no other run has used these". That comment is wrong: 1010-1019 are line B's
  matched-oc-sac arm. The arena judge verified the collision (arena/2026-12-05-results-programme-outcome.md,
  quotation check).

Consequences: B2 cannot be preregistered on the current test range without evaluating on episodes earlier test runs
have scored, and B1 as drafted reuses training seeds a committed preregistration already spent. The fix is a new
test-tier range in seeds.yaml, which only the owner edits; the agent's part is to state what the range must satisfy:
disjoint from [1000, 1299]; long enough for every planned arm's training seeds and for the evaluation episodes of
every planned structure without reuse across preregistrations (at the line B pattern of 10 seeds per arm and 10
episodes per structure, a B2 with two arms and three structures plus a reversal arm needs at least 60 training seeds
and 10 episodes; a 300-seed range matches the current tier's size); and recorded in the preregistration by its
seeds.yaml commit, as tests/test_system.py already requires a seed file not to relabel test seeds. B1's draft needs a
new dated file with fresh seeds if the owner decides to run it at all (the outcome lists three reasons it is not
frozen as drafted).
