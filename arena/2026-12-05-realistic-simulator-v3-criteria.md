# Arena criteria: the next OC-MDP environment (v3), closer to real stewardship

Written 2026-12-05, before any proposer was spawned. Decision owner: the repository owner; this arena
decides what the patch to ocmdp/envs/ should contain, the owner applies it.

## The decision

What should a third environment generation model so that the occupancy-coupled MDP is closer to
real-world antibiotic stewardship, while (a) the kernel's dependence on the agent's own prescribing
history through the delayed, exponentially weighted occupancy stays the defining feature, (b) a planner
or replanner reference still exists, and (c) there is at least one regime in which a stochastic
(mixing) policy is optimal or robust, so that entropy-regularised agents are not tied at their tuned
temperature as line B found on the toy (runs/line_b/score_line_b_20261130_142814.txt: both agents at
near-zero entropy, equivalent within m = 0.01)?

## What the decision affects downstream

- The instance family of every future OC-SAC versus SAC comparison (B1 draft in pending/, any rung-4
  parity run) and of the planner-only Claim A line.
- The theory module: the mean-field skeleton (ocmdp/theory/mean_field.py) must either extend to the
  new kernel or be replaced by a planner reference the sweep can call.
- The app simulator (app/simulator.py), which wraps the same environment.
- Novelty: the environment is what a reviewer will call "a self-built benchmark"; the closer its
  parameters are to measured data and to 2025-2026 published models, the more defensible the wording
  "outperforms the strongest baselines that could be constructed, tuned at parity".

## What makes one option clearly better

1. Grounding. Each added mechanism cites a measured source or a 2025-2026 published model (any venue:
   ICML, NeurIPS, ICLR, PNAS, Nat Commun, PLoS Comp Bio, bioRxiv, arXiv), with URL and access date,
   and says which parameter it sets and how. "Reported by" numbers, never fitted to our runs.
2. Preserves the occupancy coupling as the kernel's action-history dependence; the toy environment
   remains a special case (parameters that switch every new feature off reproduce ToyOCMDPEnv bitwise
   on the existing tests).
3. Predicts, with an argument that can be checked numerically before any agent is trained, a regime
   in which mechanism-level randomisation is valuable (robustness to unobserved or misspecified
   cross-resistance, importation of resistant strains, partial observability of resistance, a
   stochastic optimal policy under an adversarial or uncertain kernel), and states why drug-level
   randomisation inside a class does not buy the same value there.
4. Keeps a usable reference policy: an exact or approximate planner, a replanning variant, and the
   heuristics (tuned cycling, myopic greedy) must remain definable; proposals say how.
5. Cost: implementable as one patch to ocmdp/envs/ (new module plus wrappers, ToyConfig untouched)
   and ocmdp/core/ if needed, with tests, in about one week of work; interface stays gymnasium.
6. Honesty of evaluation: the proposal names what would make the comparison fail (the null result
   that would count against the hypothesis) and does not depend on choosing instances after
   seeing outcomes.

## Hard constraints

- No clinical patient data is modelled as individuals with identifiers; only population rates.
- No parameter is set from any file under runs/.
- The observation must still carry the pending occupancy (CLAUDE.md), asserted in tests.
- Treatment cost must be representable so "at equal treatment cost" is testable (line B flagged it
  as untested: every policy gives one drug per quarter and no drug cost is modelled).
- The proposal is a design; it does not implement anything and does not touch the repository beyond
  reading it.

## Evidence that would settle it empirically instead

None cheap. The question is which features to build; each costs days, so a bake-off between three
implemented environments is not under about ten minutes. An arena is justified. Once built, the
cheap check is: on the new instance family at dev seeds, does the planner's optimal quarterly share
have positive entropy over mechanisms (then entropy methods can differ) or is it one-hot (then line B's
tie will recur)? Proposals must state the prediction for that check.
