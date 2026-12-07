# Arena criteria: how to seriously improve the results of every research question, OC-SAC first

Written 2026-12-05, before any proposer was spawned. The owner asked for "serious improvement of results
for all research questions, specifically OC-SAC, compared to all other methodologies". This arena decides
the research programme; the owner approves budgets, test launches and preregistrations.

## The decision

Which concrete changes to the programme would most improve the strength of the results for each research
question, and in what order, given:
- Line B (OC-SAC versus drug-entropy SAC, class sizes (8,5,4,2,1), preregistered test): "equivalent" within
  m = 0.01; both agents at near-zero entropy at their tuned temperatures
  (runs/line_b/score_line_b_20261130_142814.txt). The val matched-temperature curve shows OC-SAC failing
  less only at large fixed temperatures (runs/val_selection/selection_48000.txt). B1 (fixed alpha = 3 on
  three measured class structures) is drafted in pending/2026-11-30-b1-matched-temperature-draft.yaml.
- Claim A (planner-only phase boundary, blind theory versus theory-free null): inconclusive at n = 100
  (report/2026-11-29-results-report.md, section 3.1); next-test design in pending/2026-11-30-claim-a-next-test-design.md.
- Claim S (sampling one drug per quarter versus mixing the same share): proof note and extension design in
  pending/2026-11-30-claim-s-proof-note.md and pending/2026-11-30-claim-s-extension-design.md; its
  preregistration preregistrations/2026-11-29-sampling-closed-form.yaml.
- Rung 1 (reproduction of the published DQN drug-cycling result) not reproduced; rungs 2-4 not stood on.
- Comparators filed but not implemented: PPO, PPO-Lagrangian, DQN (EvoDM and the PNAS 2024 configuration),
  decoupled discrete SAC (critic entropy 0), SD-SAC, MinRed, CEE, SW-UCB and D-UCB bandits, the full-information
  planner and its replanning variants, tuned cycling, myopic greedy, uniform mixing
  (inbox/2026-11-28-next-round-baselines.md, inbox/2026-11-29-baselines-*.md, inbox/2026-11-16-*.md).

## What the decision affects downstream

Every preregistration written from here on, the comparator set of the parity rung, the instance family
(this arena runs beside arena/2026-12-05-realistic-simulator-v3-criteria.md, which decides the environment;
proposals may assume a v3 environment with partial observability, misspecification or a cost term exists if
they say which they need), the compute plan (a CPU cluster with 40-core nodes, submitted by the owner; a
local 10-core machine for dev diagnostics), and what the paper can claim.

## What makes one option clearly better

1. For OC-SAC: a design in which mechanism-level entropy is predicted, by an argument checkable before
   training, to improve the primary metric against drug-entropy SAC and against every comparator above, each
   tuned at parity with its published configuration cited; and a statement of the null result that would
   count against it. Proposals that only re-run line B with more seeds score low.
2. Breadth: every research question gets a concrete next step with hypothesis, instance, metric, seed count
   with a power argument, and what it licenses if it passes and if it fails.
3. Reviewer-survivability: the proposal anticipates the strongest hostile reading (self-built benchmark,
   deterministic optimal policy, post-hoc instance choice, under-tuned baselines, no shared ground with prior
   work) and answers each.
4. Feasibility: ordered plan with compute per step in CPU-node-hours (order of magnitude), what runs locally,
   what needs the cluster; nothing depends on a test launch before its dev and val steps.
5. Honesty: no step chooses instances, metrics, exclusions or seeds after seeing an outcome; every test is one
   launch per preregistration; a tie or a loss is a reportable result.

## Hard constraints

- CLAUDE.md protocol: dev, val and test tiers; temperature tuned per agent over the fixed candidate set;
  paired seeds; intervals always; no number not from runs/.
- Rung 1 is recorded as not reproduced; a proposal may propose a different published result to reproduce,
  with its exact target, or argue for shared ground another way.
- Nothing is implemented by this arena.

## Evidence that would settle it empirically instead

None under ten minutes: the question is the programme itself. Each proposal must name the cheapest dev-tier
check that would falsify its central bet on OC-SAC.
