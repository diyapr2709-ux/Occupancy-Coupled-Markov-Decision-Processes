# Arena: which published result to reproduce and then try to beat first, and how (2026-12-07)

Fixed before any proposal is written. The judge scores against these and nothing else.

## The decision

Rung 1 of the claims ladder is open: the 2024 DQN drug-cycling result (PNAS 121(16): e2303165121) could not be
reproduced because no target could be fixed (experiments/repro/weaver2024/VERDICT.md). The results-programme arena of
2026-12-05 named the 2015 steering tables as the next rung-1 target once filed, and the 2015 Gymnasium simulator as a
rung-3 candidate. Today's inventory (inbox/2026-12-07-published-results-to-beat.md) lists every published
quantitative result found on antibiotic cycling or stewardship control, planning or RL.

Answer, concretely enough to implement:
1. Which published result is reproduced first: the source, the exact reported quantities (table and cell), and why
   this one before the others in the inventory.
2. The route: reimplementation from the paper's equations (the default this project requires), and exactly which
   modelling choices the paper leaves open and how each is fixed before any run.
3. The tolerance and the reproduction rule: a numeric criterion per reported quantity, how flagged source
   inconsistencies are treated, what counts as "reproduced", "partly reproduced" and "not reproduced", fixed before
   any run.
4. The beat attempt that follows only if the reproduction matches: what "better on their ground" means, the
   mechanism by which it could be better, what is held fixed from the published setting, what information or
   objective changes (if any) and how that is disclosed, the metric, and the decision rule, written before any value
   is seen. Say whether the beat can fail, and how.
5. How this connects to the project's own claims (rung 2 control: OC-SAC and SAC on the published setup unmodified,
   a tie being the correct result; rung 3 bridge: the published setup plus occupancy coupling), or why it does not.
6. What is done if the reproduction does not match (CLAUDE.md: report the size of the discrepancy and stop; never
   tune the reimplementation until it matches).

## What it affects downstream

The only comparison with prior work on shared ground (rung 3), and whether rung 1 is stood on at all. A wrong choice
spends the next sessions on a target that cannot fail, cannot be audited, or cannot connect to the OC-SAC claim.

## Facts the proposals must take as given

- Inventory and its sources: inbox/2026-12-07-published-results-to-beat.md, inbox/2026-12-05-nichol-2015-reproduction-
  targets.md, inbox/2026-12-07-cycling-results-named-papers.md, inbox/2026-12-07-cycling-results-2024-2026.md,
  inbox/2026-12-05-abx-amr-simulator-recheck.md. None of these is promoted. Code may not read any of them until the
  owner promotes the source (CLAUDE.md, Gathered material).
- Read-only review of the 2015 steering reference code and of abx_amr_simulator: pending/2026-12-07-external-code-
  review.md. Neither may be installed or executed by the session; running external code is the owner's decision.
- The 2015 steering tables are exhaustive open-loop optima at their sequence lengths, computed exactly (no seeds).
  Table 3 has three internal inconsistencies, and the paper states no tie rule.
- Prior work already shows closed-loop drug choice beating fixed cycles on related ground (the 2024 DQN study and the
  2019 and 2025 MDP studies in the inventory).
- All 15 drugs of the 2015 landscapes are beta-lactams acting against one enzyme family (TEM variants). The 2015
  landscape source gives three drug groups (aminopenicillin 2, cephalosporin 10, penicillin derivative plus inhibitor
  3); it gives no resistance-mechanism classes (inbox/2026-12-05-nichol-2015-reproduction-targets.md).
- Compute: dev and val seeds proceed within budget.yaml; training on the owner's Modal account is not used; cluster
  runs go through the owner. Exact computations need no seeds.

## Criteria, in priority order

1. **Shared ground and fidelity.** The reproduced quantity is one the authors report, computed under the authors'
   stated model, so agreement or disagreement means something to a reader of that paper.
2. **A reproduction rule that is fixed now and can fail.** Per-quantity tolerances tied to the printed precision or a
   stated sampling error; every open modelling choice resolved before any run, from the paper first and the reference
   code's documented behaviour second, each resolution disclosed; flagged source inconsistencies reported, never
   matched by adjustment.
3. **An honest beat.** The comparison holds the authors' model, data, objective and initial condition fixed; any added
   information is named as the mechanism; the strongest published version is the comparator; the result could come
   out null or negative and would be reported either way; nothing is chosen after seeing an outcome; known prior work
   for the same mechanism is named, and the claim is worded no wider than what is new.
4. **Connection to the project's claims.** Whether the ground admits a rung-2 control (OC-SAC against SAC, tie
   expected) and a rung-3 bridge (occupancy coupling added), and what would have to be added that the source does not
   give (for example mechanism classes on a single-enzyme landscape), said plainly.
5. **Cost and auditability.** Working days; CPU only or not; owner actions needed (data promotion, external code);
   every step reruns from this repository; licences permit what is done.
6. **Severity.** How likely the reproduction is to expose a real discrepancy if one exists, and how informative a
   null beat would be.

## Hard constraints

- CLAUDE.md throughout: reproduce before any beat; tolerance fixed before any run and never changed after; data read
  by code only after the owner promotes it; no external code installed or executed by the session; no numbers stated
  that are not in runs/ or labelled "reported by"; a beat attempt is dev-tier work with its rule written first; never
  search over instances, seeds, thresholds or metrics to turn a null into a win.
- No people's names in any repository file; refer to sources by venue, year and DOI.
- The proposal does not add a comparator or a scope to a preregistered claim; anything that would is named as an
  owner decision.

## What would settle parts of it empirically instead

The reproduction itself is cheap once data are promoted, but it cannot run before promotion, and the choice of target,
tie rule, tolerance and beat design must be fixed before it runs. So the target and the rules are design judgements,
and this arena is the route. A proposal may name a short read-only look at a source that would settle a factual
question.
