# Arena outcome: the v3 environment (2026-12-05)

Criteria: arena/2026-12-05-realistic-simulator-v3-criteria.md, written before the proposers were spawned. Three
arena-proposer agents with identical briefs and web access; their reports were filed verbatim as proposal-1, -2 and -3
(the proposer role has no file-writing tool). A blind arena-judge saw the criteria and the three numbered files only.

## Judge's ranking

1. **Proposal 1**, "ward and catchment": measured unequal class structure (M0); a within-quarter convex selection
   channel on the running counts, cleared at quarter close (M1); importation of carriage at admission (M2); hidden
   mechanism-level co-selection scenarios with a drug-specific control link where SAC should gain (M3); optional lagged,
   sampled surveillance (M4); per-drug treatment cost from Elhajji 2023 (M5). Wins or ties on grounding, the checkable
   regime, reference policies and honesty; the only proposal with a built-in control where SAC should win.
2. **Proposal 3**, guideline-executed OC-MDP with per-class use thresholds, importation and a cost budget, narrowly over 2:
   the only proposal whose mixing value runs through the delayed occupancy itself (criterion 2, clause (a) of the decision).
   Weak on why OC-SAC and SAC separate (a uniform-over-drugs policy already satisfies T = 0.34 on Podnecky's sizes) and has
   no control where SAC should win.
3. **Proposal 2**, open catchment with a declared-policy one-clone adversary, priced formulary and binomial antibiogram:
   the only truly stochastic optimum and the sharpest pre-training checks (G, and uniform-over-mechanisms minus
   uniform-over-drugs robust value, exactly 0 at (2,2)), but the adversary that sees the declared quarterly policy has no
   biological analogue, is dual to a regulariser by the results it cites, and would be rejected by a hostile reviewer; it
   also adds a non-gymnasium side channel and edits four existing modules.

## Points of disagreement

Source of mixing value (within-quarter convexity; declared-policy adversary; occupancy use threshold); whether the
optimal policy is stochastic or only the optimal share is interior; how agents execute a quarter (simplex wrapper
sampled per patient; one drug per quarter plus a declare hook; guideline wrapper with counts hidden); visibility of
in-quarter counts; class sizes (truncated (5,3,2,1) against full Podnecky and Lazar against an unspecified carbapenemase
instance); surveillance (lag plus sampling; sampling only; none); cost source (per drug; per AWaRe group; unsourced
ratios); theory module (edit the existing mean field or add a new one); the strength of the default myopic greedy;
primary metric (robust against failure under a common budget).

Agreed by all three (weak evidence, identical briefs): the criteria's planner-share check is necessary but not
sufficient; equal class sizes (2,2) guarantee a tie; importation is in scope; "at equal cost" goes through the existing
Lagrangian.

## What all three missed

1. Drugs in a class share an identical row of C, which makes within-class randomisation worthless by construction and
   builds in OC-SAC's side; the promoted drug-level data show idiosyncratic within-class responses, and no proposal sets
   rows from them.
2. The drug-to-mechanism map is taken as known; none tests OC-SAC under a wrong or coarsened map.
3. The agent under test changes (execution model), so v3 comparisons are on different agents from line B and the B1
   draft; only proposal 2 says a new preregistration is needed.
4. A cost budget can itself make the optimal policy stochastic (constrained MDPs); none checks whether the equal-cost
   constraint favours randomising over drugs.
5. Ward-scale parameters (about ten-day stays) are mapped onto quarterly catchment quantities; only proposal 2 flags it.
6. Tuned temperature may again go to zero; none names the val metric under which the temperature protocol rewards mixing.

Not seen by the judge, found by the gatherers this session: abx_amr_simulator (arXiv 2603.11369) is a public Gymnasium
prescribing environment with per-drug leaky pressure and a drug-by-drug cross-resistance matrix. The v3 module must cite
it and state the differences (inbox/2026-12-05-abx-amr-simulator-recheck.md); no "first" wording.

## Decision (session, under the owner's standing instruction to decide and log)

Adopt proposal 1 as the base, with the judge's additions:
- full Podnecky class sizes (5,3,2,1,1,1,1,1,1,1) and the Lazar sizes as named instances; no truncation;
- the threshold pressure h of proposal 3 as an optional switch (pure function in ocmdp/core/selection.py plus a
  mean-field term), off by default; López-Lozano 2019 to be read in full before any T value is called grounded;
- Ansari 2026 composition for the imported carriage; the coordinated-rotation (quota) reference beside the planner;
- the G check and the uniform-over-mechanisms minus uniform-over-drugs check as a mean-field script under experiments/,
  run on dev cells before any agent trains;
- two adverse cells fixed in advance: C rows that differ within a class, set from measured Podnecky drug-level entries,
  and a coarsened mechanism map given to OC-SAC;
- the declared-policy adversary is not adopted; at most a labelled secondary stress test, not in this patch;
- M4 (lagged, sampled surveillance) is built only if everything above is done and tested inside the patch budget;
  otherwise deferred and said so;
- the explicit robust agent or regime-aware heuristic as a comparator, and any change to how agents execute a quarter,
  go to the owner as scope decisions; the patch includes the simplex-action wrapper but no agent adopts it.

Owner gates unchanged: the patch to ocmdp/envs, ocmdp/core, ocmdp/theory and ocmdp/baselines is applied by the owner;
a new dated preregistration precedes any v3 comparison.

## Addendum, 2026-12-06 (appended; nothing above is edited, and no proposal file is changed)

1. **Withdrawn premise.** Proposal 1's sentence that, applied to the class-action pushforward MDP, "mechanism entropy
   buys robustness exactly against mechanism-level shifts" (arena/2026-12-05-realistic-simulator-v3-proposal-1.md,
   line 91, via arXiv 2103.06257) is withdrawn as a theoretical premise of the adopted design. Theorem 4.1 of arXiv
   2506.07085 states that no entropy regulariser over the policy, the state distribution or both solves a kernel-robust
   RL problem exactly, and it covers a mechanism-pushforward entropy (decisions/2026-12-05.md, the reviewer entry
   timestamped 18:40 and the mechanism-entropy PRE-EMPTS pass entry; the source sits unpromoted in
   inbox/2026-12-05-mechanism-entropy-robustness-preempts.md). Any robustness statement about the v3 design is
   empirical, on a stated scenario set, and cites that theorem. The patch's module docstring already says so
   (pending/2026-12-05-v3-environment.patch: "Robustness is not claimed").
2. **M1 is inert under one drug per quarter.** The within-quarter channel is the adopted source of mixing value, but an
   agent that gives one drug per quarter never mixes inside a quarter, so for both agents M1 adds nothing that a
   different sequence of quarters cannot (decisions/2026-12-05.md, reviewer entry). The execution model (per-patient
   sampling of a share, or a quota) is an owner decision that precedes any v3 preregistration.
3. **The G check ran and is uninterpretable as built.** The adopted "G check before any agent trains" ran on dev seeds
   (runs/v3_check/v3_check_20261206_184911.json). Its epsilon-0 control did not read about 0 on (8,5,4,2,1) because the
   script's one-hot reference was the best rotation over single drugs, not the best one-hot-per-quarter schedule
   (decisions/2026-12-06.md, the v3 headroom entry). The fix is pending/2026-12-06-v3-check-reference-fix.patch, applied
   after the v3 patch; the check is rerun under the rule fixed before the first run, with the epsilon grid unchanged.
4. **Logged deviations from the decision above** (decisions/2026-12-06.md, the OC-MDP agent entry): the import
   composition and the drug prices are required arguments rather than built-in values, because their sources are not
   promoted; the within-class-rows adverse cell takes its rows from the promoted E. faecalis 15-drug panel
   (data/instances/maltas-wood-2019-efaecalis-15drug/) because the drug-level panel named above is not machine-readable.
