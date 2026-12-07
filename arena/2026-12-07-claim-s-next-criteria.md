# Arena criteria: the next step that most strengthens Claim S (2026-12-07)

Written 2026-12-07, before any proposer was spawned and while the reduced fresh-cell simulation was still running, so
no criterion below was shaped by its outcome. The scored report is given to the proposers in their brief.

## The decision

Which single next step, with its dev-tier work and any drafts, most strengthens Claim S (one drug drawn per quarter,
iid, from a stationary mix, against applying the same mix as a fixed share; open loop; the mean-field dynamics of
ocmdp/theory/mean_field.py). "Strengthens" means raises what the claim can honestly say: content beyond the closest
published work, carried by a test that could have failed, in wording that survives a hostile reviewer. It does not mean
more cells that cannot fail, or a better-looking number.

Where Claim S stands:
- The frozen test (preregistrations/2026-11-29-sampling-closed-form.yaml) passed under the owner's FREEZE reading. It
  tests only the accuracy of the second-order form on one-hot cells, in a regime a dev diagnostic had already found
  accurate; it does not test the identity, the sign or the zero (report/2026-12-06-results-report-draft.md, 3.3).
- The proof note (pending/2026-11-30-claim-s-proof-note.md, committed) has a referee pass with revisions and a numerical
  pass. Its section 14.2 lists what may be stated and 14.3 what may not.
- The reduced fresh-cell diagnostic (experiments/claim_s_fresh.py, experiments/cells/2026-12-05-claim-s-fresh-cells.json,
  predictions hashed before simulation) is scored on dev seeds this session.

Candidates named by the session (not exhaustive; a proposal may argue for another):
- family E: the exact gap on measured cross-resistance matrices;
- a test-tier preregistration on the fresh cells (a draft under pending/ only);
- a proof completion (for example the remainder G - G2, an exact-gap statement in lam, strictness for M >= 3);
- anything else that raises the claim's standing more per unit of work.

## What the decision affects downstream

The Claim S section of the results report and any paper appendix; whether a new dated preregistration is drafted for the
owner (test seeds, freeze and approvals are the owner's); whether committed measured matrices (data/instances/) are read
by Claim S code; the scope of any mechanism-entropy claim under cross-resistant C (line B's instance is one-hot); local
CPU time this session.

## What makes one option clearly better

1. **Beyond the closest published work (the owner's criterion).** The proposal names the closest published work on
   random per-period drug assignment against fixed mixing, at least: the two 2010 Math Biosci Eng papers in
   inbox/2026-11-30-claim-s-improvement-lit.md (7(3):527-552 and 7(4):923-933); the 2004 PNAS hospital-cycling model
   (Bergstrom, Lo and Lipsitch, "Ecological theory suggests that antimicrobial cycling will not reduce antimicrobial
   resistance in hospitals"); and anything newer it finds, each with URL, access date and the exact sentence relied on.
   It states exactly what Claim S's result adds beyond each (for example a sign theorem under cross-resistance, a
   closed-form magnitude, a bound in the occupancy memory), and gives, for each addition, a check that would show the
   addition false (a published result that already contains it, or a computation or run whose stated outcome refutes
   it). An addition with no such check scores as no addition.
2. **Severity.** The step contains a test that can fail, with its pass, fail and inconclusive rules and the failing
   outcome stated before any outcome is seen. In this model the gap is fixed by the cell; only the random sequences
   change between seed tiers. A test that repeats on test seeds the cells whose dev outcome has been read is close to a
   foregone replication; such a proposal must say what new risk the test carries, or score low on this criterion.
3. **Honesty (CLAUDE.md).** No search over instances, cells, mixes, mappings, thresholds or metrics for one that
   passes; a null or a refutation is reported as one. Anything chosen after an outcome was seen is disclosed, and a test
   built on it uses fresh material under a fresh preregistration. Unresolved cells are never support.
4. **Licensed sentence.** The proposal gives the sentence a pass would license and the sentence a fail would license,
   and checks both against the proof note's 14.2 and 14.3 lists, or says which list item it changes and why.
5. **Feasibility.** Ordered steps with CPU cost; what this session can do at dev tier without any owner act; what stops
   at a draft for the owner (commit, freeze, approvals file, data promotion, any edit under ocmdp/eval, envs, core,
   baselines or theory).
6. **Known defects.** A proposal that uses measured matrices says which mapping from source to C it uses (the committed
   extraction in data/instances/*/README.md, or the extension design's M1 and M2), how collateral sensitivity is
   clipped and reported, the selection-proportional-to-protection assumption, and whether the pushforward normalisation
   defect on non-one-hot C (decisions/2026-12-06.md, "Normalisation defect") touches the step; a proposal that does not
   use them says why none of these applies.

## Hard constraints

- This session uses dev seeds only. A test-tier step exists only as a draft under pending/; it needs a new dated
  preregistration frozen by the owner's commit and an approvals/<slug>.ok file the owner creates.
- Nothing under runs/, preregistrations/, approvals/, ocmdp/eval|envs|core|baselines|theory, seeds.yaml, budget.yaml or
  .claude/ is edited. experiments/sampling_vs_mixing.py and experiments/score_sampling.py are pinned by the frozen
  preregistration and stay as they are.
- No number is stated that is not in a file under runs/; derivations and scratch checks are not results.
- No person's name in repository content other than bibliographic citations; no home-directory absolute paths.
- Nothing is implemented by this arena.

## Evidence that would settle it empirically instead

None under ten minutes: the question is which step to take, not a fact a run can return. Each proposal must name the
cheapest dev-tier check, or the cheapest literature check, that would falsify its central bet.
