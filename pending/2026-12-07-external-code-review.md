# Read-only review of two external repositories, 2026-12-07

Both repositories were cloned into the session scratchpad (outside the repository), read as text, and neither
installed, imported nor executed. Nothing from them is copied into this repository. Running either is the owner's
decision (CLAUDE.md, "installing external code"); the owner items are in pending/2026-12-07-shared-ground-owner-items.md.

## 1. Reference code of the 2015 steering study (PLoS Comput Biol 11(9): e1004493)

- Source: https://github.com/Daniel-Nichol/EvolutionarySteering, default branch master, head
  b87a5cf11c94905d6695098e6b6be84b38fd3593 (2015-09-14), 10 commits. Licence file: MIT. Archived as Zenodo
  10.5281/zenodo.27481 (v1.0).
- Files: markovModel.py (190 lines: landscape class, transition rule, limit matrix, NK landscapes), results.py (421
  lines: Tables 1-3), commutativity_test.py (34 lines). Python 2 syntax (print statements); it would not run under
  Python 3 unchanged.

What the code does, read line by line (line numbers at b87a5cf):
1. Genotype indexing (markovModel.py 28-37): the integer index of a genotype is its bit string read as binary, first
   bit most significant. The landscape lists in results.py (21-35) are in that integer order. Two rows (AMP, ZOX) were
   compared by eye, cell by cell, with the Table 4 values transcribed in inbox/2026-12-05-nichol-2015-reproduction-
   targets.md after mapping Table 4's column order to integer order: all 32 cells agree. The other 13 rows were not
   compared; the reproduction's own parse check (decisions/2026-12-07-shared-ground.md) covers the data it uses.
2. Transition rule (markovModel.py 109-130): zero beyond Hamming distance 1; zero to a neighbour that is not strictly
   fitter (`>=` test); otherwise (f(j) - f(i))^r over the sum of (f(g) - f(i))^r for strictly fitter neighbours g.
   Self-transition is 1 at a peak and 0 elsewhere. A peak (68-74) is a genotype with no strictly fitter neighbour, so
   ties neither move nor block peak status. This matches the paper's Eqs 3 and 4.
3. Limit matrix (143-148): repeated squaring P <- P*P until two successive matrices are exactly equal in floating
   point (np.array_equal).
4. Initial distribution (results.py 63): uniform, 1/16 each.
5. Table 1 (results.py 71-144): the target genotype is the landscape's argmax (getGlobalPeak). The best steering
   sequence is found by a scan in drug order AMP, AM, CEC, CTX, ZOX, CXM, CRO, AMC, CAZ, CTT, SAM, CPR, CPD, TZP, FEP
   (lexicographic for pairs and triples) with a strict `<` against a running best that starts at 1.0, so ties go to
   the first sequence in that order, and a sequence whose value is exactly 1.0 is never reported. The printed names use
   the correct indices; the returned lists do not (line 94 appends the loop variable s, line 117 appends best_s2
   twice). Those return values are unused, so the printed tables are unaffected.
6. Table 2 (152-229): the target is the least-fit peak (argmin of fitness over peaks); strict `>` against a running
   best starting at 0.0.
7. Table 3 (237-393): "same" when |steered - unsteered| < 1e-15 in float64, "worse" when strictly greater, "better"
   when strictly smaller; SAM included unless allowSAM=False; percentages over better + worse + same.
8. The "-" and "*" entries of Table 1 are not printed by the code; they are editorial.
9. No randomness enters Tables 1-3 (random numbers appear only in the NK landscapes of the commutativity test).

Consequences for a reimplementation from the paper:
- The paper states no tie rule for Table 3; the reference code uses an absolute float tolerance of 1e-15. Exact
  rational arithmetic gives exact ties instead. The two can disagree only where float error exceeds 1e-15 or where
  two exact values differ by less than 1e-15; which, if either, occurs here is not measured. The reproduction rule
  must name one primary reading before any run.
- Named sequences in Table 1 depend on the tie order above. Comparing names is meaningful only as "the published
  sequence attains the computed optimum".
- The landscape values the authors used are hard-coded, not read from the source table; the reimplementation reads
  the source table and checks it, so a transcription error on either side would show up as a mismatch.

## 2. abx_amr_simulator (SoftwareX 35: 102872, 2026; arXiv 2603.11369)

- Source: https://github.com/jl56923/abx_amr_simulator, commit 2f580c0bd9bb501b8a83629ea3d0428e229b5f12
  (2026-04-18), tags v0.1.0 and v0.2.0, pyproject version 0.2.0. LICENSE: BSD 3-Clause (the README's licence line
  still reads "[Specify your license here]"). The SHA recorded as a tree SHA in inbox/2026-12-05-abx-amr-simulator-
  recheck.md is this commit's SHA.
- Confirmed from the code (it settles the open question in that recheck):
  - src/abx_amr_simulator/core/leaky_balloon.py docstring, lines 42-46: "At each step, `leak` is subtracted from
    pressure after doses are added, floored at zero" (subtractive leak, default 0.1, constrained to (0, 1)).
  - src/abx_amr_simulator/core/abx_amr_env.py lines 837-838: `terminated` and `truncated` are both
    `current_time_step >= max_time_steps`, so a time limit is reported as termination, while the step() docstring
    (line 749) says terminated is "always False here".
- Not in the repository: the scenario configurations, tuned PPO hyperparameters, seeds and training budgets behind
  the hosted report's Tables 3 and 4 (only defaults under src/abx_amr_simulator/configs/defaults, with seed 42 in the
  umbrella configurations). The report's numbers therefore cannot be reproduced from released material alone, even
  by running the authors' code.
