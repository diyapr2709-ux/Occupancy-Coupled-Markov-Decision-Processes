# A-acc: stage-3 predictions on the half-octave grid, 2026-12-07

The committed stage-3 closure (predictions/claim-a-2026-11-28/stage3/stage3_compute.py and stage3_predict.py, unchanged,
loaded by path only after their SHA-256 equal the pins of predictions/claim-a-2026-11-29/README.md) evaluated at every
positive sigma of the A-acc grid, 0.025 x 2^(k/2) for k = 0..12 to three decimals, for the base (0.1, 0.05, 40) and the
14 unspent lattice settings of runs/claim_a_acc_design/lattice_seed20261205.json in ascending order. The no-fold variant
is the closure with fold=False at every sigma; the committed tables computed it at 0.2, 0.4 and 0.8 only and used the
folded value elsewhere. Written for arena/2026-12-07-claim-a-next-outcome.md (Q5). No measured map was read; stage 3 makes
no random draw.

## Where and how it ran

On this Mac, from the repository's .venv (Python 3.12.13, numpy 2.5.4), every command with `python -I`, in a copy that
held only these files (no runs/ tree): predictions/claim-a-2026-11-28/stage3/stage3_compute.py and stage3_predict.py,
predictions/claim-a-2026-11-29/SHA256SUMS, experiments/claim_a_candidate_settings_2026-11-29.json, the two drivers of this
directory and settings_e5.json. Outputs were copied here unchanged. Per-line values went straight to files and were not
viewed; the logs print "done" per line, never a value.

## Commands, from the root of that copy

0. The settings file, written in the repository from the lattice file's identifiers only:

       .venv/bin/python -I predictions/claim-a-acc-2026-12-07/stage3e5_compute.py settings \
           runs/claim_a_acc_design/lattice_seed20261205.json predictions/claim-a-acc-2026-12-07/settings_e5.json

1. Regression before any new output (2026-12-07, 06:28:43Z to 06:42Z; a first launch passed index 9 and refused the other 18 indices before computing, because the shell passed each pair of indices as one argument; they were rerun): the committed loop through the import route on the 19 settings of
   2026-11-29, compared with that directory's SHA256SUMS. All 19 printed PASS (regress_log.txt).

       python -I predictions/claim-a-acc-2026-12-07/stage3e5_compute.py regress \
           experiments/claim_a_candidate_settings_2026-11-29.json predictions/claim-a-2026-11-29/SHA256SUMS <scratch dir> i j

2. The closure on the half-octave grid, i = 0..14, ten at once (2026-12-07T06:42:34Z to 06:55:53Z):

       python -I predictions/claim-a-acc-2026-12-07/stage3e5_compute.py compute \
           predictions/claim-a-acc-2026-12-07/settings_e5.json predictions/claim-a-acc-2026-12-07/parts/results_$i.json $i \
           > predictions/claim-a-acc-2026-12-07/parts/log_$i.txt 2>&1

3. Concatenation in index order, as the 2026-11-29 parts were joined:

       python -I predictions/claim-a-acc-2026-12-07/stage3e5_compute.py concat predictions/claim-a-acc-2026-12-07/parts 15 \
           predictions/claim-a-acc-2026-12-07/stage3e5_results.json

4. Prediction files and the curve table:

       python -I predictions/claim-a-acc-2026-12-07/stage3e5_predict.py predictions/claim-a-acc-2026-12-07/stage3e5_results.json \
           predictions/claim-a-acc-2026-12-07/settings_e5.json predictions/claim-a-acc-2026-12-07 \
           > predictions/claim-a-acc-2026-12-07/stage3e5_predict_out.txt 2>&1

## Files

- stage3e5_compute.py, stage3e5_predict.py: the drivers.
- settings_e5.json: the base and the 14 settings, delays, lams, class sizes, the 14-value grid.
- parts/results_0..14.json, parts/log_0..14.txt; stage3e5_results.json (300 records).
- stage3e5_table.json: per line (base included) G0 and the curves of theory, gain_x0.6, gain_x0.75, gain_x1.25,
  gain_x1.5 and no_fold on the 14-value grid.
- grid_0.8/ and grid_1.6/: one predictions file per variant for the 14 settings (280 lines), in
  experiments/score_phase_predictions.py's format, and settings.json with the grid cut at 0.8 or kept to 1.6.
- stage3e5_predict_out.txt: counts only (lines inside, below and above each grid per variant).
- regress_log.txt: the 19 PASS lines of step 1.
- SHA256SUMS: every file above and this README.

## Verifying

Stage 3 makes no random draw, so rerunning steps 1-4 from the owner's commit of this directory must reproduce SHA256SUMS
on the same platform. The order a third party checks: this directory's commit, then the pre-draw commit, the beacon
round, the seeds.yaml range, the approvals and the launch records. An external timestamp of SHA256SUMS is the owner's
choice.
