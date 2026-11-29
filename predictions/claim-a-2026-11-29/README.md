# Claim A, second held-out test: theory predictions, gate and power for the 18 candidates of 2026-11-29

The rule is arena/2026-11-29-claim-a-second-test-outcome.md as amended by
arena/2026-11-29-claim-a-second-test-amendment.md. Everything here was run at commit
1edd9ffdece158efb9e1f731e7457c272b93bcdb, after checking that the rule files, the candidate file and every script below
equal that commit's. It was run on 2026-11-29 between 19:39Z and 19:45Z, on this Mac, from the repository's .venv
(Python 3.12.13, numpy 2.5.4). No script was edited.

## Commands, from the repository root

1. Stage 3, run unchanged from predictions/claim-a-2026-11-28/stage3/, for i in 0..18, at most 8 at once. Index 0 is
   the base (0.1, 0.05, 40), calibration only; 1..18 are the candidates in file order.

       .venv/bin/python -I predictions/claim-a-2026-11-28/stage3/stage3_compute.py \
           experiments/claim_a_candidate_settings_2026-11-29.json \
           predictions/claim-a-2026-11-29/parts/results_$i.json $i > predictions/claim-a-2026-11-29/parts/log_$i.txt 2>&1

2. stage3_results.json is parts/results_0..18.json concatenated in index order (json.dump, indent 1), and
   stage3_log.txt is parts/log_0..18.txt concatenated. The same two operations applied to the 2026-11-28 parts give that
   directory's stage3_results.json and stage3_log.txt byte for byte.

3. Predictions (writes predictions.json, 360 lines, and stage3_table.json):

       .venv/bin/python -I predictions/claim-a-2026-11-28/stage3/stage3_predict.py \
           predictions/claim-a-2026-11-29/stage3_results.json experiments/claim_a_candidate_settings_2026-11-29.json \
           predictions/claim-a-2026-11-29/predictions.json > predictions/claim-a-2026-11-29/stage3_predict_out.txt 2>&1

4. Gate (D2(a)):

       .venv/bin/python experiments/claim_a_family_gate.py predictions/claim-a-2026-11-29/predictions.json \
           runs/phase/phase_20261128_225704_2057779.json experiments/claim_a_candidate_settings_2026-11-29.json \
           > predictions/claim-a-2026-11-29/gate.txt 2>&1

5. Power (D2(b) and (c) as amended; the script fixes n = 200, 400 data sets, 2 000 inner resamples, seed 0):

       .venv/bin/python experiments/claim_a_power.py predictions/claim-a-2026-11-29/predictions.json \
           predictions/claim-a-2026-11-29/stage3_table.json runs/phase/phase_20261128_225704_2057779.json \
           experiments/claim_a_candidate_settings_2026-11-29.json > predictions/claim-a-2026-11-29/power.txt 2>&1

## Inputs, SHA-256

    c3ae759e64f49fe613fa0ad803642d094ad2f441ad5201cbbb4b3c57d344d927  experiments/claim_a_candidate_settings_2026-11-29.json
    b977fb336d434916eeb64bc8c7549878b4487a0e8dff61d810650d2391b4d240  predictions/claim-a-2026-11-28/stage3/stage3_compute.py
    09163207d3171675b27043bda4b9289f62f36e11dc9e59ae6257647c62a08ef7  predictions/claim-a-2026-11-28/stage3/stage3_predict.py
    e21a49c7ed4cf58b930388007d58d6b314ca4f2658465a4492b1b7a8dbfa29bf  runs/phase/phase_20261128_225704_2057779.json
    489473e77f2fd96945f0ba693ea9251f3619d45a46fe2d6621ec92ddb3c5d8b4  experiments/claim_a_family_gate.py
    e14f88e2eb3cd87fbe68b7a1d88451c4042098c5308edaa63c356b882baabcdc  experiments/claim_a_power.py
    00878c5e04bf9be6481efe4244ed67f975d7bb08e89017568a377b7582dc505e  experiments/claim_a2_score.py
    6facc4c8a1a5722e9f002cb919269fbd7e91cfba0f8d76eaed36cf0ba18a0503  experiments/null_phase_predictions.py
    53c2f6ca5d4ce115d09a984bcc6395f8f158df59fcce361abbafdbd86ae65624  experiments/score_phase_predictions.py
    f533a373ba2421da48c5e6ed00cc32ffcd7c5c33f44378ac05708c8617463dbe  arena/2026-11-29-claim-a-second-test-outcome.md
    ebe8c582d43b37f946196052101243a9556bcb4ebbaa6cc3c71c9e63253fde5a  arena/2026-11-29-claim-a-second-test-amendment.md

## Checks

- parts/results_0.json (the base) is byte for byte the 2026-11-28 run's parts/results_0.json. parts/log_0.txt differs
  from that run's only in its last line, the output path that "wrote" prints.
- All 19 runs exited 0, each with 20 records at its own setting. stage3_predict.py exited 0.

## Blindness

No measured map was read. The base map was opened only by claim_a_family_gate.py and claim_a_power.py, which print
counts, probabilities and Monte Carlo errors. The stage-3 per-line output (parts/log_*.txt, stage3_log.txt,
stage3_predict_out.txt) went straight to files and was not viewed. Only exit codes, record counts and the final "wrote"
lines were checked.

## Reading gate.txt and power.txt

gate.txt's last line, "GATE PASS: family ...", applies claim_a_family_gate.py's 2026-11-28 rule (the top two by count).
The 2026-11-29 rule takes only the per-setting counts from it (eligible at 15 of 20 or more). It chooses the family and
the launch decision in power.txt.
