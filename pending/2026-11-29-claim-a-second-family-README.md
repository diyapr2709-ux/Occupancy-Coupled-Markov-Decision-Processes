# Claim A, second held-out test: freezing and launching the twin preregistrations

Drafts, uncommitted:

- `pending/2026-11-29-claim-a-second-family-k08-d005.yaml`: the (kappa, delta) = (0.8, 0.05) launch.
- `pending/2026-11-29-claim-a-second-family-k08-d01.yaml`: the (0.8, 0.1) launch.
- `pending/2026-11-29-claim-a-second-family-settings.json`: the family settings file, which the filter and the null
  builder read. Its pinned path is `experiments/claim_a_family_settings_2026-11-29.json`.

The two files differ only in title, header, slug, setting, their own paths, approval name, `--delta` and the twin
pointer (`diff` them). The decision rule, the joint reading, the pins and the scoring commands are identical.

## Before freezing

1. Fill the fields marked OPEN identically in both files: `hypothesis` (the claim's wording), `sentence_pass`,
   `sentence_fail` and `sentence_inconclusive`, and the report deadline at the end of `sentence_not_completed`. Then
   `diff` again.
2. Check every pin; every line must print OK. Move the settings file only when you are about to commit: an untracked
   file under experiments/ makes the tree dirty for every launch, line B's included.

```
mv pending/2026-11-29-claim-a-second-family-settings.json experiments/claim_a_family_settings_2026-11-29.json
shasum -a 256 -c <<'EOF'
546149ddaea0114f74c2d07242f1081267172752f61c5c9c54a8eed3341ac80a  experiments/sweep_phase_offset.py
5d964989fe715cc63ed30ea4a5bc22775e5c2fa093c1b826db41f497ac423bb8  experiments/sweep_phase_diagram.py
00878c5e04bf9be6481efe4244ed67f975d7bb08e89017568a377b7582dc505e  experiments/claim_a2_score.py
53c2f6ca5d4ce115d09a984bcc6395f8f158df59fcce361abbafdbd86ae65624  experiments/score_phase_predictions.py
6facc4c8a1a5722e9f002cb919269fbd7e91cfba0f8d76eaed36cf0ba18a0503  experiments/null_phase_predictions.py
bfa463d32e5c2dac837446d3afb47c730e52c2014304f4fce9e76890b771c2a6  experiments/claim_a_filter_predictions.py
cd4892f3dd43c5c168447859ba04e46525c56315b8fab0476542ba77addfcb54  experiments/claim_a_descriptives.py
5ec070fdedfbecc8b3bf373b339b682b0c7bc769b0b8e60df26465793e285d04  experiments/stats.py
489473e77f2fd96945f0ba693ea9251f3619d45a46fe2d6621ec92ddb3c5d8b4  experiments/claim_a_family_gate.py
e14f88e2eb3cd87fbe68b7a1d88451c4042098c5308edaa63c356b882baabcdc  experiments/claim_a_power.py
6f2149d39987949707d74a7333e785ca18c701d10326aa640b7d384b314b8b1c  experiments/claim_a_candidate_lattice.py
b977fb336d434916eeb64bc8c7549878b4487a0e8dff61d810650d2391b4d240  predictions/claim-a-2026-11-28/stage3/stage3_compute.py
09163207d3171675b27043bda4b9289f62f36e11dc9e59ae6257647c62a08ef7  predictions/claim-a-2026-11-28/stage3/stage3_predict.py
a1ec31b1d1f823cca841d1f404bc2f73a523c4c7d75ac28b79fea7d6a1b2e35a  tools/compare_phase_reports.py
e21a49c7ed4cf58b930388007d58d6b314ca4f2658465a4492b1b7a8dbfa29bf  runs/phase/phase_20261128_225704_2057779.json
c3ae759e64f49fe613fa0ad803642d094ad2f441ad5201cbbb4b3c57d344d927  experiments/claim_a_candidate_settings_2026-11-29.json
c80451533e6f0454c3084f9e8eaa2762487ef9d1bb2c2ce524c3357d11da3f01  experiments/claim_a_family_settings_2026-11-29.json
648081f3d79a2af3d2e7271a38aa39cb7ab27fbfafe18c9bdf539c35f3908912  predictions/claim-a-2026-11-29/predictions.json
b25452e73c664326acb007b26a0b1a64a614da3cccfeae1dd171099978903b4b  predictions/claim-a-2026-11-29/stage3_table.json
3a572b8cebe22c14f9e330f5bfebb73f3ccfef03899e0b7b0f2b1164cc70e4dd  predictions/claim-a-2026-11-29/gate.txt
4c8d13e760fe1f7c273976a57bdf22ab65599a6adfce0a554dce2aebc564a19c  predictions/claim-a-2026-11-29/power.txt
c1f0a0935b45d2725af401361965178e28089f46fcb689515cf94415c16c39e4  predictions/claim-a-2026-11-29/README.md
876da10ca0886b5742bf8cde1ebe42c78fc6e918f6cbc483ee13d0946e06cbb8  predictions/claim-a-2026-11-29/SHA256SUMS
f533a373ba2421da48c5e6ed00cc32ffcd7c5c33f44378ac05708c8617463dbe  arena/2026-11-29-claim-a-second-test-outcome.md
ebe8c582d43b37f946196052101243a9556bcb4ebbaa6cc3c71c9e63253fde5a  arena/2026-11-29-claim-a-second-test-amendment.md
ad00d8727f99045a2d64280dd881e2df8a12579b4a39e17fc4597a44dab777bf  seeds.yaml
6bc9484561cb03baf17448f9831db1f2118efee19f8a2684c0713d5420858afe  preregistrations/2026-11-27-claim-a-boundary-kappa-3.yaml
e568d34670ed654836008ed4c91576e746bfa9029535b6be1b1ada514e77f45c  preregistrations/2026-11-27-claim-a-boundary-delta-3.yaml
EOF
(cd predictions/claim-a-2026-11-29 && shasum -a 256 -c SHA256SUMS | grep -vc ': OK$')    # 0
.venv/bin/python experiments/claim_a_filter_predictions.py predictions/claim-a-2026-11-29/predictions.json \
  experiments/claim_a_family_settings_2026-11-29.json --out "$(mktemp -d)/predictions_heldout.json"   # 6c182132...
.venv/bin/python experiments/null_phase_predictions.py runs/phase/phase_20261128_225704_2057779.json \
  experiments/claim_a_family_settings_2026-11-29.json --contrast planned_once_minus_greedy --sign-beyond-crossing 1 \
  | shasum -a 256                                                       # c4be4b0d..., the null's bytes; nothing is shown
```

## Freeze (your commit)

```
mv pending/2026-11-29-claim-a-second-family-k08-d005.yaml pending/2026-11-29-claim-a-second-family-k08-d01.yaml preregistrations/
git add preregistrations/2026-11-29-claim-a-second-family-k08-d005.yaml preregistrations/2026-11-29-claim-a-second-family-k08-d01.yaml \
  experiments/claim_a_family_settings_2026-11-29.json predictions/claim-a-2026-11-29
git commit
```

`predictions/claim-a-2026-11-29/` is untracked now and must be in this commit: the files pin it, and the run-1 gate
reads the family settings file at that commit. The approval files are yours alone to create:

- `approvals/2026-11-29-claim-a-second-family-k08-d005.ok`
- `approvals/2026-11-29-claim-a-second-family-k08-d01.ok`

Commit them too, as for the first test, so that the cluster clone holds them.

## Launches on hpc-a (one Slurm job each, one node, the base map's node feature and environment lines)

The clone's HEAD must have FREEZE's code paths (ocmdp, experiments, pyproject.toml, seeds.yaml) and a clean tree. Set
a time limit of at least 12 hours: a launch killed after its record is written spends its slug. Send Slurm output to
slurm-logs/ and do not read it. At each submission, append the ledger line (`<date>T<time>|dev|` or
`<date>T<time>|test|<slug>`) to the main checkout's runs/ledger.txt.

Run 1, dev tier, at FREEZE (one run for both files):

```
"$OCMDP_VENV"/bin/python experiments/sweep_phase_diagram.py --tier dev --platform hpc-a \
  --delays 0 1 2 4 8 --lams 0.0 0.5 0.8 0.95 --sigmas 0.0 0.025 0.05 0.1 0.2 0.4 0.8 \
  --class-sizes 2 2 --horizon 40 --episodes 40 --workers 70 --backend local --out runs/phase
```

Then run the gate in run_order step 2 of each file on the Mac. The test launches go ahead only if every line prints
what it should. They may run at the same time on two nodes:

```
"$OCMDP_VENV"/bin/python experiments/sweep_phase_offset.py --first-episode 1100 --tier test --platform hpc-a \
  --prereg preregistrations/2026-11-29-claim-a-second-family-k08-d005.yaml \
  --delays 0 1 2 4 8 --lams 0.0 0.5 0.8 0.95 --sigmas 0.0 0.025 0.05 0.1 0.2 0.4 0.8 \
  --class-sizes 2 2 --horizon 40 --kappa 0.8 --delta 0.05 --episodes 200 --workers 70 --backend local --out runs/phase

"$OCMDP_VENV"/bin/python experiments/sweep_phase_offset.py --first-episode 1100 --tier test --platform hpc-a \
  --prereg preregistrations/2026-11-29-claim-a-second-family-k08-d01.yaml \
  --delays 0 1 2 4 8 --lams 0.0 0.5 0.8 0.95 --sigmas 0.0 0.025 0.05 0.1 0.2 0.4 0.8 \
  --class-sizes 2 2 --horizon 40 --kappa 0.8 --delta 0.1 --episodes 200 --workers 70 --backend local --out runs/phase
```

Copy each report and its runs/phase/launches/ record into the main checkout unchanged. Then follow run_order steps 5
to 7 (report checks, scoring into runs/claim_a/2026-11-29-claim-a-second-family/, descriptives), which are the same in
both files.

## Not covered by any script, for you to decide

- **No test-2 gate or scoring driver exists.** The first test's `experiments/claim_a_gate.py` is fixed to that test's
  pins (480 results, n = 100, its keys). These files therefore spell out the gate and the report checks as commands
  of pinned tools plus short read-only one-liners. If you want them as a tested script instead, it must be written and
  pinned before you freeze.
- **The tier hook would refuse these launches if they were typed through Claude.** `.claude/hooks/guard-seeds.sh`
  exempts only `sweep_phase_diagram.py` from the `--seeds` count, so a test-tier `sweep_phase_offset.py` command run
  through Claude's Bash is blocked. Your sbatch on the cluster is not seen by the hook, hence the ledger line by hand.
- **The base map's job script (node feature, environment lines) is only in the cluster clone**, so it is not pinned.
- **Choices beyond the first test's form, each disclosed in the files:**
  - every launch's code must equal FREEZE's;
  - workers is fixed at 70 and no launch argument is ignored in the comparison;
  - there is no `seeds:` line, since the sweep reads none, and evaluation-episode indices on one could match a
    training launch;
  - the null is pinned in two forms, the content hash and the bytes printed.
