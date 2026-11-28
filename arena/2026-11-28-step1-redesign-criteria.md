# Criteria: the second step 1 for line B (OC-SAC against SAC), to run on Modal after the deadline

Written 2026-11-28 in the owner's session, after the first step 1 ended UNDECIDED at both instances (`decisions/2026-11-26.md`, "Step-1 verdict") and after the owner asked for the next training round to run on Modal across two accounts. No run of the second step 1 exists. The 26 November arena paused line B for the deadline and fixed constraints on any later B1 arena (`arena/2026-11-26-after-step1-stop-outcome.md`, P2-5 to P2-8); this arena designs the step only. Lifting the pause, and the prior-art question behind it, stay with the owner.

## The decision

Step 1 answers one question before any tuning: at what training length do the agents' outcomes stop changing, so that the val sweep and the test train every candidate at that length? The first step 1 trained both agents at fixed temperature 0 on dev seeds 0–4, class sizes (2, 2) and (8, 5, 4, 2, 1), at 12 000, 24 000 and 48 000 decisions, and classed every length step INCONCLUSIVE: n = 5 gave intervals on the change in gain share g of width about ±0.4 on (2, 2) and ±0.15 on (8, 5, 4, 2, 1) against an equivalence margin of 0.05 (`experiments/check_dev_protocol.py step1`, `runs/train/train_20261126_*.json`). At temperature 0 the two agents are identical by construction, so those six reports qualify nothing for an entropy-regularised agent and compare nothing.

To fix, before any run:

1. **Seeds.** How many dev seeds (the 25 November arena's remedy was 30; `arena/2026-11-25-step1-outcome.md`), which ones, and whether a second stage is allowed and how its look is paid for (the two-look bound at alpha 0.025 per side was derived, not adopted).
2. **Lengths and the convergence rule.** Whether {12 000, 24 000, 48 000} stays (the checker hard-codes them and the L* rule; `decisions/2026-11-26.md`, "The arena criteria fix a new step 1's lengths") or a longer length is added, and whether the EQUIV margin of 0.05 on g stays; how a non-converging instance is classed. Whatever changes in the checker is a rule change written before data.
3. **Which agents train in step 1.** Temperature 0 qualifies nothing; the candidates are the fixed temperatures {0.01, 0.03, 0.1, 0.3, 1, 3} and the learned targets at c in {0.77, 0.89} (CLAUDE.md, Protocol). Which subset step 1 trains, for both agents, so that L* is qualified for the configurations val will use, without step 1 becoming the val sweep.
4. **Conditions.** c-given and no-c (`train_agent.py --condition`); the no-c confound (OC-SAC's entropy still uses C's classes) is open (`decisions/2026-11-26.md`, "Not changed, for the owner").
5. **The critic's entropy term.** A 2025 preprint filed in `inbox/2026-11-28-next-round-baselines.md` reports that discrete SAC performs poorly because the critic target carries the entropy bonus, and recommends a critic entropy coefficient of 0. OC-SAC's pushforward entropy and SAC's action entropy both enter the critic target today (`ocmdp/agents/oc_sac.py`, `ocmdp/agents/losses.py`). Whether step 1 runs both agents with and without the critic term, as a design axis fixed now, or defers it.
6. **Compute.** Modal, two workspaces, one CPU container per job; the owner authorises the spend. What the step costs in container-hours and days, and how launches are split across the two workspaces so that pairing (both agents of a seed in one job) and the platform fingerprint hold.

## What the decision affects downstream

- Whether any OC-SAC-against-SAC sentence can ever be written: without a qualified L*, the val sweep tunes at an arbitrary length and the test is void.
- The cost and calendar of the whole next round: step 1, then the val sweep over the full candidate set for both agents, then one test per preregistration.
- The strength of the baselines: the critic-entropy axis decides whether "SAC" in the comparison is the strongest honest discrete SAC.

## Hard constraints

- Dev tier only; seeds inside dev 0–99; evaluation on dev episodes; no val or test seed touched.
- Paired design: identical network init, environment resets, replay order and evaluation episodes across the two agents of a seed; both agents of a seed in one job (`train_agent.py` enforces pairing).
- Every entropy-regularised candidate treated identically: same seeds, same lengths, same episodes, same number of runs.
- The convergence rule and any exclusion are written before data; the checker is edited only to implement the adopted rule, and tests cover the change.
- Modal: `--backend modal`, platform label per workspace (`modal-a`, `modal-b`), platform fingerprint recorded per job; a step's reports must share one fingerprint or the checker records a DEFECT, so a proposal that splits one report's jobs across workspaces must say how the fingerprint rule is met (or split by report, not by job).
- Budget: the owner raises `budget.yaml`; the proposal states its total container-hours and the number of launch commands (the ledger counts launches per day; 40 per day today).
- The proposal may not reason from any step-1 outcome beyond what the checker printed (intervals, learned counts, IQMs); it must not pick seeds or lengths to favour an agent.

## What would make one option clearly better

1. **Power stated from the logged spreads.** The first step 1's six reports give per-seed g at each length. The proposal computes, from those reports alone, the n at which the EQUIV margin 0.05 is resolvable (and shows the arithmetic), rather than asserting 30.
2. **Qualifies what val needs.** L* holds for the configurations val will actually run, for both conditions, or the proposal says exactly which configurations it does not cover and why that is acceptable.
3. **Severity.** A non-converging agent stops the line; no default length is ever returned; the critic-entropy axis cannot be chosen after seeing which variant learns.
4. **Cost and calendar.** Container-hours, launch count, wall time on Modal with the two workspaces, and the date the val sweep could start, all derived from the logged `seconds` per run in the six reports.
5. **One rule change at most in the checker**, with its test, and the old rule's reports still scorable.
6. **Honesty about the no-c confound** and about the critic-entropy question: both stated as design choices with a fixed resolution, not deferred to after the runs.

## Evidence that would settle it empirically instead

The seed count can be computed from the logged spreads (criterion 1): that computation is part of each proposal, not a substitute for the arena. Whether the critic-entropy term matters is itself a step-1 question and cannot be settled before step 1 runs. So this is design judgement, and the arena is the right route.
