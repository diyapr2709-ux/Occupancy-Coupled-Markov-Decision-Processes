# Sampling one drug per quarter against mixing: dev diagnostic design

Fixed 2026-11-29, about 17:40, before any run of experiments/sampling_vs_mixing.py. A theory-checker's scratch check found
the sign, on the (2, 2) instance at three equal-rate settings, D = 1, long-run, open loop. That check is not under runs/.
This diagnostic makes no claim, tests nothing preregistered, uses dev seeds only, and runs no agent. Its use is to decide
whether a preregistration on fresh cells is worth writing.

## Question

Does executing a per-quarter distribution by drawing one drug for the whole quarter change expected failure, against
applying the same distribution as that quarter's mix?

The second-order prediction (the script's docstring) says, for the long-run average at an interior stationary mix with
one-hot C:
- sampling lowers failure for every lam in (0, 1);
- the gap is zero at lam = 0;
- the gap is hump-shaped in lam;
- the delay does not enter;
- only class masses matter.

## Grid (fixed now)

Three instances, each with one-hot C:
- (2, 2), the default;
- (8, 5, 4, 2, 1), line B's instance;
- (5, 4, 3, 3, 3, 2, 2, 1, 1), the v2 instance.

**A. Long-run, stationary policy.**
- Class masses proportional to class size, i.e. uniform over drugs.
- kappa in {0.05, 0.1, 0.3} x delta in {0.05, 0.1}.
- lam in {0, 0.3, 0.6, 0.8, 0.95}; delay in {0, 1, 2}.
- 20 replicates (dev seeds 0-19); burn-in 2000; window 40000.

**B. Episodic, stationary policy.**
- ToyConfig's start state, 40 quarters.
- The same masses, kappa, delta, lam and delay as A.
- 100 replicates (dev seeds 0-99).

**C. Episodic, soft myopic closed-loop policy.**
- q_j proportional to exp(-beta F_j(r_t)), with beta in {0, 2, 5, 10, 20}.
- kappa 0.1, delta 0.05; lam and delay as A.
- 100 replicates (dev seeds 0-99).

## Read-out (fixed now)

For each of A, B and C, the conditional gap with its 95% t-interval.

For A only, the second-order prediction beside each cell. Agreement is |gap - prediction| within the interval
half-width plus 5% of |prediction|.

Reported as fixed now:
- the share of cells where the prediction agrees;
- the cells with lam > 0 whose interval excludes 0, with their sign;
- the lam at which each (instance, kappa, delta, delay) curve peaks.

Nothing is dropped, and no instance or setting is added after any cell is seen.

## What it can and cannot support

- **It can say** whether the sign holds across instances and rates in the long-run open-loop case, and whether it
  carries to the 40-quarter episode and to a soft closed-loop policy.
- **It cannot say** anything about learned agents, temperatures or Claim B.
- A statement about agents needs a new dated preregistration on cells and seeds this diagnostic has not touched.
- Platform: one Zaratan clone, every part on that platform. Changed at about 17:50, before any run: the clone is HEAD
  39b1916 plus this uncommitted script, recorded as dirty with its diff hash, not the owner's later commit.
