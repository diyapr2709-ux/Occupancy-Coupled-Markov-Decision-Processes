# Claim S: proof note for the sampling proposition and its cross-resistance extension

Proof note, 2026-11-30. Pending; not a preregistration, not a claim.
- No number in this note comes from a run. The scratch sanity checks of section 12 are derivation checks; none of their
  numbers is quoted.
- Not yet checked by the theory-checker or attacked by the adversarial reviewer. Both come before any sentence is built
  on it (decisions/2026-11-30.md, about 02:00, item 2; pending/2026-11-30-claim-s-extension-design.md, section 7).
- preregistrations/2026-11-29-sampling-closed-form.yaml is untouched. Three parts of its proposition text are proved
  here: its identity (Corollary 4.2), its sign (Corollary 5.2) and its zero at lam = 0 (Theorem 7.1). Its clause "to
  second order it is second_order_gap" is not covered by a proved item. That second_order_gap is the leading term of
  the gap needs G = G2 + O(eps^2), which is only sketched (Proposition 9.3 (ii)).
- Any sentence built on this note, including the restriction of Claim S's "fixed sign" to one-hot or comonotone C, is
  the owner's call.

Status words: **proved** means the argument is complete here, using only the standard results of section 13. **Sketch**
means the argument is outlined but not every step is written. **Not proved** means what it says.

## 0. Results at a glance

| Item | Statement | Status |
|---|---|---|
| L2.1-L2.2 | Stationary law exists and is unique; long-run averages converge a.s. from any start, for both estimators | proved |
| R2.3 | Under the code's update order, the stationary law of r and the long-run gap G do not depend on the delay d >= 0. Episodic transients and estimator variance can | proved |
| L3.1 | r_t and pi_t are nondecreasing in every past C_{a_s, m} | proved |
| T4.1 | E r_m = r*_m - kappa_m Cov(pi_m, r_m)/(delta_m + kappa_m cbar_m), exact, any C | proved |
| T5.1 | Cov(pi_m, r_m) >= lam (1 - lam)^2 kappa_m delta_m Var_p(C_{.m}) >= 0, so E r_m <= r*_m. Strict for lam in (0, 1) when kappa_m > 0 and column m is not constant on supp(p) | proved |
| T6.2 | Comonotone within each drug's support (a per-drug condition): gap <= 0 at every order; strictness condition | proved |
| T7.1 | lam = 0, single-support rows (one-hot included): gap = 0 exactly, in every quarter from long_run's start | proved |
| L8.1 | Oppositely monotone columns: Cov(r_j, r_k) <= 0 at every lam | proved |
| T8.2 | lam = 0, any C: exact pair covariance; M = 2: exact gap -h_12 Cov(r_1, r_2), sign = sign(-h_12 Sigma_12); strictly positive for two_drug(rho), rho in (0, 1) | proved |
| C8.3 | two_drug(rho): gap > 0 on [0, lam_0) for some lam_0 > 0 | proved; lam_0 not computed |
| P8.4 | lam = 0, any M: exact finite moment closure for the gap | proved |
| P8.6 | M >= 3, lam = 0, a negative-association condition: gap >= 0 | proved; strictness not proved |
| P9.3 | Small parameter eps (kappa = eps k, delta = eps d): G2 = eps gamma + O(eps^2); G = G2 + O(eps^2), so second_order_gap is the leading term | G2's expansion proved; G = G2 + O(eps^2) and the leading-term reading sketch only; exact remainder at lam = 0, M = 2 proved |
| P9.4 | lam >= 1/(2 + min_j a_j) implies G2 <= 0 | proved, for G2 only |
| - | The same bound for the exact gap | not proved |
| P10.1 | Open loop, finite horizon (the 40-quarter objective): the signs hold at every quarter | proved |
| - | Anything for closed-loop policies | not proved; the premises fail (section 11) |

## 1. Setting and premises, pinned to the code

### 1.1 Objects

- A drugs and M mechanisms. C is the A x M matrix, with row a for drug a. S_a = {j : C_aj > 0} is the support of row a.
- The stationary mix is p in the simplex. supp(p) = {a : p_a > 0}.
- Draws a_t are iid from p, for every integer t.
- Sampled execution: the quarter-t share is d_t = e_{a_t}, one-hot. Mixed execution: d_t = p.
- Rates kappa_m and delta_m, memory lam, delay d.

### 1.2 Update order and delay convention

MeanFieldModel.simulate (ocmdp/theory/mean_field.py, lines 67-74). Quarter t starts at resistance r_t.

1. Charge (line 69): fails[t] = sum_a d_{t,a} F_a(r_t), with F from failure_probability.
2. Occupancy (lines 70-72): d_t is appended to the pending queue. When the queue is longer than delay,
   mu <- lam mu + (1 - lam) pending.pop(0).
3. Resistance (line 73): r_{t+1} = resistance_step(r_t, mu @ C, kappa, delta).

Write mu_t for mu after step 2 of quarter t, and pi_t = C^T mu_t. In code that is mu @ C. long_run's start
(experiments/sampling_vs_mixing.py, line 104) is (r*, p, d copies of p). From there, and from any start once t >= d:

    mu_t = lam mu_{t-1} + (1 - lam) d_{t-d},    pi_t = C^T mu_t,
    r_{t+1,m} = r_{t,m} + kappa_m pi_{t,m} (1 - r_{t,m}) - delta_m r_{t,m}      (selection.py, lines 31-32)

pi_t is "the pressure at the quarter close", and r_t is "the resistance it acts on". Three consequences are used
throughout:
- (D1) pi_t depends only on the draws a_s with s <= t - d. r_t depends only on a_s with s <= t - 1 - d.
- (D2) For every d >= 0, a_t is independent of r_t.
- (D3) At lam = 0, pi_t = C^T e_{a_{t-d}}, which is row a_{t-d} of C. It is independent of r_t for every d >= 0.

MeanFieldModel.initial_state, used by episodic(), starts with an empty queue. Nothing is popped in the first d quarters,
so mu_t = mu_0 for t < d. This affects transients only.

The long-run objective is sampling_vs_mixing.long_run (lines 96-115):
- The draws are policy_rng(seed).choice(len(p), size, p=p): iid from p, open loop.
- The conditional estimator is sum_a p_a F_a(r_t) at r_t = rs[..., :-1, :], the resistance at the start of the quarter.
- The raw estimator is fails[t] = F_{a_t}(r_t).
- Each is averaged over the window after burn-in. The mixed run is deterministic.

### 1.3 Premises

- **P1.** C is in [0, 1]^{A x M} and every row is nonzero.
  - CrossResistanceCoupling enforces this (ocmdp/core/coupling.py, lines 17-20) when the environment is built.
  - MeanFieldModel does not check C. Line 35 converts config.cross_resistance directly, and ToyConfig does not validate
    it. For the mean-field model P1 is therefore a premise, and a new script must impose it.
- **P2.** For every m: delta_m > 0, kappa_m >= 0, and kappa_m cmax_m + delta_m <= 1, where cmax_m = max_a C_am.
  - check_rates (selection.py, lines 20-28) enforces kappa_m + delta_m <= 1. Under P1 that implies P2.
  - For the stationary statements, the max over a in supp(p) is enough.
  - P2 is used only in Lemma 3.1 (monotonicity in r) and for the contraction factor.
- **P3.** lam is in [0, 1) (mean_field.py, line 33), and d >= 0 is an integer.
- **P4.** Open loop: the a_t are iid from p and independent of everything else. The mixed execution applies p every
  quarter.
- **P5.** The objective is the long-run average, which section 2 identifies with the expectation under the stationary
  law, the infinite-past limit.
- **P6.** The product failure law F_a(r) = 1 - prod_j (1 - C_aj r_j) (selection.py, lines 39-46). The saturating
  acquisition kappa pi (1 - r) with linear reversion delta r (selection.py, lines 31-32).

### 1.4 Notation

- X_t = C^T e_{a_t}, the row of the drug drawn at t. These are iid vectors, with X_{t,m} = C_{a_t, m}.
- cbar = C^T p = E X_t.
- Sigma = C^T diag(p) C - cbar cbar^T, the covariance of a drawn drug's row.
- r*_m = kappa_m cbar_m / (kappa_m cbar_m + delta_m). This is stationary_resistance (selection.py, lines 35-36), the
  mixed fixed point.
- a_m = 1 - delta_m - kappa_m cbar_m. By P2 and delta > 0 it lies in [0, 1), and 1 - a_m = delta_m + kappa_m cbar_m.
- b_m = kappa_m (1 - r*_m).
- f_m(r, x) = r + kappa_m x (1 - r) - delta_m r = (1 - delta_m - kappa_m x) r + kappa_m x.
- s_aj = 1 - C_aj r*_j, which lies in (0, 1].
- eta_t = pi_t - cbar, e_t = r_t - r*, and xi_t = X_{t-d} - cbar. So eta_t = lam eta_{t-1} + (1 - lam) xi_t.
- The gap is G = E_stat[sum_a p_a F_a(r_t)] - sum_a p_a F_a(r*), the long-run conditional sampled-minus-mixed failure.
  Lemma 2.2 shows it is also the raw estimator's limit.

## 2. The stationary law and the infinite-past limit

**Lemma 2.1 (infinite-past solution).** Assume P1-P4. For every t define:
- pi_t = (1 - lam) sum_{k >= 0} lam^k X_{t-d-k}. The series converges absolutely; at lam = 0 it is X_{t-d}.
- r_t = lim_n r_t^(n), where r_t^(n) is the value at t of r_{s+1} = f(r_s, pi_s) started from r_{t-n} = 0.

The limit exists for every realisation, and r_{t,m} lies in [0, 1 - delta_m]. The process (a_t, mu_t, pi_t, r_t), with
mu_t = (1 - lam) sum_k lam^k e_{a_{t-d-k}}, satisfies the code's recursion of section 1.2.

*Proof.*
1. For x in [0, cmax_m], f_m(., x) is affine in r with slope 1 - delta_m - kappa_m x, which lies in [0, 1 - delta_m] by
   P2.
2. So f_m maps [0, 1] into [kappa_m x, 1 - delta_m], and it is a contraction with factor 1 - delta_m.
3. r_t^(n+1) and r_t^(n) are the images under the same n maps of f(0, pi_{t-n-1}), which lies in [0, 1], and of 0.
   They therefore differ by at most (1 - delta_m)^n. The sequence is Cauchy, and the limit satisfies the recursion by
   continuity.
4. mu_t lies in the simplex and satisfies mu_t = lam mu_{t-1} + (1 - lam) e_{a_{t-d}} by construction. QED.

**Lemma 2.2 (uniqueness and long-run averages).** Assume P1-P4. Let rho = max(lam, 1 - min_m delta_m), which is < 1.
- (i) Coupling. Two copies of the code's chain on [0, 1]^M x simplex x simplex^d, started anywhere and driven by the
  same draws, satisfy |r_t - r~_t| <= K (1 + t) rho^t. K depends only on d, lam, kappa and delta.
- (ii) The law built in Lemma 2.1 is the unique stationary law of that chain.
- (iii) For bounded measurable g, (1/W) sum_{t=B}^{B+W-1} g(a_t, r_t) converges almost surely to E g(a_0, r_0) as
  W -> infinity, for the stationary process.
  - The same limit holds for the chain from any start when g is Lipschitz in r. F_a is Lipschitz, since
    |dF_a/dr_j| <= C_aj <= 1.
  - For a finite window the bias is at most (1/W) sum_t L K (1 + t) rho^t.
- (iv) Both of long_run's estimators converge to G plus the mixed value. By (D2), E F_{a_0}(r_0) =
  E sum_a p_a F_a(r_0). The mixed run, started at (r*, p, p, ...), stays at r* exactly, because r* is the fixed point of
  f(., cbar).

*Proof.*
- (i):
  - After d quarters both pending queues hold the same d draws.
  - From then on, mu_t - mu~_t contracts by lam in each quarter, so |pi_t - pi~_t| <= 2 min(1, lam^{t-d+1}).
  - From f(r, x) - f(r~, x~) = (1 - delta - kappa x)(r - r~) + kappa (1 - r~)(x - x~) we get
    |r_{t+1} - r~_{t+1}| <= (1 - delta)|r_t - r~_t| + kappa |pi_t - pi~_t|.
  - Unrolling gives the bound.
- (ii):
  - Start the chain from any stationary law nu, independently of the draws. By (i) it couples pathwise to the
    infinite-past solution.
  - Both marginals are constant in t, so their integrals of any bounded Lipschitz test function differ by a quantity that
    tends to 0. So nu equals the law of Lemma 2.1.
  - This is the standard argument for contracting iterated random functions (Diaconis and Freedman 1999). Here the
    contraction is pathwise and eventual, so no moment condition is needed.
- (iii):
  - (a_t, r_t) is a fixed measurable function of the shifted iid sequence. A Bernoulli shift is mixing, hence ergodic,
    so Birkhoff's ergodic theorem gives the limit.
  - It transfers to any start through (i) and the Lipschitz bound. QED.

**Remark 2.3 (the delay, and why d >= 1).**
- Under the code's order (charge, then occupancy, then resistance), the stationary law of (pi_t, r_t)_t does not depend
  on d. pi is a fixed linear filter of the iid sequence shifted by d, and r is a fixed function of past pi.
- With the same draws, the delay-(d + 1) path from long_run's start is the delay-d path one quarter later. This is a
  pathwise identity, checked in scratch.
- So every result in this note holds for every d >= 0, including d = 0. The stationary law of r and the long-run gap G do
  not depend on d. At lam = 0, d >= 1 plays no additional role either, since (D3) holds for every d >= 0.
- Two things can depend on d, and neither is covered here:
  - episodic transients from a start with an empty queue, since nothing is popped in the first d quarters;
  - the variance of finite-window estimators.
- d >= 1 matters for the raw realised-failure estimator under the other convention, where a quarter is charged after its
  own update, that is at r_{t+1}:
  - At d = 0, r_{t+1} depends on a_t through pi_t, so the drawn drug is charged at a resistance its own draw moved. The
    raw estimator then need not equal the conditional one.
  - For one-hot C, and for M = 1, raw >= conditional (proved). Condition on the draws before t. r_{t+1} is then affine
    and nondecreasing in the newest row X_t, with slope kappa (1 - lam)(1 - r_t) in each coordinate. The raw-minus-
    conditional difference is sum_m Cov(1{m(a_t) = m}, r_{t+1,m}) for one-hot C, and Cov(C_{a_t}, r_{t+1}) for M = 1.
    Each is >= 0 by Lemma 3.2 with one variable.
  - For other C with M >= 2, the sign of the difference is not proved, and no sign is claimed.
  - At d >= 1, r_{t+1} depends only on a_s with s <= t - 1, so (D2) holds under both conventions.
- The conditional gap is the same under both conventions. d >= 1 in the frozen preregistration is therefore a robustness
  premise for the realised-failure estimator, not a premise of any theorem here.

## 3. Monotonicity and association

**Lemma 3.1 (monotonicity).** Assume P1-P2 and fix m.
- pi_{t,m} = (1 - lam) sum_k lam^k X_{t-d-k,m} is nondecreasing in each X_{s,m}.
- r_{t,m} depends only on the real sequence (X_{s,m})_{s <= t-1-d} and is nondecreasing in each coordinate. This holds
  for every input sequence with values in [0, cmax_m].

*Proof.*
1. f_m(r, x) is nondecreasing in r, with slope 1 - delta_m - kappa_m x >= 0 on [0, cmax_m] by P2.
2. It is nondecreasing in x, with slope kappa_m (1 - r) >= 0 for r <= 1.
3. resistance_step acts componentwise, so r_{t,m} uses only pi_{.,m}.
4. r_t^(n) is a finite composition. Raising pi_{s,m} raises r_{s+1,m}, and every later map is nondecreasing in r, so
   r_t^(n) is nondecreasing in each pi_{s,m}, and hence in each X_{s,m}.
5. A pointwise limit of nondecreasing functions is nondecreasing. QED.

Without P2 the slope in r can be negative, and the lemma fails.

**Lemma 3.2 (Harris inequality for independent variables).** Let Y_1, Y_2, ... be countably many independent real
random variables. Let phi and psi be bounded measurable functions of (Y_i), both nondecreasing in every coordinate, or
both nonincreasing in every coordinate. Then Cov(phi, psi) >= 0.

Sources: Harris 1960 for product measure on {0, 1}^n; Esary, Proschan and Walkup 1967 for real variables; it is a case
of FKG (Fortuin, Kasteleyn and Ginibre 1971).

*Proof, for completeness.*
1. One variable (Chebyshev's sum inequality): Cov = 1/2 E[(phi(Y) - phi(Y'))(psi(Y) - psi(Y'))] >= 0, where Y' is an
   independent copy.
2. n variables, by conditioning on Y_1, ..., Y_{n-1}: Cov = E[Cov(. | Y_{<n})] + Cov(E[phi | Y_{<n}], E[psi | Y_{<n}]).
   - The first term is >= 0 by the one-variable case, since Y_n is independent of Y_{<n}.
   - The second is >= 0 by induction, since integrating out Y_n preserves monotonicity in the rest.
3. Countably many: phi_n = E[phi | Y_1..Y_n] integrates out the independent tail, so it is nondecreasing in Y_1..Y_n.
   It tends to phi in L^2 by Levy's upward martingale theorem, and Cov(phi_n, psi_n) -> Cov(phi, psi).
4. The nonincreasing case follows by applying the result to -phi and -psi. QED.

**Lemma 3.3 (product form).** In the setting of Lemma 3.2, let g_1, ..., g_k >= 0 be bounded and all nonincreasing in
every coordinate. Then E prod g_i >= prod E g_i.

*Proof.*
1. G' = prod_{i >= 2} g_i is >= 0 and nonincreasing, since it is a product of nonnegative nonincreasing functions.
2. Lemma 3.2 gives E[g_1 G'] >= E g_1 E G'.
3. Induct on E G', using E g_1 >= 0. QED.

Esary, Proschan and Walkup state the associated-variables version.

Lemma 3.3 needs G', a product of several factors, to be monotone in the underlying independent coordinates. That is
association, not merely pairwise positive correlation. Section 6.4 shows why the difference matters.

## 4. Exact identity (item 1)

**Theorem 4.1.** Assume P1-P5. For every mechanism m, any C, any lam and any d:

    E r_m = r*_m - kappa_m Cov(pi_m, r_m) / (delta_m + kappa_m cbar_m)

Here (pi_m, r_m) = (pi_{t,m}, r_{t,m}) under the stationary law: the class-m pressure computed at the close of quarter
t, and the resistance at the start of quarter t that it acts on.

*Proof.*
1. Take expectations in r_{t+1} = (1 - delta) r_t + kappa pi_t - kappa pi_t r_t.
2. Stationarity gives E r_{t+1} = E r_t. Also E pi_t = cbar, since each X has mean cbar and the weights sum to 1.
3. E[pi r] = cbar E r + Cov(pi, r).
4. So delta E r = kappa cbar - kappa cbar E r - kappa Cov. Divide by delta + kappa cbar, which is > 0 because delta > 0.
   QED.

The trajectory form is exact for any window:
(1/W) sum_t (r_{t+1} - r_t) = kappa mean(pi) - kappa mean(pi r) - delta mean(r). The boundary term is
(r_end - r_start)/W. Scratch used this form to confirm which pi acts on which r in MeanFieldModel.

**Corollary 4.2 (one-hot: the frozen preregistration's identity).**
- Suppose every row has a single nonzero entry, equal to 1, in class m(a). Let q_m = sum_{a : m(a) = m} p_a.
- Then F_a(r) = r_{m(a)} and cbar_m = q_m.
- So G = sum_m q_m (E r_m - r*_m) = -sum_m q_m kappa_m Cov(pi_m, r_m)/(delta_m + kappa_m q_m), exactly.
- For single-support rows C_a = c_a e_{m(a)}, the same holds with weights sum_a p_a c_a.

## 5. Per-mechanism sign (item 2)

**Theorem 5.1.** Assume P1-P5. For every m, Cov(pi_m, r_m) >= 0, so E r_m <= r*_m. Moreover

    Cov(pi_m, r_m) >= lam (1 - lam)^2 kappa_m Var_p(C_{.m}) (1 - E r_m) >= lam (1 - lam)^2 kappa_m delta_m Var_p(C_{.m})

- So E r_m < r*_m whenever lam is in (0, 1), kappa_m > 0, and column m is not constant on supp(p).
- At lam = 0, Cov(pi_m, r_m) = 0 and E r_m = r*_m exactly, for any C.

*Proof.*
1. Nonnegativity. pi_{t,m} and r_{t,m} are nondecreasing functions of the iid real sequence (X_{s,m})_s, by Lemma 3.1.
   Apply Lemma 3.2.
2. A one-step reduction. pi_t = lam pi_{t-1} + (1 - lam) X_{t-d}, and X_{t-d,m} is independent of r_t by (D1). So
   Cov(pi_t, r_t) = lam Cov(pi_{t-1}, r_t).
3. Conditioning. Let W = sigma(a_s : s <= t - 2 - d) and Z = X_{t-1-d,m}, which is independent of W.
   - r_{t-1} and pi_{t-2} are W-measurable, and pi_{t-1} = lam pi_{t-2} + (1 - lam) Z.
   - So r_t = f(r_{t-1}, pi_{t-1}) is affine in Z, with slope kappa (1 - lam)(1 - r_{t-1}).
4. Total covariance:
   Cov(pi_{t-1}, r_t) = E[kappa (1 - lam)^2 (1 - r_{t-1})] Var Z + Cov(E[pi_{t-1} | W], E[r_t | W]).
   - E[pi_{t-1} | W] = lam pi_{t-2} + (1 - lam) cbar.
   - E[r_t | W] = f(r_{t-1}, lam pi_{t-2} + (1 - lam) cbar), because f is affine in its second argument.
   - Both are nondecreasing in (X_{s,m})_{s <= t-2-d}, so their covariance is >= 0 by Lemma 3.2.
5. Lemma 2.1 gives 1 - r >= delta, which yields the second inequality.
6. At lam = 0, Cov(pi_t, r_t) = Cov(X_{t-d}, r_t) = 0 by (D3). QED.

**Corollary 5.2 (one-hot, every order, strict).** In Corollary 4.2's setting, take interior class masses
(0 < q_m < 1) and kappa_m > 0. Then G < 0 for every lam in (0, 1), and G = 0 at lam = 0.

This is the frozen proposition's sign, now with strictness at every order and not only at second order.

## 6. Comonotone columns within each drug's support (item 3)

**Definition 6.1.**
- Columns J are comonotone over a set D of drugs if there is one total order on D under which b -> C_bj is
  nondecreasing for every j in J.
- Equivalently, there are no b, b' in D and j, k in J with C_bj > C_b'j and C_bk < C_b'k. When there are none, the
  componentwise order on the vectors (C_bj)_{j in J} is total, and any linear extension of it serves. So pairwise
  comonotonicity is the same as joint comonotonicity.
- **C is comonotone within each drug's support (under p)** if, for every drug a in supp(p), the columns in S_a are
  comonotone over the drugs in supp(p).
  - This uses two supports: the mechanisms S_a of the drug, and the drugs supp(p) that can be drawn.
  - The order may differ from drug to drug.
- Global comonotonicity is the special case in which one order serves every drug: all M columns are comonotone over
  supp(p) under a single order.
- One-hot C, and single-support rows generally, satisfy the condition trivially, since |S_a| = 1.

**Theorem 6.2.** Assume P1-P5, with C comonotone within each drug's support.
- Then G <= 0 for every lam in [0, 1) and every d >= 0. This is the exact long-run gap, at every order.
- G < 0 if, in addition, lam is in (0, 1) and some mechanism j has kappa_j > 0 and Var_p(C_{.j}) > 0.

*Proof.*
1. G = sum_{a in supp(p)} p_a [prod_j (1 - C_aj r*_j) - E prod_j (1 - C_aj r_j)]. It is enough to show that every
   bracket is <= 0.
2. Fix a, and take the order of Definition 6.1 for S_a. Let U_s be the rank of a_s in that order; the U_s are iid reals.
   Then C_{a_s, j} = phi_j(U_s), with phi_j nondecreasing for every j in S_a.
3. By Lemma 3.1, every r_j with j in S_a is a nondecreasing function of (C_{a_s, j})_s, and hence of (U_s)_s.
4. So g_j = 1 - C_aj r_j lies in [0, 1] and is nonincreasing in every U_s.
5. Lemma 3.3 gives E prod_{j in S_a} g_j >= prod_j (1 - C_aj E r_j). Factors with j outside S_a equal 1.
6. By Theorem 5.1, E r_j <= r*_j, so 1 - C_aj E r_j >= 1 - C_aj r*_j >= 0, using C <= 1 and r* < 1. A product of
   nonnegative factors is monotone in each factor, so prod_j (1 - C_aj E r_j) >= prod_j s_aj. So every bracket is <= 0.
7. Strictness. Theorem 5.1 gives E r_j < r*_j. Some a in supp(p) has C_aj > 0, since the column is not constant. In
   drug a's bracket, factor j is strictly larger and the other factors are >= s_al > 0, so that bracket is < 0. QED.

**6.3 A per-drug condition, not a global one.**
- The proof codes the draws separately for each drug, so global comonotonicity is not needed. The theorem is proved for
  the per-drug condition.
- Example, checked in scratch: rows (1, 0.6, 0), (0, 0, 1), (0.3, 0.2, 0).
  - The supports are {1, 2}, {3} and {1, 2}.
  - Columns 1 and 2 are comonotone: drug 2 < drug 3 < drug 1 for both.
  - Columns 1 and 3 are oppositely ordered, so C is not globally comonotone.
  - No drug has both 1 and 3 in its support, so r_1 and r_3 never multiply in a failure term.
- The condition is sufficient, not necessary. At lam > 0 the per-mechanism shift can outweigh negative cross-dependence;
  section 9 shows this at second order.

**6.4 Why the term-by-term route fails for M >= 3.**
- Expand the multilinear product:
  E prod_j (1 - C_aj r_j) = 1 - sum_j C_aj E r_j + sum_{j<k} C_aj C_ak E[r_j r_k] - sum_{j<k<l} C_aj C_ak C_al E[r_j r_k r_l] + ...
- For M = 2 the single quadratic term can be handled: E[r_1 r_2] >= E r_1 E r_2, and then the factorised bound follows.
  That is the M = 2 case of the product argument.
- For M = 3 the cubic term enters with a minus sign. Positive dependence bounds E[r_j r_k r_l] from below, which is the
  wrong direction. One would need an upper bound, and neither E r_j <= r*_j nor pairwise covariances supply one.
- The product form bypasses the expansion: each factor 1 - C_aj r_j stays nonnegative and monotone in the common coding.

## 7. Zero at lam = 0 (item 4)

**Theorem 7.1.** Assume P1-P5 with lam = 0 and any d >= 0.
- Then E r_m = r*_m for every m and any C (Theorem 5.1), because pi_t = row a_{t-d} is independent of r_t (D3).
- If every row has single support, C_a = c_a e_{m(a)} (one-hot is c_a = 1), then F_a(r) = c_a r_{m(a)} is linear and
  G = 0 exactly.
- From long_run's start, E r_t = r* in every quarter, not only in the limit, because
  E r_{t+1} = (1 - delta) E r_t + kappa cbar (1 - E r_t) by (D3). So the expected conditional gap is 0 in every quarter
  of the window.

The zero is a property of single-support rows. For any other C at lam = 0 the per-mechanism shift is still zero, but
G = -sum_a p_a [E prod - prod E] is set by dependence across mechanisms. Section 8 treats that case.

## 8. Reversal under cross-resistance (item 5)

**Lemma 8.1 (oppositely monotone pair, any lam).** Suppose there is a total order on supp(p) under which b -> C_bj is
nondecreasing and b -> C_bk is nonincreasing. Then Cov(r_j, r_k) <= 0 for every lam and d.

*Proof.* Let U_s be the rank of a_s. r_j is nondecreasing and r_k nonincreasing in every U_s, by Lemma 3.1. Apply
Lemma 3.2 to r_j and -r_k. QED.

- With A = 2, any two columns are either comonotone or oppositely monotone.
- two_drug(rho) = [[1, rho], [rho, 1]] (ToyConfig.two_drug) is oppositely monotone for every rho in [0, 1].
- Two-class one-hot C is also oppositely monotone. It is harmless only because no row has both mechanisms.

**Theorem 8.2 (lam = 0, exact).** Assume P1-P5 with lam = 0, any d >= 0 and any C.
- (i) For every pair j, k, including j = k:

      Cov(r_j, r_k) = b_j b_k Sigma_jk / (1 - a_j a_k - kappa_j kappa_k Sigma_jk)

  The denominator is >= 1 - (1 - delta_j)(1 - delta_k) > 0. So, when kappa_j, kappa_k > 0 (equivalently
  b_j b_k > 0), sign Cov(r_j, r_k) = sign Sigma_jk. When kappa_j kappa_k = 0, Cov(r_j, r_k) = 0.
- (ii) If M = 2, then G = -h_12 Cov(r_1, r_2) = -h_12 b_1 b_2 Sigma_12 / (1 - a_1 a_2 - kappa_1 kappa_2 Sigma_12),
  where h_12 = sum_a p_a C_a1 C_a2.
  - G > 0 if and only if h_12 > 0, b_1 b_2 > 0 and Sigma_12 < 0.
  - G = 0 if and only if h_12 b_1 b_2 Sigma_12 = 0.
- (iii) If M = 2 and the columns are oppositely monotone, then Sigma_12 <= 0 (Lemma 3.2 with one variable, applied to
  C_{a1} and -C_{a2}), so G >= 0. This is the design's S-X2, at every rate.
- (iv) two_drug(rho) with p interior, kappa_1, kappa_2 > 0 and rho in (0, 1):
  - h_12 = rho and Sigma_12 = -(1 - rho)^2 p_1 p_2.
  - So G = rho b_1 b_2 (1 - rho)^2 p_1 p_2 / (1 - a_1 a_2 + kappa_1 kappa_2 (1 - rho)^2 p_1 p_2) > 0.
  - G is 0 at rho = 0 (one-hot) and at rho = 1 (identical rows, so no variation).

*Proof.*
1. The recursion for e. Exactly, e_{t+1,j} = (a_j - kappa_j xi_{t,j}) e_{t,j} + b_j xi_{t,j}, using a_j r*_j +
   kappa_j cbar_j = r*_j.
2. At lam = 0, pi_t = X_{t-d}. So xi_t is independent of e_t (D3), has mean 0 and covariance Sigma. Also E e = 0, by
   Theorem 5.1.
3. Multiply the j and k recursions, take expectations, and use stationarity:
   m_jk = (a_j a_k + kappa_j kappa_k Sigma_jk) m_jk + b_j b_k Sigma_jk.
4. a_j a_k + kappa_j kappa_k Sigma_jk = E[alpha_j alpha_k], where alpha_j = 1 - delta_j - kappa_j X_j is the slope of
   f_j and lies in [0, 1 - delta_j]. That gives the bound on the denominator; solve for m_jk.
5. (ii): F_a(r) = C_a1 r_1 + C_a2 r_2 - C_a1 C_a2 r_1 r_2. With E r = r*, E F_a(r) - F_a(r*) = -C_a1 C_a2 Cov(r_1, r_2).
   QED.

**Corollary 8.3 (small memory).**
- G is continuous in lam on [0, 1). On [0, lam_max], with lam_max < 1, pi_t and r_t^(n) are continuous in lam for every
  realisation, and r_t^(n) -> r_t uniformly in lam at rate (1 - delta)^n. Bounded convergence then gives continuity.
- So in case (iv) there is a lam_0 > 0 with G > 0 for every lam in [0, lam_0). Case (iv) is two_drug(rho), rho in
  (0, 1), whose columns are oppositely monotone. In that case, drawing one drug per quarter iid from the mix raises
  long-run failure above that of applying the mix, at small enough memory.
- The same argument covers any M = 2 instance with h_12 > 0, kappa_1 kappa_2 > 0 and Sigma_12 < 0.
- It does not extend to cross-resistance in general. Take the comonotone rows (1, 0.6) and (0.3, 0.2) with p interior.
  Then Sigma_12 > 0 and h_12 > 0, so Theorem 8.2 (ii) gives G < 0 at lam = 0. Theorem 6.2 gives G <= 0 at every lam
  for 6.3's example.
- lam_0 is not computed here. The second-order root of section 9 approximates it, with no remainder bound.

**Proposition 8.4 (lam = 0, any M: exact moment closure).** Assume P1-P5 with lam = 0.
- For every set T of mechanisms, m_T = E prod_{j in T} e_j satisfies

      m_T (1 - c(T, T)) = sum_{U strictly inside T} c(T, U) m_U,    m_{empty} = 1,
      c(T, U) = E_{a ~ p}[ prod_{j in U} (a_j - kappa_j xi_j) prod_{j in T \ U} b_j xi_j ],    xi = C_{a.} - cbar,

  with 1 - c(T, T) >= 1 - prod_{j in T} (1 - delta_j) > 0.
- Since F_a is multilinear,
  G = sum_a p_a [prod_j s_aj - sum_T prod_{j not in T} s_aj prod_{j in T} (-C_aj) m_T]
  is an exact finite expression. In particular m_{j} = 0, and m_{jk} is given by Theorem 8.2 (i).

*Proof.* As in Theorem 8.2, applied to products over T, using that the fresh xi is independent of e. QED.

**8.5 M >= 3: "oppositely monotone" is not a pairwise notion.**
- Under one total order, three non-constant columns cannot be pairwise oppositely monotone. If j is nondecreasing and k
  and l are both nonincreasing, then k and l are comonotone.
- Pairs that are opposite under different orders admit no common coding of the draws, so Lemma 3.2 does not apply to the
  triple.
- The replacement is negative association (Joag-Dev and Proschan 1983). X_1..X_n are NA if Cov(f(X_A), g(X_B)) <= 0
  for disjoint index sets A and B and f, g both nondecreasing.
- What it gives is Proposition 8.6.

**Proposition 8.6 (an NA condition; lam = 0; any M).**
- The condition: on supp(p), each column j equals its minimum c_j except on a set B_j of drugs, and the sets B_j are
  pairwise disjoint. That is, each drug in supp(p) lies above its column's minimum in at most one mechanism.
- Conclusions:
  - (i) For every lam, r_1..r_M are NA. In particular Cov(r_j, r_k) <= 0 for j != k.
  - (ii) At lam = 0, G >= 0.
- Examples: two_drug(rho), and ToyConfig.paired(rho), which is a uniform background rho plus each drug's own mechanism.
- For M = 2 the condition implies opposite monotonicity, so (ii) extends Theorem 8.2 (iii)'s sign to M >= 3 at lam = 0.
- Strictness for M >= 3 is not proved.

*Proof.*
1. Let Z_{s,b} = 1{a_s = b} for b in supp(p).
2. For fixed s, the vector (Z_{s,b})_b is NA.
   - At most one coordinate is 1, so a nondecreasing f satisfies f(Z_A) = f(0) + sum_{b in A} (f(e_b) - f(0)) Z_b, with
     nonnegative coefficients. The same holds for g.
   - Cov(Z_b, Z_b') = -p_b p_b' for b != b'. So Cov(f(Z_A), g(Z_B)) <= 0.
3. The vectors for different s are independent, and a union of independent NA families is NA. Condition on one family:
   the conditional covariance is <= 0 by the NA of the other, and the conditional expectations are nondecreasing
   functions of disjoint coordinate sets of the conditioning family. This is Joag-Dev and Proschan's union property; the
   argument is this two-line conditioning.
4. Write X_{s,j} = c_j + max_{b in B_j} (C_bj - c_j) Z_{s,b}. It is nondecreasing in block j = {(s, b) : b in B_j}, and
   it stays in [0, cmax_j] on the whole cube. By Lemma 3.1, r_j is a nondecreasing function of block j. The blocks are
   disjoint.
5. Countably many coordinates are handled as in Lemma 3.2: condition on all coordinates with s >= -n. The coordinates
   integrated out belong to earlier quarters, so they are independent. This gives (i).
6. (ii): fix drug a. g_j = 1 - C_aj r_j >= 0 is nonincreasing in block j, and G' = prod_{j >= 2} g_j is nonnegative and
   nonincreasing in the union of the other blocks.
   - Cov(g_1, G') = Cov(-g_1, -G') <= 0.
   - By induction, E prod_j g_j <= prod_j E g_j, which equals prod_j s_aj at lam = 0 by Theorem 5.1.
   - So every bracket of G is >= 0. QED.

## 9. Second order (item 6)

**9.1 Construction of G2.** Three approximations define G2. The definitions are those of the design's section 4.
- (A1) Linearise e: e^(1)_{t+1} = a e^(1)_t + b eta_t, which drops the bilinear term -kappa eta_t e_t. So
  e^(1)_t = sum_{k >= 1} a^{k-1} b eta_{t-k}. eta is a stationary AR(1) with Cov(eta_t, eta_{t-k}) = lam^{|k|} V and
  V = ((1 - lam)/(1 + lam)) Sigma.
- (A2) Truncate the multilinear expansion of F_a about r* at second order.
- (A3) Drop E e_j E e_k.

This gives:

    E e_j = -(kappa_j/(1 - a_j)) Cov(eta_j, e_j)                              (Theorem 4.1, exact)
          ~ -kappa_j b_j V_jj L_j =: -eps_j,      L_j = lam / ((1 - a_j)(1 - a_j lam))
    Cov(e_j, e_k) ~ b_j b_k V_jk S_jk =: covx_jk, S_jk = sum_{m,n >= 0} a_j^m a_k^n lam^{|m-n|}
                                                     = (1 - a_j a_k lam^2) / ((1 - a_j a_k)(1 - a_j lam)(1 - a_k lam))
    sum_a p_a (E F_a(r) - F_a(r*)) = sum_j g_j E e_j - sum_{j<k} h_jk E[e_j e_k] + (third and higher joint moments)
    G2 := J + X,   J = -sum_j g_j eps_j,   X = -sum_{j<k} h_jk covx_jk

Here g_j = sum_a p_a C_aj prod_{l != j} s_al and h_jk = sum_a p_a C_aj C_ak prod_{l != j,k} s_al.

- J <= 0 always. X > 0 needs a pair with h_jk > 0 (some drug in supp(p) has both mechanisms in its support) and
  Sigma_jk < 0.
- For one-hot C with class-proportional masses and equal scalar rates, X = 0 and g_j = q_j. G2 then equals
  second_order_gap (experiments/sampling_vs_mixing.py, lines 74-79) term by term: eps_j = kappa b_j V_jj lam /
  ((kappa q_j + delta)(1 - a_j lam)), with V_jj = q_j (1 - q_j)(1 - lam)/(1 + lam).

**9.2 The small parameter.**
- Set kappa_j = eps k_j and delta_j = eps d_j. Hold C, p, lam and the integer delay fixed, with eps in (0, eps_0] and
  eps_0 max_j (k_j cmax_j + d_j) <= 1, so that P2 holds.
- Then r*, s_aj, g_j and h_jk do not depend on eps.
- 1 - a_j = eps c_j, where c_j = d_j + k_j cbar_j, and b_j = eps k_j (1 - r*_j).
- Resistance relaxes over 1/(eps c_j) quarters, while the pressure's correlation time 1/(1 - lam) stays fixed.
  Heuristically, e is then of order eps^(1/2) and the gap of order eps. That is a sketch, with the same status as
  9.3 (ii).

**Proposition 9.3 (orders).**
- **(i) Proved; algebra.** G2 = eps gamma + O(eps^2), with

      gamma = -(lam/(1 + lam)) sum_j g_j k_j^2 (1 - r*_j) Sigma_jj / c_j - sum_{j<k} h_jk k_j k_k (1 - r*_j)(1 - r*_k) Sigma_jk / (c_j + c_k)

  - The cross term's leading coefficient does not depend on lam. The pressure's spectral density at zero frequency is
    Sigma for every lam.
  - So, in G2 at leading order, memory moves only the Jensen term.
  - (i) is a statement about G2 alone. Reading second_order_gap as the leading term of the one-hot gap G needs
    G = G2 + O(eps^2). That is the sketch (ii), so the reading is sketched, not proved.
- **(ii) Sketch.** G = G2 + O(eps^2) as eps -> 0, pointwise in lam in [0, 1).
  - Write e = sum_n e^(n), where e^(n) is the n-th iterate of the bilinear term. Its coefficient is b kappa^{n-1},
    which is O(eps^n), times an n-fold geometric sum over lags of range 1/eps.
  - Pair or cluster the pressure indices in Cov(eta, e^(n)) and in the third and fourth joint moments of e. Each cluster
    has O(1) extent and at least two members, and each free cluster contributes one factor 1/eps. This gives
    Cov(eta_j, e_j) = Cov(eta_j, e^(1)_j) + O(eps^2), E[e_j e_k] = covx_jk + O(eps^2), and higher joint moments
    O(eps^2).
  - The count is not written out in full, and no constant is given. So the second-order form is asymptotic only. At
    fixed rates nothing here bounds G - G2.
  - The O(eps^2) is not claimed to be uniform in lam: it is not uniform as lam -> 1, nor where G2 is itself small
    (near lam = 0 for one-hot C, or near a sign change of G2).
- **(iii) Proved.** At lam = 0 and M = 2 the remainder is explicit. Since J = 0, V = Sigma and S_12 = 1/(1 - a_1 a_2),
  Theorem 8.2 gives

      G - G2 = -h_12 b_1 b_2 kappa_1 kappa_2 Sigma_12^2 / ((1 - a_1 a_2)(1 - a_1 a_2 - kappa_1 kappa_2 Sigma_12)) <= 0

  This is O(eps^2), with a numerator of O(eps^4) and a denominator of O(eps^2). So at lam = 0 and M = 2, G2 overstates
  G, and both have the sign of -h_12 Sigma_12.

**Proposition 9.4 (memory bound on the second-order term).** Assume P1-P3.
- If lam >= 1/(2 + min_j a_j), then G2 <= 0. Equivalently, G2 > 0 implies lam < 1/(2 + min_j a_j).
- The minimum may be restricted to mechanisms j with V_jj > 0 that lie in the support of some drug in supp(p).
- G2 < 0 if lam > 1/(2 + min_j a_j) and some drug a in supp(p) has C_aj > 0, kappa_j > 0 and V_jj > 0.

*Proof.*
1. Rewrite G2 drug by drug. Let P_a = prod_l s_al > 0 and y_j = C_aj b_j / s_aj for a fixed drug a. Then
   G2 = -sum_a p_a P_a beta_a, where beta_a = sum_j y_j kappa_j V_jj L_j + sum_{j<k} y_j y_k V_jk S_jk.
2. (a) 0 <= y_j <= C_aj kappa_j <= kappa_j, since (1 - r*_j)/(1 - C_aj r*_j) <= 1 when C_aj <= 1.
3. (b) S = [S_jk] = Phi^T Lambda Phi is positive semidefinite.
   - Lambda_mn = lam^{|m-n|} is the autocorrelation of a stationary AR(1), so it is positive semidefinite.
   - Phi_mj = a_j^m, and the series converges because a_j is in [0, 1).
   - V is positive semidefinite, since it is a nonnegative multiple of Sigma.
   - By the Schur product theorem, V o S (entrywise product) is positive semidefinite.
   - Hence sum_{j<k} y_j y_k V_jk S_jk = 1/2 (y^T (V o S) y - sum_j y_j^2 V_jj S_jj) >= -1/2 sum_j y_j^2 V_jj S_jj.
4. (c) By (a), beta_a >= sum_j y_j V_jj (kappa_j L_j - y_j S_jj / 2) >= sum_j y_j kappa_j V_jj (L_j - S_jj / 2).
5. (d) S_jj = (1 + a_j lam)/((1 - a_j^2)(1 - a_j lam)), so

       2 L_j - S_jj = (lam (2 + a_j) - 1) / ((1 - a_j^2)(1 - a_j lam))

   This is >= 0 if and only if lam >= 1/(2 + a_j).
6. So lam >= 1/(2 + min_j a_j) makes every beta_a >= 0, and G2 <= 0. Strictness follows from (c)-(d). QED.

**9.5 What the bound is, and what it is not.**
- **It is a statement about G2 only.** Nothing here bounds G - G2 at fixed rates. Proposition 9.3 (ii) is a sketch and
  asymptotic, so the bound implies nothing about the exact gap in any given cell. It has no remainder bound.
- **In the eps -> 0 limit.** Combined with 9.3 (ii) and the strict form of 9.4, it would give G < 0 for every fixed
  lam > 1/3 and all small enough eps. That is a sketch, conditional on 9.3 (ii). The threshold tends to 1/3 because
  a_j -> 1.
- **Its range.** Since a_j lies in [0, 1), 1/(2 + min a) lies in (1/3, 1/2]. It equals 1/2 only if some a_j = 0, that
  is delta_j + kappa_j cbar_j = 1.
- **Where it is tight.** The proof relaxes twice:
  - y_j <= kappa_j, which is tight only if C_aj = 1 for every mechanism of the drug carrying the cross term;
  - y^T (V o S) y >= 0, which is tight only if y lies in the kernel of V o S. That needs perfectly anticorrelated columns.
  - Where the sign change of G2 reaches the bound in general: not proved.
- **On two_drug(rho)** at p = (1/2, 1/2) with equal rates (proved; algebra):
  - g_1 = g_2 = g, Sigma_11 = Sigma_22 = -Sigma_12 = (1 - rho)^2 / 4, h_12 = rho and S_12 = S_11.
  - So G2 = V_11 b (rho b S_11 - 2 g kappa L).
  - Its sign change is lam_c = rho (1 - r*) / (1 + rho - 2 rho r* + a (1 - rho r*)).
  - lam_c < 1/(2 + a) for every rho < 1, and lam_c -> 1/(2 + a) only as rho -> 1. There Sigma_12 -> 0 and the effect
    vanishes.
  - The supremum 1/2 also needs a -> 0.
  - So on this family the bound is approached only where the effect vanishes, as the review said (decisions/2026-11-29.md,
    21:50).
- **It is not a phase boundary of the model.** The sign change of the exact gap in lam is not characterised: not proved.

## 10. Open loop over a finite horizon (the 40-quarter objective)

**Proposition 10.1.** Both executions start from the same deterministic state (r_0, mu_0, pending_0), for example
MeanFieldModel.initial_state as in episodic(). The draws are independent, with a_t ~ p_t; p_t may vary in t, and the
mixed execution applies p_t. Then for every t >= 0 and every m:
- (i) E pi_t = pi^mix_t, because the occupancy recursion is affine in the shares and E e_{a_t} = p_t.
- (ii) D_{t,m} = E r_{t,m} - r^mix_{t,m} satisfies D_0 = 0 and
  D_{t+1} = (1 - delta_m - kappa_m pi^mix_{t,m}) D_t - kappa_m Cov(pi_{t,m}, r_{t,m}). So D_t <= 0 for all t.
- (iii) Suppose that, for every t, every drug a in supp(p_t) and every draw time s, the columns in S_a are comonotone over
  supp(p_s). The order is indexed by the draw time s and may also depend on a. Then
  sum_a p_{t,a} (E F_a(r_t) - F_a(r^mix_t)) <= 0 in every quarter. So the 40-quarter conditional gap of episodic() under
  the stationary policy is <= 0.
- (iv) At lam = 0:
  - with single-support rows, D_t = 0 and the per-quarter gap is 0;
  - with M = 2, the per-quarter gap is -sum_a p_{t,a} C_a1 C_a2 Cov(r_{t,1}, r_{t,2}), which is >= 0 for oppositely
    monotone columns.

*Proof.*
- (ii): subtract the mixed recursion from the expected sampled one. Cov >= 0 by Lemmas 3.1-3.2: the draws are finitely
  many independent inputs, and the initial state is deterministic. The coefficient is >= 0 by P2. Induct on t.
- (iii): as in Theorem 6.2, with r^mix_t in place of r*. For drug a, U_s is the rank of a_s under the order for (a, s)
  on supp(p_s). The U_s are independent, though not identically distributed, and C_{a_s, j} is nondecreasing in U_s for
  every j in S_a. So Lemmas 3.1-3.3 apply.
- (iv): pi_t is deterministic for t < d, because nothing is popped from the empty queue. After that it is row a_{t-d},
  independent of r_t. So the covariance is 0 and D_t = 0; then argue as in Theorems 7.1 and 8.2. QED.

Under open-loop draws the signs survive the episodic objective.

What does not survive:
- Theorem 4.1 in its stationary form;
- the stationary closed forms of Theorem 8.2 and Proposition 8.4;
- G2;
- any magnitude. The episodic gap is a transient from ToyConfig's start (r0, uniform mu0, no pending), and
  second_order_gap does not predict it.

## 11. Scope (item 7)

Everything above holds under P1-P6 only.

- **Open loop (P4) and closed-loop policies.** Under a policy a_t ~ q(r_t, mu_t):
  - (a) a_t depends on r_t, so the conditional and raw estimators differ.
  - (b) The mixed comparator follows another state path, so E pi_t != pi^mix_t. Theorem 4.1 and Proposition 10.1 lose
    their comparison point.
  - (c) r_t is no longer a monotone function of independent inputs. A use-when-low feedback makes pressure on m high when
    r_m is low, so Cov(pi_m, r_m) can be negative.
  - Every step from Lemma 3.1 on fails. Nothing is proved for closed loop here.
  - The dev diagnostic's closed-loop part was read as a different mechanism (decisions/2026-11-29.md, about 18:45). No
    number from it is used.
- **The iid premise.**
  - Independent but non-identical open-loop draws keep Lemmas 3.1-3.3 and Proposition 10.1.
  - Dependent open-loop schedules, such as cycling or Markov switching, break Harris's independence premise. Whether
    positively associated schedule inputs would rescue it: not proved.
- **Long-run stationary objective (P5).** These are stationary statements: Theorem 4.1, the lower bound of Theorem 5.1,
  the closed forms of section 8 and all of section 9.
  - Section 10 carries the signs to the 40-quarter objective under open loop.
  - Section 10 gives no magnitude for that objective.
- **C >= 0, no collateral sensitivity (P1).**
  - A negative C_aj makes pressure decrease in a draw's coordinate. The common monotone coding then fails, pressure can
    turn negative, r can leave [0, 1], and a factor 1 - C_aj r_j > 1 can make F negative.
  - coupling.py rejects such a C. Representing collateral sensitivity is an ocmdp/core change, which is the owner's.
  - A measured matrix used as C also assumes selection is proportional to protection
    (inbox/2026-11-30-claim-s-improvement-lit.md).
  - C <= 1 is used in Proposition 9.4 (a) and for nonnegative factors.
- **The product failure law (P6).**
  - Theorem 6.2, Theorem 8.2 (ii), Proposition 8.6 and the cross term of section 9 all use the product form.
  - Under a failure law linear in r, the cross terms vanish, and Theorem 5.1 alone gives G <= 0 for every C.
- **Hyperbolic saturation (P6).**
  - These are specific to acquisition kappa pi (1 - r) with linear reversion delta r: the form of Theorem 4.1, the fixed
    point r* = kappa x/(kappa x + delta), the constants a_j, b_j, L_j and S_jk, and the bound 1/(2 + min a).
  - With a transmission-type term proportional to r (1 - r), monotonicity in r can fail, and the identity changes.
- **Delay.** Under the code's order, the stationary law of r and G need no delay premise (Remark 2.3). Episodic
  transients and the variance of finite-window estimators can depend on d.
- **Within-quarter mixing (sketch).** Suppose a quarter's share is the empirical distribution of n iid draws.
  - The pressure input is then the mean of n iid rows, which is still coordinatewise nondecreasing in independent inputs.
  - Lemma 3.1, Theorems 5.1 and 6.2 and Lemma 8.1 carry over.
  - Sigma becomes Sigma/n in Theorem 8.2's second-moment formulas, (i) and hence (ii), and nowhere else. Those formulas
    use only the mean and covariance of the newest pressure input.
  - Proposition 8.4 under n draws is a sketch. Its coefficients c(T, U) then involve higher moments of a mean of n rows,
    which Sigma/n alone does not determine.
  - One drug per quarter is the case n = 1.

## 12. Numerical sanity checks (scratch, not results)

- **Where.** Scripts in /private/tmp/claude-501/-Users-diyap-Occupancy-Coupled-Markov-Decision-Processes/70bcbfa6-fb0f-4b49-bc5a-122c30b66fc5/scratchpad/proof_note/:
  theory.py, check_formulas.py and check_mc.py.
- **How.**
  - Seeds: dev only. Monte Carlo used policy_rng(seed) for seeds 0-99. Random instances used
    SeedSequence(seed, spawn_key) with seed in 0-99.
  - One process and one thread.
  - About 4 CPU-minutes, including one aborted run.
- **What was looked at.** The scratch checks had no pass rules fixed beforehand. What follows describes what was
  computed. It is not agreement with the theory, and an interval that contains 0 is not agreement with anything. No
  number is quoted.
  - **Delay convention.** The pressure recovered from MeanFieldModel's own resistance path equals
    mu_t = lam mu_{t-1} + (1 - lam) d_{t-d} for d in {0, 1, 2}, to rounding. The delay-1 path equals the delay-0 path one
    quarter later.
  - **Theorem 4.1, Theorem 5.1.** The sample form of Theorem 4.1 holds to rounding. Sample covariances at lam > 0 lie
    above Theorem 5.1's lower bound.
  - **G2 and its implementations.**
    - G2 equals second_order_gap on one-hot instances.
    - It equals an earlier independent scratch implementation (claim_s_extension/theory_general.py) on random instances.
    - The drug-by-drug form of Proposition 9.4 equals G2.
  - **Proposition 9.4.** On random instances, no beta_a was negative and no G2 was positive at or above the bound.
  - **The two_drug root.** lam_c equals the bisected root of G2.
  - **Lambda = 0 closed forms.**
    - Proposition 8.4's closure equals Theorem 8.2's pair formula for M = 2.
    - (G - G2)/eps^2 settles to a constant as eps falls, at lam = 0.
  - **long_run Monte Carlo.** 100 dev seeds per cell, on cells not used in the 2026-11-29 scratch:
    - one-hot at lam = 0;
    - the per-drug comonotone example of 6.3, at lam = 0 and 0.6;
    - two_drug(0.4) with skewed p, at lam = 0;
    - a 3 x 2 matrix that is not oppositely monotone but has Sigma_12 < 0, at delay 2;
    - a 3 x 3 uniform-background matrix (the NA case), at lam = 0.
    - Wherever an exact lam = 0 value exists, the cell's interval contained it.
    - The 3 x 2 cell's interval also contained 0, so that cell distinguishes neither the exact value nor its sign from no
      effect.
  - **episodic() with the stationary policy.**
    - The one-hot cell (lam 0.6) and the two_drug cell (lam 0) had intervals excluding 0, on the side Proposition 10.1
      states.
    - The comonotone cell's interval contained 0, so it does not bear on the sign.

## 13. Known results used (not contributions)

All are cited from memory; none was opened in this pass. inbox/2026-11-30-claim-s-improvement-lit.md lists Joag-Dev and
Proschan 1983 as unopened, so its statements should be checked against the paper before any draft cites it. Every
property used from it is proved here directly (Proposition 8.6, steps 2-3).
- Harris, T. E. (1960). A lower bound for the critical probability in a certain percolation process. Proc. Cambridge
  Philos. Soc. 56, 13-20. Increasing events on product measure are positively correlated.
- Fortuin, Kasteleyn and Ginibre (1971). Correlation inequalities on some partially ordered sets. Comm. Math. Phys. 22,
  89-103.
- Esary, Proschan and Walkup (1967). Association of random variables, with applications. Ann. Math. Statist. 38,
  1466-1474. Independent variables are associated; nondecreasing functions of associated variables are associated; the
  product inequality.
- Joag-Dev and Proschan (1983). Negative association of random variables, with applications. Ann. Statist. 11, 286-295.
- Diaconis and Freedman (1999). Iterated random functions. SIAM Rev. 41, 45-76.
- Other standard tools:
  - Birkhoff's ergodic theorem and the ergodicity of Bernoulli shifts;
  - Levy's upward martingale theorem;
  - Chebyshev's sum inequality;
  - the Schur product theorem.

## 14. What is new relative to the two inbox files

Relative to inbox/2026-11-29-claim-s-cross-resistance-lit.md and inbox/2026-11-30-claim-s-improvement-lit.md. Both are
unpromoted, so "new" means "not found among the sources opened". Still unopened, per those files:
- Joag-Dev and Proschan 1983;
- Karlin and Lieberman 1974, and Gillespie;
- Loginov 2008;
- Imamovic and Sommer 2013;
- Markov-jump first-moment theory.

1. **The object.** Both 2010 MBE papers define random allocation to be the constant mix, as quoted in the 2026-11-30
   inbox file: Definition 2.1 of the first, and section 2.1 of the second.
   - So the gap between a random draw and its mean is zero there by assumption.
   - Theorem B.1 of the second paper is the deterministic averaging limit: fast cycling converges to the mix.
   - Beardmore, Pena-Miller, Gori and Iredell 2017 (Mol Biol Evol) model mixing as a stochastically fluctuating strategy
     with constant bias. That is the closest framing of the random draw among the opened sources. Per the 2026-11-29
     inbox file, its analysed toy model has no cross-resistance, no product failure readout and no sign result of this
     kind.
   - The gap studied here is the error of identifying the draw with its mean, under iid per-quarter draws with memory and
     delay. No opened source computes it or gives its sign.
2. **Exact per-mechanism statements.**
   - The exact stationary identity (Theorem 4.1) for the saturating kernel.
   - The strict per-mechanism shift with an explicit lower bound (Theorem 5.1).
   - The shift's sign is the same (<= 0) at every lam. Memory decides only whether it is exactly 0 (lam = 0) or strictly
     negative (lam in (0, 1), under the stated conditions). Nothing here says that memory sets the sign of G.
   - Both statements are elementary, but neither is in the opened sources.
3. **The comonotone sign theorem (Theorem 6.2), at every order.**
   - It is stated under a per-drug condition rather than global comonotonicity, with its strictness condition.
   - Section 6.4 explains why the pairwise route fails for M >= 3.
   - As the inbox file says, the inequality is Harris and association, not new. The application and the condition are
     what is added.
4. **Exact lam = 0 results: at lam = 0, structure sets the sign.**
   - Zero for single-support rows (Theorem 7.1).
   - The closed-form pair covariance for any C, and the exact M = 2 gap, with sign = sign(-h_12 Sigma_12) when
     kappa_1, kappa_2 > 0 (Theorem 8.2).
   - G >= 0 under the NA condition for M >= 3 (Proposition 8.6). Strictness there is not proved.
   - The exact moment closure for any M (Proposition 8.4).
   - At lam = 0 and M = 2, these make exact the 2026-11-30 inbox file's second-order reading that harm needs
     Sigma_jk < 0 on pairs that share a drug's support.
5. **What is proved about the sign, and what is not.** Proved:
   - at lam = 0, the sign is set by structure (item 4);
   - per-drug comonotone structure fixes the sign at every lam: G <= 0, strictly under the stated conditions, which
     include one-hot C on (0, 1) (Theorem 6.2, Corollary 5.2);
   - for two_drug(rho), rho in (0, 1), G > 0 on some [0, lam_0), by continuity from lam = 0 (Corollary 8.3).

   Not proved:
   - any change of sign of the exact gap as lam varies;
   - any exact-gap threshold in lam.

   So "memory sets the sign" is not established. Proposition 9.4 is a property of the second-order term G2 only, and it
   is not offered as a contribution.
6. **The finite-horizon, open-loop carry-over (Proposition 10.1).**

Not new:
- the association tools (Harris, FKG, Esary-Proschan-Walkup, Joag-Dev-Proschan);
- the linear-noise expansion technique;
- the observation that a stochastic policy and its mean execution differ in return. inbox/2026-11-29-claim-s-rl-novelty.md,
  a third unpromoted file, records Montenegro, Mussi, Metelli and Papini (ICML 2024) as the closest RL statement of that.

### 14.1 Known tools and literatures

These are cited from knowledge and are unverified: none was opened in this pass, and the bibliographic details need
checking before any draft uses them. The 2026-11-29 inbox file records that the Ripa and Lundberg record abstract was
opened and that Ruokolainen et al. was located but not opened.
- **Random-coefficient AR(1) and perpetuities.** The resistance recursion r_{t+1} = alpha_t r_t + kappa pi_t, with
  random slope alpha_t in [0, 1 - delta], is of this type.
  - Kesten (1973), Random difference equations and renewal theory for products of random matrices, Acta Math. 131.
  - Vervaat (1979), On a stochastic difference equation and a representation of non-negative infinitely divisible
    random variables, Adv. Appl. Probab. 11.
  - Nicholls and Quinn (1982), Random Coefficient Autoregressive Models: An Introduction, Lecture Notes in Statistics 11.
- **The stationary law** of Y_{n+1} = A_n Y_n + B_n with stationary coefficients, which covers Lemmas 2.1-2.2 in greater
  generality.
  - Brandt (1986), Adv. Appl. Probab. 18.
  - Bougerol and Picard (1992), Strict stationarity of generalized autoregressive processes, Ann. Probab. 20.
- **Association.** Esary, Proschan and Walkup (1967), Ann. Math. Statist. 38. Already used in Lemmas 3.2-3.3.
- **Memory dependence of the Jensen term.** The discrete Ito-Stratonovich (Wong-Zakai) split for coloured multiplicative
  noise.
  - Kupferman, Pavliotis and Stuart (2004), Ito versus Stratonovich white-noise limits for systems with inertia and
    colored multiplicative noise, Phys. Rev. E 70.
  - Reading, not proved: the factor lam/(1 + lam) in 9.3 (i), with its zero at lam = 0, is a correction of that kind.
- **Colour reversal in ecology.** The sign or size of a fluctuation effect changes with noise colour.
  - Ripa and Lundberg (1996), Noise colour and the risk of population extinctions, Proc. R. Soc. B 263.
  - Ruokolainen, Linden, Kaitala and Fowler (2009), Trends Ecol. Evol. 24.
  - Kitahara, Horsthemke, Lefever and Inaba (1980), Prog. Theor. Phys. 64, from the 2026-11-29 inbox file: noise
    correlation time reshapes the steady state of a single-variable saturating model, with no product readout.

### 14.2 May be stated

Subject to the theory-checker and the adversarial reviewer passing this note, and to the owner's decision. The wording
of each item is fixed; the source line under each item says where it is proved.
- **Proposition (i):** E r_m = r*_m - kappa_m Cov(pi_m, r_m)/(delta_m + kappa_m cbar_m), with Cov >= lam(1-lam)^2 kappa_m
  delta_m Var_p(C_.m), strict under the stated conditions.
  - Source: Theorem 4.1 and Theorem 5.1. Strictness, E r_m < r*_m, needs lam in (0, 1), kappa_m > 0 and column m not
    constant on supp(p).
- **Proposition (ii):** under per-drug comonotone columns, G <= 0 for all lam, strict under the stated conditions, and
  G = 0 at lam = 0 for single-support rows.
  - Source: Theorem 6.2 and Theorem 7.1. Strictness needs lam in (0, 1) and some mechanism j with kappa_j > 0 and
    column j not constant on supp(p).
- **Corollary:** the exact lam = 0, M = 2 formula; G > 0 for two_drug(rho); positivity on some [0, lam_0).
  - Source: Theorem 8.2 (ii) and (iv), and Corollary 8.3. It requires rho in (0, 1), p interior and
    kappa_1, kappa_2 > 0. lam_0 is not computed.

### 14.3 Must not be stated

- the claim struck from Corollary 8.3 in its general form: "with cross-resistance, drawing one drug per quarter raises
  long-run failure". It holds for case (iv) and M = 2 instances with Sigma_12 < 0 only, and it fails for comonotone
  cross-resistance;
- any threshold in lam for the exact gap, including lam < 1/(2 + min_j a_j) read as a property of G;
- G2 or second_order_gap as the leading term of G, stated as a proved fact;
- "memory sets the sign";
- strict positivity for M >= 3;
- any magnitude over 40 quarters;
- anything about closed-loop policies, learned agents or Claim B;
- anything about measured cross-resistance matrices;
- "new inequality", "first" or "verified";
- a fixed sign for general C.
