# Stage 3: predictions for the six candidate settings of 2026-11-28

Deliverable: `derivation/stage3-candidates/predictions.json`. It has:

- `"contrast": "planned_once_minus_greedy"` and `"sign_beyond_crossing": 1`;
- 120 lines: 6 settings x delays {0, 1, 2, 4, 8} x lams {0, 0.5, 0.8, 0.95}, horizon 40;
- no `directions` key: the settings file asks for none, and the brief named only the three keys above.

The settings are those of `experiments/claim_a_candidate_settings_2026-11-28.json` as revised on the
same day: (kappa, delta) = (0.3, 0.05), (0.4, 0.05), (0.2, 0.02), (0.2, 0.025), (0.2, 0.1),
(0.4, 0.025), all at horizon 40, on the sigma grid {0, 0.025, 0.05, 0.1, 0.2, 0.4, 0.8}. The base
(0.1, 0.05, 40) is listed in the file for calibration only and is computed but not written.

No numbers were measured. I have never seen a measured map. Everything below comes from the same
reduced model, the same exact noise-free optimisation and the same Gaussian moment closure as stage 2,
applied at the new rates, on the new grid. No random draw is used anywhere.

Scripts (numpy only, self-contained, run with `python -I`):

- `stage3_compute.py settings.json out.json [i ...]` computes setting i of the file (0 = base, 1..6 =
  candidates), writes the per-line records and logs progress. The seven runs are in `parts/results_*.json`
  and `parts/log_*.txt`; `stage3_results.json` and `stage3_log.txt` are their concatenation.
- `stage3_predict.py results.json settings.json predictions.json` applies the scorer's own crossing rule
  (code copied from `score_phase_predictions.crossing`), writes `predictions.json`, `stage3_table.json`
  (every contrast value, crossing, placement, sensitivity and confidence) and prints the tables below
  (`stage3_predict_out.txt`).
- `parts/aux_k02_d005_settings.json`, `parts/results_aux_k02_d005.json`, `parts/log_aux_k02_d005.txt`: an
  auxiliary run at (0.2, 0.05, 40), the first held-out setting, on the new grid. It is used only in
  section 7 to separate the delta effect from the kappa doubling that every delta candidate also carries.
  It is not in `predictions.json`.

## 1. What changed from stage 2

**In the model: nothing.** `stage3_compute.py` is `stage2_compute.py` with the horizon `H`, a module
constant of 40 in stage 2, passed as an argument of every function. I checked this before computing
anything new: at the base setting and at both stage-2 held-out settings, on four lines, the planner value,
the best rotation, the noise-free greedy value and the closure at sigma 0.05, 0.2 and 0.4 agree with
`stage2_results.json` to a worst absolute difference of 0.0, that is bit for bit. The horizon argument
was added because the settings file as first exported listed horizon 20 and horizon 80 candidates. The
revised file dropped them; the outputs computed for them were deleted and nothing of theirs remains in
this directory. Every line below has horizon 40, so the argument is always 40.

**In what is evaluated:**

- The closure is evaluated at sigma in {0.025, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.6, 0.8}: the grid's
  positive sigmas plus three midpoints for the fine-grid root. Stage 2 stopped at 0.4. The no-fold
  variant is also run at 0.8.
- The scorer's grid is now {0, 0.025, 0.05, 0.1, 0.2, 0.4, 0.8}, so its clamps are 0.025 and 0.8, not
  0.1 and 0.4. A crossing between 0.025 and 0.1 is a number, and a line that has not crossed by 0.8 is
  placed at 0.8.
- `sign_at_max_sigma` is now the sign of C(0.8). In stage 2 it was the sign of C(0.4).
- The sensitivity and confidence rules are those of stage 2 (section 5), applied to the new placements.

## 2. How each setting enters

kappa and delta are the two rates of the mechanism update, in the real code and in the reduced model
alike: per quarter, r_j' = r_j + kappa * m_j * (1 - r_j) - delta * r_j, where m_j is the current
occupancy of the class that selects for mechanism j. They enter

1. the noise-free planner: `simulate` (the forward recursion), `gradient` (the adjoint, whose
   multipliers carry 1 - delta - kappa m), the rotation bank evaluation and the Adam polish;
2. the noise-free greedy rollout;
3. the closure: the mean step is the bilinear update with its exact covariance term kappa * Cov(m, r);
   the covariance step uses the Jacobian with entries 1 - delta - kappa m and kappa (1 - r), and the
   exact Gaussian quadratic corrections, which are proportional to kappa^2;
4. the shock, through the state the shock acts on, not directly: its variance is sigma^2 E[r(1 - r)]
   times the fold ratio, and does not contain kappa or delta.

Nothing is fitted. The start-state jitter (r0 = 0.05 + U(-0.04, 0.04) per mechanism, m0 = 0.25 + 0.5 b
with b ~ Beta(2, 2), 4 x 5 x 5 midpoint rule) does not depend on kappa or delta, so the same 100 starts
are used at every setting. The planner's noise-free optimum at the new rates is found by the same
search as in stage 2 (every class rotation of period 1..40 and phase, then 400 projected Adam steps on
the exact gradient from the best rotation and from the greedy schedule); the code's planner has the same
rotation bank plus more starts, so its noise-free regret differs from mine by under 1e-3, as argued in
stage 2. The expectation of the planned-once cost is still independent of sigma, exactly, for the
reason given in stage 2.

Two derived quantities make the direction of each change legible. Under a constant occupancy m on a
mechanism, resistance relaxes to r* = kappa m / (kappa m + delta) at rate kappa m + delta. For the
symmetric two-class instance, the share of a quarter's selection that the other class eventually gives
back is kappa / (2 delta + kappa): 1/2 at the base, 2/3 at (0.2, 0.05), 3/4 at (0.3, 0.05), 4/5 at
(0.4, 0.05) and (0.2, 0.025), 5/6 at (0.2, 0.02), 1/2 at (0.2, 0.1), 8/9 at (0.4, 0.025). These are
identities of the model, not fitted numbers.

## 3. Results

Column key, as in stage 2:

- **G0** = E F_greedy(0) - E F_plan, exact. **C(.)** = E F_plan - E F_greedy(sigma), from the closure,
  with C(0) = -G0.
- **pred** is the scorer-rule crossing on the grid; **placed** is pred clamped to [0.025, 0.8]; `null`
  with sign +1 is placed at 0.025 and `null` with sign -1 at 0.8.
- **range** is the placed crossing when the closure's noise gain g(sigma) = F_greedy(0) - F_greedy(sigma)
  is scaled by 0.6, 0.75, 1.25 and 1.5.
- **conf** is defined in section 5.

### kappa 0.1, delta 0.05, horizon 40 (base, calibration only, not in predictions.json)

| delay | lam | G0 | C(.025) | C(.05) | C(0.1) | C(0.2) | C(0.4) | C(0.8) | pred | placed | range x0.6/0.75/1.25/1.5 | conf |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 0 | 0.0000 | +0.0005 | +0.0027 | +0.0107 | +0.0340 | +0.0742 | +0.0921 | null | 0.025 | 0.025/0.025/0.025/0.025 | H |
| 0 | 0.5 | 0.0120 | -0.0090 | -0.0040 | +0.0082 | +0.0357 | +0.0787 | +0.0980 | 0.066 | 0.066 | 0.099/0.083/0.057/0.050 | L |
| 0 | 0.8 | 0.0273 | -0.0213 | -0.0133 | +0.0037 | +0.0377 | +0.0864 | +0.1084 | 0.089 | 0.089 | 0.143/0.116/0.073/0.062 | L |
| 0 | 0.95 | 0.0254 | -0.0166 | -0.0059 | +0.0163 | +0.0585 | +0.1150 | +0.1402 | 0.063 | 0.063 | 0.101/0.082/0.052/0.044 | L |
| 1 | 0 | 0.0068 | -0.0055 | -0.0028 | +0.0065 | +0.0318 | +0.0739 | +0.0931 | 0.065 | 0.065 | 0.089/0.077/0.058/0.053 | M |
| 1 | 0.5 | 0.0159 | -0.0143 | -0.0102 | +0.0019 | +0.0306 | +0.0754 | +0.0958 | 0.092 | 0.092 | 0.130/0.112/0.079/0.070 | M |
| 1 | 0.8 | 0.0270 | -0.0242 | -0.0173 | -0.0005 | +0.0344 | +0.0842 | +0.1069 | 0.101 | 0.101 | 0.153/0.127/0.085/0.075 | L |
| 1 | 0.95 | 0.0227 | -0.0170 | -0.0068 | +0.0153 | +0.0578 | +0.1147 | +0.1400 | 0.065 | 0.065 | 0.100/0.083/0.055/0.048 | L |
| 2 | 0 | 0.0109 | -0.0106 | -0.0084 | +0.0010 | +0.0274 | +0.0711 | +0.0914 | 0.095 | 0.095 | 0.124/0.110/0.083/0.075 | M |
| 2 | 0.5 | 0.0163 | -0.0159 | -0.0136 | -0.0025 | +0.0268 | +0.0727 | +0.0940 | 0.109 | 0.109 | 0.146/0.127/0.097/0.087 | M |
| 2 | 0.8 | 0.0253 | -0.0239 | -0.0193 | -0.0034 | +0.0318 | +0.0824 | +0.1056 | 0.110 | 0.110 | 0.158/0.134/0.095/0.084 | L |
| 2 | 0.95 | 0.0209 | -0.0170 | -0.0076 | +0.0143 | +0.0570 | +0.1141 | +0.1395 | 0.067 | 0.067 | 0.099/0.083/0.058/0.051 | L |
| 4 | 0 | 0.0152 | -0.0150 | -0.0146 | -0.0071 | +0.0205 | +0.0664 | +0.0883 | 0.126 | 0.126 | 0.162/0.144/0.115/0.107 | M |
| 4 | 0.5 | 0.0176 | -0.0170 | -0.0167 | -0.0087 | +0.0208 | +0.0684 | +0.0908 | 0.129 | 0.129 | 0.169/0.149/0.117/0.110 | M |
| 4 | 0.8 | 0.0241 | -0.0240 | -0.0228 | -0.0101 | +0.0249 | +0.0764 | +0.1003 | 0.129 | 0.129 | 0.175/0.152/0.115/0.106 | M |
| 4 | 0.95 | 0.0185 | -0.0165 | -0.0090 | +0.0119 | +0.0546 | +0.1121 | +0.1374 | 0.072 | 0.072 | 0.101/0.086/0.063/0.057 | M |
| 8 | 0 | 0.0221 | -0.0216 | -0.0218 | -0.0170 | +0.0113 | +0.0593 | +0.0823 | 0.160 | 0.160 | 0.214/0.186/0.144/0.134 | M |
| 8 | 0.5 | 0.0195 | -0.0185 | -0.0198 | -0.0154 | +0.0137 | +0.0626 | +0.0858 | 0.153 | 0.153 | 0.197/0.175/0.139/0.131 | M |
| 8 | 0.8 | 0.0148 | -0.0166 | -0.0169 | -0.0080 | +0.0262 | +0.0782 | +0.1019 | 0.123 | 0.123 | 0.152/0.138/0.115/0.109 | M |
| 8 | 0.95 | 0.0150 | -0.0139 | -0.0097 | +0.0080 | +0.0503 | +0.1080 | +0.1331 | 0.077 | 0.077 | 0.105/0.092/0.069/0.063 | M |

### kappa 0.3, delta 0.05, horizon 40

| delay | lam | G0 | C(.025) | C(.05) | C(0.1) | C(0.2) | C(0.4) | C(0.8) | pred | placed | range x0.6/0.75/1.25/1.5 | conf |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 0 | 0.0000 | -0.0001 | +0.0006 | +0.0031 | +0.0108 | +0.0196 | +0.0211 | 0.028 | 0.028 | 0.028/0.028/0.028/0.028 | H |
| 0 | 0.5 | 0.0134 | -0.0125 | -0.0096 | -0.0026 | +0.0118 | +0.0267 | +0.0295 | 0.118 | 0.118 | 0.180/0.149/0.100/0.087 | L |
| 0 | 0.8 | 0.0291 | -0.0252 | -0.0193 | -0.0070 | +0.0166 | +0.0417 | +0.0471 | 0.130 | 0.130 | 0.222/0.171/0.105/0.089 | L |
| 0 | 0.95 | 0.0205 | -0.0139 | -0.0061 | +0.0102 | +0.0421 | +0.0792 | +0.0885 | 0.069 | 0.069 | 0.111/0.090/0.056/0.048 | L |
| 1 | 0 | 0.0113 | -0.0115 | -0.0103 | -0.0062 | +0.0055 | +0.0189 | +0.0213 | 0.153 | 0.153 | 0.231/0.186/0.134/0.121 | L |
| 1 | 0.5 | 0.0217 | -0.0231 | -0.0210 | -0.0140 | +0.0031 | +0.0225 | +0.0264 | 0.182 | 0.182 | 0.317/0.243/0.156/0.139 | L |
| 1 | 0.8 | 0.0326 | -0.0311 | -0.0267 | -0.0148 | +0.0106 | +0.0394 | +0.0459 | 0.158 | 0.158 | 0.277/0.202/0.133/0.115 | L |
| 1 | 0.95 | 0.0193 | -0.0154 | -0.0081 | +0.0081 | +0.0407 | +0.0792 | +0.0891 | 0.075 | 0.075 | 0.115/0.095/0.063/0.055 | L |
| 2 | 0 | 0.0204 | -0.0188 | -0.0185 | -0.0147 | -0.0012 | +0.0162 | +0.0197 | 0.214 | 0.214 | 0.370/0.292/0.179/0.158 | L |
| 2 | 0.5 | 0.0280 | -0.0255 | -0.0250 | -0.0198 | -0.0022 | +0.0207 | +0.0258 | 0.219 | 0.219 | 0.382/0.301/0.181/0.160 | L |
| 2 | 0.8 | 0.0315 | -0.0309 | -0.0289 | -0.0188 | +0.0070 | +0.0385 | +0.0461 | 0.173 | 0.173 | 0.289/0.222/0.148/0.132 | L |
| 2 | 0.95 | 0.0172 | -0.0157 | -0.0092 | +0.0065 | +0.0394 | +0.0791 | +0.0895 | 0.079 | 0.079 | 0.115/0.097/0.068/0.061 | L |
| 4 | 0 | 0.0203 | -0.0236 | -0.0234 | -0.0229 | -0.0092 | +0.0145 | +0.0203 | 0.278 | 0.278 | 0.392/0.335/0.243/0.221 | L |
| 4 | 0.5 | 0.0284 | -0.0274 | -0.0267 | -0.0250 | -0.0088 | +0.0189 | +0.0262 | 0.264 | 0.264 | 0.403/0.332/0.223/0.196 | L |
| 4 | 0.8 | 0.0302 | -0.0288 | -0.0278 | -0.0223 | +0.0019 | +0.0367 | +0.0460 | 0.192 | 0.192 | 0.305/0.247/0.167/0.151 | L |
| 4 | 0.95 | 0.0164 | -0.0151 | -0.0109 | +0.0034 | +0.0361 | +0.0772 | +0.0884 | 0.088 | 0.088 | 0.123/0.106/0.077/0.069 | M |
| 8 | 0 | 0.0236 | -0.0274 | -0.0292 | -0.0322 | -0.0210 | +0.0089 | +0.0186 | 0.341 | 0.341 | 0.682/0.393/0.309/0.288 | L |
| 8 | 0.5 | 0.0272 | -0.0317 | -0.0323 | -0.0325 | -0.0191 | +0.0126 | +0.0231 | 0.321 | 0.321 | 0.611/0.378/0.286/0.263 | L |
| 8 | 0.8 | 0.0181 | -0.0215 | -0.0225 | -0.0226 | -0.0044 | +0.0321 | +0.0436 | 0.224 | 0.224 | 0.290/0.257/0.204/0.191 | L |
| 8 | 0.95 | 0.0172 | -0.0168 | -0.0137 | -0.0024 | +0.0283 | +0.0703 | +0.0824 | 0.108 | 0.108 | 0.145/0.126/0.095/0.085 | M |

### kappa 0.4, delta 0.05, horizon 40

| delay | lam | G0 | C(.025) | C(.05) | C(0.1) | C(0.2) | C(0.4) | C(0.8) | pred | placed | range x0.6/0.75/1.25/1.5 | conf |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 0 | 0.0000 | -0.0002 | +0.0003 | +0.0019 | +0.0068 | +0.0109 | +0.0115 | 0.035 | 0.035 | 0.035/0.035/0.035/0.035 | H |
| 0 | 0.5 | 0.0126 | -0.0123 | -0.0099 | -0.0041 | +0.0074 | +0.0168 | +0.0183 | 0.136 | 0.136 | 0.222/0.172/0.114/0.099 | L |
| 0 | 0.8 | 0.0265 | -0.0229 | -0.0178 | -0.0070 | +0.0132 | +0.0311 | +0.0343 | 0.135 | 0.135 | 0.250/0.178/0.108/0.092 | L |
| 0 | 0.95 | 0.0162 | -0.0106 | -0.0039 | +0.0101 | +0.0374 | +0.0644 | +0.0700 | 0.064 | 0.064 | 0.103/0.083/0.052/0.044 | L |
| 1 | 0 | 0.0122 | -0.0130 | -0.0121 | -0.0089 | +0.0001 | +0.0082 | +0.0094 | 0.199 | 0.199 | 0.398/0.297/0.171/0.153 | L |
| 1 | 0.5 | 0.0215 | -0.0237 | -0.0220 | -0.0160 | -0.0015 | +0.0120 | +0.0144 | 0.223 | 0.223 | 0.793/0.328/0.181/0.161 | L |
| 1 | 0.8 | 0.0288 | -0.0287 | -0.0249 | -0.0145 | +0.0076 | +0.0289 | +0.0330 | 0.165 | 0.165 | 0.309/0.219/0.139/0.122 | L |
| 1 | 0.95 | 0.0155 | -0.0123 | -0.0060 | +0.0079 | +0.0359 | +0.0642 | +0.0702 | 0.072 | 0.072 | 0.109/0.090/0.060/0.053 | L |
| 2 | 0 | 0.0198 | -0.0199 | -0.0197 | -0.0168 | -0.0061 | +0.0057 | +0.0077 | 0.304 | 0.304 | 0.800/0.587/0.236/0.195 | L |
| 2 | 0.5 | 0.0282 | -0.0260 | -0.0256 | -0.0214 | -0.0065 | +0.0102 | +0.0135 | 0.278 | 0.278 | 0.800/0.390/0.211/0.181 | L |
| 2 | 0.8 | 0.0281 | -0.0290 | -0.0273 | -0.0186 | +0.0038 | +0.0276 | +0.0324 | 0.183 | 0.183 | 0.326/0.247/0.158/0.141 | L |
| 2 | 0.95 | 0.0153 | -0.0130 | -0.0075 | +0.0061 | +0.0343 | +0.0636 | +0.0700 | 0.078 | 0.078 | 0.114/0.096/0.066/0.059 | L |
| 4 | 0 | 0.0271 | -0.0252 | -0.0247 | -0.0245 | -0.0140 | +0.0034 | +0.0073 | 0.361 | 0.361 | 0.800/0.800/0.298/0.257 | L |
| 4 | 0.5 | 0.0242 | -0.0272 | -0.0265 | -0.0251 | -0.0120 | +0.0089 | +0.0137 | 0.315 | 0.315 | 0.800/0.393/0.269/0.238 | L |
| 4 | 0.8 | 0.0283 | -0.0290 | -0.0280 | -0.0233 | -0.0028 | +0.0237 | +0.0297 | 0.221 | 0.221 | 0.364/0.292/0.186/0.168 | L |
| 4 | 0.95 | 0.0153 | -0.0143 | -0.0106 | +0.0016 | +0.0296 | +0.0601 | +0.0671 | 0.093 | 0.093 | 0.131/0.112/0.081/0.072 | M |
| 8 | 0 | 0.0184 | -0.0256 | -0.0274 | -0.0324 | -0.0269 | -0.0053 | +0.0012 | 0.728 | 0.728 | 0.800/0.800/0.501/0.393 | L |
| 8 | 0.5 | 0.0293 | -0.0330 | -0.0338 | -0.0351 | -0.0261 | -0.0028 | +0.0042 | 0.561 | 0.561 | 0.800/0.800/0.374/0.340 | L |
| 8 | 0.8 | 0.0280 | -0.0288 | -0.0291 | -0.0295 | -0.0162 | +0.0106 | +0.0179 | 0.321 | 0.321 | 0.800/0.391/0.279/0.251 | L |
| 8 | 0.95 | 0.0168 | -0.0172 | -0.0146 | -0.0051 | +0.0210 | +0.0522 | +0.0598 | 0.119 | 0.119 | 0.162/0.141/0.107/0.097 | M |

### kappa 0.2, delta 0.02, horizon 40

| delay | lam | G0 | C(.025) | C(.05) | C(0.1) | C(0.2) | C(0.4) | C(0.8) | pred | placed | range x0.6/0.75/1.25/1.5 | conf |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 0 | 0.0000 | +0.0003 | +0.0014 | +0.0051 | +0.0140 | +0.0198 | +0.0208 | null | 0.025 | 0.025/0.025/0.025/0.025 | H |
| 0 | 0.5 | 0.0132 | -0.0113 | -0.0081 | -0.0008 | +0.0128 | +0.0221 | +0.0237 | 0.106 | 0.106 | 0.171/0.138/0.087/0.075 | L |
| 0 | 0.8 | 0.0315 | -0.0269 | -0.0207 | -0.0083 | +0.0136 | +0.0306 | +0.0340 | 0.138 | 0.138 | 0.287/0.186/0.109/0.091 | L |
| 0 | 0.95 | 0.0263 | -0.0192 | -0.0108 | +0.0070 | +0.0397 | +0.0698 | +0.0769 | 0.080 | 0.080 | 0.132/0.105/0.066/0.056 | L |
| 1 | 0 | 0.0107 | -0.0099 | -0.0082 | -0.0029 | +0.0090 | +0.0174 | +0.0189 | 0.125 | 0.125 | 0.184/0.155/0.107/0.094 | L |
| 1 | 0.5 | 0.0204 | -0.0196 | -0.0169 | -0.0091 | +0.0069 | +0.0188 | +0.0210 | 0.157 | 0.157 | 0.313/0.200/0.132/0.114 | L |
| 1 | 0.8 | 0.0334 | -0.0318 | -0.0267 | -0.0142 | +0.0095 | +0.0289 | +0.0329 | 0.160 | 0.160 | 0.332/0.217/0.132/0.113 | L |
| 1 | 0.95 | 0.0234 | -0.0190 | -0.0111 | +0.0066 | +0.0400 | +0.0715 | +0.0790 | 0.081 | 0.081 | 0.127/0.104/0.068/0.059 | L |
| 2 | 0 | 0.0167 | -0.0175 | -0.0161 | -0.0105 | +0.0034 | +0.0143 | +0.0163 | 0.175 | 0.175 | 0.342/0.239/0.152/0.136 | L |
| 2 | 0.5 | 0.0246 | -0.0239 | -0.0223 | -0.0152 | +0.0023 | +0.0166 | +0.0194 | 0.187 | 0.187 | 0.396/0.282/0.159/0.140 | L |
| 2 | 0.8 | 0.0343 | -0.0333 | -0.0300 | -0.0184 | +0.0064 | +0.0280 | +0.0326 | 0.174 | 0.174 | 0.352/0.247/0.147/0.128 | L |
| 2 | 0.95 | 0.0206 | -0.0177 | -0.0105 | +0.0069 | +0.0409 | +0.0735 | +0.0814 | 0.080 | 0.080 | 0.120/0.100/0.068/0.060 | L |
| 4 | 0 | 0.0250 | -0.0252 | -0.0248 | -0.0204 | -0.0038 | +0.0119 | +0.0149 | 0.249 | 0.249 | 0.800/0.355/0.193/0.173 | L |
| 4 | 0.5 | 0.0260 | -0.0269 | -0.0264 | -0.0212 | -0.0021 | +0.0168 | +0.0206 | 0.222 | 0.222 | 0.461/0.314/0.184/0.166 | L |
| 4 | 0.8 | 0.0312 | -0.0313 | -0.0301 | -0.0211 | +0.0047 | +0.0302 | +0.0358 | 0.182 | 0.182 | 0.326/0.245/0.158/0.141 | L |
| 4 | 0.95 | 0.0162 | -0.0143 | -0.0086 | +0.0079 | +0.0424 | +0.0769 | +0.0855 | 0.076 | 0.076 | 0.108/0.092/0.066/0.060 | L |
| 8 | 0 | 0.0282 | -0.0300 | -0.0302 | -0.0270 | -0.0074 | +0.0167 | +0.0221 | 0.261 | 0.261 | 0.556/0.339/0.214/0.190 | L |
| 8 | 0.5 | 0.0228 | -0.0248 | -0.0254 | -0.0225 | -0.0016 | +0.0247 | +0.0309 | 0.212 | 0.212 | 0.328/0.270/0.186/0.171 | L |
| 8 | 0.8 | 0.0228 | -0.0250 | -0.0249 | -0.0182 | +0.0083 | +0.0393 | +0.0470 | 0.169 | 0.169 | 0.244/0.197/0.151/0.140 | L |
| 8 | 0.95 | 0.0096 | -0.0087 | -0.0052 | +0.0086 | +0.0431 | +0.0801 | +0.0898 | 0.069 | 0.069 | 0.092/0.080/0.062/0.057 | M |

### kappa 0.2, delta 0.025, horizon 40

| delay | lam | G0 | C(.025) | C(.05) | C(0.1) | C(0.2) | C(0.4) | C(0.8) | pred | placed | range x0.6/0.75/1.25/1.5 | conf |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 0 | 0.0000 | +0.0003 | +0.0013 | +0.0052 | +0.0153 | +0.0235 | +0.0249 | null | 0.025 | 0.025/0.025/0.025/0.025 | H |
| 0 | 0.5 | 0.0136 | -0.0117 | -0.0083 | -0.0006 | +0.0145 | +0.0267 | +0.0288 | 0.104 | 0.104 | 0.164/0.134/0.086/0.075 | L |
| 0 | 0.8 | 0.0319 | -0.0271 | -0.0208 | -0.0078 | +0.0158 | +0.0365 | +0.0407 | 0.133 | 0.133 | 0.252/0.178/0.106/0.089 | L |
| 0 | 0.95 | 0.0263 | -0.0191 | -0.0104 | +0.0078 | +0.0420 | +0.0763 | +0.0845 | 0.079 | 0.079 | 0.129/0.103/0.064/0.055 | L |
| 1 | 0 | 0.0106 | -0.0097 | -0.0080 | -0.0026 | +0.0107 | +0.0219 | +0.0239 | 0.120 | 0.120 | 0.173/0.146/0.103/0.091 | L |
| 1 | 0.5 | 0.0209 | -0.0200 | -0.0173 | -0.0092 | +0.0084 | +0.0237 | +0.0265 | 0.152 | 0.152 | 0.273/0.192/0.128/0.113 | L |
| 1 | 0.8 | 0.0331 | -0.0310 | -0.0258 | -0.0129 | +0.0125 | +0.0360 | +0.0409 | 0.151 | 0.151 | 0.281/0.194/0.125/0.107 | L |
| 1 | 0.95 | 0.0235 | -0.0192 | -0.0110 | +0.0072 | +0.0421 | +0.0778 | +0.0865 | 0.080 | 0.080 | 0.124/0.102/0.067/0.059 | L |
| 2 | 0 | 0.0160 | -0.0172 | -0.0159 | -0.0102 | +0.0051 | +0.0192 | +0.0217 | 0.167 | 0.167 | 0.279/0.204/0.146/0.132 | L |
| 2 | 0.5 | 0.0239 | -0.0238 | -0.0222 | -0.0150 | +0.0040 | +0.0220 | +0.0254 | 0.179 | 0.179 | 0.333/0.244/0.154/0.137 | L |
| 2 | 0.8 | 0.0342 | -0.0328 | -0.0296 | -0.0177 | +0.0087 | +0.0346 | +0.0401 | 0.167 | 0.167 | 0.309/0.221/0.141/0.124 | L |
| 2 | 0.95 | 0.0209 | -0.0180 | -0.0106 | +0.0072 | +0.0426 | +0.0795 | +0.0886 | 0.080 | 0.080 | 0.119/0.099/0.068/0.060 | L |
| 4 | 0 | 0.0250 | -0.0249 | -0.0247 | -0.0205 | -0.0028 | +0.0167 | +0.0206 | 0.228 | 0.228 | 0.399/0.314/0.187/0.169 | L |
| 4 | 0.5 | 0.0248 | -0.0253 | -0.0250 | -0.0202 | +0.0001 | +0.0230 | +0.0278 | 0.200 | 0.200 | 0.343/0.271/0.175/0.159 | L |
| 4 | 0.8 | 0.0306 | -0.0313 | -0.0303 | -0.0214 | +0.0056 | +0.0354 | +0.0422 | 0.179 | 0.179 | 0.299/0.231/0.157/0.141 | L |
| 4 | 0.95 | 0.0164 | -0.0149 | -0.0092 | +0.0076 | +0.0434 | +0.0822 | +0.0920 | 0.077 | 0.077 | 0.109/0.094/0.068/0.061 | M |
| 8 | 0 | 0.0288 | -0.0301 | -0.0304 | -0.0277 | -0.0076 | +0.0204 | +0.0271 | 0.255 | 0.255 | 0.392/0.323/0.213/0.190 | L |
| 8 | 0.5 | 0.0250 | -0.0254 | -0.0260 | -0.0236 | -0.0025 | +0.0278 | +0.0353 | 0.216 | 0.216 | 0.326/0.271/0.188/0.172 | L |
| 8 | 0.8 | 0.0221 | -0.0246 | -0.0248 | -0.0189 | +0.0080 | +0.0431 | +0.0521 | 0.170 | 0.170 | 0.238/0.198/0.154/0.143 | M |
| 8 | 0.95 | 0.0108 | -0.0100 | -0.0065 | +0.0073 | +0.0427 | +0.0837 | +0.0946 | 0.074 | 0.074 | 0.100/0.087/0.066/0.061 | M |

### kappa 0.2, delta 0.1, horizon 40

| delay | lam | G0 | C(.025) | C(.05) | C(0.1) | C(0.2) | C(0.4) | C(0.8) | pred | placed | range x0.6/0.75/1.25/1.5 | conf |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 0 | 0.0000 | -0.0004 | +0.0007 | +0.0049 | +0.0188 | +0.0502 | +0.0678 | 0.033 | 0.033 | 0.033/0.033/0.033/0.033 | H |
| 0 | 0.5 | 0.0140 | -0.0128 | -0.0090 | +0.0005 | +0.0220 | +0.0609 | +0.0826 | 0.098 | 0.098 | 0.141/0.119/0.083/0.073 | L |
| 0 | 0.8 | 0.0275 | -0.0229 | -0.0160 | -0.0012 | +0.0285 | +0.0774 | +0.1058 | 0.104 | 0.104 | 0.166/0.135/0.085/0.073 | L |
| 0 | 0.95 | 0.0190 | -0.0118 | -0.0028 | +0.0158 | +0.0525 | +0.1112 | +0.1463 | 0.058 | 0.058 | 0.092/0.075/0.047/0.040 | L |
| 1 | 0 | 0.0092 | -0.0082 | -0.0068 | -0.0014 | +0.0156 | +0.0518 | +0.0732 | 0.108 | 0.108 | 0.144/0.126/0.096/0.084 | M |
| 1 | 0.5 | 0.0188 | -0.0185 | -0.0161 | -0.0076 | +0.0151 | +0.0575 | +0.0826 | 0.133 | 0.133 | 0.189/0.161/0.117/0.106 | M |
| 1 | 0.8 | 0.0283 | -0.0268 | -0.0218 | -0.0079 | +0.0226 | +0.0738 | +0.1045 | 0.126 | 0.126 | 0.188/0.157/0.107/0.094 | L |
| 1 | 0.95 | 0.0185 | -0.0143 | -0.0059 | +0.0125 | +0.0495 | +0.1090 | +0.1448 | 0.066 | 0.066 | 0.099/0.083/0.056/0.049 | L |
| 2 | 0 | 0.0161 | -0.0131 | -0.0128 | -0.0084 | +0.0094 | +0.0485 | +0.0730 | 0.147 | 0.147 | 0.207/0.178/0.129/0.117 | M |
| 2 | 0.5 | 0.0241 | -0.0196 | -0.0194 | -0.0139 | +0.0080 | +0.0522 | +0.0799 | 0.163 | 0.163 | 0.236/0.200/0.141/0.127 | L |
| 2 | 0.8 | 0.0273 | -0.0261 | -0.0244 | -0.0130 | +0.0169 | +0.0694 | +0.1017 | 0.143 | 0.143 | 0.205/0.174/0.125/0.113 | L |
| 2 | 0.95 | 0.0179 | -0.0154 | -0.0081 | +0.0098 | +0.0469 | +0.1068 | +0.1430 | 0.073 | 0.073 | 0.106/0.089/0.063/0.056 | L |
| 4 | 0 | 0.0139 | -0.0172 | -0.0170 | -0.0174 | -0.0013 | +0.0405 | +0.0689 | 0.206 | 0.206 | 0.251/0.229/0.191/0.179 | L |
| 4 | 0.5 | 0.0185 | -0.0184 | -0.0178 | -0.0172 | +0.0011 | +0.0460 | +0.0765 | 0.194 | 0.194 | 0.250/0.223/0.174/0.160 | M |
| 4 | 0.8 | 0.0230 | -0.0220 | -0.0213 | -0.0160 | +0.0108 | +0.0634 | +0.0972 | 0.160 | 0.160 | 0.217/0.188/0.142/0.131 | M |
| 4 | 0.95 | 0.0158 | -0.0143 | -0.0099 | +0.0061 | +0.0427 | +0.1028 | +0.1394 | 0.081 | 0.081 | 0.112/0.097/0.071/0.064 | M |
| 8 | 0 | 0.0089 | -0.0133 | -0.0163 | -0.0211 | -0.0099 | +0.0320 | +0.0607 | 0.247 | 0.247 | 0.276/0.261/0.239/0.233 | L |
| 8 | 0.5 | 0.0234 | -0.0248 | -0.0265 | -0.0286 | -0.0149 | +0.0285 | +0.0576 | 0.269 | 0.269 | 0.341/0.305/0.247/0.232 | L |
| 8 | 0.8 | 0.0121 | -0.0163 | -0.0183 | -0.0196 | -0.0004 | +0.0497 | +0.0817 | 0.202 | 0.202 | 0.234/0.218/0.189/0.181 | L |
| 8 | 0.95 | 0.0175 | -0.0177 | -0.0147 | -0.0025 | +0.0316 | +0.0910 | +0.1268 | 0.107 | 0.107 | 0.142/0.125/0.096/0.086 | M |

### kappa 0.4, delta 0.025, horizon 40

| delay | lam | G0 | C(.025) | C(.05) | C(0.1) | C(0.2) | C(0.4) | C(0.8) | pred | placed | range x0.6/0.75/1.25/1.5 | conf |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 0 | 0.0000 | +0.0000 | +0.0004 | +0.0017 | +0.0041 | +0.0051 | +0.0054 | null | 0.025 | 0.025/0.025/0.025/0.025 | H |
| 0 | 0.5 | 0.0112 | -0.0105 | -0.0085 | -0.0040 | +0.0027 | +0.0063 | +0.0071 | 0.160 | 0.160 | 0.800/0.258/0.127/0.105 | L |
| 0 | 0.8 | 0.0243 | -0.0211 | -0.0168 | -0.0080 | +0.0056 | +0.0139 | +0.0160 | 0.159 | 0.159 | 0.800/0.260/0.123/0.100 | L |
| 0 | 0.95 | 0.0148 | -0.0101 | -0.0045 | +0.0074 | +0.0278 | +0.0420 | +0.0458 | 0.069 | 0.069 | 0.112/0.089/0.056/0.048 | L |
| 1 | 0 | 0.0110 | -0.0117 | -0.0108 | -0.0080 | -0.0026 | +0.0001 | +0.0006 | 0.395 | 0.395 | 0.800/0.800/0.231/0.180 | L |
| 1 | 0.5 | 0.0194 | -0.0204 | -0.0188 | -0.0137 | -0.0044 | +0.0011 | +0.0024 | 0.360 | 0.360 | 0.800/0.800/0.218/0.178 | L |
| 1 | 0.8 | 0.0265 | -0.0250 | -0.0215 | -0.0127 | +0.0028 | +0.0129 | +0.0155 | 0.182 | 0.182 | 0.800/0.318/0.148/0.125 | L |
| 1 | 0.95 | 0.0136 | -0.0105 | -0.0052 | +0.0066 | +0.0275 | +0.0427 | +0.0468 | 0.072 | 0.072 | 0.112/0.091/0.061/0.053 | L |
| 2 | 0 | 0.0197 | -0.0194 | -0.0190 | -0.0159 | -0.0087 | -0.0042 | -0.0030 | null (sign -1) | 0.800 | 0.800/0.800/0.482/0.294 | L |
| 2 | 0.5 | 0.0252 | -0.0238 | -0.0230 | -0.0185 | -0.0080 | -0.0007 | +0.0011 | 0.561 | 0.561 | 0.800/0.800/0.282/0.197 | L |
| 2 | 0.8 | 0.0253 | -0.0253 | -0.0232 | -0.0152 | +0.0012 | +0.0128 | +0.0158 | 0.193 | 0.193 | 0.800/0.325/0.162/0.141 | L |
| 2 | 0.95 | 0.0123 | -0.0102 | -0.0054 | +0.0062 | +0.0275 | +0.0434 | +0.0477 | 0.073 | 0.073 | 0.109/0.091/0.063/0.056 | L |
| 4 | 0 | 0.0206 | -0.0242 | -0.0241 | -0.0224 | -0.0132 | -0.0050 | -0.0028 | null (sign -1) | 0.800 | 0.800/0.800/0.565/0.355 | L |
| 4 | 0.5 | 0.0234 | -0.0246 | -0.0240 | -0.0212 | -0.0097 | +0.0007 | +0.0035 | 0.386 | 0.386 | 0.800/0.800/0.297/0.237 | L |
| 4 | 0.8 | 0.0241 | -0.0237 | -0.0225 | -0.0169 | -0.0002 | +0.0138 | +0.0175 | 0.203 | 0.203 | 0.649/0.318/0.172/0.153 | L |
| 4 | 0.95 | 0.0106 | -0.0096 | -0.0060 | +0.0049 | +0.0264 | +0.0433 | +0.0480 | 0.078 | 0.078 | 0.110/0.094/0.068/0.061 | L |
| 8 | 0 | 0.0195 | -0.0235 | -0.0242 | -0.0251 | -0.0151 | -0.0018 | +0.0021 | 0.587 | 0.587 | 0.800/0.800/0.369/0.330 | L |
| 8 | 0.5 | 0.0233 | -0.0246 | -0.0245 | -0.0230 | -0.0115 | +0.0030 | +0.0073 | 0.358 | 0.358 | 0.800/0.800/0.294/0.251 | L |
| 8 | 0.8 | 0.0245 | -0.0268 | -0.0268 | -0.0249 | -0.0105 | +0.0057 | +0.0104 | 0.330 | 0.330 | 0.800/0.612/0.269/0.229 | L |
| 8 | 0.95 | 0.0107 | -0.0102 | -0.0074 | +0.0017 | +0.0224 | +0.0404 | +0.0455 | 0.090 | 0.090 | 0.126/0.109/0.079/0.071 | M |


### Totals over the six candidate settings (120 lines)

| setting | at 0.025 | in (0.025, 0.1) | in [0.1, 0.2) | in [0.2, 0.4) | in [0.4, 0.8) | at 0.8 (sign -1) | conf H / M / L |
|---|---|---|---|---|---|---|---|
| (0.3, 0.05) | 0 | 5 | 8 | 7 | 0 | 0 | 1 / 2 / 17 |
| (0.4, 0.05) | 0 | 5 | 6 | 7 | 2 | 0 | 1 / 2 / 17 |
| (0.2, 0.02) | 1 | 5 | 10 | 4 | 0 | 0 | 1 / 1 / 18 |
| (0.2, 0.025) | 1 | 5 | 11 | 3 | 0 | 0 | 1 / 3 / 16 |
| (0.2, 0.1) | 0 | 6 | 10 | 4 | 0 | 0 | 1 / 7 / 12 |
| (0.4, 0.025) | 1 | 5 | 4 | 6 | 2 | 2 | 1 / 1 / 18 |
| base (0.1, 0.05), not scored | 1 | 10 | 9 | 0 | 0 | 0 | 1 / 12 / 7 |

- **118 of 120 lines have `sign_at_max_sigma = +1`.** The two exceptions are (0.4, 0.025) at
  (delay 2, lam 0) and (delay 4, lam 0), where C(0.8) is -0.0030 and -0.0028: greedy is predicted to
  stay worse than planned-once over the whole grid, by a margin far inside the closure's error at
  sigma 0.8 (section 6). They carry `sigma_star: null, sign_at_max_sigma: -1` and the scorer places them
  at 0.8.
- **Four lines cross above 0.4:** (0.4, 0.05) at (8, 0) and (8, 0.5), (0.4, 0.025) at (2, 0.5) and
  (8, 0). All four rest on C(0.8) being small and positive.
- **The lam-0 delay-0 line** has G0 = 0 at every setting (greedy and planner agree without noise), so
  its contrast at 0.025 is |C| < 0.0005 and its sign there is not a prediction. It is placed at or within
  0.01 of the low clamp everywhere.
- **Every lam-0.95 line crosses between 0.058 and 0.119**, the lowest crossing at its delay at every
  setting except delay 0, where lam 0 is lower.

## 4. Per-setting notes

**(0.3, 0.05).** G0 is 0.000 to 0.033 and very close to the base's at each (delay, lam). What moves
is the gain: with kappa tripled the controller is three times more authoritative, the stationary
spread of r1 - r2 under chattering shrinks (E|x| = v / (2c), c = kappa (1 - r)), and the ceiling
C(0.8) falls from the base's 0.08 to 0.14 down to 0.02 to 0.09. Crossings move up on all 20 lines
(median log shift +0.52 against the base), seven of them into [0.2, 0.4). Delay monotone at every lam.

**(0.4, 0.05).** The same, further: C(0.4) is -0.005 to 0.064 and C(0.8) is 0.001 to 0.070, so at
delay 8 with lam 0 and 0.5 the contrast only turns positive between 0.4 and 0.8 (placed 0.728 and
0.561). Both are fragile: the g x 0.75 scaling sends them to the high clamp, and g x 1.25 brings them
to 0.50 and 0.37. The delay-0 lam-0 line crosses at 0.035 rather than below the grid because C(0.025) is
-0.0002, that is zero. Delay monotone at every lam.

**(0.2, 0.02) and (0.2, 0.025).** These are near-duplicates: 19 of 20 placed crossings differ by under
a factor 1.1 between them (the last by 1.12), and the median log shift from 0.025 to 0.02 is +0.02. Both sit above the
first held-out setting (0.2, 0.05) by a median +0.06 to +0.10 (section 7), the lower delta removing a
little of the decay that lets greedy's over-selection wash out. Delay is monotone at lam 0 and
(for 0.025) lam 0.5, and turns over at delay 8 for lam 0.8 and 0.95, as it does at the base and at
(0.2, 0.05).

**(0.2, 0.1).** Both rates doubled: the give-back fraction is the base's 1/2 again, and the relaxation
rate is doubled. The ceiling C(0.8) stays large (0.06 to 0.15) and crossings are the lowest of the six
settings (median +0.35 against the base, but -0.03 against (0.2, 0.05)). Delay is monotone at every lam,
including 0.95, which the other settings do not show. Seven lines reach M confidence, the most of any
candidate.

**(0.4, 0.025).** The extreme setting: give-back 8/9, relaxation slow. G0 is modest (0.000 to 0.027)
but the gain is the smallest anywhere: C(0.4) ranges from -0.005 to +0.043 and C(0.8) from -0.003 to
+0.048. Six lines cross in [0.2, 0.4), two above 0.4 and two not at all on the grid. The lam-0 column is
non-monotone in delay (0.025, 0.395, 0.8, 0.8, 0.587) only because the two sign -1 lines are placed at
the clamp. The g x 0.6 scaling puts 13 lines at the high clamp. This is the setting on which my model
is least reliable, and also the one where it disagrees most with any "same as the base" null.

## 5. Confidence per line

The rule is stage 2's, unchanged. The closure's noise gain g(sigma) is scaled by 0.6, 0.75, 1.25 and
1.5 and the crossing re-placed each time:

- **H**: the placed crossing stays within a factor 1.2 of the unscaled one under all four scalings;
- **M**: within a factor sqrt 2;
- **L**: it moves further, or the placed crossing is above 0.2, where it rests on C(0.4) and C(0.8).

Under the stage-2 grid, every crossing below 0.1 was clamped to 0.1 and so came out H by
construction. On the new grid those crossings are numbers between 0.058 and 0.1, and the 0.6 to 1.5
scaling moves them by up to a factor 1.65, so most are now L. The letters therefore read as much
lower than stage 2's; the model is not worse, the clamp no longer hides its uncertainty. A less
severe but still informative statistic: under the +/-25% scalings alone, the placed crossing stays
within the scorer's own margin (a factor sqrt 2) on 20/20 lines at (0.3, 0.05), (0.2, 0.025) and
(0.2, 0.1), 16/20 at (0.2, 0.02), 14/20 at (0.4, 0.05) and 6/20 at (0.4, 0.025). The ordering of
settings by reliability is: (0.2, 0.1), (0.2, 0.025), (0.3, 0.05), (0.2, 0.02), (0.4, 0.05),
(0.4, 0.025).

What the confidence does not include: measurement noise in the 20 evaluation episodes, and the
sample of 20 start states against my 100-point midpoint rule (per-start G0 spans up to 0.021 on a
line, so the sample-mean G0 is uncertain by about +/-0.002, which shifts a crossing near 0.1 by a
factor of about 1.1).

## 6. Known weaknesses

### 6a. Small sigma (0.025 and 0.05), where the new grid resolves the old floor

1. **The gain is second order in sigma in the chattering lines and first order in the long-lag lines,
   and in both cases it is a small number here, of either sign.** At sigma 0.025 the predicted gain
   g = F_greedy(0) - F_greedy(0.025) lies in [-0.007, +0.008] over the candidate lines (a negative g
   means the closure has noise jittering a switching pattern that was good without it), so
   C(0.025) = -G0 + g is -G0 to within 0.008. The sign of C(0.025) is therefore mostly a statement
   about G0, which is exact: it is negative on 19 or 20 of the 20 lines at every setting, and the one
   exception is always the lam-0 delay-0 line (G0 = 0), the only line with |C(0.025)| < 0.002. The
   scorer places that line within 0.01 of the clamp whichever sign it measures.
2. **The crossings between 0.05 and 0.1 depend on g(0.1), which carries the closure's +/-20%.** This
   is the error the stage-2 clamp absorbed. Its effect is the L confidence on those 31 candidate lines:
   a 25% error in g(0.1) moves a crossing near 0.07 by about a factor 1.2 to 1.3, which is inside the
   scorer's margin on its own but not with the start-sample error added.
3. **Linearising a sharp switch (stage 2's E2) is worst at small sigma.** The real greedy switches at
   a discrete quarter; the deterministic rollout at each of my 100 starts has a fixed switching
   pattern, and a small sigma perturbs it only on the starts whose r1 - r2 passes within about sigma
   of zero at some quarter. The closure replaces that rare, discrete event with a smooth ramp whose
   magnitude is set by the Gaussian tail of x. In the chattering limit the closure's stationary
   E|x| is checked to leading order; in the long-lag lines (delay 4 and 8, lam <= 0.8) the first-order
   gain depends on the shape of x at the switch (stage 2's E1, about 10%) and is unchecked. These are
   also the lines whose crossings the model places highest, so the two effects partly cancel in the
   log error: the small-sigma error does not reach them, and the large-sigma error (below) does.
4. **The noise-free tie rule.** The deterministic greedy splits a quarter 50/50 only on an exact tie
   (`np.isclose`), which my disjoint u1 and u2 nodes never produce; the real environment at sigma > 0
   never ties either. The sigma = 0 cell is the only one with an exact-tie possibility, on the lam-0
   delay-0 line, and there the two policies agree.

### 6b. Large sigma (0.8), new in this stage

At sigma 0.8 the shock's standard deviation is 0.8 sqrt(r (1 - r)), of the order of r itself. The
closure caps the added variance at sigma^2 (E[r(1 - r)] - Var r) and multiplies it by the folded-normal
ratio at the mean; both are crude there. Between 0.4 and 0.8 the predicted gain saturates (the
0.6 and 0.8 closure values differ by under 0.01 on every line), so C(0.8) is mostly C(0.4) plus a
little. On the lines that have crossed by 0.4 this does not matter: C(0.8) is at least +0.02 and the
sign is safe. On the eight lines across (0.4, 0.05) and (0.4, 0.025) whose crossing is above 0.4 or
absent, |C(0.8)| is 0.001 to 0.007, which is inside the closure's error, and the placement (0.5 to
0.8) is a statement that the crossing is high, not where it is. I attach no confidence to the two
`sign -1` lines beyond "greedy has not clearly recovered by 0.8".

### 6c. Boundaries and the planner

As in stage 2: the Gaussian mass of r outside [0, 1] is under 0.5% at sigma <= 0.1 and up to about
10% at 0.4; at 0.8 it is larger still and only the fold correction stands in for it. The planner
optimum is within 1e-3 of the code's by the rotation-bank argument, with one caveat: the Adam polish
improved on the best rotation, in the line mean over starts, by up to 1.8e-3 at (0.2, 0.1) and by
under 8e-4 at every other setting (1.1e-4 at the base). Where the polish gains that much, a planner
that stopped at the rotation bank would have a G0 larger by the same amount, and my crossings would
be slightly too low on those lines.

## 7. Directions, qualitative

Shifts are log ratios of placed crossings on the same (delay, lam) line; "n pos" counts lines that
move up. The (0.2, 0.05) reference is the auxiliary run.

| change | at | n pos / 20 | median log shift | range |
|---|---|---|---|---|
| kappa 0.1 -> 0.2 | delta 0.05 | 19 (1 tie) | +0.32 | [0.00, +0.54] |
| kappa 0.2 -> 0.3 | delta 0.05 | 18 | +0.18 | [-0.04, +0.35] |
| kappa 0.3 -> 0.4 | delta 0.05 | 17 | +0.16 | [-0.07, +0.76] |
| kappa 0.2 -> 0.4 | delta 0.025 | 16 (1 tie) | +0.32 | [-0.13, +1.57] |
| delta 0.05 -> 0.025 | kappa 0.2 | 14 (1 tie) | +0.06 | [-0.24, +0.15] |
| delta 0.05 -> 0.02 | kappa 0.2 | 15 (1 tie) | +0.10 | [-0.30, +0.23] |
| delta 0.025 -> 0.02 | kappa 0.2 | 15 (1 tie) | +0.02 | [-0.07, +0.11] |
| delta 0.05 -> 0.1 | kappa 0.2 | 6 | -0.03 | [-0.22, +0.29] |
| delta 0.05 -> 0.025 | kappa 0.4 | 13 | +0.06 | [-0.45, +0.97] |

- **kappa: positive, large, monotone, concave in log.** Each step up in kappa raises almost every
  crossing; the shift is largest at lam <= 0.5 (0.2 -> 0.4 at delta 0.05: median +0.54 on the ten
  lam 0 and 0.5 lines) and absent at lam 0.95 (median -0.02 on those five lines), where the slow
  occupancy makes greedy nearly a schedule and sigma* is set by the fast-growing gain at small sigma.
  Mechanism as in stages 1 and 2: control authority shrinks the chattering spread and raises the
  give-back fraction, so greedy's noise-driven over-selection costs it less per unit sigma, while G0
  barely moves.
- **delta: weakly negative, not decided line by line.** Lowering delta raises the median crossing by
  a few hundredths in log and raising it lowers the median by about the same, but a third of the
  lines move the other way in every delta comparison, and the delay-8 lines move most and least
  consistently. At delay <= 2 the lowering of delta is consistent (11/12 lines up for 0.05 -> 0.02).
  As in stage 2, theory does not fix the sign of the delta effect; it only says it is small next to the
  kappa effect, and the model agrees.
- **Interaction.** The kappa effect has the same median at both deltas but a wider spread at the low
  one: 0.2 -> 0.4 shifts the median by +0.32 at delta 0.025 (interquartile range [+0.09, +0.84], nine
  lines above +0.5, two at the grid's top) against +0.34 at delta 0.05 (interquartile range
  [+0.15, +0.59], seven lines above +0.5, none at the top). The give-back fraction, not kappa alone,
  orders the settings: (0.2, 0.1) at 1/2 sits lowest, (0.4, 0.025) at 8/9 sits highest.
- **Horizon** is not varied in the revised file. I make no horizon prediction in these files.

## 8. Remaining assumptions

Those of stage 2 (section 6 there), unchanged: the planner optimum to 1e-3, the 100-point midpoint
rule as the jitter expectation, no effect of within-quarter patient sampling, and an exactly odd
reflected shock for planned-once. Added: the closure at sigma 0.8 is used only for the sign of C(0.8)
and for the four crossings above 0.4, all of which I mark L.
