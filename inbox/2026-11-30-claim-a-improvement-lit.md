# Claim A: feedback versus open-loop under noise, predicted crossovers, and data to ground sigma

Accessed: 2026-11-30, all entries. Gatherer output only. Nothing here is promoted, imported or cited until the owner
moves it to references/.

Scope: (1) the value of feedback over open-loop control under process noise; (2) certainty-equivalence and
open-loop-feedback crossovers; (3) noise thresholds in drug scheduling or epidemic control; (4) mean-field,
moment-closure or other reduced-theory predictions of such thresholds; (5) external data that could ground sigma.

Result: no PRE-EMPTS hit. No source found predicts, with a reduced theory, the noise level at which a plan made once
stops beating a myopic feedback rule, and none tests such a prediction against a theory-free null. Coverage is
partial: about fifteen searches and six page fetches. Several entries rest on search-result text alone and say so;
those claims are provisional until the page is opened.

Already filed, not repeated: arXiv 2004.01041 (replanning is O(eps^4) near the stochastic optimum, and MPC-type
feedback outperforms even at high noise) and PMC12478939 (an empirical crossing in observation delay, not process
noise). Both are in inbox/2026-11-29-claim-a-planner-boundary-lit.md.

## 1. Reduced theories of noise-indexed changes in the optimal control

- URL: https://arxiv.org/abs/physics/0505066 (opened, abstract only)
  Title: "Path integrals and symmetry breaking for optimal control theory" (2005).
  Exact claim (abstract): "This paper considers linear-quadratic control of a non-linear dynamical system subject to
  arbitrary cost." "Examples are given that show the qualitative difference between stochastic and deterministic
  control and the occurrence of symmetry breaking as a function of the noise." The abstract names the Laplace
  approximation, a variational approximation and MC sampling as solution methods. It states no threshold value.
  Tag: RELATED. This is the closest analytic analogue found. An approximation of a path integral predicts a
  qualitative change in the optimal control as noise grows, in a free-energy picture with noise as temperature. It
  concerns the structure of the optimal controller, not open-loop against a myopic feedback rule, and it has no
  theory-free null.

- URL: https://arxiv.org/abs/physics/0411119 (search-result text only; not opened)
  Title: "A linear theory for control of non-linear stochastic systems", Phys. Rev. Lett. 95, 200201 (2005).
  Claim (search text): for stochastic optimal control one can identify a critical noise value that separates regimes
  where the optimal control is qualitatively different. At large noise the optimal control is an average of the
  deterministic controls; at small noise one of them is chosen ("delayed choice").
  Tag: RELATED. It is a predicted critical noise of the optimal controller, not a crossover between two fixed
  policies.

- URL: https://scilit.com/publications/48bb82a46f33b16d7981d29cbe0fd7b6 (bibliographic record only; text not reached)
  Title: "Stochastic Control for Small Noise Intensities", SIAM J. Control 9(3):473-517 (1971).
  Claim (record and search text): an expansion of the optimal stochastic control problem in the noise intensity.
  The order of the gap between open-loop and feedback optimal costs is NOT confirmed from the text in this pass.
  Tag: RELATED. It is the classical source for the small-noise form C(sigma) ~ C(0) - a sigma^2. The design proposal
  (pending/2026-11-30-claim-a-next-test-design.md) borrows that form for a kappa-aware null. Whether the form holds
  for planned_once_minus_greedy is not measured.

- URL: https://epubs.siam.org/doi/10.1137/0312030 (search-result text only; not opened)
  Title: "Small Noise Open Loop Control", SIAM J. Control, vol. 12 by the DOI (the search result gave 1975; the year
  is unverified).
  Claim (search text): a truncated expansion of the optimal open-loop cost in powers of the noise coefficient, for
  fixed stopping-time problems with noise added to the deterministic Pontryagin system.
  Tag: RELATED. It is a second source for a small-noise scaling of open-loop cost.

- URL: https://arxiv.org/abs/1812.07534 (search-result text only; not opened)
  Title: "Value of Information in Feedback Control: Quantification".
  Claim (search text): the value of information is defined as the change in a value function when a measurement is
  withheld or relaxed. Earlier work defined it as the change from relaxing the nonanticipativity constraint.
  Tag: RELATED. It is a formal definition of the quantity whose sign Claim A places. No crossover or noise threshold
  is stated in the text seen.

- URL: https://arxiv.org/abs/2107.08086 (search-result text only; not opened)
  Title: "An Information-state based Approach to the Optimal Output Feedback Control of Nonlinear Systems".
  Claim (search text): closed-loop control kept the system near its nominal trajectory while open-loop drifted under
  process noise. Both policies fail the task above a process-noise threshold drawn in the paper's plots.
  Tag: RELATED. It is an empirical noise threshold from simulation, not a predicted one.

- URL: https://arxiv.org/abs/2012.13683 (search-result text only; not opened)
  Claim (search text): for Ito-type stochastic control problems, open-loop and closed-loop value functions can differ
  in general.
  Tag: RELATED.

## 2. Drug scheduling, evolutionary control and epidemic control

- URL: https://arxiv.org/abs/1903.03638 (opened, abstract only)
  Title: "Controlled and Uncontrolled Stochastic Norton-Simon-Massague Tumor Growth Models".
  Exact claim (abstract): "Analysis of the influence of adding the control drug agent into the model and how
  sensitive it is to the stochastic parameters is performed both in open-loop and closed-loop viewpoints through
  different numerical simulations."
  Tag: RELATED. It compares open-loop and closed-loop chemotherapy on a stochastic model. The abstract neither
  reports nor predicts a noise level at which one overtakes the other.

- URL: https://www.medrxiv.org/content/10.1101/2024.05.24.24307878v2 (fetch refused, HTTP 403; search-result text only)
  Claim (search text): the authors "assess what limitations data quality imposes on the viability of real-time
  feedback control for epidemic management and how this is influenced by disease growth dynamics", with feedback on
  delayed, under-ascertained incidence.
  Tag: RELATED. The limit it studies is observation quality and delay, not process noise. Whether this preprint is
  the earlier version of PMC12478939 (already filed) is not checked.

- URL: https://arxiv.org/abs/1912.13433 (search-result text only; not opened)
  Title: "Optimal evolutionary control for artificial selection on molecular phenotypes", Phys. Rev. X 11, 011044
  (2021).
  Claim (search text): a feedback control formalism for artificial selection. "The optimal schedule to monitor a
  population and to intervene with its evolution should be informed by the relevant timescales of molecular
  evolution under natural selection." Control is limited by the predictability of evolution under stochastic
  effects.
  Tag: RELATED. It is the closest evolutionary-control work on how often feedback is needed under stochasticity. It
  does not compare against a plan made once, and it gives no noise crossover.

- Search for an explicit noise threshold at which adaptive or feedback antibiotic cycling beats a fixed schedule:
  nothing found. The hospital-cycling hits (PMC8941386, PMC516561, PMC6061756, arXiv 1301.5656) compare cycling,
  mixing and adjustable regimens without a noise sweep (search-result text only). No tag; listed for completeness.

## 3. Mechanistic predictions tested against theory-free nulls

- URL: https://pmc.ncbi.nlm.nih.gov/articles/PMC3612644 (search-result text only; not opened)
  Title: "Model-free forecasting outperforms the correct mechanistic model for simulated and experimental data", PNAS
  (2013). Replies: https://arxiv.org/abs/1305.3544 ("Does 'model-free' forecasting really outperform the 'true'
  model?") and https://arxiv.org/abs/1307.5747 ("The 'true model' myth").
  Claim (search text): for noisy nonlinear ecological dynamics, a state-space-reconstruction forecast from one time
  series beat a correctly specified mechanistic model fitted with common methods. The reply attributes this to
  biased fitting under chaos and reports nearly unbiased estimates after a modified fit.
  Tag: RELATED. It is the nearest methodological precedent for scoring a mechanistic prediction against a fitted,
  model-free null. It implies that the severe null for Claim A is a fitted, kappa-aware predictor, not a no-change
  carry-over. The no-change random-walk analogue is already filed (2026-11-29 file, section 2).

No source found tests a predicted open-loop/feedback crossover against a theory-free null.

## 4. Data that could ground sigma

The definition being grounded is in ocmdp/envs/toy.py (ToyConfig.resistance_noise and step()): the per-quarter shock
to resistance has sd = sigma * sqrt(r (1 - r)), reflected into [-min(r, 1 - r), min(r, 1 - r)]. So sigma^2 is the
per-quarter process variance of the change in true prevalence, in units of r (1 - r), after the use-driven drift.
What an estimate needs is set out in the design file, section 7. In short: tested and resistant counts per unit and
period, not percentages; the unit's prescribing series; and a state-space fit that separates binomial sampling
variance from process variance. No source below reports such an estimate. Realistic sigma is not measured.

- URL: https://ukhsa-dashboard.data.gov.uk/antimicrobial-resistance/antimicrobial-resistance-in-ecoli-bacteraemia
  (opened, first part of the page)
  Exact claim: "Rolling monthly average percent of E. coli bacteraemia resistant to" co-amoxiclav, ciprofloxacin,
  gentamicin, piperacillin with tazobactam, amikacin, carbapenems and third-generation cephalosporins. "Monthly
  figures are shown as the first day of each month." "Data breakdowns are available for England, by UKHSA Region and
  by Integrated Care Board"; the filters also list NHS Trust and Sub-ICB. The chart runs September 2021 to
  September 2026, and the page was "Last updated on Thursday, 26 November 2026". It has Tabular data and Download
  tabs. In the part read, the length of the rolling window, isolate counts, file format and licence are not visible.
  A companion metric gives the percent of bacteraemia with susceptibility results by month
  (https://ukhsa-dashboard.data.gov.uk/metrics-documentation/antimicrobial-resistance-in-e-coli-bacteraemia-percent-of-resistance-testing-by-month,
  search text). The source is voluntary laboratory surveillance (SGSS), a live database (search text). Bacteriuria
  series by month and by setting also exist (search text).
  Tag: DATA. This is the best candidate found for a sub-annual, sub-national series near the model's quarterly step.
  An estimate needs the denominators and the rolling window undone. Whether counts are downloadable is not checked.

- URL: https://ecdc.europa.eu/en/about-us/networks/disease-networks-and-laboratory-networks/ears-net-data
  (search-result text only; not opened)
  Claim (search text): "Public access to descriptive data (maps, graphs and tables) are available through the ECDC
  Surveillance Atlas of Infectious Diseases." TESSy moved into EpiPulse in July 2023. Patient-level data are
  available on request to those who meet the criteria for confidential-data access (stated in a medRxiv preprint,
  https://www.medrxiv.org/content/10.1101/2023.09.24.23296060v1.external-links). The criteria were not found.
  Tag: DATA. Public data are annual and national, so they bound year-to-year variation, not quarterly noise.
  Isolate-level data with dates need an access request.

- URL: https://data.who.int/dashboards/amr/surveillance (search-result text only; not opened)
  Claim (search text, WHO news item of 25 September 2025): the GLASS-AMR dashboard "provides a comprehensive view of
  crude AMR data used to generate national, regional or global modelled estimates". Users "can also view time trends
  for selected countries and download datasets". The release covers over 23 million infection episodes from 110
  countries, territories and areas, 2016-2023. Use is subject to WHO's Terms and Conditions (not read).
  Tag: DATA. It is annual and national, with no quarterly resolution.

- URL: https://www.cdc.gov/hai/data/portal/AR-Patient-Safety-Portal.html (search-result text only; not opened)
  Claim (search text): national, regional and state-level resistance for 29 phenotypes from NHSN, presented "as they
  are reported to NHSN"; methodology and data dictionary at arpsp.cdc.gov/resources/. No bulk download was confirmed.
  Tag: DATA. Time resolution and access terms are not checked.

- URL: https://pmc.ncbi.nlm.nih.gov/articles/PMC8936496/ (opened)
  Title: "Analysis of multiple bacterial species and antibiotic classes reveals large variation in the association
  between seasonal antibiotic use and resistance", PLoS Biology (2022).
  Exact claims: isolate-level MICs from two Boston hospitals, January 2011 to May 2015, aggregated by calendar month:
  47,374 S. aureus, 130,407 E. coli and 27,178 K. pneumoniae isolates. Seasonal resistance amplitudes are modest,
  "ranging from a peak log2 (minimum inhibitory concentration, MIC) increase of 0.028 to 0.063 above the yearly
  average". "All relevant data are available at https://github.com/gradlab/use-resistance-seasonality." The article
  is CC BY. The repository's licence and whether it holds isolate-level rows are not stated on the page.
  Tag: DATA. It is the only source found with monthly, isolate-level hospital data and a public repository. Its
  amplitudes are in log2 MIC, not prevalence, and they measure deterministic seasonality, not process noise. The
  repository is not cloned or run; if wanted, it goes to a separate directory and is reviewed first.

- URL: https://www.frontiersin.org/articles/10.3389/fmicb.2023.1160224 (search-result text only; not opened)
  Claim (search text): irregular susceptibility records from more than 600 US farms, 2010-2021, converted into
  quarterly resistance proportions per pathogen, with SARIMA forecasts.
  Tag: DATA. These are veterinary quarterly series. SARIMA residual variances, if reported, are an upper bound on
  process noise (sampling noise included).

- URL: https://doi.org/10.1186/s13756-023-01302-3 (search-result text only; not opened)
  Claim (search text): a 2023 systematic review of dynamic regression (ARIMA or transfer-function) models linking
  hospital antimicrobial consumption to resistance, with monthly series and time lags. It cites the original
  hospital ARIMA and transfer-function papers (2000-2002).
  Tag: DATA. It is the route to published residual-variance estimates from monthly hospital series. None was read in
  this pass, so no variance figure is recorded.
