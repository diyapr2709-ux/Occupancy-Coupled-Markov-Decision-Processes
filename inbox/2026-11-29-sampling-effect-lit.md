# Sampling effect (temporal randomisation versus fixed per-period mix): prior-work search

Access date for every source below: 2026-11-29.

Claim searched: in r' = r + kappa*pi*(1-r) - delta*r with pi an exponentially weighted (memory lam), possibly delayed average of use, drawing the single ward drug each period at random from q lowers long-run average treatment failure compared with applying q as a fixed per-period mix. The second-order gain is sum_m q_m kappa b_m V_m lam / ((kappa q_m + delta)(1 - a_m lam)), with V_m = q_m(1-q_m)(1-lam)/(1+lam). It is zero at lam = 0, hump-shaped in lam, independent of delay, and depends only on class masses. Mechanism: cov(pi, r) acting through the (1-r) saturation. By causality, the first-order "use when low" term averages to zero.

Result: no PRE-EMPTS found among the sources opened. One source (Xu 2015) gives the opposite sign in a related continuous-time model.

## Sources opened

1. https://pmc.ncbi.nlm.nih.gov/articles/PMC5400377
   Beardmore, Pena-Miller, Gori, Iredell 2017, Mol Biol Evol 34(4):802-817.
   - Claim: defines mixing as "a stochastically fluctuating, knowledge-free strategy that can fluctuate in time but whose 'expected value'... is ... a constant, unchanging bias". Treats a noisy time-varying deployment protocol tau1(t) with E(tau1(t)) = alpha(t). Concludes that the performance distributions of cycling and mixing overlap, so neither is a priori better.
   - Tag: RELATED. Its framework allows temporally random deployment around a constant mean, but it does not isolate the effect of randomness at a fixed mean, and it does not discuss saturation or Jensen effects. Closest framing in the cycling literature.

2. https://pmc.ncbi.nlm.nih.gov/articles/PMC5454275
   Blanquart, Lehtinen, Fraser 2017, Proc R Soc B 284:20170679.
   - Claim: seasonal fluctuations in use give small fluctuations in resistance that lag use. Resistance integrates past selection with an exponential memory kernel. The model is linearised around the constant-use equilibrium.
   - Tag: RELATED. It is the first-order, memory-kernel analogue. The mean shift is zero by construction of the linearisation (my reading of the method, not stated in the paper). The claimed result is the second-order term this paper omits.

3. https://arxiv.org/abs/1506.02342
   Xu 2015/2016, "Global Threshold Dynamics of a Stochastic Differential Equation SIS Model".
   - Claim: the abstract states "the stochastic prevalence is bigger than the deterministic prevalence if the deterministic basic reproduction number" exceeds 2.
   - Tag: RELATED. Same bilinear saturating structure (SIS), but with white-noise forcing in continuous time, and it reports the opposite sign. This is counter-evidence that the sign depends on noise timing and calculus, which is the point the causality argument has to address.

4. https://strathprints.strath.ac.uk/id/eprint/29592
   Gray, Greenhalgh, Hu, Mao, Pan 2011, SIAM J Appl Math 71(3):876-902.
   - Claim: SDE SIS model perturbed by stochastic noise. Gives extinction and persistence conditions and a stationary distribution under persistence.
   - Tag: RELATED. Structural precedent. The abstract does not state the direction of the mean shift.

5. https://pure.psu.edu/en/publications/simple-models-of-antibiotic-cycling/
   Reluga 2005, Math Med Biol 22(2):187-208.
   - Claim: "the population's asymptotic growth rate is a monotonically increasing function of the oscillation period" (density-independent model). Monte Carlo suggests cycling seldom beats mixing much.
   - Tag: RELATED. A linear model in which temporal variation hurts. No randomised ward-level schedule.

6. https://pmc.ncbi.nlm.nih.gov/articles/PMC516561
   Bergstrom, Lo, Lipsitch 2004, PNAS 101(36):13285-13290.
   - Claim: mixing (per-patient random assignment, 50/50) beats scheduled cycling, because "at the scale relevant to bacterial populations, mixing imposes greater heterogeneity than does cycling".
   - Tag: RELATED. Random ward-level switching per period is not considered.

7. https://pmc.ncbi.nlm.nih.gov/articles/PMC4662347
   Roemhild, Barbosa, Beardmore, Jansen, Schulenburg 2015, Evol Appl 8(10):945-955.
   - Claim: in vitro, random versus regular sequential two-drug therapy, eight seasons of each drug per my count from the listed sequences. "The success of sequential therapy appears to be independent of the temporal regularity of drug exchange" (regular vs random P = 0.39, 0.59).
   - Tag: RELATED. Random is compared against periodic, not against a fixed mix, and the finding is a null.

8. https://pmc.ncbi.nlm.nih.gov/articles/PMC3048378
   Kouyos, Abel zur Wiesch, Bonhoeffer 2011, PLoS Comput Biol 7(3):e1001094.
   - Claim: informed switching (resistance-frequency-triggered) "clearly outperforms both mixing and periodic cycling" in a stochastic single-ward model. Mixing is described as random deployment. Random ward-level cycling is not tested.
   - Tag: BASELINE (ward-level feedback switching comparator for any empirical schedule comparison). A reference implementation was not checked.

9. https://pmc.ncbi.nlm.nih.gov/articles/PMC4072793
   Abel zur Wiesch, Kouyos, Abel, Viechtbauer, Bonhoeffer 2014, PLoS Pathog 10(6):e1004225.
   - Claim: meta-analysis plus models. Cycling is detrimental under strict regimens and successful under adjustable regimens. Periods are deterministic divisors of 1800 days. No random ward-level choice.
   - Tag: RELATED.

10. https://pmc.ncbi.nlm.nih.gov/articles/PMC8385374
    Uecker, Bonhoeffer 2021, J R Soc Interface 18:20210308.
    - Claim: review. Disagreement among protocol models stems from criteria, implementation and analysis. Random cycling, Jensen or convexity effects, and saturation explanations are not discussed.
    - Tag: RELATED.

11. https://pmc.ncbi.nlm.nih.gov/articles/PMC4227018
    van Duijn, Bonten 2014, Trials 15:277 (SATURN protocol).
    - Claim: cycling changes empiric treatment every 6 weeks; mixing changes with every new empiric course. Randomisation happens only of order at trial start. No random per-period arm.
    - Tag: RELATED.

12. https://manuscript.isc.ac/Inventory/49/833359.htm
    Meerkov 1980, IEEE TAC 25(4):755-762.
    - Claim: vibrational control introduces "vibrations (with zero mean value) of the dynamic system parameters" to modify system properties, and does not require measurements of deviations.
    - Tag: RELATED. Generic precedent that zero-mean parameter perturbation shifts average behaviour.

13. https://manuscript.isc.ac/inventory/49/853401.htm
    Bellman, Bentsman, Meerkov 1986, IEEE TAC 31(8):710-716.
    - Claim: vibrational stabilisability conditions for nonlinear systems under linear multiplicative vibrations.
    - Tag: RELATED. Same generic precedent.

14. https://arxiv.org/abs/2102.05813
    Morsky, Vural 2021.
    - Claim: pulsed and switching antibiotic environments in a stochastic Lotka-Volterra model can suppress infection while avoiding resistant mutants. The abstract states no same-mean random versus constant comparison.
    - Tag: RELATED.

15. https://ar5iv.labs.arxiv.org/html/2205.14790
    Papadigenopoulos, Caramanis, Shakkottai 2022 (recharging bandits).
    - Claim: (1-1/e) planning via randomized LP rounding plus interleaved (time-correlated) scheduling. Describes Immorlica-Kleinberg as a concave relaxation of play frequencies plus interleaved rounding. No explicit i.i.d. versus regular comparison.
    - Tag: RELATED.

16. http://export.arxiv.org/api/query?search_query=all:%22bandits%20with%20memory%22&max_results=20 (entry 2302.08345)
    Clerici, Laforgue, Cesa-Bianchi 2023, "Linear Bandits with Memory: from Rotting to Rising".
    - Claim: rewards depend on past actions in a window. Regret is measured against cycling policies.
    - Tag: RELATED. No randomised versus fixed-mix comparison.

17. http://export.arxiv.org/api/query?search_query=all:antibiotic%20AND%20(all:cycling%20OR%20all:rotation)%20AND%20(all:random%20OR%20all:stochastic)&sortBy=submittedDate&sortOrder=descending&max_results=50 (entry 1210.4074)
    "Persistent and susceptible bacteria with individual deaths".
    - Claim: compares fixed-time versus random-interval antibiotic injections for population elimination.
    - Tag: RELATED.

## Identified by search snippet only, not opened (no finding recorded)

- Bonhoeffer, Lipsitch, Levin 1997 PNAS
- Beardmore and Pena-Miller 2010 MBE 7(3) "Rotating antibiotics selects optimally..." (https://doaj.org/article/c9ddcaa47bf3406c9e79501e33efdf9d)
- Beardmore and Pena-Miller 2010 MBE 7(4) "Antibiotic cycling versus mixing" (https://doaj.org/article/9ef16cfd7cdf4f37af2722d7d278b996, fetch returned 403)
- Tepekule et al. 2017 PLoS Comput Biol (https://pmc.ncbi.nlm.nih.gov/articles/PMC5600366)
- Masterton 2005 JAC 55:1-5
- Jamieson-Lane, Friedrich, Blasius 2022 RSOS
- Gillespie 1973 Genet Res
- Kussell and Leibler 2005 Science
- Zames and Shneydor 1976 IEEE TAC
- Simchowitz and Foster 2020 (arXiv 2001.09576)
- Leqi et al. 2021 rebounding bandits (arXiv 2011.06741)
- "Switching Logistic Maps to Design Cycling Approaches Against Antimicrobial Resistance" (bioRxiv 2020.03.17.995928; fetches returned 429 and a bot wall)
- Kouyos et al. 2011 Proc R Soc B: not located; the two 2011 Kouyos papers found are in PLoS journals

## Not searched or not finished

- Markov jump linear systems and averaging of randomly switched bilinear systems
- LQR exploration-noise cost as an H2 norm (beyond the snippet above)
- Blocking and recovering bandits
- Jensen and logistic-selection results in population genetics (full texts)
- SIS models with Ornstein-Uhlenbeck or coloured-noise transmission (the search errored; this is the most likely place for a lam-dependence pre-emption)
- Clinical random-rotation trials beyond the SATURN protocol
