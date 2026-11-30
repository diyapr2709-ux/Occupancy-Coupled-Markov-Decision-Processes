# Claim S: prior work on randomised drug draw vs fixed-share mix with cross-resistance

Access date for every entry: 2026-11-29.

Claim searched: each period a ward draws one drug at random from a fixed mix, independently across periods. Selection pressure on each mechanism is a delayed, exponentially filtered (memory lam) occupancy of past use, mapped through a nonnegative cross-resistance matrix C in [0,1]. Resistance per mechanism saturates (r' = r + kappa pi (1 - r) - delta r). A drug fails with probability 1 - prod_j (1 - C_aj r_j). Compared with applying the mix as a fixed share: (i) with one mechanism per drug or comonotone columns of C, randomisation never raises long-run failure (Harris/FKG); (ii) with anti-correlated columns (two drugs each selecting the other's mechanism with weight rho), randomisation raises failure at lam = 0 through negative covariance between mechanisms' resistances under the product failure law; (iii) to second order this requires lam < 1/(2 + min_j a_j) <= 1/2; (iv) the sign of the fluctuation effect is therefore set by memory and cross-resistance structure.

No PRE-EMPTS found among sources opened. Several high-priority sources could not be opened (see last section); the search is not complete.

## Opened sources

### Beardmore, Peña-Miller, Gori, Iredell 2017, Mol Biol Evol, "Antibiotic Cycling and Antibiotic Mixing: Which One Best Mitigates Antibiotic Resistance?"
- URL: https://pmc.ncbi.nlm.nih.gov/articles/PMC5400377/
- Exact claim (from page): mixing is "a stochastically fluctuating, knowledge-free strategy" with constant bias; "Mixing results in no correlation, in time or across patients, in the drugs used for treatment"; "neither cycling or mixing is a priori better than the other". Toy model assumes "no AB cross resistance"; ODE model "makes no explicit reference to mechanisms of drug resistance evolution"; agent-based model includes multidrug resistance.
- Tag: RELATED
- Reason: closest framing of random fixed-bias drug draw versus deterministic schedules, but no cross-resistance matrix in the analysed toy model, no product failure readout, no memory-dependent sign result.

### Kouyos, Abel zur Wiesch, Bonhoeffer 2011, PLoS Comput Biol, "Informed Switching Strongly Decreases the Prevalence of Antibiotic Resistance in Hospital Wards"
- URL: https://pmc.ncbi.nlm.nih.gov/articles/PMC3048378/
- Exact claim (from page): mixing is "the random deployment of drugs" at fixed frequency M (default 0.5); four genotypes including doubly resistant AB; the informed-switching benefit is "essentially a stochastic phenomenon taking advantage of the small population sizes"; in a deterministic version the informed strategy gives no substantial improvement over mixing. No code repository mentioned on the page.
- Tag: BASELINE
- Reason: informed switching is a published, parameterised stewardship heuristic (frequency-informed switching) that beats random mixing and periodic cycling in a stochastic ward model; no reference implementation located. It does not compare random draw with a deterministic fixed share, and treats double resistance as a genotype rather than a cross-resistance matrix.

### Uecker, Bonhoeffer 2021, J R Soc Interface, "Antibiotic treatment protocols revisited: the challenges of a conclusive assessment by mathematical modelling"
- URL: https://pmc.ncbi.nlm.nih.gov/articles/PMC8385374/
- Exact claim (from page): mixing is "a fraction of patients can receive each drug", fractions "identical for all compartments and constant in time"; "Stochastic models are therefore a priori more appropriate than deterministic implementations"; cross-resistance is not used as a concept (double resistance via rate nu_AB); no Jensen-type or covariance discussion.
- Tag: RELATED
- Reason: review of twenty years of cycling/mixing models; does not separate random per-period draw from deterministic fixed share, and reports no sign result of the kind claimed. Useful as evidence the distinction is not treated in the hospital-protocol literature it covers.

### Roemhild, Barbosa, Beardmore, Jansen, Schulenburg 2015, Evol Appl, "Temporal variation in antibiotic environments slows down resistance evolution in pathogenic Pseudomonas aeruginosa"
- URL: https://pmc.ncbi.nlm.nih.gov/articles/PMC4662347/
- Exact claim (from page): "Regular and random sequential treatment protocols equally suppressed bacterial growth over time" (P = 0.3871 and 0.5934); weak indications of asymmetric collateral sensitivity; cross-resistance discussed as arising sequentially by distinct mechanisms.
- Tag: RELATED
- Reason: experimental random vs regular switching with cross-resistance present; no model and no memory- or structure-dependent sign.

### Kitahara, Horsthemke, Lefever, Inaba 1980, Prog Theor Phys 64(4):1233-1247, "Phase diagrams of noise induced transitions: exact results for a class of external coloured noise"
- URL: https://difusion.ulb.ac.be/vufind/Record/ULB-DIPOT:oai:dipot.ulb.ac.be:2013/134058/TOC
- Exact claim (catalogue abstract): steady-state distribution under two-level Markovian (dichotomous) noise; phase transitions as noise intensity and correlation time vary; explicit results for the Verhulst model and a population-genetics model, compared with white noise.
- Tag: RELATED
- Reason: closest physics analogue of "noise correlation time changes the qualitative fluctuation effect" in a saturating (logistic) model, but single variable, no cross-coupled mechanisms, no product readout, no randomised-vs-fixed-mix comparison. Full text not read.

### Ripa, Lundberg 1996, Proc R Soc B 263:1751-1753, "Noise colour and the risk of population extinctions"
- URL: https://lup.lub.lu.se/record/fd6bb773-ebda-42a6-9020-83b10f4e2b09
- Exact claim (record abstract): noise autocorrelation strongly changes extinction estimates; red noise lowers extinction risk as autocorrelation increases; estimates "significantly dependent on model structure".
- Tag: RELATED
- Reason: noise colour changes the size and direction of fluctuation effects in single-species models; no cross-coupled mechanisms or product readout; the record itself does not state a sign reversal set by memory.

### arXiv 1210.4074, Zucca 2012, "Persistent and susceptible bacteria with individual deaths"
- URL: http://export.arxiv.org/api/query?search_query=all:antibiotic+AND+(all:random+OR+all:stochastic)+AND+(all:switching+OR+all:sequence+OR+all:cycling)&sortBy=submittedDate&sortOrder=descending&max_results=50
- Exact claim (feed abstract): antibiotic injections at fixed deterministic times versus random times.
- Tag: RELATED
- Reason: random vs deterministic timing for one drug; no cross-resistance.

### arXiv 1109.5132, Garet 2011, "Bacterial persistence: a winning strategy?"
- URL: same arXiv query as above
- Exact claim (feed abstract): deterministic vs random antibiotic killing times in stochastic persistence models.
- Tag: RELATED
- Reason: single drug, timing randomness only.

### arXiv 2510.01808, Molina-Hernández 2025, "Optimization of sequential therapies to maximize extinction of resistant bacteria through collateral sensitivity"
- URL: https://arxiv.org/abs/2510.01808 (found via the arXiv query above)
- Exact claim (feed abstract): stochastic four-genotype model, two drugs with collateral sensitivity; optimal fixed switching periods; Pareto front between extinction and resistance.
- Tag: RELATED
- Reason: fixed periods only; no random-draw comparison.

### arXiv 1301.5656, Goulart 2013, "Designing antibiotic cycling strategies by determining and understanding local adaptive landscapes"
- URL: https://arxiv.org/abs/1301.5656 (found via the arXiv query above)
- Exact claim (feed abstract): alternating structurally similar beta-lactams restores susceptibility.
- Tag: RELATED
- Reason: cross-resistance landscape, no random-vs-fixed analysis.

### arXiv 2102.05813, Morsky 2021, "Suppressing evolution through environmental switching"
- URL: https://arxiv.org/abs/2102.05813 (found via the arXiv query above)
- Exact claim (feed abstract): pulsed environment switching can suppress resistance in a stochastic competition model.
- Tag: RELATED
- Reason: no cross-resistance, no random-vs-fixed mix.

### arXiv 1905.01470, Wang 2019, "Evolving generalists via dynamic sculpting of rugged landscapes"
- URL: http://export.arxiv.org/api/query?search_query=all:antibiotic+AND+all:cross-resistance+AND+(all:cycling+OR+all:mixing)&sortBy=submittedDate&sortOrder=descending&max_results=50
- Exact claim (feed abstract): slowly cycling, tunably related and temporally correlated environments; generalists most likely at intermediate ruggedness and relatedness.
- Tag: RELATED
- Reason: environment relatedness and temporal correlation matter, but no product failure law or random-vs-fixed comparison.

## Located but not opened (no tag assigned; pages returned 403 or only search snippets were seen)

- Beardmore, Peña-Miller 2010, Math Biosci Eng 7(3):527-552, "Rotating antibiotics selects optimally against antibiotic resistance, in theory". https://ore.exeter.ac.uk/repository/handle/10871/8701 , https://doaj.org/article/c9ddcaa47bf3406c9e79501e33efdf9d , https://core.ac.uk/download/12827477.pdf (all 403). Snippet only: earlier theory suggested routine rotation may give more resistance than random deployment; control-theoretic relaxed rotations approach the optimum. Highest-priority unopened source.
- Peña-Miller, Beardmore 2010, Math Biosci Eng 7(4):923-933, "Antibiotic cycling versus mixing: the difficulty of using mathematical models to definitively quantify their relative merits". https://ore.exeter.ac.uk/repository/handle/10871/8681 , https://core.ac.uk/download/77033125.pdf (403). Snippet only: performance distributions of mixing and cycling overlap; random per-patient assignment not thereby optimal.
- Ruokolainen, Lindén, Kaitala, Fowler 2009, TREE 24(10), doi 10.1016/j.tree.2009.04.009. https://cronfa.swan.ac.uk/Record/cronfa14880 . Snippet only: reddening raises (lowers) fluctuation amplitude in under- (over-) compensatory populations.
- Chesson storage effect: only search results seen (https://en.wikipedia.org/wiki/Storage_effect , https://arxiv.org/pdf/2201.06691v1); not opened.
- Karlin, Lieberman 1974, Theor Popul Biol 6(3):355, one-locus two-allele random selection; https://cris.haifa.ac.il/en/publications/temporal-fluctuations-in-selection-intensities-case-of-small-popu/ seen only as a search hit. Gillespie multilocus not found.
- Joag-Dev, Proschan 1983, Ann Statist 11(1):286-295, https://projecteuclid.org/euclid.aos/1176346079 ; search snippet only (negative association, multinomial keyword).
- Altman, Gaujal, Hordijk 2000, JACM 47:752-775, "Balanced sequences and optimal routing"; https://dblp.org/rec/journals/mor/AltmanGH00.html seen only as a search hit. Hajek 1985 not searched.
- Bergstrom, Lo, Lipsitch 2004 and Tepekule et al. 2017 (https://pmc.ncbi.nlm.nih.gov/articles/PMC5600366/) seen only in search results.
