# Nichol 2015 reproduction targets and Mira 2015 landscape data

Accessed: 2026-12-05. Narrow pass, two items. Nothing downloaded, cloned or executed.
Quotes marked "fragment" are exact text split at a quote-length limit of the fetch tool;
nothing inside quotation marks is paraphrased. Text outside quotation marks is a
description, not a quote.

---

## Item 1. Nichol et al. 2015, PLoS Comput Biol 11(9): e1004493

- Title: "Steering Evolution with Sequential Therapy to Prevent the Emergence of Bacterial
  Antibiotic Resistance"
- URLs opened: https://pmc.ncbi.nlm.nih.gov/articles/PMC4567305 (HTML),
  https://www.ebi.ac.uk/europepmc/webservices/rest/PMC4567305/fullTextXML (JATS XML),
  https://journals.plos.org/ploscompbiol/article?id=10.1371/journal.pcbi.1004493 (text
  only; tables are not in the page text there). DOI: https://doi.org/10.1371/journal.pcbi.1004493
- Tag: **BASELINE** (reproduction target for claims-ladder rung 1).
- One-line reason: a published, fully tabulated, code-released drug-sequencing result on
  an empirical 15-drug, 16-genotype landscape. It is a natural rung-1 reproduction
  target. It is not an RL method and does not pre-empt the OC-SAC claim.
- Exact claim (Results): "We found that steering with a single drug increased the
  likelihood of the most resistant genotype emerging in 57.3% of cases and decreased the
  likelihood in 29.8% of cases." (assembled from two consecutive fragments)

### Model (quoted from the XML)

- Landscape (Eq 2): f:\{0,1\}^N \rightarrow \mathbb{R}^{\geq 0}. For the E. coli data,
  N = 4 and fitness is "empirically determined by average growth rates of specific
  strains under different drugs" (fragment).
- SSWM: built on the "Strong Selection Weak Mutation (SSWM) model derived by Gillespie"
  (fragment). The population is isogenic and is successively replaced by a fitter
  one-mutation neighbour.
- Transition rule (Eq 3), preceded by "we can define a transition matrix P = [ℙ(i → j)]"
  "for a time–homogeneous absorbing Markov Chain by setting, for i ≠ j," (fragments):

  ```
  P(i -> j) = (f(j) - f(i))^r / sum_{g in {0,1}^N, Ham(i,g)=1, f(g)-f(i)>0} (f(g) - f(i))^r
                  if f(j) > f(i) and Ham(i,j) = 1
            = 0   otherwise
  ```
  The Eq 3 LaTeX was transcribed from MathML by the fetch tool. The PMC HTML rendering
  of the denominator condition was garbled; the XML transcription above is the clean one.
- Eq 4 is the self-transition: a local optimum stays put with probability 1. Text:
  "If the population has a genotype corresponding to a local optimum of the fitness
  landscape at time t" ... "we define the probability of a local optimum population
  genotype remaining unchanged as 1" (fragments). The ellipsis marks words not returned.
- The exponent r: "Here the parameter r ≥ 0 determines the extent to which the fitness
  increase of a mutation" "affects its likelihood of determining the next population
  genotype." "In the case r = 0, we have the random move SSWM model" "in the limit
  r → ∞ we have the steepest gradient ascent SSWM model" "for r = 1 we have probability
  proportional to fitness increase" (fragments).
- Fitness ties (the only tie rule stated in the paper): "In the case f(i) = f(j) the
  mutation is neutral and, under the assumptions of SSWM, cannot fix." This follows from
  the strict f(j) > f(i) condition in Eq 3.
- Initial distribution: "We begin by supposing that we do not know the initial
  population genotype." "We model this situation by taking as our prior population
  distribution μ = [1/2^N,…,1/2^N]" "specifying that each genotype is equally likely to
  constitute the starting population." (fragments)
- Sequential drugs: "provided a drug is applied for sufficiently long to ensure that the
  disease population reaches evolutionary equilibrium" "we can explore the effects of
  applying multiple drugs sequentially by considering the matrices" "P* for the
  associated fitness landscapes." (fragments). Eq 7 is μ* = μ(0)P*. The text returned
  to me gives no explicit product formula for a sequence; the composition μ P*_1 P*_2 ...
  is implied, not quoted.
- Parameter used in Tables 1 and 3: r = 0 (both table footnotes, quoted below).

### Table 1 (exact; identical in PMC HTML and Europe PMC XML)

Caption: "Steering sequences which minimize the probability of evolution to the highest peak
of the landscape."

| Final drug | # of Peaks | Fittest peak genotype | Prob. (no steering) | Best single steering drug | Prob. | Best ordered pair | Prob. | Best ordered triple | Prob. |
|---|---|---|---|---|---|---|---|---|---|
| Ampicillin (AMP) | 3 | 1111 | 0.62 | CPR | 0.25 | AMP → CPR | 0.0 | - | - |
| Amoxicillin (AMX) | 2 | 1101 | 0.75 | CTX | 0.62 | SAM → CPR | 0.51 | CRO → SAM → CPR | 0.51 |
| Cefaclor (CEC) | 3 | 0011 | 0.19 | SAM | 0.0 | - | - | - | - |
| Cefotaxime (CTX) | 4 | 1111 | 0.17 | CPR | 0.04 | AMP → CPR | 0.0 | - | - |
| Ceftizoxime (ZOX) | 2 | 0111 | 0.86 | AMX | 0.81 | SAM → AMX | 0.75 | CEC → CPR → AMC | 0.75 |
| Cefuroxime (CXM) | 2 | 0111 | 0.56 | AMC | 0.33 | CXM → AMC | 0.19 | AMC → CXM → AMC | 0.11 |
| Ceftriaxone (CRO) | 4 | 1111 | 0.28 | CEC | 0.20 | TZP → CEC | 0.05 | AMC → TZP → CEC | 0.0 |
| Amoxicillin+Clav (AMC) | 2 | 1101 | 0.67 | CXM | 0.39 | AMC → CXM | 0.23 | CXM → AMC → CXM | 0.13 |
| Ceftazidime (CAZ) | 3 | 0110 | 0.39 | TZP | 0.08 | AMC → TZP | 0.0 | - | - |
| Cefotetan (CTT) | 5 | 0111 | 0.18 | AMC | 0.0 | - | - | - | - |
| Ampicillin+Sulbactam (SAM) | 1 | 1111 | 1.0 | * | 1.0 | * | 1.0 | * | 1.0 |
| Cefprozil (CPR) | 3 | 0101 | 0.25 | AMP | 0.0 | - | - | - | - |
| Cefpodoxime (CPD) | 2 | 1111 | 0.81 | CRO | 0.74 | CTX → FEP | 0.57 | SAM → CEC → CRO | 0.50 |
| Piperacillin+Tazobactam (TZP) | 2 | 0101 | 0.80 | CTT | 0.72 | CTT → CTT | 0.72 | CTX → FEP → CTT | 0.68 |
| Cefepime (FEP) | 4 | 1111 | 0.48 | CTX | 0.39 | CAZ → CEC | 0.36 | CAZ → CEC → CTX | 0.33 |

Footnotes (description; not returned verbatim): "-" means a shorter steering set already
reaches probability 0, so longer sets are not listed. "*" means the SAM landscape is
single-peaked, so steering cannot change it. Quoted from the footnote: "In all
experiments the initial population distribution is taken as μ = [1/2^N,…,1/2^N] and
r = 0."

Probabilities are printed to two decimals. A reproduction tolerance therefore cannot be
tighter than ±0.005 per cell.

### Table 3 (exact; identical in PMC HTML and Europe PMC XML)

Caption: "Analysis of all possible steering sequences of length one, two and three."

| Final drug | # of single steering drugs better (*/15) | # of single steering drugs worse (*/15) | # of steering pairs better(*/225) | # of steering pairs worse (*/225) | # of steering triples better (*/3375) | # of steering triples worse (*/3375) |
|---|---|---|---|---|---|---|
| Ampicillin (AMP) | 7 (46.7%) | 7 (46.7%) | 97 (43.1%) | 126 (56.0%) | 1373 (40.7%) | 1998 (59.2%) |
| Amoxicillin (AMX) | 5 (33.3%) | 9 (60.0%) | 60 (26.7%) | 164 (72.9%) | 787 (23.3%) | 2578 (76.4%) |
| Cefaclor (CEC) | 9 (60.0%) | 5 (33.3%) | 132 (58.7%) | 88 (39.1%) | 2087 (61.8%) | 1264 (37.5%) |
| Cefotaxime (CTX) | 4 (26.7%) | 10 (66.7%) | 67 (29.8%) | 155 (68.9%) | 989 (29.3%) | 2335 (69.2%) |
| Ceftizoxime (ZOX) | 2 (13.3%) | 12 (80.0%) | 31 (13.8%) | 193 (85.8%) | 444 (13.2%) | 2930 (86.8%) |
| Cefuroxime (CXM) | 5 (33.3%) | 9 (60.0%) | 95 (42.2%) | 128 (56.9%) | 1486 (43.5%) | 1885 (55.9%) |
| Ceftriaxone (CRO) | 5 (33.3%) | 9 (60.0%) | 61 (27.1%) | 163 (72.4%) | 810 (24.0%) | 2564 (76.0%) |
| Amoxicillin +Clav (AMC) | 7 (46.7%) | 7 (46.7%) | 99 (44.0%) | 124 (55.1%) | 1428 (42.3%) | 1943 (57.6%) |
| Ceftazidime (CAZ) | 4 (26.7%) | 10 (66.7%) | 76 (33.8%) | 147 (65.3%) | 1218 (36.1%) | 2153 (63.8%) |
| Cefotetan (CTT) | 4 (26.7%) | 10 (66.7%) | 58 (25.8%) | 166 (73.8%) | 843 (25.0%) | 2531 (75.0%) |
| Ampicillin +Sulbactam (SAM) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) |
| Cefprozil (CPR) | 7 (46.7%) | 7 (46.7%) | 113 (50.2%) | 110 (48.9%) | 1703 (50.5%) | 1668 (49.4%) |
| Cefpodoxime (CPD) | 3 (20.0%) | 11 (73.3%) | 26 (11.6%) | 195 (86.7%) | 282 (8.4%) | 3077(91.2%) |
| Piperacillin +Tazobactam (TZP) | 2 (13.3%) | 12 (80.0%) | 11 (5.9%) | 213 (94.7%) | 81 (2.4%) | 3293 (97.6%) |
| Cefepime (FEP) | 3 (20.0%) | 11 (73.3%) | 34 (15.1%) | 190 (84.4%) | 402 (11.9%) | 2972 (88.1%) |
| Overall | 67 (29.8%) | 129 (57.3%) | 960 (28.4%) | 2162 (64.1%) | 13933 (27.5%) | 33200 (65.6%) |
| Overall (Without steering for SAM) | 67 (31.9%) | 129 (61.4%) | 960 (30.5%) | 2162 (68.6%) | 13933 (29.5%) | 33200 (70.3%) |

Footnote (exact, consecutive fragments): "For each of the 15 antibiotics we calculated the
probability evolution to the most resistant genotype to that drug" "when that drug is
applied to a population first primed by a single, ordered pair or ordered triple of
drugs." "This table shows the number of priming singles, pairs and triples which improve
or worsen the likelihood of" "evolution to that most highly resistant genotype." "We
allowed steering drugs to appear multiple times in the combination and also allowed the
final drug" "to appear as a steering drug." "In each case the initial population was
given by μ = [1/2^N,…,1/2^N] and r = 0." "As the SAM landscape is single-peaked no
combination of steering drugs will improve or worsen the outcome." "As such, we have
computed the overall numbers both with and without the contribution of the SAM row."

Denominators implied by the headers: overall 225 singles, 3375 pairs, 50625 triples (15
final drugs x 15^k sequences). Without SAM: 210, 3150, 47250. Checks: 67/210 = 31.9%,
960/3150 = 30.5%, 13933/47250 = 29.5%, 33200/47250 = 70.3%.

Inconsistencies in the source. Both renderings print these cells identically, so they
are in the published table, not extraction errors.
1. CXM, triples better: printed "1486 (43.5%)", but 1486/3375 = 44.0%. 43.5% of 3375
   is about 1468. Which number is the typo cannot be decided from the paper. The column
   sums to 13933 with 1486, matching the Overall row.
2. TZP, pairs better: printed "11 (5.9%)", but 11/225 = 4.9%. The column sums to 960
   with 11, matching the Overall row.
3. Triples worse column: the 15 per-drug cells sum to 33191, but the Overall row prints
   33200 (difference 9). Every per-drug percentage in that column matches its own count,
   and 33191/50625 and 33200/50625 both round to 65.6%. Which figure is wrong cannot be
   decided from the paper.
A reproduction should report its counts against each printed cell and flag these three.
It should not adjust to match either reading.

### Tie rule for "increase" / "better"

The paper gives no numerical tolerance or strictness rule for counting a sequence as
better (decreased probability) or worse (increased probability). The footnote says only
"improve or worsen the likelihood". Better + worse falls short of the denominator in
most rows. Example: AMP singles 7 + 7 = 14 of 15; overall singles 67 + 129 = 196 of 225.
So some sequences fall in an unnamed third bucket, presumably unchanged probability, but
the paper does not say so. A reproduction has to fix its own tie tolerance beforehand.
The counts may be sensitive to it, because Eq 3 at r = 0 produces exact rational
probabilities, and ties are likely exact.

### r sensitivity (exact fragments)

- "each of these values are changed by less than 2% for r = 1."
- r → ∞: "56.0%, 68.1% and 71.2% of singles, doubles and triples (respectively) of
  steering drugs increased the likelihood" (fragment). The same sentence gives 22.2%,
  20.0% and 19.2% as the proportions that decreased it; that part was returned as a
  description, not verbatim.
- The text returned to me does not say whether "these values" means the Table 3
  percentages or the Table 1 probabilities.

### Arena check (counts quoted by two arena proposals)

Proposal figures, checked against the printed Table 3 Overall row:
- Increase (column "worse"): 129 of 225 singles is CONFIRMED. 2162 pairs is CONFIRMED
  (denominator 3375). 33,200 triples is CONFIRMED as the printed Overall (denominator
  50625), with the caveat that the per-drug cells sum to 33,191 (inconsistency 3 above).
- Decrease (column "better"): 67, 960 and 13,933 are CONFIRMED (denominators 225, 3375,
  50625; the per-drug cells sum to these).
- Correction to wording: only the singles carry "of 225". Pairs are of 3375 and triples
  of 50625. Without SAM the denominators are 210, 3150 and 47250. Do not attach "of 225"
  to the pair or triple counts.

### Licence (correction to the brief)

Not CC BY. The XML `<license>` element links https://creativecommons.org/publicdomain/zero/1.0/
(CC0). Its text, fragment: "This is an open-access article distributed under the terms
of the Creative Commons Public Domain declaration". PLOS page fragment: "This is an open
access article, free of all copyright".

### Code and data (as stated; not opened, not cloned)

- "An implementation of the model presented here, along with the code used to generate
  the results, is available from" https://github.com/Daniel-Nichol/EvolutionarySteering
  (fragment and link as printed).
- Archived DOI as stated: 10.5281/zenodo.27481.
- "The authors confirm that all data underlying the findings are fully available without
  restriction." Landscape data are cited to Mira et al., doi 10.1371/journal.pone.0122283.
- The repository's licence and contents were not checked in this pass.

### Strongest-version note (BASELINE)

This is a reference implementation from the authors, with exact parameters (r = 0,
uniform μ, the Mira landscapes). There is nothing to tune. The strongest version is an
exact reproduction of Tables 1 and 3.

---

## Item 2. Mira et al. 2015, PLoS ONE 10(5): e0122283

- Title: "Rational Design of Antibiotic Treatment Plans: A Treatment Strategy for Managing
  Evolution and Reversing Resistance". Authors as listed on the article page.
- URLs opened: https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0122283
  (tables are images there), https://www.ebi.ac.uk/europepmc/webservices/rest/PMC4422678/fullTextXML
  (PMC4422678; tables as XML cells), correction notice
  https://www.ebi.ac.uk/europepmc/webservices/rest/PMC4581688/fullTextXML (PLoS ONE
  10(9): e0139387). DOI: https://doi.org/10.1371/journal.pone.0122283
- Tag: **DATA**.
- One-line reason: the empirical 15-drug by 16-genotype TEM growth-rate landscape behind
  Nichol 2015. Table 4 is machine-readable as JATS XML cells.
- Exact claim (Table 4 caption): "Average Growth Rates (x 10–3): the rows are the
  fitness landscapes."

### Drugs (Table 3, "β-lactam Antibiotics used for this study.", XML cells, exact)

| β-lactam Antibiotic | FDA approval | Antibiotic Group |
|---|---|---|
| Ampicillin (AMP) | 1963 | Aminopenicillin |
| Amoxicillin (AM) | 1972 | Aminopenicillin |
| Cefaclor (CEC) | 1979 | Cephalosporin |
| Cefotaxime (CTX) | 1981 | Cephalosporin |
| Ceftizoxime (ZOX) | 1983 | Cephalosporin |
| Cefuroxime (CXM) | 1983 | Cephalosporin |
| Ceftriaxone (CRO) | 1984 | Cephalosporin |
| Amoxicillin + Clavulanic acid (AMC) | 1984 | Penicillin derivative + β-Lactamase inhibitor |
| Ceftazidime (CAZ) | 1985 | Cephalosporin |
| Cefotetan (CTT) | 1985 | Cephalosporin |
| Ampicillin + Sulbactam (SAM) | 1986 | Penicillin derivative + β-Lactamase inhibitor |
| Cefprozil (CPR) | 1991 | Cephalosporin |
| Cefpodoxime (CPD) | 1992 | Cephalosporin |
| Pipercillin + Tazobactam (TZP) | 1993 | Penicillin derivative + β-Lactamase inhibitor |
| Cefepime (FEP) | 1996 | Cephalosporin |

Notes: Mira abbreviates amoxicillin as "AM"; Nichol uses "AMX". "Pipercillin" is the
source's spelling.

Source's own classes and sizes (column "Antibiotic Group"; counted from the table):
- Aminopenicillin: 2 (AMP, AM)
- Cephalosporin: 10 (CEC, CTX, ZOX, CXM, CRO, CAZ, CTT, CPR, CPD, FEP)
- Penicillin derivative + β-Lactamase inhibitor: 3 (AMC, SAM, TZP)

The source gives no cephalosporin generation and no other grouping. Any finer split
(for example by generation) would be ours, not the source's.

Concentrations are given in the figure captions. The correction notice changes AMP to
"2,048 μg/mL" (originally 256 μg/ml) and TZP to "Pipercillin 12 μg/mL Tazobactam 8
μg/mL". Use the corrected values.

### 16 TEM genotypes (Table 2, "Variant Genotypes Created, Binary Codes, Substitutions and (Names of Genotypes Identified in Clinical Isolates).", XML cells)

Bit order is M69L, E104K, G238S, N276D.

| Substitutions | Binary code | Substitutions (clinical name) |
|---|---|---|
| 0 | 0000 | No substitutions, (TEM-1) |
| 1 | 1000 | M69L, (TEM-33) |
| 1 | 0100 | E104K, (TEM-17) |
| 1 | 0010 | G238S, (TEM-19) |
| 1 | 0001 | N276D, (TEM-84) |
| 2 | 1100 | M69L, E104K, (Not identified) |
| 2 | 1010 | M69L, G238S, (Not identified) |
| 2 | 1001 | M69L, N276D, (TEM-35) |
| 2 | 0110 | E104K, G238S, (TEM-15) |
| 2 | 0101 | E104K, N276D, (Not identified) |
| 2 | 0011 | G238S, N276D, (Not identified) |
| 3 | 1110 | M69L, E104K, G238S, (Not identified) |
| 3 | 1101 | M69L, E104K, N276D, (Not Identified) |
| 3 | 1011 | M69L, G238S, N276D, (Not identified) |
| 3 | 0111 | E104K, G238S, N276D, (Not identified) |
| 4 | 1111 | M69L, E104K, G238S, N276D, (TEM-50) |

### Growth-rate landscape: machine-readable status

- Table 4 is an XML `<table>` with `<td>` cells in the PMC/Europe PMC JATS XML
  (PMC4422678). On the PLOS article page it is an image. The caption is "Average Growth
  Rates (x 10–3)", with no footnote and no unit beyond that scale. Values are means;
  standard errors are not tabulated.
- There is no supplementary data table (no S-Table, CSV or XLS). Supplementary files:
  S1 Fig (TIFF, locus model) and S1 to S8 Files (TXT). S1 and S2 are "EPM Prepare" and
  "CPM Prepare", described as converting growth rate averages into data matrices. S3 and
  S4 are run inputs; S5 to S8 are path outputs. File names: pone.0122283.s001.tiff to
  pone.0122283.s009.txt. None of them were opened or downloaded.
- Replicates: one fetch of the PLOS page reported 12 replicates per genotype per
  antibiotic. A second fetch of the XML Methods did not find a replicate count. Treat
  this as unconfirmed.
- Measurement (description of the Methods): OD600 read every 20 min for 22 h at 25.1 °C;
  growth rate estimated by the GrowthRates program by regression over the exponential
  phase.
- Table 4 values were extracted from the XML twice, in different layouts, and agreed
  cell for cell. Cross-check: the per-drug argmax genotype of these values equals
  Nichol's Table 1 "fittest peak genotype" for all 15 drugs. These values are recorded
  here as gathered material only. Before any code uses them, parse them from the XML
  directly rather than from this note.

Average growth rates (x 10^-3), rows = drugs, columns = genotypes, as printed:

```
,0000,1000,0100,0010,0001,1100,1010,1001,0110,0101,0011,1110,1101,1011,0111,1111
AMP,1.851,1.570,2.024,1.948,2.082,2.186,0.051,2.165,2.033,2.198,2.434,0.088,2.322,0.083,0.034,2.821
AM,1.778,1.720,1.448,2.042,1.782,1.557,1.799,2.008,1.184,1.544,1.752,1.768,2.247,2.005,0.063,2.047
CEC,2.258,0.234,2.396,2.151,1.996,2.150,2.242,0.172,2.230,1.846,2.648,2.640,0.095,0.093,0.214,0.516
CTX,0.160,0.185,1.653,1.936,0.085,0.225,1.969,0.140,2.295,0.138,2.348,0.119,0.092,0.203,2.269,2.412
ZOX,0.993,1.106,1.698,2.069,0.805,1.116,1.894,1.171,2.138,2.010,2.683,1.103,1.105,0.681,2.688,2.591
CXM,1.748,0.423,2.940,2.070,1.700,2.024,1.911,1.578,2.918,2.173,1.938,1.591,1.678,2.754,3.272,2.923
CRO,1.092,0.830,2.880,2.554,0.287,1.407,3.173,0.540,2.732,0.656,3.042,2.740,0.751,1.153,0.436,3.227
AMC,1.435,1.417,1.672,1.061,1.573,1.377,1.538,1.351,0.073,1.625,1.457,1.307,1.914,1.590,0.068,1.728
CAZ,2.134,0.288,2.042,2.618,2.656,2.630,1.604,0.576,2.924,2.756,2.688,2.893,2.677,1.378,0.251,2.563
CTT,2.125,3.238,3.291,2.804,1.922,0.546,2.883,2.966,3.082,2.888,0.588,3.193,3.181,0.890,3.508,2.543
SAM,1.879,2.198,2.456,0.133,2.533,2.504,2.308,2.570,0.083,2.437,0.094,2.528,3.002,2.886,0.094,3.453
CPR,1.743,1.553,2.018,1.763,1.662,0.223,0.165,0.256,2.042,2.050,1.785,1.811,0.239,0.221,0.218,0.288
CPD,0.595,0.432,1.761,2.604,0.245,0.638,2.651,0.388,2.910,1.471,3.043,0.963,0.986,1.103,3.096,3.268
TZP,2.679,2.709,3.038,2.427,2.906,2.453,0.172,2.500,2.528,3.309,0.141,0.609,2.739,0.093,0.143,0.171
FEP,2.590,2.067,2.440,2.393,2.572,2.735,2.957,2.446,2.652,2.808,2.832,2.796,2.863,2.633,0.611,3.203
```

### Licence

"© 2015 Mira et al. This is an open access article distributed under the terms of the
Creative Commons Attribution License" (fragment), link http://creativecommons.org/licenses/by/4.0/
(CC BY 4.0). Data Availability: "All relevant data are within the paper and its
Supporting Information files."
