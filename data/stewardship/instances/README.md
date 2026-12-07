# OC-MDP instance proposals from the stewardship aggregates

Built by `experiments/data/stewardship_instances.py` from the tables under `data/stewardship/`, under
the rule fixed in decisions/2026-12-05-stewardship-data.md before any value was read. They are
proposals for the instance family, not preregistered instances: a run on any of them is a dev
diagnostic until a preregistration names it.

**Rule in brief.**

* Mechanisms are the ATC fourth-level groups of the panel (cephalosporins by generation, quinolones
  by generation), or the trial's rotation groups for the SATURN proposal.
* `cross_resistance[a][j]` = 1 when drug a is in group j; otherwise the pooled conditional
  co-resistance P(R_a | R_b, b in j) = sum_b n(R_a and R_b) / sum_b n(R_b) over NCBI Pathogen
  Detection human clinical isolates tested for both, when the denominator is at least
  `min_denominator` (30). A cell below that is 0 and listed in `unmeasured_cells`;
  `cross_resistance_denominators` holds every denominator.
* `cross_resistance_excess[a][j]` = max(0, (P(R_a | R_b) - P(R_a)) / (1 - P(R_a))): the same
  conditional with the drug's marginal resistance removed, for comparison on dev seeds. It also
  passes `CrossResistanceCoupling`.
* `r0[j]` per mechanism, `mu0[a]` per drug (sums to 1), each with its own `*_provenance`.
* `inputs` pins the SHA-256 of every aggregate the proposal was computed from.

**Proposals.**

| file | organism, setting | drugs x mechanisms | class sizes | r0 source | mu0 source |
|---|---|---|---|---|---|
| `ncbi-ecoli-hospital-panel.json` | E. coli, acute care hospital | 22 x 13 | 3,3,1,1,1,1,1,2,2,3,1,2,1 (aminoglycosides; penicillin + inhibitor; aminopenicillin; monobactam; 1st-, 4th-, 2nd-gen cephalosporins; 3rd-gen cephalosporins; fluoroquinolones; carbapenems; nitrofuran; tetracyclines; TMP-SMX) | Massachusetts 2022 E. coli antibiogram | ECDC PPS 2022-2023, hospital-infection column |
| `ncbi-paeruginosa-hospital-panel.json` | P. aeruginosa, acute care hospital | 11 x 7 | 3,1,1,1,2,2,1 | Massachusetts 2022 P. aeruginosa antibiogram | ECDC PPS 2022-2023, hospital-infection column |
| `amr-uti-outpatient-4drug.json` | uncomplicated UTI, outpatient | 4 x 3 | 1,1,2 (nitrofurantoin; TMP-SMX; ciprofloxacin, levofloxacin) | AMR-UTI paper, Table 1, entire cohort | AMR-UTI paper, clinicians' empiric prescriptions, entire cohort |
| `saturn-icu-3group.json` | Enterobacterales, adult ICU | 7 x 3 | 3,1,3 (ceftriaxone, ceftazidime, cefepime; piperacillin-tazobactam; ertapenem, imipenem, meropenem) | Massachusetts 2022 Enterobacterales rows, pooled | SATURN appendix Table 3: mean of the cycling and mixing shares; both kept as `mu0_provenance.variants` |

The cross-resistance block of every proposal comes from the NCBI E. coli table except the
P. aeruginosa panel, which uses the P. aeruginosa table.

**What the numbers are not.** The conditional co-resistance of clinical isolates carries the
population's clonal multidrug structure and each drug's marginal resistance, not shared mechanism
alone; NCBI isolates are resistance-enriched, so the E. coli block is high for old agents
(ampicillin's row is above 0.86 against every other group) and the P. aeruginosa block is high
throughout. The `cross_resistance_excess` matrix is the stated alternative. In the E. coli panel the
nitrofuran column is unmeasured for every other drug (27 nitrofurantoin-resistant isolates, below
30), and ampicillin-sulbactam has three further unmeasured cells (451 isolates tested); in the
AMR-UTI panel the nitrofuran column is likewise unmeasured. r0 from an integer-percent antibiogram
has a resolution of 0.01; the carbapenem r0 of the E. coli panel is 0.0 (100% susceptible as
printed). Equal within-group splitting of mu0 is a convention, not data.

**Rebuild.** `.venv/bin/python experiments/data/stewardship_instances.py`. Test:
`tests/test_stewardship_data.py` (shapes, matrix validity, input digests, and a recomputation of one
cell of each kind from the aggregates).
