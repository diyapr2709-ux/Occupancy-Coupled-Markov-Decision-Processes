# EARS-Net resistance by country, pathogen, antimicrobial group and year

**Source.** European Centre for Disease Prevention and Control (ECDC), Surveillance Atlas of Infectious Diseases,
health topic "Antimicrobial resistance" (EARS-Net), dataset `CURRENT.GENERAL` (id 27). Data as reported to The
European Surveillance System (TESSy) by the national surveillance systems of the EU/EEA countries, plus the United
Kingdom for the years it reported.

**URL.** Public page: https://atlas.ecdc.europa.eu/public/index.aspx. The pull calls the page's own web service,
`https://atlas.ecdc.europa.eu/public/AtlasService/rest/`: `GetPopulationsForHealthTopicAndDataset` for the list of
pathogen|antimicrobial populations and `post/GetMeasuresResultsExportText` (the export dialog's "CSV text" option) once
per population, for all countries and all years.

**Access date.** 2026-12-05. Years present: 2000-2025 (2025 is partial at access time; the Atlas marks nothing about completeness,
so the latest year should be treated as provisional).

**Licence.** Three ECDC statements apply and do not agree on redistribution:

- ECDC Intellectual Property Notices (https://www.ecdc.europa.eu/en/copyright, read 2026-12-05): ECDC data "may be downloaded
  and reproduced for commercial and non-commercial purposes, provided the source is acknowledged", with the acknowledgement
  "Dataset provided by ECDC based on data provided by public health authorities" and an explicit statement where data were
  adapted. Website content is CC BY 4.0.
- EU/EEA routine surveillance open data policy
  (https://www.ecdc.europa.eu/en/about-ecdc/who-we-are/key-documents/eueea-routine-surveillance-open-data-policy): the
  aggregate routine surveillance data in the Atlas are open; users "shall acknowledge the sources of the data as well as
  ECDC in any resulting product" and "are solely responsible for their own re-use of the data".
- ECDC Data Disclaimer for the Surveillance Atlas (https://atlas.ecdc.europa.eu/public/disclaimer.htm): recipients shall
  "refrain from distributing or selling the datasets to any other individual, institution, or organization without the
  written consent of ECDC".

The cleaned panel here is an adaptation of the Atlas export (pivoted, data-quality populations dropped). The raw export
is kept out of the repository (`raw/` is ignored) and is re-fetched by the pull script; whether the adapted panel itself
may be committed and distributed is for the repository owner to decide against the third statement. Acknowledgement to
carry with any use: "Dataset provided by ECDC based on data provided by public health authorities. Adapted: pivoted to one
row per country-year; populations without S/I/R counts removed."

**Raw downloads and SHA-256** (recorded in `raw_manifest.json`; files under `raw/`, not committed):

| file | bytes | sha256 |
|---|---|---|
| `populations.json` | 4058 | `13dbec30e52a5e3529c20d1d919a74ec082264affe70316a767a6043cfaea039` |
| `Acinetobacter_spp_Aminoglycosides.csv` | 276653 | `e0da46faf6eae04f70eeed5ddbe5b4f7f20dfce58d52bc4ca44066ed7c1b00a8` |
| `Acinetobacter_spp_Carbapenems.csv` | 268741 | `9cc91001808a022f0b685f37a507a97b7c9e86590d21e50191d8c222119f48db` |
| `Acinetobacter_spp_Combined_resistance_fluoroquinolones_aminoglycosides_and_carbapenems.csv` | 228104 | `b40614feea586139b541bd2290b24918bde7c64628e7efdf1edfb9ec1a446f73` |
| `Acinetobacter_spp_Data_quality.csv` | 99591 | `1dc73dd567be4405f6f18a633b4e06ac5b1e45c6bdca1e823ef809243c5fc9ef` |
| `Acinetobacter_spp_Fluoroquinolones.csv` | 278715 | `4e98739ab292b23c00cf3d9c826a75e6877759ba377d5a6762be056adc9e22f0` |
| `Enterococcus_faecalis_Aminopenicillins.csv` | 515868 | `1e154a34bd6ef8b84d38f6c39e0565560b3624d6789ad4a5e33e980e29cac988` |
| `Enterococcus_faecalis_Data_quality.csv` | 184800 | `aac295566e03dca155d006d384f3575b0124d967e76b4e7230eb59c2d4d2ca79` |
| `Enterococcus_faecalis_High_level_gentamicin.csv` | 294695 | `d66643cf2ad089fdb1271dee69756ac7ffdff94fc2dd735b228be39fa7bb3e7e` |
| `Enterococcus_faecalis_Vancomycin.csv` | 495596 | `854e10d6d2b8314c4c2f705528168a1032e8e46e8c9a89825339943dec71df3d` |
| `Enterococcus_faecium_Aminopenicillins.csv` | 511310 | `3900eb893415b748c4b03c29072bbedc571979c7072c8b4a1e6130c2af14c2a7` |
| `Enterococcus_faecium_Data_quality.csv` | 182902 | `367d49b32c6e1a1643983c7b3113376c3f044bf4fd3ed25203c92b1d7bf9f76a` |
| `Enterococcus_faecium_High_level_gentamicin.csv` | 290326 | `8e94b910202c0d843b2754d303ade53d42984a813e27a052feea052f94a74811` |
| `Enterococcus_faecium_Vancomycin.csv` | 490087 | `09c722e559e922665660edf5093d68362985c8db754026f25c4510cfe495bc51` |
| `Escherichia_coli_Aminoglycosides.csv` | 503514 | `6a617282c871db7cd6e153b479f76a83d448c2f18a09999cf49410ec486ee215` |
| `Escherichia_coli_Aminopenicillins.csv` | 499516 | `4d450f9be6e75694dd3bb918b650834d4eb82c94e540e587344f2e6630c7b32e` |
| `Escherichia_coli_Carbapenems.csv` | 460201 | `ebaf34499f8c378024e6a5f9be2b3a9eb6fb21728b70b50d9a06172678f5976c` |
| `Escherichia_coli_Third_generation_cephalosporins.csv` | 562450 | `d75e84bb9de24f82bd3d849e1932cf564b7abfc625a69f142fd3c49a2c2e6c97` |
| `Escherichia_coli_Combined_resistance_third_generation_cephalosporin_fluoroquinolones_and_aminoglycoside.csv` | 454838 | `c31b11f8b608b62de1d1b22486c124bb51f32c477da795c1fa43e01ee0eae891` |
| `Escherichia_coli_Data_quality.csv` | 179485 | `a690f6dcf1f3b8d92339b1ea681733ee9448ed95e59eaddd8f40d0a2580ba948` |
| `Escherichia_coli_Fluoroquinolones.csv` | 508509 | `7d58a6abb992cad8fe4d98eea0b98305cd059d0edf2d0efc2052ab69a5bf74a3` |
| `Klebsiella_pneumoniae_Aminoglycosides.csv` | 438041 | `e7cbb7904aba1460d86a99eb7df639529d87b1087be0979b17c77e1e3b7f8988` |
| `Klebsiella_pneumoniae_Carbapenems.csv` | 418793 | `6829e4d94c5e62cfc79e47a5037420172f9a755891a63cb30f898ac69d2b98f3` |
| `Klebsiella_pneumoniae_Third_generation_cephalosporins.csv` | 486386 | `ed4983bc681280a969a70c22566b363d30c139945dd545407d98311b16912c98` |
| `Klebsiella_pneumoniae_Combined_resistance_third_generation_cephalosporin_fluoroquinolones_and_aminoglycoside.csv` | 391149 | `0a3bf64c4ade5760690ffda0185817797187019d8e721407ee3e0a3edcfe01c8` |
| `Klebsiella_pneumoniae_Data_quality.csv` | 157110 | `d5fbed66094cd48c328da15c5c0b2d23098d147d1778ae7cbbf7fb5f69548ec3` |
| `Klebsiella_pneumoniae_Fluoroquinolones.csv` | 441492 | `523b3eccfecc5f1e52fdc1e843b0b67c63988d5cf1486f6da98dee77b3850414` |
| `Pseudomonas_aeruginosa_Aminoglycosides.csv` | 427725 | `a616459590238aaa64944d80b035adf218f950185f39354f09f4af2570eff3f9` |
| `Pseudomonas_aeruginosa_Carbapenems.csv` | 425626 | `0db91f82a1c3fc83a22f39cae989754f8d0daaf8500a69b3e004df1201d9f674` |
| `Pseudomonas_aeruginosa_Ceftazidime.csv` | 425324 | `ba57f4eee0e827b71e504e610389b68b2fcabaec36f4c618f80622b085f0eb42` |
| `Pseudomonas_aeruginosa_Combined_resistance_at_least_three_of_piperac_and_tazob_fluoroq_ceftaz_aminogl_and_carbapenems.csv` | 393522 | `8e3fd864b91cb0d910e29ea70b934d92c70a885ee9837c92fb4566615cefe97d` |
| `Pseudomonas_aeruginosa_Data_quality.csv` | 157347 | `8af6ea369602abfdd4c0d57fc4eab07cb6f7f7ded9f413c4cae41967cb65e9e7` |
| `Pseudomonas_aeruginosa_Fluoroquinolones.csv` | 440727 | `584e1ba72ba5a29034a1910db397d5a7d99a9d737676585227817db9e085dbd9` |
| `Pseudomonas_aeruginosa_PiperacillinTazobactam.csv` | 444477 | `5b02544d29e9dac9b25ece88b4c2d8955ee634a040002a7ee268b31ec4153812` |
| `Staphylococcus_aureus_Data_quality.csv` | 192388 | `90d1827e3086c50b8024c19c9b577240a91c9dae7b5dce760317d4e55c285944` |
| `Staphylococcus_aureus_Meticillin_MRSA.csv` | 319196 | `af183d73bd1357e77f4202249044b1183b6cc775ff13a2ddeb39d216cf83cc69` |
| `Streptococcus_pneumoniae_Data_quality.csv` | 158586 | `f5d0830812d32b11856341b16acfbf0865bf7f0ea3e0a9b856cafceefbec61c7` |
| `Streptococcus_pneumoniae_Macrolides.csv` | 424668 | `e1ec792f0b6729a1d98cc76b21e453ba45772f0f45cacf08efe15696b7fb119b` |
| `Streptococcus_pneumoniae_Penicillins.csv` | 433768 | `8f92f7ef03aef0a98da2a1e637d1967e38d448e0f30513a4d014d5efbd83e0d9` |

**Cleaned panel.** `ears_net_resistance.csv`, 18679 rows, one per country, pathogen, antimicrobial group and year.

| column | meaning |
|---|---|
| `country_code` | ECDC two-letter code (EL = Greece, UK = United Kingdom) |
| `country` | country name as exported |
| `pathogen` | EARS-Net pathogen, e.g. `Escherichia coli` |
| `antimicrobial_group` | EARS-Net antimicrobial group, e.g. `Fluoroquinolones`, `Third-generation cephalosporins`, `Meticillin (MRSA)`; combined-resistance phenotypes are included as exported |
| `year` | reporting year |
| `n_tested` | invasive isolates tested ("Total tested isolates") |
| `n_resistant` | isolates resistant (R) |
| `n_intermediate` | isolates "susceptible, increased exposure" (I); blank where the export had none |
| `n_susceptible` | isolates susceptible (S); blank where the export had none |
| `pct_resistant` | resistant percentage as exported by the Atlas; blank where the Atlas did not calculate it (small denominators), in which case `100 * n_resistant / n_tested` is the only figure available |

**Cleaning rule.** Each population's export (long format: HealthTopic, Population, Indicator, Unit, Time, RegionCode,
RegionName, NumValue, TxtValue) is pivoted on Indicator; `NumValue` of "-" is a missing value. A row is kept when the
tested count is present. The eight `<pathogen>|Data quality` populations (indicators "Completeness age", "Completeness
gender") carry no S/I/R counts and are dropped; they are listed under `populations_without_sir_counts` in the manifest.
No value is altered or imputed.

**Known limits.** Annual, national, invasive (blood and cerebrospinal fluid) isolates only; the share resistant is a
proportion of tested isolates, not a carriage frequency in the population, which is what the model's `r` denotes. The
UK stops after 2019. Breakpoint changes (EUCAST) over 2000-2025 move the series without any change in carriage.

**Re-pull.** `.venv/bin/python experiments/data/pull_ears_net.py`; `--skip-download` rebuilds the panel from `raw/`.
Test: `tests/test_data_pulls.py`.
