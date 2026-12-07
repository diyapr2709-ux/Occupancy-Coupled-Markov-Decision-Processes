# WHO GLASS indicators from the Global Health Observatory, 2016-2024

**Source.** World Health Organization, Global Health Observatory (GHO) OData API, indicators fed by the Global
Antimicrobial Resistance and Use Surveillance System (GLASS): `AMR_INFECT_ECOLI` (proportion of bloodstream infections due
to E. coli resistant to third-generation cephalosporins, %), `AMR_INFECT_MRSA` (proportion of bloodstream infections due to
MRSA, %), `GLASSAMC_AWARE` (pattern of national antibiotic consumption by WHO AWaRe group, % of total).

**URL.** https://ghoapi.azureedge.net/api/<indicator>; indicator list at https://ghoapi.azureedge.net/api/Indicator;
dashboards at https://data.who.int/dashboards/amr.

**Access date.** 2026-12-05.

**Licence.** WHO publications and data are released under CC BY-NC-SA 3.0 IGO (https://www.who.int/about/policies/publishing/copyright):
non-commercial reuse and adaptation with attribution and share-alike; "WHO publications cannot be used to promote or endorse
products, services or any specific organization". Suggested attribution: "World Health Organization, Global Health
Observatory, GLASS indicators, accessed 2026-12-05; adapted."

**Raw downloads and SHA-256** (in `raw_manifest.json`; files under `raw/`, not committed):

| file | bytes | sha256 | url |
|---|---|---|---|
| `AMR_INFECT_ECOLI.json` | 407008 | `c84b47975a935fa9e6a666eb36dc3890434c639b0422bdfc381d8c7a278300a9` | https://ghoapi.azureedge.net/api/AMR_INFECT_ECOLI |
| `AMR_INFECT_MRSA.json` | 385234 | `ba5ddb14223821ed0804c4cdf7f8733362cafd401cfe7e73c9900976b2cb72c3` | https://ghoapi.azureedge.net/api/AMR_INFECT_MRSA |
| `GLASSAMC_AWARE.json` | 1526178 | `35eff59bd664630837d9af513792a5c067190919a56847c71594ade09e88178a` | https://ghoapi.azureedge.net/api/GLASSAMC_AWARE |

**Cleaned panel.** `who_glass_indicators.csv`, 3405 rows.

| column | meaning |
|---|---|
| `indicator` | GHO indicator code |
| `country_iso3` | ISO 3166-1 alpha-3 code (`SpatialDim`) |
| `who_region` | WHO region code (`ParentLocationCode`) |
| `year` | 2016-2024 |
| `dimension` | blank for the resistance indicators; `AWARE_A`, `AWARE_W`, `AWARE_R`, `AWARE_O` (Access, Watch, Reserve, not recommended) for consumption |
| `value` | `NumericValue`, per cent |

**Cleaning rule.** Records with `SpatialDimType == "COUNTRY"` and a numeric value are kept; regional and global aggregates
are dropped; the AWaRe dimension code's prefix is shortened. Nothing is recomputed.

**Status.** Eight to nine years per country at most, below the ten the calibration requires, and the consumption series is
an AWaRe share rather than an ATC-group share. Held as a reference for the non-European range of resistance and
consumption; not fitted. The GLASS dashboard's own dataset download (an .xlsx behind a per-session path on
worldhealthorg.shinyapps.io) returned 404 without a browser session and was not pursued.

**Re-pull.** `.venv/bin/python experiments/data/pull_who_glass.py`. Test: `tests/test_data_pulls.py`.
