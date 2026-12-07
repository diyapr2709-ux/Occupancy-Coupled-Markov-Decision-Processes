# DRIAMS (Dryad, CC0): not pulled, scripted download refused

**Dataset.** DRIAMS: Database of Resistance Information on Antimicrobials and MALDI-TOF Mass Spectra,
Dryad, doi:10.5061/dryad.bzkh1899q, https://datadryad.org/dataset/doi:10.5061/dryad.bzkh1899q.
Four site archives (DRIAMS_A 86.16 GB, B 3.69 GB, C 12.43 GB, D 42.56 GB; version of 19 August
2025) holding spectra plus per-isolate antimicrobial susceptibility label tables (`id/` CSVs).

**Paper.** Weis et al., Direct antimicrobial resistance prediction from clinical MALDI-TOF mass
spectra using machine learning, Nat Med 28:164-174 (2022), doi:10.1038/s41591-021-01619-9.

**Licence.** Dryad publishes under CC0 1.0; the landing page as served names no licence beyond the
site's terms, and asks that the Nature Medicine article be cited.

**Access route (checked 2026-12-05).** The Dryad API download endpoints
(`/api/v2/files/<id>/download`) answer "Unauthorized, must have current bearer token"; the browser
download endpoints (`/downloads/file_stream/<id>`) answer HTTP 403 to a scripted client whether it
identifies itself as curl or as a research data pull. Downloading requires a browser session on the
landing page ("Click names to download individual files", selections up to 11 GB per zip).
Impersonating a browser or replaying its cookies was not done. Nothing was downloaded, and no
script here pretends to have read the label tables.

**What stands in for it.** NCBI Pathogen Detection metadata tables (public domain) carry
laboratory AST calls for human clinical isolates and give the per-drug resistance and pairwise
co-resistance the brief wanted from DRIAMS: see `../ncbi-pathogen-ast/`. If DRIAMS_B.tar.gz is
fetched by hand, its `id/<year>/<year>_clean.csv` tables are the ones to aggregate with the same
rule (decisions/2026-12-05-stewardship-data.md); that aggregation script does not exist yet.
