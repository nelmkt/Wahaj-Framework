# Changelog

## 2.4.0 (22 December 2026)

The analysis and its results are the same as in 2.3.1. This version makes the package easier to read, check and try.

- A plain-language README, with the technical detail moved to `docs/TECHNICAL_DETAILS.md`.
- One `figures/` folder and one `tables/` folder in place of six separate ones.
- The interactive demo, in English and Arabic, in `docs/demo/`.
- New notes: a validation plan, a comparison with existing workflows, a headline evidence map and a leverage sensitivity note.
- A clearer description on Zenodo, and an up-to-date file manifest.

The dated entries below give the full history since 2.3.1.

### Demo, 11 December 2026

- Demo: Arabic replaces Korean as the second language, with right-to-left layout, IBM Plex Sans Arabic and the title وهّاج. English is now the default; `#ar` opens Arabic. Values unchanged.
- Demo: Seoul is no longer highlighted as the SIIF host city and no longer opens first; the other-cities view opens on Los Angeles, and cities are simply ranked by roof-and-road temperature.
- Demo: adds 11 cities to stage 1: Los Angeles, Houston, Chicago, Miami, Paris, London, Berlin, Rome, Athens, Taipei and Kaohsiung (Landsat 8 and 9, June to September 2023 to 2025, same recipe as code/gee/world_cities_stage1_lst.js). Descriptive only.
- Demo: costs are shown in US dollars instead of won; the energy illustration uses the Saudi industrial power tariff (SAR 0.18 per kWh). The water figure is unchanged in dollars ($0.46 per m3).
- Demo, set up for hackathon judging instead of a booth: the idle pop-ups are removed; a problem, solution and how-it-works strip sits under the headline figures; a built-with row and the DOI link sit in the footer; keys 1 to 3 run the tour, J and C switch views and L switches language. The Arabic text is reworded throughout for clarity. Values unchanged.

### Demo and layout, 20 November 2026

- `docs/demo/`: interactive demo of the published results (English and Korean), served at nelmkt.github.io/Wahaj-Framework/demo and usable offline after one visit. It reads the saved tables; no result changed.
- Demo: opens on the passing example, shows a live gate summary across all eight site classes, labels blocked classes "Model blocked" (insufficient evidence) and gives a next step for every verdict. Values unchanged.
- Demo for Korean visitors: Korean opens with the Korean title first, IBM Plex Sans KR type with Korean line spacing, rewritten Korean text in formal style, an SIIF 2026 badge and a short "Could Wahaj work in Korean cities?" note (the method transfers after local calibration; Jeddah numbers do not). Values unchanged.
- Demo: adds a Seoul map of summer land surface temperature (Landsat 8 and 9, June to September 2023 to 2025, 40 scenes) as stage 1 only, with average temperatures over low-vegetation surfaces, dense vegetation and the Han River. It compares places and is not a planting effect; no later stage has been run for Seoul. Script: code/gee/seoul_stage1_lst.js.
- Demo: adds an illustrative cost per degree of cooling in Korean won: water at a Red Sea desalination tariff ($0.46 per m3, Rabigh 4) and the energy alone at Korea's 2025 average industrial power price (181.9 won per kWh), at 1,340 won per dollar. Labelled as two separate views that must not be added.
- Demo: the header badge now shows the patent application ("Patent No. 69166665", SAIP) in English and Korean, in place of the SIIF entry badge.
- Demo: the "Could Wahaj work in other cities?" card lets visitors pick a city: Seoul, Busan, Jeddah, Riyadh, Dubai, Cairo, Tokyo, Phoenix and Madrid, each with a stage 1 summer surface temperature map (15 km around the centre; Seoul uses the city boundary) and averages over low vegetation, dense vegetation and water, shown only where enough area exists. Descriptive only. Script: code/gee/world_cities_stage1_lst.js.
- Demo, made shorter and more visual for judges: two views (Jeddah test and other cities) so nothing important needs scrolling; a shorter intro; a fourth headline figure in won (water behind each 1 °C of cooling, about 0.5 to 1.7 million won a year by site type); a cost panel under the verdict replaces the cost table row; value ranges sit on their own line. City maps now follow each city's real urban shape (GHSL 2020 urban centre) instead of a 15 km circle; water averages are shown only where they are cooler than built surfaces.
- Demo layout kept, with a flat data-portal finish: headline figures as bordered panels with the label above the number, underline tabs, square buttons, no shadows, and the cities as spaced tiles with the surface temperature in colour; Seoul is highlighted as the SIIF 2026 host city; city outlines are smoothed so the 1 km grid steps no longer show; panel titles and a tagline aimed at municipal users; the original teal header; the three tour buttons as evenly spaced equal-width steps, grouped with the gate summary in their own panel so the rows are not crowded. Larger patent number, in the original gold outline, and a single quiet grey line on method, market and feasibility under the headline figures. Other cities: a gold "9 cities incl. Seoul" tab badge, and the city picker is now a ranked bar list (Seoul pinned as host city, the rest hottest first) showing how much cooler dense vegetation is in each city. The demo now opens in Korean (add #en for English), each city gets a one-line comparison with Jeddah and Seoul, key numbers and labels are larger so they read from a distance, and after 40 seconds without a touch it runs a short auto tour for the booth, which stops on the first touch. Spacing then loosened and type eased back slightly; the city list shows its note line only for Seoul and the selected city. Light motion with no layout change: headline figures count up on load, the verdict and cost panels ease in when they change, city maps fade in and the temperature bars grow; all of it is off when the device asks for reduced motion. For the booth: a slow warm glow drifting across the header, a periodic shine on the patent label, pulsing gold rings on the selected sites in the Jeddah map, and the auto tour now starts after 25 seconds idle. While idle, the tour alternates large questions readable from across the aisle (does planting cool a city, can an accurate model be wrong, what does 1 °C cost, how hot is Seoul), each with its key figure, with the part of the demo that answers it (a new question every 30 seconds: 20 seconds of question, then 10 seconds of the demo page that answers it; tablets and larger screens only, never on phones). Each city now opens with a short "How Wahaj helps here" panel built from its own numbers. Full check across seven screen sizes in both languages: every step, setting, map tap, city and language switch, with no errors, overflow or missing values. A business model section in the cities view (what stays free, what cities pay for, who buys, the first pilot milestone), a service price set per pilot and kept separate from the environmental cost of cooling, and market size as city counts: 17 major Saudi city municipalities to start, 528 local governments in Saudi Arabia and Korea next, 1,934 metropolitan areas worldwide in the long term, with sources named. Exhibition finish: soft depth on panels, a coloured top edge on each headline figure, tinted verdict and cost panels, and gentle hover feedback; The patent title now sits beside the patent number, as past SIIF winners name what is patented. Following ITEX and SIIF judging (novelty, usefulness, commercial potential): the method note is now labelled "What's new", and each city's help panel ends with a "Request a pilot" link that opens Gmail in a new tab (direct compose address, one redirect fewer) with a ready-written pilot request in the language of the city's country (Korean, Japanese, Arabic, Spanish or English) plus an English copy, and shows the address on the page in case no email app opens.
- README, file guide and demo screenshot brought up to date: stage 1 on nine cities, won costs in the demo, the two new Earth Engine scripts, a docs/demo section, and the patent number.
- `README.md` shortened to an overview. The full results table and the structure, code, interpretation, reproduction, tests, data and earlier-version sections moved unchanged to `docs/TECHNICAL_DETAILS.md`; README images are in `docs/assets/`.
- `MANIFEST_SHA256.txt` lists the new and changed files. No code, table or figure changed.
- Tidier layout: `figures_png/`, `figures_pdf/` and `figures_r1/` are now `figures/png/`, `figures/pdf/` and `figures/r1/`; `tables_revision_r1/` and `tables_revision_v11/` are now `tables/revision_r1/` and `tables/revision_v11/`. Script paths, docs, `audit_claims.py` layout checks and `MANIFEST_SHA256.txt` were updated to match; file contents are unchanged. The frozen `tables/SHA256SUMS*.txt` manifests keep the paths they were written with. The suite passes (62 passed) and the claims audit passes.

### Manuscript drafts, 22 October 2026

- `manuscript/`: the five superseded v8 drafts read by four text checks, published unchanged so that the suite runs in full: 62 passed, 0 skipped; the claims audit passed.

### Verification, 13 October 2026

- Re-ran the public repository suite: 58 passed, 4 skipped because versioned manuscript drafts are not published; the claims audit passed.
- Updated blinded-key tests to verify its intentional absence while retaining the unlabelled queue and filename inventory.
- Corrected the full-rerun comparison to align SIO observations by unique branch-year key. The earlier large difference was a positional row-order artifact, not a changed value.
- Re-ran the full framework from the compressed panel on 13 October 2026: all 30 saved pipeline tables agree exactly after the key alignment.
- Added a prospective intervention validation plan, a cited comparison with existing workflows, a headline evidence map, a spatial leverage sensitivity note and an explanation of the closed scenario gate. None claims the current model is ready for site selection.

## 2.3.1 (5 October 2026), release `v2.3.1`

- Archived on Zenodo: release v2.3.1, DOI [10.5281/zenodo.23168530](https://doi.org/10.5281/zenodo.23168530); all versions [10.5281/zenodo.23168529](https://doi.org/10.5281/zenodo.23168529).
- `.zenodo.json` archive metadata; README DOI badge; `CITATION.cff` DOI. No code, table or figure changed.

## 2.3.0 (5 October 2026), branch `v11-framework-ml`, release `v2.3.0`

The remaining supervisor items. No existing code, table or figure changed.

- LST re-retrieval run in Earth Engine (`code/gee/gee_r1_lst_reretrieval.py`, emissivity after Ermida et al. 2020); export `code/gee/panel_lst_reretrieved_r1.csv.gz`; contrasts and gates repeated on it (`r1_reretrieved_contrasts.csv`, `r1_gate3_primary_reretrieved.csv`).
- NDVI-threshold sensitivity: four re-exported panels (`code/gee/gee_r1_export_panel_thresholds.py`, `code/gee/panel_thr_*_r1.csv.gz`) and `r1_ndvi_thresholds.csv`.
- Full pipeline rerun into a separate folder and comparison with the saved tables (`r1_rerun_comparison.csv`).
- Fig. 1 redrawn with a scale bar, a north arrow and the coastline source (`figures_r1/fig_r1_cell_classes.png`).

## 2.2.0 (5 October 2026), branch `v11-framework-ml`, release `v2.2.0`

Added for the supervisor review of 5 October 2026 (see `docs/REVISION_R1.md`). No existing code, table or figure changed; the new scripts import the framework modules read-only and refuse to overwrite.

- `code/src/revision_r1_analyses.py`: emissivity diagnostic and first-order bound, contrast for each dose, slope with an intercept, model sensitivity fits (without coordinates, without emissivity, random folds), residual variogram, NEGI over α/β and p, population counts.
- `code/src/revision_r1_gate3.py`: gates 2 and 3 on the primary match (Models A and B, 200 joint refits).
- `code/src/revision_r1_psf_recovery.py`: point-spread extension of the synthetic recovery test.
- `code/src/revision_r1_figures.py`, `code/src/revision_r1_scene_counts.py`.
- `code/gee/gee_r1_lst_reretrieval.py` and `code/src/revision_r1_reretrieved_contrasts.py`: LST re-retrieval with a vegetation-following emissivity. **Not yet run**; parameters must be confirmed before use.
- `tables_revision_r1/` (12 tables) and `figures_r1/` (2 figures).

## 2.1.0 (2 October 2026), branch `v11-framework-ml`, release `v2.1.0`

Added

- `tables_revision_v11/model_benchmark_v11.csv` and `code/src/benchmark_models_v11.py`: XGBoost, random forest, gradient boosting and linear regression scored on the same cells, predictors and spatial folds. The XGBoost row reproduces `tables/model_cv.csv`.
- `tables_revision_v11/tradeoff_illustration_v11.csv` and `code/src/tradeoff_illustration_v11.py`: NEGI evaluated on measured contrasts for illustration, and the hypothetical irrigation energy per degree of measured cooling.

Changed

- Root `requirements.txt` records pandas 3.0.3, the version in the author's environment.
- `docs/Wahaj_Manuscript_numeric_audit.md` is the audit of the paper that includes the two additions.

No existing code, table or figure changed.

## 2.0.0 (2 October 2026), branch `v11-framework-ml`, release `v2.0.0`

Reorganised the repository around the framework described in the paper. The framework is named Wahaj and the repository `Wahaj-Framework`; NEGI remains the name of the index.

Added

- `code/gee`: Earth Engine export scripts and the saved cell panels (the two large panels are stored as `.gz`).
- `code/src`: framework modules (`fw_*.py`), matched-contrast and exposure analyses, figure scripts, tests.
- `code/negi_original/NEGI_Framework.py`: the index module.
- `tables/`, `tables_revision_v11/`, `figures_png/`, `figures_pdf/`: results.
- `docs/`: file guide, data notes, math check, NEGI logic audit, portability audit, numeric audit of the paper (`Wahaj_Manuscript_numeric_audit.md`).
- `REPRODUCE.md`, `MANIFEST_SHA256.txt`, new `README.md`, `CITATION.cff`, `requirements.txt`.

Removed from this branch (still on `main`)

- `src/`, `gee/`, `Data/`, `Results/`: the first version of the pipeline and its July 2026 outputs. Its scenario and NEGI values are withdrawn because the surrogate behind them was not tested against measured change.

Known gaps

- `tables/imagery_sampling_key_v7.csv` is withheld (blinded review key); two tests and one layout assertion are expected to fail for that reason and because of the added folders.
- The paper itself is not in the repository.
- The paper reference and DOI will be added to `README.md` and `CITATION.cff` after publication.

## 1.0.0 (July 2026), branch `main`

First public version: single-module surrogate pipeline with scenario analysis and NEGI.
