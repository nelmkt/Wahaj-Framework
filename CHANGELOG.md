# Changelog

Releases from 2.3.1 onwards are archived on Zenodo. The DOI [10.5281/zenodo.23168529](https://doi.org/10.5281/zenodo.23168529) covers all versions.

## 2.5.0 (25 December 2026)

DOI [10.5281/zenodo.25641026](https://doi.org/10.5281/zenodo.25641026). Preparation for journal submission. No result changed.

Added

- `docs/PAPER_INDEX.md`: every figure and table of the paper with its file and script.
- `docs/FOR_REVIEWERS.md`: where to look, how long each check takes, and the statements on data, code, funding and competing interests.
- `docs/RESULTS.md`: the main results with their samples and limits. It replaces `docs/TECHNICAL_DETAILS.md`.
- `docs/paper_values.csv` and `code/src/check_paper_values.py`: 334 numbers printed in the paper, among them every value of Tables 2 to 8, compared with the saved tables.
- `code/src/leverage_and_identity_v11.py`: recomputes the two check tables in `tables/revision_v11/` whose script had been missing. The saved values are reproduced to rounding error.
- `code/src/check_manifest.py` and `code/src/unpack_panels.py`: check the checksums and unpack the saved panels.
- Tests and checks run automatically on every change (`.github/workflows/tests.yml`).
- `.gitattributes`: files are checked out byte for byte, so the checksums also match in a Windows clone.
- A plain view of the demo for readers of the paper (`docs/demo/?view=paper`).

Changed

- `README.md` rewritten as a companion to the paper.
- `REPRODUCE.md`: every command was run from a clean copy, with run times. Settings are given by name instead of by line number.
- Notes rewritten for readers and renamed: `NEGI_IMPLEMENTATION.md` (was `NEGI_LOGIC_AUDIT_V11.md`), `PORTABILITY.md` (was `PORTABILITY_AUDIT_V11.md`), `LEVERAGE_AND_IDENTITY.md` (was `MATH_CHECK_V11.md` and `LEVERAGE_SENSITIVITY.md`), `ROBUSTNESS.md` (was `REVISION_R1.md`), `RELATED_METHODS.md` (was `WORKFLOW_COMPARISON.md`).
- `analyze_joint_exposure_v8_followup2.py` writes its tables without the unpublished draft it used to look for, so Table S19 can be rerun from this repository.
- `audit_claims.py` no longer stops when Python has left `__pycache__` folders behind.
- `peer_review_arithmetic.py` covers the six tables that were added after it was written. It used to stop at the first of them.
- `analyze_monthly_isolation.py`, `analyze_pixel_centered_isolation.py` and `check_monthly_raw.py` read the exports saved in `code/gee/` unless another file is given.
- `run_framework.py` writes to the folder `RERUN` unless another one is given, and `export_panel.py` stops if its output is already there. Both used to write over the saved results.
- The report written by `run_framework.py` mentions the June–September panel, the monthly exports, the re-retrieved temperature and the joined irrigation workbooks, which were still listed as open or missing.
- `revision_r1_analyses.py` only needs its own eight tables out of the way for a rerun, not the whole folder.
- The demo says "patent application" instead of "patent". Its Arabic page shows minus signs and °C in the right order, and the range beside the irrigation figures is labelled as the 95% interval it is.
- The overview diagram in the README is new (`docs/assets/framework.png` and `.svg`). It replaces `how_wahaj_works.png`.
- `figures/r1/fig_r1_negi_weights.png` redrawn because the axis title covered the tick labels. The values are the same.
- One `requirements.txt` instead of two that disagreed on the pandas version.

Removed (still available in release 2.4.0)

- `docs/Wahaj_Manuscript_numeric_audit.md`, which checked an earlier version of the manuscript.
- `docs/SUBMISSION.md` and `docs/HEADLINE_EVIDENCE.md`, now covered by the README, the paper index and the page for reviewers.
- Twelve helper scripts that inserted sentences into unpublished drafts, or listed and packed older versions. No result depends on them.

## 2.4.0 (22 December 2026)

DOI [10.5281/zenodo.25533046](https://doi.org/10.5281/zenodo.25533046). The analysis and its results are the same as in 2.3.1.

- One `figures/` and one `tables/` folder in place of six separate ones. Script paths and layout checks were updated; file contents did not change. The older checksum lists `tables/SHA256SUMS*.txt` keep the paths they were written with.
- Interactive demo of the saved results in English and Arabic (`docs/demo/`). It also shows descriptive maps of summer surface temperature for 20 cities, made with `code/gee/seoul_stage1_lst.js` and `code/gee/world_cities_stage1_lst.js`. These maps are stage 1 only and say nothing about the effect of greening.
- `manuscript/`: five superseded drafts read by four tests, so that all 62 tests run instead of 58.
- `r1_rerun_comparison.csv` corrected. The irrigation-context rows are now aligned by branch and year; the difference reported before came from their order. All 30 pipeline tables agree with a full rerun.
- New notes: validation plan, scenario gate, leverage and comparison with existing methods.

## 2.3.1 (5 October 2026)

DOI [10.5281/zenodo.23168530](https://doi.org/10.5281/zenodo.23168530).

- Archive metadata for Zenodo and the DOI in `CITATION.cff`. No code, table or figure changed.

## 2.3.0 (5 October 2026)

- LST re-retrieval in Earth Engine with an emissivity that follows the vegetation, after Ermida et al. (2020): `code/gee/gee_r1_lst_reretrieval.py` and its export. Contrasts and gates repeated on it (`r1_reretrieved_contrasts.csv`, `r1_gate3_primary_reretrieved.csv`).
- Sensitivity to the NDVI thresholds: four re-exported panels and `r1_ndvi_thresholds.csv`.
- Full rerun of the pipeline compared with the saved tables (`r1_rerun_comparison.csv`).
- Figure 1 redrawn with a scale bar, a north arrow and the coastline source.

## 2.2.0 (5 October 2026)

Analyses added after the supervisor's review of the manuscript (`docs/ROBUSTNESS.md`). They import the framework without changing it and write new tables only.

- `revision_r1_analyses.py`: emissivity diagnostic and first-order bound, contrast for each dose, slope with an intercept, model sensitivity fits, residual variogram, NEGI over α/β and p, population counts.
- `revision_r1_gate3.py`: gates 2 and 3 on the primary match, with 200 joint refits.
- `revision_r1_psf_recovery.py`: point-spread extension of the synthetic recovery test.
- `revision_r1_scene_counts.py` and `revision_r1_figures.py`.

## 2.1.0 (2 October 2026)

- `model_benchmark_v11.csv`: XGBoost, random forest, gradient boosting and linear regression on the same cells, predictors and spatial folds. The XGBoost row reproduces `tables/model_cv.csv`.
- `tradeoff_illustration_v11.csv`: NEGI on measured contrasts and the hypothetical irrigation energy per degree of measured cooling.

## 2.0.0 (2 October 2026)

The repository was reorganised around the framework described in the paper and renamed Wahaj. NEGI remains the name of the index.

- Earth Engine export scripts and the saved cell panels in `code/gee`, the framework, analyses, figure scripts and tests in `code/src`, and the original index module in `code/negi_original`.
- Results in `tables/` and `figures/`, with a file guide, data notes and checksums.
- The first version of the pipeline and its outputs of July 2026 were removed. Their scenario and index values are withdrawn because the model behind them had not been tested against measured change.
- `tables/imagery_sampling_key_v7.csv` is withheld: it is the blinded key of an imagery review that is not finished.

## 1.0.0 (30 June 2026)

First public version: a single-module surrogate pipeline with scenario analysis and NEGI. Its results are withdrawn.
