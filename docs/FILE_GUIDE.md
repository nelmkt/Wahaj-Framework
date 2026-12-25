# File guide

Every file in `code/`, `tables/` and `figures/`, grouped by purpose. For the figures and tables of the paper, start with the [paper index](PAPER_INDEX.md) instead.

The folders are kept flat because the scripts find each other and the tables by fixed paths. Endings such as `_v8`, `_followup6` or `_r1` tell when a file was added; later analyses were written to new files, so that earlier results stay as they were.

| Stage of the framework | Main files |
| --- | --- |
| 1 Satellite processing | `code/gee/export_panel.py`, `code/gee/panel.csv.gz`, `code/src/fw_panel.py` |
| 2 Machine-learning model (gate 1) | `code/src/fw_model.py` |
| 3 Matched-contrast benchmark | `code/src/fw_matching.py`, `code/src/fw_contrast_checks.py`, `code/src/fw_followup.py` |
| 4 Counterfactual gates (2 and 3) | `code/src/fw_validate.py` |
| 5 Pathways and NEGI | `code/negi_original/NEGI_Framework.py`, `code/src/tradeoff_illustration_v11.py` |
| 6 Water–energy ledger | `code/src/fw_ledger.py`, `code/src/fw_decision.py` |
| All stages in order | `code/src/run_framework.py`, `code/src/fw_pipeline.py`, settings in `code/src/fw_config.py` |

## code/src

### 1. Framework core (run these first)

| File | What it does |
|---|---|
| `fw_allocation.py` | Optional binary portfolio selection from externally supplied, comparable interventions. |
| `fw_config.py` | Analysis settings. Revision sensitivities are exploratory, not retrospectively prespecified. |
| `fw_contrast_checks.py` | Exploratory paired spatial contrasts; these do not identify physical mechanisms. |
| `fw_decision.py` | Scenario accounting, conditional prediction diagnostics and joint ranking sensitivity. |
| `fw_figures.py` | The five figures of the pipeline. |
| `fw_followup.py` | Exploratory paired contrasts, tighter matching, and panel DR-DiD sensitivities. No specification here is retrospectively prespecified. DR targets cell ATT, not a dose slope. |
| `fw_ledger.py` | Water and energy of keeping one hectare green, set beside the cooling measured on it. |
| `fw_matching.py` | Measured cooling: matched difference-in-differences with a spatial block bootstrap, by setting and by how much of a cell greened. |
| `fw_model.py` | Machine-learning model of summer land surface temperature across the city (XGBoost). |
| `fw_panel.py` | Load the cell panel (remote sensing) and derive everything the later steps use. |
| `fw_pipeline.py` | Runs the framework in order; reads like the Methods section. |
| `fw_report.py` | Generate a claim-limited report from the current run; no narrative assertions of automatic validation. |
| `fw_validate.py` | Joint spatial effect diagnostics. Supported-subset inference is conditional on original-fit screening. |
| `run_framework.py` | Urban greening in Jeddah: matched surface cooling and conditional resource accounting. |
| `synthetic_panel.py` | A synthetic panel with the columns of code/gee/panel.csv and a known answer, for tests and dry runs. |

### 2. Matched-contrast and exposure analyses

| File | What it does |
|---|---|
| `analyze_combined_exposure_v8.py` | Analyse a verified *new* native-pixel external-count export. |
| `analyze_exposure_rings_v8_followup3.py` | Versioned saved-data ring regression and collinearity audit. |
| `analyze_isolation_reweighting_v8.py` | Saved-panel follow-up for outside 1–2-pixel isolation and class-slope spread. |
| `analyze_joint_exposure_v8_followup2.py` | Saved-data primary-match joint exposure and isolation follow-up. |
| `analyze_monthly_isolation.py` | Persistence by month and isolation of greened cells, from the saved export `monthly_isolation_raw_v4.csv` or a new one given with `--raw`. |
| `analyze_neighbor_gradient.py` | Pre-specified greening-count categories around outside one-pixel cells. |
| `analyze_pixel_centered_isolation.py` | Check the saved pixel-centred export, or a new one given with `--raw`, and compare selected sites. |
| `analyze_pixel_isolation_v8.py` | Dose-specific primary-match sensitivity using the verified 300 m pixel screen. |
| `analyze_pixel_subrings_v8_followup6.py` | Joint regressions with rings inside 90 m, from the saved 30/60 m export. |
| `analyze_ring_reduced_v8_followup5.py` | Saved-panel reduced-ring sensitivity for primary outside 1–2-pixel cells. |
| `analyze_ring_reduced_v8_followup6.py` | Versioned paired middle-ring change for primary outside 1–2-pixel cells. |
| `analyze_ring_robustness_v8_followup4.py` | Saved-panel ring collinearity and leave-one-spatial-block-out follow-up. |
| `analyze_subring_contrasts_v8_followup7.py` | Paired inner-subring coefficient contrasts on the saved primary match. |
| `check_common_month_composition.py` | Describe which NDVI-defined greened cells change under June–September export. |
| `check_control_selection.py` | Check post-period stable-surface control selection in the primary match. |
| `check_isolation_dose_mix.py` | Check whether the 300 m screen's dose mix alone explains attenuation. |
| `check_month_composites.py` | Record annual LST differences on cells present in both saved GEE exports. |
| `check_monthly_raw.py` | Cross-check own-cell, monthly, and nested-neighbourhood counts in the saved export or in one given with `--raw`. |
| `compare_common_month.py` | Compare saved May–September and newly exported June–September LST panels. |
| `compare_isolation_within_strata.py` | Feasibility and descriptive within-stratum isolation comparison. |
| `compare_monthly_raw_versions.py` | Checks whether the export labelled raw-v3 changes any exported value. |
| `diagnose_populations.py` | Audit treatment retention and spatial support for the reported specifications. |
| `headline_block_v8.py` | Primary outside class slopes, bootstrap medians and dominant-block deletion. |
| `logic_sensitivity.py` | Recompute design and proximity diagnostics from the bundled annual cell panel. |
| `make_imagery_review_sample.py` | Create a blinded, reproducible high-resolution imagery review queue. |
| `peer_review_arithmetic.py` | Independent arithmetic checks of the saved tables, with the standard library only. |
| `rebuild_sio_v8.py` | Read the unedited SIO workbooks and reconcile branch-year supply depths. |
| `reviewer_diagnostics.py` | Reproduce added reviewer diagnostics from the observed panel and saved run. |
| `reviewer_lst_diagnostics.py` | Exploratory baseline-LST checks on the saved observed panel. |
| `run_contrast_checks.py` | Recompute paired mixing/coastal diagnostics without refitting the LST models. Adds four `contrast_*` tables and a section to `results.json`, so run it in a copy. |
| `run_followup.py` | Refresh reviewer diagnostics from saved full results, without repeating 400 model refits. |
| `summarize_monthly_ndvi.py` | Summarize saved May–September endpoint NDVI by month, dose and latitude belt. |

### 3. Figures, report and inventories

| File | What it does |
|---|---|
| `make_population_map_v11.py` | Independent population resolver for the complete follow-up-10 inventory. |
| `make_population_map_v8.py` | Populations of the older tables. Kept because `make_population_map_v11.py` imports it; on its own it stops at the newer tables. |
| `regenerate_fig1_v8.py` | Draws the cell classes and compares the characteristics of matched and other cells (Table S31). |
| `regenerate_fig2.py` | Contrasts by year, slopes and placebo of the primary match, with their figure (Fig. 2). |
| `regenerate_fig3.py` | Draws the model diagnostics again from the saved tables (Fig. 4). |
| `regenerate_fig4.py` | Draws the irrigation cases again from the saved ledger (Fig. S1). |
| `regenerate_fig5.py` | Draws water and energy per degree again from the saved tables (Fig. S2). |
| `regenerate_report.py` | Regenerate the narrative report from saved observed-panel results and current claim rules. |
| `write_exposure_manuscript_v8_followup3.py` | Inserted saved results into a working draft; kept because the tests import it. |
| `write_ring_followup6.py` | Inserted saved results into a working draft; kept because the tests import it. |
| `write_ring_robustness_v8_followup4.py` | Inserted saved results into a working draft; kept because the tests import it. |

### 4. Checks and set-up

| File | What it does |
|---|---|
| `unpack_panels.py` | Unpacks the saved panels in `code/gee`. |
| `audit_claims.py` | Cross-checks populations, ratios and figure files against the saved tables. |
| `check_paper_values.py` | Compares the numbers printed in the paper (`docs/paper_values.csv`) with the saved tables. |
| `check_manifest.py` | Checks every file against `MANIFEST_SHA256.txt`, or writes that list again. |
| `register_population_v10.py` | Made the table inventory `table_population_v8_followup10.csv`. |

### 5. Tests

| File | What it does |
|---|---|
| `test_combined_exposure_v8.py` | Local analyzer checks with a constructed zero-external case; no GEE output. |
| `test_core.py` | Regression tests for inference and resource-allocation failure modes. |
| `test_exposure_rings_v8_followup3.py` | Synthetic and saved-output checks for the versioned ring follow-up. |
| `test_external_pixel_counts_v8.py` | Synthetic native-pixel cases; these do not call Earth Engine. |
| `test_followup.py` | Reviewer-requested contrasts and nuisance-model checks. |
| `test_followup_v6.py` | Cross-artifact checks for the common-month and monthly-NDVI follow-up. |
| `test_followup_v7.py` | Cross-artifact population and provenance checks for the new follow-up. |
| `test_framework.py` | Invariant checks for the framework (python -m pytest code/src/test_framework.py). |
| `test_isolation_reweighting_v8.py` | Small synthetic checks for the saved-panel reweighting arithmetic. |
| `test_joint_exposure_v8_followup2.py` | Synthetic tests for new joint-exposure and expanded-balance arithmetic. |
| `test_pixel_subring_observed_v8_followup8.py` | Independent saved-output reconciliation for the observed 30/60 m export. |
| `test_ring_followup6.py` | Tests for paired middle-ring change and prepared subring design. |
| `test_ring_reduced_v8_followup5.py` | Synthetic and saved-output tests for the versioned reduced-ring follow-up. |
| `test_ring_robustness_v8_followup4.py` | Synthetic and saved-output checks for ring robustness calculations. |
| `test_v8.py` | Tests for v8 source-workbook, exposure and population claims. |

### 6. Input files kept beside the code

| File | What it does |
|---|---|
| `6.xlsx` | Saudi Irrigation Organization open-data workbook (source for the irrigation context table) |
| `8.xlsx` | Saudi Irrigation Organization open-data workbook (source for the irrigation context table) |
| `allocation_options_template.csv` | empty template for optional allocation inputs |
| `jeddah_coastline_ne10m.csv` | coastline points (Natural Earth 10 m) used for distance to coast |
| `sio_irrigation_2020_2022.csv` | irrigation context table, earlier build |
| `sio_irrigation_2020_2022_v8.csv` | irrigation context table rebuilt from the two workbooks |

### 7. Later analyses

| File | What it does |
|---|---|
| `benchmark_models_v11.py` | Scores XGBoost, random forest, gradient boosting and linear regression on the same cells, predictors and spatial folds. |
| `tradeoff_illustration_v11.py` | NEGI on measured contrasts, and irrigation energy per degree of measured cooling. |
| `leverage_and_identity_v11.py` | Leverage shares of the dose classes, and the own-only slope rebuilt from the joint regressions. |

### 8. Robustness analyses after the supervisor's review

| File | What it does |
|---|---|
| `revision_r1_analyses.py` | Emissivity diagnostic and bound, contrast for each dose, slope with an intercept, model sensitivity, residual variogram, NEGI weights, population counts. |
| `revision_r1_gate3.py` | Gates 2 and 3 on the primary match. |
| `revision_r1_gate3_reretrieved.py` | The same with re-retrieved LST. |
| `revision_r1_reretrieved_contrasts.py` | Primary match with re-retrieved LST. |
| `revision_r1_ndvi_thresholds.py` | Primary match on the four panels with other NDVI thresholds. |
| `revision_r1_psf_recovery.py` | Recovery of a known effect in a synthetic landscape blurred by a 150 m point-spread function. |
| `revision_r1_scene_counts.py` | Scenes per summer month, from `code/gee/panel_meta.json`. |
| `revision_r1_rerun_compare.py` | Compares a full rerun with the saved tables. |
| `revision_r1_fig1_map.py` | Map of the cell classes (Fig. 1). |
| `revision_r1_figures.py` | Dose contrasts (Fig. 3) and NEGI weights (Fig. 5). |

## code/gee

### Earth Engine export scripts

| File | What it does |
|---|---|
| `attach_landcover.js` | Earth Engine Code Editor script (JavaScript) |
| `export_external_pixel_counts_v8.py` | Export unique external 30 m greening counts for each classified 90 m cell. |
| `export_external_pixel_subrings_v8_followup5.py` | Export nested unique external greening counts at 30, 60, 90, 180, 300 m. |
| `export_panel.js` | Earth Engine Code Editor script (JavaScript) |
| `export_panel.py` | Export the cell panel for the framework using Earth Engine's Python API. |
| `export_pixel_centered_isolation.py` | Export an exact 30 m pixel-centred 300 m external-greening screen. |
| `fetch_landcover.py` | Fetch the land-cover labels from Earth Engine without an asset upload or a Drive export. |
| `gee_monthly_isolation.py` | Export endpoint monthly NDVI and a complete 30 m greening-neighbourhood screen. |
| `landsat_scenes.py` | Kept from the first version of the project: finds the scenes behind a single LST composite. No result of the paper uses it. |
| `seoul_stage1_lst.js` | Stage 1 only for Seoul: summer land surface temperature (Landsat 8 and 9, 2023 to 2025) inside the city boundary, averaged by vegetation class. Descriptive; feeds the demo map. |
| `world_cities_stage1_lst.js` | Stage 1 only for eight more cities (Busan, Jeddah, Riyadh, Dubai, Cairo, Tokyo, Phoenix, Madrid) over each GHSL 2020 urban centre. Descriptive; feeds the demo maps. |
| `gee_r1_lst_reretrieval.py` | LST re-retrieved with an emissivity that follows the vegetation; output in `panel_lst_reretrieved_r1.csv.gz`. |
| `gee_r1_export_panel_thresholds.py` | `export_panel.py` with the two NDVI thresholds as arguments. |

### Saved exports (inputs to the analysis)

| File | What it is |
|---|---|
| `Jeddah_landcover.csv` | land-cover label of each point in the list below |
| `Jeddah_points_for_gee.csv` | point list for the land-cover export |
| `monthly_isolation_raw.csv` | monthly NDVI and isolation of the greened cells (earlier version, kept for the version check) |
| `monthly_isolation_raw.json` | recipe, checks and counts of the export with the same name |
| `monthly_isolation_raw_v2.csv` | monthly NDVI and isolation of the greened cells (earlier version, kept for the version check) |
| `monthly_isolation_raw_v2.json` | recipe, checks and counts of the export with the same name |
| `monthly_isolation_raw_v3_oldrecipe.csv` | monthly NDVI and isolation of the greened cells (earlier version, kept for the version check) |
| `monthly_isolation_raw_v3_oldrecipe.json` | recipe, checks and counts of the export with the same name |
| `monthly_isolation_raw_v4.csv` | monthly NDVI and isolation of the greened cells (version used) |
| `monthly_isolation_raw_v4.json` | recipe, checks and counts of the export with the same name |
| `panel.csv.gz` | the 90 m cell panel, May to September |
| `panel_jun_sep.csv.gz` | the same for June to September |
| `panel_jun_sep_meta.json` | recipe, checks and counts of the export with the same name |
| `panel_lst_reretrieved_r1.csv.gz` | LST re-retrieved with an emissivity that follows the vegetation |
| `panel_meta.json` | recipe, checks and counts of the export with the same name |
| `panel_thr_nv010_g030_r1.csv.gz` | cell panel with NDVI below 0.10 as bare and from 0.30 as greened |
| `panel_thr_nv010_g030_r1_meta.json` | recipe, checks and counts of the export with the same name |
| `panel_thr_nv015_g025_r1.csv.gz` | cell panel with NDVI below 0.15 as bare and from 0.25 as greened |
| `panel_thr_nv015_g025_r1_meta.json` | recipe, checks and counts of the export with the same name |
| `panel_thr_nv015_g035_r1.csv.gz` | cell panel with NDVI below 0.15 as bare and from 0.35 as greened |
| `panel_thr_nv015_g035_r1_meta.json` | recipe, checks and counts of the export with the same name |
| `panel_thr_nv020_g030_r1.csv.gz` | cell panel with NDVI below 0.20 as bare and from 0.30 as greened |
| `panel_thr_nv020_g030_r1_meta.json` | recipe, checks and counts of the export with the same name |
| `pixel_external_counts_v8_raw.csv` | greened pixels within 90, 180 and 300 m of each greened cell |
| `pixel_external_counts_v8_raw.json` | recipe, checks and counts of the export with the same name |
| `pixel_external_subrings_v8_followup5_raw.csv` | the same at 30 and 60 m |
| `pixel_external_subrings_v8_followup5_raw.json` | recipe, checks and counts of the export with the same name |
| `pixel_isolation_raw.csv` | pixel-centred isolation within 300 m |
| `pixel_isolation_raw.json` | recipe, checks and counts of the export with the same name |

The columns of the panel are explained in the [data notes](DATA.md).

## code/negi_original

| File | What it does |
|---|---|
| `NEGI_Framework.py` | Index module: surrogate pipeline, pathways and the Normalized Environmental Gain Index. The paper uses its definitions and algebra; no value from it is reported. |

## tables

### 1. Machine-learning model and counterfactual gates

| File | Population | How to read it |
|---|---|---|
| `model_cv.csv` | held-out non-greened model sample | Absolute-LST skill; not effect validation |
| `model_importance.csv` | training cells of Model B, full fit | Share of the gain each predictor brings to the fit; not the effect of a variable |
| `test_by_coast.csv` | concurrent-change matched sensitivity: 744 outside / 310 built-up | This match only; for the primary match see `revision_r1/r1_gate3_primary.csv` |
| `test_by_dose.csv` | concurrent-change matched sensitivity: 744 outside / 310 built-up | This match only; for the primary match see `revision_r1/r1_gate3_primary.csv` |
| `test_by_setting.csv` | concurrent-change matched sensitivity: 744 outside / 310 built-up | This match only; for the primary match see `revision_r1/r1_gate3_primary.csv` |
| `test_region_holdouts.csv` | concurrent-change matched sensitivity: 744 outside / 310 built-up | This match only; for the primary match see `revision_r1/r1_gate3_primary.csv` |
| `test_support_coasts.csv` | concurrent-change matched sensitivity: 744 outside / 310 built-up | This match only; for the primary match see `revision_r1/r1_gate3_primary.csv` |
| `test_support_counts.csv` | concurrent-change matched sensitivity: 744 outside / 310 built-up | This match only; for the primary match see `revision_r1/r1_gate3_primary.csv` |
| `test_supported.csv` | concurrent-change matched sensitivity: 744 outside / 310 built-up | This match only; for the primary match see `revision_r1/r1_gate3_primary.csv` |
| `test_supported_by_dose.csv` | concurrent-change matched sensitivity: 744 outside / 310 built-up | This match only; for the primary match see `revision_r1/r1_gate3_primary.csv` |

In the `test_*` tables and in `r1_gate3_*`, `status` reads `tolerance_not_set` because no tolerance was fixed before the analysis. The column `agrees` is then `False` by default and does not record a failed test.

### 2. Matched contrasts (primary estimates and leverage)

| File | Population | How to read it |
|---|---|---|
| `cells.csv` | exported cell panel or primary proximity subset | Read class and matching fields |
| `coastal_block_counts.csv` | concurrent-change matched sensitivity, with all-classified counts where labelled | Read n_treated versus n_treated_matched columns |
| `figure1_population_comparison_v8.csv` | primary pre-treatment-only matched panel | Setting and dose are identified by row |
| `headline_block_v8.csv` | primary pre-treatment-only matched panel | Setting and dose are identified by row |
| `logic_block_deletions.csv` | mixed matching sensitivities | Read specification, setting and subset columns; not interchangeable |
| `logic_block_summary.csv` | mixed matching sensitivities | Read specification, setting and subset columns; not interchangeable |
| `logic_panel_proximity_proxy.csv` | exported cell panel or primary proximity subset | Read class and matching fields |
| `logic_primary_area_mixing.csv` | primary pre-treatment-only matched panel | Use row's setting/dose/subset |
| `logic_primary_class_estimates.csv` | primary pre-treatment-only matched panel | Use row's setting/dose/subset |
| `logic_primary_coastal_difference.csv` | primary pre-treatment-only matched panel | Use row's setting/dose/subset |
| `logic_primary_figure2_dose.csv` | primary pre-treatment-only matched panel | Use row's setting/dose/subset |
| `logic_primary_figure2_estimates.csv` | primary pre-treatment-only matched panel | Use row's setting/dose/subset |
| `logic_primary_figure2_yearly.csv` | primary pre-treatment-only matched panel | Use row's setting/dose/subset |
| `logic_sio_integrity.csv` | agricultural SIO branch-years, not greening cells | Original join checked in v8 audit |
| `measured_balance.csv` | concurrent-change matched sensitivity, with all-classified counts where labelled | Read n_treated versus n_treated_matched columns |
| `measured_by_coast.csv` | concurrent-change matched sensitivity, with all-classified counts where labelled | Read n_treated versus n_treated_matched columns |
| `measured_cluster_diagnostics.csv` | concurrent-change matched sensitivity, with all-classified counts where labelled | Read n_treated versus n_treated_matched columns |
| `measured_dose.csv` | concurrent-change matched sensitivity, with all-classified counts where labelled | Read n_treated versus n_treated_matched columns |
| `measured_estimates.csv` | concurrent-change matched sensitivity, with all-classified counts where labelled | Read n_treated versus n_treated_matched columns |
| `measured_geographic_dose.csv` | concurrent-change matched sensitivity, with all-classified counts where labelled | Read n_treated versus n_treated_matched columns |
| `measured_region_influence.csv` | concurrent-change matched sensitivity, with all-classified counts where labelled | Read n_treated versus n_treated_matched columns |
| `measured_sensitivity.csv` | concurrent-change matched sensitivity, with all-classified counts where labelled | Read n_treated versus n_treated_matched columns |
| `measured_yearly.csv` | concurrent-change matched sensitivity, with all-classified counts where labelled | Read n_treated versus n_treated_matched columns |
| `population_retention.csv` | concurrent-change matched sensitivity, with all-classified counts where labelled | Read n_treated versus n_treated_matched columns |

### 3. Neighbour exposure, rings and isolation

*Belt* in the file names and in the tables below is the strip at 21.3° ≤ latitude < 21.4° N in the south of the study area, where many greened cells lie close together. It was an exploratory subgroup, and the paper does not use it.

| File | Population | How to read it |
|---|---|---|
| `combined_class_relative_spread_v8_followup2.csv` | primary outside matched four own-dose classes | Range divided by absolute mean class slope |
| `combined_class_spread_v8_followup.csv` | primary outside matched four own-dose classes | Historical absolute class-slope spread, superseded by relative table |
| `combined_exposure_effects_v8.csv` | primary pre-treatment-only matched cells by setting and own-dose class | Own and own-plus-external denominators are descriptive |
| `combined_exposure_fig5a_v8.csv` | 744/310 concurrent-change sensitivity matched population | Hypothetical irrigation ratios; no resource ranking |
| `combined_exposure_isolation_v8.csv` | primary outside matched isolation subsets by own-dose class | High-dose isolated samples are sparse or empty |
| `isolation_balance_v8_followup2.csv` | primary outside matched 1–2-pixel class | Expanded calibration on three continuous and two binary margins |
| `isolation_covariates_v8_followup.csv` | primary outside matched 1–2-pixel class | Baseline covariates by radius-defined isolation |
| `isolation_reweighted_slopes_v8_followup.csv` | primary outside matched 1–2-pixel class | Earlier three-continuous-covariate calibration |
| `isolation_subgroups_v8_followup2.csv` | primary outside matched 1–2-pixel class | Unweighted within-group comparisons; under-20 rows diagnostic |
| `isolation_subgroups_v8_followup3.csv` | primary outside matched 1–2-pixel cells by radius, own dose, and belt | Unweighted selected-site comparison; rows under 20 cells diagnostic only |
| `joint_exposure_collinearity_v8_followup3.csv` | all 15 earlier primary-outside joint own/external regression rows | Uncentred design geometry and zero-external share; full rank does not identify causal split |
| `joint_exposure_regression_v8_followup2.csv` | primary outside matched cells, all and specified own-dose classes | Zero-intercept conditional association, not causal decomposition |
| `pixel_isolation_by_dose_v8.csv` | primary pre-treatment-only matched panel | Setting and dose are identified by row |
| `pixel_subring_collinearity_v8_followup6.csv` | same 419 cells and 32 blocks | Pairwise uncentred cosines, Pearson correlations and zero-count shares |
| `pixel_subring_pair_differences_v8_followup7.csv` | same 419 cells and 2,000 paired block draws | Three direct within-90 m coefficient differences and intervals |
| `pixel_subring_regression_v8_followup6.csv` | primary outside matched 1–2-pixel treated cells (419, 32 blocks) | Fine 0–30/30–60/60–90 m and coarse 0–30/30–90 m joint fits |
| `ring_exposure_regression_v8_followup3.csv` | primary outside matched treated cells, all/1–2/belt/non-belt groups | Four-column zero-intercept matched-contrast regression; descriptive, not causal ring response |
| `ring_leave_one_block_out_v8_followup4.csv` | primary outside matched 1–2-pixel class, 32 separate treated-block deletions | Refitted matched contrasts; descriptive one-block leverage sensitivity |
| `ring_leave_one_block_summary_v8_followup4.csv` | same 32 primary outside 1–2-pixel block deletions | Range and largest change of the 0–90 m coefficient; not an interval |
| `ring_pair_collinearity_v8_followup4.csv` | primary outside matched treated, all/1–2/belt/non-belt groups | Pairwise external-ring geometry and three-/four-column condition numbers |
| `ring_reduced_coefficients_v8_followup5.csv` | primary outside matched 1–2-pixel treated cells (419, 32 blocks) | Full, far-ring-omitted and merged-outer-ring zero-intercept fits; paired block draws |
| `ring_reduced_coefficients_v8_followup6.csv` | primary outside matched 1–2-pixel treated cells (419, 32 blocks) | Full, far-ring-omitted and merged-outer-ring fits, reproduced from follow-up 5 |
| `ring_reduced_comparisons_v8_followup5.csv` | same 419 cells and 2,000 spatial-block draws | Paired own/near-ring changes relative to the full four-term model |
| `ring_reduced_comparisons_v8_followup6.csv` | same 419 cells and 2,000 paired spatial-block draws | Includes the middle-ring coefficient change after omitting the far ring |

### 4. Calendar, monthly and export-version checks

| File | Population | How to read it |
|---|---|---|
| `gee_common_month_composition_v6.csv` | May–September versus June–September panel | Row identifies full, shared or paired subset |
| `gee_common_month_overlap.csv` | May–September versus June–September panel | Row identifies full, shared or paired subset |
| `gee_common_month_overlap_v2.csv` | May–September versus June–September panel | Row identifies full, shared or paired subset |
| `gee_common_month_overlap_v6.csv` | May–September versus June–September panel | Row identifies full, shared or paired subset |
| `gee_common_month_paired.csv` | May–September versus June–September panel | Row identifies full, shared or paired subset |
| `gee_common_month_paired_v2.csv` | May–September versus June–September panel | Row identifies full, shared or paired subset |
| `gee_common_month_paired_v6.csv` | May–September versus June–September panel | Row identifies full, shared or paired subset |
| `gee_common_month_primary.csv` | May–September versus June–September panel | Row identifies full, shared or paired subset |
| `gee_common_month_primary_v2.csv` | May–September versus June–September panel | Row identifies full, shared or paired subset |
| `gee_common_month_primary_v6.csv` | May–September versus June–September panel | Row identifies full, shared or paired subset |
| `gee_exact_isolation_effects_from_raw_v2_INVALID.csv` | primary and narrower matched panels, cell-centre screen | Use row specification; INVALID file is preserved, not evidence |
| `gee_exact_isolation_effects_from_raw_v4.csv` | primary and narrower matched panels, cell-centre screen | Use row specification; INVALID file is preserved, not evidence |
| `gee_isolation_dose1_comparison_v5_INVALID.csv` | primary matched panel, neighbour-screen sensitivity | Filename marks preserved invalid variants |
| `gee_isolation_dose1_comparison_v5_corrected.csv` | primary matched panel, neighbour-screen sensitivity | Filename marks preserved invalid variants |
| `gee_isolation_within_strata_v6.csv` | primary matched panel, pixel-screen sensitivity | Selected isolated sites are not the full class |
| `gee_month_composite_changes.csv` | May–September versus June–September panel | Row identifies full, shared or paired subset |
| `gee_monthly_ndvi_by_month_belt_v6.csv` | all NDVI-classified cells, monthly export | Filename marks superseded or old-recipe variants |
| `gee_monthly_persistence_from_raw_v2.csv` | all NDVI-classified cells, monthly export | Filename marks superseded or old-recipe variants |
| `gee_monthly_persistence_from_raw_v2_prior.csv` | all NDVI-classified cells, monthly export | Filename marks superseded or old-recipe variants |
| `gee_monthly_persistence_from_raw_v3_oldrecipe.csv` | all NDVI-classified cells, monthly export | Filename marks superseded or old-recipe variants |
| `gee_monthly_persistence_from_raw_v4.csv` | all NDVI-classified cells, monthly export | Filename marks superseded or old-recipe variants |
| `gee_monthly_raw_diagnostics_v2.csv` | all NDVI-classified cells, monthly export | Filename marks superseded or old-recipe variants |
| `gee_monthly_raw_diagnostics_v3_oldrecipe.csv` | all NDVI-classified cells, monthly export | Filename marks superseded or old-recipe variants |
| `gee_monthly_raw_diagnostics_v4.csv` | all NDVI-classified cells, monthly export | Filename marks superseded or old-recipe variants |
| `gee_neighbor_count_gradient_lst_tercile_v7_PRINTFAIL.csv` | primary matched panel, neighbour-screen sensitivity | Filename marks preserved invalid variants |
| `gee_neighbor_count_gradient_lst_tercile_v7_verified.csv` | primary matched panel, neighbour-screen sensitivity | Filename marks preserved invalid variants |
| `gee_neighbor_count_gradient_v7.csv` | primary matched panel, neighbour-screen sensitivity | Filename marks preserved invalid variants |
| `gee_pixel_centered_isolation_effects_v7.csv` | primary matched panel, pixel-screen sensitivity | Selected isolated sites are not the full class |
| `gee_raw_version_comparison.csv` | all NDVI-classified cells, monthly export | Filename marks superseded or old-recipe variants |

### 5. Sensitivity and reviewer diagnostics

| File | Population | How to read it |
|---|---|---|
| `followup_area_mixing.csv` | mixed matching sensitivities | Read specification, setting and subset columns; not interchangeable |
| `followup_bias_scenarios.csv` | mixed matching sensitivities | Read specification, setting and subset columns; not interchangeable |
| `followup_bias_tipping.csv` | mixed matching sensitivities | Read specification, setting and subset columns; not interchangeable |
| `followup_coastal_difference.csv` | mixed matching sensitivities | Read specification, setting and subset columns; not interchangeable |
| `followup_control_selection_primary.csv` | primary pre-treatment-only matched panel | Use row's setting/dose/subset |
| `followup_matching_specifications.csv` | mixed matching sensitivities | Read specification, setting and subset columns; not interchangeable |
| `followup_specification_balance.csv` | mixed matching sensitivities | Read specification, setting and subset columns; not interchangeable |
| `followup_specification_comparison.csv` | mixed matching sensitivities | Read specification, setting and subset columns; not interchangeable |
| `reviewer_9pixel_profiles.csv` | mixed matching sensitivities | Read specification, setting and subset columns; not interchangeable |
| `reviewer_baseline_only_mix.csv` | mixed matching sensitivities | Read specification, setting and subset columns; not interchangeable |
| `reviewer_caliper_by_dose.csv` | mixed matching sensitivities | Read specification, setting and subset columns; not interchangeable |
| `reviewer_caliper_lst_interaction.csv` | mixed matching sensitivities | Read specification, setting and subset columns; not interchangeable |
| `reviewer_dose_leverage.csv` | mixed matching sensitivities | Read specification, setting and subset columns; not interchangeable |
| `reviewer_holdout_coverage.csv` | mixed matching sensitivities | Read specification, setting and subset columns; not interchangeable |
| `reviewer_placebo_lst_terciles.csv` | mixed matching sensitivities | Read specification, setting and subset columns; not interchangeable |

### 6. Hypothetical water and energy ledger

| File | Population | How to read it |
|---|---|---|
| `allocation_selected.csv` | hypothetical scenario on narrower matched panel or optional allocation | No municipal ranking established |
| `decision_bare_places_model.csv` | hypothetical scenario on narrower matched panel or optional allocation | No municipal ranking established |
| `decision_by_coast.csv` | hypothetical scenario on narrower matched panel or optional allocation | No municipal ranking established |
| `decision_pairwise.csv` | hypothetical scenario on narrower matched panel or optional allocation | No municipal ranking established |
| `decision_ranking.csv` | hypothetical scenario on narrower matched panel or optional allocation | No municipal ranking established |
| `decision_scenarios.csv` | hypothetical scenario on narrower matched panel or optional allocation | No municipal ranking established |
| `decision_summary.csv` | hypothetical scenario on narrower matched panel or optional allocation | No municipal ranking established |
| `energy.csv` | hypothetical resource factors or narrower-sensitivity conversion | Not measured irrigation or net energy |
| `sio_supply_depths.csv` | agricultural SIO branch-years, not greening cells | Original join checked in v8 audit |
| `sio_workbook_join_audit_v8.csv` | agricultural SIO branch-years, not greening cells | Original join checked in v8 audit |
| `structural_ratio_sensitivity.csv` | hypothetical resource factors or narrower-sensitivity conversion | Not measured irrigation or net energy |
| `water.csv` | hypothetical resource factors or narrower-sensitivity conversion | Not measured irrigation or net energy |

### 7. Inventories, review queue and checksums

| File | Population | How to read it |
|---|---|---|
| `SHA256SUMS.txt` | - | checksum list written with the package |
| `SHA256SUMS_v8.txt` | - | checksum list written with the package |
| `imagery_review_queue_v7.csv` | unlabelled stratified review queue, 200 cells | No land-use labels available |
| `results.json` | - | combined results of the main pipeline run |
| `table_population_v8.csv` | all table filenames in v8 | Inventory metadata only; blinded key not opened |
| `table_population_v8_followup10.csv` | all table CSV filenames in the v10 package | Current inventory metadata only; blinded key not opened |
| `table_population_v8_followup2.csv` | all table CSV filenames through follow-up 2 | Versioned inventory only; blinded key not opened |
| `table_population_v8_followup3.csv` | all table CSV filenames through follow-up 3 | Versioned inventory only; blinded imagery key not opened |
| `table_population_v8_followup4.csv` | all table CSV filenames through follow-up 4 | Versioned inventory only; blinded imagery key not opened |
| `table_population_v8_followup5.csv` | all table CSV filenames through follow-up 5 | Versioned table inventory; unrun subring export has no result table |
| `table_population_v8_followup6.csv` | all table CSV filenames through follow-up 6 | Versioned inventory; 30/60 m Earth Engine export still unrun |
| `table_population_v8_followup8.csv` | all table CSV filenames through follow-up 8 | Versioned one-to-one inventory |

`tables/imagery_sampling_key_v7.csv` is listed in the inventory but withheld from the repository (blinded review key).

## tables/revision_v11

| File | What it holds |
|---|---|
| `leverage_share_check_v11.csv` | leverage shares recomputed from the cells ([note](LEVERAGE_AND_IDENTITY.md)) |
| `own_only_vs_joint_identity_v11.csv` | own-only slope rebuilt from the joint regressions, five specifications ([note](LEVERAGE_AND_IDENTITY.md)) |
| `model_benchmark_v11.csv` | held-out skill of four regressors on the training cells of Model B |
| `tradeoff_illustration_v11.csv` | NEGI on measured contrasts and irrigation energy per degree, by dose class |

## tables/revision_r1

The analyses behind these tables are described in the [robustness note](ROBUSTNESS.md).

| File | What it holds |
|---|---|
| `r1_dose_contrasts.csv` | mean contrast for each dose from 1 to 9 pixels |
| `r1_slope_intercept.csv` | slope with and without an intercept |
| `r1_emissivity_diagnostic.csv`, `r1_emissivity_bound.csv` | product emissivity before and after greening, and a bound for its effect on the slope |
| `r1_reretrieved_contrasts.csv`, `r1_gate3_primary_reretrieved.csv` | contrasts and gates with re-retrieved LST |
| `r1_gate3_primary.csv` | gates 2 and 3 on the primary match |
| `r1_ndvi_thresholds.csv` | contrasts under other NDVI thresholds |
| `r1_model_sensitivity.csv`, `r1_variogram.csv` | model skill under other settings, and spatial correlation of its residuals |
| `r1_psf_recovery.csv` | recovery test with a blurred synthetic landscape |
| `r1_negi_weights.csv` | NEGI for other weights and cost exponents |
| `r1_populations.csv`, `r1_scene_counts.csv` | sample counts and scenes per month |
| `r1_rerun_comparison.csv` | full rerun against the saved tables |

## figures

| Folder | What it holds |
|---|---|
| `figures/png`, `figures/pdf` | the five figures of the pipeline, as images and as vector graphics |
| `figures/r1` | cell classes (Fig. 1), dose contrasts (Fig. 3) and NEGI weights (Fig. 5) |

## manuscript

Earlier working drafts that four tests read. They are not the paper; see [`manuscript/README.md`](../manuscript/README.md).

## docs/demo

| File | What it is |
|---|---|
| `index.html` | The demo in English and Arabic: the Jeddah results with an adjustable tolerance, water costs in US dollars, and descriptive maps of surface temperature for 20 cities. The address ending `?view=paper` shows the results only. |
| `sw.js`, `manifest.webmanifest`, `icon-192.png`, `icon-512.png` | Let the demo be installed and used without internet after the first visit. |
