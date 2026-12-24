# Paper index

Where every figure and table of the paper lives in this repository, and which script writes it. The commands and their run times are in [`REPRODUCE.md`](../REPRODUCE.md), section 4; single numbers quoted in the text are traced in [`paper_values.csv`](paper_values.csv).

Figure files kept their working numbers when the paper was put together, so `fig3_model_test.png`, for example, is Fig. 4 of the paper. PNG files with a counterpart in [`figures/pdf/`](../figures/pdf) are also available as vector graphics.

## Figures

| Paper | File | Shows | Script |
| --- | --- | --- | --- |
| Fig. 1 | [`fig_r1_cell_classes.png`](../figures/r1/fig_r1_cell_classes.png) | Cell classes of the 90 m panel | [`revision_r1_fig1_map.py`](../code/src/revision_r1_fig1_map.py) |
| Fig. 2 | [`fig2_cooling.png`](../figures/png/fig2_cooling.png) | Measured contrasts and placebo of the primary match | [`regenerate_fig2.py`](../code/src/regenerate_fig2.py) |
| Fig. 3 | [`fig_r1_dose_contrasts.png`](../figures/r1/fig_r1_dose_contrasts.png) | Measured contrast for each dose from 1 to 9 | [`revision_r1_figures.py`](../code/src/revision_r1_figures.py) |
| Fig. 4 | [`fig3_model_test.png`](../figures/png/fig3_model_test.png) | Model skill, and predicted against measured contrast | [`run_framework.py`](../code/src/run_framework.py) |
| Fig. 5 | [`fig_r1_negi_weights.png`](../figures/r1/fig_r1_negi_weights.png) | NEGI for other weights and cost exponents | [`revision_r1_figures.py`](../code/src/revision_r1_figures.py) |
| Fig. S1 | [`fig4_water_energy.png`](../figures/png/fig4_water_energy.png) | Water and desalination energy per hectare for three irrigation cases | [`run_framework.py`](../code/src/run_framework.py) |
| Fig. S2 | [`fig5_decision.png`](../figures/png/fig5_decision.png) | Water and energy per degree of measured cooling, by dose class | [`run_framework.py`](../code/src/run_framework.py) |

## Tables

| Paper | File | Shows | Script |
| --- | --- | --- | --- |
| Table 1 | - | Stages of the framework | see `code/src/fw_pipeline.py` |
| Table 2 | [`headline_block_v8.csv`](../tables/headline_block_v8.csv)<br>[`logic_primary_class_estimates.csv`](../tables/logic_primary_class_estimates.csv) | Measured contrasts by dose class | [`headline_block_v8.py`](../code/src/headline_block_v8.py)<br>[`logic_sensitivity.py`](../code/src/logic_sensitivity.py) |
| Table 3 | [`own_only_vs_joint_identity_v11.csv`](../tables/revision_v11/own_only_vs_joint_identity_v11.csv) | Own-only slope as own and external terms | [`leverage_and_identity_v11.py`](../code/src/leverage_and_identity_v11.py) |
| Table 4 | [`model_benchmark_v11.csv`](../tables/revision_v11/model_benchmark_v11.csv) | Four regressors compared | [`benchmark_models_v11.py`](../code/src/benchmark_models_v11.py) |
| Table 5 | [`r1_model_sensitivity.csv`](../tables/revision_r1/r1_model_sensitivity.csv) | Skill of the model under other settings | [`revision_r1_analyses.py`](../code/src/revision_r1_analyses.py) |
| Table 6 | [`test_support_counts.csv`](../tables/test_support_counts.csv)<br>[`test_by_dose.csv`](../tables/test_by_dose.csv) | Gates 2 and 3 by dose class | [`run_framework.py`](../code/src/run_framework.py) |
| Table 7 | [`decision_summary.csv`](../tables/decision_summary.csv) | Water and energy per degree of measured cooling | [`run_framework.py`](../code/src/run_framework.py) |
| Table 8 | [`tradeoff_illustration_v11.csv`](../tables/revision_v11/tradeoff_illustration_v11.csv) | NEGI on measured contrasts | [`tradeoff_illustration_v11.py`](../code/src/tradeoff_illustration_v11.py) |

## Supplementary tables

| Paper | File | Shows | Script |
| --- | --- | --- | --- |
| Table S1 | [`r1_scene_counts.csv`](../tables/revision_r1/r1_scene_counts.csv) | Landsat 8 scenes per summer month | [`revision_r1_scene_counts.py`](../code/src/revision_r1_scene_counts.py) |
| Table S2 | [`r1_variogram.csv`](../tables/revision_r1/r1_variogram.csv) | Semivariogram of the held-out residuals | [`revision_r1_analyses.py`](../code/src/revision_r1_analyses.py) |
| Table S3 | [`model_benchmark_v11.csv`](../tables/revision_v11/model_benchmark_v11.csv) | Four regressors on the same cells, predictors and folds | [`benchmark_models_v11.py`](../code/src/benchmark_models_v11.py) |
| Table S4 | [`r1_psf_recovery.csv`](../tables/revision_r1/r1_psf_recovery.csv) | Recovery test with a blurred synthetic landscape | [`revision_r1_psf_recovery.py`](../code/src/revision_r1_psf_recovery.py) |
| Table S5 | [`leverage_share_check_v11.csv`](../tables/revision_v11/leverage_share_check_v11.csv) | Leverage shares of the dose classes | [`leverage_and_identity_v11.py`](../code/src/leverage_and_identity_v11.py) |
| Table S6 | [`own_only_vs_joint_identity_v11.csv`](../tables/revision_v11/own_only_vs_joint_identity_v11.csv) | Own-only slope rebuilt from the joint regressions | [`leverage_and_identity_v11.py`](../code/src/leverage_and_identity_v11.py) |
| Table S7 | [`r1_rerun_comparison.csv`](../tables/revision_r1/r1_rerun_comparison.csv) | Full rerun of the pipeline against the saved tables | [`revision_r1_rerun_compare.py`](../code/src/revision_r1_rerun_compare.py) |
| Table S8 | [`headline_block_v8.csv`](../tables/headline_block_v8.csv) | Pooled slope, leverage and result without the leading block | [`headline_block_v8.py`](../code/src/headline_block_v8.py) |
| Table S9 | [`logic_primary_class_estimates.csv`](../tables/logic_primary_class_estimates.csv) | Contrasts per cell and per pixel, by dose class | [`logic_sensitivity.py`](../code/src/logic_sensitivity.py) |
| Table S10 | [`logic_primary_figure2_yearly.csv`](../tables/logic_primary_figure2_yearly.csv) | Contrast by year (Fig. 2a) | [`regenerate_fig2.py`](../code/src/regenerate_fig2.py) |
| Table S11 | [`logic_primary_figure2_estimates.csv`](../tables/logic_primary_figure2_estimates.csv) | Slopes and placebo (Fig. 2b, c) | [`regenerate_fig2.py`](../code/src/regenerate_fig2.py) |
| Table S12 | [`r1_dose_contrasts.csv`](../tables/revision_r1/r1_dose_contrasts.csv) | Mean contrast for each dose from 1 to 9 | [`revision_r1_analyses.py`](../code/src/revision_r1_analyses.py) |
| Table S13 | [`r1_slope_intercept.csv`](../tables/revision_r1/r1_slope_intercept.csv) | Slope with and without an intercept | [`revision_r1_analyses.py`](../code/src/revision_r1_analyses.py) |
| Table S14 | [`ring_reduced_coefficients_v8_followup6.csv`](../tables/ring_reduced_coefficients_v8_followup6.csv) | Joint regressions with distance rings | [`analyze_ring_reduced_v8_followup6.py`](../code/src/analyze_ring_reduced_v8_followup6.py) |
| Table S15 | [`pixel_subring_regression_v8_followup6.csv`](../tables/pixel_subring_regression_v8_followup6.csv) | Joint regressions with rings inside 90 m | [`analyze_pixel_subrings_v8_followup6.py`](../code/src/analyze_pixel_subrings_v8_followup6.py) |
| Table S16 | [`ring_pair_collinearity_v8_followup4.csv`](../tables/ring_pair_collinearity_v8_followup4.csv) | Collinearity of the distance rings | [`analyze_ring_robustness_v8_followup4.py`](../code/src/analyze_ring_robustness_v8_followup4.py) |
| Table S17 | [`pixel_subring_collinearity_v8_followup6.csv`](../tables/pixel_subring_collinearity_v8_followup6.csv) | Collinearity of the inner rings | [`analyze_pixel_subrings_v8_followup6.py`](../code/src/analyze_pixel_subrings_v8_followup6.py) |
| Table S18 | [`pixel_subring_pair_differences_v8_followup7.csv`](../tables/pixel_subring_pair_differences_v8_followup7.csv) | Differences between inner-ring coefficients | [`analyze_subring_contrasts_v8_followup7.py`](../code/src/analyze_subring_contrasts_v8_followup7.py) |
| Table S19 | [`isolation_balance_v8_followup2.csv`](../tables/isolation_balance_v8_followup2.csv) | Isolated 1–2-pixel cells after reweighting | [`analyze_joint_exposure_v8_followup2.py`](../code/src/analyze_joint_exposure_v8_followup2.py) |
| Table S20 | [`model_cv.csv`](../tables/model_cv.csv) | Skill of the temperature model on held-out blocks | [`run_framework.py`](../code/src/run_framework.py) |
| Table S21 | [`model_importance.csv`](../tables/model_importance.csv) | Gain share of each predictor | [`run_framework.py`](../code/src/run_framework.py) |
| Table S22 | [`r1_model_sensitivity.csv`](../tables/revision_r1/r1_model_sensitivity.csv) | Skill without coordinates, without emissivity, and with random folds | [`revision_r1_analyses.py`](../code/src/revision_r1_analyses.py) |
| Table S23 | [`test_support_counts.csv`](../tables/test_support_counts.csv) | Cells inside the support of the model (gate 2) | [`run_framework.py`](../code/src/run_framework.py) |
| Table S24 | [`test_by_dose.csv`](../tables/test_by_dose.csv) | Predicted against measured contrast, by dose class (gate 3) | [`run_framework.py`](../code/src/run_framework.py) |
| Table S25 | [`test_by_setting.csv`](../tables/test_by_setting.csv) | Predicted against measured contrast, by setting | [`run_framework.py`](../code/src/run_framework.py) |
| Table S26 | [`test_supported_by_dose.csv`](../tables/test_supported_by_dose.csv) | Gate 3 on supported cells only | [`run_framework.py`](../code/src/run_framework.py) |
| Table S27 | [`decision_bare_places_model.csv`](../tables/decision_bare_places_model.csv) | Greened cells screened as reference for site scenarios | [`run_framework.py`](../code/src/run_framework.py) |
| Table S28 | [`r1_gate3_primary.csv`](../tables/revision_r1/r1_gate3_primary.csv) | Gates 2 and 3 repeated on the primary match | [`revision_r1_gate3.py`](../code/src/revision_r1_gate3.py) |
| Table S29 | [`followup_matching_specifications.csv`](../tables/followup_matching_specifications.csv) | Alternative matching rules and estimators | [`run_followup.py`](../code/src/run_followup.py) |
| Table S30 | [`followup_control_selection_primary.csv`](../tables/followup_control_selection_primary.csv) | Stable or all eligible control cells | [`check_control_selection.py`](../code/src/check_control_selection.py) |
| Table S31 | [`figure1_population_comparison_v8.csv`](../tables/figure1_population_comparison_v8.csv) | Characteristics of the cell classes | [`regenerate_fig1_v8.py`](../code/src/regenerate_fig1_v8.py) |
| Table S32 | [`gee_common_month_primary_v6.csv`](../tables/gee_common_month_primary_v6.csv) | Slopes on June–September composites | [`compare_common_month.py`](../code/src/compare_common_month.py) |
| Table S33 | [`gee_common_month_paired_v6.csv`](../tables/gee_common_month_paired_v6.csv) | The same cells with both sets of months | [`compare_common_month.py`](../code/src/compare_common_month.py) |
| Table S34 | [`r1_emissivity_diagnostic.csv`](../tables/revision_r1/r1_emissivity_diagnostic.csv) | Product emissivity before and after greening | [`revision_r1_analyses.py`](../code/src/revision_r1_analyses.py) |
| Table S35 | [`r1_emissivity_bound.csv`](../tables/revision_r1/r1_emissivity_bound.csv) | Bound for the effect of a higher emissivity | [`revision_r1_analyses.py`](../code/src/revision_r1_analyses.py) |
| Table S36 | [`r1_reretrieved_contrasts.csv`](../tables/revision_r1/r1_reretrieved_contrasts.csv) | Contrasts with re-retrieved LST | [`revision_r1_reretrieved_contrasts.py`](../code/src/revision_r1_reretrieved_contrasts.py) |
| Table S37 | [`r1_gate3_primary_reretrieved.csv`](../tables/revision_r1/r1_gate3_primary_reretrieved.csv) | Gates 2 and 3 with re-retrieved LST | [`revision_r1_gate3_reretrieved.py`](../code/src/revision_r1_gate3_reretrieved.py) |
| Table S38 | [`r1_ndvi_thresholds.csv`](../tables/revision_r1/r1_ndvi_thresholds.csv) | Contrasts under other NDVI thresholds | [`revision_r1_ndvi_thresholds.py`](../code/src/revision_r1_ndvi_thresholds.py) |
| Table S39 | [`decision_summary.csv`](../tables/decision_summary.csv) | Water and energy per degree of cooling, central case | [`run_framework.py`](../code/src/run_framework.py) |
| Table S40 | [`decision_scenarios.csv`](../tables/decision_scenarios.csv) | The same for all water and energy cases | [`run_framework.py`](../code/src/run_framework.py) |
| Table S41 | [`water.csv`](../tables/water.csv) | Irrigation depth and volume per hectare | [`run_framework.py`](../code/src/run_framework.py) |
| Table S42 | [`energy.csv`](../tables/energy.csv) | Energy per cubic metre for each water source | [`run_framework.py`](../code/src/run_framework.py) |
| Table S43 | [`tradeoff_illustration_v11.csv`](../tables/revision_v11/tradeoff_illustration_v11.csv) | NEGI and energy per degree on measured contrasts | [`tradeoff_illustration_v11.py`](../code/src/tradeoff_illustration_v11.py) |
| Table S44 | [`r1_negi_weights.csv`](../tables/revision_r1/r1_negi_weights.csv) | NEGI for other weights and cost exponents | [`revision_r1_analyses.py`](../code/src/revision_r1_analyses.py) |

Every table is written by the script beside it from the saved exports in [`code/gee/`](../code/gee). What each remaining file is for is in the [file guide](FILE_GUIDE.md).
