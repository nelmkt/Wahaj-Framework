# Paper index

Where every figure and table of the paper lives in this repository, and which script writes it. The commands and their run times are in [`REPRODUCE.md`](../REPRODUCE.md); the main numbers printed in the paper are traced to table, row and column in [`paper_values.csv`](paper_values.csv).

Figure files kept their working numbers when the paper was put together, so `fig3_model_test.png`, for example, is Fig. 4 of the paper. The files in `figures/png` are also there as vector graphics, in [`figures/pdf`](../figures/pdf).

## Figures

| Figure | Shows | File and script |
| --- | --- | --- |
| 1 | Cell classes of the 90 m panel | [`fig_r1_cell_classes.png`](../figures/r1/fig_r1_cell_classes.png)<br>by [`revision_r1_fig1_map.py`](../code/src/revision_r1_fig1_map.py) |
| 2 | Measured contrasts and placebo of the primary match | [`fig2_cooling.png`](../figures/png/fig2_cooling.png)<br>by [`regenerate_fig2.py`](../code/src/regenerate_fig2.py) |
| 3 | Measured contrast for each dose from 1 to 9 | [`fig_r1_dose_contrasts.png`](../figures/r1/fig_r1_dose_contrasts.png)<br>by [`revision_r1_figures.py`](../code/src/revision_r1_figures.py) |
| 4 | Model skill, and predicted against measured contrast | [`fig3_model_test.png`](../figures/png/fig3_model_test.png)<br>by [`run_framework.py`](../code/src/run_framework.py) |
| 5 | NEGI for other weights and cost exponents | [`fig_r1_negi_weights.png`](../figures/r1/fig_r1_negi_weights.png)<br>by [`revision_r1_figures.py`](../code/src/revision_r1_figures.py) |
| S1 | Assumed irrigation depth beside recorded irrigation supply, and the energy that water needs | [`fig4_water_energy.png`](../figures/png/fig4_water_energy.png)<br>by [`run_framework.py`](../code/src/run_framework.py) |
| S2 | Assumed water per degree of measured cooling, and measured against predicted contrast by distance to the coast | [`fig5_decision.png`](../figures/png/fig5_decision.png)<br>by [`run_framework.py`](../code/src/run_framework.py) |

## Tables

| Table | Shows | File and script |
| --- | --- | --- |
| 1 | Stages of the framework | described in the text; the stages run in this order in [`fw_pipeline.py`](../code/src/fw_pipeline.py) |
| 2 | Measured contrasts by dose class | [`headline_block_v8.csv`](../tables/headline_block_v8.csv)<br>by [`headline_block_v8.py`](../code/src/headline_block_v8.py)<br>[`logic_primary_class_estimates.csv`](../tables/logic_primary_class_estimates.csv)<br>by [`logic_sensitivity.py`](../code/src/logic_sensitivity.py) |
| 3 | Own-only slope as own and external terms | [`own_only_vs_joint_identity_v11.csv`](../tables/revision_v11/own_only_vs_joint_identity_v11.csv)<br>by [`leverage_and_identity_v11.py`](../code/src/leverage_and_identity_v11.py) |
| 4 | Four regressors compared | [`model_benchmark_v11.csv`](../tables/revision_v11/model_benchmark_v11.csv)<br>by [`benchmark_models_v11.py`](../code/src/benchmark_models_v11.py) |
| 5 | Skill of the model under other settings | [`r1_model_sensitivity.csv`](../tables/revision_r1/r1_model_sensitivity.csv)<br>by [`revision_r1_analyses.py`](../code/src/revision_r1_analyses.py) |
| 6 | Gates 2 and 3 by dose class | [`test_support_counts.csv`](../tables/test_support_counts.csv)<br>[`test_by_dose.csv`](../tables/test_by_dose.csv)<br>by [`run_framework.py`](../code/src/run_framework.py) |
| 7 | Water and energy per degree of measured cooling | [`decision_summary.csv`](../tables/decision_summary.csv)<br>by [`run_framework.py`](../code/src/run_framework.py) |
| 8 | NEGI on measured contrasts | [`tradeoff_illustration_v11.csv`](../tables/revision_v11/tradeoff_illustration_v11.csv)<br>by [`tradeoff_illustration_v11.py`](../code/src/tradeoff_illustration_v11.py) |

## Supplementary tables

| Table | Shows | File and script |
| --- | --- | --- |
| S1 | Landsat 8 scenes per summer month | [`r1_scene_counts.csv`](../tables/revision_r1/r1_scene_counts.csv)<br>by [`revision_r1_scene_counts.py`](../code/src/revision_r1_scene_counts.py) |
| S2 | Semivariogram of the held-out residuals | [`r1_variogram.csv`](../tables/revision_r1/r1_variogram.csv)<br>by [`revision_r1_analyses.py`](../code/src/revision_r1_analyses.py) |
| S3 | Four regressors on the same cells, predictors and folds | [`model_benchmark_v11.csv`](../tables/revision_v11/model_benchmark_v11.csv)<br>by [`benchmark_models_v11.py`](../code/src/benchmark_models_v11.py) |
| S4 | Recovery test with a blurred synthetic landscape | [`r1_psf_recovery.csv`](../tables/revision_r1/r1_psf_recovery.csv)<br>by [`revision_r1_psf_recovery.py`](../code/src/revision_r1_psf_recovery.py) |
| S5 | Leverage shares of the dose classes | [`leverage_share_check_v11.csv`](../tables/revision_v11/leverage_share_check_v11.csv)<br>by [`leverage_and_identity_v11.py`](../code/src/leverage_and_identity_v11.py) |
| S6 | Own-only slope rebuilt from the joint regressions | [`own_only_vs_joint_identity_v11.csv`](../tables/revision_v11/own_only_vs_joint_identity_v11.csv)<br>by [`leverage_and_identity_v11.py`](../code/src/leverage_and_identity_v11.py) |
| S7 | Full rerun of the pipeline against the saved tables | [`r1_rerun_comparison.csv`](../tables/revision_r1/r1_rerun_comparison.csv)<br>by [`revision_r1_rerun_compare.py`](../code/src/revision_r1_rerun_compare.py) |
| S8 | Pooled slope, leverage and result without the leading block | [`headline_block_v8.csv`](../tables/headline_block_v8.csv)<br>by [`headline_block_v8.py`](../code/src/headline_block_v8.py) |
| S9 | Contrasts per cell and per pixel, by dose class | [`logic_primary_class_estimates.csv`](../tables/logic_primary_class_estimates.csv)<br>by [`logic_sensitivity.py`](../code/src/logic_sensitivity.py) |
| S10 | Contrast by year (Fig. 2a) | [`logic_primary_figure2_yearly.csv`](../tables/logic_primary_figure2_yearly.csv)<br>by [`regenerate_fig2.py`](../code/src/regenerate_fig2.py) |
| S11 | Slopes and placebo (Fig. 2b, c) | [`logic_primary_figure2_estimates.csv`](../tables/logic_primary_figure2_estimates.csv)<br>by [`regenerate_fig2.py`](../code/src/regenerate_fig2.py) |
| S12 | Mean contrast for each dose from 1 to 9 | [`r1_dose_contrasts.csv`](../tables/revision_r1/r1_dose_contrasts.csv)<br>by [`revision_r1_analyses.py`](../code/src/revision_r1_analyses.py) |
| S13 | Slope with and without an intercept | [`r1_slope_intercept.csv`](../tables/revision_r1/r1_slope_intercept.csv)<br>by [`revision_r1_analyses.py`](../code/src/revision_r1_analyses.py) |
| S14 | Joint regressions with distance rings | [`ring_reduced_coefficients_v8_followup6.csv`](../tables/ring_reduced_coefficients_v8_followup6.csv)<br>by [`analyze_ring_reduced_v8_followup6.py`](../code/src/analyze_ring_reduced_v8_followup6.py) |
| S15 | Joint regressions with rings inside 90 m | [`pixel_subring_regression_v8_followup6.csv`](../tables/pixel_subring_regression_v8_followup6.csv)<br>by [`analyze_pixel_subrings_v8_followup6.py`](../code/src/analyze_pixel_subrings_v8_followup6.py) |
| S16 | Collinearity of the distance rings | [`ring_pair_collinearity_v8_followup4.csv`](../tables/ring_pair_collinearity_v8_followup4.csv)<br>by [`analyze_ring_robustness_v8_followup4.py`](../code/src/analyze_ring_robustness_v8_followup4.py) |
| S17 | Collinearity of the inner rings | [`pixel_subring_collinearity_v8_followup6.csv`](../tables/pixel_subring_collinearity_v8_followup6.csv)<br>by [`analyze_pixel_subrings_v8_followup6.py`](../code/src/analyze_pixel_subrings_v8_followup6.py) |
| S18 | Differences between inner-ring coefficients | [`pixel_subring_pair_differences_v8_followup7.csv`](../tables/pixel_subring_pair_differences_v8_followup7.csv)<br>by [`analyze_subring_contrasts_v8_followup7.py`](../code/src/analyze_subring_contrasts_v8_followup7.py) |
| S19 | Isolated 1–2-pixel cells compared with reweighted cells that are not isolated | [`isolation_balance_v8_followup2.csv`](../tables/isolation_balance_v8_followup2.csv)<br>by [`analyze_joint_exposure_v8_followup2.py`](../code/src/analyze_joint_exposure_v8_followup2.py) |
| S20 | Skill of the temperature model on held-out blocks | [`model_cv.csv`](../tables/model_cv.csv)<br>by [`run_framework.py`](../code/src/run_framework.py) |
| S21 | Gain share of each predictor | [`model_importance.csv`](../tables/model_importance.csv)<br>by [`run_framework.py`](../code/src/run_framework.py) |
| S22 | Skill without coordinates, without emissivity, and with random folds | [`r1_model_sensitivity.csv`](../tables/revision_r1/r1_model_sensitivity.csv)<br>by [`revision_r1_analyses.py`](../code/src/revision_r1_analyses.py) |
| S23 | Cells inside the support of the model (gate 2) | [`test_support_counts.csv`](../tables/test_support_counts.csv)<br>by [`run_framework.py`](../code/src/run_framework.py) |
| S24 | Predicted against measured contrast, by dose class (gate 3) | [`test_by_dose.csv`](../tables/test_by_dose.csv)<br>by [`run_framework.py`](../code/src/run_framework.py) |
| S25 | Predicted against measured contrast, by setting | [`test_by_setting.csv`](../tables/test_by_setting.csv)<br>by [`run_framework.py`](../code/src/run_framework.py) |
| S26 | Gate 3 on supported cells only | [`test_supported_by_dose.csv`](../tables/test_supported_by_dose.csv)<br>by [`run_framework.py`](../code/src/run_framework.py) |
| S27 | Planting sites from the model: none qualified, so the table is empty | [`decision_bare_places_model.csv`](../tables/decision_bare_places_model.csv)<br>by [`run_framework.py`](../code/src/run_framework.py) |
| S28 | Gates 2 and 3 repeated on the primary match | [`r1_gate3_primary.csv`](../tables/revision_r1/r1_gate3_primary.csv)<br>by [`revision_r1_gate3.py`](../code/src/revision_r1_gate3.py) |
| S29 | Alternative matching rules and estimators | [`followup_matching_specifications.csv`](../tables/followup_matching_specifications.csv)<br>by [`run_followup.py`](../code/src/run_followup.py) |
| S30 | Stable or all eligible control cells | [`followup_control_selection_primary.csv`](../tables/followup_control_selection_primary.csv)<br>by [`check_control_selection.py`](../code/src/check_control_selection.py) |
| S31 | Characteristics of the cell classes | [`figure1_population_comparison_v8.csv`](../tables/figure1_population_comparison_v8.csv)<br>by [`regenerate_fig1_v8.py`](../code/src/regenerate_fig1_v8.py) |
| S32 | Slopes on June–September composites | [`gee_common_month_primary_v6.csv`](../tables/gee_common_month_primary_v6.csv)<br>by [`compare_common_month.py`](../code/src/compare_common_month.py) |
| S33 | The same cells with both sets of months | [`gee_common_month_paired_v6.csv`](../tables/gee_common_month_paired_v6.csv)<br>by [`compare_common_month.py`](../code/src/compare_common_month.py) |
| S34 | Product emissivity before and after greening | [`r1_emissivity_diagnostic.csv`](../tables/revision_r1/r1_emissivity_diagnostic.csv)<br>by [`revision_r1_analyses.py`](../code/src/revision_r1_analyses.py) |
| S35 | Bound for the effect of a higher emissivity | [`r1_emissivity_bound.csv`](../tables/revision_r1/r1_emissivity_bound.csv)<br>by [`revision_r1_analyses.py`](../code/src/revision_r1_analyses.py) |
| S36 | Contrasts with re-retrieved LST | [`r1_reretrieved_contrasts.csv`](../tables/revision_r1/r1_reretrieved_contrasts.csv)<br>by [`revision_r1_reretrieved_contrasts.py`](../code/src/revision_r1_reretrieved_contrasts.py) |
| S37 | Gates 2 and 3 with re-retrieved LST | [`r1_gate3_primary_reretrieved.csv`](../tables/revision_r1/r1_gate3_primary_reretrieved.csv)<br>by [`revision_r1_gate3_reretrieved.py`](../code/src/revision_r1_gate3_reretrieved.py) |
| S38 | Contrasts under other NDVI thresholds | [`r1_ndvi_thresholds.csv`](../tables/revision_r1/r1_ndvi_thresholds.csv)<br>by [`revision_r1_ndvi_thresholds.py`](../code/src/revision_r1_ndvi_thresholds.py) |
| S39 | Water and energy per degree of cooling, central case | [`decision_summary.csv`](../tables/decision_summary.csv)<br>by [`run_framework.py`](../code/src/run_framework.py) |
| S40 | The same for all water and energy cases | [`decision_scenarios.csv`](../tables/decision_scenarios.csv)<br>by [`run_framework.py`](../code/src/run_framework.py) |
| S41 | Irrigation depth and volume per hectare | [`water.csv`](../tables/water.csv)<br>by [`run_framework.py`](../code/src/run_framework.py) |
| S42 | Energy per cubic metre for each water source | [`energy.csv`](../tables/energy.csv)<br>by [`run_framework.py`](../code/src/run_framework.py) |
| S43 | NEGI and energy per degree on measured contrasts | [`tradeoff_illustration_v11.csv`](../tables/revision_v11/tradeoff_illustration_v11.csv)<br>by [`tradeoff_illustration_v11.py`](../code/src/tradeoff_illustration_v11.py) |
| S44 | NEGI for other weights and cost exponents | [`r1_negi_weights.csv`](../tables/revision_r1/r1_negi_weights.csv)<br>by [`revision_r1_analyses.py`](../code/src/revision_r1_analyses.py) |

The scripts read the saved exports in [`code/gee/`](../code/gee). What each remaining file is for is in the [file guide](FILE_GUIDE.md).
