# Robustness analyses

`tables/revision_r1/` and `figures/r1/` hold the analyses added to the paper after the supervisor, Dr. Naif W. Rajkhan, reviewed the manuscript in October 2026. Each one answers a question about the main result. They use the saved panel `code/gee/panel.csv` and the settings in `code/src/fw_config.py`, and they leave the earlier tables unchanged. The commands are in [`REPRODUCE.md`](../REPRODUCE.md).

Slopes are in °C of summer LST per greened 30 m pixel, outside the built-up area, on the primary match (1,006 cells) unless stated otherwise.

## Is the contrast an artifact of the emissivity in the Landsat product?

The product emissivity did not change at any matched greened cell, although NDVI rose. Two corrections were tried: a first-order one, and a full re-retrieval of LST in which emissivity follows the vegetation (Ermida et al., 2020). Both make the slope steeper, not flatter. It is −1.181 with the product, −1.246 with the re-retrieval and −1.452 in the largest first-order case.

Tables: [`r1_emissivity_diagnostic`](../tables/revision_r1/r1_emissivity_diagnostic.csv), [`r1_emissivity_bound`](../tables/revision_r1/r1_emissivity_bound.csv), [`r1_reretrieved_contrasts`](../tables/revision_r1/r1_reretrieved_contrasts.csv)

## Does the contrast grow in proportion to the greened area?

Not exactly. With an intercept the slope is −0.966 and the intercept −1.34 °C, so small patches show more contrast per pixel. Means by dose class are therefore the primary estimates.

Tables: [`r1_dose_contrasts`](../tables/revision_r1/r1_dose_contrasts.csv), [`r1_slope_intercept`](../tables/revision_r1/r1_slope_intercept.csv)

## Do gates 2 and 3 decide the same way on the primary match?

Both gates were repeated on the 1,006 cells with 200 joint refits, for the product LST and for the re-retrieved one.

Outside the built-up area they decide the same way. Model B has support for 15 of the 419 cells with 1–2 greened pixels and for none with more. Across the dose classes it predicts 1.32 to 8.30 °C less cooling than was measured (1.33 to 8.99 °C with the re-retrieved LST). Model A differs by −0.83 to +1.70 °C, and for fully greened cells its interval now excludes zero (+0.12 to +3.95).

In built-up surroundings Model B differs by +0.11 to +0.68 °C, with intervals that include zero.

Tables: [`r1_gate3_primary`](../tables/revision_r1/r1_gate3_primary.csv), [`r1_gate3_primary_reretrieved`](../tables/revision_r1/r1_gate3_primary_reretrieved.csv)

## How much of a pixel's signal is lost to the thermal footprint?

Simulated panels with a known effect were blurred with a 150 m point-spread function. The own-only slope recovers 26% of the true effect for isolated cells, 58% for patches of 3 × 3 cells and 68% for 5 × 5 cells. Ring terms pick up the blur although the simulation contains no spillover.

Table: [`r1_psf_recovery`](../tables/revision_r1/r1_psf_recovery.csv)

## How far do the index values depend on the weights and the cost shape?

NEGI on the measured contrasts was calculated for α/β = 0.5, 1 and 2 and for p = 0.5 and 1. The sign depends on them: for 1–2 greened pixels the index runs from −0.257 to +0.369.

Table: [`r1_negi_weights`](../tables/revision_r1/r1_negi_weights.csv)

## How sensitive is the temperature model to its design?

R² is 0.795 with all predictors and spatial folds, 0.741 without coordinates and 0.767 without emissivity. Random folds give 0.881 and overstate the skill for unsampled places. The practical range of the residuals is 2.4 km.

Tables: [`r1_model_sensitivity`](../tables/revision_r1/r1_model_sensitivity.csv), [`r1_variogram`](../tables/revision_r1/r1_variogram.csv)

## Do the NDVI thresholds drive the result?

Four panels were exported again, with the non-vegetated limit at 0.10 or 0.20 or the greened limit at 0.25 or 0.35. The slope stays between −1.339 and −0.993.

Table: [`r1_ndvi_thresholds`](../tables/revision_r1/r1_ndvi_thresholds.csv)

## Do the compared periods rest on similar imagery?

Roughly. The summers of 2014 and 2015 have 6 and 8 scenes, those of 2024 and 2025 have 8 each.

Table: [`r1_scene_counts`](../tables/revision_r1/r1_scene_counts.csv)

## Does the pipeline reproduce its own tables?

Yes. After a full rerun into a separate folder, all 30 pipeline tables agree with the saved ones.

Table: [`r1_rerun_comparison`](../tables/revision_r1/r1_rerun_comparison.csv)

## Two earlier checks

These belong to the first analysis; their tables are in `tables/`.

**The missing May of 2014.** No scene was available for May 2014, so that summer starts in June. With June to September in every year the slope is −1.212 on 971 cells. On the 957 cells matched in both versions it changes by −0.005 (−0.019 to +0.005). Tables: [`gee_common_month_primary_v6`](../tables/gee_common_month_primary_v6.csv), [`gee_common_month_paired_v6`](../tables/gee_common_month_paired_v6.csv)

**A closer match.** In the concurrent-change match, controls also had to lie within 0.5 or 0.2 standard deviations of the greened cell in baseline LST, baseline NDVI and elevation, and within 0.5 km in distance to the coast. Few of the 744 cells have such controls: 95 and 14. Their slopes are −0.745 and −0.446; without the closer match the same cells give −0.748 and −0.371. The smaller values come mainly from which cells remain. Table: [`followup_matching_specifications`](../tables/followup_matching_specifications.csv)

## Samples and figures

[`r1_populations`](../tables/revision_r1/r1_populations.csv) lists how many cells, strata and blocks enter each sample. `fig_r1_cell_classes`, `fig_r1_dose_contrasts` and `fig_r1_negi_weights` are Figures 1, 3 and 5 of the paper.
