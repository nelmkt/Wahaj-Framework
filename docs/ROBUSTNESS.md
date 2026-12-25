# Robustness analyses

`tables/revision_r1/` and `figures/r1/` hold the analyses added to the paper after the supervisor, Dr. Naif W. Rajkhan, reviewed the manuscript in October 2026. Each one answers a question about the main result. They use the saved panel `code/gee/panel.csv` and the settings in `code/src/fw_config.py`, and they leave the earlier tables unchanged. The commands are in [`REPRODUCE.md`](../REPRODUCE.md).

Slopes are in °C of summer LST per greened 30 m pixel, outside the built-up area, on the primary match (1,006 cells) unless stated otherwise.

| Question | Analysis | Result | Tables |
|---|---|---|---|
| Is the contrast an artifact of the emissivity in the Landsat product? | Product emissivity before and after greening; a first-order correction; a full LST re-retrieval in which emissivity follows the vegetation (Ermida et al., 2020) | Product emissivity did not change at any matched greened cell although NDVI rose. Correcting for this makes the slope steeper, not flatter: −1.181 with the product, −1.246 with the re-retrieval, −1.452 in the largest first-order case. | `r1_emissivity_diagnostic`, `r1_emissivity_bound`, `r1_reretrieved_contrasts` |
| Does the contrast grow in proportion to the greened area? | Mean contrast for each dose from 1 to 9 pixels; slope with and without an intercept | Not exactly. With an intercept the slope is −0.966 and the intercept −1.34 °C, so small patches show more contrast per pixel. Means by dose class are therefore the primary estimates. | `r1_dose_contrasts`, `r1_slope_intercept` |
| Do gates 2 and 3 decide the same way on the primary match? | Both gates repeated on the 1,006 cells with 200 joint refits, for the product and the re-retrieved LST | Outside the built-up area, yes. Model B has support for 15 of the 419 cells with 1–2 greened pixels and for none with more, and it predicts 1.32 to 8.30 °C less cooling than was measured across the dose classes (1.33 to 8.99 °C with the re-retrieved LST). Model A differs by −0.83 to +1.70 °C; for fully greened cells its interval now excludes zero (+0.12 to +3.95). In built-up surroundings Model B differs by +0.11 to +0.68 °C, with intervals that include zero. | `r1_gate3_primary`, `r1_gate3_primary_reretrieved` |
| How much of a pixel's signal is lost to the thermal footprint? | Simulated panels with a known effect, blurred with a 150 m point-spread function | The own-only slope recovers 26% of the true effect for isolated cells, 58% for patches of 3 × 3 cells and 68% for 5 × 5 cells. Ring terms pick up the blur although the simulation contains no spillover. | `r1_psf_recovery` |
| How far do the index values depend on the weights and the cost shape? | NEGI on the measured contrasts for α/β = 0.5, 1, 2 and p = 0.5, 1 | The sign depends on them. For 1–2 greened pixels the index runs from −0.257 to +0.369. | `r1_negi_weights` |
| How sensitive is the temperature model to its design? | Fits without coordinates, without emissivity and with random folds; variogram of the residuals | R² is 0.795 with all predictors and spatial folds, 0.741 without coordinates and 0.767 without emissivity. Random folds give 0.881 and overstate the skill for unsampled places. The practical range of the residuals is 2.4 km. | `r1_model_sensitivity`, `r1_variogram` |
| Do the NDVI thresholds drive the result? | Four re-exported panels with the non-vegetated limit at 0.10 or 0.20 and the greened limit at 0.25 or 0.35 | The slope stays between −1.339 and −0.993. | `r1_ndvi_thresholds` |
| Do the compared periods rest on similar imagery? | Number of scenes per summer month | 6 and 8 scenes in 2014 and 2015, 8 and 8 in 2024 and 2025. | `r1_scene_counts` |
| Does the pipeline reproduce its own tables? | Full rerun into a separate folder, compared with the saved tables by key | All 30 pipeline tables agree. | `r1_rerun_comparison` |

## Two earlier checks

These belong to the first analysis; their tables are in `tables/`.

| Question | Analysis | Result | Tables |
|---|---|---|---|
| Does the missing May of 2014 matter? | No scene was available for May 2014, so that summer starts in June. The contrasts were repeated with June to September in every year. | Hardly. The slope is −1.212 on 971 cells. On the 957 cells matched in both versions it changes by −0.005 (−0.019 to +0.005). | `gee_common_month_primary_v6`, `gee_common_month_paired_v6` |
| Does a closer match change the result? | In the concurrent-change match, controls also had to lie within 0.5 or 0.2 standard deviations of the greened cell in baseline LST, baseline NDVI and elevation, and within 0.5 km in distance to the coast. | Few of the 744 cells have such controls: 95 and 14. Their slopes are −0.745 and −0.446; without the closer match the same cells give −0.748 and −0.371. The smaller values come mainly from which cells remain. | `followup_matching_specifications` |

`r1_populations.csv` lists how many cells, strata and blocks enter each sample. `fig_r1_cell_classes`, `fig_r1_dose_contrasts` and `fig_r1_negi_weights` are Figures 1, 3 and 5 of the paper.
