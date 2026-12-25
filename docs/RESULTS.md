# Results, samples and limits

Every main result of the paper with its sample, its saved table and the limit that applies to it. Which script writes each table, and how to run it, is in the [paper index](PAPER_INDEX.md) and in [`REPRODUCE.md`](../REPRODUCE.md).

Contrasts are in °C of summer land surface temperature (LST), 2014–15 to 2024–25, relative to matched cells that were never vegetated. Negative values mean cooling. Intervals are 95% spatial-block bootstrap intervals.

## Samples

The results rest on three samples that must not be mixed.

| Sample | Cells | Used for |
|---|---:|---|
| Non-greened cells | 19,650 | training and scoring the temperature model (Model B) |
| Primary match, on pre-treatment characteristics only | 1,006 outside the built-up area, 313 in built-up surroundings | the measured contrasts, and NEGI on them |
| Concurrent-change match, which also matches on changes in the surroundings | 744 outside, 310 in built-up surroundings | the model test, and water and energy per degree |

The 744 cells are a subset of the 1,006, and the 310 of the 313. The two matches are therefore neither the same sample nor independent of each other.

## Temperature model (gate 1)

| Result | Value | Table |
|---|---|---|
| Skill with whole spatial blocks held out | R² 0.795, RMSE 1.184 °C, MAE 0.903 °C | [`model_cv.csv`](../tables/model_cv.csv) |
| Same cells, predictors and folds with other regressors | random forest 0.775, gradient boosting 0.773, linear regression 0.711 | [`model_benchmark_v11.csv`](../tables/revision_v11/model_benchmark_v11.csv) |
| Without coordinates, without emissivity | R² 0.741, 0.767 | [`r1_model_sensitivity.csv`](../tables/revision_r1/r1_model_sensitivity.csv) |
| Random instead of spatial folds | R² 0.881 | [`r1_model_sensitivity.csv`](../tables/revision_r1/r1_model_sensitivity.csv) |

Skill for temperature levels does not show that the model predicts the effect of greening. The benchmark compares fixed, untuned settings, not the methods in general.

## Measured contrasts (primary match)

| Setting and dose | Cells | Contrast per cell | Contrast per greened pixel |
|---|---:|---|---|
| Outside the built-up area, all | 1,006 | −5.34 (−6.53 to −3.15) | −1.181 (−1.252 to −0.925) |
| 1–2 of 9 pixels | 419 | −2.81 (−3.33 to −2.14) | −1.925 (−2.271 to −1.477) |
| 3–4 pixels | 183 | −4.43 (−5.04 to −3.29) | −1.307 (−1.468 to −0.998) |
| 5–8 pixels | 244 | −6.79 (−7.31 to −4.86) | −1.062 (−1.147 to −0.779) |
| 9 of 9 pixels | 160 | −10.83 (−11.39 to −7.92) | −1.203 (−1.265 to −0.881) |
| Built-up surroundings, all | 313 | −1.90 (−2.18 to −1.52) | −0.783 (−0.916 to −0.659) |
| Placebo before greening, outside | 375 | | −0.050 (−0.096 to +0.016) |

Tables: [`logic_primary_class_estimates.csv`](../tables/logic_primary_class_estimates.csv), [`headline_block_v8.csv`](../tables/headline_block_v8.csv), [`logic_primary_figure2_estimates.csv`](../tables/logic_primary_figure2_estimates.csv).

- The slope per pixel is a zero-intercept, dose-weighted summary of sampled and often adjacent cells. It is not the effect of adding one isolated green pixel.
- One spatial block carries 55.7% of its weight. Without that block the slope is −1.042 on 641 cells. The coverage of the intervals has not been simulated ([leverage note](LEVERAGE_AND_IDENTITY.md)).
- The steeper slope for 1–2 pixels takes in neighbouring greening. In the joint regressions the own coefficient is between −1.036 and −0.988.
- Emissivity, NDVI thresholds, the summer months and the thermal footprint were tested separately ([robustness analyses](ROBUSTNESS.md)). On June–September composites the slope is −1.212 on 971 cells ([`gee_common_month_primary_v6.csv`](../tables/gee_common_month_primary_v6.csv)).

## Counterfactual gates (concurrent-change match)

Two versions of the model are compared with the measured contrasts. Model B was trained only on cells more than 300 m from greening and is the one used for the gates. Model A was trained on all 21,553 sampled non-greened cells and serves as a sensitivity check.

| Outside the built-up area | 1–2 pixels | 3–4 | 5–8 | 9 of 9 | Table |
|---|---:|---:|---:|---:|---|
| Cells inside the model's support (gate 2) | 14 of 355 | 0 of 147 | 0 of 167 | 0 of 75 | [`test_support_counts.csv`](../tables/test_support_counts.csv) |
| Measured contrast | −2.46 | −3.99 | −6.27 | −10.03 | [`test_by_dose.csv`](../tables/test_by_dose.csv) |
| Predicted by Model B | −1.45 | −2.27 | −2.64 | −2.79 | same |
| Predicted minus measured (gate 3) | +1.01 | +1.72 | +3.63 | +7.24 | same |

Only 14 of the 744 cells resemble the data the model learned from, and the gap widens with the dose. No tolerance was fixed in advance, so gate 3 is reported as a diagnostic and not as a pass or fail. Repeating both gates on the primary match gives the same picture for Model B ([robustness analyses](ROBUSTNESS.md)).

Model A comes closer. Outside the built-up area its predictions differ from the measured contrasts by −1.05 to +1.53 °C, and every interval includes zero. This is not an independent test, because its training data include cells next to greening, and those cooled as well.

In built-up surroundings the picture is less clear. Model B has support for 60 of the 310 cells, 58 of them with 1–2 greened pixels. Predicted minus measured is +0.16 °C over all 310 cells (−0.21 to +0.58; Model A: −0.09, −0.33 to +0.30) and +0.31 °C on the 58 supported ones (−0.21 to +0.77). An interval that includes zero is not proof of agreement; that needs a tolerance fixed in advance. Tables: [`test_by_setting.csv`](../tables/test_by_setting.csv), [`test_supported_by_dose.csv`](../tables/test_supported_by_dose.csv).

Why this closes the model-based scenarios is explained in [the scenario gate](SCENARIO_GATE.md).

## Index and ledger

| Outside the built-up area | 1–2 pixels | 3–4 | 5–8 | 9 of 9 |
|---|---:|---:|---:|---:|
| NEGI on measured contrasts, cost exponent 0.5 (primary match, 1,006 cells) | −0.127 | −0.203 | −0.213 | 0 |
| NEGI on measured contrasts, linear cost (primary match, 1,006 cells) | +0.110 | +0.034 | −0.078 | 0 |
| Desalination energy per degree of cooling, central case, MWh per year (concurrent-change match, 744 cells) | 2.89 | 4.43 | 5.31 | 4.75 |

Table: [`tradeoff_illustration_v11.csv`](../tables/revision_v11/tradeoff_illustration_v11.csv).

The index values illustrate the calculation on measured contrasts; the sign is decided by the assumed shape of the cost. No model-based NEGI value is reported. The energy figures follow from reference evapotranspiration, assumed landscape coefficients and irrigation efficiency, and literature values for desalination. Over the low and high cases they run from 1.5 to 11.6 MWh per year. Nothing was metered.

## What the results do not show

- LST is the temperature of the surface at satellite overpass. Air temperature, thermal comfort, building energy and health were not measured.
- Greening is defined by NDVI. It is not verified planting or irrigation; persistent vegetation may also use groundwater or wadi flow.
- The contrasts are observational. Without planting dates and records, parallel trends cannot be confirmed, and the data do not separate thermal blur, edge effects, neighbour cooling and neighbourhood differences.
- The estimates, the fitted model and the ledger apply to Jeddah. The workflow can be adapted to other hot, dry cities with local inputs ([portability note](PORTABILITY.md)).
