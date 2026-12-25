# Why no model-based planting scenario is released

The temperature model does well in the usual test. In spatial blocks it has not seen, Model B predicts summer land surface temperature with R² 0.795 and RMSE 1.184 °C ([`model_cv.csv`](../tables/model_cv.csv)). That shows how well it predicts the temperature of places as they are. A planting scenario asks something else: how much would the temperature of a cell change if it were greened? The framework tests this separately, against cells in Jeddah that did become green.

**Has the model seen anything like the greened cells? (gate 2)** Of the 744 greened cells outside the built-up area in this test, only 14 (1.9%) resemble the data the model was trained on. All 14 have one or two greened pixels. None of the 75 fully greened cells does ([`test_support_counts.csv`](../tables/test_support_counts.csv)).

**Does the predicted change agree with the measured one? (gate 3)** It does not. The model predicts less cooling than was measured, by 1.01, 1.72, 3.63 and 7.24 °C for cells with 1–2, 3–4, 5–8 and 9 greened pixels ([`test_by_dose.csv`](../tables/test_by_dose.csv), rows with `test` = B). Both sides of this comparison are observational estimates, so the difference is not a proven error of the model. It is large enough, though, that a planting scenario built on the model would not be credible.

**What about built-up surroundings?** The picture is less clear there. Model B has support for 60 of the 310 cells, and its predictions lie closer to the measured contrasts: the difference is +0.31 °C (−0.21 to +0.77) on the 58 supported cells with 1–2 greened pixels ([`test_supported_by_dose.csv`](../tables/test_supported_by_dose.csv)). No tolerance was fixed before the analysis, so this is a description and not a pass.

The main measured contrast is estimated on 1,006 cells, and these 744 are among them ([`headline_block_v8.csv`](../tables/headline_block_v8.csv)). It describes what was observed and cannot stand in for the two checks above. The water and energy figures are calculations from stated assumptions, not measured savings. The released framework therefore ranks no planting sites and makes no forecast for new planting.

The [validation plan](VALIDATION_PLAN.md) describes what a future study would fix in advance: support, error, uncertainty and the influence of single blocks. The scenarios stay closed until those checks are passed for a defined use.
