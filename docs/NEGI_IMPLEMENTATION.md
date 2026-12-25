# NEGI as implemented in the original module

The paper analyses the Normalized Environmental Gain Index (NEGI) as it is coded in the index module, `code/negi_original/NEGI_Framework.py`. This note writes that definition out, with the lines that implement it, so that the statements in the paper can be checked against the source. The module was read for this purpose, not run, and the note does not propose a corrected index.

Line numbers refer to the file in this repository (SHA-256 `a0b49979023046c7…`, see `MANIFEST_SHA256.txt`). The code calls the two pathways "Scenario 1" (NDVI raised, NDBI fixed) and "Scenario 2" (NDVI and NDBI changed together).

## Definition

| Quantity | Expression | Lines |
|---|---|---|
| Predicted cooling | ΔT_j(f) = LST_baseline − LST_j(f) | 3404–3406, 7416–7417 |
| Benefit | B_j(f) = max(ΔT_j(f), 0) | 7444–7445 |
| Benefit scale | S = max(max_f B_1, max_f B_2, ε) | 7446 |
| Raw cost | c(f; w₀) = w₀ · e · f^p | 7385 |
| Normalized cost | C(f) = c(f; w₀) / max_f c(f; w₀,ref) | 7403–7405 |
| Index | NEGI_j(f) = α · B_j(f)/S − β · C(f) | 7451–7452 |

The scenario fraction f runs from 0 to 1 in steps of 0.0025 (line 6764), so max f^p = 1. The defaults are α = β = 1, w₀ = 200, e = 3.5 and p = 0.5 (lines 259–263). The file gives no source or calibration for them.

## Properties that follow from the code

**The cost is the same for both pathways.** One cost array is computed from the shared fraction axis (lines 7437–7439) and subtracted in both index values (lines 7451–7452). At any given f the difference between the pathways is therefore α times the difference of their normalized benefits; the cost cancels. The same holds for the linear-cost variant (lines 7453–7454) and in every spatial refit (lines 8310–8313).

**At the reference setting the cost is only the shape f^p.** The primary index is evaluated at w₀ = w₀,ref, so w₀ and the energy intensity e cancel and C(f) = f^p / max f^p. The docstring of the function says the same (lines 7394–7401). The inputs are the fraction, w₀, the exponent and the settings (lines 7382–7384, 7388–7390): no irrigated area, land cover, vegetation type or pathway enters. The cost term is an assumed shape, not an estimated amount of energy.

**Predicted warming is clipped to zero.** The benefit takes only the positive part of ΔT, in the primary fit (lines 7444–7445), in every refit (lines 8308–8309) and in the sensitivity sweep (line 9503). The share of the path that warms, the extremes and the first cooling point are kept as separate diagnostics for Pathway 2 (lines 7419–7427). The saved output of the first version of this project (commit `1577b1b`, `Data/scenario_points.csv`, since withdrawn) shows why this matters: the model predicted warming at 275 of the 401 points of its Pathway 2 and no change at three more, and cooling first appeared at 69.5% of the path. That version built Pathway 2 in another way, with NDVI rising linearly to its 0.95 quantile and NDBI following a fitted curve, so these counts do not describe the path below.

**The benefit scale couples the pathways.** S is the largest positive cooling over both pathways, taken from the primary fit and reused in every refit (lines 7446, 8308–8309). Four consequences:

1. Redefining one pathway rescales the index of the other.
2. Where the overall maximum occurs, the normalized benefit is 1 by construction, so NEGI = α − β f^p at that point, whatever the size of the cooling. With the defaults, a maximum at f = 0.99 gives 1 − 0.99^0.5 = 0.005.
3. A refit can exceed the primary scale, so its normalized benefit can exceed 1. The module describes its interval as conditional on this fixed scale (lines 7559–7564).
4. A second scale, `reference_cooling_c`, includes warming magnitudes (lines 7429–7431). It does not enter the primary index.

**The upper bound is α; the sign depends on more than the weights.** In the primary fit B/S ≤ 1 and C ≥ 0, so NEGI ≤ α, which the code asserts (lines 7464–7468); the bound does not apply to refits. The lower bound is −β, reached where the benefit is zero at f = 1. NEGI is positive exactly where α B/S > β C. Only the ratio of the weights matters for the sign and for the position of the maximum (line 9887), and wherever the benefit is zero the index is negative for every β > 0 and f > 0.

## How Pathway 2 is built

`build_scenario2_empirical_trajectory` (lines 6604–6674) works on the training partition only (line 6762).

1. The baseline is the median NDVI and median NDBI (lines 6771–6772).
2. The endpoint is the 0.15 quantile of NDBI, its 15th percentile (line 245). Among the pixels at or below it, the code takes the median NDVI and NDBI as a target and returns the single real pixel nearest to that target in standardized NDVI–NDBI space (lines 6500–6501, 6507–6508, 6515–6522).
3. Between the two, 40 evenly spaced NDBI percentiles (lines 6654–6656, 248) each give one pixel by the same rule (lines 6658–6665). A bin with fewer than 30 pixels repeats the previous one (lines 246, 6662–6663).
4. The first node is set to the baseline (lines 6668–6669), and the 40 nodes are interpolated linearly to the 401 fractions (lines 6671–6673).
5. Elevation and the two emissivity predictors stay at their training medians (lines 6767–6770), and the model is evaluated along the path (lines 6838–6842).

The path is therefore an observed co-variation of NDVI and NDBI, not an intervention. Every node after the first is an existing pixel; the first is the pair of medians, and a sparse bin repeats the node before it. No pixel is followed through time, and the path is ordered by NDBI percentile rather than by vegetation added. The docstring describes it in the same way (lines 6613–6615). It also calls the path free of synthetic blends (lines 6618–6621); that is true of the nodes after the first, but not of the baseline or of the interpolated points. The label "realistic municipal greening intervention" (lines 6688, 6868) is an interpretation placed on a cross-sectional gradient: the file holds no planting records and no before-and-after observations, and it says itself that its scenario predictions are not causal estimates (lines 1709–1719).

Reading the predicted path as the effect of greening requires assuming that a pixel moved to another pixel's NDVI and NDBI would also take that pixel's surface temperature, with elevation and emissivity unchanged. That assumption is what the matched-contrast benchmark and the gates in `code/src` test.
