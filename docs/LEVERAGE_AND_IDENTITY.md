# Leverage and the own-only/joint slope identity

Two arithmetic checks on the primary matched sample: how much of the pooled slope rests on a single spatial block, and why the slope for small patches is steeper when neighbouring greening is left out of the regression. Both can be recomputed from the saved cell data in a few seconds:

```
python code/src/leverage_and_identity_v11.py . --check
```

## Sample

The sample is the 1,006 greened cells outside the built-up area whose pre-treatment stratum holds at least three eligible controls, in 34 spatial blocks of 0.05°. The outcome of cell *i* is its matched contrast τ_i: the change in its summer LST minus the mean change of the never-vegetated controls in its stratum. The dose d_i is the number of its nine 30 m pixels that greened.

## Influence of the dominant block

The leverage share of a group G is the sum of d² over its cells divided by the sum over all 1,006 cells (26,058).

| Group | Cells | Sum of d² | Share |
|---|---:|---:|---:|
| Block `786_426` | 365 | 14,505 | 55.66% |
| 1–2 greened pixels | 419 | 854 | 3.28% |
| 3–4 greened pixels | 183 | 2,130 | 8.17% |
| 5–8 greened pixels | 244 | 10,114 | 38.81% |
| 9 of 9 greened pixels | 160 | 12,960 | 49.74% |

One block therefore carries more than half of the weight in the pooled slope. Removing it leaves 641 cells and moves the slope from −1.181 to −1.042 °C per greened pixel, a change of 11.8%. The sign does not change, but the result is too dependent on one place to be read as a precise citywide effect.

The spatial-block bootstrap interval of the pooled slope is −1.252 to −0.925 °C per pixel and the block jackknife interval is −1.465 to −0.896 °C per pixel (`tables/headline_block_v8.csv`). They describe resampling uncertainty in the analysed blocks. Their coverage was not simulated, and they do not account for unmeasured confounding, thermal mixing or transfer to other sites.

## Own-only and joint slopes

For the 419 cells with one or two greened pixels, the slope on own dose alone is −1.925 °C per pixel. When the number of greened pixels in the surrounding rings enters the regression as well, the own coefficient is about −1.0. The gap is a property of least squares. For a zero-intercept fit τ = β_own d + Σ β_k x_k + e on the same cells,

b_own-only = β_own + Σ β_k γ_k,  with γ_k = Σ d_i x_ik / Σ d_i²,

where x_k is the count in ring k and γ_k measures how strongly that count rises with own dose.

| Joint model (rings in metres) | β_own | Σ β_k γ_k | Sum |
|---|---:|---:|---:|
| 0–90, 90–180, 180–300 | −1.002 | −0.923 | −1.925 |
| 0–90, 90–180 | −1.036 | −0.889 | −1.925 |
| 0–90, 90–300 | −0.988 | −0.937 | −1.925 |
| 0–30, 30–60, 60–90, 90–180, 180–300 | −1.014 | −0.912 | −1.925 |
| 0–30, 30–90, 90–180, 180–300 | −1.013 | −0.912 | −1.925 |

The identity holds to rounding error (largest residual about 10⁻¹⁵) in all five models, and every coefficient agrees with the saved regression tables. Full precision, including each β_k and γ_k, is in `tables/revision_v11/own_only_vs_joint_identity_v11.csv`.

The own-only slope is steeper because it absorbs neighbouring greening that comes with own greening; it is not evidence of a larger effect per pixel. The identity says nothing about cause. The division between own and neighbouring terms is not identified by these data, the split among rings depends on the specification, and any confounder that varies with either count is absorbed in the same way.
