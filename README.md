<div align="center">

# Wahaj&nbsp;وهّاج

**A remote sensing and machine learning framework for evaluating urban greening–energy trade-offs in desalination-dependent cities, with a Jeddah case study**

Nelly F. Almaktoum · Faculty of Computing and Information Technology, King Abdulaziz University, Jeddah, Saudi Arabia · ORCID [0009-0007-9887-0280](https://orcid.org/0009-0007-9887-0280)

[![DOI](https://img.shields.io/badge/DOI-10.5281%2Fzenodo.23168529-1b6e2d?style=for-the-badge)](https://doi.org/10.5281/zenodo.23168529)
[![Live demo](https://img.shields.io/badge/Interactive%20demo-open-0f4c5c?style=for-the-badge)](https://nelmkt.github.io/Wahaj-Framework/demo/)
[![License: MIT](https://img.shields.io/badge/License-MIT-b8862b?style=for-the-badge)](LICENSE)

</div>

## Abstract

Urban greening is a common heat-mitigation strategy, but in hyper-arid coastal cities such as Jeddah almost all irrigation water is supplied by energy-intensive seawater desalination. Wahaj quantifies the land surface temperature (LST) change associated with observed vegetation transitions and expresses it in terms of the water and desalination energy it would require. Using a Landsat 8 panel at 90 m resolution (2014–2025), greened cells were compared with matched, never-vegetated controls in a difference-in-differences design with spatial-block resampling. In the primary outside-built-up population (n = 1,006 matched cells), the dose-weighted summer daytime LST contrast was **−1.181 °C per greened 30 m pixel** (95% block-bootstrap interval −1.252 to −0.925 °C), with a pre-period placebo estimate of −0.050 °C. An XGBoost regressor predicted absolute LST in held-out spatial blocks with **R² = 0.795** and **RMSE = 1.184 °C** (n = 19,650), the best of four benchmarked regressors. However, when tested against the measured contrasts, its predicted greening responses were warmer than observed by **+1.01 to +7.24 °C** across four dose classes, and only **14 of 744** test cells (1.9%) fell inside its training feature space. The model therefore failed the framework's scenario gate, and no model-based planting scenario is reported. The results show that strong conventional predictive skill does not establish validity for intervention questions, and that such use should be gated by explicit checks against measured effects.

**Keywords:** urban heat island · land surface temperature · urban greening · desalination · water–energy nexus · difference-in-differences · spatial cross-validation · XGBoost · Google Earth Engine · Landsat 8

[![The Wahaj interactive demo](docs/assets/wahaj_demo.png)](https://nelmkt.github.io/Wahaj-Framework/demo/)

## 1. Introduction

Jeddah expands vegetation to reduce surface heat, yet its irrigation water is predominantly desalinated seawater, one of the most energy-intensive water sources available. The net value of greening therefore depends on two quantities that are rarely estimated together: the cooling greening actually delivers, and the water and energy needed to sustain it. Predictive models are often proposed to answer "what if we plant here?", but a model that predicts temperature accurately need not predict the *change* caused by an intervention.

Wahaj addresses three questions:

1. What LST change is associated with observed vegetation transitions in Jeddah?
2. Can a well-validated machine learning model reproduce that change for planting scenarios?
3. What would each degree of measured cooling cost in irrigation water and desalination energy?

## 2. Study area and data

- **Study area:** Jeddah, Saudi Arabia, a hyper-arid coastal city dependent on seawater reverse-osmosis (SWRO) desalination.
- **Satellite data:** Landsat 8 Collection 2 surface temperature and reflectance, summer daytime scenes, 2014–2025, processed in Google Earth Engine.
- **Unit of analysis:** 90 m grid cells. Greening dose is the number of 30 m pixels within a cell that became vegetated (0–9), with vegetation defined from NDVI thresholds.
- **Ancillary layers:** built-up fraction, distance to coast and spatial blocks for resampling.

Sources, licences and export scripts are documented in [`docs/DATA.md`](docs/DATA.md).

## 3. Methods

![The six stages of Wahaj](docs/assets/how_wahaj_works.png)

**3.1 Measured effect.** Each greened cell was matched to never-vegetated control cells with similar baseline conditions, and the LST change between 2014–15 and 2024–25 was compared (matched difference-in-differences). Uncertainty was estimated by resampling spatial blocks, so that neighbouring cells do not inflate precision. A placebo test repeated the comparison on pre-greening years.

**3.2 Predictive model.** Four regressors (XGBoost, random forest, gradient boosting and linear regression) were trained on non-greened cells to predict absolute summer LST, using identical predictors and spatial-block cross-validation folds.

**3.3 Scenario gate.** Model-based planting scenarios are released only if (i) the target cells lie within the model's frozen training feature space and (ii) the model's predicted greening response agrees with the measured contrast. Each site class is labelled *within tolerance*, *not demonstrated* or *insufficient evidence*. No numerical error tolerance was prespecified in this study, so the interactive demo exposes the tolerance as an adjustable parameter. [`docs/VALIDATION_PLAN.md`](docs/VALIDATION_PLAN.md) sets out the prospective checks required before the gate can open.

**3.4 Conditional resource accounting.** Measured cooling was converted to irrigation demand using reference evapotranspiration with assumed landscape coefficients and irrigation efficiency, and then to electricity using assumed SWRO and treated-wastewater energy intensities. These are illustrative scenarios, not observed savings.

Full specifications, tests and audits are in [`docs/TECHNICAL_DETAILS.md`](docs/TECHNICAL_DETAILS.md).

## 4. Results

| Quantity | Value | Evidence |
| --- | --- | --- |
| Primary LST contrast, outside built-up area | −1.181 °C per greened pixel (n = 1,006) | [`tables/headline_block_v8.csv`](tables/headline_block_v8.csv) |
| 95% spatial-block bootstrap interval | −1.252 to −0.925 °C | same table |
| Pre-period placebo | −0.050 °C | [`tables/logic_primary_figure2_estimates.csv`](tables/logic_primary_figure2_estimates.csv) |
| Leverage held by the dominant spatial block | 55.7% | [`tables/headline_block_v8.csv`](tables/headline_block_v8.csv) |
| Model skill, held-out spatial blocks (XGBoost) | R² 0.795, RMSE 1.184 °C, MAE 0.903 °C (n = 19,650) | [`tables/model_cv.csv`](tables/model_cv.csv) |
| Benchmark R², same folds | XGBoost 0.795 · random forest 0.775 · gradient boosting 0.773 · linear 0.711 | [`tables/revision_v11/model_benchmark_v11.csv`](tables/revision_v11/model_benchmark_v11.csv) |
| Model support for planting tests | 14 of 744 cells (1.9%), 0 of 75 fully greened cells | [`tables/test_support_counts.csv`](tables/test_support_counts.csv) |
| Predicted minus measured greening response | +1.01, +1.72, +3.63, +7.24 °C across four dose classes | [`tables/test_by_dose.csv`](tables/test_by_dose.csv) |
| Conditional SWRO electricity per °C of cooling (central) | 2.9–5.3 MWh/year, partially greened classes | [`tables/revision_v11/tradeoff_illustration_v11.csv`](tables/revision_v11/tradeoff_illustration_v11.csv) |
| LST retrieval sensitivity (vegetation-following emissivity) | −1.246 vs −1.181 °C per pixel | [`tables/revision_r1/r1_reretrieved_contrasts.csv`](tables/revision_r1/r1_reretrieved_contrasts.csv) |
| NDVI threshold sensitivity | −1.339 to −0.993 °C per pixel | [`tables/revision_r1/r1_ndvi_thresholds.csv`](tables/revision_r1/r1_ndvi_thresholds.csv) |

![Model skill on held-out areas, and model-predicted against measured cooling](figures/png/fig3_model_test.png)

**Figure 1.** Left: predicted versus observed LST on held-out spatial blocks. Right: model-predicted versus measured greening response by dose class; the discrepancy grows with greening dose.

Greening was associated with substantial surface cooling, robust to the LST retrieval method and the vegetation definition, and the placebo estimate was close to zero. The predictive model, despite strong held-out skill, failed the scenario gate on both support and agreement. No model-based planting scenario or net energy-greening index is reported.

## 5. Discussion and limitations

The central finding is methodological: conventional validation (R², RMSE on spatially held-out data) measures how well a model predicts *levels*, not how well it predicts the *response to an intervention*. Here a model that ranked first on standard metrics systematically underestimated measured cooling, and the error grew with greening dose. Gating model use behind explicit checks against measured effects prevented an unsupported planting recommendation.

Limitations:

- LST is a surface temperature. It is not air temperature, thermal comfort or building energy use.
- NDVI-defined greening is not verified managed irrigation. Water and energy quantities rest on assumed irrigation depths and energy intensities, because metered records were not available.
- The pooled slope is a dose-weighted description of sampled contiguous greening, with 55.7% of its leverage in one spatial block. It is not the marginal effect of a new small patch.
- The full framework has been applied only to Jeddah. The demo's 20-city view covers Stage 1 (satellite LST) only; later stages require each city's own planting and irrigation records.

See [Interpretation and portability](docs/TECHNICAL_DETAILS.md#interpretation-and-portability) for detail.

## 6. Reproducibility

Every reported number is mapped to its table, row and producing command in [`REPRODUCE.md`](REPRODUCE.md), and [`docs/HEADLINE_EVIDENCE.md`](docs/HEADLINE_EVIDENCE.md) traces the headline claims. Inputs and outputs can be verified against [`MANIFEST_SHA256.txt`](MANIFEST_SHA256.txt).

```bash
python -m pip install -r requirements.txt
python -c "import gzip,shutil; [shutil.copyfileobj(gzip.open(f'code/gee/{n}.gz','rb'), open(f'code/gee/{n}','wb')) for n in ('panel.csv','panel_jun_sep.csv')]"
python code/src/run_framework.py --panel code/gee/panel.csv --out .
python -m pytest code/src -p no:cacheprovider
```

Python 3.12 was used. Run the pipeline in a copy of the repository, since it writes tables and figures in place. Earth Engine is required only to re-export the satellite panel.

**Repository layout**

```
code/            Earth Engine exports (gee/), framework and analyses (src/)
tables/          result tables; revision_r1/ and revision_v11/ hold revision analyses
figures/         figures as png/ and pdf/; r1/ holds revision figures
docs/            technical details, data notes, audits, validation plan, demo
manuscript/      superseded drafts read by the tests
```

Files with suffixes such as `_v2`, `_v3_oldrecipe`, `_prior`, `_INVALID` or `_PRINTFAIL` are retained deliberately as an audit trail and are referenced by the checksum manifests.

## 7. Software and interactive demo

The [interactive demo](https://nelmkt.github.io/Wahaj-Framework/demo/) (English and Arabic, offline-capable) lets readers inspect matched cells in Jeddah, vary the gate tolerance, view the conditional water and energy cost per degree, and compare summer LST across 20 cities.

## Data availability

Derived panels, result tables and figures are included in this repository and archived on Zenodo ([10.5281/zenodo.23168529](https://doi.org/10.5281/zenodo.23168529)). Landsat data are courtesy of the U.S. Geological Survey and remain under their providers' terms; see [`docs/DATA.md`](docs/DATA.md).

## Intellectual property and recognition

The Wahaj framework is filed with the Saudi Authority for Intellectual Property (Patent No. 69166665). It was presented at the Seoul International Invention Fair 2026, representing Saudi Arabia, where it received international special awards from Thailand, Taiwan and Hong Kong, the Gold Medal for Best International Invention (NRCT) and the Special Medal for Breakthrough Invention.

## How to cite

```bibtex
@software{almaktoum_wahaj_2026,
  author  = {Almaktoum, Nelly F.},
  title   = {Wahaj: A Remote Sensing and Machine Learning Framework for Evaluating Urban Greening--Energy Trade-Offs in Desalination-Dependent Cities, with a Jeddah Case Study},
  year    = {2026},
  version = {2.3.1},
  doi     = {10.5281/zenodo.23168530},
  url     = {https://github.com/nelmkt/Wahaj-Framework}
}
```

GitHub's "Cite this repository" reads [`CITATION.cff`](CITATION.cff).

## Correspondence

Nelly F. Almaktoum, King Abdulaziz University, [nalmaktoum0001@stu.kau.edu.sa](mailto:nalmaktoum0001@stu.kau.edu.sa). Questions, replication attempts and corrections are welcome via [issues](https://github.com/nelmkt/Wahaj-Framework/issues).

## Licence

Code and derived files: [MIT License](LICENSE), © 2026 Nelly F. Almaktoum. Source data remain under their providers' terms.
