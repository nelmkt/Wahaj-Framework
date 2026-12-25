# Wahaj

**A remote sensing and machine learning framework for evaluating urban greening–energy trade-offs in desalination-dependent cities, with a Jeddah case study**

Nelly F. Almaktoum<br>
Faculty of Computing and Information Technology, King Abdulaziz University, Jeddah, Saudi Arabia

Supervised by Dr. Naif W. Rajkhan, with sincere thanks for his guidance.

[![Tests](https://github.com/nelmkt/Wahaj-Framework/actions/workflows/tests.yml/badge.svg)](https://github.com/nelmkt/Wahaj-Framework/actions/workflows/tests.yml)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.23168529.svg)](https://doi.org/10.5281/zenodo.23168529)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![Python 3.12](https://img.shields.io/badge/python-3.12-blue.svg)](requirements.txt)

This repository holds the code, the saved satellite exports, the result tables and the figures behind the paper of the same title. The paper has not been published yet; its reference will be added here once it is. Until then, the [paper index](docs/PAPER_INDEX.md) shows which file and which script stand behind each figure and table.

## Summary

Cities plant vegetation to lower surface temperature. In a city that runs on desalinated seawater, the water for that vegetation also costs energy. Wahaj (وهّاج, from the Arabic word for the glow of heat) looks at both sides for Jeddah. How much cooling has greening delivered? Can a machine learning model be trusted to predict it? And what would each degree cost in water and energy?

The framework follows summer land surface temperature (LST) in 90 m cells over six Landsat 8 summers between 2014 and 2025. Cells that became green are compared with similar cells that never did, and this measured contrast serves as an independent check on an XGBoost model. In Jeddah the model predicts temperature well in areas it has not seen. Outside the built-up area, however, it has comparable training data for almost none of the greened cells, and it predicts less cooling there than was measured. No model-based planting scenario is therefore released, and the trade-off is calculated from the measured contrasts.

![The six stages of the Wahaj framework: satellite processing, machine-learning model, matched-contrast benchmark, counterfactual gates, pathways and NEGI, water-energy ledger](docs/assets/framework.png)

*The six stages of the framework. NEGI is the Normalized Environmental Gain Index, which sets normalized cooling against a normalized irrigation cost.*

## Main results

| Result | Estimate | Sample | Table |
| --- | --- | --- | --- |
| Model skill for summer LST, whole spatial blocks held out | R² 0.795, RMSE 1.184 °C | 19,650 non-greened cells | [`model_cv.csv`](tables/model_cv.csv) |
| Measured contrast per cell, outside the built-up area | −2.81 °C with 1–2 of 9 pixels greened to −10.83 °C with all 9 | 1,006 matched cells | [`logic_primary_class_estimates.csv`](tables/logic_primary_class_estimates.csv) |
| The same per greened 30 m pixel | −1.181 °C (95% interval −1.252 to −0.925) | the same 1,006 cells | [`headline_block_v8.csv`](tables/headline_block_v8.csv) |
| Per greened pixel in built-up surroundings | −0.783 °C (−0.916 to −0.659) | 313 matched cells | [`logic_primary_figure2_estimates.csv`](tables/logic_primary_figure2_estimates.csv) |
| Placebo per greened pixel, before the cells became green | −0.050 °C (−0.096 to +0.016) | 375 matched cells outside, 2014–15 to 2018–19 | [`logic_primary_figure2_estimates.csv`](tables/logic_primary_figure2_estimates.csv) |
| Greened cells for which the model has comparable training data | 14 of 744 | outside, concurrent-change match | [`test_support_counts.csv`](tables/test_support_counts.csv) |
| Model-predicted minus measured contrast, by dose class | +1.01 to +7.24 °C per cell, so less cooling than measured | the same 744 cells | [`test_by_dose.csv`](tables/test_by_dose.csv) |
| Desalination energy per degree of measured cooling | 2.9 to 5.3 MWh per year across the dose classes (1.5 to 11.6 over the low and high cases) | the same 744 cells, irrigation assumed | [`tradeoff_illustration_v11.csv`](tables/revision_v11/tradeoff_illustration_v11.csv) |

Two points help in reading these numbers. The 744 cells of the model test are a subset of the 1,006 cells, matched with one more rule: how much the building cover around them changed. The two estimates are therefore neither the same result nor independent of each other. And a single spatial block carries 55.7% of the weight in the pooled contrast; without it the estimate is −1.042 °C per pixel. All results, with the population and the limits of each, are in [results, samples and limits](docs/RESULTS.md).

![Held-out predictions against observed temperature, and measured against model-predicted cooling by number of greened pixels](figures/png/fig3_model_test.png)

*Skill and its limits (Fig. 4 of the paper). (a) Predicted against observed LST in held-out areas. (b, c) Measured contrast and the contrast predicted by two versions of the model, by number of greened pixels. Model A was trained on all sampled non-greened cells, Model B only on cells more than 300 m from greening; Model B is the one used for the gates. Outside the built-up area (b) it falls further behind the measured cooling as more of the cell is greened. In built-up surroundings (c) prediction and measurement lie closer together.*

## Reproducing the results

The analysis runs offline from the saved satellite exports, with Python 3.12:

```
git clone https://github.com/nelmkt/Wahaj-Framework.git
cd Wahaj-Framework
python -m pip install -r requirements.txt
python code/src/unpack_panels.py
python -m pytest code/src -p no:cacheprovider
python code/src/run_framework.py --panel code/gee/panel.csv --out RERUN
```

The 62 tests take about 4 min and the full pipeline about 23 min. In a rerun from a clean copy, all 30 pipeline tables agreed with the saved ones in every value. [`REPRODUCE.md`](REPRODUCE.md) gives the command and run time for each output, and checks 334 numbers printed in the paper against the saved tables.

## Repository contents

```
code/gee/            Earth Engine scripts and the saved exports they produced
code/src/            framework, analyses, figure scripts and tests
code/negi_original/  index module with the definition of NEGI
tables/              result tables
figures/             figures of the paper and its supplement
docs/                paper index, results, data notes, checks, demo
manuscript/          earlier drafts that four tests read
```

| To find | See |
| --- | --- |
| the file and script behind a figure or table | [paper index](docs/PAPER_INDEX.md) |
| what to check first, and the statements for the journal | [page for editors and reviewers](docs/FOR_REVIEWERS.md) |
| samples, results and limits | [results](docs/RESULTS.md), [robustness](docs/ROBUSTNESS.md), [leverage](docs/LEVERAGE_AND_IDENTITY.md) |
| the method in its context | [NEGI implementation](docs/NEGI_IMPLEMENTATION.md), [scenario gate](docs/SCENARIO_GATE.md), [related methods](docs/RELATED_METHODS.md) |
| next steps | [validation plan](docs/VALIDATION_PLAN.md), [use in other cities](docs/PORTABILITY.md) |
| what a single file is for | [file guide](docs/FILE_GUIDE.md) |

## Data

The input is Landsat 8 Collection 2 Level-2 imagery, courtesy of the U.S. Geological Survey, processed in Google Earth Engine together with open elevation, building-cover, land-cover and climate layers. The derived 90 m panel is included, so the analysis runs without an Earth Engine account. Sources, identifiers and column meanings are in the [data notes](docs/DATA.md). One file is withheld: the blinded key of an imagery review that is not finished. No reported result uses it.

## Limitations

- The study measures land surface temperature at satellite overpass. It does not measure air temperature, thermal comfort or energy saved in buildings.
- The contrasts are observational. Planting dates and irrigation records were not available, so parallel trends cannot be verified.
- Water and energy figures rest on assumed irrigation and literature values for desalination. Nothing was metered.
- The full framework has been applied to Jeddah only. The method can be adapted to other cities; the Jeddah estimates and the fitted model cannot be carried over.

## Interactive demo

An [interactive view of the Jeddah results](https://nelmkt.github.io/Wahaj-Framework/demo/?view=paper), in English and Arabic, shows them by group of greened cells and lets the reader set the tolerance of the model test. It holds a copy of the saved tables.

## How to cite

Please cite the paper once it is published, and the archived version of the code that you used. For release 2.4.0:

```bibtex
@software{almaktoum_wahaj_2026,
  author    = {Almaktoum, Nelly F.},
  title     = {Wahaj Framework: remote sensing and machine learning for
               urban greening-energy trade-offs in desalination-dependent
               cities (Jeddah case study)},
  year      = {2026},
  version   = {v2.4.0},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.25533046},
  url       = {https://doi.org/10.5281/zenodo.25533046}
}
```

[10.5281/zenodo.23168529](https://doi.org/10.5281/zenodo.23168529) always leads to the latest version. The same details are in [`CITATION.cff`](CITATION.cff), and the changes between releases in the [change log](CHANGELOG.md).

## Acknowledgements

I am grateful to my supervisor, Dr. Naif W. Rajkhan of the Faculty of Computing and Information Technology, King Abdulaziz University, for his supervision and for his detailed review of the manuscript. The emissivity, thermal-footprint, dose and sensitivity analyses in [`tables/revision_r1/`](tables/revision_r1) answer questions he raised, and the work is better for them.

## Funding and competing interests

This research received no specific grant from any funding agency in the public, commercial or not-for-profit sectors. The author is the inventor on a patent application for the Wahaj framework, filed with the Saudi Authority for Intellectual Property (No. 69166665). Wahaj was shown at the Seoul International Invention Fair in December 2026, where it received two medals and three special awards.

## Licence

Code, tables and figures are released under the [MIT License](LICENSE). Satellite and other source data remain under their providers' terms, listed in the [data notes](docs/DATA.md).

## Contact

Nelly F. Almaktoum, nalmaktoum0001@stu.kau.edu.sa, ORCID [0009-0007-9887-0280](https://orcid.org/0009-0007-9887-0280). Questions and corrections are welcome by e-mail or as an [issue](https://github.com/nelmkt/Wahaj-Framework/issues).
