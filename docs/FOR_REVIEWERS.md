# For editors and reviewers

This page gathers what is needed to check the paper *Wahaj: A Remote Sensing and Machine Learning Framework for Evaluating Urban Greening–Energy Trade-Offs in Desalination-Dependent Cities, with a Jeddah Case Study* against its data and code. The paper has not been published yet.

## Where to look

| Question | Document |
| --- | --- |
| Which file and script stand behind a figure or table? | [Paper index](PAPER_INDEX.md) |
| Where does a number in the text come from? | [`paper_values.csv`](paper_values.csv) |
| How are the results rerun, and how long does it take? | [`REPRODUCE.md`](../REPRODUCE.md) |
| Which sample does a result use, and what are its limits? | [Results, samples and limits](RESULTS.md) |
| What are the data, and under which terms? | [Data notes](DATA.md) |
| How robust are the contrasts to emissivity, thresholds, months and footprint? | [Robustness analyses](ROBUSTNESS.md) |
| How much weight does one spatial block carry? | [Leverage note](LEVERAGE_AND_IDENTITY.md) |
| Why is no model-based planting scenario released? | [The scenario gate](SCENARIO_GATE.md) |
| How is NEGI computed, and what does its code not do? | [NEGI implementation](NEGI_IMPLEMENTATION.md) |
| How does Wahaj relate to existing methods? | [Related methods](RELATED_METHODS.md) |
| What would a prospective test look like? | [Validation plan](VALIDATION_PLAN.md) |
| Can the method be used in another city? | [Portability note](PORTABILITY.md) |

## Checking the work

1. **Without installing anything.** The result tables are plain CSV files that GitHub displays in the browser. The [demo](https://nelmkt.github.io/Wahaj-Framework/demo/?view=paper) shows the main ones side by side.
2. **In about five minutes.** After the set-up, four commands run the 62 tests, the claims audit, the comparison of 334 printed numbers with the saved tables, and the checksums ([`REPRODUCE.md`](../REPRODUCE.md), section 2).
3. **In about half an hour.** `run_framework.py` repeats the whole pipeline and a second script compares its 30 tables with the saved ones (section 3).

An Earth Engine account is needed only to export the satellite data again.

## What deserves the closest look

- Gates 1 and 3 had no thresholds fixed before the analysis. They are reported as diagnostics.
- The gates close outside the built-up area. In built-up surroundings the model has support for only 60 of 310 cells, and the result there is less clear ([results](RESULTS.md)).
- One spatial block carries more than half of the weight of the pooled slope. The slope without it is reported beside it.
- The study is observational, and planting dates and irrigation records were not available.
- The robustness analyses were added after the supervisor's review and are exploratory.
- Water and energy figures follow from stated assumptions. Nothing was metered.

## Statements

**Data availability.** The Earth Engine exports, the result tables and the figures are in this repository and archived on Zenodo ([10.5281/zenodo.23168529](https://doi.org/10.5281/zenodo.23168529) for all versions). Landsat 8 images are courtesy of the U.S. Geological Survey and were processed in Google Earth Engine. Source data remain under their providers' terms. One file is withheld, the blinded key of an imagery review that is not finished; no reported result uses it.

**Code availability.** The code is available under the MIT License in this repository and in the same archive.

**Funding.** This research received no specific grant from any funding agency in the public, commercial or not-for-profit sectors.

**Competing interests.** The author is the inventor on a patent application for the Wahaj framework, filed with the Saudi Authority for Intellectual Property (No. 69166665). There are no other competing interests.

**Author contributions (CRediT).** Nelly F. Almaktoum: conceptualization, methodology, software, validation, formal analysis, investigation, data curation, visualization, writing (original draft), writing (review and editing).

**Acknowledgements.** The author thanks Dr. Naif W. Rajkhan, Faculty of Computing and Information Technology, King Abdulaziz University, for his supervision and for his comments on the manuscript.

**Use of AI tools.** Declared in the paper.

## Contact

Nelly F. Almaktoum, Faculty of Computing and Information Technology, King Abdulaziz University, Jeddah, Saudi Arabia. E-mail nalmaktoum0001@stu.kau.edu.sa, ORCID [0009-0007-9887-0280](https://orcid.org/0009-0007-9887-0280).
