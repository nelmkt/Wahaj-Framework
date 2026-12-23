<div align="center">

# Wahaj&nbsp;وهّاج

Before a city plants another tree, check what the satellites already saw.

**With thanks to my supervisor, Dr. Naif Rajkhan, King Abdulaziz University**

[![Live demo](https://img.shields.io/badge/Live%20demo-try%20it-0f4c5c?style=for-the-badge)](https://nelmkt.github.io/Wahaj-Framework/demo/)
[![DOI](https://img.shields.io/badge/DOI-10.5281%2Fzenodo.23168529-1b6e2d?style=for-the-badge)](https://doi.org/10.5281/zenodo.23168529)
[![License: MIT](https://img.shields.io/badge/License-MIT-b8862b?style=for-the-badge)](LICENSE)
[![Latest release](https://img.shields.io/github/v/release/nelmkt/Wahaj-Framework?style=for-the-badge&color=1b6e2d)](https://github.com/nelmkt/Wahaj-Framework/releases/latest)
[![SIIF 2026: Gold Medal](https://img.shields.io/badge/SIIF%202026-Gold%20Medal-f5b82e?style=for-the-badge)](https://x.com/nelmkt/status/2130191466756493548)
[![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)](requirements.txt)
[![Google Earth Engine](https://img.shields.io/badge/Google%20Earth%20Engine-4285F4?style=for-the-badge&logo=googleearthengine&logoColor=white)](#)

[![The Wahaj interactive demo](docs/assets/wahaj_demo.png)](https://nelmkt.github.io/Wahaj-Framework/demo/)

</div>

## The short version

Jeddah plants trees to fight the heat. Those trees are watered with desalinated seawater, which costs a lot of energy to make. Wahaj uses satellite data to measure how much cooling the city's greening has actually delivered, and what each degree of it costs in water and energy.

Along the way it caught a machine learning model that looked excellent and was wrong about the exact thing I needed it for. That turned out to be the most useful thing it did.

## How this started

Summer in Jeddah is a lot. You step outside at noon and the pavement is radiating heat back at you. Like most cities, Jeddah's answer is more green, and I'm all for that. But I kept wondering about the bill. Almost every tree here survives on desalinated water, and desalination is one of the most energy-hungry ways to get water there is.

So I asked a simple question: how much cooler does a place actually get when it turns green, and is it worth the water? I couldn't find a clear answer for Jeddah, so I went looking in the satellite record myself. وهّاج means radiant, or blazing, which felt right for a project about heat.

## Thank you, Dr. Naif Rajkhan

Dr. Naif Rajkhan, from the Faculty of Computing and Information Technology at King Abdulaziz University, supervised this work. Thank you, Dr. Naif, for your guidance. I'm really grateful for it.

## How it works

![The six stages of Wahaj](docs/assets/how_wahaj_works.png)

**Measure first.** I built a Landsat 8 panel in Google Earth Engine: Jeddah split into 90 m cells, tracked from 2014 to 2025. For every cell that became greener, I found similar land that never did and compared the two over time (a matched difference-in-differences, resampled by spatial blocks so neighbouring cells don't inflate the confidence). That gives the cooling greening actually produced on the ground.

**Then let the model try.** I trained an XGBoost model to predict land surface temperature and tested it on whole areas it had never seen. The plan was to use it for "what if we plant here?"

**But make it earn trust.** The model's planting predictions only count if they land close enough to the measured cooling, and only on cells that resemble what it learned from. Every type of site ends up as *within tolerance*, *not demonstrated*, or *not enough evidence*. I didn't fix a number for "close enough" in advance, which is why the demo lets you set it yourself; the checks a future run has to pass first are written down in [`docs/VALIDATION_PLAN.md`](docs/VALIDATION_PLAN.md).

**Finally, put a price on it.** Each degree of cooling is converted into irrigation water and the desalination energy behind it.

## What happened in Jeddah

Greening worked. Cells that turned green cooled by about **1.18 °C per greened 0.09 ha pixel**, across 1,006 matched cells (95% CI −1.25 to −0.93 °C). As a sanity check I ran the same comparison on the years *before* anything was planted, and got −0.05 °C, basically zero. Good.

The model, on paper, was great: R² 0.795 and an RMSE of 1.18 °C on 19,650 held-out cells, the best of the four regressors I tried. I was pretty pleased with it.

Then I asked it about planting. It underestimated the real cooling by **+1.0 to +7.2 °C**, and only 14 of the 744 test cells were even inside the range of data it had learned from. My own rule blocked it, and no model-based planting scenario went out.

I'll be honest, that stung for about a day. Then I realised it was the point. A model can score well on every standard metric and still be wrong about the one decision you're using it for, and you only find out if you build the check in from the start.

![Model skill on held-out areas, and model-predicted against measured cooling](figures/png/fig3_model_test.png)

*Left: the model predicts temperature well on areas it hasn't seen. Right: it falls further behind the measured cooling the more of a cell is greened. Every number here traces back to a table in [`REPRODUCE.md`](REPRODUCE.md).*

## Try it

The easiest way in is the [live demo](https://nelmkt.github.io/Wahaj-Framework/demo/), in English or Arabic. Tap a green dot in Jeddah, change the tolerance, and watch the gate decide. It also shows what each degree costs in water and energy, and lets you compare summer surface temperatures across 20 cities, from Phoenix and Riyadh to London and Taipei. It works offline after the first visit.

## Run it yourself

```bash
python -m pip install -r requirements.txt
python -c "import gzip,shutil; [shutil.copyfileobj(gzip.open(f'code/gee/{n}.gz','rb'), open(f'code/gee/{n}','wb')) for n in ('panel.csv','panel_jun_sep.csv')]"
python code/src/run_framework.py --panel code/gee/panel.csv --out .
python -m pytest code/src -p no:cacheprovider
```

You'll need Python 3.12. Work in a copy of the repo, since the pipeline writes its tables and figures in place. Earth Engine is only needed if you want to re-export the satellite panel from scratch. The full walkthrough is in [Technical details](docs/TECHNICAL_DETAILS.md#reproduction).

## Finding your way around

```
code/            Earth Engine exports (gee/), framework and analyses (src/), earlier index module
tables/          result tables, with revision_r1/ and revision_v11/ for the revision tables
figures/         figures as png/ and pdf/, with r1/ for the revision figures
docs/            technical details, file guide, data notes, audits and the demo
manuscript/      superseded drafts that the tests read
```

Every number I report, and the script that produced it, is listed in [`REPRODUCE.md`](REPRODUCE.md). Methods, tests and data sources live in [`docs/TECHNICAL_DETAILS.md`](docs/TECHNICAL_DETAILS.md), and [`docs/FILE_GUIDE.md`](docs/FILE_GUIDE.md) explains what each file is for.

A heads-up: you'll run into files ending in `_v2`, `_v3_oldrecipe`, `_prior`, `_INVALID` or `_PRINTFAIL`. They're old versions I kept deliberately, mistakes included, so anyone can trace how the results changed. The audit scripts and checksum manifests point to them, so please leave them where they are.

## What it can't tell you (yet)

- It measures **land surface** temperature, not the air temperature people actually feel walking down the street.
- The water and energy figures use **assumed** irrigation rates. I don't have metered records, and I'd love to get them.
- The full framework has only been run on **Jeddah**. Stage 1, the satellite heat map, covers 19 more cities in the demo, but the later stages need each city's own planting and irrigation records. Please don't read Jeddah's numbers as anyone else's.

More on this under [Interpretation and portability](docs/TECHNICAL_DETAILS.md#interpretation-and-portability).

## Where it's been

Wahaj is filed with the Saudi Authority for Intellectual Property (Patent No. 69166665). In December 2026 I took it to the Seoul International Invention Fair representing Saudi Arabia, where it received international special awards from councils in Thailand, Taiwan and Hong Kong.

## For journal editors and reviewers

Submission statements (data and code availability, competing interests, author contributions), highlights and a reviewer checklist are in [`docs/SUBMISSION.md`](docs/SUBMISSION.md). Every reported number maps to its table and command in [`REPRODUCE.md`](REPRODUCE.md).

## Citing

```bibtex
@software{almaktoum_wahaj_2026,
  author  = {Almaktoum, Nelly F.},
  title   = {Wahaj: A Remote Sensing and Machine Learning Framework for Evaluating Urban Greening--Energy Trade-Offs in Desalination-Dependent Cities, with a Jeddah Case Study},
  year    = {2026},
  version = {2.4.0},
  doi     = {10.5281/zenodo.23168530},
  url     = {https://github.com/nelmkt/Wahaj-Framework}
}
```

Or click "Cite this repository" on GitHub, which reads [`CITATION.cff`](CITATION.cff).

## Licence

The code and files are under the [MIT License](LICENSE), © 2026 Nelly F. Almaktoum. Satellite and other source data stay under their providers' terms (see [`docs/DATA.md`](docs/DATA.md)).

## Say hi

I'm Nelly, a computing student at King Abdulaziz University in Jeddah. If you work on urban heat, water, or remote sensing, or you have a city you'd like to try this on, I'd really like to hear from you. Write to me at nalmaktoum0001@stu.kau.edu.sa or open an [issue](https://github.com/nelmkt/Wahaj-Framework/issues). Pointing out something I got wrong counts too. My ORCID is [0009-0007-9887-0280](https://orcid.org/0009-0007-9887-0280).
