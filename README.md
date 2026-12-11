<div align="center">

# Wahaj&nbsp;وهّاج

Checking what the satellites say before a city decides where to plant

[![Live demo](https://img.shields.io/badge/Live%20demo-try%20it-0f4c5c?style=for-the-badge)](https://nelmkt.github.io/Wahaj-Framework/demo/)
[![DOI](https://img.shields.io/badge/DOI-10.5281%2Fzenodo.23168529-1b6e2d?style=for-the-badge)](https://doi.org/10.5281/zenodo.23168529)
[![License: MIT](https://img.shields.io/badge/License-MIT-b8862b?style=for-the-badge)](LICENSE)

[![The Wahaj interactive demo](docs/assets/wahaj_demo.png)](https://nelmkt.github.io/Wahaj-Framework/demo/)

</div>

## Why I built this

I live in Jeddah. In summer the heat doesn't really let up, and the city's answer, like a lot of cities, is more trees. I like trees. But almost every tree here drinks desalinated seawater, and making that water burns a lot of energy. So I kept coming back to one question: how much cooling are we actually getting for all that water?

Nobody I asked had a straight answer, so I tried to measure it myself from satellite data. Wahaj looks at places in Jeddah that turned green over the last decade, works out how much cooler they got, and puts a water and energy price on each degree.

I also wanted to use machine learning to answer "what if we plant here?" That part didn't go the way I expected, and honestly it's my favourite result.

## How it works

![The six stages of Wahaj](docs/assets/how_wahaj_works.png)

I built a Landsat 8 panel in Google Earth Engine: 90 m cells across Jeddah, 2014 to 2025. Every cell that got greener is compared with similar land that never did (a matched difference-in-differences, resampled by spatial blocks). That comparison is the measured cooling, and everything else gets checked against it.

Then I trained an XGBoost model to predict land surface temperature and tested it on areas it had never seen. Here's the rule I set for myself before looking at any results: the model's planting predictions only count if they land within a fixed tolerance of the measured cooling, and only on cells that look like the data it learned from. If they don't, the model stays out. Each kind of site ends up as "within tolerance", "not demonstrated" or "not enough evidence", and each degree of cooling gets converted into irrigation water and desalination energy.

## What I found in Jeddah

Greening cooled the ground by about 1.18 °C per greened 0.09 ha pixel, across 1,006 matched cells (95% CI −1.25 to −0.93 °C). Running the same comparison on the years before anything was planted gives −0.05 °C, basically nothing, which is exactly what you want to see.

The model looked great on paper: R² 0.795 and an RMSE of 1.18 °C on 19,650 held-out cells, the best of the four I tried. Then I asked it about planting, and it missed the measured cooling by +1.0 to +7.2 °C. Only 14 of the 744 test cells were even inside the range it had learned from. So my own rule blocked it, and no model-based planting scenario was released.

That's the part I care about most. A model can be accurate and still be wrong about the one decision you need it for, and you only find out if you check.

![Model skill on held-out areas, and model-predicted against measured cooling](figures/png/fig3_model_test.png)

*Left: the model predicts temperature well on areas it hasn't seen. Right: it falls further behind the measured cooling the more of a cell is greened. Every number in this README traces back to a table in [`REPRODUCE.md`](REPRODUCE.md).*

## Running it

```bash
python -m pip install -r requirements.txt
python -c "import gzip,shutil; [shutil.copyfileobj(gzip.open(f'code/gee/{n}.gz','rb'), open(f'code/gee/{n}','wb')) for n in ('panel.csv','panel_jun_sep.csv')]"
python code/src/run_framework.py --panel code/gee/panel.csv --out .
python -m pytest code/src -p no:cacheprovider
```

You'll need Python 3.12. Run it in a copy of the repo, because the pipeline writes its tables and figures in place. Earth Engine is only needed if you want to re-export the satellite panel yourself. The full steps are in [Technical details](docs/TECHNICAL_DETAILS.md#reproduction).

## Finding your way around

```
code/            Earth Engine exports (gee/), framework and analyses (src/), earlier index module
tables/          result tables, with revision_r1/ and revision_v11/ for the revision tables
figures/         figures as png/ and pdf/, with r1/ for the revision figures
docs/            technical details, file guide, data notes, audits and the demo
manuscript/      superseded drafts that the tests read
```

If you just want the idea, the [live demo](https://nelmkt.github.io/Wahaj-Framework/demo/) is the quickest way in, in English or Arabic. You can tap through Jeddah's sites and watch the gate decide, see what each degree of cooling costs in water and energy (in US dollars), and compare summer surface temperatures across 20 cities. For every reported number and the script behind it, see [`REPRODUCE.md`](REPRODUCE.md). Methods notes, tests and data sources are in [`docs/TECHNICAL_DETAILS.md`](docs/TECHNICAL_DETAILS.md), and [`docs/FILE_GUIDE.md`](docs/FILE_GUIDE.md) explains what each file is.

You'll see files ending in `_v2`, `_v3_oldrecipe`, `_prior`, `_INVALID` or `_PRINTFAIL`. Those are older versions I kept on purpose so every change can be traced. The audit scripts and checksum manifests point to them, so please don't move them.

## What it can't tell you (yet)

I want to be upfront about the limits. Wahaj measures land surface temperature, not the air temperature people actually feel. The water and energy numbers use assumed irrigation rates, because I don't have metered records. And the full framework has only been run on Jeddah. Stage 1, the satellite temperature map, now covers 19 more cities in the demo, but the later stages need each city's own planting and irrigation records, so please don't read Jeddah's numbers as anyone else's. There's more on this under [Interpretation and portability](docs/TECHNICAL_DETAILS.md#interpretation-and-portability).

## Citing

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

You can also use "Cite this repository" on GitHub, which reads [`CITATION.cff`](CITATION.cff).

## Patent

Wahaj is filed with the Saudi Authority for Intellectual Property, Patent No. 69166665.

## Licence and contact

The code and files are under the [MIT License](LICENSE), © 2026 Nelly F. Almaktoum. Satellite and other source data stay under their providers' terms (see [`docs/DATA.md`](docs/DATA.md)).

I'm Nelly F. Almaktoum, a student at King Abdulaziz University in Jeddah. If you work on urban heat, water or remote sensing, I'd genuinely love to hear from you, whether it's a question, a suggestion or a city you'd like to try this on. You can reach me by [email](mailto:nalmaktoum0001@stu.kau.edu.sa) or through [issues](https://github.com/nelmkt/Wahaj-Framework/issues). My ORCID is [0009-0007-9887-0280](https://orcid.org/0009-0007-9887-0280).
