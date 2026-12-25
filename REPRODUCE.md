# Reproducing the results

Everything in sections 1 to 6 runs offline, from the satellite exports saved in this repository. Only new exports (section 7) need a Google Earth Engine account.

The commands were run in December 2026 from a clean copy of the repository, on Windows 11 with Python 3.12 and the pinned packages. Times are from a laptop with 16 processor threads. All commands start in the main folder of the repository.

## 1. Set up

```
git clone https://github.com/nelmkt/Wahaj-Framework.git
cd Wahaj-Framework
python -m venv .venv
```

Activate the environment with `.venv\Scripts\activate` on Windows or `source .venv/bin/activate` on Linux and macOS. Then install the packages and unpack the saved panels:

```
python -m pip install -r requirements.txt
python code/src/unpack_panels.py
```

The packages take about 650 MB of disk space.

## 2. Quick check

| Command | What it checks | Time | Expected |
| --- | --- | --- | --- |
| `python -m pytest code/src -p no:cacheprovider` | the code, on synthetic and saved data | about 4 min | 62 passed |
| `python code/src/audit_claims.py` | populations and ratios across the saved tables | 1 s | a line ending in "passed" |
| `python code/src/check_paper_values.py` | the numbers printed in the paper against the saved tables | 1 s | 334 of 334 |
| `python code/src/check_manifest.py` | size and SHA-256 of every file, and of the unpacked panels | 1 s | all entries match |

The same four checks run on GitHub after every change.

## 3. Full rerun

```
python code/src/run_framework.py --panel code/gee/panel.csv --out RERUN
```

This repeats the matching, the bootstrap, the cross-validation, 200 refits for each of the two model versions, the gates and the ledger. It takes about 166 min and 2.6 GB of memory, and writes its tables, figures and report to the new folder `RERUN`. To compare the result with the saved tables, remove the saved comparison first, because the script does not overwrite it:

```
python -c "import os; os.remove('tables/revision_r1/r1_rerun_comparison.csv')"
python code/src/revision_r1_rerun_compare.py . RERUN
```

In my rerun all 30 tables agreed with the saved ones in every value (Table S7 of the paper). On another processor or operating system the last digits can differ.

The model is fitted with four threads, set by `jobs` in `code/src/fw_config.py`. Keep that setting, because XGBoost rounds differently with another number of threads: with 1, 2, 8 and 16 threads the held-out R² was between 0.794 and 0.795 and the RMSE between 1.186 and 1.187 °C, against 0.795 and 1.184 °C in the saved results. A computer with fewer than four cores gives the same numbers as long as the environment variable `OMP_NUM_THREADS` is not set lower than 4.

## 4. Commands for single outputs

Each script is started from the main folder, as in `python code/src/headline_block_v8.py`, with the arguments shown. The last column compares my rerun with the saved files.

Most scripts stop with "Refusing to overwrite" or "File exists" when their output is already there. That protects the saved results. To rerun one, work in a copy of the repository and delete the files it writes first. Scripts marked with * write over the saved files, so run them in a copy as well.

| Output | Script | Time | Rerun |
| --- | --- | --- | --- |
| Fig. 1 | `revision_r1_fig1_map.py .` | 4 s | identical |
| Fig. 2, Tables S10, S11 | `regenerate_fig2.py` | 57 s | identical * |
| Figs. 3, 5 | `revision_r1_figures.py .` | 3 s | identical |
| Tables 2, S8 | `headline_block_v8.py` | 11 s | identical |
| Tables 2, S9 | `logic_sensitivity.py` | 1.7 min | identical * |
| Tables 3, S5, S6 | `leverage_and_identity_v11.py . --check` | 5 s | equal to rounding error |
| Tables 4, S3 | `benchmark_models_v11.py .` | 2.1 min | identical except for the run times it lists |
| Tables 5, S2, S12, S13, S22, S34, S35, S44 | `revision_r1_analyses.py .` | 1.6 min | identical |
| Tables 8, S43 | `tradeoff_illustration_v11.py .` | 1 s | identical |
| Table S1 | `revision_r1_scene_counts.py .` | 1 s | identical |
| Table S4 | `revision_r1_psf_recovery.py .` | 40 s | identical |
| Table S14 | `analyze_ring_reduced_v8_followup6.py` | 6 s | equal to rounding error |
| Tables S15, S17 | `analyze_pixel_subrings_v8_followup6.py` | 6 s | identical |
| Table S16 | `analyze_ring_robustness_v8_followup4.py` | 4 s | equal to rounding error |
| Table S18 | `analyze_subring_contrasts_v8_followup7.py` | 6 s | equal to rounding error |
| Table S19 | `analyze_joint_exposure_v8_followup2.py` | 1.7 min | equal to rounding error |
| Table S28 | `revision_r1_gate3.py .` | 19 min | identical |
| Table S30 | `check_control_selection.py` | 13 s | identical * |
| Table S31 | `regenerate_fig1_v8.py` | 7 s | identical |
| Tables S32, S33 | `compare_common_month.py --tag v6` | 53 s | identical |
| Table S36 | `revision_r1_reretrieved_contrasts.py .` | 27 s | identical |
| Table S37 | `revision_r1_gate3_reretrieved.py .` | 18 min | identical |
| Table S38 | `revision_r1_ndvi_thresholds.py .` | 29 s | identical |

`tables/followup_matching_specifications.csv` (Table S29) needs the report of the full rerun. Copy `RERUN/manuscript/REPORT.md` to `manuscript/`, then run `python code/src/run_followup.py` (79 s, identical). Do this in a copy: it writes over the saved `followup_*` tables and `fig2_cooling.png`, which it draws for the concurrent-change match. The figure in the paper is the one made by `regenerate_fig2.py`.

Tables S20, S21, S23 to S27 and S39 to S42, and Figs. 4, S1 and S2, come from the full rerun in section 3. Which script stands behind each figure and table of the paper is listed in the [paper index](docs/PAPER_INDEX.md).

## 5. Numbers quoted in the text

[`docs/paper_values.csv`](docs/paper_values.csv) lists 334 numbers printed in the paper, each with its table, row, column and script. They cover every value in Tables 2 to 8, the main results in the text and the sensitivity checks. Rows are counted as lines of the file, so the header is row 1. Where several rows are given, the printed number is their sum. `check_paper_values.py` reads every one again and compares it.

## 6. Settings quoted in the paper

They are fixed in three places. The checks with other months, NDVI thresholds and model settings change single values on purpose (Tables 5, S22, S32, S33 and S38).

| Setting | Value | Where |
| --- | --- | --- |
| Baseline, intermediate and end years | 2014–2015, 2018–2019, 2024–2025 | `pre_years`, `mid_years`, `post_years` in `code/src/fw_config.py` |
| Months of a summer composite | May to September | `MONTHS` in `code/gee/export_panel.py` |
| Cell size | 90 m, nine pixels of 30 m | `proj30.scale(3, 3)` in `build()`, same file; `CELL_M` only records it |
| NDVI thresholds | bare below 0.15, greened from 0.30 | `build()`, same file |
| Ring and control distances | within 150 m, beyond 300 m | `build()`, same file |
| Random sample of controls and other land | 10% | `CONTROL_FRACTION`, same file |
| Neighbourhood for building cover | 500 m | `NB_RADIUS_M`, same file |
| Border between the two settings | 5% building cover | `builtup_min` in `fw_config.py` |
| Dose classes | 1–2, 3–4, 5–8 and 9 of 9 pixels | `dose_bins`, same file |
| Matching region, controls needed per stratum | 0.10°, at least 3 | `region_deg`, `min_controls`, same file |
| Other strata: distance to coast, own building cover, emissivity | limits at 2, 5 and 10 km; 5%; 0.96 | `coast_bins_km`, `own_ghsl_bins`, `emis_bins`, same file |
| Extra stratum of the concurrent-change match: change in building cover nearby | limits at 0.02 and 0.10 | `nb_change_bins`, same file |
| Largest change in a control's own building cover | below 0.20 | `stable_surface_max`, same file |
| Spatial block, bootstrap draws | 0.05°, 2,000 | `block_deg`, `n_boot`, same file |
| Training sample; distance from greening kept by Model B | 10%; 300 m | `sample_fraction`, `strict_exclusion_m`, same file |
| XGBoost | 600 trees, depth 6, learning rate 0.05, row and column subsampling 0.8 | `xgb_params`, same file |
| Random seed | 42 | `seed`, same file |
| Cross-validation folds, joint refits | 5, 200 | `cv_folds`, `n_refits`, same file |
| Support limit (gate 2) | 95th percentile of the training distances to the 5 nearest cells | `support_percentile`, `support_k`, same file |
| Landscape coefficient, low to high case | 0.50, 0.60, 0.85 | `kc`, same file |
| Irrigation efficiency, low to high case | 0.90, 0.75, 0.60 | `efficiency`, same file |
| Seawater desalination energy | 2.5 to 4.0 kWh per m³ | `kwh_per_m3`, same file |
| Reference evapotranspiration | 2,264 mm per year | `reference_et_mm_per_year` in `code/gee/panel_meta.json` |
| Cells in each class | 1,333, 2,988, 16,363 and 4,892 | `n_cells`, same file |
| NEGI cost exponent and energy intensity | 0.5; 3.5 kWh per m³ | `sqrt_exponent`, `desal_energy_intensity` in `code/negi_original/NEGI_Framework.py` |

The distance rings of the joint regressions are named in the tables themselves, for example `external_0_30m`.

## 7. New exports from Earth Engine

These steps need an Earth Engine account and a cloud project. The files they produced are saved in `code/gee/`, so nothing above depends on them. A new export can differ slightly if a provider has reprocessed its data.

The scripts do not overwrite the saved exports. Make a folder for the new files, here `NEW`, and put in your own project:

```
# cell panel, and the same for June to September
python code/gee/export_panel.py --project YOUR-PROJECT --out NEW/panel.csv
python code/gee/export_panel.py --project YOUR-PROJECT --months 6 7 8 9 --out NEW/panel_jun_sep.csv

# panel with other NDVI thresholds; repeat for 0.20/0.30, 0.15/0.25 and 0.15/0.35
python code/gee/gee_r1_export_panel_thresholds.py --project YOUR-PROJECT --nonveg 0.10 --green 0.30 --skip-et --out NEW/panel_thr.csv

# LST with an emissivity that follows the vegetation
python code/gee/gee_r1_lst_reretrieval.py --project YOUR-PROJECT --out NEW/panel_lst.csv

# greened pixels around each cell
python code/gee/export_external_pixel_counts_v8.py --project YOUR-PROJECT --out NEW/pixel_counts.csv
python code/gee/export_external_pixel_subrings_v8_followup5.py --project YOUR-PROJECT --out NEW/pixel_subrings.csv

# monthly NDVI and isolation
python code/gee/gee_monthly_isolation.py --project YOUR-PROJECT --out NEW/monthly_isolation.csv
```

The analysis scripts read the saved exports unless they are given another file, for example with `--panel` or `--raw`.

`code/gee/export_panel.js` holds the panel recipe for the Earth Engine Code Editor; the saved panel was exported with it.
