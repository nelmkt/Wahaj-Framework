# Reproducing the results

Everything in sections 1 to 6 runs offline, from the satellite exports saved in this repository. Only new exports (section 7) need a Google Earth Engine account.

The commands were run on 24 December 2026 from a clean copy of the repository, on Windows 11 with Python 3.12 and the pinned packages. Times are from a laptop with 16 processor threads. All commands start in the main folder of the repository.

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
| `python code/src/check_paper_values.py` | the numbers printed in the paper against the saved tables | 1 s | 145 of 145 |
| `python code/src/check_manifest.py` | size and SHA-256 of every file | 1 s | all entries match |

The same four checks run on GitHub after every change.

## 3. Full rerun

```
python code/src/run_framework.py --panel code/gee/panel.csv --out RERUN
```

This repeats the matching, the bootstrap, the cross-validation, 200 refits for each of the two model versions, the gates and the ledger. It takes about 20 min and 2.6 GB of memory, and writes its tables, figures and report to the new folder `RERUN`. To compare the result with the saved tables, remove the saved comparison first, because the script does not overwrite it:

```
python -c "import os; os.remove('tables/revision_r1/r1_rerun_comparison.csv')"
python code/src/revision_r1_rerun_compare.py . RERUN
```

In my rerun all 30 tables agreed with the saved ones in every value (Table S7 of the paper). On another processor or operating system the last digits can differ.

## 4. Commands for single outputs

Most scripts stop with "Refusing to overwrite" when their output is already there. That protects the saved results. To rerun one, work in a copy of the repository and delete the listed output first. The last column says how my rerun compared with the saved file.

| Output | Command | Time | Rerun |
| --- | --- | --- | --- |
| `tables/headline_block_v8.csv` (Tables 2, S8) | `python code/src/headline_block_v8.py` | 11 s | same file |
| `tables/logic_primary_class_estimates.csv` (Tables 2, S9) and four `logic_*` checks | `python code/src/logic_sensitivity.py` | 1.7 min | equal; writes over the saved files |
| `figures/png/fig2_cooling.png` (Fig. 2), Tables S10 and S11 | `python code/src/regenerate_fig2.py` | 57 s | equal; writes over the saved files |
| `figures/r1/fig_r1_dose_contrasts.png`, `fig_r1_negi_weights.png` (Figs. 3 and 5) | `python code/src/revision_r1_figures.py .` | 3 s | same file |
| `figures/r1/fig_r1_cell_classes.png` (Fig. 1) | `python code/src/revision_r1_fig1_map.py .` | 4 s | same file |
| `tables/revision_v11/own_only_vs_joint_identity_v11.csv`, `leverage_share_check_v11.csv` (Tables 3, S5, S6) | `python code/src/leverage_and_identity_v11.py . --check` | 5 s | equal to rounding error; `--check` compares without writing |
| `tables/revision_v11/model_benchmark_v11.csv` (Tables 4, S3) | `python code/src/benchmark_models_v11.py .` | 2.1 min | equal except for the column with run times |
| `tables/revision_v11/tradeoff_illustration_v11.csv` (Tables 8, S43) | `python code/src/tradeoff_illustration_v11.py .` | 1 s | same file |
| folder `tables/revision_r1/` with Tables 5, S2, S12, S13, S22, S34, S35 and S44 | `python code/src/revision_r1_analyses.py .` | 1.6 min | same file |
| `tables/revision_r1/r1_gate3_primary.csv` (Table S28) | `python code/src/revision_r1_gate3.py .` | about 25 min | about 25 min |
| `tables/revision_r1/r1_gate3_primary_reretrieved.csv` (Table S37) | `python code/src/revision_r1_gate3_reretrieved.py .` | about 25 min | about 25 min |
| `tables/revision_r1/r1_reretrieved_contrasts.csv` (Table S36) | `python code/src/revision_r1_reretrieved_contrasts.py .` | 27 s | same file |
| `tables/revision_r1/r1_ndvi_thresholds.csv` (Table S38) | `python code/src/revision_r1_ndvi_thresholds.py .` | 29 s | same file |
| `tables/revision_r1/r1_psf_recovery.csv` (Table S4) | `python code/src/revision_r1_psf_recovery.py .` | 40 s | same file |
| `tables/revision_r1/r1_scene_counts.csv` (Table S1) | `python code/src/revision_r1_scene_counts.py .` | 1 s | same file |
| `tables/ring_reduced_coefficients_v8_followup6.csv`, `ring_reduced_comparisons_v8_followup6.csv` (Table S14) | `python code/src/analyze_ring_reduced_v8_followup6.py` | 6 s | equal to rounding error |
| `tables/pixel_subring_regression_v8_followup6.csv`, `pixel_subring_collinearity_v8_followup6.csv` (Tables S15, S17) | `python code/src/analyze_pixel_subrings_v8_followup6.py` | 6 s | same file |
| `tables/ring_pair_collinearity_v8_followup4.csv` and the two `ring_leave_one_block_*_v8_followup4.csv` (Table S16) | `python code/src/analyze_ring_robustness_v8_followup4.py` | 4 s | equal to rounding error |
| `tables/pixel_subring_pair_differences_v8_followup7.csv` (Table S18) | `python code/src/analyze_subring_contrasts_v8_followup7.py` | 6 s | equal to rounding error |
| `tables/isolation_balance_v8_followup2.csv` (Table S19), `isolation_subgroups_v8_followup2.csv`, `joint_exposure_regression_v8_followup2.csv`, `combined_class_relative_spread_v8_followup2.csv` | `python code/src/analyze_joint_exposure_v8_followup2.py` | 1.7 min | equal to rounding error |
| `tables/followup_control_selection_primary.csv` (Table S30) | `python code/src/check_control_selection.py` | 13 s | same file; writes over the saved one |
| `tables/figure1_population_comparison_v8.csv` (Table S31) | `python code/src/regenerate_fig1_v8.py` | 7 s | same file |
| `tables/gee_common_month_primary_v6.csv`, `gee_common_month_paired_v6.csv`, `gee_common_month_overlap_v6.csv` (Tables S32, S33) | `python code/src/compare_common_month.py --tag v6` | 53 s | same file |

`tables/followup_matching_specifications.csv` (Table S29) needs the report of the full rerun. Copy `RERUN/manuscript/REPORT.md` to `manuscript/`, then run `python code/src/run_followup.py` (79 s, same file). It also draws `fig2_cooling.png` for the concurrent-change match; the figure in the paper is the one made by `regenerate_fig2.py`.

Tables S20, S21, S23 to S27 and S39 to S42, and Figs. 4, S1 and S2, come from the full rerun in section 3. Which script stands behind each figure and table of the paper is listed in the [paper index](docs/PAPER_INDEX.md).

## 5. Numbers quoted in the text

[`docs/paper_values.csv`](docs/paper_values.csv) lists 145 numbers printed in the paper, each with its table, row, column and script. Rows are counted as lines of the file, so the header is row 1. Where several rows are given, the printed number is their sum. `check_paper_values.py` reads every one again and compares it.

## 6. Settings quoted in the paper

They are fixed in three places and are the same for every result.

| Setting | Value | Where |
| --- | --- | --- |
| Baseline, intermediate and end years | 2014–2015, 2018–2019, 2024–2025 | `pre_years`, `mid_years`, `post_years` in `code/src/fw_config.py` |
| Months of a summer composite | May to September | `MONTHS` in `code/gee/export_panel.py` |
| Cell size | 90 m, nine pixels of 30 m | `CELL_M`, same file |
| NDVI thresholds | bare below 0.15, greened from 0.30 | `build()`, same file |
| Ring and control distances | within 150 m, beyond 300 m | `build()`, same file |
| Random sample of controls and other land | 10% | `CONTROL_FRACTION`, same file |
| Neighbourhood for building cover | 500 m | `NB_RADIUS_M`, same file |
| Border between the two settings | 5% building cover | `builtup_min` in `fw_config.py` |
| Dose classes | 1–2, 3–4, 5–8 and 9 of 9 pixels | `dose_bins`, same file |
| Matching region, controls needed per stratum | 0.10°, at least 3 | `region_deg`, `min_controls`, same file |
| Spatial block, bootstrap draws | 0.05°, 2,000 | `block_deg`, `n_boot`, same file |
| XGBoost | 600 trees, depth 6, learning rate 0.05 | `xgb_params`, same file |
| Cross-validation folds, joint refits | 5, 200 | `cv_folds`, `n_refits`, same file |
| Support limit (gate 2) | 95th percentile of the training distances | `support_percentile`, same file |
| Landscape coefficient, low to high case | 0.50, 0.60, 0.85 | `kc`, same file |
| Irrigation efficiency, low to high case | 0.90, 0.75, 0.60 | `efficiency`, same file |
| Seawater desalination energy | 2.5 to 4.0 kWh per m³ | `kwh_per_m3`, same file |
| Reference evapotranspiration | 2,264 mm per year | `reference_et_mm_per_year` in `code/gee/panel_meta.json` |
| Cells in each class | 1,333, 2,988, 16,363 and 4,892 | `n_cells`, same file |
| NEGI cost exponent and energy intensity | 0.5; 3.5 kWh per m³ | `sqrt_exponent`, `desal_energy_intensity` in `code/negi_original/NEGI_Framework.py` |

The distance rings of the joint regressions are named in the tables themselves, for example `external_0_30m`.

## 7. New exports from Earth Engine

These steps need an Earth Engine account and a cloud project. The files they produced are saved in `code/gee/`, so nothing above depends on them. A new export can differ slightly if a provider has reprocessed its data.

| Export | Command |
| --- | --- |
| Cell panel | `python code/gee/export_panel.py --project YOUR-PROJECT` |
| Panel for June to September | the same with `--months 6 7 8 9 --out code/gee/panel_jun_sep.csv` |
| Panels with other NDVI thresholds | `python code/gee/gee_r1_export_panel_thresholds.py --project YOUR-PROJECT --nonveg 0.10 --green 0.30 --skip-et --out code/gee/panel_thr_nv010_g030_r1.csv`, and the same for 0.20/0.30, 0.15/0.25 and 0.15/0.35 |
| LST with an emissivity that follows the vegetation | `python code/gee/gee_r1_lst_reretrieval.py --project YOUR-PROJECT` |
| Greened pixels around each cell | `python code/gee/export_external_pixel_counts_v8.py --project YOUR-PROJECT` and `python code/gee/export_external_pixel_subrings_v8_followup5.py --project YOUR-PROJECT` |
| Monthly NDVI and isolation | `python code/gee/gee_monthly_isolation.py --project YOUR-PROJECT` |

`code/gee/export_panel.js` holds the panel recipe for the Earth Engine Code Editor; the saved panel was exported with it.
