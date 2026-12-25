# What is specific to Jeddah

The framework has been applied to Jeddah only. This note lists the parts of the code that carry a Jeddah assumption, so that anyone adapting the workflow knows what to replace. "Replace" means choosing and justifying a local value; Jeddah's values should not be carried over.

## Matched-contrast framework (`code/gee`, `code/src`)

`fw_config.py` holds the settings of the analysis: periods, matching bins, blocks, model, support screen and resource assumptions. The settings of the Earth Engine export are in the export scripts, and a few files and checks are named directly.

### Set in the export scripts

| Element | Where | For another city |
|---|---|---|
| Study rectangle `RECT` | `export_panel.py`, `export_panel.js`; repeated in `gee_r1_lst_reretrieval.py`, `landsat_scenes.py` and the map script `revision_r1_fig1_map.py` | new extent, the same in every file |
| Country boundary `Saudi Arabia` | `export_panel.py`, `export_panel.js` | new land polygon |
| Years and summer months `YEARS`, `MONTHS` | `export_panel.py`, `export_panel.js`, `gee_r1_lst_reretrieval.py`, `gee_monthly_isolation.py` | periods that fit the local greening history and season; keep them in step with `fw_config.py` |
| Sensor and scene filter `LANDSAT/LC08/C02/T1_L2`, `CLOUD_COVER` | all export scripts | check coverage and the cloud limit |
| Water buffer of 300 m | `export_panel.py`, `export_panel.js` | local shoreline and water bodies |
| Cell of 90 m, nine 30 m pixels | `proj30.scale(3, 3)` in `build()` of `export_panel.py` and in `export_panel.js` (`CELL_M` only records the size); pixel area `PIXEL_HA` in `fw_panel.py` | rebuild if the grid or projection differs |
| NDVI limits `0.15` (non-vegetated) and `0.30` (greened) | `export_panel.py`, `export_panel.js`; `NDVI_THRESHOLD` in `gee_monthly_isolation.py` | examine against local soil and vegetation |
| Ring of 150 m, controls beyond 300 m, control share `CONTROL_FRACTION` | `export_panel.py`, `export_panel.js` | justify against the local thermal footprint and the supply of controls |
| Projection `EPSG:32637` | `export_external_pixel_counts_v8.py`, `export_external_pixel_subrings_v8_followup5.py` | the local UTM zone |

`gee_r1_export_panel_thresholds.py` is a copy of `export_panel.py` that takes the two NDVI limits as arguments. Every change to `export_panel.py` has to be made there as well.

### Set in `fw_config.py`

| Element | For another city |
|---|---|
| `pre_years`, `mid_years`, `post_years` | as for the export |
| `builtup_min`, `region_deg`, `coast_bins_km`, `own_ghsl_bins`, `emis_bins`, `min_controls`, `stable_surface_max` | reassess overlap and balance |
| `dose_bins` | tied to the nine-pixel cell |
| `block_deg`, `n_boot` | choose the block size from the local spatial dependence |
| `arc_lat_bounds` (southern belt) | do not reuse; any sub-region needs its own definition |
| `ml_features`, `xgb_params`, `cv_folds`, `n_refits`, `support_k`, `support_percentile`, `strict_exclusion_m` | refit locally; `lon`, `lat` and `coast_km` tie the fitted model to Jeddah |
| `kc`, `efficiency`, `kwh_per_m3`, `sio_path` | local, verified water and energy data |

### Files and checks

| Element | Where | For another city |
|---|---|---|
| Coastline `jeddah_coastline_ne10m.csv` | `fw_panel.py`, `analyze_isolation_reweighting_v8.py` | new coastline, or drop the coastal feature for an inland city |
| Distances from degrees, `111.32` and `110.57` km | `fw_panel.py`, `analyze_isolation_reweighting_v8.py`, `revision_r1_analyses.py`, `revision_r1_fig1_map.py` (scale bar at 21.24° N) | check at the new latitude |
| Expected counts: `1333` classified cells, `1006` matched cells, `419` small-patch cells, `32` blocks | export scripts and the `analyze_*` scripts | these guard the saved Jeddah run; replace them with the new counts, do not remove the checks |
| Block labels such as `786_426` | computed by `_grid_id` in `fw_panel.py` | a new city gives new labels, and its dominant block has to be found again |
| `Jeddah_points_for_gee.csv`, `Jeddah_landcover.csv` | `fetch_landcover.py`, `attach_landcover.js` | rename |
| Report titles | `run_framework.py`, `fw_report.py` | rewrite |

## Original index module (`code/negi_original/NEGI_Framework.py`)

The numeric settings of the scenarios, the validation and the index are fields of one configuration class. The dataset names and the wording of the reports are not.

| Element | For another city |
|---|---|
| Dataset search list in `_default_data_path` | set the environment variable `NEGI_DATA_PATH` |
| Required columns `FEATURES`, `LST`, `block_id` | export the same columns |
| Purity flag `vegetation_purity_filter` | recompute the flag from local imagery |
| Archetype quantile `s2_archetype_ndbi_percentile` of 0.15 (15th percentile) | an urban-form judgement for Jeddah; choose and justify a local one |
| `ndvi_target_percentile`, `scenario_step`, `s2_trajectory_n_bins` | review against the local NDVI distribution |
| `spatial_block_cell_size_deg` of 0.09°, `correlogram_max_dist_km` of 20 km | derive from the local correlogram and city extent |
| `alpha_weight`, `beta_weight`, `reference_w0`, `desal_energy_intensity`, `sqrt_exponent` | uncalibrated defaults, not Jeddah measurements |

## Inputs another city needs

1. Landsat Collection 2 Level-2 surface temperature and reflectance for the chosen periods.
2. A land boundary and, for a coastal city, a coastline.
3. A built-up layer that predates the greening (GHSL 2015 here) and a land-cover layer.
4. Elevation.
5. For any decision use, verified irrigation, water-source and energy data. No such data were available for Jeddah.

## What does not transfer

The Jeddah slopes and intervals, the fitted models, the index values, and the water and energy ledger.
