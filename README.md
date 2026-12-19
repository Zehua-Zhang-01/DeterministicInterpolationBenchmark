# Deterministic spatial interpolation revisited

This repository accompanies *Deterministic spatial interpolation revisited: A methodological review and empirical evaluation*. The `Revision-R1` benchmark compares prediction error, computational cost and sensitivity to sampling across four real-world rasters.

Use [Spatial_Interpolation_Final.py](./Spatial_Interpolation_Final.py) for the revised experiments. The four GeoTIFFs and three plotting scripts are in the repository root. The earlier simulation and Perth case study are separate from this workflow.

## 1. Run the benchmark

From the repository root, use Python 3.10 or later in a clean environment. Install the dependencies for all ten methods.

```bash
python -m pip install numpy scipy pandas matplotlib rasterio scikit-learn statsmodels mars-earth==1.0.4
```

Inspect the five fixed sampling locations in each raster, then run the full experiment.

```bash
python Spatial_Interpolation_Final.py --root . --inspect-anchors
python Spatial_Interpolation_Final.py --root . --repeats 100
```

For a shorter test of one scenario, run the following command.

```bash
python Spatial_Interpolation_Final.py --root . --scenario Case3_Abrupt_Boundary --repeats 2
```

- `--root .` uses the current directory. The script reads every top-level `.tif` and `.tiff` file by default. Keep unrelated rasters elsewhere.
- `--scenario` takes the filename without its extension. Repeat the flag to select multiple scenarios.
- Dependency checks are strict by default. MARS uses `Earth` from `pymars`, supplied by `mars-earth`. Use `--allow-missing` only for exploratory runs that can omit unavailable methods.
- The full run writes to `Interpolation_Final_Results/`. Other repeat counts use a subdirectory such as `test_2_repeats/`. **Archive previous results before rerunning the same settings.** The script reuses matching directories and can overwrite files.

If the results already exist, go directly to [figure generation](#4-regenerate-the-figures).

## 2. Inputs and sampling

Counts below refer to the supplied single-band GeoTIFFs. Each row gives the sample sizes for one repeat.

| Input raster | Variable and study area | Valid pixels | Training | Holdout |
|---|---|---:|---:|---:|
| `Case1_Global_Smooth_Trend.tif` | ERA5-Land 2 m air temperature, central Australia (°C) | 12,321 | 616 | 11,705 |
| `Case2_Local_Peaks.tif` | MERIT DEM elevation, Uluru, Australia (m) | 12,882 | 644 | 12,238 |
| `Case3_Abrupt_Boundary.tif` | Sentinel-2 near-infrared reflectance, Lake Nasser, Egypt | 15,182 | 759 | 14,423 |
| `Case4_High_Frequency_Variation.tif` | Sentinel-2 red reflectance, White Sands, USA | 15,067 | 753 | 14,314 |

Each repeat uses 5% of valid pixels for training, rounded to the nearest integer. Five locations remain fixed across repeats. The remaining training pixels are drawn without replacement. All methods share the same split within a repeat. Each scenario uses seeds 42 through 141 for the 100-repeat experiment.

The target locations are the four corners and the center. With the default `--anchor-policy nearest`, each invalid target is replaced by the nearest unused valid pixel in the raster's native coordinate system. Scenarios 3 and 4 require replacements at all four corners. The alternative `--anchor-policy strict` stops if any target is invalid.

Some holdout pixels can lie outside the convex hull of the training points. The benchmark retains these pixels and records their number and percentage for each repeat in `hull_diagnostics.csv`. See `anchor_points.csv` for the target and selected locations.

## 3. Methods and results

The ten methods are Linear, Cubic, Chebyshev, Bézier, B-spline, radial basis function (RBF), local polynomial interpolation (LPI), multivariate adaptive regression splines (MARS), inverse distance weighting (IDW) and Kriging.

B-spline smoothing is selected by five-fold cross-validation within each training sample. The five fixed pixels remain in every fitting fold. Candidate smoothing levels use the same validation folds. The outer holdout pixels play no role in parameter selection.

For a full run, check `experiment_config.json` for the effective parameters, dependency versions, sampling policy and input files. An importable `spatialinterpbench.config` can override matching defaults. The combined `all_scenarios_metrics.csv` should contain 4,000 data rows. Runs using `--scenario` write `experiment_config_selected.json` and `selected_scenarios_metrics.csv` instead.

### Files in each scenario directory

| Files | Contents |
|---|---|
| `run_metrics.csv`, `summary.csv` | Per-repeat errors, timing, completion status and method summaries |
| `anchor_points.csv`, `sampling_indices.npz`, `hull_diagnostics.csv` | Fixed locations, training indices, valid indices and convex-hull checks |
| `bspline_cv_diagnostics.csv`, `bspline_run_diagnostics.csv` | Candidate scores, selected smoothing levels and fit diagnostics |
| `backup_events.csv`, `prediction_provenance.npz` | Numerical adjustments, substitutions and prediction status |
| `*_holdout_predictions.npz` | Predictions and status codes by repeat and flattened pixel index |
| `*_rmse.tif`, `*_lower.tif`, `*_upper.tif`, `*_width.tif` | Pixel-level error, percentile bounds and interval width |
| `*_count.tif`, `*_contains_truth.tif`, `*_same_method_pct.tif` | Finite prediction count, inclusion of the reference value and percentage predicted by the named method |

Check `completed_runs` for each method before comparing averages. A repeat receives an overall RMSE only when every requested holdout prediction is finite. The main RMSE can include substitutions. The summary also reports `primary_only_mean_rmse` and `same_method_mean_rmse`.

Prediction codes distinguish pixels outside the holdout set (0), unadjusted predictions (1), within-method adjustments (2), cross-method substitutions (3) and failures or unavailable methods (4). The script flags methods with fewer than 90% of requested holdouts in categories 1 and 2 combined.

## 4. Regenerate the figures

Run the plotting scripts from the repository root. These scripts read the rasters and saved results without refitting the models.

1. In [Plot_Real_World_Cases_V4.py](./Plot_Real_World_Cases_V4.py), set `folder = Path.cwd()`.
2. In [Plot_Computation_Cost_and_NRMSE_Heatmaps.py](./Plot_Computation_Cost_and_NRMSE_Heatmaps.py), set `ROOT = Path.cwd()`. Keep `RESULTS = ROOT / "Interpolation_Final_Results"`, `OUTPUT = ROOT / "Figures"` and `N_RUNS = 100` for the full experiment.
3. Run the commands below. The first needs only the original rasters. The other two expect results for all four scenarios.

```bash
python Plot_Real_World_Cases_V4.py
python Plot_Computation_Cost_and_NRMSE_Heatmaps.py
python Plot_Spatial_RMSE_Interval_Width_Updated.py --results-dir ./Interpolation_Final_Results --output-dir ./Figures
```

The scripts save the input maps, two heatmaps, spatial error maps and interval-width maps in `Figures/`. The heatmap script also exports summary statistics and matrices as CSV files.

### Reading the figures

- **Mean normalized RMSE** divides each repeat's holdout RMSE by the population standard deviation of all valid original pixels in the scenario, then averages across repeats.
- **Computational cost** shows the base-10 logarithm of mean elapsed seconds. Timing includes parameter selection, fitting, prediction and numerical retries.
- **Spatial holdout RMSE** uses only finite predictions from repeats in which the pixel was held out. The five fixed training locations have no holdout error estimate.
- **95% empirical interval width** is the 97.5th percentile minus the 2.5th percentile of a pixel's finite holdout predictions. At least two predictions are required. The width measures sensitivity to sampling on a fixed raster. A narrow interval can coexist with large errors and does not establish 95% predictive coverage.

Spatial maps use a separate color scale for each scenario. Compare methods within a row using that row's color bar.
