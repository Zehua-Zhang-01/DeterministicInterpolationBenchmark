# Spatial interpolation across four real-world raster scenarios

This project compares ten spatial prediction methods using repeated random holdout sampling. It reports prediction error, computation time, and the sensitivity of predictions to the sampling design.

**To redraw figures from existing results**, configure the paths in Step 2 and go directly to Step 4. Running the benchmark again can overwrite files in the results directory.

## 1. Prepare the inputs

Place the four single-band GeoTIFFs in the project root. The commands below assume that the scripts are in the same directory and retain their supplied filenames. The scripts read local rasters and do not download or preprocess the source products.

| Scenario | Required filename | Variable and location | Spatial feature |
| --- | --- | --- | --- |
| 1 | `Case1_Global_Smooth_Trend.tif` | ERA5-Land 2 m air temperature, central Australia | Global smooth trend |
| 2 | `Case2_Local_Peaks.tif` | MERIT DEM elevation, Uluru, Australia | Local peaks |
| 3 | `Case3_Abrupt_Boundary.tif` | Sentinel-2 near-infrared reflectance, Lake Nasser, Egypt | Abrupt boundary |
| 4 | `Case4_High_Frequency_Variation.tif` | Sentinel-2 red reflectance, White Sands, USA | High-frequency variation |

Use north-up rasters without rotation or shear. The four corners and center must be distinct, valid pixels. The benchmark scans every top-level `.tif` and `.tiff` by default, so keep unrelated rasters elsewhere.

Check the temperature units before plotting. The overview labels Scenario 1 in °C and displays the stored values directly. If the input is in kelvin, convert it to °C or change the plot label to K.

## 2. Set up Python and paths

Use Python 3.10 or later. In the active environment, install the dependencies for all ten methods.

```bash
python -m pip install numpy scipy pandas matplotlib rasterio scikit-learn statsmodels mars-earth==1.0.4
```

Local polynomial interpolation (LPI) requires scikit-learn and statsmodels. Multivariate adaptive regression splines (MARS) uses `Earth` from the `pymars` module provided by `mars-earth`.

Run all commands from the project root. Before plotting, edit the following settings near the top of the two indicated scripts.

**In `Plot_Real_World_Cases_V4(2).py`**, set the input directory.

```python
folder = Path.cwd()
```

**In `Plot_Computation_Cost_and_NRMSE_Heatmaps(3).py`**, set the input and results directories.

```python
ROOT = Path.cwd()
RESULTS = ROOT / "Interpolation_Revision_Results"
OUTPUT = ROOT / "Figures"
N_RUNS = 100
```

The benchmark writes to `Interpolation_Revision_Results`. The heatmap script originally points to `Interpolation_Final_Results`, which the spatial plotting script also prefers when both directories exist. Use the same results directory in both plotting scripts. If using an archived run, adjust `RESULTS`, `N_RUNS`, and the spatial command below to match that run.

## 3. Run the benchmark

```bash
python "Spatial_Interpolation_Revision_V2(8).py" --root . --repeats 100 --strict
```

The ten methods are Linear, Cubic, Chebyshev, Bézier, B-spline, radial basis function (RBF), LPI, MARS, inverse distance weighting (IDW), and Kriging. Output filenames use `Bezier` without the accent.

- Each repeat samples 5% of valid pixels, rounded to the nearest integer. The four corners and center count toward this total. The remaining training pixels are drawn without replacement.
- All methods use the same training and test pixels within each repeat. The first seed is 42 and increases by one per repeat. Each scenario restarts the sequence.
- For a fully valid 111 × 111 raster, each repeat uses 616 training pixels and 11,705 test pixels.
- Distances use scaled pixel-center coordinates in the input coordinate system. Geographic coordinates retain angular distances.
- The script loads matching settings from `spatialinterpbench.config` if available. Check `experiment_config.json` for the effective parameters, package versions, input paths, and seed.

**Check the run before plotting.** With four scenarios, ten methods, and 100 repeats, expect 4,000 data rows in `all_scenarios_metrics.csv`. Confirm that each method has 100 completed runs in each scenario's `summary.csv`. A row can exist even when a method was unavailable.

The `--strict` flag stops execution on missing dependencies or a failed MARS preflight. Numerical fallbacks can still occur. Check `status`, `backup_pixels`, and `backup_events.csv` for adjusted B-spline smoothing, training-mean substitutions, and warnings. The main averages include completed runs that used fallbacks. The summary also reports `primary_only_mean_rmse`.

## 4. Generate or redraw the figures

Run only the commands for the figures you need. None of these three scripts refits the models.

```bash
python "Plot_Real_World_Cases_V4(2).py"
python "Plot_Computation_Cost_and_NRMSE_Heatmaps(3).py"
python "Plot_Spatial_RMSE_Interval_Width_Updated(3).py" --results-dir "./Interpolation_Revision_Results" --output-dir "./Figures"
```

| Figure | Required inputs | Output stem in `Figures/` |
| --- | --- | --- |
| Four input surfaces | Original GeoTIFFs | `Real_world_cases` |
| Computation time | Original GeoTIFFs and per-scenario `run_metrics.csv` | `Computation_Cost_Heatmap` |
| Normalized error | Same inputs as the time heatmap | `Normalized_RMSE_Heatmap` |
| Pixel-level error | Each method's `*_rmse.tif` in all four scenario folders | `Spatial_holdout_RMSE_by_scenarios_by_methods` |
| Empirical interval width | Each method's `*_width.tif` in all four scenario folders | `95_empirical_prediction_interval_width` |

The heatmap script also saves `Heatmap_Summary_Statistics.csv` and three matrices for mean seconds, log-transformed mean seconds, and normalized RMSE. The spatial figures use one color scale per scenario. Compare colors across methods within a row and read the color bar for each row separately.

## 5. Interpret the results

| Measure | Calculation and interpretation |
| --- | --- |
| Holdout RMSE | For each repeat, take the square root of the mean squared prediction error over the test pixels. The result has the same units as the input variable. |
| Mean normalized RMSE | Divide each repeat's RMSE by the population standard deviation of **all valid original pixels** in that scenario, then average across repeats. The denominator is fixed across methods and repeats. |
| Computation time | The heatmap shows the base-10 logarithm of the arithmetic mean of elapsed seconds per prediction run. Timing includes any fallback work and excludes figure generation. |
| Spatial holdout RMSE | At each pixel, calculate RMSE using only repeats in which that pixel had a valid holdout prediction. The five fixed training pixels have no holdout error estimate. |
| 95% empirical interval width | At each pixel with at least two holdout predictions, subtract the 2.5th percentile from the 97.5th percentile of those predictions. |

The interval summarizes how predictions vary as the training sample changes on a fixed raster. A narrow interval can occur alongside large errors. Read width together with spatial RMSE. The percentile range alone does not establish 95% predictive coverage.

## Results to retain

Keep the original rasters and the complete `Interpolation_Revision_Results/` directory together. The root contains `experiment_config.json` and `all_scenarios_metrics.csv`. Each scenario subdirectory contains the following files.

| Files | Purpose |
| --- | --- |
| `run_metrics.csv`, `summary.csv`, `backup_events.csv` | Per-repeat metrics, method summaries, and diagnostic records |
| `sampling_indices.npz` | Training indices by repeat, fixed anchors, and valid pixel indices |
| `*_holdout_predictions.npz` | Predictions indexed by repeat and flattened pixel position, with missing values where no holdout prediction exists |
| `*_rmse.tif`, `*_lower.tif`, `*_upper.tif`, `*_width.tif` | Pixel-level error, empirical percentile bounds, and interval width |
| `*_count.tif`, `*_contains_truth.tif` | Number of valid holdout predictions and an indicator of whether the interval contains the original pixel value |
