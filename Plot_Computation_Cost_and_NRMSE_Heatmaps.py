"""Post-process the four completed spatial interpolation benchmarks.

No interpolation is performed. Reads original TIFFs and saved CSV metrics.
Requires: numpy, pandas, matplotlib, rasterio.
"""
from pathlib import Path
import re
import numpy as np
import pandas as pd
import rasterio
import matplotlib.pyplot as plt

# ---------------------------- Settings ----------------------------
ROOT = Path(r"C:\Numerical interpolation\Revision R1")
RESULTS = ROOT / "Interpolation_Final_Results"
OUTPUT = ROOT / "Figures"
N_RUNS = 100
SCENARIOS = [
    ("Global smooth trend", "Case1_Global_Smooth_Trend.tif"),
    ("Local peaks", "Case2_Local_Peaks.tif"),
    ("Abrupt boundary", "Case3_Abrupt_Boundary.tif"),
    ("High-frequency variation", "Case4_High_Frequency_Variation.tif"),
]
METHODS = ["Linear", "Cubic", "Chebyshev", "Bezier", "B-spline",
           "RBF", "LPI", "MARS", "IDW", "Kriging"]

# Optional explicit column overrides if your saved CSV uses different names.
# Use only the TOTAL elapsed time in seconds, not fit/predict time alone.
RUN_METHOD_COL = None
RUN_RMSE_COL = None
RUN_TOTAL_SECONDS_COL = None
SUMMARY_METHOD_COL = None
SUMMARY_MEAN_RMSE_COL = None
SUMMARY_MEAN_SECONDS_COL = None


def key(x):
    return re.sub(r"[^a-z0-9]", "", str(x).lower())


def column(df, override, candidates, required=True):
    if override is not None:
        if override not in df.columns:
            raise ValueError(f"Column {override!r} not found: {list(df.columns)}")
        return override
    lookup = {key(c): c for c in df.columns}
    for name in candidates:
        if key(name) in lookup:
            return lookup[key(name)]
    if required:
        raise ValueError(f"Cannot identify {candidates[0]!r}; available columns: {list(df.columns)}")
    return None


METHOD_ALIASES = {
    "linear": ["linear", "linear interpolation", "linear spline", "piecewise linear", "linear triangulation"],
    "cubic": ["cubic", "cubic interpolation", "cubic spline", "clough tocher", "clough-tocher cubic"],
    "chebyshev": ["chebyshev", "chebyshev polynomial", "chebyshev interpolation"],
    "bezier": ["bezier", "bezier surface", "bezier interpolation", "bernstein", "bernstein polynomial"],
    "bspline": ["b-spline", "bspline", "b spline", "smooth bivariate spline", "smoothbivariatespline"],
    "rbf": ["rbf", "radial basis function", "radial basis functions"],
    "lpi": ["lpi", "local polynomial interpolation", "local polynomial"],
    "mars": ["mars", "multivariate adaptive regression splines"],
    "idw": ["idw", "inverse distance weighting", "inverse distance weighted"],
    "kriging": ["kriging", "ordinary kriging", "ok"],
}
METHOD_MAP = {key(a): m for m in METHODS for a in METHOD_ALIASES[key(m)]}
METHOD_MAP["bziersurface"] = "Bezier"
METHOD_MAP["bzier"] = "Bezier"


def method_series(df, col):
    mapped = df[col].map(lambda x: METHOD_MAP.get(key(x)))
    if mapped.isna().any():
        raise ValueError(f"Unrecognised method names: {df.loc[mapped.isna(), col].unique().tolist()}. "
                         "Add their aliases to METHOD_ALIASES.")
    return mapped


def scenario_folder(i, label, tif_name):
    # Match the scenario label, original TIFF stem or Case/Scenario number.
    possible = {key(label), key(Path(tif_name).stem), f"case{i}", f"scenario{i}",
                key(f"Scenario {i} {label}"), key(f"Case {i} {label}")}
    candidates = []
    for p in RESULTS.rglob("run_metrics.csv"):
        k = key(p.parent.name)
        if (k in possible or k.endswith(key(label)) or
                re.match(rf"^(case|scenario)0*{i}(?!\d)", k)):
            candidates.append(p.parent)
    if len(candidates) != 1:
        raise RuntimeError(f"Expected one results folder for Scenario {i}; found {candidates}. "
                           f"Check RESULTS or scenario folder names. Available: "
                           f"{[str(p.parent) for p in RESULTS.rglob('run_metrics.csv')]}")
    return candidates[0]


def original_sd(tif_path):
    with rasterio.open(tif_path) as src:
        if src.count != 1:
            raise ValueError(f"Expected one band: {tif_path}")
        y = src.read(1, masked=True).astype(np.float64).filled(np.nan)
    y = y[np.isfinite(y)]
    if y.size < 2:
        raise ValueError(f"Insufficient valid pixels: {tif_path}")
    sd = float(np.std(y, ddof=0))  # population SD of all valid original raster pixels
    if not np.isfinite(sd) or sd <= 0:
        raise ValueError(f"Invalid Y SD ({sd}): {tif_path}")
    return sd, y.size


def numeric(values, name, nonnegative=True):
    a = pd.to_numeric(values, errors="raise").to_numpy(dtype=float)
    if not np.isfinite(a).all() or (nonnegative and np.any(a < 0)):
        raise ValueError(f"Invalid/missing/negative values in {name}")
    return a


def saved_means(folder, quantity):
    """Fallback ONLY to saved arithmetic means, not component-only timings."""
    p = folder / "summary.csv"
    if not p.exists():
        raise FileNotFoundError(f"No recognised per-run {quantity} column and no {p}")
    df = pd.read_csv(p)
    mc = column(df, SUMMARY_METHOD_COL, ["method", "method_name", "interpolation_method"])
    df["_method"] = method_series(df, mc)
    if quantity == "seconds":
        c = column(df, SUMMARY_MEAN_SECONDS_COL,
                   ["mean_seconds", "mean_total_seconds", "mean_total_time_seconds",
                    "mean_time_seconds", "mean_time_cost", "time_seconds_mean", "total_seconds_mean"])
    else:
        c = column(df, SUMMARY_MEAN_RMSE_COL, ["mean_rmse", "rmse_mean", "avg_rmse", "average_rmse"])
    if df["_method"].duplicated().any() or set(df["_method"]) != set(METHODS):
        raise ValueError(f"Expected exactly one summary row per method in {p}")
    df[c] = numeric(df[c], str(p) + ": " + c)
    print(f"  Using saved arithmetic mean: {p.name} / {c}")
    return df.set_index("_method")[c].to_dict()


def collect():
    records = []
    for i, (label, tif) in enumerate(SCENARIOS, 1):
        folder = scenario_folder(i, label, tif)
        sd, n_valid = original_sd(ROOT / tif)
        print(f"Scenario {i}: {label} | {n_valid} valid pixels | SD(Y) = {sd:.12g}")
        df = pd.read_csv(folder / "run_metrics.csv")
        mc = column(df, RUN_METHOD_COL, ["method", "method_name", "interpolation_method"])
        df["_method"] = method_series(df, mc)
        rc = column(df, RUN_RMSE_COL, ["RMSE", "test_rmse", "holdout_rmse", "rmse_test", "rmse_holdout"], False)
        tc = column(df, RUN_TOTAL_SECONDS_COL,
                    ["total_seconds", "total_time_seconds", "total_time_s", "total_time_sec",
                     "seconds", "time_seconds", "time_sec", "time_s", "elapsed_seconds",
                     "runtime_seconds", "runtime_s", "computation_seconds", "computation_time_seconds",
                     "time_cost", "total_time", "elapsed_time", "computation_time"], False)
        run_col = column(df, None, ["run", "run_id", "repetition", "repeat", "rep", "iteration", "mc_run", "mc_id", "replicate", "seed"], False)
        for m in METHODS:
            d = df[df["_method"] == m]
            if len(d) != N_RUNS:
                raise ValueError(f"Scenario {i} / {m}: expected {N_RUNS} rows, found {len(d)}")
            if run_col and (d[run_col].isna().any() or d[run_col].nunique() != N_RUNS):
                raise ValueError(f"Scenario {i} / {m}: duplicate or missing run IDs in {run_col}")
        print(f"  RMSE column: {rc}; total elapsed seconds column: {tc}")
        rmse_means = saved_means(folder, "rmse") if rc is None else None
        time_means = saved_means(folder, "seconds") if tc is None else None
        for m in METHODS:
            d = df[df["_method"] == m]
            if rc is not None:
                rmse = numeric(d[rc], f"{label}/{m}/{rc}")
                mean_rmse = float(rmse.mean())
                mean_nrmse = float((rmse / sd).mean())
            else:
                mean_rmse = float(rmse_means[m])
                mean_nrmse = mean_rmse / sd  # identical with a fixed SD for all runs
            mean_seconds = float(numeric(d[tc], f"{label}/{m}/{tc}").mean()) if tc else float(time_means[m])
            if mean_seconds <= 0:
                raise ValueError(f"Non-positive mean time: Scenario {i}, {m}")
            records.append(dict(scenario=f"Scenario {i}", scenario_feature=label, method=m,
                                n_runs=N_RUNS, n_valid_pixels=n_valid, y_sd=sd,
                                mean_seconds=mean_seconds, log10_mean_seconds=np.log10(mean_seconds),
                                mean_rmse=mean_rmse, mean_normalized_rmse=mean_nrmse,
                                time_source=tc or "summary.csv: arithmetic mean",
                                rmse_source=rc or "summary.csv: arithmetic mean"))
    return pd.DataFrame(records)


def heatmap(matrix, title, colorbar_label, filename, fmt):
    plt.rcParams.update({"font.family": "Arial", "font.size": 11, "pdf.fonttype": 42,
                         "ps.fonttype": 42, "savefig.facecolor": "white"})
    fig, ax = plt.subplots(figsize=(12.2, 4.7), layout="constrained")
    a = matrix.to_numpy(dtype=float)
    im = ax.imshow(a, cmap="cividis", aspect="auto", interpolation="nearest")
    ax.set_xticks(np.arange(len(METHODS)), labels=METHODS, rotation=35, ha="right")
    ax.set_yticks(np.arange(len(matrix.index)), labels=matrix.index)
    ax.set_xlabel("Interpolation methods")
    ax.set_ylabel("Scenarios")
    ax.set_title(title, fontsize=15, pad=16)
    ax.set_xticks(np.arange(-.5, a.shape[1], 1), minor=True)
    ax.set_yticks(np.arange(-.5, a.shape[0], 1), minor=True)
    ax.grid(which="minor", color="white", linewidth=.8)
    ax.tick_params(which="minor", bottom=False, left=False)
    ax.tick_params(which="major", length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    for i in range(a.shape[0]):
        for j in range(a.shape[1]):
            r, g, b, _ = im.cmap(im.norm(a[i, j]))
            # Contrast based on the actual cell colour.
            lin = [v/12.92 if v <= .04045 else ((v+.055)/1.055)**2.4 for v in (r,g,b)]
            luminance = np.dot(lin, [.2126, .7152, .0722])
            ax.text(j, i, format(a[i, j], fmt), ha="center", va="center", fontsize=10,
                    color="black" if luminance > .179 else "white")
    cb = fig.colorbar(im, ax=ax, pad=.025, fraction=.035)
    cb.set_label(colorbar_label)
    cb.outline.set_visible(False)
    for ext in ("png", "pdf", "tiff"):
        path = OUTPUT / f"{filename}.{ext}"
        fig.savefig(path, dpi=600, bbox_inches="tight")
        print(f"Saved: {path}")
    plt.close(fig)


def main():
    if not RESULTS.is_dir():
        raise FileNotFoundError(f"Results directory not found: {RESULTS}")
    OUTPUT.mkdir(parents=True, exist_ok=True)
    df = collect()
    order = [f"Scenario {i}" for i in range(1, 5)]
    def matrix(col):
        return df.pivot(index="scenario", columns="method", values=col).reindex(index=order, columns=METHODS)
    time = matrix("log10_mean_seconds")
    nrmse = matrix("mean_normalized_rmse")
    df.to_csv(OUTPUT / "Heatmap_Summary_Statistics.csv", index=False)
    matrix("mean_seconds").to_csv(OUTPUT / "Computation_Cost_Mean_Seconds.csv")
    time.to_csv(OUTPUT / "Computation_Cost_Log10_Matrix.csv")
    nrmse.to_csv(OUTPUT / "Normalized_RMSE_Matrix.csv")
    heatmap(time, "Computation cost by scenarios by methods (log second)",
            r"$\log_{10}$(mean seconds)", "Computation_Cost_Heatmap", ".2f")
    heatmap(nrmse, "Normalized RMSE by scenarios by methods", "Normalized RMSE",
            "Normalized_RMSE_Heatmap", ".3f")
    print("Finished: 40 cells per heatmap; no interpolation rerun.")


if __name__ == "__main__":
    main()
