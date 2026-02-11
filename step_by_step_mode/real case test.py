# -*- coding: utf-8 -*-


import os
import time
import math
import numpy as np
import pandas as pd
import geopandas as gpd

# -------------------------------------------------
# 1) PATHS (edit if needed)
# -------------------------------------------------
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SRC_DIR = os.path.join(PROJECT_ROOT, "src")
GEOJSON_PATH = os.path.join(PROJECT_ROOT, "real_data", "Perth.geojson")
OUT_DIR = os.path.join(PROJECT_ROOT, "real_case_results")

TARGET_EPSG = 7850
Y_FIELD = "NO2"
MASK_FIELD = "mask"

N_RUNS = 1000
TRAIN_RATIO = 0.70
SEEDS = list(range(1, N_RUNS + 1))

# Methods order (exactly as you requested)
METHOD_ORDER = [
    "Linear", "Cubic", "Chebyshev", "Bezier", "B-spline",
    "RBF", "LPI", "MARS", "IDW", "Kriging"
]

# -------------------------------------------------
# 2) Import spatialinterpbench core
# -------------------------------------------------
import sys
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

# core.py is under spatialinterpbench package
from spatialinterpbench.interpolation import SpatialInterpolationComparison


# -------------------------------------------------
# 3) Metrics
# -------------------------------------------------
def rmse(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    return float(np.sqrt(np.nanmean((y_true - y_pred) ** 2)))

def mae(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    return float(np.nanmean(np.abs(y_true - y_pred)))

def me(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    return float(np.nanmean(y_pred - y_true))


# -------------------------------------------------
# 4) Data loading + preprocessing
# -------------------------------------------------
def load_perth_points(geojson_path: str, target_epsg: int, y_field: str, mask_field: str) -> pd.DataFrame:
    gdf = gpd.read_file(geojson_path)

    if gdf.crs is None:
        raise ValueError("GeoJSON has no CRS. Please set a correct CRS first, then reproject to EPSG:7850.")

    gdf = gdf.to_crs(epsg=target_epsg)

    # Expect point geometries
    if not all(gdf.geometry.geom_type.isin(["Point", "MultiPoint"])):
        # still try to use centroid if polygons etc.
        gdf["geometry"] = gdf.geometry.centroid

    gdf["x_coord"] = gdf.geometry.x
    gdf["y_coord"] = gdf.geometry.y

    # Keep required fields
    if y_field not in gdf.columns:
        raise KeyError(f"Field {y_field} does not exist. Please check field names in Perth.geojson.")
    if mask_field not in gdf.columns:
        raise KeyError(f"Field {mask_field} does not exist. Please check field names in Perth.geojson.")

    df = pd.DataFrame({
        "x_coord": gdf["x_coord"].values,
        "y_coord": gdf["y_coord"].values,
        "Y": gdf[y_field].values,
        "mask": gdf[mask_field].values
    })

    # Drop missing Y / coords
    df = df.replace([np.inf, -np.inf], np.nan).dropna(subset=["x_coord", "y_coord", "Y"]).reset_index(drop=True)

    return df


# -------------------------------------------------
# 5) Split rule: mask!=1 always train; mask==1 split to overall 70/30
# -------------------------------------------------
def split_train_test(df: pd.DataFrame, seed: int, train_ratio: float = 0.70):
    n_total = len(df)

    fixed_train_idx = df.index[df["mask"] != 1].to_numpy()
    pool_idx = df.index[df["mask"] == 1].to_numpy()

    desired_train = int(round(train_ratio * n_total))

    # must include fixed_train
    n_fixed = len(fixed_train_idx)
    rng = np.random.default_rng(seed)

    if n_fixed >= desired_train:
        # Can't keep 70/30 because fixed part already exceeds
        train_idx = fixed_train_idx
        test_idx = pool_idx  # all pool becomes test
        return train_idx, test_idx, {
            "warning": f"fixed_train ({n_fixed}) >= desired_train ({desired_train}); actual training ratio will be > {train_ratio:.2f}"
        }

    n_add = desired_train - n_fixed
    n_add = min(n_add, len(pool_idx))  # safety

    add_train = rng.choice(pool_idx, size=n_add, replace=False)
    train_idx = np.concatenate([fixed_train_idx, add_train])

    # test is the remaining from pool
    test_mask = np.ones(len(pool_idx), dtype=bool)
    # mark chosen add_train as False
    chosen_set = set(add_train.tolist())
    test_idx = np.array([i for i in pool_idx if i not in chosen_set], dtype=int)

    return train_idx, test_idx, {"warning": ""}


# -------------------------------------------------
# 6) Run Monte Carlo
# -------------------------------------------------
def run_mc(df: pd.DataFrame, out_dir: str):
    os.makedirs(out_dir, exist_ok=True)

    # Instantiate comparison core (we will only use its methods dict)
    comp = SpatialInterpolationComparison()

    # Filter to only requested methods and in requested order
    methods = {k: comp.methods[k] for k in METHOD_ORDER if k in comp.methods}
    missing = [k for k in METHOD_ORDER if k not in methods]
    if missing:
        raise KeyError(f"Methods not found in core.py: {missing}. Please check keys in core.py methods.")

    rows = []
    n_total = len(df)
    print(f"[INFO] Total valid points: {n_total}")

    for run_i, seed in enumerate(SEEDS, start=1):
        train_idx, test_idx, info = split_train_test(df, seed, TRAIN_RATIO)

        if len(test_idx) < 1:
            # Extremely unlikely, but guard anyway
            # Put at least 1 point into test from pool if possible
            pool_idx = df.index[df["mask"] == 1].to_numpy()
            if len(pool_idx) > 0:
                test_idx = np.array([pool_idx[0]], dtype=int)

        train = df.loc[train_idx]
        test = df.loc[test_idx]

        train_coords = train[["x_coord", "y_coord"]].to_numpy()
        train_values = train["Y"].to_numpy()
        test_coords = test[["x_coord", "y_coord"]].to_numpy()
        y_true = test["Y"].to_numpy()

        # run each method
        for mname, mfunc in methods.items():
            t0 = time.perf_counter()
            try:
                y_pred = mfunc(train_coords, train_values, test_coords)
                t1 = time.perf_counter()

                # If returns nan array etc.
                r = rmse(y_true, y_pred)
                a = mae(y_true, y_pred)
                e = me(y_true, y_pred)

                rows.append({
                    "seed": seed,
                    "run": run_i,
                    "method": mname,
                    "n_total": n_total,
                    "n_train": int(len(train_idx)),
                    "n_test": int(len(test_idx)),
                    "train_ratio_actual": float(len(train_idx) / n_total),
                    "rmse": r,
                    "mae": a,
                    "me": e,
                    "time_sec": float(t1 - t0),
                    "split_warning": info.get("warning", "")
                })

            except Exception as ex:
                t1 = time.perf_counter()
                rows.append({
                    "seed": seed,
                    "run": run_i,
                    "method": mname,
                    "n_total": n_total,
                    "n_train": int(len(train_idx)),
                    "n_test": int(len(test_idx)),
                    "train_ratio_actual": float(len(train_idx) / n_total),
                    "rmse": np.nan,
                    "mae": np.nan,
                    "me": np.nan,
                    "time_sec": float(t1 - t0),
                    "split_warning": (info.get("warning", "") + f" | ERROR: {type(ex).__name__}: {ex}").strip()
                })

        if run_i % 50 == 0:
            print(f"[INFO] Completed {run_i}/{N_RUNS} runs")

    results_long = pd.DataFrame(rows)
    long_path = os.path.join(out_dir, "results_long.csv")
    results_long.to_csv(long_path, index=False, encoding="utf-8-sig")
    print(f"[OK] Saved: {long_path}")

    # Summary per method
    def q(x, p):  # quantile helper
        return float(np.nanquantile(x, p))

    summary = (
        results_long
        .groupby("method", as_index=False)
        .agg(
            n_runs=("rmse", lambda s: int(np.sum(~np.isnan(s)))),
            mean_rmse=("rmse", lambda s: float(np.nanmean(s))),
            sd_rmse=("rmse", lambda s: float(np.nanstd(s, ddof=1))),
            p25_rmse=("rmse", lambda s: q(s, 0.25)),
            median_rmse=("rmse", lambda s: q(s, 0.50)),
            p75_rmse=("rmse", lambda s: q(s, 0.75)),
            mean_mae=("mae", lambda s: float(np.nanmean(s))),
            mean_me=("me", lambda s: float(np.nanmean(s))),
            mean_time_sec=("time_sec", lambda s: float(np.nanmean(s))),
            sd_time_sec=("time_sec", lambda s: float(np.nanstd(s, ddof=1))),
        )
    )

    # keep method order
    summary["method"] = pd.Categorical(summary["method"], categories=METHOD_ORDER, ordered=True)
    summary = summary.sort_values("method").reset_index(drop=True)

    summary_path = os.path.join(out_dir, "summary_mean.csv")
    summary.to_csv(summary_path, index=False, encoding="utf-8-sig")
    print(f"[OK] Saved: {summary_path}")

    return results_long, summary


def main():
    df = load_perth_points(GEOJSON_PATH, TARGET_EPSG, Y_FIELD, MASK_FIELD)
    print("[INFO] Columns:", df.columns.tolist())
    print("[INFO] mask value counts:\n", df["mask"].value_counts(dropna=False))

    run_mc(df, OUT_DIR)


if __name__ == "__main__":
    main()
