# run_monte_carlo_heatmaps.py
# Monte Carlo benchmark runner with fixed deterministic parameters
# Kriging overridden using PyKrige OrdinaryKriging (runner-level)

import os
import re
import glob
import time
import types
import numpy as np
import pandas as pd

import matplotlib.pyplot as plt
import seaborn as sns

import sys
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SRC_DIR = os.path.join(PROJECT_ROOT, "src")
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from spatialinterpbench.interpolation import SpatialInterpolationComparison

# =========================================================
# Paths
# =========================================================
DATA_ROOT = os.path.join(PROJECT_ROOT, "monte_carlo_data")
OUT_DIR = os.path.join(PROJECT_ROOT, "simulation_results")
os.makedirs(OUT_DIR, exist_ok=True)

# =========================================================
# Regex
# =========================================================
RHO_RE = re.compile(r"rho[_\-]?([0-9]+(?:\.[0-9]+)?)", re.IGNORECASE)
SEED_RE = re.compile(r"(?:seed|sample)[_\-]?([0-9]+)", re.IGNORECASE)

CORNER_IDS = {1, 10, 91, 100}

DESIRED_METHOD_ORDER = [
    "Linear",
    "Cubic",
    "Chebyshev",
    "Bezier",
    "B-spline",
    "RBF",
    "LPI",
    "MARS",
    "IDW",
    "Kriging",
]

# =========================================================
# 🔒 Fixed interpolation parameters (paper-level)
# =========================================================
CHEBYSHEV_DEGREE = (3, 3)

BEZIER_DEGREE = 3

BSPLINE_KX = 3
BSPLINE_KY = 3
BSPLINE_SMOOTHING = "adaptive"

RBF_KERNEL = "multiquadric"

MARS_MAX_TERMS = 10
MARS_MAX_DEGREE = 3

LPI_K_NEIGHBORS = 10
LPI_POLYNOMIAL_DEGREE = 2

KRIGING_VARIOGRAM_MODEL = "spherical"

# =========================================================
# Utilities
# =========================================================
def infer_rho_seed_from_path(path: str):
    base = os.path.basename(path)
    m1 = RHO_RE.search(base) or RHO_RE.search(path)
    m2 = SEED_RE.search(base) or SEED_RE.search(path)
    rho = float(m1.group(1)) if m1 else None
    seed = int(m2.group(1)) if m2 else None
    return rho, seed


def find_candidate_csvs(root: str):
    files = glob.glob(os.path.join(root, "**", "*.csv"), recursive=True)
    files = [f for f in files if SEED_RE.search(os.path.basename(f))]
    return files


def read_y_column(csv_path: str) -> pd.DataFrame:
    df = pd.read_csv(csv_path)

    # Normalize target column to 'Y' (uppercase)
    if "Y" not in df.columns:
        # Check for alternatives
        for alt in ["y", "z", "Z", "value"]:
            if alt in df.columns:
                df = df.rename(columns={alt: "Y"})
                break
    
    if "Y" not in df.columns:
        raise ValueError(f"{csv_path} has no Y column")

    if "ID" in df.columns:
        df["ID"] = pd.to_numeric(df["ID"], errors="coerce")
        df = df.sort_values("ID").reset_index(drop=True)

    # Return x_coord, y_coord, and Y
    # Ensure x_coord/y_coord exist
    if "x_coord" not in df.columns or "y_coord" not in df.columns:
         # Try to infer if they are named x, y? No, let's assume standard names or fail.
         pass

    return df[["x_coord", "y_coord", "Y"]].copy()

# =========================================================
# ✅ Kriging override (PyKrige)
# =========================================================
def kriging_interpolation_pykrige(self, train_coords, train_values, test_coords, verbose=False):
    try:
        from pykrige.ok import OrdinaryKriging

        ok = OrdinaryKriging(
            train_coords[:, 0],
            train_coords[:, 1],
            train_values,
            variogram_model=KRIGING_VARIOGRAM_MODEL,
            verbose=False,
            enable_plotting=False
        )

        z, _ = ok.execute(
            "points",
            test_coords[:, 0],
            test_coords[:, 1]
        )
        return np.asarray(z, dtype=float)

    except Exception as e:
        if verbose:
            print(f"[Kriging fallback] {e}")
        return np.full(len(test_coords), np.mean(train_values))


def reorder_results(results: dict) -> dict:
    ordered = {}
    for m in DESIRED_METHOD_ORDER:
        if m in results:
            ordered[m] = results[m]
    for k, v in results.items():
        if k not in ordered:
            ordered[k] = v
    return ordered

# =========================================================
# Main
# =========================================================
def main():
    files = find_candidate_csvs(DATA_ROOT)
    print(f"Found {len(files)} CSV files.")

    interpolator = SpatialInterpolationComparison()

    # 🔒 inject deterministic parameters
    interpolator.CHEBYSHEV_DEGREE = CHEBYSHEV_DEGREE
    interpolator.BEZIER_DEGREE = BEZIER_DEGREE

    interpolator.BSPLINE_KX = BSPLINE_KX
    interpolator.BSPLINE_KY = BSPLINE_KY
    interpolator.BSPLINE_SMOOTHING = BSPLINE_SMOOTHING

    interpolator.RBF_KERNEL = RBF_KERNEL

    interpolator.MARS_MAX_TERMS = MARS_MAX_TERMS
    interpolator.MARS_MAX_DEGREE = MARS_MAX_DEGREE

    interpolator.LPI_K_NEIGHBORS = LPI_K_NEIGHBORS
    interpolator.LPI_POLYNOMIAL_DEGREE = LPI_POLYNOMIAL_DEGREE

    # 🔁 override kriging only
    interpolator.kriging_interpolation = types.MethodType(
        kriging_interpolation_pykrige, interpolator
    )

    rows = []

    for i, f in enumerate(files, 1):
        rho, seed = infer_rho_seed_from_path(f)
        data = read_y_column(f)

        t0 = time.time()
        results = interpolator.compare_methods(
            data,
            sample_ratio=0.7,
            random_state=42,
            verbose=False
        )
        t1 = time.time()

        results = reorder_results(results)

        for method, res in results.items():
            m = res["metrics"]
            rows.append({
                "rho": rho,
                "seed": seed,
                "method": method,
                "RMSE": m["RMSE"],
                "MAE": m["MAE"],
                "ME": m["ME"],
                "time_cost": res["time"],
                "file_seconds": t1 - t0,
            })

        print(f"[{i}/{len(files)}] rho={rho} seed={seed} done")

    df = pd.DataFrame(rows)
    df["method"] = pd.Categorical(df["method"], DESIRED_METHOD_ORDER, ordered=True)

    df.to_csv(os.path.join(OUT_DIR, "results_long.csv"), index=False)

    summary = (
        df.groupby(["rho", "method"], observed=True)
          .agg(RMSE_mean=("RMSE", "mean"),
               time_cost_mean=("time_cost", "mean"))
          .reset_index()
    )
    summary.to_csv(os.path.join(OUT_DIR, "summary_mean.csv"), index=False)

    print("✅ Benchmark completed successfully.")


if __name__ == "__main__":
    main()
