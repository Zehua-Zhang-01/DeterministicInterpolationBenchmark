"""Experiment runner module.

Provides functions to run interpolation comparison experiments.
"""

import os
import time
import pandas as pd
import numpy as np
from tqdm import tqdm
from sklearn.metrics import mean_squared_error

from spatialinterpbench.config import (
    N_SEEDS, DATA_DIR, SIMULATION_RESULTS_DIR, get_rho_values, SIM_SPLIT_SEED
)
from spatialinterpbench.interpolation import SpatialInterpolationComparison
from spatialinterpbench.data.sampling import prepare_real_data


def run_rho_comparison_experiment(rho_values=None, n_seeds=None, data_dir=None, output_dir=None):
    """Run interpolation method comparison across different rho values.

    Args:
        rho_values (list, optional): List of rho values. Defaults to config.
        n_seeds (int, optional): Number of random seeds. Defaults to config.
        data_dir (str, optional): Data directory. Defaults to config.
        output_dir (str, optional): Output directory. Defaults to config.

    Returns:
        tuple: (results_df, summary_stats) experiment results and aggregated statistics.
    """
    if rho_values is None:
        rho_values = get_rho_values()
    if n_seeds is None:
        n_seeds = N_SEEDS
    if data_dir is None:
        data_dir = DATA_DIR
    if output_dir is None:
        output_dir = SIMULATION_RESULTS_DIR

    from spatialinterpbench.config import get_data_file_path

    os.makedirs(output_dir, exist_ok=True)

    interpolator = SpatialInterpolationComparison()
    all_results = []

    for rho in rho_values:
        print(f"\n=== Processing rho = {rho} ===")

        for seed in range(1, n_seeds + 1):
            data_file = get_data_file_path(rho, seed)

            if not os.path.exists(data_file):
                print(f"File not found: {data_file}")
                continue

            data = pd.read_csv(data_file)
            results = interpolator.compare_methods(data, sample_ratio=0.7, random_state=SIM_SPLIT_SEED)

            for method_name, method_result in results.items():
                if 'metrics' in method_result:
                    all_results.append({
                        'rho': rho,
                        'seed': seed,
                        'method': method_name,
                        'RMSE': method_result['metrics']['RMSE'],
                        'MAE': method_result['metrics']['MAE'],
                        'ME': method_result['metrics']['ME'],
                        'time_cost': method_result.get('time', 0.0)
                    })

    results_df = pd.DataFrame(all_results)
    results_file = os.path.join(output_dir, 'interpolation_comparison_results.csv')
    results_df.to_csv(results_file, index=False)

    print(f"\nResults saved to: {results_file}")

    summary_stats = results_df.groupby(['rho', 'method']).agg({
        'RMSE': ['mean', 'std'],
        'MAE': ['mean', 'std'],
        'ME': ['mean', 'std'],
        'time_cost': ['mean', 'std']
    }).round(4)

    summary_file = os.path.join(output_dir, 'interpolation_summary_stats.csv')
    summary_stats.to_csv(summary_file)

    print(f"Summary statistics saved to: {summary_file}")

    return results_df, summary_stats


def run_real_data_comparison(data_df, field_name, file_stem, n_repeats, output_dir):
    """Run interpolation comparison on real-world data.

    Args:
        data_df (pd.DataFrame): Real-world dataset.
        field_name (str): Target field name.
        file_stem (str): File stem for output naming.
        n_repeats (int): Number of repeated runs.
        output_dir (str): Output directory.

    Returns:
        pd.DataFrame: Experiment results.
    """
    os.makedirs(output_dir, exist_ok=True)

    comparison = SpatialInterpolationComparison()
    results = []

    # Initialize random generator with fixed seed (matches user reference logic)
    rng = np.random.default_rng(SIM_SPLIT_SEED)

    for i in tqdm(range(n_repeats), desc=f"Processing real data: {field_name}"):
        train_coords, train_values, test_coords, test_values = prepare_real_data(
            data_df, random_state=i
        )

        for method_name, method_func in comparison.methods.items():
            start_time = time.time()
            predictions = method_func(train_coords, train_values, test_coords)
            end_time = time.time()

            mse = mean_squared_error(test_values, predictions)
            rmse = np.sqrt(mse)

            results.append({
                'method': method_name,
                'repeat': i,
                'rmse': rmse,
                'time': end_time - start_time,
            })

    results_df = pd.DataFrame(results)
    output_filename = os.path.join(output_dir, f"real_data_results_{file_stem}_{field_name}.csv")

    with open(output_filename, 'w') as f:
        f.write("# Primary evaluation metric: RMSE\n# MSE and MAE retained as backup\n")
        results_df.to_csv(f, index=False)
    print(f"Results saved to: {output_filename}")

    return results_df
