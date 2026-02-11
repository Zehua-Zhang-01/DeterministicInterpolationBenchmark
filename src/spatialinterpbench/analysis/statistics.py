"""Statistical analysis module.

Provides statistical analysis for experiment results.
"""

import os
import pandas as pd
from spatialinterpbench.utils import format_decimal
from spatialinterpbench.config import FIGURE_DIR, SIMULATION_RESULTS_DIR, REAL_CASE_RESULTS_DIR
from spatialinterpbench.visualization import create_visualizations


def analyze_interpolation_results():
    """Analyze interpolation comparison experiment results.

    Returns:
        tuple: (results_df, summary)
    """
    os.makedirs(FIGURE_DIR, exist_ok=True)

    results_df = pd.read_csv(os.path.join(SIMULATION_RESULTS_DIR, 'interpolation_comparison_results.csv'))

    print("=== Analysis Module ===")
    print(f"Total records: {len(results_df)}")
    rho_values_formatted = [format_decimal(rho, 1) for rho in sorted(results_df['rho'].unique())]
    print(f"Rho levels: {len(results_df['rho'].unique())} ({rho_values_formatted})")
    print(f"Methods: {len(results_df['method'].unique())} ({list(results_df['method'].unique())})")

    print("\nSummary Statistics:")
    summary = results_df.groupby(['rho', 'method']).agg({
        'RMSE': ['mean', 'std', 'min', 'max'],
        'MAE': ['mean', 'std', 'min', 'max']
    }).round(4)

    print(summary)

    print("\nBest Methods by Rho:")
    best_methods = results_df.groupby(['rho', 'method'])['RMSE'].mean().reset_index()
    for rho in sorted(results_df['rho'].unique()):
        rho_data = best_methods[best_methods['rho'] == rho]
        best_method = rho_data.loc[rho_data['RMSE'].idxmin()]
        print(f"rho = {format_decimal(rho, 1)}: {best_method['method']} (RMSE = {format_decimal(best_method['RMSE'], 4)})")

    create_visualizations(results_df)

    return results_df, summary


def analyze_real_data_results(file_stem, field_name):
    """Analyze real data experiment results.

    Args:
        file_stem (str): File stem for the real data file.
        field_name (str): Field name to analyze.

    Returns:
        tuple: (results_df, summary)
    """
    os.makedirs(FIGURE_DIR, exist_ok=True)

    results_filename = os.path.join(REAL_CASE_RESULTS_DIR, f"real_data_results_{file_stem}_{field_name}.csv")

    try:
        results_df = pd.read_csv(results_filename, comment='#')
    except FileNotFoundError:
        print(f"❌ Error: Results file not found: {results_filename}")
        return None, None

    print("=== Real Data Analysis Results ===")
    print(f"Total records: {len(results_df)}")
    print(f"Number of methods: {len(results_df['method'].unique())} ({list(results_df['method'].unique())})")

    print("\nSummary Statistics:")
    summary = results_df.groupby('method').agg({
                'rmse': ['mean', 'std'],
                'time': ['mean', 'std']
            }).round(4)
    print(summary)

    return results_df, summary
